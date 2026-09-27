"""FFmpeg 기반 영상 정보 조회 / 프레임 읽기 / 인코딩 (AnimeFlow에서 가져와 단순화)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterator

import numpy as np

from .config import ffmpeg_bin

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class FFmpegError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: Fraction
    duration: float
    nb_frames_est: int
    audio_codecs: list[str] = field(default_factory=list)
    has_subtitles: bool = False

    @property
    def fps_float(self) -> float:
        return float(self.fps)


def _run(args: list[str]) -> str:
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", creationflags=_NO_WINDOW)
    if p.returncode != 0:
        raise FFmpegError(p.stderr.strip()[-2000:])
    return p.stdout


def _parse_rate(s: str | None) -> Fraction | None:
    if not s or s in ("0/0", "N/A"):
        return None
    try:
        r = Fraction(s)
        return r if r > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def probe(path: str) -> VideoInfo:
    out = _run([ffmpeg_bin("ffprobe"), "-v", "error", "-print_format", "json",
                "-show_streams", "-show_format", path])
    data = json.loads(out)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise FFmpegError("영상 스트림을 찾을 수 없습니다.")
    fps = _parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate")) or Fraction(30)
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0)
    nb = int(v.get("nb_frames") or 0) or int(round(duration * float(fps)))
    return VideoInfo(
        path=path, width=int(v["width"]), height=int(v["height"]), fps=fps, duration=duration,
        nb_frames_est=nb,
        audio_codecs=[s.get("codec_name", "") for s in streams if s.get("codec_type") == "audio"],
        has_subtitles=any(s.get("codec_type") == "subtitle" for s in streams),
    )


class _StderrTail:
    """ffmpeg stderr를 계속 비워서 파이프가 막히지 않게 하고, 마지막 줄만 보관."""

    def __init__(self, stream):
        self.lines: deque[str] = deque(maxlen=40)
        self._t = threading.Thread(target=self._pump, args=(stream,), daemon=True)
        self._t.start()

    def _pump(self, stream):
        for raw in iter(stream.readline, b""):
            self.lines.append(raw.decode("utf-8", "replace").rstrip())

    def text(self) -> str:
        self._t.join(timeout=1)
        return "\n".join(self.lines)


class FrameReader:
    """원본 프레임을 하나도 빠짐없이 순서대로 읽는다 (BGR)."""

    def __init__(self, info: VideoInfo, start_frame: int = 0):
        self.w, self.h = info.width, info.height
        args = [ffmpeg_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "0"]
        if start_frame > 0:  # 미리보기용: 정확한 위치로 이동 (정확도보다 속도가 덜 중요)
            args += ["-ss", f"{max(0.0, start_frame / float(info.fps) - 0.0005):.4f}"]
        args += ["-i", info.path, "-map", "0:v:0", "-an", "-sn", "-dn", "-fps_mode", "passthrough",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
        self.frame_bytes = self.w * self.h * 3
        self.proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=self.frame_bytes * 2, creationflags=_NO_WINDOW)
        self._err = _StderrTail(self.proc.stderr)

    def __iter__(self) -> Iterator[np.ndarray]:
        stdout = self.proc.stdout
        while True:
            buf = bytearray(self.frame_bytes)
            if stdout.readinto(buf) < self.frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
        self.proc.wait()
        if self.proc.returncode not in (0, None) and self.proc.returncode != -15:
            err = self._err.text()
            if err:
                raise FFmpegError(err)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


def read_frame(info: VideoInfo, index: int) -> np.ndarray | None:
    """프레임 하나만 읽는다 (미리보기용)."""
    r = FrameReader(info, index)
    try:
        for f in r:
            return f.copy()
    finally:
        r.close()
    return None


def _video_codec_args(codec: str, q: int) -> list[str]:
    if codec in ("libx264", "libx265"):
        return ["-c:v", codec, "-preset", "medium", "-crf", str(q)]
    if codec in ("h264_nvenc", "hevc_nvenc"):
        return ["-c:v", codec, "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                "-cq", str(q), "-b:v", "0", "-spatial-aq", "1"]
    if codec == "prores_ks":
        return ["-c:v", codec, "-profile:v", "3", "-vendor", "apl0"]
    return ["-c:v", codec]


def _audio_args(container: str, codecs: list[str]) -> list[str]:
    if not codecs:
        return []
    if container == "mkv" or set(codecs) <= {"aac", "mp3", "alac", "ac3", "eac3"}:
        return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", "256k"]


class VideoWriter:
    """처리한 프레임을 stdin으로 받아 원본 오디오와 함께 인코딩. 프레임 수·fps가 원본과 같으므로 싱크 유지."""

    def __init__(self, info: VideoInfo, out_path: str, container: str, codec: str, quality: int):
        self.frame_bytes = info.width * info.height * 3
        pix = "yuv422p10le" if codec == "prores_ks" else "yuv420p"
        args = [ffmpeg_bin("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
                "-framerate", str(info.fps), "-i", "pipe:0", "-i", info.path,
                "-map", "0:v", "-vf", f"format={pix}"]
        if info.audio_codecs:
            args += ["-map", "1:a?"]
        if container == "mkv" and info.has_subtitles:
            args += ["-map", "1:s?", "-c:s", "copy"]
        args += ["-map_metadata", "1", "-map_chapters", "1"]
        args += _video_codec_args(codec, quality)
        if codec == "hevc_nvenc" and container in ("mp4", "mov"):
            args += ["-tag:v", "hvc1"]
        args += _audio_args(container, info.audio_codecs)
        if container in ("mp4", "mov"):
            args += ["-movflags", "+faststart"]
        args += [out_path]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=self.frame_bytes * 2, creationflags=_NO_WINDOW)
        self._err = _StderrTail(self.proc.stderr)

    def write(self, frame: np.ndarray):
        try:
            self.proc.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        except (BrokenPipeError, OSError):
            self.proc.wait()
            raise FFmpegError("인코더가 비정상 종료되었습니다:\n" + self._err.text())

    def finish(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.wait()
        if self.proc.returncode != 0:
            raise FFmpegError("인코딩 실패:\n" + self._err.text())

    def abort(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
