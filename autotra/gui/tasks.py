"""백그라운드 작업 (GUI가 멈추지 않도록 QThread에서 실행)."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..analyzer import Cancelled, analyze
from ..config import Settings
from ..ffmpeg_io import probe
from ..project import Project
from ..renderer import preview_frame, render_video
from ..translator import check_engine, run_all


def gpu_warning() -> str:
    """다른 프로그램이 GPU 메모리를 많이 쓰고 있으면 경고 문구 (메모리가 넘치면 수십 배 느려진다)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "NVIDIA GPU를 찾지 못했습니다. CPU로 처리하면 매우 느립니다."
        free, total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001
        return ""
    if free < 4 * 2 ** 30:
        return (f"주의: GPU 메모리 여유가 {free / 2 ** 30:.1f}GB / {total / 2 ** 30:.0f}GB 뿐입니다. "
                "다른 프로그램(게임, AnimeFlow 더빙, Ollama의 다른 모델 등)이 GPU를 쓰고 있으면 "
                "작업이 크게 느려질 수 있습니다. 가능하면 끄고 실행하세요.")
    return ""


def free_gpu():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class PipelineTask(QThread):
    """분석(글자 찾기) → 번역 → (선택) 영상 출력을 차례로 실행."""

    log = Signal(str)
    stage = Signal(str, str, str)          # 단계 키, 상태(run/done/skip/fail), 설명
    progress = Signal(str, int, int)       # 단계 이름, 완료, 전체 (전체 0 = 진행률 모름)
    status = Signal(dict)                  # 출력 중 속도·남은 시간
    preview = Signal(int, object, object)  # 프레임 번호, 결과, 원본 (BGR)
    project_ready = Signal(object)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, s: Settings, project: Project | None, do_analyze: bool, do_translate: bool,
                 do_render: bool, only: list[int] | None = None):
        super().__init__()
        self.s = s
        self.proj = project
        self.do_analyze, self.do_translate, self.do_render = do_analyze, do_translate, do_render
        self.only = only
        self.cancel = threading.Event()
        self._cur = None

    def stop(self):
        self.cancel.set()

    def _p(self, name: str):
        return lambda d, t: self.progress.emit(name, int(d), int(t))

    def run(self):
        s, log = self.s, self.log.emit
        try:
            info = probe(s.input_path)
            warn = gpu_warning()
            if warn:
                log(warn)
            proj = self.proj
            if self.do_analyze:
                self._begin("find", "글자 찾는 중")
                log(f"입력: {Path(s.input_path).name} · {info.width}x{info.height} · {info.fps_float:.3f}fps · "
                    f"{info.duration:.1f}초")
                self.progress.emit("① 글자 찾기 (OCR AI 준비 중)", 0, 0)
                proj = analyze(info, s, self._p("① 글자 찾기 (OCR · 추적)"), self.cancel, log)
                proj.save()
                free_gpu()      # OCR 모델이 잡고 있던 GPU 메모리를 번역 AI에 양보
                n = len(proj.tracks)
                log(f"찾은 글자 덩어리 {n}개")
                self._end("find", f"{n}개 찾음")
                self.project_ready.emit(proj)
                if n == 0:
                    self.failed.emit("영상에서 글자를 찾지 못했습니다.\n(고급 설정에서 '최소 글자 크기'나 '최소 확신도'를 낮춰 보세요)")
                    return
            else:
                self.stage.emit("find", "skip", "이전 분석 사용")
            proj.target_lang = s.target_lang
            if self.do_translate:
                PreviewTask.release()   # 미리보기용 지우기 AI도 내려서 번역 AI가 GPU에 다 올라가게
                free_gpu()
                err = check_engine(s)
                if err:
                    raise RuntimeError(err)
                self._begin("translate", "")

                def stage_cb(name, d, t):
                    self.stage.emit("translate", "run", name)
                    self.progress.emit(f"② {name}", d, t)
                run_all(proj, s, stage_cb, self.cancel, log, self.only)
                proj.save()
                n = sum(1 for t in proj.tracks if t.dst)
                self._end("translate", f"{n}개 번역")
                self.project_ready.emit(proj)
            else:
                self.stage.emit("translate", "skip", "이전 번역 사용")
            if self.do_render:
                self._begin("render", "")
                self.progress.emit("③ 영상 출력 (AI 모델 준비 중)", 0, 0)
                proj.save()
                stats = render_video(proj, info, s, self._p("③ 영상 출력 (글자 지우기 · 번역문 넣기 · 인코딩)"), log,
                                     self.cancel, status=self.status.emit, preview=self.preview.emit)
                st = stats["stats"]
                log(f"완료! {stats['frames']:,} 프레임, {stats['seconds']:.1f}초 ({stats['fps']:.1f} fps) · "
                    f"지우기: AI {st['ai']} / 매끈한 배경 {st['smooth']} / 재사용 {st['reuse']} / 진짜 배경 {st['plate']}")
                log(f"출력 파일: {s.output_path}")
                self._end("render", f"{stats['seconds']:.0f}초")
                self.done.emit({"rendered": True, **stats})
            else:
                self.done.emit({"rendered": False})
        except Cancelled:
            self._fail("취소됨")
            self.failed.emit("작업을 취소했습니다.")
        except Exception as e:  # noqa: BLE001
            self._fail("오류")
            log(traceback.format_exc())
            self.failed.emit(str(e))

    def _begin(self, key: str, text: str):
        self._cur = key
        self.stage.emit(key, "run", text)

    def _end(self, key: str, text: str):
        self._cur = None
        self.stage.emit(key, "done", text)

    def _fail(self, text: str):
        if self._cur:
            self.stage.emit(self._cur, "fail", text)


class PreviewTask(QThread):
    """프레임 하나를 바꿔 본다 (검토 화면 미리보기). LaMa 모델은 한 번만 불러서 재사용."""

    result = Signal(int, object, object)
    error = Signal(str)
    _lama = None
    _lock = threading.Lock()

    def __init__(self, proj: Project, s: Settings, frame_no: int):
        super().__init__()
        self.proj, self.s, self.f = proj, s, frame_no

    def run(self):
        try:
            with PreviewTask._lock:
                if PreviewTask._lama is None:
                    from ..inpaint import Lama
                    PreviewTask._lama = Lama()
                info = probe(self.s.input_path)
                orig, out = preview_frame(self.proj, info, self.s, self.f, lama=PreviewTask._lama)
            self.result.emit(self.f, orig, out)
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))

    @classmethod
    def release(cls):
        """영상 출력 전에 GPU 메모리를 비운다."""
        with cls._lock:
            if cls._lama is not None:
                cls._lama = None
                import torch
                torch.cuda.empty_cache()


class FuncTask(QThread):
    result = Signal(object)
    error = Signal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        try:
            self.result.emit(self.fn(*self.args))
        except Exception as e:  # noqa: BLE001
            self.error.emit(str(e))
