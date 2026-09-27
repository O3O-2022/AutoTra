"""분석 결과(글자 트랙 목록) 저장·불러오기.

트랙 = 영상 속 같은 자리에 같은 글자가 계속 보이는 구간 하나 (여러 줄이면 한 문단 단위).
cache/<영상 이름>/project.json + crops/t<번호>.png(대표 장면의 글자 주변) + ctx/t<번호>.jpg(전체 화면 축소본)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import CACHE_DIR
from .textgeom import as_quad, bbox_of


@dataclass
class Track:
    id: int
    start: int                                  # 첫 프레임 (포함)
    end: int                                    # 마지막 프레임 (포함)
    keys: list = field(default_factory=list)    # [(프레임, [줄 사각형 4x2 목록])], 움직이는 글자는 여러 개
    cands: dict = field(default_factory=dict)   # OCR 결과 후보 → 확신도 합
    ref_frame: int = 0                          # 대표 장면 (가장 선명하게 읽힌 프레임)
    ref_rect: list = field(default_factory=list)  # 대표 장면에서 잘라 둔 영역 [x0, y0, x1, y1]
    ref_conf: float = 0.0
    moving: bool = False
    style: dict = field(default_factory=dict)   # 글자색·테두리·굵기 (textgeom.TextStyle.to_json)
    ocr_text: str = ""                          # OCR이 읽은 글자
    ocr_conf: float = 0.0                       # OCR 확신도 (그 글자로 읽힌 검사들의 평균)
    src: str = ""                               # 확정된 원문 (AI가 이미지로 확인·수정)
    dst: str = ""                               # 번역
    kind: str = ""                              # caption | sign | title | ui | credit | logo | other
    note: str = ""                              # AI 메모 (장면 설명 등)
    enabled: bool = True                        # 바꿔 넣을지
    bold: bool | None = None                    # None = 원본 굵기 추정값 사용
    align: str = ""                             # "" = 자동

    def lines_at(self, f: int) -> list[np.ndarray]:
        """프레임 f에서의 줄 사각형들 (키 사이는 직선 보간)."""
        keys = self.keys
        if len(keys) == 1 or f <= keys[0][0]:
            return [as_quad(q) for q in keys[0][1]]
        if f >= keys[-1][0]:
            return [as_quad(q) for q in keys[-1][1]]
        for (f0, l0), (f1, l1) in zip(keys, keys[1:]):
            if f0 <= f <= f1:
                if len(l0) != len(l1):
                    return [as_quad(q) for q in (l0 if f - f0 < f1 - f else l1)]
                a = (f - f0) / max(1, f1 - f0)
                return [as_quad(q0) * (1 - a) + as_quad(q1) * a for q0, q1 in zip(l0, l1)]
        return [as_quad(q) for q in keys[-1][1]]

    def ref_lines(self) -> list[np.ndarray]:
        return self.lines_at(self.ref_frame)

    @property
    def text(self) -> str:
        return self.src or self.ocr_text

    @property
    def n_lines(self) -> int:
        return len(self.keys[0][1]) if self.keys else 1

    def bbox(self):
        return bbox_of(self.ref_lines())

    def to_json(self) -> dict:
        d = asdict(self)
        d["keys"] = [[int(f), [np.round(as_quad(q), 2).tolist() for q in lines]] for f, lines in self.keys]
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Track":
        known = set(cls.__dataclass_fields__)
        t = cls(**{k: v for k, v in d.items() if k in known})
        t.keys = [(int(f), [as_quad(q) for q in lines]) for f, lines in t.keys]
        return t


@dataclass
class Project:
    video: str
    width: int
    height: int
    fps: float
    n_frames: int
    source_lang: str
    target_lang: str
    tracks: list[Track] = field(default_factory=list)
    cuts: list[int] = field(default_factory=list)       # 장면 전환이 시작되는 프레임
    video_size: int = 0
    video_mtime: float = 0.0
    translated_with: str = ""

    # ------------------------------------------------------------------ 경로
    @staticmethod
    def dir_for(video: str) -> Path:
        # Windows는 폴더 이름 끝의 공백·점을 지워버리므로 잘라낸 뒤 끝을 정리한다
        stem = re.sub(r'[<>:"/\\|?*]+', "_", Path(video).stem)[:80].rstrip(" .") or "video"
        return CACHE_DIR / stem

    @property
    def dir(self) -> Path:
        return self.dir_for(self.video)

    def crop_path(self, tid: int) -> Path:
        return self.dir / "crops" / f"t{tid}.png"

    def ctx_path(self, tid: int) -> Path:
        return self.dir / "ctx" / f"t{tid}.jpg"

    def load_crop(self, tid: int) -> np.ndarray | None:
        p = self.crop_path(tid)
        if not p.exists():
            return None
        return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)

    # ------------------------------------------------------------------ 저장
    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        d["tracks"] = [t.to_json() for t in self.tracks]
        tmp = self.dir / "project.json.tmp"
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.dir / "project.json")

    @classmethod
    def load(cls, video: str) -> "Project | None":
        p = cls.dir_for(video) / "project.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        tracks = [Track.from_json(t) for t in d.pop("tracks", [])]
        known = set(cls.__dataclass_fields__)
        proj = cls(**{k: v for k, v in d.items() if k in known})
        proj.tracks = tracks
        return proj

    def matches_file(self) -> bool:
        """저장된 분석이 지금의 영상 파일과 같은 파일에서 나온 것인지."""
        p = Path(self.video)
        if not p.exists():
            return False
        st = p.stat()
        return st.st_size == self.video_size and abs(st.st_mtime - self.video_mtime) < 2


def write_image(path: Path, img: np.ndarray, ext: str = ".png", quality: int = 90):
    """한글 경로에도 저장되도록 imencode 사용."""
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(str(path))
