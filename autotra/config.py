"""경로 및 작업 설정."""
from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FFMPEG_DIR = ROOT / "tools" / "ffmpeg"
MODEL_DIR = ROOT / "models"
LAMA_MODEL = MODEL_DIR / "big-lama.pt"
OCR_MODEL_DIR = MODEL_DIR / "easyocr"
CACHE_DIR = ROOT / "cache"
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    """프로젝트 tools/ffmpeg 우선, 없으면 PATH에서 찾는다."""
    local = FFMPEG_DIR / f"{name}.exe"
    if local.exists():
        return str(local)
    return shutil.which(name) or name


# (표시 이름, EasyOCR 언어 목록). EasyOCR은 한·중·일 언어를 영어와만 함께 쓸 수 있다.
SOURCE_LANGS: dict[str, tuple[str, list[str]]] = {
    "en": ("영어", ["en"]),
    "ja": ("일본어", ["ja", "en"]),
    "zh": ("중국어 (간체)", ["ch_sim", "en"]),
    "zh-tw": ("중국어 (번체)", ["ch_tra", "en"]),
    "ko": ("한국어", ["ko", "en"]),
    "fr": ("프랑스어", ["fr", "en"]),
    "de": ("독일어", ["de", "en"]),
    "es": ("스페인어", ["es", "en"]),
    "ru": ("러시아어", ["ru", "en"]),
}

# (표시 이름, 번역 프롬프트에 쓰는 이름)
TARGET_LANGS: dict[str, tuple[str, str]] = {
    "ko": ("한국어", "Korean"),
    "en": ("영어", "English"),
    "ja": ("일본어", "Japanese"),
    "zh": ("중국어 (간체)", "Simplified Chinese"),
}

# 번역 언어별 기본 글꼴 (보통, 굵게)
DEFAULT_FONTS: dict[str, tuple[str, str]] = {
    "ko": ("malgun.ttf", "malgunbd.ttf"),
    "en": ("segoeui.ttf", "segoeuib.ttf"),
    "ja": ("YuGothM.ttc", "YuGothB.ttc"),
    "zh": ("msyh.ttc", "msyhbd.ttc"),
}

# 번역 엔진: (표시 이름, 설명)
ENGINES = {
    "ollama": "로컬 AI (Ollama · 무료, 이 PC에서 실행)",
    "claude": "Claude API (가장 자연스러운 번역 · API 키 필요, 유료)",
}
CLAUDE_MODEL = "claude-opus-5"


def font_path(name: str) -> str:
    """글꼴 파일 이름 또는 경로 → 실제 경로. 없으면 맑은 고딕."""
    p = Path(name)
    if p.is_file():
        return str(p)
    q = FONT_DIR / name
    if q.is_file():
        return str(q)
    return str(FONT_DIR / "malgun.ttf")


# (표시 이름, ffmpeg 인코더) - 컨테이너별 선택 가능한 비디오 코덱
CODECS: dict[str, list[tuple[str, str]]] = {
    "mp4": [
        ("H.264 · NVIDIA GPU (빠름)", "h264_nvenc"),
        ("H.265/HEVC · NVIDIA GPU (고효율)", "hevc_nvenc"),
        ("H.264 · CPU x264 (호환성 최고)", "libx264"),
    ],
    "mkv": [
        ("H.264 · NVIDIA GPU (빠름)", "h264_nvenc"),
        ("H.265/HEVC · NVIDIA GPU (고효율)", "hevc_nvenc"),
        ("H.264 · CPU x264", "libx264"),
    ],
    "mov": [
        ("ProRes 422 HQ (편집용, 대용량)", "prores_ks"),
        ("H.264 · CPU x264", "libx264"),
    ],
}

CONTAINER_LABELS = {
    "mp4": "MP4 (가장 범용)",
    "mkv": "MKV (자막·다중 오디오 보존)",
    "mov": "MOV (편집 프로그램용)",
}


@dataclass
class Settings:
    input_path: str = ""
    output_path: str = ""

    # 언어
    source_lang: str = "en"
    target_lang: str = "ko"

    # 글자 찾기 (OCR)
    sample_sec: float = 0.2          # 이 간격마다 글자를 찾는다 (장면 전환 때는 바로)
    min_text_px: int = 12            # 이보다 작은 글자는 무시 (원본 해상도 기준 글자 높이)
    min_conf: float = 0.6            # OCR 확신도가 이보다 낮은 글자는 무시
    min_duration_sec: float = 0.3    # 이보다 짧게 나오는 글자는 무시
    ocr_max_side: int = 1920         # 4K 영상은 이 크기로 줄여서 글자를 찾는다

    # 번역
    engine: str = "ollama"           # ollama | claude
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_llm: str = "exaone3.5:7.8b"   # LG 한국어 특화 모델 (GPU 약 5GB)
    ollama_vlm: str = "qwen2.5vl:7b"
    claude_model: str = CLAUDE_MODEL
    api_key: str = ""                # 비어 있으면 환경변수 ANTHROPIC_API_KEY
    ai_read_check: bool = True       # 비전 AI가 글자 이미지를 직접 보고 OCR 오류를 고침
    review_pass: bool = True         # 번역 후 한 번 더 검수
    glossary: str = ""               # 사용자 용어집 (한 줄에 '원문 = 번역')

    # 글자 그리기
    font_regular: str = ""           # 비어 있으면 번역 언어 기본 글꼴
    font_bold: str = ""
    size_scale: float = 1.0          # 글자 크기 보정 (1.0 = 원본과 같은 높이)

    # 출력
    container: str = "mp4"
    video_codec: str = "h264_nvenc"
    quality: int = 18                # CRF/CQ: 낮을수록 고화질

    settings_version: int = 2        # 저장된 설정 파일 형식 (기본값이 바뀌면 올린다)

    def fonts(self) -> tuple[str, str]:
        reg, bold = DEFAULT_FONTS.get(self.target_lang, DEFAULT_FONTS["ko"])
        return font_path(self.font_regular or reg), font_path(self.font_bold or self.font_regular or bold)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("api_key", None)       # 키는 설정 파일에 남기지 않는다
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        known = set(cls.__dataclass_fields__)
        d = {k: v for k, v in d.items() if k in known}
        # 버전 1(처음 배포)에서 저장된 값 중 기본값이 바뀐 것은 새 기본값으로
        if int(d.get("settings_version", 1)) < 2:
            for k in ("min_conf", "ollama_llm"):
                d.pop(k, None)
            d["settings_version"] = 2
        return cls(**d)
