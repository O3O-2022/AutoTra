"""② AI 번역: 원문 확인(비전 AI) → 영상 전체 문맥으로 번역 → 감수.

엔진
- ollama : 로컬 (qwen2.5vl:7b 로 글자 이미지 확인, exaone3.5:7.8b(한국어 특화) 로 번역·감수)
- claude : Claude API (이미지 확인·번역 모두 Claude, 가장 자연스러움)

번역은 JSON 대신 "[번호] 번역문" 줄 형식으로 주고받는다.
작은 로컬 모델은 JSON 예시를 그대로 베끼는 일이 잦지만 번호 줄 형식은 잘 지킨다.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Callable

import cv2
import numpy as np

from .analyzer import Cancelled, text_sim
from .config import SOURCE_LANGS, TARGET_LANGS, Settings
from .project import Project, Track
from .textgeom import block_frame, quad_height

KINDS = ["caption", "sign", "title", "ui", "credit", "logo", "other"]
KIND_KO = {"caption": "자막", "sign": "표지판", "title": "제목", "ui": "화면 UI", "credit": "크레딧",
           "logo": "로고", "other": "기타", "": "기타"}
NET_ERRORS = (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, RuntimeError)


# ------------------------------------------------------------------ 공통 도우미
def _jpeg_b64(img: np.ndarray, q: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf.tobytes()).decode()


def text_crop(proj: Project, t: Track, min_h: int = 48) -> np.ndarray | None:
    """글자 주변만 잘라 글자 높이 min_h px 이상으로 키운 이미지 (AI 확인·목록 미리보기용)."""
    crop = proj.load_crop(t.id)
    if crop is None:
        return None
    x0, y0 = t.ref_rect[0], t.ref_rect[1]
    lines = [q - np.float32([x0, y0]) for q in t.ref_lines()]
    pts = np.concatenate(lines)
    h = float(np.median([quad_height(q) for q in lines]))
    pad = int(h * 0.5)
    a0, b0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
    a1, b1 = min(crop.shape[1], int(pts[:, 0].max()) + pad), min(crop.shape[0], int(pts[:, 1].max()) + pad)
    c = np.ascontiguousarray(crop[b0:b1, a0:a1])
    s = min(max(1.0, min_h / max(h, 1)), 1600 / max(c.shape[1], 1))
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1.01 else c


def fit_hint(t: Track) -> tuple[int, int]:
    """같은 글자 크기로 들어갈 대략적인 (한 줄 글자 수, 줄 수)."""
    bf = block_frame(t.ref_lines())
    ink = bf.line_h * float(t.style.get("ink_ratio", 0.8) or 0.8)
    return max(2, int(bf.width * 1.1 / max(ink * 1.05, 1))), bf.n_lines


def parse_glossary(text: str) -> dict[str, str]:
    out = {}
    for line in (text or "").splitlines():
        for sep in ("=", "→", "->", "\t"):
            if sep in line:
                a, b = line.split(sep, 1)
                if a.strip() and b.strip():
                    out[a.strip()] = b.strip()
                break
    return out


def _fmt_time(sec: float) -> str:
    m, s = divmod(max(0.0, sec), 60)
    return f"{int(m):02d}:{s:04.1f}"


def _one_line(text: str) -> str:
    return " / ".join(p.strip() for p in text.split("\n") if p.strip())


_LABELS = set(KIND_KO.values()) | set(KINDS) | {"자막/대사", "표지판·간판", "UI"}


def parse_numbered(answer: str, ids: set[int]) -> dict[int, str]:
    """AI 답변에서 '[번호] 번역문'을 뽑는다. 굵게 표시(**)·종류 이름 줄·설명 줄이 섞여 있어도 견딘다."""
    text = answer.replace("**", "").replace("__", "")
    parts = re.split(r"\[(\d+)\]", text)
    out: dict[int, str] = {}
    for k in range(1, len(parts) - 1, 2):
        i = int(parts[k])
        if i not in ids or i in out:
            continue
        lines = [ln.strip(" \t:-–—|>") for ln in parts[k + 1].splitlines()]
        lines = [ln for ln in lines if ln]
        # 첫 줄이 종류 이름뿐이면(예: '표지판') 버린다
        while len(lines) > 1 and lines[0] in _LABELS:
            lines = lines[1:]
        if not lines:
            continue
        val = lines[0]
        # 입력 줄을 그대로 따라 쓴 경우 ('자막 | 00:01.0 | 원문 | 칸 …') → 마지막 칸
        if "|" in val:
            cells = [c.strip() for c in val.split("|") if c.strip() and not c.strip().startswith(("칸", "장면"))]
            val = cells[-1] if cells else ""
        val = re.sub(r"^(최종\s*번역|번역문?|final\s+translation|translation)\s*[:：]?\s*", "", val, flags=re.I)
        if "→" in val:                     # '원문 → 번역' 식으로 쓴 경우 마지막 것
            val = val.rsplit("→", 1)[1]
        val = val.strip().strip('"“”\'')
        if val:
            out[i] = val.replace(" / ", "\n").replace(" /", "\n").replace("/ ", "\n")
    return out


# ------------------------------------------------------------------ 프롬프트
READ_PROMPT = """You are checking OCR results for on-screen text in a video frame.
Image 1: close-up of ONE text element (upscaled). Image 2: the whole frame, the element is marked with a red box.
OCR read: {ocr}

Tasks:
1. "text": the exact text as written in image 1 (fix OCR mistakes, keep line breaks as \\n, keep original case and punctuation).
   If the OCR is already correct, repeat it exactly.
2. "type": one of caption (subtitle/dialogue/narration), sign (signboard, label, poster, screen inside the scene),
   title (title card, chapter, episode name), ui (game/app interface, buttons, menus), credit (names in credits),
   logo (brand logo, channel watermark), other.
3. "translate": false only for logos, brand names, channel watermarks, pure numbers/codes.
   "real": false if image 1 is NOT actually readable text (a texture, hair, pattern, object edge mistaken for letters).
4. "scene": one short English sentence about the scene/context that helps a translator (who is speaking, what the sign is for, mood).
Reply ONLY with JSON: {{"text": "...", "type": "...", "translate": true, "real": true, "scene": "..."}}"""

SYSTEM_KO = """너는 한국 최고의 영상 현지화 번역가다. {src} 화면 글자를 한국 시청자가 보기에 가장 자연스러운 한국어로 옮긴다.
규칙:
- 번역투 금지: '당신', '그것은', '~하는 것이다', 직역식 수동태를 쓰지 말고 한국 콘텐츠에서 실제로 쓰는 말로.
- 자막: 실제 한국어 자막처럼 자연스러운 구어체. 앞뒤 대사로 관계를 추론해 반말/존댓말을 정하고, 같은 인물은 끝까지 통일. 문장 끝 마침표는 찍지 않는다.
- 표지판: 한국에 실제로 붙어 있는 문구로, 명사형으로 짧게 (예: PUSH → 미세요, NO PARKING → 주차 금지).
- 제목: 한국 개봉·방영 제목처럼 간결하게. 작품명은 한국 공식 표기(없으면 음역)로 쓰고, 회차는 '시즌 2 제5화'처럼.
- 화면 UI·버튼: 한국어판 앱·게임·유튜브의 표준 문구 (예: Settings → 설정).
- (예) 안의 문구는 설명용일 뿐이다. 원문에 없는 단어를 예시에서 가져다 쓰지 않는다.
- 원문이 여러 줄이면 모든 줄을 빠짐없이 번역한다 (작품명 줄을 빼지 말 것).
- 크레딧: 직함만 번역하고 사람 이름은 원문 그대로. 널리 알려진 브랜드·로고는 원문 그대로.
- 사람 이름·고유명사는 한국 표기 관례대로 음역하고 전체에서 통일.
- 뜻을 더하거나 빼지 않는다. 숫자·단위는 유지.
- 원문의 ' / '는 줄바꿈이다. 번역도 비슷한 위치에서 ' / '로 나눈다.
- 칸 = 같은 글자 크기로 들어가는 (한 줄 글자 수 x 줄 수). 되도록 넘지 않게 짧게.
{glossary}출력: 번역할 항목마다 한 줄씩 "[번호] 번역문" 형식으로만 쓴다. 종류 이름·설명·따옴표는 쓰지 않는다."""

SYSTEM_OTHER = """You are a top professional video localization translator ({src} → {tgt}).
Rules:
- Natural, idiomatic {tgt} as a professional localizer would write it — never literal word-for-word.
- Captions/dialogue: natural spoken style, consistent tone per speaker. Signs: the wording used on real signs in {tgt}-speaking countries.
- Titles: concise and stylish. UI: the standard terms of {tgt} versions of games/apps. Credits: translate job titles only.
- Keep meaning, numbers and units. ' / ' in the source is a line break — break at a similar place with ' / '.
- "fit" = about (characters per line x lines) that fit at the same font size; stay within it when possible.
{glossary}Output: one line per item to translate, exactly "[id] translation". No labels, notes or quotes."""

USER_TRANSLATE = """영상 속 화면 글자 전체 목록이다 (시간순). '(참고)' 표시 줄은 문맥 참고용이니 번역하지 말고, 나머지 모든 번호를 번역해라.

{rows}"""

REVIEW_KO = """너는 한국어 영상 현지화 감수자다. 아래 각 줄은 "[번호] 종류 | 원문 → 번역"이다. 모든 줄을 검사해서 최종 번역을 써라.
1) 원문과 뜻이 다르거나 빠진 부분이 있으면 바로잡는다
2) 번역투·직역·어색한 문장('당신', '그것은' 등)은 한국 원어민이 실제로 쓰는 문장으로 (자막은 구어체, 표지판은 표지 문구, UI는 표준 UI 문구)
3) 같은 이름·용어·말투는 전체에서 통일
4) 칸(한 줄 글자 수 x 줄 수)을 크게 넘을 때만 표현을 다듬어 짧게. 원문의 뜻·감정은 절대 빼지 않는다 (1번이 가장 우선)
5) 이미 좋은 번역은 한 글자도 바꾸지 말고 그대로 쓴다
출력: 모든 번호에 대해 한 줄씩 "[번호] 최종 번역" 형식으로만 쓴다. 설명은 쓰지 않는다.

{rows}"""

REVIEW_OTHER = """You are a {tgt} localization reviewer. Each line is "[id] type | source → translation".
Fix meaning errors, literal/unnatural phrasing, inconsistent names/terms and overly long lines (see fit). Keep good ones as they are.
Output one line per id: "[id] final translation". No notes.

{rows}"""


# ------------------------------------------------------------------ 엔진
class Engine:
    name = ""

    def read(self, crop_b64: str, ctx_b64: str, ocr: str) -> dict:
        raise NotImplementedError

    def chat(self, system: str, user: str, temperature: float = 0.3) -> str:
        raise NotImplementedError

    def close(self):
        pass


READ_SCHEMA = {"type": "object", "additionalProperties": False,
               "required": ["text", "type", "translate", "real", "scene"],
               "properties": {"text": {"type": "string"}, "type": {"type": "string", "enum": KINDS},
                              "translate": {"type": "boolean"}, "real": {"type": "boolean"},
                              "scene": {"type": "string"}}}


class OllamaEngine(Engine):
    def __init__(self, s: Settings):
        self.url = s.ollama_url.rstrip("/")
        self.llm, self.vlm = s.ollama_llm, s.ollama_vlm
        self.name = self.llm
        self._vlm_warm = False

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def read(self, crop_b64, ctx_b64, ocr):
        body = {"model": self.vlm, "stream": False, "format": READ_SCHEMA, "keep_alive": "10m",
                "options": {"temperature": 0.1, "num_predict": 300},
                "messages": [{"role": "user", "content": READ_PROMPT.format(ocr=json.dumps(ocr, ensure_ascii=False)),
                              "images": [crop_b64, ctx_b64]}]}
        # 첫 요청은 모델을 GPU에 올리느라 오래 걸리지만, 그 뒤로 1분 넘게 걸리면 GPU가 모자라 CPU로 넘친 것
        timeout = 60 if self._vlm_warm else 240
        ans = json.loads(self._post("/api/chat", body, timeout)["message"]["content"])
        self._vlm_warm = True
        return ans

    def chat(self, system, user, temperature=0.3):
        body = {"model": self.llm, "stream": False, "keep_alive": "10m",
                "options": {"temperature": temperature, "num_ctx": 8192},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        return self._post("/api/chat", body, 600)["message"]["content"]

    def unload(self, model: str):
        try:
            self._post("/api/generate", {"model": model, "keep_alive": 0}, 30)
        except (OSError, ValueError):
            pass

    def close(self):
        # 글자 지우기·렌더링에 GPU 메모리를 양보
        self.unload(self.vlm)
        self.unload(self.llm)


class ClaudeEngine(Engine):
    def __init__(self, s: Settings):
        import anthropic

        key = s.api_key or os.environ.get("ANTHROPIC_API_KEY") or None
        self.client = anthropic.Anthropic(api_key=key, max_retries=4, timeout=600)
        self.model = self.name = s.claude_model

    def _call(self, system: str, content, effort: str, schema: dict | None = None,
              max_tokens: int = 16000) -> str:
        import anthropic

        oc = {"effort": effort}
        if schema:
            oc["format"] = {"type": "json_schema", "schema": schema}
        try:
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                thinking={"type": "adaptive"}, output_config=oc,
                system=system, messages=[{"role": "user", "content": content}],
            )
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Claude API 키가 올바르지 않습니다. 설정의 API 키를 확인하세요.") from e
        except anthropic.PermissionDeniedError as e:
            raise RuntimeError(f"Claude API 권한 오류: {e.message}") from e
        except anthropic.NotFoundError as e:
            raise RuntimeError(f"Claude 모델을 찾을 수 없습니다 ({self.model}).") from e
        except anthropic.RateLimitError as e:
            raise RuntimeError("Claude API 사용량 한도에 걸렸습니다. 잠시 후 다시 시도하세요.") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API 오류 ({e.status_code}): {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("Claude API에 연결할 수 없습니다. 인터넷 연결을 확인하세요.") from e
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude가 이 요청을 거절했습니다.")
        return "".join(b.text for b in resp.content if b.type == "text")

    def read(self, crop_b64, ctx_b64, ocr):
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": crop_b64}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": ctx_b64}},
            {"type": "text", "text": READ_PROMPT.format(ocr=json.dumps(ocr, ensure_ascii=False))},
        ]
        return json.loads(self._call("", content, "low", READ_SCHEMA, 4000))

    def chat(self, system, user, temperature=0.3):
        return self._call(system, user, "high", None, 32000)


def make_engine(s: Settings) -> Engine:
    return ClaudeEngine(s) if s.engine == "claude" else OllamaEngine(s)


def ollama_models(url: str) -> list[str]:
    with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=3) as r:
        return [m["name"] for m in json.loads(r.read()).get("models", [])]


def ollama_busy(s: Settings) -> str:
    """다른 프로그램이 Ollama에 큰 모델을 올려 두었으면 안내 문구 (그동안 번역이 기다리게 됨)."""
    try:
        with urllib.request.urlopen(s.ollama_url.rstrip("/") + "/api/ps", timeout=3) as r:
            loaded = json.loads(r.read()).get("models", [])
    except (OSError, ValueError):
        return ""
    others = [m for m in loaded if m.get("name") not in (s.ollama_llm, s.ollama_vlm)]
    if not others:
        return ""
    names = ", ".join(f"{m['name']} ({m.get('size_vram', 0) / 2 ** 30:.0f}GB)" for m in others)
    return (f"참고: 다른 프로그램이 Ollama에서 {names} 를 쓰고 있습니다. "
            "그 작업이 끝날 때까지 번역이 느리거나 기다릴 수 있습니다.")


def check_engine(s: Settings) -> str:
    """번역 엔진이 준비됐는지 확인. 문제가 있으면 설명을, 괜찮으면 빈 문자열."""
    if s.engine == "claude":
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return "anthropic 라이브러리가 없습니다. setup.bat 을 다시 실행하세요."
        if not (s.api_key or os.environ.get("ANTHROPIC_API_KEY")):
            return "Claude API 키가 없습니다. 설정에 키를 넣거나 ANTHROPIC_API_KEY 환경변수를 설정하세요."
        return ""
    try:
        names = ollama_models(s.ollama_url)
    except (OSError, ValueError):
        return "Ollama가 실행 중이 아닙니다. Ollama를 켜고 다시 시도하세요."
    miss = [m for m in (s.ollama_llm, s.ollama_vlm if s.ai_read_check else None) if m and m not in names]
    if miss:
        return "Ollama에 모델이 없습니다: " + ", ".join(miss) + "\n(명령 프롬프트에서  ollama pull 모델이름)"
    return ""


# ------------------------------------------------------------------ 검사·정리
_SCRIPT = {
    "ko": re.compile(r"[가-힣]"),
    "ja": re.compile(r"[぀-ヿ一-鿿]"),
    "zh": re.compile(r"[一-鿿]"),
    "en": re.compile(r"[A-Za-z]"),
}
_FOREIGN = {  # 번역 언어에 나오면 안 되는 문자 (로컬 모델이 중국어로 답하는 경우 등)
    "ko": re.compile(r"[぀-ヿ一-鿿]"),
    "en": re.compile(r"[぀-ヿ一-鿿가-힣]"),
}


_EXAMPLES = {"PUSH": "미세요", "NO PARKING": "주차 금지"}   # 프롬프트 예시 (베꼈는지 검사용)


def valid_translation(t: Track, tr: str, lang: str) -> bool:
    """번역 결과가 목표 언어로 쓰였는지, 프롬프트 예시를 베끼거나 줄을 빠뜨리지 않았는지 검사."""
    for src, dst in _EXAMPLES.items():
        if dst in tr and src.lower() not in t.text.lower():
            return False                 # 원문과 상관없는 예시 문구를 베낌
    src_lines = [ln for ln in t.text.split("\n") if ln.strip()]
    if len(src_lines) >= 2 and "\n" not in tr.strip() and len(tr) < 0.35 * len(t.text):
        return False                     # 여러 줄 원문인데 한 줄만 짧게 번역 (줄 누락)
    bad = _FOREIGN.get(lang)
    if bad and bad.search(tr):
        return False
    want = _SCRIPT.get(lang)
    if want and not want.search(tr) and re.search(r"[^\W\d_]", t.text) and t.kind not in ("logo", "credit"):
        return False                     # 원문 그대로 돌려준 경우
    return True


def tidy(t: Track, tr: str, lang: str) -> str:
    """관례 정리: 한국어는 문장 끝 마침표를 찍지 않는다 (말줄임표는 유지). 줄 앞뒤 공백 제거."""
    lines = [ln.strip() for ln in tr.split("\n")]
    if lang == "ko" and t.kind != "credit":
        lines = [re.sub(r"(?<!\.)\.$", "", ln) for ln in lines]
    return "\n".join(ln for ln in lines if ln)


# ------------------------------------------------------------------ 단계별 실행
def _needs_read_check(t: Track) -> bool:
    """비전 AI 확인이 필요한 글자만: OCR이 확신하는 긴 문장(자막 등)은 건너뛴다 (확인 시간 절약)."""
    return not (t.ocr_conf >= 0.97 and len(t.ocr_text) >= 16 and t.kind == "caption")


def _apply_read(t: Track, ans: dict):
    txt = str(ans.get("text", "")).replace("\\n", "\n").strip()
    # AI가 엉뚱한 글자를 지어낸 경우를 막는다: OCR과 어느 정도 비슷할 때만 받아들임
    t.src = txt if txt and text_sim(txt, t.ocr_text) >= 0.5 else t.ocr_text
    kind = str(ans.get("type", "other")).lower()
    t.kind = kind if kind in KINDS else (t.kind or "other")
    t.note = str(ans.get("scene", ""))[:200]
    # 로컬 비전 AI는 '번역 여부'를 자주 틀리게 답해서, 로고·무늬일 때만 기본으로 끈다
    if ans.get("real") is False and t.enabled:
        t.enabled = False
        t.note = ("[글자가 아닌 무늬로 보여 끔] " + t.note)[:200]
    elif t.kind == "logo" and t.enabled:
        t.enabled = False
        t.note = ("[로고라서 번역 안 함] " + t.note)[:200]


def read_check(proj: Project, eng: Engine, progress=None, cancel=None, log=print, only: list[int] | None = None):
    """비전 AI가 글자 이미지를 직접 보고 OCR 오류를 고치고 종류·장면을 적는다.

    같은 글자(예: 여러 번 나오는 지도 라벨)는 한 번만 확인하고 결과를 나눠 쓴다.
    """
    from .analyzer import norm_text

    pool = [t for t in proj.tracks if only is None or t.id in only]
    targets = [t for t in pool if only is not None or _needs_read_check(t)]
    skipped = len(pool) - len(targets)
    groups: dict[str, list[Track]] = {}
    for t in targets:
        groups.setdefault(norm_text(t.ocr_text) or f"#{t.id}", []).append(t)
    if skipped or len(groups) < len(targets):
        log(f"  확인할 글자 {len(groups)}종류 (같은 글자 {len(targets) - len(groups)}개는 결과 공유, "
            f"확실한 자막 {skipped}개는 건너뜀)")
    fails = done = 0
    for k, (key, members) in enumerate(groups.items()):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        rep = max(members, key=lambda t: t.ref_conf)
        crop = text_crop(proj, rep)
        cp = proj.ctx_path(rep.id)
        ctx = cv2.imdecode(np.fromfile(str(cp), np.uint8), cv2.IMREAD_COLOR) if cp.exists() else None
        if crop is None or ctx is None:
            continue
        try:
            ans = eng.read(_jpeg_b64(crop), _jpeg_b64(ctx, 85), rep.ocr_text)
            fails = 0
        except NET_ERRORS as e:
            fails += 1
            log(f"  글자 {rep.id + 1}: 이미지 확인 실패 ({e})")
            if fails >= 2:
                log("비전 AI가 연달아 응답하지 않아 나머지 이미지 확인을 건너뜁니다 (OCR 결과 그대로 사용).")
                break
            continue
        for t in members:
            _apply_read(t, ans)
        done += 1
        if progress:
            progress(k + 1, len(groups))
    for t in pool:
        t.src = t.src or t.ocr_text


def _row(proj: Project, t: Track, ref: bool = False, with_dst: bool = False) -> str:
    c, n = fit_hint(t)
    r = f"[{t.id}] {KIND_KO.get(t.kind, '기타')} | {_fmt_time(t.start / proj.fps)} | {_one_line(t.text)} | 칸 {c}x{n}"
    if t.note and not ref:
        r += f" | 장면: {t.note}"
    if ref:
        r = "(참고) " + r + (f" → {_one_line(t.dst)}" if t.dst else "")
    return r


def _systems(proj: Project, s: Settings) -> tuple[str, str]:
    src_name = SOURCE_LANGS.get(proj.source_lang, (proj.source_lang,))[0]
    tgt_en = TARGET_LANGS.get(proj.target_lang, ("", "Korean"))[1]
    gl = parse_glossary(s.glossary)
    if proj.target_lang == "ko":
        g = ("- 용어집 (반드시 이대로):\n" + "\n".join(f"  {a} = {b}" for a, b in gl.items()) + "\n") if gl else ""
        return SYSTEM_KO.format(src=src_name, glossary=g), tgt_en
    g = ("- Glossary (use exactly):\n" + "\n".join(f"  {a} = {b}" for a, b in gl.items()) + "\n") if gl else ""
    return SYSTEM_OTHER.format(src=src_name, tgt=tgt_en, glossary=g), tgt_en


def translate(proj: Project, s: Settings, eng: Engine, progress=None, cancel=None, log=print,
              only: list[int] | None = None):
    from .analyzer import norm_text

    system, tgt_en = _systems(proj, s)
    all_items = [t for t in proj.tracks if t.text.strip()]
    # 꺼진 글자(로고 등)는 번역하지 않는다 (문맥 참고로만 보여줌). 직접 고른 줄은 꺼져 있어도 번역
    targets = [t for t in all_items if (t.id in only if only is not None else t.enabled)]
    if not targets:
        return
    # 같은 원문(여러 번 나오는 라벨 등)은 한 번만 번역해서 모두에 똑같이 쓴다 → 빠르고 용어도 통일
    groups: dict[str, list[Track]] = {}
    for t in targets:
        groups.setdefault(norm_text(t.text) or f"#{t.id}", []).append(t)
    reps = [g[0] for g in groups.values()]
    if len(reps) < len(targets):
        log(f"  번역할 글자 {len(targets)}개 → 서로 다른 문장 {len(reps)}개")

    def assign(rep: Track, tr: str):
        for t in groups[norm_text(rep.text) or f"#{rep.id}"]:
            t.dst = tidy(t, tr, proj.target_lang)

    B = 60 if isinstance(eng, ClaudeEngine) else 20
    done = 0
    rep_ids = {t.id for t in reps}
    for b0 in range(0, len(reps), B):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        chunk = reps[b0:b0 + B]
        ids = {t.id for t in chunk}
        lo, hi = chunk[0].start - proj.fps * 45, chunk[-1].start + proj.fps * 45
        rows = [_row(proj, t, ref=t.id not in ids) for t in all_items
                if t.id in ids or (lo <= t.start <= hi and t.id not in rep_ids)]
        try:
            ans = eng.chat(system, USER_TRANSLATE.format(rows="\n".join(rows)), 0.3)
        except NET_ERRORS as e:
            log(f"  번역 요청 실패: {e}")
            ans = ""
        got = parse_numbered(ans, ids)
        for t in chunk:
            tr = got.get(t.id, "")
            if tr and valid_translation(t, tr, proj.target_lang):
                assign(t, tr)
            else:
                t.dst = ""
        done += len(chunk)
        if progress:
            progress(done, len(reps))
    # 빠졌거나 잘못된(다른 언어·원문 그대로·예시 베낌·줄 누락) 번역은 5개씩 묶어 다시 (하나씩보다 빠름)
    retry = [t for t in reps if not t.dst]
    if retry:
        log(f"번역이 빠졌거나 잘못된 문장 {len(retry)}개 → 다시 요청합니다")
    for attempt, temp in enumerate((0.4, 0.7)):
        retry = [t for t in reps if not t.dst]
        for b0 in range(0, len(retry), 5):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            chunk = retry[b0:b0 + 5]
            user = USER_TRANSLATE.format(rows="\n".join(_row(proj, t) for t in chunk)) + f"\n({tgt_en}로만 쓸 것)"
            try:
                got = parse_numbered(eng.chat(system, user, temp), {t.id for t in chunk})
            except NET_ERRORS as e:
                log(f"  번역 재요청 실패: {e}")
                continue
            for t in chunk:
                tr = got.get(t.id, "")
                if tr and valid_translation(t, tr, proj.target_lang):
                    assign(t, tr)
    still = [t for t in targets if not t.dst]
    if still:
        log(f"번역하지 못한 글자 {len(still)}개는 원본 그대로 둡니다 (검토 표에서 직접 입력 가능): "
            + ", ".join(str(t.id + 1) for t in still[:20]))


def review(proj: Project, s: Settings, eng: Engine, progress=None, cancel=None, log=print,
           only: list[int] | None = None):
    from .analyzer import norm_text

    system, tgt_en = _systems(proj, s)
    pool = [t for t in proj.tracks if t.dst and (t.id in only if only is not None else t.enabled)]
    groups: dict[str, list[Track]] = {}
    for t in pool:
        groups.setdefault(norm_text(t.text) or f"#{t.id}", []).append(t)
    targets = [g[0] for g in groups.values()]      # 같은 원문은 한 번만 감수
    B = 60 if isinstance(eng, ClaudeEngine) else 20
    for b0 in range(0, len(targets), B):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        chunk = targets[b0:b0 + B]
        rows = []
        for t in chunk:
            c, n = fit_hint(t)
            rows.append(f"[{t.id}] {KIND_KO.get(t.kind, '기타')} | {_one_line(t.text)} → {_one_line(t.dst)} | 칸 {c}x{n}")
        tmpl = REVIEW_KO if proj.target_lang == "ko" else REVIEW_OTHER
        try:
            ans = eng.chat(system, tmpl.format(tgt=tgt_en, rows="\n".join(rows)), 0.1)
        except NET_ERRORS as e:
            log(f"감수 건너뜀: {e}")
            continue
        got = parse_numbered(ans, {t.id for t in chunk})
        for t in chunk:
            g = got.get(t.id)
            if g and valid_translation(t, g, proj.target_lang):
                t.dst = tidy(t, g, proj.target_lang)
        if progress:
            progress(min(b0 + B, len(targets)), len(targets))

    for g in groups.values():
        for t in g[1:]:
            t.dst = g[0].dst


def run_all(proj: Project, s: Settings, stage: Callable[[str, int, int], None] | None = None,
            cancel: threading.Event | None = None, log=print, only: list[int] | None = None):
    """원문 확인 → 번역 → 감수. stage(이름, 완료, 전체)로 진행 상황을 알린다."""
    eng = make_engine(s)
    if isinstance(eng, OllamaEngine):
        busy = ollama_busy(s)
        if busy:
            log(busy)

    def p(name):
        return (lambda d, t: stage(name, d, t)) if stage else None
    try:
        if s.ai_read_check:
            log("원문 확인: AI가 글자 이미지를 직접 보고 OCR 오류를 고칩니다")
            if stage:
                stage("원문 확인 (비전 AI)", 0, 0)
            read_check(proj, eng, p("원문 확인 (비전 AI)"), cancel, log, only)
            if isinstance(eng, OllamaEngine):
                eng.unload(eng.vlm)          # 번역 모델에 GPU 메모리 양보
        else:
            for t in proj.tracks:
                if only is None or t.id in only:
                    t.src = t.src or t.ocr_text
        log(f"번역 ({eng.name}): 영상 전체 글자를 한 번에 보고 문맥에 맞게 번역합니다")
        if stage:
            stage("번역", 0, 0)
        translate(proj, s, eng, p("번역"), cancel, log, only)
        if s.review_pass:
            log("감수: 번역투·어색한 문장을 고칩니다")
            if stage:
                stage("번역 감수", 0, 0)
            review(proj, s, eng, p("번역 감수"), cancel, log, only)
        proj.translated_with = eng.name
    finally:
        eng.close()
