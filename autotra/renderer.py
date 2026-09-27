"""③ 영상 출력: 프레임마다 원본 글자를 지우고, 번역문을 원래 자리·기울기·원근·색·테두리·크기에 맞춰 그린다.

- 원본 글자 지우기: 대표 장면에서 구한 글자 마스크를 현재 위치로 옮겨 LaMa/매끈한 채우기 (inpaint.py)
- 번역문: 줄 수·정렬·글자 높이를 원본에 맞추고, 칸이 모자라면 줄을 나누거나 줄인다
- 원근·기울기: 줄 사각형으로 원근 변환해서 표지판처럼 비스듬한 글자도 같은 면에 붙인다
- 페이드: 원본 글자가 얼마나 진하게 보이는지 프레임마다 재서 번역문 투명도를 맞춘다
"""
from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyzer import Cancelled
from .config import FONT_DIR, Settings
from .ffmpeg_io import FrameReader, VideoInfo, VideoWriter
from .inpaint import Lama, TemporalInpainter
from .project import Project, Track
from .textgeom import analyze_style, block_frame, iou, quad_height

SS = 2  # 글자를 2배 크기로 그린 뒤 줄여서 가장자리를 부드럽게


# ------------------------------------------------------------------ 글자 배치
class FontBook:
    """굵기 3단계: 0 보통, 1 굵게, 2 아주 굵게 (원본이 아주 두꺼운 글꼴일 때)."""

    def __init__(self, regular: str, bold: str, heavy: str = ""):
        self.paths = {0: regular, 1: bold, 2: heavy or bold}
        self.cache: dict = {}

    @classmethod
    def for_settings(cls, s: Settings) -> "FontBook":
        reg, bold = s.fonts()
        heavy = ""
        # 한국어 기본 글꼴일 때: Windows에 있는 Noto Sans KR 가변 글꼴의 Black(900)을 '아주 굵게'로
        noto = FONT_DIR / "NotoSansKR-VF.ttf"
        if s.target_lang == "ko" and not s.font_regular and noto.exists():
            heavy = str(noto)
        return cls(reg, bold, heavy)

    def get(self, weight: int, size: int) -> ImageFont.FreeTypeFont:
        weight = int(weight)
        key = (weight, size)
        if key not in self.cache:
            f = ImageFont.truetype(self.paths[weight], size)
            if weight == 2 and self.paths[2].lower().endswith("-vf.ttf"):
                try:
                    f.set_variation_by_axes([900])
                except (OSError, ValueError):
                    pass
            self.cache[key] = f
        return self.cache[key]

    SAMPLE = {"ko": "가나다한글", "ja": "あア漢字", "zh": "汉字中文", "en": "HEbdx"}

    def ink_ratio(self, bold: int, lang: str = "ko") -> float:
        """이 글꼴에서 번역 언어 글자의 잉크 높이 / 글꼴 크기."""
        f = self.get(bold, 200)
        b = f.getbbox(self.SAMPLE.get(lang, "가나다한글"))
        return (b[3] - b[1]) / 200


def _wrap_words(words: list[str], n: int, width_of: Callable[[str], float], joiner: str) -> list[str]:
    """단어들을 n줄로 최대한 고르게 나눈다 (가장 긴 줄이 최소가 되도록)."""
    if n <= 1 or len(words) <= 1:
        return [joiner.join(words)]
    n = min(n, len(words))
    best, best_w = None, float("inf")
    total = width_of(joiner.join(words))
    # 목표 폭을 조금씩 바꿔 가며 욕심쟁이(greedy) 배치 → 가장 좋은 것
    for k in range(12):
        target = total / n * (0.85 + 0.03 * k)
        lines, cur = [], []
        for w in words:
            trial = joiner.join(cur + [w])
            if cur and width_of(trial) > target and len(lines) < n - 1:
                lines.append(joiner.join(cur))
                cur = [w]
            else:
                cur.append(w)
        lines.append(joiner.join(cur))
        mw = max(width_of(ln) for ln in lines)
        if len(lines) <= n and mw < best_w:
            best, best_w = lines, mw
    return best or [joiner.join(words)]


def _split_units(text: str, lang: str) -> tuple[list[str], str]:
    """줄 나눔 단위: 띄어쓰기를 쓰는 언어(한국어·영어)는 어절만, 중국어·일본어는 글자."""
    if lang in ("ja", "zh"):
        return list(text.strip()), ""
    return text.split(), " "          # 띄어쓰기가 없으면 한 덩어리 (비상구 → '비 / 상구' 방지)


@dataclass
class Layout:
    lines: list[str]
    font_px: int
    bold: int                  # 굵기 0/1/2
    scales: list[float]        # 줄별 글자 크기 배율 (원본 줄마다 크기가 다르면 따라감)
    same_lines: bool           # 원본과 줄 수가 같음 → 각 줄을 원본 줄 자리에 놓는다


def _orig_line_scales(lines: list[np.ndarray]) -> list[float]:
    """원본 줄들의 높이 비율 (위에서부터). 예: 큰 작품명 + 작은 회차 표기."""
    ls = sorted(lines, key=lambda q: float(q[:, 1].mean()))
    hs = [quad_height(q) for q in ls]
    med = float(np.median(hs))
    return [h / med if 0.6 < h / med < 1.8 else 1.0 for h in hs]


def plan_layout(t: Track, text: str, fonts: FontBook, s: Settings) -> Layout:
    """번역문을 원본 칸에 맞게 줄 나누기·글자 크기 결정 (대표 장면 기준, 픽셀 단위)."""
    bf = block_frame(t.ref_lines())
    st = t.style
    # 굵기: 획 두께 측정만으로는 굵은/보통 글씨가 잘 안 갈려서(0.12 vs 0.118), 자막·제목·표지판은 굵게가 기본
    if t.bold is not None:
        bold = t.bold
    else:
        bold = t.kind in ("caption", "title", "sign") or float(st.get("stroke_ratio", 0)) > 0.15
    bold = int(bold)
    if bold and float(st.get("stroke_ratio", 0)) > 0.2:
        bold = 2                  # 아주 두꺼운 글꼴 (유튜브 엔딩 화면, 임팩트체 제목 등)
    # 원본 글자 잉크 높이 → 번역 글자 높이. 영문 소문자(아래로 내려가는 g,p,y 등)가 있으면 잉크가 커 보이므로 보정
    # 원본 잉크 높이는 영문이면 위아래로 튀어나온 글자(b,d,g,p,y…)까지 포함 → 대문자 높이로 환산해서
    # 번역 글자(한글 등)의 높이를 원본 대문자 높이의 약 1.3배로 맞춘다 (실측: 이래야 눈으로 보기에 같은 크기)
    ink = bf.line_h * float(st.get("ink_ratio", 0.8) or 0.8)
    src = t.text
    if re.search(r"[gjpqy]", src):
        cap = ink * 0.75
    elif re.search(r"[bdfhklt]", src) or re.search(r"[A-Z]", src):
        cap = ink * (0.98 if not re.search(r"[a-z]", src) else 0.97)
    elif re.search(r"[a-z]", src):
        cap = ink / 0.75          # 소문자만 (x 높이) → 대문자 높이 추정
    else:
        cap = ink                 # 한·중·일 원문
    target = cap * (1.3 if re.search(r"[A-Za-z]", src) else 1.0) * s.size_scale
    base_px = max(8, int(round(target / fonts.ink_ratio(bold, s.target_lang))))
    font = fonts.get(bold, base_px)

    def width_of(x: str) -> float:
        return font.getlength(x)

    # 번역문이 원본 칸보다 넓어도 되는 정도: 표지판은 판 밖으로 나가면 안 되고, 자막은 띠 안에 있어야 함
    max_w = bf.width * {"sign": 1.0, "caption": 1.05}.get(t.kind, 1.15)
    # 원본 줄 간격 (여러 줄이면 실제 간격, 한 줄이면 글자 크기의 1.25배)
    pitch = (bf.height - bf.line_h) / (bf.n_lines - 1) if bf.n_lines > 1 else base_px * 1.25
    pitch = max(pitch, base_px * 1.05)
    max_h = bf.height * 1.15 + (pitch * 0.3 if bf.n_lines == 1 else 0)
    given = [ln.strip() for ln in text.split("\n") if ln.strip()]
    candidates: list[list[str]] = []
    if 1 <= len(given) <= bf.n_lines + 1:
        candidates.append(given)
    units, joiner = _split_units(" ".join(given), s.target_lang)
    for n in range(1, bf.n_lines + 2):
        candidates.append(_wrap_words(units, n, width_of, joiner))
    best, best_score = None, -1.0
    orig_sc = _orig_line_scales(t.ref_lines())
    for lines in candidates:
        n = len(lines)
        sc = orig_sc if n == bf.n_lines else [1.0] * n
        w = max(width_of(ln) * k for ln, k in zip(lines, sc))
        h = base_px + pitch * (n - 1)
        scale = min(1.0, max_w / max(w, 1), max_h / max(h, 1))
        # 글자를 줄이지 않는 게 최우선. 그다음 자막은 줄이 적은 쪽(짧아진 번역을 억지로 두 줄로 나누지 않음),
        # 나머지는 원본 줄 수, 그다음 번역문에 들어 있던 줄바꿈을 존중
        pref = -n if t.kind == "caption" else -abs(n - bf.n_lines)
        score = round(min(scale, 1.0) / 0.03) * 100 + pref * 10 + (1 if lines is given else 0)
        if score > best_score:
            best, best_score = (lines, scale), score
    lines, scale = best
    same = len(lines) == bf.n_lines
    return Layout(lines=lines, font_px=max(6, int(base_px * scale)), bold=bold,
                  scales=orig_sc if same else [1.0] * len(lines), same_lines=same and bf.n_lines > 1)


# ------------------------------------------------------------------ 트랙별 준비물
def _unit_to_quad(q: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(q))


def _surface_quad(lines: list[np.ndarray]) -> np.ndarray:
    """글자가 붙어 있는 면: 한 줄이면 줄 사각형(원근 포함), 여러 줄이면 문단 사각형."""
    if len(lines) == 1:
        return np.float32(lines[0])
    return block_frame(lines).corners()


class TrackRender:
    def __init__(self, proj: Project, t: Track, s: Settings, fonts: FontBook):
        self.t = t
        crop = proj.load_crop(t.id)
        if crop is None:
            raise FileNotFoundError(f"글자 {t.id + 1}의 대표 이미지가 없습니다. 다시 분석하세요.")
        x0, y0, x1, y1 = t.ref_rect
        self.ref_origin = np.float32([x0, y0])
        local = [q - self.ref_origin for q in t.ref_lines()]
        st = analyze_style(crop, local)
        self.mask = st.mask                     # 대표 이미지 좌표
        self.core = st.core
        self.line_h = block_frame(t.ref_lines()).line_h
        self._prepare_sub()
        self.fill = np.array(t.style.get("fill") or st.fill, np.float32)
        out = t.style.get("outline")
        self.outline = tuple(int(c) for c in out) if out else None
        self.outline_px = float(t.style.get("outline_px", 0.0))
        self.ref_surface = _surface_quad(t.ref_lines())
        self.ref_size = (x1 - x0, y1 - y0)
        self.text = t.dst
        self.layout = plan_layout(t, t.dst, fonts, s)
        self.canvas, self.canvas_unit = self._draw_canvas(fonts)
        self.alpha_ema = None
        self._warp_cache = None

    # 번역문을 '면 좌표계'(단위 정사각형 = 원본 글자 면)에 맞춰 그린다
    def _draw_canvas(self, fonts: FontBook):
        t, lay = self.t, self.layout
        bf = block_frame(t.ref_lines())
        su = _surface_quad(t.ref_lines())
        sw = float((np.linalg.norm(su[1] - su[0]) + np.linalg.norm(su[2] - su[3])) / 2)
        sh = float((np.linalg.norm(su[3] - su[0]) + np.linalg.norm(su[2] - su[1])) / 2)
        fonts_k = [fonts.get(lay.bold, max(6, int(round(lay.font_px * k * SS)))) for k in lay.scales]
        stroke = 0
        if self.outline is not None:
            stroke = max(1, int(round(self.outline_px * bf.line_h * SS)))
        pitch = (bf.height - bf.line_h) / (bf.n_lines - 1) if bf.n_lines > 1 else lay.font_px * 1.25
        pitch = max(pitch, lay.font_px * 1.08) * SS
        widths = [f.getlength(ln) for f, ln in zip(fonts_k, lay.lines)]
        text_w = max(widths) + 2 * stroke
        text_h = lay.font_px * SS + pitch * (len(lay.lines) - 1) + 2 * stroke
        # 캔버스 = 원본 면을 넓힌 영역 (번역문이 원본보다 넓을 수 있음).
        # 왼쪽 정렬이면 원본 왼쪽 끝에 붙이고 오른쪽으로만, 오른쪽 정렬이면 왼쪽으로만 넓힌다
        align = t.align or bf.align
        pad = 4 * SS
        W = max(sw * SS, text_w) + 2 * pad
        H = max(sh * SS, text_h) + 2 * pad
        W, H = int(math.ceil(W)), int(math.ceil(H))
        if align == "left":
            ox = pad
        elif align == "right":
            ox = W - pad - sw * SS
        else:
            ox = (W - sw * SS) / 2
        oy = (H - sh * SS) / 2
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        fill = tuple(int(c) for c in self.fill[::-1]) + (255,)
        stroke_fill = tuple(int(c) for c in self.outline[::-1]) + (255,) if self.outline else None
        top = (H - text_h) / 2 + stroke
        # 원본과 줄 수가 같으면 각 줄을 원본 줄의 세로 위치에 놓는다 (크기가 다른 줄도 제자리)
        orig = sorted(t.ref_lines(), key=lambda q: float(q[:, 1].mean())) if lay.same_lines else None
        ys = []
        if orig is not None:
            ys = [oy + (float(q.mean(0) @ bf.v) - bf.vmin) / max(bf.height, 1e-3) * sh * SS for q in orig]
            # 번역 글자가 원본보다 커서 원래 줄 간격에 안 들어가면, 가운데를 기준으로 간격을 벌린다
            gaps = [b - a for a, b in zip(ys, ys[1:])]
            need = max(lay.font_px * k for k in lay.scales) * SS * 1.08
            if gaps and min(gaps) < need:
                mid = (ys[0] + ys[-1]) / 2
                f = need / max(min(gaps), 1e-3)
                ys = [mid + (y - mid) * f for y in ys]
        for k, ln in enumerate(lay.lines):
            if orig is not None:
                y = ys[k]
            else:
                y = top + k * pitch + lay.font_px * SS / 2
            if align == "left":       # 원본 면의 왼쪽 끝에 맞춘다
                x, anchor = ox + stroke, "lm"
            elif align == "right":
                x, anchor = ox + sw * SS - stroke, "rm"
            else:
                x, anchor = W / 2, "mm"
            d.text((x, y), ln, font=fonts_k[k], fill=fill, anchor=anchor,
                   stroke_width=stroke, stroke_fill=stroke_fill)
        rgba = np.array(img)
        # 캔버스 픽셀 → 면 단위 좌표: 원본 면(sw x sh)이 캔버스의 (ox, oy)에 오도록
        to_unit = np.float64([[1 / (sw * SS), 0, -ox / (sw * SS)], [0, 1 / (sh * SS), -oy / (sh * SS)], [0, 0, 1]])
        return rgba, to_unit

    # ---------------------------------------------------------------- 프레임별
    def geometry(self, f: int):
        """현재 프레임의 면 사각형과, 대표 장면 → 현재 프레임 변환."""
        lines = self.t.lines_at(f)
        surf = _surface_quad(lines)
        Hm = cv2.getPerspectiveTransform(self.ref_surface.astype(np.float32), surf.astype(np.float32))
        return surf, Hm

    def _prepare_sub(self):
        """지우기는 글자 주변만: 마스크 테두리 + 여유 (대표 이미지 좌표)."""
        ch, cw = self.mask.shape[:2]
        m = max(12, int(0.6 * self.line_h))
        ys, xs = np.nonzero(self.mask)
        if len(xs) == 0:
            self.sub = (0, 0, cw, ch)
        else:
            self.sub = (max(0, int(xs.min()) - m), max(0, int(ys.min()) - m),
                        min(cw, int(xs.max()) + 1 + m), min(ch, int(ys.max()) + 1 + m))
        sx0, sy0, sx1, sy1 = self.sub
        self.mask_sub = np.ascontiguousarray(self.mask[sy0:sy1, sx0:sx1])
        self.core_sub = np.ascontiguousarray(self.core[sy0:sy1, sx0:sx1])
        a = cv2.GaussianBlur(self.mask_sub.astype(np.float32) / 255, (5, 5), 0)
        self.alpha_sub = np.maximum(a, (self.mask_sub > 0).astype(np.float32))

    def sub_to_frame(self, f: int) -> tuple[np.ndarray, bool]:
        """지우기 영역(대표 이미지 좌표) → 현재 프레임 좌표 변환. 두 번째 값: 제자리(정수 이동뿐)인지."""
        x0, y0 = self.t.ref_rect[0], self.t.ref_rect[1]
        T = np.float64([[1, 0, x0 + self.sub[0]], [0, 1, y0 + self.sub[1]], [0, 0, 1]])
        if not self.t.moving:
            return T, True
        _, Hm = self.geometry(f)
        return Hm.astype(np.float64) @ T, False

    def _view(self, img: np.ndarray, M: np.ndarray, exact: bool) -> np.ndarray:
        sw, sh = self.sub[2] - self.sub[0], self.sub[3] - self.sub[1]
        if exact:
            X0, Y0 = int(M[0, 2]), int(M[1, 2])
            return img[Y0:Y0 + sh, X0:X0 + sw]
        return cv2.warpPerspective(img, M, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    def erase(self, f: int, frame: np.ndarray, work: np.ndarray, inp: TemporalInpainter,
              plate_from: np.ndarray | None = None):
        """원본 글자를 지운다. 움직이는 글자도 '글자 기준 좌표'에서 지우므로 배경이 글자와 함께 움직이면
        (지도 위 라벨 등) 지난 결과를 그대로 옮겨 쓸 수 있다. 반환: (원본, 채운 결과) — 글자 기준 좌표."""
        M, exact = self.sub_to_frame(f)
        orig = self._view(frame, M, exact)
        cur = self._view(work, M, exact)
        if orig.shape[:2] != self.mask_sub.shape[:2]:
            return None
        if plate_from is not None:
            inp.seed_plate(self.t.id, self._view(plate_from, M, exact), self.mask_sub, self.line_h)
        filled = inp.fill(self.t.id, cur, self.mask_sub, self.line_h, moving=not exact)
        if exact:
            X0, Y0 = int(M[0, 2]), int(M[1, 2])
            work[Y0:Y0 + filled.shape[0], X0:X0 + filled.shape[1]] = filled
        else:
            sw, sh = filled.shape[1], filled.shape[0]
            H, W = work.shape[:2]
            c = cv2.perspectiveTransform(np.float32([[[0, 0], [sw, 0], [sw, sh], [0, sh]]]), M)[0]
            bx0, by0 = max(0, int(c[:, 0].min()) - 1), max(0, int(c[:, 1].min()) - 1)
            bx1, by1 = min(W, int(c[:, 0].max()) + 2), min(H, int(c[:, 1].max()) + 2)
            if bx1 > bx0 and by1 > by0:
                T = np.float64([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]]) @ M
                size = (bx1 - bx0, by1 - by0)
                patch = cv2.warpPerspective(filled, T, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                a = cv2.warpPerspective(self.alpha_sub, T, size, flags=cv2.INTER_LINEAR)[..., None]
                roi = work[by0:by1, bx0:bx1].astype(np.float32)
                work[by0:by1, bx0:bx1] = (patch.astype(np.float32) * a + roi * (1 - a)).round().astype(np.uint8)
        return orig, filled

    def draw(self, work: np.ndarray, f: int, opacity: float):
        if opacity <= 0.02:
            return
        surf, _ = self.geometry(f)
        key = tuple(np.round(surf, 2).ravel())
        if self._warp_cache is None or self._warp_cache[0] != key:
            M = _unit_to_quad(surf) @ self.canvas_unit
            h, w = self.canvas.shape[:2]
            corners = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), M)[0]
            H, W = work.shape[:2]
            bx0, by0 = max(0, int(corners[:, 0].min()) - 2), max(0, int(corners[:, 1].min()) - 2)
            bx1, by1 = min(W, int(corners[:, 0].max()) + 3), min(H, int(corners[:, 1].max()) + 3)
            if bx1 <= bx0 or by1 <= by0:
                self._warp_cache = (key, None)
                return
            T = np.float64([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]])
            patch = cv2.warpPerspective(self.canvas, T @ M, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            color = patch[..., 2::-1].astype(np.float32)   # RGBA → BGR
            a = patch[..., 3:4].astype(np.float32) / 255
            self._warp_cache = (key, (bx0, by0, bx1, by1, color, a))
        data = self._warp_cache[1]
        if data is None:
            return
        bx0, by0, bx1, by1, color, a = data
        roi = work[by0:by1, bx0:bx1].astype(np.float32)
        a = a * opacity
        work[by0:by1, bx0:bx1] = (roi * (1 - a) + color * a).round().astype(np.uint8)

    def opacity(self, orig_crop: np.ndarray, bg_crop: np.ndarray, core: np.ndarray) -> float:
        """원본 글자가 배경 대비 얼마나 진하게 보이는지 (페이드 인/아웃 따라가기)."""
        sel = core > 0
        if np.count_nonzero(sel) < 20:
            return 1.0
        o = orig_crop[sel].astype(np.float32)
        b = bg_crop[sel].astype(np.float32)
        d = self.fill[None] - b
        dd = (d * d).sum(1)
        ok = dd > 900                     # 글자색과 배경색이 충분히 다른 픽셀만
        if np.count_nonzero(ok) < 15:
            return 1.0
        a = float(np.median(((o - b) * d).sum(1)[ok] / dd[ok]))
        a = min(1.0, max(0.0, a))
        if a > 0.85:
            a = 1.0
        self.alpha_ema = a if self.alpha_ema is None else 0.5 * self.alpha_ema + 0.5 * a
        return self.alpha_ema



# ------------------------------------------------------------------ 프레임 처리기
class FrameProcessor:
    """프레임을 순서대로 받아 글자를 바꿔 넣는다."""

    def __init__(self, proj: Project, s: Settings, lama: Lama | None = None, log=print):
        self.proj, self.s = proj, s
        self.fonts = FontBook.for_settings(s)
        self.lama = lama or Lama()
        self.inp = TemporalInpainter(self.lama)
        self.tracks = [t for t in proj.tracks if t.enabled and t.dst.strip()]
        self.renders: dict[int, TrackRender] = {}
        self.cuts = set(proj.cuts)
        self.prev_orig: np.ndarray | None = None
        self.log = log

    def _render(self, t: Track) -> TrackRender:
        r = self.renders.get(t.id)
        if r is None:
            r = self.renders[t.id] = TrackRender(self.proj, t, self.s, self.fonts)
        return r

    def _text_before(self, t: Track, f: int) -> bool:
        """직전 프레임에 같은 자리에 다른 글자가 있었는지 (자막이 바로 다음 자막으로 바뀌는 경우 등).
        있었으면 직전 프레임을 '진짜 배경'으로 쓰면 이전 글자가 비쳐 보인다."""
        box = t.bbox()
        for o in self.proj.tracks:
            if o.id != t.id and o.start <= f - 1 <= o.end and iou(box, o.bbox()) > 0.05:
                return True
        return False

    def process(self, f: int, frame: np.ndarray) -> np.ndarray:
        active = [t for t in self.tracks if t.start <= f <= t.end]
        # 끝난 트랙 정리
        for tid in [k for k in self.renders if not any(t.id == k for t in active)]:
            t = next(t for t in self.tracks if t.id == tid)
            if f > t.end:
                del self.renders[tid]
                self.inp.drop(tid)
        if not active:
            self.prev_orig = frame
            return frame
        work = frame.copy()
        ops = []
        # 1) 모든 원본 글자를 먼저 지운다 (지운 뒤에 그려야 서로 덮어쓰지 않음)
        for t in active:
            r = self._render(t)
            # 글자가 나타나는 첫 프레임: 바로 앞 프레임(같은 장면)의 같은 자리 = 진짜 배경
            plate = None
            if f == t.start and f > 0 and f not in self.cuts and not self._text_before(t, f):
                plate = self.prev_orig
            res = r.erase(f, frame, work, self.inp, plate)
            if res is not None:
                ops.append((r, res[0], res[1]))
        # 2) 번역문 그리기 (원본의 진하기에 맞춰)
        for r, orig_view, filled in ops:
            r.draw(work, f, r.opacity(orig_view, filled, r.core_sub))
        self.prev_orig = frame
        return work


def render_video(proj: Project, info: VideoInfo, s: Settings, progress=None, log=print,
                 cancel: threading.Event | None = None, status=None, preview=None) -> dict:
    """전체 영상 출력. status(dict)로 속도·남은 시간을, preview(번호, 결과, 원본)로 미리보기를 알린다."""
    log("글자 지우기 AI(LaMa) 불러오는 중…")
    proc = FrameProcessor(proj, s, log=log)
    log(f"바꿔 넣을 글자 {len(proc.tracks)}개 → {s.output_path}")
    reader = FrameReader(info)
    writer = VideoWriter(info, s.output_path, s.container, s.video_codec, s.quality)
    total = max(1, proj.n_frames or info.nb_frames_est)
    t0 = time.time()
    last_status = 0.0
    last_prev = -10.0
    n = 0
    try:
        for f, frame in enumerate(reader):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            out = proc.process(f, frame)
            writer.write(out)
            n = f + 1
            now = time.time()
            if now - last_status > 0.25 or n == total:
                el = now - t0
                fps = n / max(el, 1e-6)
                if progress:
                    progress(n, total)
                if status:
                    status({"done": n, "total": total, "elapsed": el, "fps": fps,
                            "eta": (total - n) / max(fps, 1e-6), "pos": f / proj.fps,
                            "active": sum(1 for t in proc.tracks if t.start <= f <= t.end),
                            "stats": dict(proc.inp.stats)})
                last_status = now
            if preview and now - last_prev > 1.0 and any(t.start <= f <= t.end for t in proc.tracks):
                preview(f, out, frame)
                last_prev = now
        writer.finish()
    except BaseException:
        writer.abort()
        raise
    finally:
        reader.close()
    el = time.time() - t0
    return {"frames": n, "seconds": el, "fps": n / max(el, 1e-6), "stats": dict(proc.inp.stats)}


def preview_frame(proj: Project, info: VideoInfo, s: Settings, f: int, lama: Lama | None = None,
                  frame: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """프레임 하나만 미리 바꿔 본다 → (원본, 결과)."""
    from .ffmpeg_io import read_frame

    if frame is None:
        frame = read_frame(info, f)
    if frame is None:
        raise RuntimeError("프레임을 읽지 못했습니다.")
    proc = FrameProcessor(proj, s, lama=lama)
    return frame, proc.process(f, frame)
