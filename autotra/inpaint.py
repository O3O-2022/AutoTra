"""원본 글자 지우기: LaMa(big-lama) 인페인팅 + 영상용 깜빡임 방지.

- 글자 주변만 잘라서 LaMa에 넣는다 (전체 화면 X → 빠름)
- 배경이 멈춰 있으면 이전 프레임의 결과를 그대로 재사용 (프레임마다 새로 그리면 지운 자리가 떨린다)
- 글자가 나타나기 직전 프레임의 같은 자리(진짜 배경)가 있으면 AI 대신 그걸 쓴다 ('깨끗한 배경')
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .config import LAMA_MODEL


class Lama:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not LAMA_MODEL.exists():
            raise FileNotFoundError(f"LaMa 모델이 없습니다: {LAMA_MODEL}\nREADME의 설치 안내를 보세요.")
        # JIT 프로파일링 실행기는 입력 크기가 바뀔 때마다 수 초씩 다시 최적화한다 → 끈다
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
        self.model = torch.jit.load(str(LAMA_MODEL), map_location=self.device).eval()

    @torch.inference_mode()
    def __call__(self, img_bgr: np.ndarray, mask: np.ndarray, max_side: int = 1024) -> np.ndarray:
        """mask(0/255)가 있는 곳을 채운 이미지. 크면 줄여서 처리한 뒤 마스크 부분만 원본 크기로 돌려놓는다."""
        h, w = img_bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        img, m = img_bgr, mask
        if s < 1:
            img = cv2.resize(img_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            m = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ih, iw = img.shape[:2]
        ph, pw = (8 - ih % 8) % 8, (8 - iw % 8) % 8
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if ph or pw:
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        t = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        mt = (torch.from_numpy(m).to(self.device)[None, None].float() > 127).float()
        out = self.model(t, mt)[0].permute(1, 2, 0).clamp(0, 1)
        res = (out * 255).round().byte().cpu().numpy()[:ih, :iw]
        res = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
        if s < 1:
            res = cv2.resize(res, (w, h), interpolation=cv2.INTER_CUBIC)
        # 마스크 밖은 원본 그대로
        sel = mask > 127
        outp = img_bgr.copy()
        outp[sel] = res[sel]
        return outp


def push_pull_fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """매끈한 배경(그라데이션·단색)용 채우기: 여러 해상도에서 주변 색을 평균 내 부드럽게 채운다."""
    known = (mask == 0).astype(np.float32)
    levels = []
    I, W = img.astype(np.float32) * known[..., None], known
    while min(I.shape[:2]) > 4:
        levels.append((I, W))
        I = cv2.resize(I, (max(1, I.shape[1] // 2), max(1, I.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        W = cv2.resize(W, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_AREA)
    cur = I / np.maximum(W, 1e-6)[..., None]
    for I, W in reversed(levels):
        up = cv2.resize(cur, (I.shape[1], I.shape[0]), interpolation=cv2.INTER_LINEAR)
        w = np.clip(W * 4, 0, 1)[..., None]    # 주변 값이 충분하면 그 층의 평균, 모자라면 위층에서
        cur = (I / np.maximum(W, 1e-6)[..., None]) * w + up * (1 - w)
    out = img.copy()
    sel = mask > 0
    out[sel] = np.clip(cur[sel], 0, 255).round().astype(np.uint8)
    return out


def is_smooth(img: np.ndarray, ring: np.ndarray) -> bool:
    """글자 주변 띠가 무늬 없이 매끈한가 (그라데이션·단색 배경)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    if np.count_nonzero(ring) < 20:
        return False
    v = lap[ring]
    # 대부분 매끈하고(90%) 윤곽선(도형 가장자리 등)이 거의 없어야(0.3% 미만) 매끈한 배경
    return bool(float(np.percentile(v, 90)) < 2.0 and float(np.mean(v > 4.0)) < 0.003)


@dataclass
class _Cache:
    context: np.ndarray       # 마스크 바로 바깥 띠의 픽셀 (배경이 변했는지 비교용)
    filled: np.ndarray        # 채운 결과
    mask: np.ndarray
    source: str               # ai | smooth | plate


class TemporalInpainter:
    """트랙(글자 덩어리)별로 이전 결과를 기억해서, 글자 주변이 그대로면 재사용한다.

    움직이는 글자는 '글자 기준 좌표'로 되돌린 이미지를 받으므로, 배경이 글자와 함께 움직이는
    경우(지도 위 라벨, 카메라 이동)에도 재사용된다.
    """

    def __init__(self, lama: Lama):
        self.lama = lama
        self.cache: dict[int, _Cache] = {}
        self.stats = {"ai": 0, "smooth": 0, "reuse": 0, "plate": 0}

    @staticmethod
    def _ring(mask: np.ndarray, line_h: float) -> np.ndarray:
        """마스크 바로 바깥의 좁은 띠 (먼 배경이 바뀌어도 글자 주변만 같으면 재사용)."""
        k = max(5, int(0.5 * line_h)) | 1
        big = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return (big > 0) & (mask == 0)

    def seed_plate(self, tid: int, crop_before: np.ndarray, mask: np.ndarray, line_h: float):
        """글자가 나타나기 직전 프레임의 같은 자리 → 진짜 배경 후보로 등록."""
        ring = self._ring(mask, line_h)
        self.cache[tid] = _Cache(crop_before[ring].astype(np.float32), crop_before.copy(), mask.copy(), "plate")

    def fill(self, tid: int, crop: np.ndarray, mask: np.ndarray, line_h: float, moving: bool = False) -> np.ndarray:
        ring = self._ring(mask, line_h)
        ctx = crop[ring].astype(np.float32)
        c = self.cache.get(tid)
        if c is not None and c.context.shape == ctx.shape and c.mask.shape == mask.shape:
            diff = np.abs(c.context - ctx).max(axis=-1)
            # 움직이는 글자는 되돌리기(보간) 때문에 조금 흐려지므로 기준을 느슨하게
            mean_lim, big, frac = (4.0, 28, 0.01) if moving else (2.5, 20, 0.002)
            if float(diff.mean()) < mean_lim and float(np.mean(diff > big)) < frac:
                out = crop.copy()
                sel = mask > 0
                out[sel] = c.filled[sel]
                self.stats["plate" if c.source == "plate" else "reuse"] += 1
                return self._feather(crop, out, mask)
        if is_smooth(crop, ring):
            out = push_pull_fill(crop, mask)
            src = "smooth"
        else:
            out = self.lama(crop, mask)
            src = "ai"
        self.stats[src] += 1
        self.cache[tid] = _Cache(ctx, out.copy(), mask.copy(), src)
        return self._feather(crop, out, mask)

    @staticmethod
    def _feather(orig: np.ndarray, filled: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """경계선이 보이지 않게 마스크 가장자리를 살짝 섞는다."""
        a = cv2.GaussianBlur(mask.astype(np.float32) / 255, (5, 5), 0)
        a = np.maximum(a, (mask > 0).astype(np.float32))[..., None]
        return (filled.astype(np.float32) * a + orig.astype(np.float32) * (1 - a)).round().astype(np.uint8)

    def drop(self, tid: int):
        self.cache.pop(tid, None)
