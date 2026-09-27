"""글자 위치(사각형) 계산과 원본 글자 모양(색·테두리·굵기·글자 픽셀) 추정.

사각형(quad)은 항상 [왼쪽위, 오른쪽위, 오른쪽아래, 왼쪽아래] 순서의 4x2 float 배열.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


# ------------------------------------------------------------------ 사각형 기본
def as_quad(pts) -> np.ndarray:
    return np.asarray(pts, np.float32).reshape(4, 2)


def quad_height(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


def quad_width(q: np.ndarray) -> float:
    return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)


def quad_angle(q: np.ndarray) -> float:
    d = (q[1] - q[0]) + (q[2] - q[3])
    return math.atan2(float(d[1]), float(d[0]))


def bbox_of(quads) -> tuple[float, float, float, float]:
    pts = np.concatenate([np.asarray(q).reshape(-1, 2) for q in quads])
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class BlockFrame:
    """문단(여러 줄)의 방향 좌표계: 원점 + 글자 방향(u) + 줄 방향(v) + 범위."""
    u: np.ndarray
    v: np.ndarray
    umin: float
    umax: float
    vmin: float
    vmax: float
    line_h: float           # 줄 하나의 높이 (중앙값)
    n_lines: int
    align: str              # left | center | right

    def corners(self) -> np.ndarray:
        u, v = self.u, self.v
        return np.float32([u * self.umin + v * self.vmin, u * self.umax + v * self.vmin,
                           u * self.umax + v * self.vmax, u * self.umin + v * self.vmax])

    @property
    def width(self) -> float:
        return self.umax - self.umin

    @property
    def height(self) -> float:
        return self.vmax - self.vmin


def block_frame(lines: list[np.ndarray]) -> BlockFrame:
    widths = [quad_width(q) for q in lines]
    ang = float(np.average([quad_angle(q) for q in lines], weights=np.maximum(widths, 1)))
    u = np.float32([math.cos(ang), math.sin(ang)])
    v = np.float32([-math.sin(ang), math.cos(ang)])
    pts = np.concatenate(lines)
    pu, pv = pts @ u, pts @ v
    align = "center"
    if len(lines) > 1:
        lefts = np.array([min(q[0] @ u, q[3] @ u) for q in lines])
        rights = np.array([max(q[1] @ u, q[2] @ u) for q in lines])
        spread = {"left": np.ptp(lefts), "center": np.ptp((lefts + rights) / 2), "right": np.ptp(rights)}
        align = min(spread, key=spread.get)
        if spread["center"] <= spread[align] * 1.3:   # 애매하면 가운데 정렬
            align = "center"
    return BlockFrame(u, v, float(pu.min()), float(pu.max()), float(pv.min()), float(pv.max()),
                      float(np.median([quad_height(q) for q in lines])), len(lines), align)


# ------------------------------------------------------------------ OCR 결과 정리
def merge_same_row(dets: list[tuple[np.ndarray, str, float]]) -> list[tuple[np.ndarray, str, float]]:
    """OCR이 한 줄을 단어 단위로 쪼갠 경우 같은 줄끼리 이어 붙인다."""
    dets = sorted(dets, key=lambda d: (d[0][:, 1].mean(), d[0][:, 0].min()))
    out: list[list] = []
    for q, t, c in dets:
        h = quad_height(q)
        joined = False
        for o in out:
            oq = o[0]
            oh = quad_height(oq)
            if not (0.6 < h / max(oh, 1e-3) < 1.6):
                continue
            if abs(math.degrees(quad_angle(q) - quad_angle(oq))) > 8:
                continue
            # 같은 줄: 세로 중심이 가깝고, 가로로 붙어 있음
            if abs(q[:, 1].mean() - oq[:, 1].mean()) > 0.35 * max(h, oh):
                continue
            gap = q[:, 0].min() - oq[:, 0].max()
            # 자간이 넓은 라벨(S A H A R A   D E S E R T)은 크기·높이가 거의 같으면 더 멀어도 같은 줄
            same_style = 0.87 < h / max(oh, 1e-3) < 1.15 and abs(q[:, 1].mean() - oq[:, 1].mean()) < 0.15 * h
            if -0.3 * h < gap < (2.4 if same_style else 1.2) * max(h, oh):
                o[0] = np.float32([oq[0], q[1], q[2], oq[3]])
                o[1] = f"{o[1]} {t}"
                o[2] = min(o[2], c)
                joined = True
                break
        if not joined:
            out.append([q.copy(), t, c])
    return [(o[0], o[1], o[2]) for o in out]


def group_blocks(dets: list[tuple[np.ndarray, str, float]]) -> list[list[tuple[np.ndarray, str, float]]]:
    """위아래로 붙어 있고 크기·방향이 비슷한 줄을 한 문단으로 묶는다 (예: 두 줄 자막)."""
    dets = sorted(dets, key=lambda d: d[0][:, 1].mean())
    n = len(dets)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        qi = dets[i][0]
        hi = quad_height(qi)
        for j in range(i + 1, n):
            qj = dets[j][0]
            hj = quad_height(qj)
            if not (0.7 < hi / max(hj, 1e-3) < 1.45):
                continue
            if abs(math.degrees(quad_angle(qi) - quad_angle(qj))) > 6:
                continue
            gap = qj[:, 1].min() - qi[:, 1].max()
            if not (-0.3 * hi < gap < 0.75 * max(hi, hj)):
                continue
            ax0, ax1 = qi[:, 0].min(), qi[:, 0].max()
            bx0, bx1 = qj[:, 0].min(), qj[:, 0].max()
            overlap = min(ax1, bx1) - max(ax0, bx0)
            if overlap < 0.3 * min(ax1 - ax0, bx1 - bx0):
                continue
            parent[find(j)] = find(i)
    groups: dict[int, list] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(dets[i])
    return [sorted(g, key=lambda d: d[0][:, 1].mean()) for g in groups.values()]


# ------------------------------------------------------------------ 원본 글자 모양 추정
def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def region_mask(shape, quads_local: list[np.ndarray], grow: float) -> np.ndarray:
    """글자 줄 사각형들을 grow 비율만큼 키워서 채운 마스크."""
    m = np.zeros(shape[:2], np.uint8)
    for q in quads_local:
        c = q.mean(0)
        h = quad_height(q)
        big = c + (q - c) * np.float32([1, 1]) + np.sign(q - c) * h * grow
        cv2.fillPoly(m, [np.round(big).astype(np.int32)], 255)
    return m


def quad_band(q: np.ndarray, a: float, b: float, grow_x: float = 0.0) -> np.ndarray:
    """줄 사각형의 높이 a~b 구간(0=위, 1=아래)만 잘라낸 사각형. grow_x: 좌우로 줄 높이 대비 늘릴 양."""
    top = q[0] + (q[3] - q[0]) * a, q[1] + (q[2] - q[1]) * a
    bot = q[0] + (q[3] - q[0]) * b, q[1] + (q[2] - q[1]) * b
    out = np.float32([top[0], top[1], bot[1], bot[0]])
    if grow_x:
        d = (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-3) * quad_height(q) * grow_x
        out[[0, 3]] -= d
        out[[1, 2]] += d
    return out


@dataclass
class TextStyle:
    fill: tuple[int, int, int]              # BGR
    outline: tuple[int, int, int] | None
    outline_px: float                       # 줄 높이 대비 테두리 두께 비율
    bold: bool
    stroke_ratio: float                     # 획 두께 / 글자 잉크 높이
    ink_ratio: float                        # 글자 잉크 높이 / OCR 줄 상자 높이
    mask: np.ndarray                        # 지울 영역 (글자+테두리+번짐 여유), 0/255
    core: np.ndarray                        # 글자 속 픽셀 (알파 추정·등장 판단용), 0/255

    def to_json(self) -> dict:
        return {"fill": list(self.fill), "outline": list(self.outline) if self.outline else None,
                "outline_px": round(self.outline_px, 4), "bold": self.bold,
                "stroke_ratio": round(self.stroke_ratio, 4), "ink_ratio": round(self.ink_ratio, 4)}


def _poly_mask(shape, quads) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    for q in quads:
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 255)
    return m


def analyze_style(crop: np.ndarray, quads_local: list[np.ndarray]) -> TextStyle:
    """crop 안의 글자 픽셀을 찾아 색·테두리·굵기를 추정한다.

    색을 3~4무리로 나눈 뒤, 줄의 가운데(글자 몸통)에 많고 줄 바깥 테두리 띠에는 적은 색 = 글자로 본다.
    (글자가 판·자막 박스 위에 있어도, 그라데이션 배경이어도 동작)
    """
    h = float(np.median([quad_height(q) for q in quads_local]))
    lab = _lab(crop)
    region = region_mask(crop.shape, quads_local, 0.25) > 0
    inner = _poly_mask(crop.shape, quads_local) > 0
    center = _poly_mask(crop.shape, [quad_band(q, 0.3, 0.7, -0.05) for q in quads_local]) > 0
    ring = region & ~(region_mask(crop.shape, quads_local, 0.06) > 0)
    if np.count_nonzero(ring) < 10:
        ring = region & ~inner
    pts = lab[region]
    step = max(1, len(pts) // 30000)
    sample = np.ascontiguousarray(pts[::step])
    k = 4 if len(sample) > 400 else 2
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    labels = np.full(crop.shape[:2], -1, np.int32)
    d2 = ((pts[:, None, :] - centers[None]) ** 2).sum(2)
    labels[region] = np.argmin(d2, 1)
    ratios = []
    for i in range(k):
        cl = labels == i
        rf = np.count_nonzero(cl & ring) / max(1, np.count_nonzero(ring))
        cf = np.count_nonzero(cl & center) / max(1, np.count_nonzero(center))
        ratios.append((rf + 0.01) / (cf + 0.01) if cf > 0.02 else 99.0)
    text_ids = [i for i in range(k) if ratios[i] < 0.5] or [int(np.argmin(ratios))]
    bg_ids = [i for i in range(k) if ratios[i] >= 1.0] or [int(np.argmax(ratios))]
    bg_zone = np.isin(labels, bg_ids) & region
    # 글자색 = 글자 무리 중 배경과 가장 덜 닿아 있는 것 (테두리가 있으면 테두리가 배경과 닿는다)
    grow_k = np.ones((3, 3), np.uint8)

    def bg_contact(i):
        cl = ((labels == i) & region).astype(np.uint8)
        return np.count_nonzero((cv2.dilate(cl, grow_k) > 0) & bg_zone) / max(1, np.count_nonzero(cl))
    fill_i = min(text_ids, key=lambda i: (bg_contact(i), ratios[i])) if len(text_ids) > 1 else text_ids[0]
    fill_mask = (labels == fill_i) & region
    # 테두리: 글자색 무리를 바로 감싸고 있는 다른 색 무리 (두께 1.5px 이상이어야 번짐이 아닌 테두리)
    outline, outline_px = None, 0.0
    near = cv2.dilate(fill_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    reach = max(3, int(round(h * 0.12)))
    around = cv2.dilate(fill_mask.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
    cnts, _ = cv2.findContours(fill_mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    fill_per = sum(cv2.arcLength(c, True) for c in cnts)
    best, best_share = None, 0.6
    for i in range(k):
        if i == fill_i or i in bg_ids or np.linalg.norm(centers[i] - centers[fill_i]) < 40:
            continue
        cl = (labels == i) & region
        share = np.count_nonzero(cl & around) / max(1, np.count_nonzero(cl))
        thick = np.count_nonzero(cl) / max(fill_per, 1)
        if share > best_share and thick >= 1.5 and np.count_nonzero(cl & near) > 0.3 * fill_per:
            best, best_share = i, share
    fg = np.zeros(crop.shape[:2], bool)
    for i in text_ids:
        fg |= (labels == i) & region
    if best is not None:
        out_mask = (labels == best) & region
        fg |= out_mask
        outline = tuple(int(x) for x in np.median(crop[out_mask].reshape(-1, 3), 0))
        outline_px = float(np.count_nonzero(out_mask) / max(fill_per, 1) / max(h, 1))
    # 글자 가까이 있는 배경 아닌 색(번짐·그림자)도 지울 대상
    fg |= ~np.isin(labels, bg_ids) & around & region
    fg = cv2.morphologyEx(fg.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if np.count_nonzero(fg) < 10:
        fg = (inner.astype(np.uint8) * 255)
    # 글자 속(가장자리 번짐 제외) 픽셀로 글자색 결정
    dt = cv2.distanceTransform(fill_mask.astype(np.uint8), cv2.DIST_L2, 3)
    core = (dt >= max(1.0, float(dt.max()) * 0.4)) & fill_mask
    if np.count_nonzero(core) < 5:
        core = fill_mask if np.count_nonzero(fill_mask) >= 5 else inner
    fill = tuple(int(x) for x in np.median(crop[core].reshape(-1, 3), 0))
    # 실제 글자 잉크 높이 (OCR 상자는 여백이 있어서 상자 높이보다 작다)
    inks = []
    for q in quads_local:
        sel = fill_mask & (_poly_mask(crop.shape, [q]) > 0)
        ys, xs = np.nonzero(sel)
        if len(ys) > 10:
            ang = quad_angle(q)
            v = -xs * math.sin(ang) + ys * math.cos(ang)
            inks.append(float(np.percentile(v, 99.8) - np.percentile(v, 0.2)))
    ink_h = float(np.median(inks)) if inks else h * 0.75
    # 획 두께 = 2 × 면적 / 둘레, 잉크 높이 대비로 굵기 판정.
    # 가장자리 번짐 픽셀 중 글자색에 절반 이상 가까운 것은 글자로 친다 (안 그러면 획이 가늘게 측정됨)
    bgc = centers[bg_ids]
    nb = np.zeros_like(lab)
    nb[region] = bgc[np.argmin(((pts[:, None, :] - bgc[None]) ** 2).sum(2), 1)]
    dvec = centers[fill_i] - nb
    alpha = ((lab - nb) * dvec).sum(2) / np.maximum((dvec * dvec).sum(2), 1e-3)
    half = near & ~fill_mask & region & (alpha >= 0.5)
    half_mask = (fill_mask | half).astype(np.uint8)
    cnts, _ = cv2.findContours(half_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    half_per = sum(cv2.arcLength(c, True) for c in cnts)
    stroke = 2 * np.count_nonzero(half_mask) / half_per if half_per > 0 else ink_h * 0.1
    ratio = float(stroke / max(ink_h, 1))
    # 지울 영역: 글자 + 가장자리 번짐·그림자 여유 (LaMa는 넉넉한 마스크에서 더 깨끗하다)
    grow = max(5, int(round(h * 0.2)))
    mask = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    mask &= region_mask(crop.shape, quads_local, 0.35)
    # 글자 색 추정이 빗나가도(무늬 많은 배경 위 가는 글자) 남는 게 없도록 OCR 상자 자체는 항상 지운다
    mask |= region_mask(crop.shape, quads_local, 0.06)
    return TextStyle(fill=fill, outline=outline, outline_px=outline_px, bold=ratio > 0.14,
                     stroke_ratio=ratio, ink_ratio=float(min(1.0, ink_h / max(h, 1))), mask=mask,
                     core=core.astype(np.uint8) * 255)


def presence(frame_crop: np.ndarray, ref_crop: np.ndarray, core: np.ndarray, region: np.ndarray) -> float:
    """현재 프레임의 같은 자리에 원본 글자가 보이는 정도 (0 = 없음, 1 = 그대로).

    글자 윤곽(기울기)의 상관과 글자 속 색 일치를 함께 본다. 배경이 바뀌어도 글자 윤곽은 남는다.
    """
    if frame_crop.shape != ref_crop.shape:
        return 0.0
    g1 = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1))
    m2 = cv2.magnitude(cv2.Sobel(g2, cv2.CV_32F, 1, 0), cv2.Sobel(g2, cv2.CV_32F, 0, 1))
    sel = region > 0
    a, b = m1[sel], m2[sel]
    a, b = a - a.mean(), b - b.mean()
    ncc = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    c = core > 0
    color = 0.0
    if np.count_nonzero(c) >= 5:
        dl = np.linalg.norm(_lab(frame_crop)[c] - _lab(ref_crop)[c], axis=1)
        color = float(np.mean(dl < 25))
    return max(ncc, color * 0.9) if ncc > 0.1 else ncc
