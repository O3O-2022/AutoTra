"""① 영상 분석: 글자를 찾아 시간 축으로 추적한다 (프로그램 + OCR AI).

- 일정 간격(기본 0.2초)마다, 그리고 장면이 바뀌는 순간마다 OCR로 글자를 찾는다
- 앞 검사 결과와 위치·내용이 맞으면 같은 글자(트랙)로 잇는다
- 글자가 새로 생기거나 사라지면, 검사 사이의 프레임들을 하나씩 비교해서 정확한 첫/마지막 프레임을 찾는다
- 화면이 멈춰 있으면 OCR을 다시 돌리지 않는다
"""
from __future__ import annotations

import difflib
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import Settings
from .ffmpeg_io import FrameReader, VideoInfo
from .ocr import OCR
from .project import Project, Track, write_image
from .textgeom import (analyze_style, bbox_of, group_blocks, iou, merge_same_row, presence, quad_height,
                       region_mask)


class Cancelled(Exception):
    pass


PRESENT = 0.3          # 등장 판단 기준 (presence 값)

# 영상 언어별로 나올 수 있는 문자. 이 밖의 문자가 섞이면 OCR이 무늬를 글자로 착각한 것으로 본다
_LATIN = r"A-Za-zÀ-ɏ"
_ALLOWED = {
    "en": _LATIN, "fr": _LATIN, "de": _LATIN, "es": _LATIN,
    "ru": _LATIN + r"Ѐ-ӿ",
    "ko": _LATIN + r"가-힣ㄱ-ㆎ",
    "ja": _LATIN + r"぀-ヿ一-鿿",
    "zh": _LATIN + r"一-鿿", "zh-tw": _LATIN + r"一-鿿",
}


def letters_of(text: str) -> str:
    return re.sub(r"[\W\d_]", "", text)


def plausible_text(text: str, conf: float, lang: str) -> bool:
    """OCR 결과가 진짜 글자처럼 보이는지 (무늬·질감을 글자로 착각한 것 걸러내기)."""
    let = letters_of(text)
    allowed = _ALLOWED.get(lang)
    if allowed and re.search(f"[^{allowed}]", let):
        return False                      # 영상 언어에 없는 문자 (예: 영어 영상에 한자)
    cjk = lang in ("ja", "zh", "zh-tw", "ko")
    if len(let) == 0:
        return False
    if len(let) == 1 and not cjk:
        return False                      # 영문 한 글자는 거의 다 잡음
    if len(let) <= 3 and not cjk and conf < 0.85:
        return False
    return True


def norm_text(t: str) -> str:
    return re.sub(r"[\W_]+", "", t.lower())


def text_sim(a: str, b: str) -> float:
    a, b = norm_text(a), norm_text(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


@dataclass
class Det:
    lines: list[np.ndarray]
    texts: list[str]
    conf: float

    @property
    def text(self) -> str:
        return "\n".join(self.texts)

    @property
    def bbox(self):
        return bbox_of(self.lines)

    @property
    def h(self) -> float:
        return float(np.median([quad_height(q) for q in self.lines]))


class _Live:
    """분석 중에만 쓰는 트랙 정보 (대표 장면 이미지 등)."""

    def __init__(self, track: Track):
        self.t = track
        self.last_seen = track.start
        self.hits = 1         # OCR 검사에서 실제로 읽힌 횟수
        self.counts: dict[str, int] = {t: 1 for t in track.cands}
        self.tmpl = None      # 마지막으로 읽힌 글자 조각 (움직이는 글자를 OCR이 놓쳤을 때 찾기용)
        self.tc = None
        self.crop = None      # 대표 장면에서 잘라 둔 이미지
        self.core = None      # 글자 속 픽셀 마스크
        self.region = None    # 비교 영역 마스크
        self.rect = None      # (x0, y0, x1, y1)
        self.ctx = None       # 전체 화면 축소본 (AI 문맥용)

    def last_lines(self):
        return [np.asarray(q) for q in self.t.keys[-1][1]]


def _crop_rect(lines, w, h, pad_ratio=2.0, min_pad=48):
    x0, y0, x1, y1 = bbox_of(lines)
    lh = float(np.median([quad_height(q) for q in lines]))
    pad = max(int(lh * pad_ratio), min_pad)
    return (max(0, int(x0) - pad), max(0, int(y0) - pad), min(w, int(np.ceil(x1)) + pad), min(h, int(np.ceil(y1)) + pad))


def _template(frame: np.ndarray, lines) -> tuple[np.ndarray, np.ndarray]:
    """글자 영역 회색조 조각과 그 중심 (움직이는 글자 추적용)."""
    x0, y0, x1, y1 = bbox_of(lines)
    H, W = frame.shape[:2]
    a0, b0 = max(0, int(x0) - 2), max(0, int(y0) - 2)
    a1, b1 = min(W, int(np.ceil(x1)) + 2), min(H, int(np.ceil(y1)) + 2)
    g = cv2.cvtColor(frame[b0:b1, a0:a1], cv2.COLOR_BGR2GRAY)
    return g, np.float32([(a0 + a1) / 2, (b0 + b1) / 2])


def _find(frame: np.ndarray, tmpl: np.ndarray, center: np.ndarray, radius: float) -> tuple[np.ndarray, float] | None:
    """frame에서 center 주변 radius 안에 tmpl과 가장 닮은 곳의 중심과 점수."""
    th, tw = tmpl.shape[:2]
    H, W = frame.shape[:2]
    r = int(radius)
    x0, y0 = int(center[0] - tw / 2 - r), int(center[1] - th / 2 - r)
    x1, y1 = int(center[0] + tw / 2 + r), int(center[1] + th / 2 + r)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < tw or y1 - y0 < th or tw < 4 or th < 4:
        return None
    win = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return np.float32([x0 + loc[0] + tw / 2, y0 + loc[1] + th / 2]), float(mx)


def _context_image(frame: np.ndarray, lines) -> np.ndarray:
    """AI에게 보여줄 전체 화면 축소본 (해당 글자를 빨간 상자로 표시)."""
    s = min(1.0, 768 / max(frame.shape[:2]))
    img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame.copy()
    x0, y0, x1, y1 = bbox_of(lines)
    cv2.rectangle(img, (int(x0 * s) - 4, int(y0 * s) - 4), (int(x1 * s) + 4, int(y1 * s) + 4), (0, 0, 255), 2)
    return img


def analyze(info: VideoInfo, s: Settings, progress: Callable[[int, int], None] | None = None,
            cancel: threading.Event | None = None, log: Callable[[str], None] = print,
            ocr: OCR | None = None) -> Project:
    fps = info.fps_float
    step = max(1, round(s.sample_sec * fps))
    W, H = info.width, info.height
    min_h = s.min_text_px
    log("글자 인식 AI(OCR) 불러오는 중…")
    ocr = ocr or OCR(s.source_lang)
    proj = Project(video=info.path, width=W, height=H, fps=fps, n_frames=0,
                   source_lang=s.source_lang, target_lang=s.target_lang)
    st = Path(info.path).stat()
    proj.video_size, proj.video_mtime = st.st_size, st.st_mtime

    live: list[_Live] = []
    finished: list[_Live] = []
    next_id = 0
    buf: list[tuple[int, np.ndarray]] = []      # 직전 검사 이후의 프레임들
    prev_small = None
    ocr_small = None
    last_dets: list[Det] = []
    last_sample = -10 ** 9
    n_ocr = n_reuse = 0
    t_start = time.time()

    def run_ocr(frame) -> list[Det]:
        raw = [(q, t, c) for q, t, c in ocr(frame, s.ocr_max_side)
               if c >= s.min_conf and quad_height(q) >= min_h]
        dets = [Det([d[0] for d in b], [d[1] for d in b], float(np.mean([d[2] for d in b])))
                for b in group_blocks(merge_same_row(raw))]
        return [d for d in dets if plausible_text(d.text, d.conf, s.source_lang)]

    def ref_score(frame: np.ndarray, d: Det) -> float:
        """대표 장면 점수: OCR 확신도 + 글자 대비 (페이드 중인 흐린 장면보다 또렷한 장면을 고른다)."""
        x0, y0, x1, y1 = (int(v) for v in d.bbox)
        g = cv2.cvtColor(frame[max(0, y0):y1 + 1, max(0, x0):x1 + 1], cv2.COLOR_BGR2GRAY)
        return d.conf + (float(g.std()) / 128 if g.size else 0.0)

    def set_ref(lv: _Live, frame: np.ndarray, f: int, d: Det, score: float):
        rect = _crop_rect(d.lines, W, H)
        x0, y0, x1, y1 = rect
        crop = frame[y0:y1, x0:x1].copy()
        local = [q - np.float32([x0, y0]) for q in d.lines]
        stl = analyze_style(crop, local)
        lv.crop, lv.core, lv.rect = crop, stl.core, rect
        lv.region = region_mask(crop.shape, local, 0.15)
        lv.ctx = _context_image(frame, d.lines)
        lv.t.ref_frame, lv.t.ref_rect, lv.t.ref_conf = f, list(rect), score
        lv.t.style = stl.to_json()

    def pres(lv: _Live, frame: np.ndarray) -> float:
        x0, y0, x1, y1 = lv.rect
        return presence(frame[y0:y1, x0:x1], lv.crop, lv.core, lv.region)

    def match(lv: _Live, d: Det) -> float | None:
        tb, db = bbox_of(lv.last_lines()), d.bbox
        io = iou(tb, db)
        sim = text_sim(max(lv.t.cands, key=lv.t.cands.get), d.text)
        cd = np.hypot((tb[0] + tb[2] - db[0] - db[2]) / 2, (tb[1] + tb[3] - db[1] - db[3]) / 2)
        if (io > 0.3 and sim > 0.5) or (io > 0.6 and sim > 0.3):
            return io + sim
        if cd < 2.0 * d.h and sim > 0.8:          # 움직이는 글자
            return 0.5 + sim
        # 빠르게 미끄러져 들어오는 글자(엔딩 화면 등): 내용·크기가 같으면 멀리 옮겨져도 같은 글자
        lh = float(np.median([quad_height(np.asarray(q)) for q in lv.last_lines()]))
        if sim > 0.9 and 0.8 < d.h / max(lh, 1) < 1.25 and cd < 12 * d.h:
            return 0.2 + sim
        return None

    def track_between(lv: _Live, f0: int, lines0, i: int, frame: np.ndarray, lines1):
        """두 검사 사이 프레임마다 글자 위치를 템플릿 매칭으로 찾아 키로 넣는다 (감속·가속하는 움직임도 정확히)."""
        tmpl, c1 = _template(frame, lines1)
        _, c0 = _template(frame, lines0)
        disp = float(np.hypot(*(c1 - c0)))
        L1 = [np.asarray(q, np.float32) for q in lines1]
        for j, f in buf:
            if not (f0 < j < i):
                continue
            a = (j - f0) / max(1, i - f0)
            pred = c0 * (1 - a) + c1 * a
            got = _find(f, tmpl, pred, disp * 0.7 + 12)
            if got is not None and got[1] > 0.6:
                lv.t.keys.append((j, [q + (got[0] - c1) for q in L1]))

    def close(lv: _Live, end: int):
        lv.t.end = max(lv.t.start, end)
        finished.append(lv)

    def process_sample(i: int, frame: np.ndarray, cut: bool):
        nonlocal ocr_small, last_dets, n_ocr, n_reuse, next_id
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(small, ocr_small) if ocr_small is not None else None
        # 전체 평균만 보면 작은 글자가 움직이는 걸 놓친다 → 국소적으로 크게 바뀐 곳이 없어야 '정지'
        if not cut and diff is not None and float(diff.mean()) < 0.8 and float(np.percentile(diff, 99.5)) < 10:
            dets = last_dets                     # 화면이 그대로 → OCR 생략
            n_reuse += 1
        else:
            dets = run_ocr(frame)
            ocr_small, last_dets = small, dets
            n_ocr += 1
        # 기존 트랙과 짝짓기 (점수 높은 순)
        pairs = []
        for li, lv in enumerate(live):
            for di, d in enumerate(dets):
                sc = match(lv, d)
                if sc is not None:
                    pairs.append((sc, li, di))
        pairs.sort(reverse=True)
        used_l, used_d = set(), set()
        for sc, li, di in pairs:
            if li in used_l or di in used_d:
                continue
            used_l.add(li)
            used_d.add(di)
            lv, d = live[li], dets[di]
            t = lv.t
            last = lv.last_lines()
            lb, db = bbox_of(last), d.bbox
            # 이동 = 양쪽 가장자리가 같은 방향으로 함께 옮겨짐. 한쪽만 늘어나면 '타자 효과'(글자가 늘어남)이지 이동이 아니다
            # (이걸 이동으로 보면 번역문을 계속 늘였다 줄여서 옆으로 뭉개진다)
            thr = max(4.0, 0.08 * d.h)
            dl, dr, dt, dbt = db[0] - lb[0], db[2] - lb[2], db[1] - lb[1], db[3] - lb[3]
            # 확대·축소(줌)는 글자 높이도 같이 변하지만, 타자 효과는 높이가 그대로다
            dh = abs((db[3] - db[1]) - (lb[3] - lb[1])) / max(1.0, lb[3] - lb[1])
            moved = ((abs(dl) > thr and abs(dr) > thr and dl * dr > 0)
                     or (abs(dt) > thr and abs(dbt) > thr and dt * dbt > 0)
                     or (dh > 0.15 and abs((db[3] - db[1]) - (lb[3] - lb[1])) > 3))
            area_l = (lb[2] - lb[0]) * (lb[3] - lb[1])
            area_d = (db[2] - db[0]) * (db[3] - db[1])
            if moved and len(last) == len(d.lines):
                t.moving = True
                track_between(lv, lv.last_seen, last, i, frame, d.lines)
                t.keys.append((i, d.lines))
            elif t.moving and (len(last) != len(d.lines) or abs(area_d - area_l) > 0.2 * area_l):
                t.keys.append((i, d.lines))
            elif not t.moving and area_d > area_l * 1.1:
                # 제자리 글자가 커짐(글자가 더 나타남) → 가장 넓은 모습으로 자리·대표 장면을 바꾼다
                t.keys = [(t.keys[0][0], d.lines)]
                set_ref(lv, frame, i, d, ref_score(frame, d))
            t.cands[d.text] = t.cands.get(d.text, 0.0) + d.conf
            lv.counts[d.text] = lv.counts.get(d.text, 0) + 1
            lv.last_seen = i
            lv.hits += 1
            lv.tmpl, lv.tc = _template(frame, d.lines)
            # 더 또렷하게 보이는 장면을 대표로
            sc = ref_score(frame, d)
            if sc > t.ref_conf + 0.02:
                set_ref(lv, frame, i, d, sc)
        # 짝을 못 찾은 기존 트랙: OCR이 놓쳤을 수도 있으니 직접 확인, 없으면 정확한 끝 프레임을 찾는다
        for li, lv in list(enumerate(live)):
            if li in used_l:
                continue
            # 같은 자리에 다른 글자가 새로 읽혔으면(자막이 다음 자막으로 바뀜) 이전 글자는 끝난 것.
            # 비슷한 모양(검은 띠 위 흰 글자끼리)이라 '그대로 있음' 판정이 속을 수 있어 먼저 확인한다
            lb = bbox_of(lv.last_lines())
            replaced = any(di not in used_d and iou(lb, d.bbox) > 0.2 for di, d in enumerate(dets))
            if not replaced and not lv.t.moving and pres(lv, frame) >= PRESENT:
                lv.last_seen = i
                continue
            if replaced and not lv.t.moving:
                end = lv.last_seen
                for j, f in buf:
                    if j <= end:
                        continue
                    if pres(lv, f) >= 0.6:       # 바뀌는 순간을 찾을 땐 더 엄격하게
                        end = j
                    else:
                        break
                close(lv, end)
                live.remove(lv)
                continue
            if lv.t.moving and lv.tmpl is not None:
                # 움직이는 글자: OCR이 놓쳤어도 마지막 모습이 근처에 그대로 있으면 계속
                lh = float(np.median([quad_height(np.asarray(q)) for q in lv.last_lines()]))
                got = _find(frame, lv.tmpl, lv.tc, 3 * lh + 12)
                if got is not None and got[1] > 0.75:
                    delta = got[0] - lv.tc
                    if float(np.hypot(*delta)) > 2:
                        lv.t.keys.append((i, [np.asarray(q, np.float32) + delta for q in lv.last_lines()]))
                        lv.tc = got[0]
                    lv.last_seen = i
                    continue
            end = lv.last_seen
            if lv.t.moving:                      # 움직이는 글자는 두 검사의 중간에서 끝났다고 본다
                end = (lv.last_seen + i - 1) // 2
            else:
                for j, f in buf:
                    if j <= end:
                        continue
                    if pres(lv, f) >= PRESENT:
                        end = j
                    else:
                        break
            close(lv, end)
            live.remove(lv)
        # 새 글자: 검사 사이 프레임을 거꾸로 훑어 정확한 첫 프레임을 찾는다
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            t = Track(id=next_id, start=i, end=i, keys=[(i, d.lines)], cands={d.text: d.conf})
            next_id += 1
            lv = _Live(t)
            set_ref(lv, frame, i, d, ref_score(frame, d))
            lv.tmpl, lv.tc = _template(frame, d.lines)
            if not cut:
                tmpl, c = _template(frame, d.lines)
                back = []
                for j, f in reversed(buf):
                    if not back and pres(lv, f) >= PRESENT:
                        t.start = j
                        continue
                    # 제자리에 없으면 옆으로 옮겨진 채 들어오는 중인지 찾아본다
                    got = _find(f, tmpl, c, 4 * d.h + 20)
                    if got is None or got[1] < 0.7:
                        break
                    c = got[0]
                    back.append((j, [np.asarray(q, np.float32) + (c - _template(frame, d.lines)[1]) for q in d.lines]))
                    t.start = j
                if back:
                    t.moving = True
                    t.keys = sorted(back) + t.keys
            live.append(lv)

    reader = FrameReader(info)
    total = max(1, info.nb_frames_est)
    i = -1
    try:
        for i, frame in enumerate(reader):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
            cut = prev_small is not None and float(cv2.absdiff(small, prev_small).mean()) > 28
            prev_small = small
            if cut and i > 0:
                proj.cuts.append(i)
            if i - last_sample >= step or cut:
                process_sample(i, frame, cut)
                buf = []
                last_sample = i
            else:
                buf.append((i, frame))
            if progress and i % 10 == 0:
                progress(i, total)
    finally:
        reader.close()
    n = i + 1
    proj.n_frames = n
    # 끝까지 남은 트랙
    for lv in live:
        end = lv.last_seen
        if lv.t.moving and n - 1 - lv.last_seen < step:
            end = n - 1
        elif not lv.t.moving:
            for j, f in buf:
                if j <= end:
                    continue
                if pres(lv, f) >= PRESENT:
                    end = j
                else:
                    break
        close(lv, end)
    if progress:
        progress(total, total)

    tracks = _postprocess(finished, s, fps, step, log, W, H)
    # 대표 이미지 저장
    proj.dir.mkdir(parents=True, exist_ok=True)
    for lv in tracks:
        write_image(proj.crop_path(lv.t.id), lv.crop, ".png")
        write_image(proj.ctx_path(lv.t.id), lv.ctx, ".jpg", 88)
    proj.tracks = [lv.t for lv in tracks]
    dt = time.time() - t_start
    log(f"분석: {n:,} 프레임, OCR {n_ocr}회 (화면 정지로 생략 {n_reuse}회), 장면 전환 {len(proj.cuts)}회, "
        f"{dt:.1f}초 ({n / max(dt, 1e-6):.0f} fps)")
    return proj


def guess_kind(t: Track, W: int, H: int) -> str:
    """비전 AI 확인 전(또는 실패 시) 쓰는 글자 종류 추정."""
    x0, y0, x1, y1 = t.bbox()
    words = len(t.ocr_text.split())
    if (y0 > 0.6 * H and words >= 3) or words >= 6:
        return "caption"
    let = letters_of(t.ocr_text)
    if let and let.isupper() and words <= 4:
        return "sign"            # 지도 라벨·간판처럼 대문자 짧은 글
    return "other"


def _postprocess(items: list[_Live], s: Settings, fps: float, step: int, log, W: int = 1920,
                 H: int = 1080) -> list[_Live]:
    items.sort(key=lambda lv: lv.t.start)
    # OCR이 잠깐 놓쳐서 끊긴 같은 글자 이어 붙이기
    merged: list[_Live] = []
    for lv in items:
        t = lv.t
        best = max(t.cands, key=t.cands.get)
        joined = False
        for m in merged:
            mt = m.t
            if 0 <= t.start - mt.end <= 2 * step + 1 and \
                    text_sim(max(mt.cands, key=mt.cands.get), best) > 0.85 and \
                    iou(bbox_of(m.last_lines()), bbox_of([np.asarray(q) for q in t.keys[0][1]])) > 0.4:
                mt.end = t.end
                mt.keys += [k for k in t.keys if k[0] > mt.keys[-1][0]]
                mt.moving = mt.moving or t.moving
                m.hits += lv.hits
                for k, v in lv.counts.items():
                    m.counts[k] = m.counts.get(k, 0) + v
                for k, v in t.cands.items():
                    mt.cands[k] = mt.cands.get(k, 0) + v
                if t.ref_conf > mt.ref_conf:
                    m.crop, m.core, m.region, m.rect, m.ctx = lv.crop, lv.core, lv.region, lv.rect, lv.ctx
                    mt.ref_frame, mt.ref_rect, mt.ref_conf, mt.style = t.ref_frame, t.ref_rect, t.ref_conf, t.style
                joined = True
                break
        if not joined:
            merged.append(lv)
    min_len = max(1, int(round(s.min_duration_sec * fps)))
    out = []
    short = noise = 0
    for lv in merged:
        t = lv.t
        t.ocr_text = max(t.cands, key=t.cands.get)
        n_let = len(letters_of(t.ocr_text))
        if t.end - t.start + 1 < min_len:
            short += 1
            continue
        # 한 번만 읽히고 '그대로 있음' 판정으로만 이어진 것, 짧은 글자인데 여러 번 안정적으로 안 읽힌 것 = 잡음
        need = 2 if n_let >= 4 else 3
        if lv.hits < need or not n_let:
            noise += 1
            continue
        t.ocr_conf = round(t.cands[t.ocr_text] / max(1, lv.counts.get(t.ocr_text, 1)), 3)
        t.kind = guess_kind(t, W, H)
        # 숫자만 계속 바뀌는 글자(연도 카운터 등): 바꿔 넣으면 숫자가 틀려지므로 원본 유지
        digit_cands = [c for c in t.cands if re.search(r"\d", c)]
        by_shape: dict[str, set] = {}
        for c in digit_cands:
            by_shape.setdefault(re.sub(r"\d", "#", c), set()).add(c)
        if len(digit_cands) >= 4 or any(len(v) >= 3 for v in by_shape.values()):
            t.enabled = False
            t.note = "숫자가 계속 바뀌는 글자(카운터) — 원본 유지"
        out.append(lv)
    for k, lv in enumerate(out):
        lv.t.id = k
    if short:
        log(f"너무 짧게 나온 글자 {short}개 제외 ({s.min_duration_sec}초 미만)")
    if noise:
        log(f"무늬를 글자로 착각한 것으로 보이는 {noise}개 제외 (여러 번 안정적으로 읽히지 않음)")
    return out
