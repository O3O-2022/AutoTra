"""검증용 테스트 영상 만들기: 움직이는 배경 위에 여러 종류의 영어 글자.

- 하단 자막 2개 (흰 글자 + 검은 테두리, 두 번째는 페이드 인/아웃)
- 원근이 있는 초록 표지판 'EXIT' (화면과 함께 천천히 이동)
- 제목 카드 (노란 글자, 두 줄)
- 구석의 작은 UI 글자
사용: python tests/make_test_video.py 출력.mp4
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autotra.config import FONT_DIR, ffmpeg_bin  # noqa: E402

W, H, FPS, SEC = 1280, 720, 30, 10


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), size)


def background(t: float) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    shift = t * 40
    r = 90 + 60 * np.sin((x + shift) / 140) * np.cos(y / 170)
    g = 110 + 50 * np.sin((y + shift * 0.5) / 120)
    b = 140 + 70 * np.cos((x - shift) / 200 + y / 300)
    img = np.dstack([b, g, r]).clip(0, 255).astype(np.uint8)
    # 움직이는 도형 (배경 무늬)
    for i in range(6):
        cx = int((i * 230 + t * 70 * (1 + i % 3)) % (W + 200)) - 100
        cy = 120 + i * 95
        cv2.circle(img, (cx, cy), 40 + i * 6, (40 + i * 30, 200 - i * 20, 90 + i * 25), -1, cv2.LINE_AA)
    rng = np.random.default_rng(int(t * FPS))
    img = cv2.add(img, rng.integers(0, 8, img.shape, dtype=np.uint8))
    return img


def draw_text_rgba(size, text, fnt, fill, stroke=0, stroke_fill=(0, 0, 0), spacing=6, align="center"):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.multiline_text((size[0] // 2, size[1] // 2), text, font=fnt, fill=fill, anchor="mm",
                     stroke_width=stroke, stroke_fill=stroke_fill, spacing=spacing, align=align)
    return np.array(im)


def paste(img: np.ndarray, rgba: np.ndarray, x: int, y: int, alpha: float = 1.0):
    h, w = rgba.shape[:2]
    a = rgba[..., 3:4].astype(np.float32) / 255 * alpha
    roi = img[y:y + h, x:x + w].astype(np.float32)
    img[y:y + h, x:x + w] = (roi * (1 - a) + rgba[..., 2::-1].astype(np.float32) * a).astype(np.uint8)


def sign(img: np.ndarray, t: float):
    # 초록 표지판을 원근 변환으로 붙인다
    board = np.zeros((140, 300, 4), np.uint8)
    board[..., :3] = (40, 110, 30)
    board[..., 3] = 255
    cv2.rectangle(board, (6, 6), (293, 133), (230, 240, 230, 255), 4)
    txt = draw_text_rgba((300, 140), "EXIT", font("arialbd.ttf", 84), (245, 245, 245, 255))
    a = txt[..., 3:4].astype(np.float32) / 255
    board[..., :3] = (board[..., :3] * (1 - a) + txt[..., 2::-1] * a).astype(np.uint8)
    dx = -t * 6
    dst = np.float32([[880 + dx, 150], [1130 + dx, 175], [1125 + dx, 300], [882 + dx, 290]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [300, 0], [300, 140], [0, 140]]), dst)
    warped = cv2.warpPerspective(board, M, (W, H), flags=cv2.INTER_LINEAR)
    a = warped[..., 3:4].astype(np.float32) / 255
    img[:] = (img * (1 - a) + warped[..., :3] * a).astype(np.uint8)


def main(out: str):
    sub_font = font("arialbd.ttf", 40)
    subs = [
        (0.5, 3.5, "I can't believe you came back.", 0.0),
        (4.0, 7.0, "We need to talk about\nwhat happened that night.", 0.3),
    ]
    title = draw_text_rgba((620, 170), "CHAPTER ONE\nThe Return", font("impact.ttf", 64), (255, 214, 40, 255),
                           stroke=2, stroke_fill=(60, 30, 0), align="left")
    ui = draw_text_rgba((330, 40), "Press START to continue", font("arial.ttf", 24), (230, 230, 230, 255))
    sub_imgs = [draw_text_rgba((1100, 130), s[2], sub_font, (255, 255, 255, 255), stroke=3) for s in subs]

    args = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "pipe:0",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={SEC}",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out]
    p = subprocess.Popen(args, stdin=subprocess.PIPE)
    for i in range(SEC * FPS):
        t = i / FPS
        img = background(t)
        sign(img, t)
        paste(img, ui, W - 350, H - 60)
        for (s, e, _, fade), rgba in zip(subs, sub_imgs):
            if s <= t < e:
                a = 1.0
                if fade:
                    a = min(1.0, (t - s) / fade, (e - t) / fade)
                paste(img, rgba, (W - 1100) // 2, H - 190, a)
        if 7.5 <= t:
            paste(img, title, 60, 60)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    p.wait()
    print("ok", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "test_text.mp4"))
