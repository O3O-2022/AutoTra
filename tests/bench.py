"""속도·품질 측정: 분석 → (임시 번역) → 출력. 번역 AI 없이 지우기·그리기 속도만 잰다.

사용: python tests/bench.py 입력.mp4 출력.mp4 [--reuse]   (--reuse: 이전 분석 결과 사용)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autotra.analyzer import analyze  # noqa: E402
from autotra.config import Settings  # noqa: E402
from autotra.ffmpeg_io import probe  # noqa: E402
from autotra.project import Project  # noqa: E402
from autotra.renderer import render_video  # noqa: E402


def main():
    src, out = sys.argv[1], sys.argv[2]
    s = Settings(input_path=src, output_path=out)
    info = probe(src)
    proj = Project.load(src) if "--reuse" in sys.argv else None
    t0 = time.time()
    if proj is None:
        proj = analyze(info, s, log=print)
        for t in proj.tracks:
            t.src = t.ocr_text
            t.dst = "\n".join("번역 " + ln[:12] for ln in t.ocr_text.split("\n")) if not t.dst else t.dst
        proj.save()
    ta = time.time() - t0
    n = sum(1 for t in proj.tracks if t.enabled and t.dst)
    print(f"분석 {ta:.1f}초 · 글자 {len(proj.tracks)}개 (바꿀 것 {n}개, 움직임 {sum(t.moving for t in proj.tracks)}개)")
    t0 = time.time()
    st = render_video(proj, info, s, log=lambda m: None)
    print(f"출력 {time.time() - t0:.1f}초 ({st['fps']:.1f} fps) · {st['stats']}")


if __name__ == "__main__":
    main()
