"""GUI 없이 처음부터 끝까지 실행 (배치 작업·테스트용).

사용: python tests/run_headless.py 입력.mp4 출력.mp4 [원문언어=en] [번역언어=ko] [엔진=ollama|claude]
이전 분석·번역이 있으면 그대로 이어서 쓴다 (다시 하려면 cache/<영상이름> 폴더를 지운다).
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
from autotra.translator import check_engine, run_all  # noqa: E402


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return
    s = Settings(input_path=a[0], output_path=a[1])
    if len(a) > 2:
        s.source_lang = a[2]
    if len(a) > 3:
        s.target_lang = a[3]
    if len(a) > 4:
        s.engine = a[4]
    info = probe(s.input_path)
    proj = Project.load(s.input_path)
    t0 = time.time()
    if not (proj and proj.matches_file() and proj.source_lang == s.source_lang and proj.tracks):
        proj = analyze(info, s)
        proj.save()
    print(f"글자 {len(proj.tracks)}개")
    if proj.target_lang != s.target_lang or not any(t.dst for t in proj.tracks):
        err = check_engine(s)
        if err:
            raise SystemExit(err)
        proj.target_lang = s.target_lang
        run_all(proj, s)
        proj.save()
    for t in proj.tracks:
        print(f"  [{t.id}] {t.start / proj.fps:6.2f}s {t.kind:8s} {t.text!r} → {t.dst!r}{'' if t.enabled else ' (끔)'}")
    last = {}

    def status(d):
        last.update(d)
        print(f"\r  출력 {d['done']}/{d['total']}  {d['fps']:.1f}fps  남은 {d['eta']:.0f}초   ", end="", flush=True)

    st = render_video(proj, info, s, status=status)
    print(f"\n완료: {s.output_path}  ({st['seconds']:.1f}초, 전체 {time.time() - t0:.1f}초)")


if __name__ == "__main__":
    main()
