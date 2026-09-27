"""GUI를 화면 없이 띄워 전체 흐름(분석 → 번역 → 검토 → 영상 출력)을 실행하고 단계별 스크린샷을 저장.

사용: python tests/gui_snapshot.py 입력영상 출력영상 스크린샷폴더
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from autotra.gui.main_window import MainWindow  # noqa: E402
from autotra.gui.style import QSS  # noqa: E402


def main():
    src, out, shots = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    shots.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    w = MainWindow()
    w.resize(1440, 900)
    w.show()
    w.in_edit.setText(src)
    w._input_changed(force_output=True)
    w.out_edit.setText(out)
    w.reanalyze.setChecked(True)

    def shot(name):
        p = shots / f"{name}.png"
        w.grab().save(str(p))
        print("saved", p, flush=True)

    def after_prepare(info):
        if info.get("rendered"):
            QTimer.singleShot(1500, lambda: (shot("4_result"), app.quit()))
            return
        # 검토 화면 + 미리보기
        QTimer.singleShot(12000, lambda: (shot("2_review"), start_render()))

    def start_render():
        w.reanalyze.setChecked(False)
        w._render()
        w.task.log.connect(lambda m: print("LOG", m, flush=True))
        w.task.done.connect(after_prepare)
        w.task.failed.connect(lambda m: (print("FAILED", m), app.quit()))
        QTimer.singleShot(20000, lambda: shot("3_rendering"))

    shot("0_start")
    w._start()
    w.task.log.connect(lambda m: print("LOG", m, flush=True))
    w.task.progress.connect(lambda n, d, t: print("PROG", n, d, t, flush=True) if t == 0 or d == t else None)
    w.task.done.connect(after_prepare)
    w.task.failed.connect(lambda m: (print("FAILED", m), app.quit()))
    QTimer.singleShot(8000, lambda: shot("1_progress"))
    QTimer.singleShot(900000, app.quit)
    app.exec()


if __name__ == "__main__":
    main()
