"""화면 구성 요소: 이미지 보기, 원본/결과 비교, 단계 표시, 단계 카드, 결과 영상 플레이어."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout,
                               QWidget)


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_duration(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}시간 {m}분"
    if m:
        return f"{m}분 {s:02d}초"
    return f"{s}초"


def bgr_to_pixmap(img: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class ImageView(QLabel):
    """비율을 유지하며 크기에 맞춰 이미지를 보여준다."""

    def __init__(self, placeholder: str = ""):
        super().__init__(placeholder)
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 120)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._pm: QPixmap | None = None

    def set_image(self, img: np.ndarray | None):
        self._pm = bgr_to_pixmap(img) if img is not None else None
        self._refresh()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._refresh()

    def _refresh(self):
        if self._pm is not None:
            self.setPixmap(self._pm.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class CompareView(QWidget):
    """원본 | 번역 결과 나란히."""

    def __init__(self, hint: str = "미리보기가 여기에 표시됩니다"):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.left, self.right = ImageView(hint), ImageView("")
        for title, view in (("원본", self.left), ("번역 결과", self.right)):
            box = QVBoxLayout()
            cap = QLabel(title)
            cap.setObjectName("hint")
            box.addWidget(cap)
            box.addWidget(view, 1)
            lay.addLayout(box, 1)

    def set_images(self, orig, out):
        self.left.set_image(orig)
        self.right.set_image(out)


class StageChip(QFrame):
    def __init__(self, num: str, title: str):
        super().__init__()
        self.setObjectName("stageChip")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(1)
        t = QLabel(f"{num} {title}")
        t.setObjectName("stageTitle")
        self.state = QLabel("대기")
        self.state.setObjectName("stageState")
        lay.addWidget(t)
        lay.addWidget(self.state)

    def set_state(self, state: str, text: str = ""):
        self.setProperty("state", state)
        self.style().unpolish(self)
        self.style().polish(self)
        label = {"run": "진행 중", "done": "완료", "skip": "건너뜀", "fail": "실패", "wait": "대기"}.get(state, state)
        self.state.setText(f"{label}" + (f" · {text}" if text else ""))


class StepCard(QFrame):
    """① ② ③ 번호가 붙은 단계 카드."""

    def __init__(self, num: int, title: str):
        super().__init__()
        self.setObjectName("stepCard")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        head = QHBoxLayout()
        n = QLabel(str(num))
        n.setObjectName("stepNum")
        n.setAlignment(Qt.AlignCenter)
        t = QLabel(title)
        t.setObjectName("stepTitle")
        head.addWidget(n)
        head.addWidget(t, 1)
        outer.addLayout(head)
        self.body = QVBoxLayout()
        self.body.setSpacing(6)
        outer.addLayout(self.body)

    def set_ready(self, ok: bool):
        self.setProperty("ready", "true" if ok else "false")
        self.style().unpolish(self)
        self.style().polish(self)


class PlayerView(QWidget):
    """결과 영상 재생 (원본 ↔ 결과 전환 시 같은 위치 유지)."""

    openFolder = Signal()

    def __init__(self):
        super().__init__()
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        from PySide6.QtMultimediaWidgets import QVideoWidget

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.video = QVideoWidget()
        self.video.setMinimumHeight(240)
        self.player.setVideoOutput(self.video)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.info = QLabel("영상 출력이 끝나면 여기에서 결과를 바로 재생할 수 있습니다.")
        self.info.setObjectName("hint")
        lay.addWidget(self.info)
        lay.addWidget(self.video, 1)
        ctl = QHBoxLayout()
        self.play_btn = QPushButton("▶ 재생")
        self.play_btn.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.player.setPosition)
        self.time = QLabel("00:00.0 / 00:00.0")
        self.time.setObjectName("hint")
        self.switch_btn = QPushButton("원본 보기")
        self.switch_btn.setCheckable(True)
        self.switch_btn.toggled.connect(self._switch)
        folder = QPushButton("폴더 열기")
        folder.clicked.connect(self.openFolder.emit)
        for w in (self.play_btn, self.slider, self.time, self.switch_btn, folder):
            ctl.addWidget(w, 1 if w is self.slider else 0)
        lay.addLayout(ctl)
        self.player.positionChanged.connect(self._pos)
        self.player.durationChanged.connect(lambda d: self.slider.setRange(0, d))
        self.player.playbackStateChanged.connect(self._state)
        self.paths = ("", "")
        for w in (self.play_btn, self.slider, self.switch_btn):
            w.setEnabled(False)

    def load(self, result: str, original: str):
        self.paths = (result, original)
        self.switch_btn.blockSignals(True)
        self.switch_btn.setChecked(False)
        self.switch_btn.setText("원본 보기")
        self.switch_btn.blockSignals(False)
        self.player.setSource(QUrl.fromLocalFile(result))
        self.info.setText(f"결과: {result}")
        for w in (self.play_btn, self.slider, self.switch_btn):
            w.setEnabled(True)

    def stop(self):
        self.player.stop()
        self.player.setSource(QUrl())

    def toggle(self):
        from PySide6.QtMultimedia import QMediaPlayer

        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _switch(self, show_original: bool):
        from PySide6.QtMultimedia import QMediaPlayer

        pos = self.player.position()
        playing = self.player.playbackState() == QMediaPlayer.PlayingState
        self.player.setSource(QUrl.fromLocalFile(self.paths[1] if show_original else self.paths[0]))
        self.player.setPosition(pos)
        if playing:
            self.player.play()
        self.switch_btn.setText("결과 보기" if show_original else "원본 보기")
        self.info.setText(("원본: " if show_original else "결과: ") + (self.paths[1] if show_original else self.paths[0]))

    def _pos(self, p: int):
        if not self.slider.isSliderDown():
            self.slider.setValue(p)
        self.time.setText(f"{fmt_time(p / 1000)} / {fmt_time(self.player.duration() / 1000)}")

    def _state(self, st):
        from PySide6.QtMultimedia import QMediaPlayer

        self.play_btn.setText("❚❚ 일시정지" if st == QMediaPlayer.PlayingState else "▶ 재생")
