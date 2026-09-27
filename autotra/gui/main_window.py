"""메인 창: ① 영상 선택 → ② 번역할 언어 → ③ 출력 위치 → 시작.

시작하면 글자 찾기 → AI 번역까지 진행하고 '번역 검토' 탭을 연다. 확인·수정 후 '영상 만들기'.
('검토 없이 바로 영상까지' 를 켜면 한 번에 끝까지)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout,
                               QWidget)

from ..config import CODECS, CONTAINER_LABELS, ENGINES, ROOT, SOURCE_LANGS, TARGET_LANGS, Settings
from ..ffmpeg_io import probe
from ..project import Project
from ..translator import KIND_KO, KINDS, ollama_models, text_crop
from .style import QSS
from .tasks import FuncTask, PipelineTask, PreviewTask
from .widgets import CompareView, PlayerView, StageChip, StepCard, bgr_to_pixmap, fmt_duration, fmt_time

SETTINGS_FILE = ROOT / "settings.json"
VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv")
FONT_CHOICES = [("자동 (번역 언어 기본 글꼴)", ""), ("맑은 고딕", "malgun.ttf"), ("Noto Sans KR", "NotoSansKR-VF.ttf"),
                ("굴림", "gulim.ttc"), ("바탕", "batang.ttc")]
COL_USE, COL_IMG, COL_TIME, COL_KIND, COL_SRC, COL_DST = range(6)


def _hint(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setObjectName("hint")
    lb.setWordWrap(True)
    return lb


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AutoTra — 영상 속 글자 AI 번역")
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.s = self._load_settings()
        self.qs = QSettings("AutoTra", "AutoTra")
        self.proj: Project | None = None
        self.task: PipelineTask | None = None
        self.preview_task: PreviewTask | None = None
        self._pending_preview: int | None = None
        self._stage_name = ""
        self._stage_t0 = 0.0
        self._filling_table = False
        self._build()
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._apply_settings_to_ui()
        self._refresh_steps()

    # ================================================================== 화면 구성
    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)

        # ---------------- 왼쪽: 단계 카드
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 8, 0)
        lv.setSpacing(10)
        title = QLabel("AutoTra")
        title.setObjectName("title")
        sub = QLabel("영상 속 글자(자막·표지판·제목…)를 AI로 찾아 자연스러운 번역문으로 바꿔 넣습니다")
        sub.setObjectName("subtitle")
        sub.setWordWrap(True)
        lv.addWidget(title)
        lv.addWidget(sub)

        # ① 영상 선택
        self.card1 = StepCard(1, "영상 선택")
        row = QHBoxLayout()
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("번역할 영상 파일")
        self.in_edit.editingFinished.connect(self._input_changed)
        b = QPushButton("찾아보기")
        b.clicked.connect(self._browse_input)
        row.addWidget(self.in_edit, 1)
        row.addWidget(b)
        self.card1.body.addLayout(row)
        self.in_info = QLabel("영상 파일을 창에 끌어다 놓아도 됩니다")
        self.in_info.setObjectName("dropHint")
        self.in_info.setWordWrap(True)
        self.card1.body.addWidget(self.in_info)
        lv.addWidget(self.card1)

        # ② 번역할 언어
        self.card2 = StepCard(2, "번역할 언어")
        form = QFormLayout()
        form.setHorizontalSpacing(10)
        self.src_combo = QComboBox()
        for k, (name, _) in SOURCE_LANGS.items():
            self.src_combo.addItem(name, k)
        self.tgt_combo = QComboBox()
        for k, (name, _) in TARGET_LANGS.items():
            self.tgt_combo.addItem(name, k)
        self.tgt_combo.currentIndexChanged.connect(self._target_changed)
        self.engine_combo = QComboBox()
        for k, name in ENGINES.items():
            self.engine_combo.addItem(name, k)
        self.engine_combo.currentIndexChanged.connect(self._engine_changed)
        form.addRow("영상 속 언어", self.src_combo)
        form.addRow("번역할 언어", self.tgt_combo)
        form.addRow("번역 AI", self.engine_combo)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("sk-ant-… (비우면 ANTHROPIC_API_KEY 환경변수)")
        self.key_label = QLabel("API 키")
        form.addRow(self.key_label, self.key_edit)
        self.card2.body.addLayout(form)
        lv.addWidget(self.card2)

        # ③ 출력 위치
        self.card3 = StepCard(3, "출력 위치")
        row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("저장할 파일 (영상을 고르면 자동으로 채워짐)")
        self.out_edit.editingFinished.connect(self._refresh_steps)
        b = QPushButton("찾아보기")
        b.clicked.connect(self._browse_output)
        row.addWidget(self.out_edit, 1)
        row.addWidget(b)
        self.card3.body.addLayout(row)
        lv.addWidget(self.card3)

        # 실행 버튼
        self.auto_render = QCheckBox("번역 검토 없이 바로 영상까지 만들기")
        lv.addWidget(self.auto_render)
        btns = QHBoxLayout()
        self.start_btn = QPushButton("시작")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn = QPushButton("취소")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setEnabled(False)
        btns.addWidget(self.start_btn, 1)
        btns.addWidget(self.cancel_btn)
        lv.addLayout(btns)
        self.render_btn = QPushButton("검토 끝 → 영상 만들기")
        self.render_btn.setObjectName("secondary")
        self.render_btn.clicked.connect(self._render)
        self.render_btn.setEnabled(False)
        lv.addWidget(self.render_btn)

        # 고급 설정 (접힘)
        self.fold_btn = QToolButton()
        self.fold_btn.setObjectName("fold")
        self.fold_btn.setText("+ 고급 설정")
        self.fold_btn.setCheckable(True)
        self.fold_btn.toggled.connect(self._fold)
        lv.addWidget(self.fold_btn)
        self.adv = self._build_advanced()
        self.adv.setVisible(False)
        lv.addWidget(self.adv)
        lv.addStretch(1)

        # 긴 선택지(번역 AI 이름 등) 때문에 왼쪽 패널이 넓어지지 않게
        for cb in left.findChildren(QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(430)
        split.addWidget(scroll)

        # ---------------- 오른쪽: 탭
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_progress_tab(), "진행 상황")
        self.tabs.addTab(self._build_review_tab(), "번역 검토")
        self.player = PlayerView()
        self.player.openFolder.connect(self._open_folder)
        pw = QWidget()
        pl = QVBoxLayout(pw)
        pl.setContentsMargins(12, 12, 12, 12)
        pl.addWidget(self.player)
        self.tabs.addTab(pw, "결과 보기")
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([470, 970])

    def _build_advanced(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        f = QFormLayout()
        f.setHorizontalSpacing(10)
        self.llm_combo = QComboBox()
        self.llm_combo.setEditable(True)
        self.vlm_combo = QComboBox()
        self.vlm_combo.setEditable(True)
        self.claude_model = QLineEdit()
        f.addRow("로컬 번역 모델", self.llm_combo)
        f.addRow("로컬 이미지 확인 모델", self.vlm_combo)
        f.addRow("Claude 모델", self.claude_model)
        self.read_check = QCheckBox("AI가 글자 이미지를 직접 보고 OCR 오류 고치기")
        self.review_pass = QCheckBox("번역 후 한 번 더 감수 (번역투·어색한 문장 교정)")
        f.addRow(self.read_check)
        f.addRow(self.review_pass)
        self.glossary = QPlainTextEdit()
        self.glossary.setPlaceholderText("용어집 (한 줄에 하나)\n예) Mark = 마크\nThe Return = 귀환")
        self.glossary.setFixedHeight(80)
        f.addRow("용어집", self.glossary)
        self.sample_spin = QDoubleSpinBox()
        self.sample_spin.setRange(0.05, 2.0)
        self.sample_spin.setSingleStep(0.05)
        self.sample_spin.setSuffix(" 초마다")
        f.addRow("글자 찾기 간격", self.sample_spin)
        self.minpx_spin = QSpinBox()
        self.minpx_spin.setRange(6, 200)
        self.minpx_spin.setSuffix(" px")
        f.addRow("최소 글자 높이", self.minpx_spin)
        self.minconf_spin = QDoubleSpinBox()
        self.minconf_spin.setRange(0.1, 0.95)
        self.minconf_spin.setSingleStep(0.05)
        f.addRow("최소 인식 확신도", self.minconf_spin)
        self.mindur_spin = QDoubleSpinBox()
        self.mindur_spin.setRange(0.0, 5.0)
        self.mindur_spin.setSingleStep(0.1)
        self.mindur_spin.setSuffix(" 초")
        f.addRow("최소 표시 시간", self.mindur_spin)
        self.font_combo = QComboBox()
        for name, file in FONT_CHOICES:
            self.font_combo.addItem(name, file)
        self.font_combo.addItem("파일에서 고르기…", "__pick__")
        self.font_combo.activated.connect(self._font_picked)
        f.addRow("글꼴", self.font_combo)
        self.size_spin = QSpinBox()
        self.size_spin.setRange(50, 200)
        self.size_spin.setSuffix(" %")
        f.addRow("번역 글자 크기", self.size_spin)
        self.container_combo = QComboBox()
        for k, label in CONTAINER_LABELS.items():
            self.container_combo.addItem(label, k)
        self.container_combo.currentIndexChanged.connect(self._container_changed)
        self.codec_combo = QComboBox()
        f.addRow("출력 형식", self.container_combo)
        f.addRow("영상 코덱", self.codec_combo)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(0, 51)
        f.addRow("화질 (낮을수록 고화질)", self.quality_spin)
        self.reanalyze = QCheckBox("이전 분석 결과를 쓰지 않고 처음부터 다시 분석")
        f.addRow(self.reanalyze)
        v.addLayout(f)
        return w

    def _build_progress_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(10)
        chips = QHBoxLayout()
        self.chips = {"find": StageChip("①", "글자 찾기"), "translate": StageChip("②", "AI 번역"),
                      "render": StageChip("③", "영상 출력")}
        for c in self.chips.values():
            chips.addWidget(c, 1)
        v.addLayout(chips)
        self.stage_label = QLabel("대기 중")
        self.stage_label.setObjectName("stageTitle")
        v.addWidget(self.stage_label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setFormat("")
        v.addWidget(self.bar)
        eta = QHBoxLayout()
        self.eta_label = QLabel("남은 시간 -")
        self.eta_label.setObjectName("eta")
        self.eta_sub = QLabel("")
        self.eta_sub.setObjectName("etaSub")
        eta.addWidget(self.eta_label)
        eta.addStretch(1)
        eta.addWidget(self.eta_sub)
        v.addLayout(eta)
        self.live = CompareView("영상 출력이 시작되면 원본과 결과가 실시간으로 표시됩니다")
        v.addWidget(self.live, 3)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(3000)
        v.addWidget(self.logbox, 1)
        return w

    def _build_review_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 12, 12, 12)
        v.addWidget(_hint("체크를 끄면 그 글자는 원본 그대로 둡니다. 번역 칸을 더블클릭해 고칠 수 있고, ' / ' 는 줄바꿈입니다. "
                          "줄을 고르면 아래에 그 장면의 원본·결과 미리보기가 나옵니다."))
        vs = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["사용", "글자", "시간", "종류", "원문", "번역"])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(COL_USE, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_IMG, QHeaderView.Fixed)
        hh.setSectionResizeMode(COL_TIME, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_KIND, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_SRC, QHeaderView.Stretch)
        hh.setSectionResizeMode(COL_DST, QHeaderView.Stretch)
        self.table.setColumnWidth(COL_IMG, 180)
        self.table.verticalHeader().setDefaultSectionSize(48)
        self.table.setIconSize(QPixmap(176, 44).size())
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self._table_edited)
        self.table.itemSelectionChanged.connect(self._row_selected)
        vs.addWidget(self.table)
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.retr_btn = QPushButton("선택한 줄 다시 번역")
        self.retr_btn.clicked.connect(self._retranslate)
        self.all_on = QPushButton("모두 사용")
        self.all_on.clicked.connect(lambda: self._set_all(True))
        self.all_off = QPushButton("모두 끄기")
        self.all_off.clicked.connect(lambda: self._set_all(False))
        row.addWidget(self.retr_btn)
        row.addWidget(self.all_on)
        row.addWidget(self.all_off)
        row.addStretch(1)
        self.scrub_label = QLabel("장면 이동")
        self.scrub_label.setObjectName("hint")
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setMinimumWidth(260)
        self.scrub.sliderReleased.connect(lambda: self._request_preview(self.scrub.value()))
        self.scrub.valueChanged.connect(self._scrub_moved)
        row.addWidget(self.scrub_label)
        row.addWidget(self.scrub, 1)
        bv.addLayout(row)
        self.review_view = CompareView("줄을 고르면 그 장면을 미리 바꿔 봅니다 (처음 한 번은 AI 모델을 불러오느라 몇 초 걸림)")
        bv.addWidget(self.review_view, 1)
        vs.addWidget(bottom)
        vs.setSizes([420, 380])
        v.addWidget(vs, 1)
        return w

    # ================================================================== 설정
    def _load_settings(self) -> Settings:
        try:
            return Settings.from_dict(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return Settings()

    def _save_settings(self):
        try:
            SETTINGS_FILE.write_text(json.dumps(self.s.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
            self.qs.setValue("api_key", self.key_edit.text().strip())
        except OSError:
            pass

    def _apply_settings_to_ui(self):
        s = self.s
        self.in_edit.setText(s.input_path)
        self.out_edit.setText(s.output_path)
        self._set_combo(self.src_combo, s.source_lang)
        self._set_combo(self.tgt_combo, s.target_lang)
        self._set_combo(self.engine_combo, s.engine)
        self.key_edit.setText(str(self.qs.value("api_key", "") or ""))
        self.claude_model.setText(s.claude_model)
        self.read_check.setChecked(s.ai_read_check)
        self.review_pass.setChecked(s.review_pass)
        self.glossary.setPlainText(s.glossary)
        self.sample_spin.setValue(s.sample_sec)
        self.minpx_spin.setValue(s.min_text_px)
        self.minconf_spin.setValue(s.min_conf)
        self.mindur_spin.setValue(s.min_duration_sec)
        self.size_spin.setValue(int(round(s.size_scale * 100)))
        idx = self.font_combo.findData(s.font_regular)
        if idx < 0 and s.font_regular:
            self.font_combo.insertItem(self.font_combo.count() - 1, Path(s.font_regular).name, s.font_regular)
            idx = self.font_combo.findData(s.font_regular)
        self.font_combo.setCurrentIndex(max(0, idx))
        self._set_combo(self.container_combo, s.container)
        self._container_changed()
        self._set_combo(self.codec_combo, s.video_codec)
        self.quality_spin.setValue(s.quality)
        for combo, cur in ((self.llm_combo, s.ollama_llm), (self.vlm_combo, s.ollama_vlm)):
            combo.addItem(cur)
        self._engine_changed()
        t = FuncTask(ollama_models, s.ollama_url)
        t.result.connect(self._got_models)
        t.error.connect(lambda e: None)
        t.finished.connect(t.deleteLater)
        self._models_task = t
        t.start()
        if s.input_path and Path(s.input_path).exists():
            self._input_changed()

    def _got_models(self, names: list[str]):
        for combo in (self.llm_combo, self.vlm_combo):
            cur = combo.currentText()
            combo.clear()
            combo.addItems(sorted(set(names) | {cur}))
            combo.setCurrentText(cur)

    def _collect(self) -> Settings:
        s = self.s
        s.input_path = self.in_edit.text().strip()
        s.output_path = self.out_edit.text().strip()
        s.source_lang = self.src_combo.currentData()
        s.target_lang = self.tgt_combo.currentData()
        s.engine = self.engine_combo.currentData()
        s.api_key = self.key_edit.text().strip()
        s.claude_model = self.claude_model.text().strip() or s.claude_model
        s.ollama_llm = self.llm_combo.currentText().strip() or s.ollama_llm
        s.ollama_vlm = self.vlm_combo.currentText().strip() or s.ollama_vlm
        s.ai_read_check = self.read_check.isChecked()
        s.review_pass = self.review_pass.isChecked()
        s.glossary = self.glossary.toPlainText()
        s.sample_sec = self.sample_spin.value()
        s.min_text_px = self.minpx_spin.value()
        s.min_conf = self.minconf_spin.value()
        s.min_duration_sec = self.mindur_spin.value()
        s.size_scale = self.size_spin.value() / 100
        font = self.font_combo.currentData()
        s.font_regular = font if font and font != "__pick__" else ""
        s.font_bold = "" if not s.font_regular else s.font_regular
        s.container = self.container_combo.currentData()
        s.video_codec = self.codec_combo.currentData()
        s.quality = self.quality_spin.value()
        if s.output_path:
            s.output_path = str(Path(s.output_path).with_suffix("." + s.container))
            self.out_edit.setText(s.output_path)
        self._save_settings()
        return s

    @staticmethod
    def _set_combo(combo: QComboBox, data):
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    # ================================================================== ①②③ 입력
    def _browse_input(self):
        start = str(Path(self.in_edit.text()).parent) if self.in_edit.text() else str(Path.home() / "Videos")
        p, _ = QFileDialog.getOpenFileName(self, "번역할 영상 선택", start,
                                           "영상 (" + " ".join("*" + e for e in VIDEO_EXT) + ");;모든 파일 (*)")
        if p:
            self.in_edit.setText(p)
            self._input_changed(force_output=True)

    def _browse_output(self):
        cont = self.container_combo.currentData()
        start = self.out_edit.text() or self.in_edit.text()
        p, _ = QFileDialog.getSaveFileName(self, "저장할 위치", start, f"{cont.upper()} (*.{cont})")
        if p:
            self.out_edit.setText(p)
            self._refresh_steps()

    def _suggest_output(self) -> str:
        inp = Path(self.in_edit.text().strip())
        lang = self.tgt_combo.currentData()
        return str(inp.with_name(f"{inp.stem}_{lang}.{self.container_combo.currentData()}"))

    def _input_changed(self, force_output: bool = False):
        path = self.in_edit.text().strip().strip('"')
        self.in_edit.setText(path)
        if not path or not Path(path).is_file():
            self.in_info.setText("영상 파일을 창에 끌어다 놓아도 됩니다")
            self._refresh_steps()
            return
        out = self.out_edit.text().strip()
        if force_output or not out or Path(out).resolve() == Path(path).resolve():
            self.out_edit.setText(self._suggest_output())
        try:
            info = probe(path)
            self.in_info.setText(f"{info.width}×{info.height} · {info.fps_float:.2f}fps · {fmt_time(info.duration)} · "
                                 f"오디오 {len(info.audio_codecs)}개")
        except Exception as e:  # noqa: BLE001
            self.in_info.setText(f"영상 정보를 읽지 못했습니다: {e}")
        self._info_base = self.in_info.text()
        proj = Project.load(path)
        if proj and proj.matches_file() and proj.tracks:
            self.proj = proj
            self._fill_table()
            self._update_info()
            self.render_btn.setEnabled(any(t.dst for t in proj.tracks))
        else:
            self.proj = None
            self.table.setRowCount(0)
            self.render_btn.setEnabled(False)
        self._refresh_steps()

    def _update_info(self):
        if self.proj is None:
            return
        done = sum(1 for t in self.proj.tracks if t.dst)
        self.in_info.setText(getattr(self, "_info_base", "") +
                             f"\n작업 기록: 글자 {len(self.proj.tracks)}개, 번역 {done}개 (다시 시작하면 이어서 사용)")

    def _target_changed(self):
        out = self.out_edit.text().strip()
        if out and self.in_edit.text().strip():
            stem = Path(self.in_edit.text().strip()).stem
            if Path(out).stem.startswith(stem + "_"):
                self.out_edit.setText(self._suggest_output())
        self._refresh_steps()

    def _engine_changed(self):
        claude = self.engine_combo.currentData() == "claude"
        self.key_edit.setVisible(claude)
        self.key_label.setVisible(claude)

    def _container_changed(self):
        cont = self.container_combo.currentData()
        cur = self.codec_combo.currentData()
        self.codec_combo.clear()
        for label, codec in CODECS.get(cont, []):
            self.codec_combo.addItem(label, codec)
        self._set_combo(self.codec_combo, cur)
        out = self.out_edit.text().strip()
        if out:
            self.out_edit.setText(str(Path(out).with_suffix("." + cont)))

    def _font_picked(self, idx: int):
        if self.font_combo.itemData(idx) != "__pick__":
            return
        p, _ = QFileDialog.getOpenFileName(self, "글꼴 파일", "C:/Windows/Fonts", "글꼴 (*.ttf *.otf *.ttc)")
        if p:
            self.font_combo.insertItem(idx, Path(p).name, p)
            self.font_combo.setCurrentIndex(idx)
        else:
            self.font_combo.setCurrentIndex(0)

    def _fold(self, on: bool):
        self.adv.setVisible(on)
        self.fold_btn.setText(("− " if on else "+ ") + "고급 설정")

    def _refresh_steps(self):
        inp = self.in_edit.text().strip()
        out = self.out_edit.text().strip()
        ok1 = bool(inp) and Path(inp).is_file()
        ok3 = bool(out) and ok1 and Path(out).resolve() != Path(inp).resolve()
        self.card1.set_ready(ok1)
        self.card2.set_ready(ok1)
        self.card3.set_ready(ok3)
        busy = self.task is not None and self.task.isRunning()
        self.start_btn.setEnabled(ok1 and ok3 and not busy)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(VIDEO_EXT):
                self.in_edit.setText(p)
                self._input_changed(force_output=True)
                break

    # ================================================================== 실행
    def _start(self):
        s = self._collect()
        if not Path(s.input_path).is_file():
            QMessageBox.warning(self, "영상 선택", "번역할 영상 파일을 골라 주세요.")
            return
        if Path(s.output_path).exists() and self.auto_render.isChecked():
            if QMessageBox.question(self, "덮어쓰기", f"이미 파일이 있습니다. 덮어쓸까요?\n{s.output_path}") != QMessageBox.Yes:
                return
        proj = Project.load(s.input_path)
        reuse = (proj is not None and proj.matches_file() and proj.source_lang == s.source_lang
                 and bool(proj.tracks) and not self.reanalyze.isChecked())
        need_tr = (not reuse or proj.target_lang != s.target_lang
                   or not any(t.dst for t in proj.tracks if t.enabled))
        if reuse and not need_tr:
            ans = QMessageBox.question(self, "이전 번역", "이 영상은 이미 번역해 둔 결과가 있습니다.\n"
                                       "예: 기존 번역을 그대로 쓰기\n아니요: 처음부터 다시 번역하기")
            need_tr = ans != QMessageBox.Yes
        if reuse and need_tr:
            for t in proj.tracks:
                t.dst = ""
        self._run(PipelineTask(s, proj if reuse else None, not reuse, need_tr, self.auto_render.isChecked()))

    def _render(self):
        if self.proj is None:
            return
        s = self._collect()
        if not s.output_path:
            QMessageBox.warning(self, "출력 위치", "저장할 위치를 정해 주세요.")
            return
        if Path(s.output_path).exists():
            if QMessageBox.question(self, "덮어쓰기", f"이미 파일이 있습니다. 덮어쓸까요?\n{s.output_path}") != QMessageBox.Yes:
                return
        n = sum(1 for t in self.proj.tracks if t.enabled and t.dst.strip())
        if n == 0:
            QMessageBox.warning(self, "번역 없음", "바꿔 넣을 번역이 없습니다. 번역 검토 표를 확인하세요.")
            return
        self.player.stop()
        PreviewTask.release()
        self.proj.save()
        self._run(PipelineTask(s, self.proj, False, False, True))

    def _retranslate(self):
        if self.proj is None:
            return
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        ids = [self.table.item(r, COL_USE).data(Qt.UserRole) for r in rows]
        if not ids:
            QMessageBox.information(self, "다시 번역", "다시 번역할 줄을 먼저 고르세요.")
            return
        s = self._collect()
        for t in self.proj.tracks:
            if t.id in ids:
                t.dst = ""
        self._run(PipelineTask(s, self.proj, False, True, False, only=ids))

    def _run(self, task: PipelineTask):
        self.task = task
        task.log.connect(self._log)
        task.stage.connect(self._stage)
        task.progress.connect(self._progress)
        task.status.connect(self._status)
        task.preview.connect(lambda f, out, orig: self.live.set_images(orig, out))
        task.project_ready.connect(self._project_ready)
        task.done.connect(self._done)
        task.failed.connect(self._failed)
        task.finished.connect(self._finished)
        for key, chip in self.chips.items():
            chip.set_state("wait")
        self.tabs.setCurrentIndex(0)
        self.start_btn.setEnabled(False)
        self.render_btn.setEnabled(False)
        self.retr_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.bar.setValue(0)
        self._stage_name = ""
        self._t_run = time.time()
        self._tick_timer.start(1000)
        task.start()

    def _cancel(self):
        if self.task and self.task.isRunning():
            self.task.stop()
            self.cancel_btn.setEnabled(False)
            self._log("취소하는 중…")

    def _log(self, msg: str):
        self.logbox.appendPlainText(f"[{datetime.now():%H:%M:%S}] {msg}")

    def _stage(self, key: str, state: str, text: str):
        if key in self.chips:
            self.chips[key].set_state(state, text)

    def _progress(self, name: str, done: int, total: int):
        now = time.time()
        if name != self._stage_name:
            self._stage_name, self._stage_t0, self._stage_d0 = name, now, done
            self._eta_hist = []
        self.stage_label.setText(name)
        if total <= 0:
            self.bar.setRange(0, 0)             # 진행률을 알 수 없으면 움직이는 막대
            self.eta_label.setText("남은 시간 계산 중…")
            self.eta_sub.setText(f"경과 {fmt_duration(now - self._t_run)}")
            return
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(done / total * 1000))
        self.bar.setFormat(f"{done / total * 100:.1f}%  ({done:,} / {total:,})")
        if self._stage_name.startswith("③"):
            return                               # 영상 출력은 _status에서 더 자세히
        el = now - self._stage_t0
        d = done - self._stage_d0
        if d > 0 and el > 1.0:
            eta = el / d * (total - done)
            self._show_eta(eta, extra=f"경과 {fmt_duration(now - self._t_run)}")

    def _show_eta(self, eta: float, extra: str = ""):
        finish = datetime.now() + timedelta(seconds=eta)
        self.eta_label.setText(f"남은 시간 약 {fmt_duration(eta)}")
        self.eta_sub.setText(f"완료 예상 {finish:%H:%M:%S}" + (f" · {extra}" if extra else ""))

    def _status(self, d: dict):
        st = d.get("stats", {})
        extra = (f"속도 {d['fps']:.1f} fps · 영상 위치 {fmt_time(d['pos'])} · 글자 {d['active']}개 처리 중 · "
                 f"AI 지우기 {st.get('ai', 0)} / 재사용 {st.get('reuse', 0) + st.get('plate', 0)}")
        if d["done"] > 5:
            self._show_eta(d["eta"], extra)
        else:
            self.eta_sub.setText(extra)

    def _project_ready(self, proj: Project):
        self.proj = proj
        self._fill_table()
        self._update_info()

    def _done(self, info: dict):
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000)
        self.eta_label.setText(f"완료 · 총 {fmt_duration(time.time() - self._t_run)}")
        self.eta_sub.setText(datetime.now().strftime("%H:%M:%S 완료"))
        if info.get("rendered"):
            self.stage_label.setText("영상 출력 완료")
            self.player.load(self.s.output_path, self.s.input_path)
            self.tabs.setCurrentIndex(2)
            QApplication.alert(self)
        else:
            self.stage_label.setText("번역 완료 — '번역 검토' 탭에서 확인·수정한 뒤 '영상 만들기'를 누르세요")
            self.tabs.setCurrentIndex(1)
            if self.table.rowCount():
                self.table.selectRow(0)
            QApplication.alert(self)

    def _failed(self, msg: str):
        self.bar.setRange(0, 1000)
        self.stage_label.setText("중단됨")
        self.eta_label.setText("남은 시간 -")
        self._log("오류: " + msg)
        QMessageBox.warning(self, "AutoTra", msg)

    def _tick(self):
        """진행률을 모르는 단계(AI 모델 준비 등)에서도 경과 시간이 움직이게."""
        if self.bar.maximum() == 0 and self.task is not None:
            self.eta_sub.setText(f"경과 {fmt_duration(time.time() - self._t_run)}")

    def _finished(self):
        self._tick_timer.stop()
        self.cancel_btn.setEnabled(False)
        self.retr_btn.setEnabled(True)
        self.render_btn.setEnabled(self.proj is not None and any(t.dst for t in self.proj.tracks))
        self.task = None
        self._refresh_steps()

    # ================================================================== 번역 검토 표
    def _fill_table(self):
        proj = self.proj
        self._filling_table = True
        self.table.setRowCount(0)
        if proj is None:
            self._filling_table = False
            return
        self.table.setRowCount(len(proj.tracks))
        for r, t in enumerate(proj.tracks):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            use.setCheckState(Qt.Checked if t.enabled else Qt.Unchecked)
            use.setData(Qt.UserRole, t.id)
            self.table.setItem(r, COL_USE, use)
            img = QTableWidgetItem()
            img.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            try:
                c = text_crop(proj, t, 24)
                if c is not None:
                    s = min(176 / c.shape[1], 44 / c.shape[0], 1.0)
                    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else c
                    img.setIcon(QIcon(bgr_to_pixmap(c)))
            except Exception:  # noqa: BLE001
                pass
            self.table.setItem(r, COL_IMG, img)
            tm = QTableWidgetItem(f"{fmt_time(t.start / proj.fps)}\n~{fmt_time((t.end + 1) / proj.fps)}")
            tm.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(r, COL_TIME, tm)
            kind = QComboBox()
            for k in KINDS:
                kind.addItem(KIND_KO[k], k)
            self._set_combo(kind, t.kind or "other")
            kind.currentIndexChanged.connect(lambda _i, tid=t.id, cb=kind: self._kind_changed(tid, cb))
            self.table.setCellWidget(r, COL_KIND, kind)
            src = QTableWidgetItem(t.text.replace("\n", " / "))
            src.setToolTip(t.note)
            self.table.setItem(r, COL_SRC, src)
            self.table.setItem(r, COL_DST, QTableWidgetItem(t.dst.replace("\n", " / ")))
        self._filling_table = False
        self.scrub.setRange(0, max(0, proj.n_frames - 1))

    def _track_of_row(self, r: int):
        it = self.table.item(r, COL_USE)
        if it is None or self.proj is None:
            return None
        tid = it.data(Qt.UserRole)
        return next((t for t in self.proj.tracks if t.id == tid), None)

    def _table_edited(self, item: QTableWidgetItem):
        if self._filling_table:
            return
        t = self._track_of_row(item.row())
        if t is None:
            return
        c = item.column()
        if c == COL_USE:
            t.enabled = item.checkState() == Qt.Checked
        elif c == COL_SRC:
            t.src = item.text().replace(" / ", "\n").strip()
        elif c == COL_DST:
            t.dst = item.text().replace(" / ", "\n").strip()
        self.proj.save()
        if c in (COL_USE, COL_DST):
            self._request_preview(self._preview_frame_for(t))

    def _kind_changed(self, tid: int, cb: QComboBox):
        t = next((t for t in self.proj.tracks if t.id == tid), None) if self.proj else None
        if t is not None:
            t.kind = cb.currentData()
            self.proj.save()

    def _set_all(self, on: bool):
        for r in range(self.table.rowCount()):
            self.table.item(r, COL_USE).setCheckState(Qt.Checked if on else Qt.Unchecked)

    @staticmethod
    def _preview_frame_for(t) -> int:
        # 대표 장면 (글자가 가장 또렷한 장면)
        return int(t.ref_frame)

    def _row_selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        if len(rows) != 1:
            return
        t = self._track_of_row(rows.pop())
        if t is not None:
            f = self._preview_frame_for(t)
            self.scrub.blockSignals(True)
            self.scrub.setValue(f)
            self.scrub.blockSignals(False)
            self._scrub_moved(f)
            self._request_preview(f)

    def _scrub_moved(self, f: int):
        if self.proj:
            self.scrub_label.setText(f"장면 {fmt_time(f / self.proj.fps)}")

    def _request_preview(self, f: int):
        if self.proj is None or (self.task is not None and self.task.isRunning()):
            return
        if self.preview_task is not None and self.preview_task.isRunning():
            self._pending_preview = f              # 끝나면 마지막 요청만 처리
            return
        s = self._collect()
        self.preview_task = PreviewTask(self.proj, s, f)
        self.preview_task.result.connect(lambda _f, o, r: self.review_view.set_images(o, r))
        self.preview_task.error.connect(lambda e: self._log("미리보기 실패: " + e))
        self.preview_task.finished.connect(self._preview_finished)
        self.preview_task.start()

    def _preview_finished(self):
        nxt, self._pending_preview = self._pending_preview, None
        if nxt is not None:
            QTimer.singleShot(0, lambda: self._request_preview(nxt))

    # ================================================================== 기타
    def _open_folder(self):
        p = Path(self.s.output_path)
        if p.exists():
            subprocess.Popen(["explorer", "/select,", str(p)])
        elif p.parent.exists():
            os.startfile(str(p.parent))  # noqa: S606

    def closeEvent(self, e):
        if self.task is not None and self.task.isRunning():
            if QMessageBox.question(self, "종료", "작업이 진행 중입니다. 취소하고 닫을까요?") != QMessageBox.Yes:
                e.ignore()
                return
            self.task.stop()
            self.task.wait(15000)
        self._collect()
        if self.proj is not None:
            self.proj.save()
        self.player.stop()
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("AutoTra")
    app.setStyleSheet(QSS)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
