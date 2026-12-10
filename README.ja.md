# AutoTra — 動画内の文字をAI翻訳

<p align="center">
  <a href="README.md">한국어</a> ·
  <a href="README.en.md">English</a> ·
  <b>日本語</b> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/images/hero.ja.svg" width="100%" alt="動画の場面にある英語のタイトル・標識・字幕が同じ場所で日本語に変わるイメージ図">
</p>

<p align="center">
  <a href="#実行">実行</a> ·
  <a href="#処理の流れ">処理の流れ</a> ·
  <a href="#翻訳aiの選択">翻訳AIの選択</a> ·
  <a href="#フォルダ構成">フォルダ構成</a> ·
  <a href="#速度rtx-3060-12gb720pテスト動画">速度</a>
</p>

<p align="center">
  <a href="https://discord.gg/fQasmAYw9D"><img src="https://img.shields.io/badge/Discord-%E5%8F%82%E5%8A%A0-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3DA639" alt="License: MIT"></a>
</p>

動画の画面に焼き込まれた文字（ハードサブ、標識、看板、タイトル、ゲームUIなど）をAIで見つけて消し、
**同じ位置・傾き・色・縁取り・大きさで自然な訳文**を入れた新しい動画を作ります。
リアルタイム翻訳ではなく、動画を入れると翻訳済みの動画ファイルを出力します。

| 動画内の言語 | 翻訳先の言語 | 出力形式 |
|---|---|---|
| 英語・日本語・中国語（簡体字/繁体字）・韓国語・フランス語・ドイツ語・スペイン語・ロシア語 | 韓国語・英語・日本語・中国語（簡体字） | MP4・MKV・MOV |

アプリの画面は現在韓国語のみです。翻訳先は韓国語が最も調整されています。

<sub>上の図は `tests/make_test_video.py` の文言をもとに描いたイメージで、実際の出力動画ではありません。</sub>

## 実行

**必要なもの**：Windows、Python 3.12、NVIDIA GPU、[FFmpeg](https://github.com/BtbN/FFmpeg-Builds/releases)、[Ollama](https://ollama.com/download)（Claude APIだけを使う場合は不要）

1. `ffmpeg.exe` と `ffprobe.exe` を `tools/ffmpeg/` に入れる（PATHにあれば不要）
2. `setup.bat` — 初回のみ。ライブラリとAIモデルをダウンロードします（PyTorchだけで数GB）
3. `run.bat` — アプリを起動

### 使い方（GUI）

<p align="center">
  <img src="docs/images/app.png" width="100%" alt="動画、言語、出力先を順に選ぶAutoTraの画面">
</p>

1. **영상 선택**（動画を選択）— 参照するか、ウィンドウにドロップ
2. **번역할 언어**（言語）— 動画内の言語、翻訳先の言語、翻訳AIを選択
3. **출력 위치**（出力先）— `元の名前_ko.mp4` のように自動で入力されます
4. **시작**（開始）— 文字検出とAI翻訳が終わると **번역 검토**（訳文の確認）タブが開きます
   - 訳文をダブルクリックで編集、チェックを外すと原文のまま、選んだ行だけ再翻訳も可能
   - 行を選ぶと、その場面を **原本 | 結果** でプレビュー（スライダーで他の場面も確認可能）
5. **검토 끝 → 영상 만들기**（確認完了 → 動画を作成）— 進捗、残り時間、速度、リアルタイムプレビューを表示
6. 完成したら **결과 보기**（結果を見る）タブで再生し、原本と結果を切り替えられます

`번역 검토 없이 바로 영상까지 만들기` をオンにすると、確認なしで最後まで進みます。
解析と翻訳の結果は `cache/<動画名>/` に保存され、同じ動画を開くと続きから使えます。

## 処理の流れ

<p align="center">
  <img src="docs/images/pipeline.ja.svg" width="100%" alt="文字検出、原文確認、翻訳、校正、消去、描画、出力の7段階">
</p>

<details>
<summary><b>各段階の詳しい説明</b></summary>
<br>

| 段階 | 担当 | 内容 |
|---|---|---|
| ① 文字検出 | OCR AI（PP-OCRv6、GPU）+ プログラム | 0.2秒ごとと場面の切り替わりごとに文字を探し、同じ文字を時間軸でつなげます。間のフレームを比較し、文字が現れて消える**正確なフレーム**を見つけます。複数行の字幕は1つの段落にまとめます |
| ② 原文確認 | ビジョンAI（qwen2.5vl または Claude） | 文字の画像を直接見てOCRの誤りを直し、種類（字幕/標識/タイトル/UI/クレジット/ロゴ）と場面を把握します |
| ③ 翻訳 | 翻訳AI（EXAONE 3.5 または Claude） | **動画全体の文字を時系列で一度に**渡し、文脈・口調・用語をそろえて翻訳します。種類別のローカライズ規則と文字数の上限に従います |
| ④ 校正 | 同じAI | 翻訳調、直訳、不自然な文を直し、用語を統一します。他の言語が混ざったり原文のままだったりすると自動で再依頼します |
| ⑤ 消去 | LaMa（GPU）/ なめらかな塗りつぶし | 縁取りやにじみを含め、元の文字だけを消します |
| ⑥ 描画 | プログラム | 元の文字の色・縁取り・太さ・揃え・高さを推定して訳文を描き、透視変換で同じ面に貼ります |
| ⑦ 出力 | FFmpeg | 元と同じフレーム数・fpsで、音声はそのままコピーするため同期がずれません |

</details>

### 自然に見せるための処理
- **ちらつき防止**：背景が止まっていれば、消去した結果を再利用します
- **本物の背景を使用**：文字が現れる直前のフレームに背景が見えていれば、AIの代わりにそれを使います
- **フェード**：元の文字の濃さをフレームごとに測り、訳文も同じように現れて消えます
- **動く文字**：検出の間の位置を補間し、訳文が追従します
- **なめらかな背景**（グラデーション・単色）は、AIの代わりに補間で埋めてムラを防ぎます
- **速く滑り込む文字**（YouTubeの終了画面など）：内容と大きさが同じなら、大きく移動しても同じ文字としてつなげ、
  フレームごとのテンプレートマッチングで正確な位置を探します（減速するアニメーションにも対応）
- **行ごとに大きさが違うタイトル**（大きな作品名 + 小さな話数）：訳文も元の行の位置と大きさの比率に従います

<details>
<summary><b>誤検出の除外</b></summary>
<br>

OCRは髪の毛、模様、物の輪郭を「A」「m」「川」などの文字と間違えます（5分のクリップで101個中80個あまり）。
- 動画の言語にない文字が混ざっていれば除外（英語の動画に漢字など）
- 英字1文字や、確信度の低い2〜3文字は除外
- OCRで何度か安定して読めたものだけを採用（4文字以上は2回、それ未満は3回）
- ビジョンAIが「文字ではなく模様」と判断したら自動でオフ
- ロゴも自動でオフにし、オフの文字は翻訳しません

</details>

<details>
<summary><b>訳文の自動チェック</b></summary>
<br>

小さなローカルモデルによくある間違いを見つけて再依頼します：他の言語が混ざる、原文をそのまま返す、
プロンプトの例文を写す、複数行の原文から1行抜ける。

</details>

### 翻訳AIの選択
| エンジン | 品質 | 費用 | 備考 |
|---|---|---|---|
| ローカルAI（Ollama） | 良い | 無料 | `exaone3.5:7.8b`（LG製、韓国語に強い、GPUメモリ5GB）+ `qwen2.5vl:7b`（画像の確認） |
| Claude API | 最も自然 | 有料 | 設定にAPIキー（または `ANTHROPIC_API_KEY`）、モデル `claude-opus-5` |

`qwen2.5:14b` は開発環境（RTX 3060 12GB）のGPUメモリに収まらず非常に遅いうえ、韓国語訳が翻訳調になったり
中国語が混ざったりしたため、EXAONEを標準にしています。小さなローカルモデルはJSONの例をそのまま写すことが多いので、
訳文は `[番号] 訳文` の行形式でやり取りします。

## フォルダ構成

```
AutoTra/
├─ run.bat / setup.bat        （CP949で保存。UTF-8で保存すると韓国語が文字化けします）
├─ autotra/
│  ├─ ocr.py         OCR（RapidOCR PP-OCRv6をonnx2torchでPyTorchに変換しGPUで実行）
│  ├─ textgeom.py    文字枠と段落のまとめ、色・縁取り・太さ・マスクの推定
│  ├─ analyzer.py    ① 文字検出と時間軸での追跡
│  ├─ translator.py  ②③④ 原文確認・翻訳・校正（Ollama / Claude）
│  ├─ inpaint.py     ⑤ 文字の消去（LaMa + ちらつき防止）
│  ├─ renderer.py    ⑥⑦ 訳文の配置と描画、動画出力、場面プレビュー
│  ├─ project.py     解析結果の保存（cache/<動画>/project.json）
│  ├─ ffmpeg_io.py   デコードとエンコード
│  └─ gui/           画面
├─ models/big-lama.pt         文字を消すAI
├─ tools/ffmpeg/              FFmpeg 8.1
├─ cache/                     解析・翻訳の結果
├─ docs/images/               READMEの画像
└─ tests/                     テスト動画の生成、GUIなしの実行、GUIスナップショット
```

仮想環境（PyTorchなど）は、OneDriveの同期を避けるため `%USERPROFILE%\.autotra\venv` にあります。

## GUIなしで実行

```
%USERPROFILE%\.autotra\venv\Scripts\python.exe tests\run_headless.py input.mp4 output.mp4 en ja ollama
```

## 使用フレームワークとリンク

- Python 3.12 + PySide6 — https://doc.qt.io/qtforpython-6/
- PyTorch (CUDA 12.8) — https://pytorch.org/
- RapidOCR (PP-OCRv6) — https://github.com/RapidAI/RapidOCR · onnx2torch — https://github.com/ENOT-AutoDL/onnx2torch
  - 最新のonnxruntime-gpuはCUDA 13向けで、CUDA 12向けの1.23は開発環境でcuDNNが合わず、畳み込みが非常に遅くなりました。そのため同じONNXモデルをPyTorchに変換してGPUで実行します（結果の差0.001、1フレーム約80ms）
- LaMa (big-lama TorchScript) — https://github.com/advimman/lama / https://github.com/enesmsahin/simple-lama-inpainting
- Ollama — https://ollama.com · EXAONE 3.5 — `ollama pull exaone3.5:7.8b` · Qwen2.5-VL — `ollama pull qwen2.5vl:7b`
- Claude API (任意) — https://docs.anthropic.com
- FFmpeg (BtbN 8.1) — https://github.com/BtbN/FFmpeg-Builds/releases
- OpenCVは4.xに固定（5.0ではまれにクラッシュするため）

## 速度（RTX 3060 12GB、720pテスト動画）

| 段階 | 速度 |
|---|---|
| 文字検出 | 約27 fps |
| 原文確認 + 翻訳 + 校正（ローカル） | 文字5個で約30秒 |
| 動画出力 | 背景が止まった場面は高速（消去結果を再利用）。背景が動き続ける場合は、文字1個につき1フレームあたりLaMaで約0.1秒 |

## コミュニティ

質問、不具合の報告、ご意見は [Discord](https://discord.gg/fQasmAYw9D) へどうぞ。

## ライセンス

AutoTraのコードは [MITライセンス](LICENSE) で公開しています。
FFmpeg、AIモデル、ライブラリはこのリポジトリに含まれず、それぞれのライセンスに従います。
