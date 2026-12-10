# AutoTra — AI translation for text inside videos

<p align="center">
  <a href="README.md">한국어</a> ·
  <b>English</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/images/hero.en.svg" width="100%" alt="Illustration: Korean title, sign and subtitle in a video scene turn into English in the same place">
</p>

<p align="center">
  <a href="#run">Run</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#choosing-the-translation-ai">Translation AI</a> ·
  <a href="#folder-structure">Folders</a> ·
  <a href="#speed-rtx-3060-12-gb-720p-test-video">Speed</a>
</p>

<p align="center">
  <a href="https://discord.gg/fQasmAYw9D"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3DA639" alt="License: MIT"></a>
</p>

AutoTra uses AI to find text burned into a video (hard subtitles, signs, titles, game UI and so on), erases it,
and makes a new video with **a natural translation in the same place, angle, color, outline and size**.
It is not real-time: you give it a video and it writes a translated video file.

| Language in the video | Translate into | Output |
|---|---|---|
| English · Japanese · Chinese (Simplified/Traditional) · Korean · French · German · Spanish · Russian | Korean · English · Japanese · Chinese (Simplified) | MP4 · MKV · MOV |

The app itself is currently in Korean only. Korean is the best-tuned target language.

<sub>The picture above is an illustration based on the text in `tests/make_test_video.py`, not real output.</sub>

## Run

**You need**: Windows, Python 3.12, an NVIDIA GPU, [FFmpeg](https://github.com/BtbN/FFmpeg-Builds/releases), [Ollama](https://ollama.com/download) (not needed if you only use the Claude API)

1. Put `ffmpeg.exe` and `ffprobe.exe` in `tools/ffmpeg/` (skip this if they are on your PATH)
2. `setup.bat` — first time only. Downloads the libraries and AI models (PyTorch alone is several GB)
3. `run.bat` — starts the app

### Using the app

<p align="center">
  <img src="docs/images/app.png" width="100%" alt="The AutoTra window, where you pick the video, the languages and the output file">
</p>

1. **영상 선택** (Choose video) — browse, or drop a file on the window
2. **번역할 언어** (Languages) — language in the video, language to translate into, and the translation AI
3. **출력 위치** (Output) — filled in for you, for example `name_ko.mp4`
4. **시작** (Start) — finds the text and translates it, then opens the **번역 검토** (Review) tab
   - Double-click a translation to edit it, untick a row to keep the original, or translate selected rows again
   - Select a row to preview that scene as **original | result** (use the slider for any other scene)
5. **검토 끝 → 영상 만들기** (Done reviewing → make video) — shows progress, time left, speed and a live preview
6. Play the finished video in the **결과 보기** (Result) tab and switch between original and result

Tick `번역 검토 없이 바로 영상까지 만들기` to skip the review and go straight to the video.
Analysis and translations are saved in `cache/<video name>/`, so opening the same video again continues from there.

## Pipeline

<p align="center">
  <img src="docs/images/pipeline.en.svg" width="100%" alt="Seven steps: find text, check source, translate, review, erase, draw, export">
</p>

<details>
<summary><b>Each step in detail</b></summary>
<br>

| Step | Done by | What happens |
|---|---|---|
| ① Find text | OCR AI (PP-OCRv6, GPU) + program | Looks for text every 0.2 s and at every scene cut, and links the same text over time. Compares the frames in between to find the **exact frame** where text appears and disappears. Groups multi-line subtitles into one paragraph |
| ② Check source | Vision AI (qwen2.5vl or Claude) | Looks at the text image, fixes OCR mistakes, and identifies the type (subtitle, sign, title, UI, credits, logo) and the scene |
| ③ Translate | Translation AI (EXAONE 3.5 or Claude) | Sees **all the text in the video at once, in time order**, so context, tone and terms stay consistent. Follows localization rules for each type and a length limit |
| ④ Review | Same AI | Fixes stiff, literal or awkward sentences and unifies terms. Asks again if another language is mixed in or the source came back unchanged |
| ⑤ Erase | LaMa (GPU) / smooth fill | Removes only the original text, including its outline and glow |
| ⑥ Draw | Program | Estimates the original color, outline, weight, alignment and height, draws the translation, and places it on the same surface with a perspective transform |
| ⑦ Export | FFmpeg | Same frame count and fps as the original, with the audio copied as is, so it stays in sync |

</details>

### What makes it look natural
- **No flicker**: when the background is still, the erased result is reused instead of being redrawn every frame
- **Real background**: if the frame just before the text appears shows the background, that is used instead of AI
- **Fades**: the strength of the original text is measured on every frame, so the translation fades in and out with it
- **Moving text**: positions between checks are interpolated so the translation follows
- **Smooth backgrounds** (gradients, solid colors) are filled by interpolation instead of AI, which avoids blotches
- **Text that slides in fast** (such as YouTube end screens): text with the same content and size is linked even after a big jump,
  and template matching finds its exact position on every frame, including in easing animations
- **Titles with different line sizes** (large title, small episode name): the translation keeps the original line positions and size ratio

<details>
<summary><b>Filtering out false text</b></summary>
<br>

OCR mistakes hair, patterns and object edges for characters such as 'A', 'm' or '川' (more than 80 of 101 detections in one 5-minute clip).
- Drops text with characters that do not belong to the video's language (such as Chinese characters in an English video)
- Drops single Latin letters and low-confidence text of 2–3 characters
- Accepts text only if it is read consistently several times (2 times for 4 or more characters, 3 times for shorter text)
- Turns text off automatically if the vision AI decides it is a pattern rather than text
- Turns logos off automatically; text that is off is not translated

</details>

<details>
<summary><b>Automatic checks on translations</b></summary>
<br>

Catches common mistakes of small local models and asks again: another language mixed in, the source returned unchanged,
example text copied from the prompt, or a line missing from a multi-line source.

</details>

### Choosing the translation AI
| Engine | Quality | Cost | Notes |
|---|---|---|---|
| Local AI (Ollama) | Good | Free | `exaone3.5:7.8b` (by LG, strong in Korean, 5 GB of GPU memory) + `qwen2.5vl:7b` (reads images) |
| Claude API | Most natural | Paid | API key in the settings (or `ANTHROPIC_API_KEY`), model `claude-opus-5` |

`qwen2.5:14b` did not fit in GPU memory on the development PC (RTX 3060 12 GB), so it was very slow. It also produced stiff Korean
with Chinese mixed in, so EXAONE is the default. Small local models often copy JSON examples word for word,
so translations are exchanged as `[number] translation` lines.

## Folder structure

```
AutoTra/
├─ run.bat / setup.bat        (saved as CP949; saving as UTF-8 breaks the Korean text)
├─ autotra/
│  ├─ ocr.py         OCR (RapidOCR PP-OCRv6, converted to PyTorch with onnx2torch to run on the GPU)
│  ├─ textgeom.py    Text boxes and paragraphs; estimates color, outline, weight and mask
│  ├─ analyzer.py    ① Finds text and tracks it over time
│  ├─ translator.py  ②③④ Check source, translate, review (Ollama / Claude)
│  ├─ inpaint.py     ⑤ Erases text (LaMa + flicker prevention)
│  ├─ renderer.py    ⑥⑦ Places and draws translations, exports video, previews a scene
│  ├─ project.py     Saves analysis results (cache/<video>/project.json)
│  ├─ ffmpeg_io.py   Decoding and encoding
│  └─ gui/           User interface
├─ models/big-lama.pt         AI model that erases text
├─ tools/ffmpeg/              FFmpeg 8.1
├─ cache/                     Analysis and translation results
├─ docs/images/               README pictures
└─ tests/                     Test video generator, headless run, GUI snapshots
```

The virtual environment (PyTorch and so on) is in `%USERPROFILE%\.autotra\venv` to keep it out of OneDrive sync.

## Run without the GUI

```
%USERPROFILE%\.autotra\venv\Scripts\python.exe tests\run_headless.py input.mp4 output.mp4 ko en ollama
```

## Frameworks and links

- Python 3.12 + PySide6 — https://doc.qt.io/qtforpython-6/
- PyTorch (CUDA 12.8) — https://pytorch.org/
- RapidOCR (PP-OCRv6) — https://github.com/RapidAI/RapidOCR · onnx2torch — https://github.com/ENOT-AutoDL/onnx2torch
  - The latest onnxruntime-gpu targets CUDA 13, and version 1.23 for CUDA 12 had a cuDNN mismatch on the development PC that made convolutions very slow. The same ONNX model is converted to PyTorch and run on the GPU instead (output difference 0.001, about 80 ms per frame)
- LaMa (big-lama TorchScript) — https://github.com/advimman/lama / https://github.com/enesmsahin/simple-lama-inpainting
- Ollama — https://ollama.com · EXAONE 3.5 — `ollama pull exaone3.5:7.8b` · Qwen2.5-VL — `ollama pull qwen2.5vl:7b`
- Claude API (optional) — https://docs.anthropic.com
- FFmpeg (BtbN 8.1) — https://github.com/BtbN/FFmpeg-Builds/releases
- OpenCV is pinned to 4.x (5.0 crashes now and then)

## Speed (RTX 3060 12 GB, 720p test video)

| Step | Speed |
|---|---|
| Find text | About 27 fps |
| Check source + translate + review (local) | About 30 s for 5 pieces of text |
| Export | Fast when the background is still (erased result is reused). With a moving background, LaMa takes about 0.1 s per frame for each piece of text |

## Community

Questions, bug reports and ideas are welcome on [Discord](https://discord.gg/fQasmAYw9D).

## License

The AutoTra code is released under the [MIT License](LICENSE).
FFmpeg, the AI models and the libraries are not included in this repository and have their own licenses.
