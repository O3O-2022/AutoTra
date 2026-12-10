# AutoTra — 视频画面文字 AI 翻译

<p align="center">
  <a href="README.md">한국어</a> ·
  <a href="README.en.md">English</a> ·
  <a href="README.ja.md">日本語</a> ·
  <b>简体中文</b>
</p>

<p align="center">
  <img src="docs/images/hero.zh.svg" width="100%" alt="示意图：视频场景中的英文标题、标牌和字幕在原位置变成中文">
</p>

<p align="center">
  <a href="#运行">运行</a> ·
  <a href="#工作流程">工作流程</a> ·
  <a href="#选择翻译-ai">选择翻译 AI</a> ·
  <a href="#文件夹结构">文件夹结构</a> ·
  <a href="#速度rtx-3060-12gb720p-测试视频">速度</a>
</p>

<p align="center">
  <a href="https://discord.gg/fQasmAYw9D"><img src="https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3DA639" alt="License: MIT"></a>
</p>

AutoTra 用 AI 找出嵌在视频画面里的文字（硬字幕、标牌、招牌、标题、游戏界面等），擦除原文，
并以**相同的位置、倾斜角度、颜色、描边和大小填入自然的译文**，生成新视频。
它不是实时翻译：放入视频后，会输出翻译好的视频文件。

| 视频中的语言 | 翻译成 | 输出格式 |
|---|---|---|
| 英语 · 日语 · 中文（简体/繁体） · 韩语 · 法语 · 德语 · 西班牙语 · 俄语 | 韩语 · 英语 · 日语 · 中文（简体） | MP4 · MKV · MOV |

应用界面目前只有韩语。在各目标语言中，韩语的调校最充分。

<sub>上图是根据 `tests/make_test_video.py` 中的文字绘制的示意图，并非实际输出的视频。</sub>

## 运行

**准备**：Windows、Python 3.12、NVIDIA GPU、[FFmpeg](https://github.com/BtbN/FFmpeg-Builds/releases)、[Ollama](https://ollama.com/download)（只用 Claude API 时不需要）

1. 把 `ffmpeg.exe` 和 `ffprobe.exe` 放进 `tools/ffmpeg/`（已在 PATH 中则可跳过）
2. `setup.bat` — 仅首次运行。下载所需的库和 AI 模型（仅 PyTorch 就有数 GB）
3. `run.bat` — 启动应用

### 使用步骤（GUI）

<p align="center">
  <img src="docs/images/app.png" width="100%" alt="AutoTra 窗口：依次选择视频、语言和输出位置">
</p>

1. **영상 선택**（选择视频）— 浏览文件，或拖放到窗口
2. **번역할 언어**（语言）— 选择视频中的语言、目标语言和翻译 AI
3. **출력 위치**（输出位置）— 自动填入，例如 `原名_ko.mp4`
4. **시작**（开始）— 查找文字并完成 AI 翻译后，会打开 **번역 검토**（检查译文）标签页
   - 双击译文即可修改；取消勾选则保留原文；也可以重新翻译选中的行
   - 选中一行，可以按 **原片 | 结果** 预览该场景（用滑块查看其他场景）
5. **검토 끝 → 영상 만들기**（检查完毕 → 生成视频）— 显示进度、剩余时间、速度和实时预览
6. 完成后在 **결과 보기**（查看结果）标签页播放，并可在原片与结果之间切换

勾选 `번역 검토 없이 바로 영상까지 만들기` 可跳过检查，直接生成视频。
分析和翻译结果保存在 `cache/<视频名>/`，再次打开同一视频时会接着使用。

## 工作流程

<p align="center">
  <img src="docs/images/pipeline.zh.svg" width="100%" alt="七个步骤：查找文字、核对原文、翻译、审校、擦除、绘制、输出">
</p>

<details>
<summary><b>各步骤详细说明</b></summary>
<br>

| 步骤 | 执行者 | 内容 |
|---|---|---|
| ① 查找文字 | OCR AI（PP-OCRv6，GPU）+ 程序 | 每 0.2 秒以及每次切换场景时查找文字，并在时间轴上连接相同的文字。通过比较中间的帧，找出文字出现和消失的**准确帧**。多行字幕合并为一段 |
| ② 核对原文 | 视觉 AI（qwen2.5vl 或 Claude） | 直接查看文字图像，修正 OCR 错误，并判断类型（字幕/标牌/标题/界面/演职员表/标志）和场景 |
| ③ 翻译 | 翻译 AI（EXAONE 3.5 或 Claude） | **按时间顺序一次性读取整个视频的文字**，统一语境、语气和术语。遵循各类型的本地化规则和字数限制 |
| ④ 审校 | 同一 AI | 修正翻译腔、直译和不自然的句子，统一术语。如果混入其他语言或原样返回原文，会自动重新请求 |
| ⑤ 擦除 | LaMa（GPU）/ 平滑填充 | 只擦除原文字，包括描边和光晕 |
| ⑥ 绘制 | 程序 | 估算原文字的颜色、描边、粗细、对齐和高度来绘制译文，再用透视变换贴到同一平面 |
| ⑦ 输出 | FFmpeg | 帧数和 fps 与原片相同，音频原样复制，保持音画同步 |

</details>

### 让画面更自然的处理
- **防止闪烁**：背景静止时重复使用擦除结果，而不是每帧重新绘制
- **使用真实背景**：如果文字出现前一帧能看到该处背景，就用它代替 AI 生成的内容
- **淡入淡出**：逐帧测量原文字的深浅，让译文同步出现和消失
- **移动的文字**：对两次检测之间的位置做插值，让译文跟随移动
- **平滑背景**（渐变、纯色）用插值填充而不用 AI，避免出现斑块
- **快速滑入的文字**（如 YouTube 片尾画面）：只要内容和大小相同，即使移动很远也视为同一文字，
  并逐帧用模板匹配找出准确位置（减速动画也能跟上）
- **各行大小不同的标题**（大号作品名 + 小号集数）：译文沿用原来各行的位置和大小比例

<details>
<summary><b>排除误识别的文字</b></summary>
<br>

OCR 会把头发、花纹和物体边缘误认成“A”“m”“川”等文字（一段 5 分钟的片段中，101 个里有 80 多个）。
- 混有视频语言中不存在的字符时排除（例如英文视频中的汉字）
- 排除单个英文字母，以及置信度低的 2～3 个字符
- 只有多次稳定识别的文字才会采用（4 个字符以上需 2 次，更短的需 3 次）
- 视觉 AI 判断为“花纹而非文字”时自动关闭
- 标志也会自动关闭，已关闭的文字不会翻译

</details>

<details>
<summary><b>自动检查译文</b></summary>
<br>

找出小型本地模型的常见错误并重新请求：混入其他语言、原样返回原文、
照抄提示词中的例句、漏掉多行原文中的一行。

</details>

### 选择翻译 AI
| 引擎 | 质量 | 费用 | 备注 |
|---|---|---|---|
| 本地 AI（Ollama） | 好 | 免费 | `exaone3.5:7.8b`（LG 出品，擅长韩语，占用 5GB 显存）+ `qwen2.5vl:7b`（查看图像） |
| Claude API | 最自然 | 付费 | 在设置中填写 API 密钥（或 `ANTHROPIC_API_KEY`），模型 `claude-opus-5` |

`qwen2.5:14b` 在开发环境（RTX 3060 12GB）中无法完全放入显存，速度很慢，而且韩语译文有翻译腔、会混入中文，
因此默认使用 EXAONE。小型本地模型经常照抄 JSON 示例，所以译文以 `[编号] 译文` 的逐行格式传递。

## 文件夹结构

```
AutoTra/
├─ run.bat / setup.bat        （以 CP949 保存，存成 UTF-8 会导致韩文乱码）
├─ autotra/
│  ├─ ocr.py         OCR（用 onnx2torch 将 RapidOCR PP-OCRv6 转成 PyTorch，在 GPU 上运行）
│  ├─ textgeom.py    文字框与段落合并，估算颜色、描边、粗细和蒙版
│  ├─ analyzer.py    ① 查找文字并沿时间轴跟踪
│  ├─ translator.py  ②③④ 核对原文、翻译、审校（Ollama / Claude）
│  ├─ inpaint.py     ⑤ 擦除文字（LaMa + 防闪烁）
│  ├─ renderer.py    ⑥⑦ 排布和绘制译文、输出视频、预览场景
│  ├─ project.py     保存分析结果（cache/<视频>/project.json）
│  ├─ ffmpeg_io.py   解码与编码
│  └─ gui/           界面
├─ models/big-lama.pt         擦除文字的 AI
├─ tools/ffmpeg/              FFmpeg 8.1
├─ cache/                     分析和翻译结果
├─ docs/images/               README 图片
└─ tests/                     生成测试视频、无 GUI 运行、GUI 截图
```

虚拟环境（PyTorch 等）位于 `%USERPROFILE%\.autotra\venv`，以避开 OneDrive 同步。

## 不使用 GUI 运行

```
%USERPROFILE%\.autotra\venv\Scripts\python.exe tests\run_headless.py input.mp4 output.mp4 en zh ollama
```

## 使用的框架与链接

- Python 3.12 + PySide6 — https://doc.qt.io/qtforpython-6/
- PyTorch (CUDA 12.8) — https://pytorch.org/
- RapidOCR (PP-OCRv6) — https://github.com/RapidAI/RapidOCR · onnx2torch — https://github.com/ENOT-AutoDL/onnx2torch
  - 最新的 onnxruntime-gpu 面向 CUDA 13，而面向 CUDA 12 的 1.23 在开发环境中与 cuDNN 不匹配，卷积运算非常慢。因此把同一 ONNX 模型转换成 PyTorch，在 GPU 上运行（结果差异 0.001，每帧约 80ms）
- LaMa (big-lama TorchScript) — https://github.com/advimman/lama / https://github.com/enesmsahin/simple-lama-inpainting
- Ollama — https://ollama.com · EXAONE 3.5 — `ollama pull exaone3.5:7.8b` · Qwen2.5-VL — `ollama pull qwen2.5vl:7b`
- Claude API (可选) — https://docs.anthropic.com
- FFmpeg (BtbN 8.1) — https://github.com/BtbN/FFmpeg-Builds/releases
- OpenCV 固定为 4.x（5.0 偶尔会崩溃）

## 速度（RTX 3060 12GB，720p 测试视频）

| 步骤 | 速度 |
|---|---|
| 查找文字 | 约 27 fps |
| 核对原文 + 翻译 + 审校（本地） | 5 处文字约 30 秒 |
| 输出视频 | 背景静止的场景很快（重复使用擦除结果）；背景持续变化时，每处文字每帧需 LaMa 处理约 0.1 秒 |

## 社区

有问题、错误报告或建议，欢迎到 [Discord](https://discord.gg/fQasmAYw9D) 交流。

## 许可证

AutoTra 的代码以 [MIT 许可证](LICENSE)发布。
FFmpeg、AI 模型和各种库不包含在本仓库中，遵循各自的许可证。
