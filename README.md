# AutoTra — 영상 속 글자 AI 번역

<p align="center">
  <b>한국어</b> ·
  <a href="README.en.md">English</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/images/hero.svg" width="100%" alt="영상 장면 속 영어 제목·표지판·자막이 같은 자리에서 한국어로 바뀌는 예시 그림">
</p>

<p align="center">
  <a href="#실행">실행</a> ·
  <a href="#작업-흐름">작업 흐름</a> ·
  <a href="#번역-ai-선택">번역 AI 선택</a> ·
  <a href="#폴더-구조">폴더 구조</a> ·
  <a href="#속도-rtx-3060-12gb-720p-테스트-영상">속도</a>
</p>

<p align="center">
  <a href="https://discord.gg/fQasmAYw9D"><img src="https://img.shields.io/badge/Discord-%EC%B0%B8%EC%97%AC-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3DA639" alt="License: MIT"></a>
</p>

영상 화면에 박혀 있는 글자(하드 자막·표지판·간판·제목·게임 UI 등)를 AI로 찾아서,
원래 글자를 지우고 **같은 자리·기울기·색·테두리·크기로 자연스러운 번역문**을 넣은 새 영상을 만든다.
(실시간 X — 영상을 넣으면 번역된 영상 파일을 출력)

| 영상 속 언어 | 번역할 언어 | 출력 형식 |
|---|---|---|
| 영어 · 일본어 · 중국어(간체/번체) · 한국어 · 프랑스어 · 독일어 · 스페인어 · 러시아어 | 한국어 · 영어 · 일본어 · 중국어(간체) | MP4 · MKV · MOV |

<sub>위 그림은 `tests/make_test_video.py`의 문구로 그린 예시이며, 실제 출력 영상이 아니다.</sub>

## 실행

**준비물**: Windows, Python 3.12, NVIDIA GPU, [FFmpeg](https://github.com/BtbN/FFmpeg-Builds/releases), [Ollama](https://ollama.com/download) (Claude API만 쓴다면 없어도 됨)

1. FFmpeg의 `ffmpeg.exe`와 `ffprobe.exe`를 `tools/ffmpeg/`에 넣는다 (PATH에 있으면 생략)
2. `setup.bat` — 처음 한 번. 라이브러리와 AI 모델을 받는다 (PyTorch만 수 GB)
3. `run.bat` — 실행

### 사용 순서 (GUI)

<p align="center">
  <img src="docs/images/app.png" width="100%" alt="AutoTra 실행 화면: 영상 선택, 번역할 언어, 출력 위치를 차례로 고르는 창">
</p>

1. **영상 선택** — 찾아보기 또는 창에 끌어다 놓기
2. **번역할 언어** — 영상 속 언어 → 번역할 언어, 번역 AI 선택
3. **출력 위치** — 영상을 고르면 `원본이름_ko.mp4` 로 자동 제안
4. **시작** → 글자 찾기 → AI 번역이 끝나면 **번역 검토** 탭이 열린다
   - 번역을 더블클릭해 고치기, 체크 끄기(원본 유지), 선택한 줄 다시 번역
   - 줄을 고르면 그 장면을 **원본 | 번역 결과** 로 미리 바꿔 본다 (아래 슬라이더로 아무 장면이나)
5. **검토 끝 → 영상 만들기** — 진행률·남은 시간·완료 예상 시각·속도, 실시간 원본/결과 미리보기
6. 끝나면 **결과 보기** 탭에서 바로 재생 (원본 ↔ 결과 전환)

`번역 검토 없이 바로 영상까지 만들기` 를 켜면 한 번에 끝까지 간다.
분석·번역 결과는 `cache/<영상이름>/` 에 저장되어, 같은 영상을 다시 열면 이어서 쓴다.

## 작업 흐름

<p align="center">
  <img src="docs/images/pipeline.svg" width="100%" alt="글자 찾기, 원문 확인, 번역, 검수, 지우기, 그리기, 출력의 7단계">
</p>

<details>
<summary><b>단계별 자세한 설명</b></summary>
<br>

| 단계 | 담당 | 내용 |
|---|---|---|
| ① 글자 찾기 | OCR AI (PP-OCRv6, GPU) + 프로그램 | 0.2초마다·장면 전환마다 글자를 찾고, 같은 글자를 시간 축으로 이어 붙인다. 글자가 생기고 사라지는 **정확한 프레임**을 사이 프레임 비교로 찾는다. 여러 줄 자막은 한 문단으로 묶는다 |
| ② 원문 확인 | 비전 AI (qwen2.5vl 또는 Claude) | 글자 이미지를 직접 보고 OCR 오류를 고치고, 종류(자막/표지판/제목/UI/크레딧/로고)와 장면을 파악 |
| ③ 번역 | 번역 AI (EXAONE 3.5 또는 Claude) | **영상 전체 글자를 시간순으로 한 번에** 보여주고 문맥·말투·용어를 통일해 번역. 종류별 현지화 규칙 (자막=구어체, 표지판=실제 표지 문구, UI=한국어판 표준 문구…), 들어갈 글자 수 제한 |
| ④ 검수 | 같은 AI | 번역투·직역·어색한 문장 교정, 용어 통일. 다른 언어가 섞였거나 원문 그대로면 자동 재요청 |
| ⑤ 지우기 | LaMa (GPU) / 매끈한 채우기 | 원본 글자(테두리·번짐 포함)만 정확히 골라 지운다 |
| ⑥ 그리기 | 프로그램 | 원본 글자색·테두리·굵기·정렬·높이를 추정해 번역문을 그리고, 원근 변환으로 같은 면에 붙인다 |
| ⑦ 출력 | FFmpeg | 원본과 같은 프레임 수·fps → 오디오 그대로 복사 (싱크 유지) |

</details>

### 자연스럽게 보이게 하는 처리
- **깜빡임 방지**: 배경이 멈춰 있으면 지운 결과를 재사용 (프레임마다 새로 그리면 지운 자리가 떨린다)
- **진짜 배경 사용**: 글자가 나타나기 직전 프레임에 같은 자리 배경이 보이면 AI 대신 그걸 쓴다
- **페이드**: 원본 글자가 얼마나 진하게 보이는지 프레임마다 재서 번역문도 같이 서서히 나타나고 사라진다
- **움직이는 글자**: 검사 사이 위치를 보간해서 번역문이 따라 움직인다
- **매끈한 배경**(그라데이션·단색)은 AI 대신 부드러운 보간으로 채워 얼룩이 없다
- **빠르게 미끄러져 들어오는 글자**(유튜브 엔딩 화면 등): 내용·크기가 같으면 멀리 옮겨져도 같은 글자로 잇고,
  검사 사이 프레임마다 템플릿 매칭으로 정확한 위치를 찾는다 (감속하는 애니메이션도 따라감)
- **줄마다 크기가 다른 제목**(큰 작품명 + 작은 회차): 번역문도 원래 줄 자리·크기 비율을 따른다

<details>
<summary><b>잘못 찾은 글자 걸러내기</b> (실제 영상에서 필요했던 것)</summary>
<br>

OCR은 머리카락·무늬·물체 가장자리를 'A', 'm', '川' 같은 글자로 착각한다 (인빈시블 5분 클립에서 101개 중 80여 개).
- 영상 언어에 없는 문자가 섞이면 제외 (영어 영상에 한자 등)
- 영문 한 글자, 확신도 낮은 2~3글자는 제외
- OCR 검사에서 여러 번 안정적으로 읽혀야 인정 (4글자 이상 2번, 그 미만 3번)
- 비전 AI가 이미지를 보고 "글자가 아닌 무늬"라고 판단하면 자동으로 끔
- 로고(prime 등)는 비전 AI가 판단해 자동으로 끄고, 꺼진 글자는 번역하지 않는다

</details>

<details>
<summary><b>번역 결과 자동 검사</b></summary>
<br>

작은 로컬 모델이 자주 하는 실수를 잡아 다시 요청한다: 다른 언어(중국어 등)가 섞임, 원문을 그대로 돌려줌,
프롬프트 예시 문구를 원문과 상관없이 베낌, 여러 줄 원문에서 한 줄(작품명 등)을 빠뜨림.

</details>

### 번역 AI 선택
| 엔진 | 품질 | 비용 | 비고 |
|---|---|---|---|
| 로컬 AI (Ollama) | 좋음 | 무료 | `exaone3.5:7.8b`(LG 한국어 특화, GPU 5GB) + `qwen2.5vl:7b`(이미지 확인) |
| Claude API | 가장 자연스러움 | 유료 | 설정에 API 키 (또는 `ANTHROPIC_API_KEY`), 모델 `claude-opus-5` |

`qwen2.5:14b` 는 개발 환경(RTX 3060 12GB)에서 GPU 메모리에 다 올라가지 않아 매우 느리고,
한국어 번역 중 '당신' 같은 번역투나 중국어가 섞이는 문제가 있어 기본값을 EXAONE으로 바꿨다.
작은 로컬 모델은 JSON 예시를 그대로 베끼는 일이 많아서 번역은 `[번호] 번역문` 줄 형식으로 주고받는다.

## 폴더 구조

```
AutoTra/
├─ run.bat / setup.bat        (CP949로 저장 — UTF-8로 저장하면 한글이 깨짐)
├─ autotra/
│  ├─ ocr.py         OCR (RapidOCR PP-OCRv6 → onnx2torch로 PyTorch 변환해 GPU 실행)
│  ├─ textgeom.py    글자 사각형·문단 묶기, 글자색·테두리·굵기·마스크 추정
│  ├─ analyzer.py    ① 글자 찾기·시간 축 추적
│  ├─ translator.py  ②③④ 원문 확인·번역·검수 (Ollama / Claude)
│  ├─ inpaint.py     ⑤ 글자 지우기 (LaMa + 깜빡임 방지)
│  ├─ renderer.py    ⑥⑦ 번역문 배치·그리기·영상 출력, 한 장면 미리보기
│  ├─ project.py     분석 결과 저장 (cache/<영상>/project.json)
│  ├─ ffmpeg_io.py   디코딩·인코딩
│  └─ gui/           화면
├─ models/big-lama.pt         글자 지우기 AI
├─ tools/ffmpeg/              FFmpeg 8.1
├─ cache/                     분석·번역 결과
├─ docs/images/               README 그림
└─ tests/                     테스트 영상 생성, GUI 없이 실행, GUI 스냅샷
```

가상환경(PyTorch 등)은 OneDrive 동기화를 피하려고 `%USERPROFILE%\.autotra\venv` 에 있다.

## GUI 없이 실행

```
%USERPROFILE%\.autotra\venv\Scripts\python.exe tests\run_headless.py 입력.mp4 출력.mp4 en ko ollama
```

## 사용한 프레임워크 / 링크

- Python 3.12 + PySide6 — https://doc.qt.io/qtforpython-6/
- PyTorch (CUDA 12.8) — https://pytorch.org/
- RapidOCR (PP-OCRv6 모델) — https://github.com/RapidAI/RapidOCR · onnx2torch — https://github.com/ENOT-AutoDL/onnx2torch
  - onnxruntime-gpu 최신판은 CUDA 13용이고, CUDA 12용 1.23은 개발 환경에서 cuDNN이 맞지 않아 합성곱이 대체 모드(매우 느림)로 돈다
    → 같은 ONNX 모델을 PyTorch로 변환해 GPU에서 실행 (결과 차이 0.001, 프레임당 약 80ms)
- LaMa (big-lama TorchScript) — https://github.com/advimman/lama / https://github.com/enesmsahin/simple-lama-inpainting
- Ollama — https://ollama.com · EXAONE 3.5 — `ollama pull exaone3.5:7.8b` · Qwen2.5-VL — `ollama pull qwen2.5vl:7b`
- Claude API (선택) — https://docs.anthropic.com
- FFmpeg (BtbN 빌드 8.1) — https://github.com/BtbN/FFmpeg-Builds/releases
- OpenCV는 4.x로 고정 (5.0에서 간헐적 크래시)

## 속도 (RTX 3060 12GB, 720p 테스트 영상)

| 단계 | 속도 |
|---|---|
| 글자 찾기 | 약 27 fps |
| 원문 확인 + 번역 + 검수 (로컬) | 글자 5개에 약 30초 |
| 영상 출력 | 배경이 멈춘 장면은 빠름(지운 결과 재사용), 배경이 계속 움직이면 글자 하나당 프레임마다 LaMa 약 0.1초 |

## 문의 · 커뮤니티

질문, 버그 제보, 의견은 [디스코드](https://discord.gg/fQasmAYw9D)로 보내 주세요.

## 라이선스

AutoTra 코드는 [MIT 라이선스](LICENSE)로 공개한다.
FFmpeg, AI 모델, 라이브러리는 이 저장소에 들어 있지 않으며 각자의 라이선스를 따른다.
