@echo off
rem AutoTra 설치: 파이썬 가상환경 + 라이브러리 (PyTorch CUDA 포함, 약 5GB) + AI 모델
rem 이 파일은 CP949(한국어 Windows 기본)로 저장되어 있습니다.
rem 가상환경은 OneDrive 동기화를 피하려고 사용자 폴더(%USERPROFILE%\.autotra)에 만듭니다.
set "VENV=%USERPROFILE%\.autotra\venv"
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3.12"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY (
    echo Python 3.12 를 찾을 수 없습니다. https://www.python.org/downloads/ 에서 설치하세요.
    pause
    exit /b 1
)

if not exist "%VENV%\Scripts\python.exe" (
    echo [1/5] 가상환경 만드는 중...
    %PY% -m venv "%VENV%" || goto :fail
)
echo [2/5] 기본 라이브러리 설치 중...
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip -q || goto :fail
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt -q || goto :fail
echo [3/5] PyTorch (NVIDIA CUDA) 설치 중... 시간이 걸립니다.
"%VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 -q || goto :fail

echo [4/5] 글자 지우기 AI 모델(LaMa, 약 200MB) 확인 중...
if not exist "models" mkdir models
if not exist "models\big-lama.pt" curl -L -o "models\big-lama.pt" https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt || goto :fail

echo [5/5] 로컬 번역 AI(Ollama) 모델 확인 중...
where ollama >nul 2>nul
if errorlevel 1 (
    echo   Ollama가 없습니다. 로컬 번역을 쓰려면 https://ollama.com/download 에서 설치한 뒤 setup.bat 을 다시 실행하세요.
    echo   ^(Claude API 번역만 쓸 거라면 없어도 됩니다^)
) else (
    ollama pull exaone3.5:7.8b
    ollama pull qwen2.5vl:7b
)

if not exist "tools\ffmpeg\ffmpeg.exe" echo [주의] tools\ffmpeg\ffmpeg.exe 가 없습니다. README 참고.
echo.
echo 설치 완료! run.bat 으로 실행하세요.
pause
exit /b 0

:fail
echo 설치 중 오류가 발생했습니다.
pause
exit /b 1
