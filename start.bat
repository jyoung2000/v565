@echo off
title ClipAI Reframer
cd /d "%~dp0"

echo.
echo  ClipAI Reframer
echo  ================
echo.

:: Find Python
set PYTHON=
where python >nul 2>&1 && set PYTHON=python
if not defined PYTHON (where python3 >nul 2>&1 && set PYTHON=python3)
if not defined PYTHON (
    echo Python not found. Install from https://www.python.org/downloads/
    pause
    exit /b 1
)
%PYTHON% --version

:: Install packages
echo.
echo Checking packages...

%PYTHON% -c "import cv2" 2>nul || (echo   Installing opencv... && %PYTHON% -m pip install opencv-python-headless --quiet)
%PYTHON% -c "import numpy" 2>nul || (echo   Installing numpy... && %PYTHON% -m pip install numpy --quiet)
%PYTHON% -c "from PIL import Image" 2>nul || (echo   Installing Pillow... && %PYTHON% -m pip install Pillow --quiet)

%PYTHON% -c "import torch; assert torch.cuda.is_available()" 2>nul
if %ERRORLEVEL% neq 0 (
    echo   Installing CUDA PyTorch (2-5 min)...
    %PYTHON% -m pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu124 --quiet
)

%PYTHON% -c "from faster_whisper import WhisperModel" 2>nul || (echo   Installing faster-whisper... && %PYTHON% -m pip install faster-whisper --quiet)
%PYTHON% -c "from ultralytics import YOLO" 2>nul || (echo   Installing ultralytics... && %PYTHON% -m pip install ultralytics --quiet)

:: Download YuNet face model (330KB ONNX)
if not exist "%~dp0models" mkdir "%~dp0models"
if not exist "%~dp0logs" mkdir "%~dp0logs"
if not exist "%~dp0models\face_detection_yunet_2023mar.onnx" (
    echo   Downloading YuNet face model (330KB)...
    %PYTHON% -c "import urllib.request; req=urllib.request.Request('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',headers={'User-Agent':'ClipAI'}); data=urllib.request.urlopen(req,timeout=30).read(); open('models/face_detection_yunet_2023mar.onnx','wb').write(data) if len(data)>50000 else None" 2>nul
)

echo.
echo Launching...
echo.
%PYTHON% "%~dp0clipai_reframer.py" --gui

echo.
echo Exited with code %ERRORLEVEL%
pause
