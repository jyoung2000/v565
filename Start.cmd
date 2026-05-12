@echo off
title ClipAI Reframer
cd /d "%~dp0"

echo ClipAI Reframer - Starting...
python --version 2>nul
if %ERRORLEVEL% neq 0 (
    python3 --version 2>nul
    if %ERRORLEVEL% neq 0 (
        echo Python not found. Install from python.org
        pause
        exit
    )
    set PYTHON=python3
) else (
    set PYTHON=python
)

echo Checking packages...
%PYTHON% -c "import cv2" 2>nul || %PYTHON% -m pip install opencv-python-headless
%PYTHON% -c "import numpy" 2>nul || %PYTHON% -m pip install numpy
%PYTHON% -c "from PIL import Image" 2>nul || %PYTHON% -m pip install Pillow
%PYTHON% -c "import torch; assert torch.cuda.is_available()" 2>nul || %PYTHON% -m pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu124
%PYTHON% -c "from faster_whisper import WhisperModel" 2>nul || %PYTHON% -m pip install faster-whisper
%PYTHON% -c "from ultralytics import YOLO" 2>nul || %PYTHON% -m pip install ultralytics

echo Launching...
%PYTHON% "%~dp0clipai_reframer.py" --gui

echo.
echo Exited with code %ERRORLEVEL%
pause
