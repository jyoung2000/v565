#!/bin/bash
# ClipAI Reframer — Mac & Linux launcher
cd "$(dirname "$0")"

echo ""
echo "  ClipAI Reframer"
echo "  ================"
echo ""

# Find Python 3
PY=""
command -v python3 &>/dev/null && PY=python3
if [ -z "$PY" ]; then
    command -v python &>/dev/null && PY=python
fi
if [ -z "$PY" ]; then
    echo "Python 3 not found."
    echo "  Mac:   brew install python"
    echo "  Linux: sudo apt install python3 python3-pip python3-tk"
    exit 1
fi

echo "Python: $($PY --version)"
echo ""

# Check tkinter
$PY -c "import tkinter" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "tkinter not installed."
    if [[ "$OSTYPE" == "linux"* ]]; then
        echo "  Fix: sudo apt install python3-tk"
        read -p "  Install now? (y/n) " -n 1 -r
        echo
        [[ $REPLY =~ ^[Yy]$ ]] && sudo apt install python3-tk
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "  Fix: brew install python-tk"
    fi
fi

echo "Checking packages..."

# Core
$PY -c "import cv2" 2>/dev/null || $PY -m pip install opencv-python-headless --quiet --break-system-packages 2>/dev/null || $PY -m pip install opencv-python-headless --quiet
$PY -c "import numpy" 2>/dev/null || $PY -m pip install numpy --quiet --break-system-packages 2>/dev/null || $PY -m pip install numpy --quiet
$PY -c "from PIL import Image" 2>/dev/null || $PY -m pip install Pillow --quiet --break-system-packages 2>/dev/null || $PY -m pip install Pillow --quiet

# PyTorch
if [[ "$OSTYPE" == "darwin"* ]]; then
    $PY -c "import torch" 2>/dev/null || (echo "  Installing PyTorch..." && $PY -m pip install torch --quiet)
else
    $PY -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || (echo "  Installing CUDA PyTorch..." && $PY -m pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu124 --quiet --break-system-packages 2>/dev/null || $PY -m pip install torch --quiet)
fi

# Whisper + YOLO
$PY -c "from faster_whisper import WhisperModel" 2>/dev/null || (echo "  Installing faster-whisper..." && $PY -m pip install faster-whisper --quiet --break-system-packages 2>/dev/null || $PY -m pip install faster-whisper --quiet)
$PY -c "from ultralytics import YOLO" 2>/dev/null || (echo "  Installing ultralytics..." && $PY -m pip install ultralytics --quiet --break-system-packages 2>/dev/null || $PY -m pip install ultralytics --quiet)

# YuNet face model (330KB ONNX)
mkdir -p models logs
if [ ! -f "models/face_detection_yunet_2023mar.onnx" ]; then
    echo "  Downloading YuNet face model (330KB)..."
    $PY -c "
import urllib.request
req = urllib.request.Request('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', headers={'User-Agent': 'ClipAI'})
data = urllib.request.urlopen(req, timeout=30).read()
if len(data) > 50000:
    open('models/face_detection_yunet_2023mar.onnx', 'wb').write(data)
" 2>/dev/null
fi

echo ""
echo "Launching..."
echo ""
$PY clipai_reframer.py --gui
