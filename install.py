#!/usr/bin/env python3
"""
ClipAI Reframer — Universal Installer & Launcher
Works on Windows, macOS, and Linux.

Usage:
    python install.py          Install deps + launch GUI
    python install.py --install-only   Install deps only
    python install.py --launch-only    Launch without checking deps
"""

import sys
import os
import subprocess
import platform
import shutil
import urllib.request
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
LOGS_DIR = os.path.join(SCRIPT_DIR, "logs")

# ═══════════════════════════════════════════════════════════════
#  COLORS (cross-platform)
# ═══════════════════════════════════════════════════════════════

if sys.platform == 'win32':
    os.system('')  # enable ANSI on Windows 10+

GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
CYAN = '\033[96m'
BOLD = '\033[1m'
RESET = '\033[0m'


def ok(msg):    print(f"  {GREEN}✓{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}!{RESET} {msg}")
def fail(msg):  print(f"  {RED}✗{RESET} {msg}")
def info(msg):  print(f"  {CYAN}→{RESET} {msg}")
def header(msg): print(f"\n{BOLD}{msg}{RESET}")


# ═══════════════════════════════════════════════════════════════
#  PLATFORM DETECTION
# ═══════════════════════════════════════════════════════════════

def detect_platform():
    system = platform.system()
    machine = platform.machine().lower()
    is_arm = 'arm' in machine or 'aarch' in machine
    return {
        'system': system,          # Windows, Darwin, Linux
        'machine': machine,
        'is_arm': is_arm,
        'is_mac': system == 'Darwin',
        'is_win': system == 'Windows',
        'is_linux': system == 'Linux',
        'is_mac_arm': system == 'Darwin' and is_arm,
    }


# ═══════════════════════════════════════════════════════════════
#  DEPENDENCY CHECKS
# ═══════════════════════════════════════════════════════════════

def pip_install(packages, extra_args=None):
    """Install packages via pip."""
    cmd = [sys.executable, '-m', 'pip', 'install']
    if extra_args:
        cmd.extend(extra_args)
    if isinstance(packages, str):
        packages = [packages]
    cmd.extend(packages)
    cmd.append('--quiet')
    # On Linux/Mac system Python, may need --user or --break-system-packages
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            # Try with --user
            cmd_user = cmd + ['--user']
            r2 = subprocess.run(cmd_user, capture_output=True, text=True, timeout=600)
            if r2.returncode != 0:
                # Try with --break-system-packages (Debian/Ubuntu)
                cmd_break = cmd + ['--break-system-packages']
                r3 = subprocess.run(cmd_break, capture_output=True, text=True, timeout=600)
                return r3.returncode == 0
            return True
        return True
    except Exception as e:
        fail(f"pip install failed: {e}")
        return False


def check_import(module, package_name=None):
    """Check if a Python module can be imported."""
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def check_ffmpeg():
    """Check if ffmpeg is available."""
    try:
        r = subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def check_ffplay():
    """Check if ffplay is available (for audio playback)."""
    try:
        r = subprocess.run(['ffplay', '-version'], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def check_torch_cuda():
    """Check if PyTorch has CUDA support."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════
#  INSTALL STEPS
# ═══════════════════════════════════════════════════════════════

def install_core_packages():
    """Install opencv, numpy, Pillow."""
    header("[1/6] Core packages")

    for module, pkg in [
        ('cv2', 'opencv-python-headless'),
        ('numpy', 'numpy'),
        ('PIL', 'Pillow'),
    ]:
        if check_import(module):
            mod = __import__(module if module != 'PIL' else 'PIL.Image')
            ver = getattr(mod, '__version__', 'OK')
            ok(f"{pkg} ({ver})")
        else:
            info(f"Installing {pkg}...")
            if pip_install(pkg):
                ok(f"{pkg} installed")
            else:
                fail(f"{pkg} install failed")


def install_torch(plat):
    """Install PyTorch with CUDA support where applicable."""
    header("[2/6] PyTorch")

    has_torch = check_import('torch')
    has_cuda = check_torch_cuda() if has_torch else False

    if has_torch and has_cuda:
        import torch
        ok(f"PyTorch {torch.__version__} with CUDA {torch.version.cuda}")
        return

    if has_torch and not has_cuda:
        import torch
        warn(f"PyTorch {torch.__version__} is CPU-only")

    # Determine the right PyTorch install command
    if plat['is_mac_arm']:
        info("Installing PyTorch for Apple Silicon (MPS)...")
        pip_install('torch', ['--force-reinstall'])
    elif plat['is_mac']:
        info("Installing PyTorch for macOS (CPU)...")
        pip_install('torch')
    elif plat['is_win'] or plat['is_linux']:
        # Try CUDA versions in order
        for cuda_ver in ['cu124', 'cu121', 'cu118']:
            info(f"Installing PyTorch with {cuda_ver} (this may take 2-5 min)...")
            success = pip_install('torch',
                ['--force-reinstall', '--index-url',
                 f'https://download.pytorch.org/whl/{cuda_ver}'])
            if success and check_torch_cuda():
                import torch
                ok(f"PyTorch {torch.__version__} with CUDA")
                return
            elif success:
                warn(f"{cuda_ver} installed but no CUDA detected, trying next...")

        # Fallback: CPU
        warn("No CUDA GPU detected, installing CPU PyTorch")
        pip_install('torch', ['--force-reinstall'])

    # Final check
    if check_import('torch'):
        import torch
        cuda_str = f"CUDA {torch.version.cuda}" if check_torch_cuda() else "CPU"
        ok(f"PyTorch {torch.__version__} ({cuda_str})")
    else:
        fail("PyTorch installation failed")


def install_whisper():
    """Install faster-whisper for transcription."""
    header("[3/6] Transcription (faster-whisper)")

    if check_import('faster_whisper'):
        ok("faster-whisper installed")
    else:
        info("Installing faster-whisper...")
        if pip_install('faster-whisper'):
            ok("faster-whisper installed")
        else:
            warn("faster-whisper failed — transcription will be disabled")
            warn("Try manually: pip install faster-whisper")


def install_yolo():
    """Install ultralytics for YOLO face detection."""
    header("[4/6] Face detection (ultralytics)")

    if check_import('ultralytics'):
        ok("ultralytics installed")
    else:
        info("Installing ultralytics...")
        if pip_install('ultralytics'):
            ok("ultralytics installed")
        else:
            warn("ultralytics failed — will use Haar cascade fallback")


def install_translation():
    """Install translation engines: Ollama (best), deep-translator, argostranslate."""
    header("[5/6] Translation (Ollama + pip packages)")

    # ── Check Ollama (best quality, offline, LLM-based) ──
    ollama_ready = False
    ollama_model = None
    try:
        import urllib.request
        import json as _json
        req = urllib.request.Request('http://localhost:11434/api/tags', method='GET')
        req.add_header('Content-Type', 'application/json')
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = _json.loads(resp.read().decode())
        installed_models = [m.get('name', '').split(':')[0]
                           for m in data.get('models', [])]
        ollama_ready = True

        # Check for translation-capable models
        _GOOD_MODELS = ['translategemma', '7shi/gemma-2-jpn-translate',
                        'gemma3', 'gemma2', 'qwen2.5', 'aya']
        for model in _GOOD_MODELS:
            if model in installed_models:
                ollama_model = model
                break
        if not ollama_model:
            for name in installed_models:
                if 'translate' in name or 'gemma' in name:
                    ollama_model = name
                    break

        if ollama_model:
            ok(f"Ollama running with translation model: {ollama_model}")
        else:
            info("Ollama running but no translation model found")
            info("Pulling translategemma (Google's translation model, ~2GB)...")
            pull_result = subprocess.run(
                ['ollama', 'pull', 'translategemma'],
                capture_output=True, text=True, timeout=600)
            if pull_result.returncode == 0:
                ok("translategemma pulled successfully")
                ollama_model = 'translategemma'
            else:
                warn("Could not pull translategemma automatically")
                info("  To install manually: ollama pull translategemma")
                info("  Or for Japanese: ollama pull 7shi/gemma-2-jpn-translate:2b-instruct-q8_0")

    except FileNotFoundError:
        info("Ollama not installed (optional, best for Japanese/anime translation)")
        info("  Install from: https://ollama.com/download")
        info("  Then run: ollama pull translategemma")
    except Exception:
        info("Ollama not running (optional, start it for best offline translation)")
        # Check if ollama binary exists even if not running
        ollama_exists = False
        try:
            result = subprocess.run(['ollama', '--version'],
                                    capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                ollama_exists = True
                info(f"  Ollama installed ({result.stdout.strip()}) but not running")
                info("  Start Ollama, then run: ollama pull translategemma")
        except Exception:
            pass
        if not ollama_exists:
            info("  Install from: https://ollama.com/download")

    # ── deep-translator (Google Translate) — best online option for CJK ──
    if check_import('deep_translator'):
        ok("deep-translator installed (Google Translate for online fallback)")
    else:
        info("Installing deep-translator (Google Translate, online fallback)...")
        if pip_install('deep-translator'):
            ok("deep-translator installed")
        else:
            warn("deep-translator failed")

    # ── argostranslate — offline fallback for European pairs ──
    if check_import('argostranslate'):
        ok("argostranslate installed (offline European language pairs)")
    else:
        info("Installing argostranslate (offline fallback for European pairs)...")
        if pip_install('argostranslate'):
            ok("argostranslate installed")
        else:
            if not check_import('deep_translator') and not ollama_model:
                warn("No translation engine — translation will be disabled")

    # ── Summary ──
    if ollama_model:
        ok(f"Translation priority: Ollama ({ollama_model}) → Google → argos")
    elif check_import('deep_translator'):
        info("Translation priority: Google Translate → argos (install Ollama for best quality)")
    elif check_import('argostranslate'):
        warn("Translation: argostranslate only (poor for Japanese/Chinese/Korean)")
        info("  For anime subtitles: install Ollama + ollama pull translategemma")


def download_face_models():
    """Download face detection + scene-aware subject detection models."""
    header("[6/6] Detection models")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    # ── YuNet face detection model ──
    yunet_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")

    if os.path.exists(yunet_path) and os.path.getsize(yunet_path) > 50000:
        ok(f"YuNet model exists ({os.path.getsize(yunet_path) // 1024} KB)")
    else:
        yunet_urls = [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ]
        for url in yunet_urls:
            try:
                info("Downloading YuNet face model (330 KB)...")
                req = urllib.request.Request(url, headers={'User-Agent': 'ClipAI-Reframer/1.0'})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                with open(yunet_path, 'wb') as f:
                    f.write(data)
                ok(f"YuNet model downloaded ({len(data) // 1024} KB)")
                break
            except Exception as e:
                warn(f"Download failed: {str(e)[:60]}")
        else:
            warn("Could not download YuNet model")

    # ── YOLO-World v2: scene-aware subject detection ──
    # Detects ANY object by text prompt — anime characters with helmets,
    # mecha, vehicles, animals, explosions. Zero training needed.
    world_path = os.path.join(MODELS_DIR, "yolov8s-worldv2.pt")
    if os.path.exists(world_path) and os.path.getsize(world_path) > 1000000:
        ok(f"YOLO-World v2 model exists ({os.path.getsize(world_path) // 1024 // 1024} MB)")
    else:
        try:
            info("Downloading YOLO-World v2 (scene-aware subject detection, ~47MB)...")
            from ultralytics import YOLO
            # ultralytics auto-downloads from their hub
            model = YOLO("yolov8s-worldv2.pt")
            # Move to models dir if it downloaded elsewhere
            import shutil
            downloaded = "yolov8s-worldv2.pt"
            if os.path.exists(downloaded) and not os.path.exists(world_path):
                shutil.move(downloaded, world_path)
            ok("YOLO-World v2 downloaded (scene-aware subject detection)")
        except Exception as e:
            info(f"YOLO-World v2 download skipped: {str(e)[:80]}")
            info("  The reframer will fall back to yolov8n (person-only detection)")
            info("  For better anime/object tracking: pip install ultralytics && python -c \"from ultralytics import YOLO; YOLO('yolov8s-worldv2.pt')\"")
    return


# ═══════════════════════════════════════════════════════════════
#  SYSTEM CHECKS
# ═══════════════════════════════════════════════════════════════

def check_system(plat):
    """Check system requirements."""
    header("System Check")

    print(f"  Platform:  {plat['system']} {plat['machine']}")
    print(f"  Python:    {sys.version.split()[0]}")
    print(f"  Location:  {SCRIPT_DIR}")

    # Check tkinter
    if check_import('tkinter'):
        ok("tkinter available")
    else:
        fail("tkinter NOT available")
        if plat['is_linux']:
            fail("Fix: sudo apt install python3-tk")
        elif plat['is_mac']:
            fail("Fix: brew install python-tk")
        else:
            fail("Fix: reinstall Python with tcl/tk enabled")
        return False

    # Check ffmpeg
    if check_ffmpeg():
        ok("ffmpeg available")
    else:
        warn("ffmpeg NOT found — export won't work")
        if plat['is_mac']:
            warn("Fix: brew install ffmpeg")
        elif plat['is_linux']:
            warn("Fix: sudo apt install ffmpeg")
        elif plat['is_win']:
            warn("Fix: download from https://www.gyan.dev/ffmpeg/builds/")

    # Check ffplay
    if check_ffplay():
        ok("ffplay available (audio playback)")
    else:
        warn("ffplay not found — preview audio won't play")

    # Check script exists
    script = os.path.join(SCRIPT_DIR, "clipai_reframer.py")
    if os.path.exists(script):
        ok("clipai_reframer.py found")
    else:
        fail("clipai_reframer.py NOT found!")
        return False

    return True


# ═══════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════

def print_summary(plat):
    """Print installation summary."""
    header("Installation Summary")
    print("  ┌──────────────────────────────────────────┐")

    # Python
    print(f"  │  Python:       {sys.version.split()[0]:26s} │")

    # OpenCV
    try:
        import cv2
        print(f"  │  OpenCV:       {cv2.__version__:26s} │")
    except:
        print(f"  │  OpenCV:       {'NOT INSTALLED':26s} │")

    # PyTorch
    try:
        import torch
        cuda = f"CUDA {torch.version.cuda}" if torch.cuda.is_available() else "CPU"
        print(f"  │  PyTorch:      {torch.__version__} ({cuda}){'':10s} │"[:45] + " │")
    except:
        print(f"  │  PyTorch:      {'NOT INSTALLED':26s} │")

    # GPU
    try:
        import torch
        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_mem / 1073741824
                gpu_str = f"{name} ({vram:.0f}GB)"[:26]
            except Exception:
                gpu_str = "CUDA available"
        else:
            gpu_str = "None (CPU mode)"
        print(f"  │  GPU:          {gpu_str:26s} │")
    except Exception:
        print(f"  │  GPU:          {'Unknown':26s} │")

    # Whisper
    try:
        from faster_whisper import WhisperModel
        print(f"  │  Whisper:      {'ready':26s} │")
    except:
        print(f"  │  Whisper:      {'not installed':26s} │")

    # YOLO
    try:
        from ultralytics import YOLO
        print(f"  │  YOLO:         {'ready':26s} │")
    except:
        print(f"  │  YOLO:         {'not installed':26s} │")

    # DNN model
    yunet = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
    if os.path.exists(yunet) and os.path.getsize(yunet) > 50000:
        print(f"  │  Face model:   {'YuNet ready':26s} │")
    else:
        print(f"  │  Face model:   {'not downloaded':26s} │")

    # Translation
    engines = []
    # Check Ollama
    try:
        import urllib.request
        import json as _json
        req = urllib.request.Request('http://localhost:11434/api/tags', method='GET')
        req.add_header('Content-Type', 'application/json')
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = _json.loads(resp.read().decode())
        models = [m.get('name', '').split(':')[0] for m in data.get('models', [])]
        for m in ['translategemma', '7shi/gemma-2-jpn-translate', 'gemma3', 'gemma2']:
            if m in models:
                engines.append(f'Ollama:{m}')
                break
        if not engines:
            for m in models:
                if 'translate' in m or 'gemma' in m:
                    engines.append(f'Ollama:{m}')
                    break
    except Exception:
        pass
    try:
        from deep_translator import GoogleTranslator
        engines.append('Google')
    except:
        pass
    try:
        import argostranslate
        engines.append('argos')
    except:
        pass
    trans_str = ' → '.join(engines) if engines else 'not installed'
    # Truncate if too long for the box
    if len(trans_str) > 26:
        trans_str = trans_str[:25] + '…'
    print(f"  │  Translation:  {trans_str:26s} │")

    # FFmpeg
    ff = "ready" if check_ffmpeg() else "not found"
    print(f"  │  FFmpeg:       {ff:26s} │")

    print("  └──────────────────────────────────────────┘")


# ═══════════════════════════════════════════════════════════════
#  LAUNCH
# ═══════════════════════════════════════════════════════════════

def launch_gui():
    """Launch the ClipAI Reframer GUI."""
    header("Launching ClipAI Reframer...")
    print()
    script = os.path.join(SCRIPT_DIR, "clipai_reframer.py")
    os.chdir(SCRIPT_DIR)
    result = subprocess.run([sys.executable, script, '--gui'])
    sys.exit(result.returncode)


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print(f"\n{BOLD}{'═' * 50}{RESET}")
    print(f"{BOLD}  ClipAI Reframer — Installer{RESET}")
    print(f"{BOLD}{'═' * 50}{RESET}")

    args = sys.argv[1:]
    install_only = '--install-only' in args
    launch_only = '--launch-only' in args

    plat = detect_platform()

    if launch_only:
        launch_gui()
        return

    # System check
    if not check_system(plat):
        print(f"\n{RED}System check failed. Fix the issues above and try again.{RESET}")
        input("\nPress Enter to exit...")
        return

    # Install everything
    install_core_packages()
    install_torch(plat)
    install_whisper()
    install_yolo()
    install_translation()
    download_face_models()

    # Summary
    print_summary(plat)

    if install_only:
        print(f"\n{GREEN}Installation complete.{RESET}")
        print(f"Run: python clipai_reframer.py --gui")
        return

    # Launch
    print()
    launch_gui()


if __name__ == '__main__':
    main()
