@echo off
REM =============================================
REM Setup virtual environment for picvario-logo-niokr
REM Run from project root:  scripts\setup_env.bat
REM =============================================
setlocal enabledelayedexpansion

echo [1/4] Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo ERROR: failed to create venv
    exit /b 1
)

echo [2/4] Activating venv and upgrading pip...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo [3/4] Installing dependencies from requirements.txt...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed
    exit /b 1
)

echo [4/4] Verifying imports...
python -c "
import torch
import torchvision
import transformers
from PIL import Image
import numpy
import matplotlib
print('  torch:', torch.__version__)
print('  torchvision:', torchvision.__version__)
print('  transformers:', transformers.__version__)
print('  numpy:', numpy.__version__)
print('  matplotlib:', matplotlib.__version__)
print('  PIL:', Image.__version__)
cuda = torch.cuda.is_available()
print('  CUDA:', 'YES' if cuda else 'NO')
if cuda:
    print('  GPU:', torch.cuda.get_device_name(0))
    print('  VRAM:', torch.cuda.get_device_properties(0).total_mem/1e9, 'GB')
print()
print('All imports OK')
"
if errorlevel 1 (
    echo ERROR: import verification failed
    exit /b 1
)

echo.
echo =============================================
echo Setup complete!
echo Activate with:  call .venv\Scripts\activate.bat
echo =============================================
