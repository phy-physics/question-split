@echo off
setlocal EnableDelayedExpansion
title PmrNet Annotate GUI

REM Run from the folder where this bat lives (so relative paths work)
cd /d "%~dp0"

REM ---- Find a Python that already has the required packages ----
set "PY="
for %%V in (3.12 3.11 3.10 3.13 3.14 3.9 3.8) do (
    if not defined PY (
        py -%%V -c "import torch,numpy,cv2,PyQt5" >nul 2>nul
        if !errorlevel!==0 set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import torch,numpy,cv2,PyQt5" >nul 2>nul
    if !errorlevel!==0 set "PY=python"
)
if not defined PY (
    echo [ERROR] No Python with the needed packages was found.
    echo.
    echo Please install the environment first:
    echo   Step 1: open the handwriting folder
    echo   Step 2: double-click install_env.bat
    echo   Step 3: when it finishes, double-click this file again.
    echo.
    pause
    exit /b 1
)

echo Launching annotate_gui with: !PY!
!PY! annotate_gui.py

REM If the program crashed, keep the window open so you can read the error
if errorlevel 1 (
    echo.
    echo [ERROR] The program exited with an error. See messages above.
    pause
)
endlocal
