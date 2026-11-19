@echo off
setlocal EnableDelayedExpansion
title Install PmrNet Environment - ALL Python versions

echo ============================================================
echo  Installing PmrNet deps into EVERY installed Python 3
echo  Using Tsinghua mirror - no VPN needed
echo  NOTE: torch is large; each version downloads its own copy.
echo        Versions too new (3.13+) may fail and will be skipped.
echo ============================================================
echo.

set "MIRROR=-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"
set "PKGS=numpy opencv-python PyQt5 torch"

REM ---- Collect all installed Python 3 interpreters that have pip ----
set "N=0"
for %%V in (3.8 3.9 3.10 3.11 3.12 3.13 3.14) do (
    py -%%V -m pip --version >nul 2>nul
    if !errorlevel!==0 (
        set /a N+=1
        set "PY!N!=py -%%V"
        set "V!N!=Python %%V"
    )
)
REM Also the bare "python" on PATH, if it has pip
where python >nul 2>nul
if !errorlevel!==0 (
    python -m pip --version >nul 2>nul
    if !errorlevel!==0 (
        set /a N+=1
        set "PY!N!=python"
        set "V!N!=python on PATH"
    )
)

if !N!==0 (
    echo [ERROR] No Python 3 with pip found.
    echo Install Python 3.10~3.12 from https://www.python.org/downloads/ then re-run.
    echo.
    pause
    exit /b 1
)

echo Found !N! Python interpreter^&s^:
for /L %%i in (1,1,!N!) do echo    %%i. !V%%i!  ^(!PY%%i!^)
echo.

REM ---- Install into each one ----
for /L %%i in (1,1,!N!) do (
    echo ============================================================
    echo [%%i/!N!] Installing into !V%%i!
    echo ============================================================
    !PY%%i! --version
    !PY%%i! -m pip install --user --upgrade pip %MIRROR%
    !PY%%i! -m pip install --user %PKGS% %MIRROR%
    if !errorlevel!==0 (
        echo [OK] !V%%i! - all packages installed.
    ) else (
        echo [FAIL] !V%%i! - install failed, likely no torch wheel for this version. Skipping.
    )
    echo.
)

REM ---- Verify each ----
echo ============================================================
echo  Verification summary
echo ============================================================
for /L %%i in (1,1,!N!) do (
    !PY%%i! -c "import torch,numpy,cv2,PyQt5; print('OK ', '!V%%i!')" >nul 2>nul
    if !errorlevel!==0 ( echo PASS  !V%%i! ) else ( echo FAIL  !V%%i! )
)

echo.
echo ============================================================
echo  All done. Versions marked PASS are ready to run annotate_gui.py.
echo ============================================================
echo.
pause
