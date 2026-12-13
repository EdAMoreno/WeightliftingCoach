@echo off
rem Double-click to start WeightliftingCoach with the "lift" environment's Python.
rem Keep this file in the same folder as run.py.

set "ENV=%USERPROFILE%\anaconda3\envs\lift"
if not exist "%ENV%\python.exe" (
    echo The "lift" environment was not found at:
    echo   %ENV%
    echo.
    echo Create it once from Anaconda Prompt:
    echo   python -m conda create -n lift python=3.11 -y
    echo   "%ENV%\python.exe" -m pip install mediapipe opencv-python bleak pyserial scikit-learn pandas scipy joblib
    pause
    exit /b 1
)

set "PATH=%ENV%;%ENV%\Library\mingw-w64\bin;%ENV%\Library\usr\bin;%ENV%\Library\bin;%ENV%\Scripts;%PATH%"

echo.
echo WeightliftingCoach
echo How is the wrist IMU connected?
echo   U = USB cable  (most reliable)
echo   B = Bluetooth  (wireless)
choice /c UB /n /m "Press U or B: "
if errorlevel 2 (
    set "WC_IMU=ble"
    echo Using Bluetooth.
) else (
    set "WC_IMU=usb"
    echo Using the USB cable.
)

cd /d "%~dp0"
"%ENV%\python.exe" run.py
pause
