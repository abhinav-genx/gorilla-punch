@echo off
rem Build the Windows app. Needs Python 3.10-3.13 from python.org (keep "tcl/tk" ticked during install).
setlocal
cd /d "%~dp0\.."

py -3.12 -m venv .venv 2>nul || python -m venv .venv
if errorlevel 1 (
  echo Could not create a virtual environment. Install Python from https://www.python.org
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu || exit /b 1
pip install -r packaging\requirements-build.txt || exit /b 1

pyinstaller --noconfirm --clean packaging\gorilla_punch.spec || exit /b 1

echo Checking the build...
powershell -NoProfile -Command "$p = Start-Process -FilePath 'dist\GorillaPunch\GorillaPunch.exe' -ArgumentList '--check' -Wait -PassThru; exit $p.ExitCode"
if errorlevel 1 (
  echo Build check failed - see %USERPROFILE%\.gorilla_punch.log
  exit /b 1
)

powershell -NoProfile -Command "Compress-Archive -Force -Path dist\GorillaPunch -DestinationPath GorillaPunch-windows-x64.zip"
echo.
echo Done.  Run:    dist\GorillaPunch\GorillaPunch.exe
echo        Share:  GorillaPunch-windows-x64.zip
