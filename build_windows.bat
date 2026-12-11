@echo off
rem Builds  dist\CLSM Wear Analyzer.exe  (one file).  Run on a Windows PC with Python 3 (python.org) installed:
rem   double-click build_windows.bat
rem The build tools (venv, PyInstaller work files) go to %LOCALAPPDATA%\CLSM_Wear_Analyzer_build, NOT into
rem this folder - it is synced between Mac and Windows; only the finished .exe is put into dist\.
cd /d "%~dp0"
set "WORK=%LOCALAPPDATA%\CLSM_Wear_Analyzer_build"
rem Needs Python 3.12 (numpy<2.3 / scipy<1.16 have no wheels for 3.14).
if not exist "%WORK%\venv\Scripts\python.exe" ( py -V:Astral/CPython3.12.12 -m venv "%WORK%\venv" || py -3.12 -m venv "%WORK%\venv" || python -m venv "%WORK%\venv" )
call "%WORK%\venv\Scripts\activate.bat"
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
pyinstaller --noconfirm --clean --onefile --windowed --name "CLSM Wear Analyzer" ^
  --workpath "%WORK%\build" --specpath "%WORK%" --distpath "%~dp0dist" ^
  --exclude-module IPython --exclude-module PyQt5 --exclude-module PySide6 --exclude-module pytest ^
  CLSM_Wear_Analyzer.py
echo.
echo Done:  dist\CLSM Wear Analyzer.exe
pause
