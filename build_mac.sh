#!/bin/bash
# Builds  dist/CLSM Wear Analyzer.app  (+ a .zip to share).  Run on a Mac:  bash build_mac.sh
set -e
cd "$(dirname "$0")"
# Use the python.org Python (www.python.org/downloads). Anaconda's Python makes the packaged
# app crash (Tcl/Tk + GIL error), so it is skipped unless PYTHON=... is set explicitly.
PY=${PYTHON:-$(ls /usr/local/bin/python3.1[0-9] /Library/Frameworks/Python.framework/Versions/3.1*/bin/python3 2>/dev/null | head -1)}
PY=${PY:-python3}
case "$("$PY" -c 'import sys; print(sys.prefix)')" in *conda*) echo "WARNING: $PY is Anaconda - the app may crash. Install Python from python.org.";; esac
echo "Building with $PY"
[ -d .venv-build ] || "$PY" -m venv .venv-build
source .venv-build/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
pyinstaller --noconfirm --clean --windowed --name "CLSM Wear Analyzer" \
  --osx-bundle-identifier org.clsm.wearanalyzer \
  --exclude-module IPython --exclude-module PyQt5 --exclude-module PySide6 --exclude-module pytest \
  CLSM_Wear_Analyzer.py
cd dist && rm -f "CLSM Wear Analyzer-mac.zip" && ditto -c -k --keepParent "CLSM Wear Analyzer.app" "CLSM Wear Analyzer-mac.zip"
echo; echo "Done:  dist/CLSM Wear Analyzer.app   (share: dist/CLSM Wear Analyzer-mac.zip)"
