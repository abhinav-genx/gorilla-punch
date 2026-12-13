#!/usr/bin/env bash
# Build the Linux app.  Needs Python 3.10-3.13 with tkinter (Ubuntu/Debian: sudo apt install python3-venv python3-tk)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r packaging/requirements-build.txt

pyinstaller --noconfirm --clean packaging/gorilla_punch.spec

echo "Checking the build..."
if [ -n "${DISPLAY:-}" ]; then
  ./dist/GorillaPunch/GorillaPunch --check
elif command -v xvfb-run >/dev/null; then
  xvfb-run -a ./dist/GorillaPunch/GorillaPunch --check
else
  ./dist/GorillaPunch/GorillaPunch --check
fi

tar -C dist -czf GorillaPunch-linux-x86_64.tar.gz GorillaPunch
echo
echo "Done.  Run:     ./dist/GorillaPunch/GorillaPunch"
echo "       Share:   GorillaPunch-linux-x86_64.tar.gz"
