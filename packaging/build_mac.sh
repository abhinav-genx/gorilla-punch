#!/usr/bin/env bash
# Build the macOS app (Apple silicon: M1 or newer).
# Use Python from python.org (it includes a working Tk).  Homebrew Python also works after:
#   brew install python-tk@3.12
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

if [ "$(uname -m)" != "arm64" ]; then
  echo "This Mac has an Intel chip. Current PyTorch has no Intel-Mac builds, so the app"
  echo "cannot be built or run here. Use an Apple silicon Mac, Windows or Linux."
  exit 1
fi

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch==2.15.0
pip install -r packaging/requirements-build.txt

pyinstaller --noconfirm --clean packaging/gorilla_punch.spec

echo "Checking the build..."
./dist/GorillaPunch.app/Contents/MacOS/GorillaPunch --check

# ad-hoc signature so Apple silicon will run it (not notarised: see README)
codesign --force --deep --sign - dist/GorillaPunch.app
ditto -c -k --keepParent dist/GorillaPunch.app GorillaPunch-mac-arm64.zip
echo
echo "Done.  App:     dist/GorillaPunch.app"
echo "       Share:   GorillaPunch-mac-arm64.zip"
