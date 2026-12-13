# -*- mode: python ; coding: utf-8 -*-
# PyInstaller recipe for Gorilla Punch.  From the repository root:
#     pyinstaller --noconfirm --clean packaging/gorilla_punch.spec
# Produces a folder app (fast start-up):
#   Windows: dist/GorillaPunch/GorillaPunch.exe
#   macOS:   dist/GorillaPunch.app
#   Linux:   dist/GorillaPunch/GorillaPunch
import glob
import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

APP = "GorillaPunch"
VERSION = "1.0.0"
ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ASSETS = os.path.join(ROOT, "assets")
VENDOR = os.path.join(ROOT, "vendor", "llama_cpp")     # llama.cpp's GGUF converter
sys.path.insert(0, VENDOR)
CONSOLE = os.environ.get("GP_CONSOLE") == "1"      # GP_CONSOLE=1 gives a debug build with a console

# transformers loads model code lazily, so list the model families the app supports: every
# dense family with a standard gate/up/down MLP that the app was tested with
FAMILIES = ("qwen2", "qwen3", "llama", "mistral", "ministral", "gemma", "gemma2", "gemma3", "siglip",
            "phi3", "granite", "olmo", "olmo2", "olmo3", "cohere", "cohere2", "smollm3", "glm",
            "glm4", "exaone4", "ernie4_5", "hunyuan_v1_dense", "seed_oss", "stablelm", "apertus",
            "arcee", "nemotron", "helium")
hidden = ["jinja2", "safetensors.torch", "tokenizers", "sentencepiece"]
for pkg in ("transformers.models.auto", "transformers.generation",
            *(f"transformers.models.{f}" for f in FAMILIES)):
    try:
        hidden += collect_submodules(pkg)
    except Exception as ex:
        print(f"note: could not collect {pkg}: {ex}")

# the logo images the window, banner and splash screen use
datas = [(p, "assets") for pat in ("logo_*.png",)
         for p in glob.glob(os.path.join(ASSETS, pat))]
datas.append((os.path.join(ASSETS, "icon.png"), "assets"))
datas += collect_data_files("transformers", include_py_files=False)
# transformers imports the "kernels" helper, which reads its own JSON data files
datas += collect_data_files("kernels", include_py_files=False)
try:
    hidden += collect_submodules("kernels")
except Exception as ex:
    print(f"note: could not collect kernels: {ex}")
# GGUF export: llama.cpp's converter, the gguf library and its YAML metadata reader
for pkg in ("conversion", "gguf"):
    try:
        hidden += collect_submodules(pkg)
    except Exception as ex:
        print(f"note: could not collect {pkg}: {ex}")
hidden += ["yaml", "numpy"]
# accelerate places large models straight onto the GPU (device_map), avoiding a second copy
try:
    hidden += collect_submodules("accelerate")
except Exception as ex:
    print(f"note: could not collect accelerate: {ex}")
# transformers checks installed versions through package metadata
for dist in ("transformers", "tokenizers", "safetensors", "huggingface_hub", "kernels", "accelerate",
             "torch", "numpy", "psutil", "gguf", "pillow",
             "tqdm", "regex", "requests", "packaging", "filelock", "pyyaml", "jinja2",
             "markupsafe", "certifi", "httpx", "fsspec", "typing_extensions"):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

excludes = ["torchvision", "torchaudio", "tensorflow", "jax", "flax", "matplotlib", "pandas",
            "scipy", "IPython", "notebook", "pytest", "sklearn", "onnx", "triton"]

icon = {"win32": os.path.join(ASSETS, "icon.ico"),
        "darwin": os.path.join(ASSETS, "icon.icns")}.get(sys.platform, os.path.join(ASSETS, "icon.png"))

a = Analysis(
    [os.path.join(ROOT, "gorilla_punch.py")],
    pathex=[ROOT, VENDOR],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP,
    debug=False,
    strip=False,
    upx=False,                 # UPX breaks PyTorch libraries
    console=CONSOLE,
    icon=icon,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=APP)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP}.app",
        icon=os.path.join(ASSETS, "icon.icns"),
        bundle_identifier="io.github.abhinav-genx.gorillapunch",
        info_plist={
            "CFBundleName": "Gorilla Punch",
            "CFBundleDisplayName": "Gorilla Punch",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            # keep Tk's default dialog colours readable
            "NSRequiresAquaSystemAppearance": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
