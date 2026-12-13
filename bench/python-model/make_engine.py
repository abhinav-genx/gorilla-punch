"""Copy the engine part of gorilla_punch.py (no window code) to gp_engine.py for bench.py."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "..", "gorilla_punch.py"), encoding="utf-8").read()
end = src.index("# Mission-control look")
engine = src[:src.rindex("\n# ====", 0, end) + 1]
lines = [l for l in engine.splitlines() if l not in ("import tkinter as tk",
                                                    "from tkinter import messagebox, ttk")]
open(os.path.join(HERE, "gp_engine.py"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote gp_engine.py")
