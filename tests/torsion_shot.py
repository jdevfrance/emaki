import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("import gui_app")[0]
exec(compile(src, "fakes", "exec"))
from types import SimpleNamespace as E
from PIL import Image, ImageDraw
import tkinter as tk, subprocess
import paste_editor as pe
root = tk.Tk(); root.geometry("1300x900")
target = Image.new("RGB", (1000, 750), (60, 80, 100))
part = Image.new("RGBA", (300, 400), (0, 0, 0, 0)); dr = ImageDraw.Draw(part)
for k in range(0, 300, 30): dr.rectangle((k, 0, k + 14, 399), fill=(220, 180, 150, 255))
for k in range(0, 400, 30): dr.rectangle((0, k, 299, k + 14), fill=(150, 60, 60, 255))
ed = pe.PasteEditor(root, target, part, start=dict(cx=500, cy=375)); ed.p["angle"] = 12
root.update(); ed.tool.set("warp"); ed._tool_changed(); root.update()
x, y = ed._part_to_screen(*ed.mesh[1, 2]); ed._press(E(x=x, y=y, state=0)); ed._move(E(x=x + 60, y=y - 30, state=0)); ed._release(E(x=0, y=0))
x, y = ed._part_to_screen(ed._box[0] + 150, ed._box[1] + 330); ed._press(E(x=x, y=y, state=0)); ed._move(E(x=x - 40, y=y + 40, state=0))
root.update(); ed.update(); root.after(300); root.update()
subprocess.run(["import", "-window", "root", "/tmp/torsion.png"])
