import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("import gui_app")[0]
exec(compile(src, "fakes", "exec"))
from types import SimpleNamespace as E
from PIL import Image, ImageDraw
import tkinter as tk, paste_editor as pe
root = tk.Tk(); root.geometry("10x10+0+0")
t = Image.new("RGB", (1000, 750), (60, 80, 100)); ImageDraw.Draw(t).rectangle((0, 560, 1000, 750), fill=(120, 100, 80))
part = Image.new("RGBA", (220, 320), (0, 0, 0, 0)); ImageDraw.Draw(part).rounded_rectangle((10, 10, 210, 310), 40, fill=(220, 180, 150, 255))
for y in range(20, 300, 30): ImageDraw.Draw(part).line((20, y, 200, y), fill=(160, 90, 70, 255), width=6)
ed = pe.PasteEditor(root, t, part, start=dict(cx=500, cy=400)); ed.geometry("1400x900+0+0")
def go():
    ed.update(); d, ox, oy = ed._view()
    ed.tool.set("warp"); ed._tool_changed(); ed.brush = 70
    sx, sy = ox + 500 * d, oy + 400 * d
    ed._press(E(x=sx, y=sy, state=0))
    for k in range(1, 15): ed._move(E(x=sx + 3 * k, y=sy - 2 * k, state=0))
    ed._release(E(x=0, y=0))
    ed.tool.set("erase"); ed._tool_changed(); ed.brush = 35
    ex, ey = ox + 420 * d, oy + 280 * d
    ed._press(E(x=ex, y=ey, state=0))
    for k in range(1, 10): ed._move(E(x=ex + 4 * k, y=ey, state=0))
    ed._release(E(x=0, y=0))
    ed._hover(E(x=ex + 120, y=ey + 180)); ed._render()
    root.after(400, shot)
def shot():
    ed.update(); subprocess.run(["import", "-window", "root", "/tmp/pe_shot.png"]); root.destroy()
root.after(800, go); root.mainloop()
