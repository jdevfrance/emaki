import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
import paste_editor, detourage, numpy as np
gui_app.messagebox.showinfo = lambda *a, **k: None
tgt = Image.new("RGB", (1600, 1200), (90, 110, 140)); tgt.save("/tmp/vf_c.png")
s = Image.new("RGB", (1200, 900), (200, 60, 60)); s.save("/tmp/vf_s.png")
w, _ = detourage.working_copy(s); m = Image.new("L", w.size, 0); ImageDraw.Draw(m).ellipse((300, 200, 700, 600), fill=255)
app = gui_app.App(); app.geometry("1400x900+0+0"); i2i = app.i2i
def go():
    app.notebook.select(i2i); i2i.output_dir.set("/tmp/vf/out"); i2i.load_source("/tmp/vf_c.png")
    tw, _ = detourage.working_copy(tgt)
    i2i._paste_done(paste_editor.build_montage("/tmp/vf_c.png", "/tmp/vf_s.png", m, dict(cx=tw.width/2, cy=tw.height/2, scale=1, angle=0, flip=False), "/tmp/vf/out"))
    sm = paste_editor.strength_map(i2i.strength_zones, 0.35, 0.8, 0.5)
    sm.resize((480, 360)).save("/tmp/vf_map.png")
    i2i.update(); c = i2i.denoise_scale
    # faire défiler la colonne jusqu'au réglage
    app.after(500, shot)
def shot():
    sb = i2i.paned.panes()[0]
    w = app.nametowidget(sb)
    for cv in app._scroll_canvases:
        try:
            if str(cv).startswith(str(i2i)): cv.yview_moveto(0.55)
        except Exception: pass
    app.update(); subprocess.run(["import", "-window", "root", "/tmp/vf_tab.png"]); app._on_close()
app.after(1500, go); app.mainloop()
