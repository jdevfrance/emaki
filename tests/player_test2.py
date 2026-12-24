import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
EMAKI = sys.argv[1]; OUT = sys.argv[2]; H = int(sys.argv[3])
src = open(_os.path.join(_TESTS, "smoke_gui.py")).read().replace('EMAKI = _EMAKI', f'EMAKI = "{EMAKI}"')
src = src.split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
app = gui_app.App()
app.geometry(f"1500x{H}+0+0")
i2v = [t for t in app.notebook.tabs() if "Image → Vidéo" in app.notebook.tab(t, "text")][0]
app.notebook.select(i2v)
frames = []
for k in range(40):
    im = Image.new("RGB", (480, 832), (40, 60, 90)); d = ImageDraw.Draw(im); d.ellipse((100 + k * 5, 300, 300 + k * 5, 500), fill=(220, 180, 120))
    frames.append(im)
def go():
    app.player.load(frames, 16)
def check():
    app.panel.toggle_details(); app.update(); app.after(600, check2)
def check2():
    app.update()
    p = app.player
    bars = [w for w in p.winfo_children() if isinstance(w, gui_app.ttk.Frame)]
    top = app.winfo_rooty() + app.winfo_height()
    for w in p.winfo_children():
        pass
    # trouve la barre « Vitesse » : parent du combobox de vitesse
    combo = [w for w in p.winfo_children() for c in w.winfo_children() if isinstance(c, gui_app.ttk.Combobox)]
    bar2 = combo[0] if combo else None
    vis = bar2 is not None and bar2.winfo_ismapped() and bar2.winfo_height() > 5 and (bar2.winfo_rooty() + bar2.winfo_height() <= top)
    print(f"H={H} barre vitesse/A-B visible: {vis}  (hauteur barre={bar2.winfo_height() if bar2 else None}, bas={bar2.winfo_rooty()+bar2.winfo_height() if bar2 else None}, bas fenêtre={top})")
    subprocess.run(["import", "-window", "root", OUT])
    app._on_close()
app.after(1500, go); app.after(4000, check)
app.mainloop()
