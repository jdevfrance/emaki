import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
im = Image.new("RGB", (832, 480), (70, 90, 120)); ImageDraw.Draw(im).ellipse((350, 80, 480, 260), fill=(200, 160, 130)); im.save("/tmp/wan_start.png")
app = gui_app.App(); app.geometry("1400x900+0+0")
def go():
    app.notebook.select(app.i2v_tab); app._load_image("/tmp/wan_start.png")
    app.prompt.delete("1.0", "end"); app.prompt.insert("1.0", "elle tourne la tête lentement vers la gauche, ses cheveux bougent, zoom avant, masterpiece")
    app.negative.delete("1.0", "end")
    app._correct_prompt(); app.correction_dialog.geometry("1150x720+100+60")
def shot():
    app.update(); subprocess.run(["import", "-window", "root", "/tmp/wan.png"]); app.correction_dialog._close(); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/wan_tab.png"]); app._on_close()
app.after(1500, go); app.after(4500, shot); app.mainloop()
