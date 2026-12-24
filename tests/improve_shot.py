import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw, PngImagePlugin
meta = PngImagePlugin.PngInfo()
for k, v in dict(prompt="A black and white full body photograph of a man standing in a studio, soft light from the left.", negative_prompt="blurry, illustration", seed=12345, cfg=3.8).items(): meta.add_text(k, str(v))
im = Image.new("RGB", (768, 1024), (70, 70, 70)); dr = ImageDraw.Draw(im); dr.ellipse((300, 120, 460, 300), fill=(190, 190, 190)); dr.rectangle((280, 300, 480, 1024), fill=(170, 170, 170)); im.save("/tmp/imp/shot.png", pnginfo=meta)
app = gui_app.App(); app.geometry("1400x900+0+0")
def go():
    app.t2i._show_image("/tmp/imp/shot.png"); app.t2i._open_improve()
    d = app.improve_dialog; d.geometry("1320x860+40+20"); d.remark.insert("1.0", "les pieds sont coupés, je voulais un plein pied")
    d.start()
def shot():
    app.update(); subprocess.run(["import", "-window", "root", "/tmp/improve.png"]); app.improve_dialog._close(); app._on_close()
app.after(1500, go); app.after(5000, shot); app.mainloop()
