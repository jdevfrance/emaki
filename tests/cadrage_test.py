import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
Image.new("RGB", (720, 1280), (90, 70, 60)).save("/tmp/vertical.jpg")
gui_app.messagebox.showerror = lambda *a, **k: print("ERR", a[1][:80])
app = gui_app.App(); tab = app.prompt_ia; R = []
def go():
    tab._load_image("/tmp/vertical.jpg"); tab.request.delete("1.0", "end"); tab.request.insert("1.0", "chemise rouge"); tab._start()
def check():
    import json, urllib.request
    R.append(("format imposé par la photo 9:16 (le modèle disait square)", tab.format_var.get() == gui_app.PROMPT_IA_FORMATS["tall"]))
    R.append(("historique au bon format", tab.history and tab.history[0]["format"] == "tall"))
    R.append(("cadrage mesuré affiché en tête de la réponse", tab.raw.get("1.0", "3.0").startswith("[Cadrage mesuré : coupé aux genoux")))
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    app._on_close()
app.after(1500, go); app.after(4500, check); app.mainloop()
