import os as _os
_TESTS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))   # dossier tests/
_EMAKI = _os.path.dirname(_TESTS)
import sys; sys.argv = ["x"]
__file__ = _os.path.join(_TESTS, "smoke_gui2.py")   # l'en-tête calcule ses chemins depuis __file__
src = open(__file__, encoding="utf-8").read().split("app = gui_app.App()")[0]
exec(compile(src, "s", "exec"))
try:
    app = gui_app.App(); app.update()
    print("DÉMARRE :", gui_app.VERSION if hasattr(gui_app, "VERSION") else "", sys.version.split()[0])
    app.destroy()
except Exception as e:
    print("PLANTE :", type(e).__name__, e)
