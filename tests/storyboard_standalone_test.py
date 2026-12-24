"""Storyboard.bat (gui.py --storyboard) : Emaki chargé sans fenêtre, fermeture sans réécrire ses réglages."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, time, tempfile, json
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
import storyboard as sbm, storyboard_app as sba, user_data
sbm.STORYBOARDS_DIR = Path(tempfile.mkdtemp()) / "sb"
R = []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
app = gui_app.App()
for _ in range(20): app.update(); time.sleep(0.02)
settings = user_data.SETTINGS_FILE
before = settings.read_bytes() if settings.exists() else None
win = sba.run_standalone(app)
for _ in range(20): app.update(); time.sleep(0.02)
ok("Emaki caché", app.state() == "withdrawn")
ok("fenêtre du storyboard visible", win.winfo_ismapped() and win.standalone)
code = open(_os.path.join(_EMAKI, "gui.py"), encoding="utf-8").read()
ok("gui.py : option --storyboard", '"--storyboard" in sys.argv' in code and "run_standalone(app)" in code)
bat = open(_os.path.join(_EMAKI, "Storyboard.bat"), "rb").read()
ok("Storyboard.bat (CRLF)", b"gui.py --storyboard\r\n" in bat)
win.close()
try:
    alive = bool(app.winfo_exists())
except Exception:
    alive = False
ok("fermer le storyboard ferme Emaki caché", not alive)
after = settings.read_bytes() if settings.exists() else None
ok("réglages d'Emaki non réécrits", before == after)
print(f"{sum(c for _, c in R)}/{len(R)}")
