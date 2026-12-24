import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.showerror = lambda *a, **k: print("ERR", a[1][:80])
from PIL import Image; Image.new("RGB", (600, 800), (50, 50, 50)).save("/tmp/rawref.jpg")
app = gui_app.App(); tab = app.prompt_ia; R = []
def ok(n, c): R.append((n, bool(c)))
def go():
    ok("mode brut décoché par défaut", not tab.raw_var.get())
    tab.raw_var.set(True); tab._update_raw_mode()
    ok("style, studio, température grisés", str(tab.style_combo.cget("state")) == "disabled" and "disabled" in str(tab.studio_check.state()) and "disabled" in str(tab.temperature_spin.state()))
    ok("état : consigne Chroma seule", tab.data_status.cget("text").startswith("Mode brut : consigne Chroma par défaut"))
    tab._load_image("/tmp/rawref.jpg"); tab.request.delete("1.0", "end"); tab.request.insert("1.0", "décris cette image"); tab._start()
def check():
    ok("prompt reçu en mode brut", tab.prompt.get("1.0", "end").strip().startswith("A black and white"))
    ok("historique marqué Brut", tab.history and tab.history[0]["style"] == "Brut")
    ok("pas de ligne de cadrage", "Cadrage" not in tab.raw.get("1.0", "3.0"))
    app._save_state(); app._on_close()
    app2 = gui_app.App(); t2 = app2.prompt_ia
    def after():
        ok("mode brut rétabli au lancement, widgets grisés", t2.raw_var.get() and str(t2.style_combo.cget("state")) == "disabled")
        t2.raw_var.set(False); t2._update_raw_mode()
        ok("décoché : widgets réactivés", str(t2.style_combo.cget("state")) == "readonly" and not t2.data_status.cget("text").startswith("Mode brut"))
        for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
        app2._on_close()
    app2.after(1500, after)
app.after(1500, go); app.after(4500, check); app.mainloop()
