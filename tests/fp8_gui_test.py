import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import i2v, inspect
R = []
def ok(n, c): R.append((n, bool(c)))
ok("Settings.fp8_matmul (activé par défaut)", i2v.Settings.__dataclass_fields__["fp8_matmul"].default is True)
code = inspect.getsource(i2v.generate)
ok("generate règle le FP8 natif à chaque génération et l'écrit au journal", "set_fp8_matmul(transformer, s.fp8_matmul" in code and "FP8 natif" in code)
app = gui_app.App()
def s1():
    ok("⑤ : case « Calcul FP8 natif » cochée par défaut", app.fp8_var.get() is True)
    src_ = inspect.getsource(gui_app.App._collect_settings)
    ok("⑤ : valeur envoyée à la génération", "fp8_matmul=bool(self.fp8_var.get())" in src_)
    app.fp8_var.set(False); app._save_state()
    st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("⑤ : réglage enregistré", json.dumps(st).count('"fp8_matmul": false') == 1)
    app._on_close()
app.after(1200, s1); app.mainloop()
app = gui_app.App()
def s2():
    ok("⑤ : réglage retrouvé au lancement", app.fp8_var.get() is False)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1200, s2); app.mainloop()
