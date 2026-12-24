import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, inspect
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import chroma_t2i
R = []
def ok(n, c): R.append((n, bool(c)))
ok("T2ISettings.fp8_matmul (activé par défaut)", chroma_t2i.T2ISettings.__dataclass_fields__["fp8_matmul"].default is True)
code = inspect.getsource(chroma_t2i._generate)
ok("génération : FP8 réglé à chaque fois, journal et PNG", "set_fp8_matmul(transformer, s.fp8_matmul" in code and '("linear", "fp8 natif"' in code)
ok("GGUF : pas de conversion FP8, journal explicite", "_enable_gguf_fp8" not in inspect.getsource(chroma_t2i.load_transformer) and "le FP8 natif n'y gagne rien" in code and "FP8 natif désactivé" in code)
app = gui_app.App()
def s1():
    ok("② : case FP8 cochée par défaut", app.t2i.fp8_var.get() is True)
    ok("④ : case FP8 (même panneau)", app.i2i.fp8_var.get() is True)
    ok("② : valeur envoyée à la génération", "fp8_matmul=bool(self.fp8_var.get())" in inspect.getsource(gui_app.T2ITab._collect))
    app.t2i.fp8_var.set(False); app._save_state()
    st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("② : réglage enregistré", st["t2i"]["fp8_matmul"] is False and st["i2i"]["fp8_matmul"] is True)
    app._on_close()
app.after(1200, s1); app.mainloop()
app = gui_app.App()
def s2():
    ok("② : réglage retrouvé", app.t2i.fp8_var.get() is False and app.i2i.fp8_var.get() is True)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1200, s2); app.mainloop()
