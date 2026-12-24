import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.showerror = lambda *a, **k: print("ERR", a[1][:80])
app = gui_app.App(); tab = app.prompt_ia; R = []
def ok(n, c): R.append((n, bool(c)))
def go():
    ok("Réflexion cochée par défaut", tab.think_var.get())
    tab.request.delete("1.0", "end"); tab.request.insert("1.0", "homme assis"); tab._start()
def check():
    raw = tab.raw.get("1.0", "end")
    ok("réflexion affichée en direct", raw.startswith("Réflexion du modèle :\nLet me look at the pose.") and "── Réponse ──" in raw)
    ok("réflexion en gris (balise)", "thinking" in tab.raw.tag_names("2.0"))
    ok("prompt sans la réflexion", tab.prompt.get("1.0", "end").startswith("A black and white") and "Knees" not in tab.prompt.get("1.0", "end"))
    tab.think_var.set(False); tab._start()
    app.after(2500, check2)
def check2():
    ok("sans réflexion : pas de bloc", not tab.raw.get("1.0", "end").startswith("Réflexion"))
    app._save_state()
    import json; st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("case enregistrée", st["prompt_ia"]["think"] is False)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    app._on_close()
app.after(1500, go); app.after(4500, check); app.mainloop()
