import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
ERR = []; gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
app = gui_app.App(); R = []; ia = app.prompt_ia
def ok(n, c): R.append((n, bool(c)))
def s1():
    ia.think_var.set(True)
    app.prompt.delete("1.0", "end"); app.prompt.insert("1.0", "il sourit"); app._correct_prompt()
    d = app.correction_dialog
    ok("case Réflexion dans la fenêtre, cochée comme l'onglet ✍", d.think_check.winfo_exists() and "selected" in d.think_check.state())
    ok("correction avec réflexion", d.job.think and "Réflexion : oui" in d.info.cget("text"))
    app.after(2000, s2)
def s2():
    d = app.correction_dialog
    ok("réflexion affichée", d.think_box.winfo_ismapped() and "Let me look" in d.thinking.get("1.0", "end"))
    d.think_check.invoke()
    ok("décochée dans la fenêtre → décochée dans l'onglet ✍", ia.think_var.get() is False)
    d.start()
    ok("Recommencer sans réflexion", not d.job.think and "Réflexion : non" in d.info.cget("text") and not d.think_box.winfo_ismapped())
    app.after(2000, s3)
def s3():
    d = app.correction_dialog
    ok("correction reçue sans réflexion", d.after_text.get("1.0", "end").startswith("The man") and not d.thinking.get("1.0", "end").strip())
    ok("payload sans réflexion", d.job.options["num_predict"] == 1500)
    d._close()
    app._save_state()
    import json; st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("réglage enregistré (même que ✍)", st["prompt_ia"]["think"] is False)
    ok("aucune erreur", not ERR)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
