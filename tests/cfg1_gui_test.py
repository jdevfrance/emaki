import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
ERR = []; gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def s1():
    for tab, name in ((app, "⑤"), (app.s2v, "⑥"), (app.t2i, "②")):
        tab.cfg_var.set(1.0)
        tab.prompt.delete("1.0", "end"); tab.prompt.insert("1.0", "il sourit, pas de flou")
        tab.negative.delete("1.0", "end")
        ok(f"{name} : CFG lu dans l'onglet", tab._correction_context()["cfg"] == 1.0)
    app._correct_prompt(); app.after(1800, s2)
def s2():
    d = app.correction_dialog
    ok("⑤ CFG 1 : aucun négatif proposé", not d.negative_box.winfo_ismapped() and not d.job.want_negative)
    ok("⑤ CFG 1 : signalé", "CFG 1 : sans négatif" in d.info.cget("text"))
    d._replace(); ok("⑤ CFG 1 : négatif de l'onglet laissé vide", app.negative.get("1.0", "end").strip() == "")
    app.cfg_var.set(1.5); app._correct_prompt(); app.after(1800, s3)
def s3():
    d = app.correction_dialog
    ok("⑤ CFG 1,5 : négatif proposé", d.negative_box.winfo_ismapped() and "CFG 1" not in d.info.cget("text"))
    d._close(); app.cfg_var.set("abc")
    ok("CFG illisible : pas de plantage (None)", app._correction_context()["cfg"] is None)
    app.cfg_var.set(1.0)
    ok("aucune erreur", not ERR)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
