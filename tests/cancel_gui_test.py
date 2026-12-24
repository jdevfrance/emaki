import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, time, os
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
ERR = []; gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
open("/tmp/fake_delay.txt", "w").write("30")
app = gui_app.App(); R = []; T = {}
def ok(n, c): R.append((n, bool(c)))
def s1():   # onglet ✍ : Arrêter pendant le chargement
    tab = app.prompt_ia
    tab.request.delete("1.0", "end"); tab.request.insert("1.0", "homme assis"); tab._start()
    app.after(1000, s2)
def s2():
    T["t"] = time.time(); app.prompt_ia._toggle_run(); app.after(300, s3)
def s3():
    tab = app.prompt_ia
    ok("✍ : Arrêter pendant le chargement → arrêté en moins de 0,3 s", not tab.worker.is_alive() and "Arrêté" in tab.status.cget("text"))
    ok("✍ : bouton revenu à « Écrire le prompt »", "Écrire" in tab.run_btn.cget("text"))
    ok("✍ : GPU libre aussitôt", not app.gpu_busy())
    app.t2i.prompt.delete("1.0", "end"); app.t2i.prompt.insert("1.0", "un chat"); app.t2i._correct_prompt()
    app.after(1000, s4)
def s4():   # fenêtre : « ■ Arrêter » arrête sans fermer
    d = app.correction_dialog; d.cancel_btn.invoke(); app.after(300, lambda: s5(d))
def s5(d):
    ok("correction : ■ Arrêter → arrêté, fenêtre ouverte", not d.worker.is_alive() and d.winfo_exists() and "Arrêté" in d.status.cget("text"))
    ok("correction : Recommencer disponible", str(d.again_btn.cget("state")) == "normal")
    d.start(); app.after(1000, lambda: s6(d))
def s6(d):   # ✕ pendant le chargement : arrête et ferme
    t = time.time(); d._close(force=True)
    ok("correction : ✕ pendant le chargement → fermée aussitôt", not d.winfo_exists() and app.correction_dialog is None and time.time() - t < 0.3)
    app.after(300, s7)
def s7():
    ok("correction : GPU libre après fermeture", not app.gpu_busy())
    ok("aucune erreur affichée", not ERR)
    os.remove("/tmp/fake_delay.txt")
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
