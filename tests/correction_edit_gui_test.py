"""Fenêtre « Corriger » : le prompt de gauche se modifie, ↻ Recommencer / Ctrl+Entrée corrige le texte modifié."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
ASK = []
gui_app.messagebox.showerror = lambda *a, **k: None
gui_app.messagebox.showinfo = lambda *a, **k: None
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
app = gui_app.App(); t2i = app.t2i; R = []
def ok(n, c): R.append((n, bool(c)))
ORIG = "homme nu, plage, coucher de soleil"
def s1():
    t2i.prompt.delete("1.0", "end"); t2i.prompt.insert("1.0", ORIG); t2i.cfg_var.set(3.8)
    t2i._correct_prompt()
    app.after(2500, s2)
def s2():
    d = app.correction_dialog
    ok("texte de gauche modifiable", str(d.before.cget("state")) == "normal")
    ok("libellé : modifiable, Recommencer", "modifiable" in [w for w in d.cols.winfo_children() if "text" in w.keys()][0].cget("text"))
    d.before.insert("end", ", tatouage sur le bras")
    d.before.focus_force(); app.update()
    d.before.event_generate("<KeyRelease>", when="tail"); app.update(); app.after(400); app.update()
    removed = d.before.tag_ranges("removed")
    text = d.before.get("1.0", "end-1c")
    marked = "".join(d.before.get(a, b) for a, b in zip(removed[0::2], removed[1::2]))
    ok("différences recalculées avec le texte modifié", "tatouage" in marked)
    d.before.focus_force(); app.update()
    d.before.event_generate("<Control-Return>", when="tail"); app.update()
    ok("Ctrl+Entrée : correction relancée sur le texte modifié", d.job.request == ORIG + ", tatouage sur le bras" and d.original == d.job.request)
    app.after(2500, s3)
def s3():
    d = app.correction_dialog
    ok("correction reçue", d.after_text.get("1.0", "end").strip().startswith("A color photograph"))
    d.before.edit_undo(); app.update()
    ok("Ctrl+Z dans le texte de gauche : modification annulée", d.before.get("1.0", "end").strip() == ORIG)
    d.before.delete("1.0", "end"); d.start()
    ok("texte de gauche vide : rien n'est lancé, message", "vide" in d.status.cget("text") and d.job.request == ORIG + ", tatouage sur le bras")
    d.before.insert("1.0", "une femme"); d.again_btn.invoke(); app.update()
    ok("↻ Recommencer : corrige le nouveau texte", d.job.request == "une femme")
    app.after(2500, s4)
def s4():
    d = app.correction_dialog
    n = len(ASK)
    d._replace()
    ok("Remplacer : sans confirmation (l'onglet n'a pas changé)", len(ASK) == n)
    ok("Remplacer : le prompt corrigé va dans l'onglet", t2i.prompt.get("1.0", "end").strip().startswith("A color photograph"))
    for n_, c in R: print(("OK    " if c else "ÉCHEC ") + n_)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
