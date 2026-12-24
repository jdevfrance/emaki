"""② et ④ : deux champs de négatif, fusionnés à la génération ; le générique n'est jamais remplacé."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.askyesno = lambda *a, **k: True
gui_app.messagebox.showinfo = lambda *a, **k: None
R = []
def ok(n, c): R.append((n, bool(c)))
def setw(w, text):
    w.configure(state="normal"); w.delete("1.0", "end"); w.insert("1.0", text)
def get(w): return w.get("1.0", "end").strip()
D = gui_app.DEFAULT_GENERIC_NEGATIVE
app = gui_app.App(); t2i, i2i, ia = app.t2i, app.i2i, app.prompt_ia
def s1():
    for name, tab in (("②", t2i), ("④", i2i)):
        ok(f"{name} : champ générique, prérempli par défaut, case cochée", get(tab.negative_generic) == D and tab.generic_var.get())
    setw(t2i.negative, "beard, stubble, bad anatomy")
    setw(t2i.negative_generic, "bad anatomy, extra fingers, deformed hands")
    ok("négatif complet = image + générique sans doublon", t2i.full_negative() == "beard, stubble, bad anatomy, extra fingers, deformed hands")
    t2i._missing_models = lambda: []
    t2i.random_seed.set(True)
    setw(t2i.prompt, "A man on a sofa.")
    s = t2i._collect()
    ok("génération : T2ISettings reçoit le négatif complet", s.negative_prompt == "beard, stubble, bad anatomy, extra fingers, deformed hands")
    t2i.generic_var.set(False); t2i._toggle_generic()
    ok("décoché : négatif de l'image seul, champ grisé", t2i._collect().negative_prompt == "beard, stubble, bad anatomy"
       and str(t2i.negative_generic.cget("state")) == "disabled")
    t2i.generic_var.set(True); t2i._toggle_generic()
    ok("recoché : champ modifiable", str(t2i.negative_generic.cget("state")) == "normal")
    # Prompt IA -> ② : le générique reste, ses termes sont retirés du négatif proposé
    ia.recommended_var.set(False); ia.raw_var.set(False); ia._update_raw_mode()
    setw(ia.prompt, "A photograph of a soldier."); setw(ia.negative, "illustration, Extra fingers, beard")
    ia._send(False)
    ok("Prompt IA : négatif de l'image remplacé, sans les termes du générique", get(t2i.negative) == "illustration, beard")
    ok("Prompt IA : générique intact", get(t2i.negative_generic) == "bad anatomy, extra fingers, deformed hands")
    # prompt enregistré : seul le négatif de l'image est concerné
    ok("retrait générique : négatif sans terme commun inchangé", t2i.specific_negative("cartoon ,  cgi") == "cartoon ,  cgi")
    # ↺ défaut, annulable
    t2i._reset_generic()
    ok("↺ : générique par défaut", get(t2i.negative_generic) == D)
    t2i.negative_generic.edit_undo()
    ok("↺ annulable par Ctrl+Z", get(t2i.negative_generic) == "bad anatomy, extra fingers, deformed hands")
    # ④ indépendant
    setw(i2i.negative_generic, "deformed feet")
    ok("④ : générique propre à l'onglet", get(t2i.negative_generic) != "deformed feet")
    # sauvegarde
    st = t2i.get_state()
    ok("état : générique et case enregistrés", st["negative_generic"] == "bad anatomy, extra fingers, deformed hands" and st["use_generic_negative"] is True)
    t2i.generic_var.set(False); t2i._toggle_generic()
    app._on_close()
app.after(1200, s1); app.mainloop()
# relance : état relu
app = gui_app.App()
def s2():
    t2i, i2i = app.t2i, app.i2i
    ok("relance : générique de ② relu", get(t2i.negative_generic) == "bad anatomy, extra fingers, deformed hands")
    ok("relance : case décochée relue, champ grisé", not t2i.generic_var.get() and str(t2i.negative_generic.cget("state")) == "disabled")
    ok("relance : négatif de l'image relu", get(t2i.negative) == "illustration, beard")
    ok("relance : générique de ④ relu", get(i2i.negative_generic) == "deformed feet")
    try:
        t2i.negative_generic.edit_undo(); undone = True
    except Exception:
        undone = False
    ok("relance : pas d'annulation vers un champ vide", not undone and get(t2i.negative_generic) == "bad anatomy, extra fingers, deformed hands")
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1200, s2); app.mainloop()
