import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, threading
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
ERR, INFO, ASK = [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), False)[1]
app = gui_app.App(); t2i = app.t2i; R = []
def ok(n, c): R.append((n, bool(c)))
ORIG = "(masterpiece:1.2), homme nu, plage, coucher de soleil"
def setp(text, neg=""):
    for w, v in ((t2i.prompt, text), (t2i.negative, neg)):
        w.delete("1.0", "end"); w.insert("1.0", v); w.edit_separator()
def s1():
    ok("bouton présent dans ②", t2i.correct_btn.winfo_exists() and "Corriger pour Chroma" in t2i.correct_btn.cget("text"))
    ok("bouton présent dans ④ (Image → Image)", hasattr(app.i2i, "correct_btn"))
    setp("")
    t2i._correct_prompt()
    ok("prompt vide : message, pas de fenêtre", INFO and "vide" in INFO[-1] and getattr(app, "correction_dialog", None) is None)
    setp(ORIG); t2i.cfg_var.set(3.8)
    t2i.correct_btn.invoke()
    d = app.correction_dialog
    ok("fenêtre ouverte, original à gauche", d.before.get("1.0", "end").strip() == ORIG)
    ok("GPU occupé pendant la correction", app.gpu_busy())
    ok("infos : modèle et réflexion", "gemma-4" in d.info.cget("text") and "Réflexion : oui" in d.info.cget("text"))
    t2i._correct_prompt()
    ok("une seule fenêtre à la fois", app.correction_dialog is d)
    app.after(2500, s2)
def s2():
    d = app.correction_dialog
    after = d.after_text.get("1.0", "end").strip()
    ok("prompt corrigé à droite (sans en-têtes)", after.startswith("A color photograph") and "NOTES" not in after)
    ok("différences : ajouts surlignés", d.after_text.tag_ranges("added"))
    ok("différences : retraits barrés", d.before.tag_ranges("removed"))
    ok("changements affichés", "traduit en anglais" in d.notes.cget("text"))
    ok("négatif proposé (le sien vide)", d.negative_box.winfo_ismapped() and "anime" in d.negative.get("1.0", "end"))
    ok("réflexion affichée", d.think_box.winfo_ismapped() and "Let me look" in d.thinking.get("1.0", "end"))
    ok("bouton Remplacer actif", str(d.replace_btn.cget("state")) == "normal")
    ok("statut : corrigé", "corrigé" in d.status.cget("text"))
    ok("GPU libéré après", not app.gpu_busy())
    ok("bouton de ② actif", str(t2i.correct_btn.cget("state")) == "normal")
    # retouche à la main puis remplacer
    d.after_text.insert("end", " Extra.")
    d._refresh_diff()
    d._replace()
    new = t2i.prompt.get("1.0", "end").strip()
    ok("prompt remplacé (retouche comprise)", new.startswith("A color photograph") and new.endswith("Extra."))
    ok("négatif rempli", "anime" in t2i.negative.get("1.0", "end"))
    ok("fenêtre fermée", app.correction_dialog is None and not d.winfo_exists())
    t2i.prompt.edit_undo()
    ok("Ctrl+Z : retour à l'ancien prompt", t2i.prompt.get("1.0", "end").strip() == ORIG)
    # négatif déjà rempli : un négatif propre à l'image est proposé quand même (negatif_specifique.json)
    setp("un chat", "blurry")
    t2i.generic_var.set(True); t2i._toggle_generic()
    t2i.negative_generic.delete("1.0", "end"); t2i.negative_generic.insert("1.0", "cartoon, bad hands")
    t2i._correct_prompt()
    app.after(2000, s3)
def s3():
    d = app.correction_dialog
    ok("négatif existant : négatif de l'image proposé quand même", d.job.want_negative and d.negative_box.winfo_ismapped())
    ok("titre : négatif actuel rappelé", "actuel : blurry" in d.negative_title.cget("text"))
    ok("proposition sans les termes du générique (cartoon retiré)", d.negative.get("1.0", "end").strip() == "illustration, anime, blurry")
    payload = d.job._payload(False)
    system, user = payload["messages"][0]["content"], payload["messages"][1]["content"]
    ok("consigne : règles SPECIFIC NEGATIVE ajoutées", "SPECIFIC NEGATIVE (these rules" in system and "clean-shaven" in system)
    ok("message : négatif actuel et générique envoyés", "<current_negative>\nblurry\n</current_negative>" in user
       and "<generic_negative>\ncartoon, bad hands\n</generic_negative>" in user and "at most 15 terms" in user)
    ok("infos : négatif de l'image, sans répéter le générique", "sans répéter le négatif générique" in d.info.cget("text"))
    t2i.prompt.insert("end", " modifié")   # changé pendant que la fenêtre est ouverte
    d._replace()
    ok("prompt modifié entre-temps : confirmation, refusée → rien changé",
       ASK and "modifié" in ASK[-1] and t2i.prompt.get("1.0", "end").strip() == "un chat modifié" and d.winfo_exists())
    gui_app.messagebox.askyesno = lambda *a, **k: True
    d._replace()
    gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), False)[1]
    ok("Remplacer : négatif de l'image remplacé", t2i.negative.get("1.0", "end").strip() == "illustration, anime, blurry")
    ok("Remplacer : négatif générique inchangé", t2i.negative_generic.get("1.0", "end").strip() == "cartoon, bad hands")
    t2i.negative.edit_undo()
    ok("Ctrl+Z : ancien négatif de l'image", t2i.negative.get("1.0", "end").strip() == "blurry")
    # negatif_specifique.json : « enabled » false -> ancien comportement (rien si le négatif est rempli)
    import prompt_ia, json
    prompt_ia.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (prompt_ia.DATA_DIR / "negatif_specifique.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")
    setp("un chat", "blurry")
    t2i._correct_prompt()
    app.after(2000, s3b)
def s3b():
    d = app.correction_dialog
    ok("enabled false : rien proposé si le négatif est rempli", not d.job.want_negative and not d.negative_box.winfo_ismapped()
       and "SPECIFIC NEGATIVE (these rules" not in d.job._payload(False)["messages"][0]["content"])
    import prompt_ia
    (prompt_ia.DATA_DIR / "negatif_specifique.json").unlink()
    d._close()
    # génération en cours : bouton grisé et refus
    fake = threading.Event(); th = threading.Thread(target=fake.wait, daemon=True); th.start()
    t2i.worker = th
    t2i._poll_once = True
    app.after(300, s4)
def s4():
    ok("génération en cours : bouton grisé", str(t2i.correct_btn.cget("state")) == "disabled")
    n = len(INFO); t2i._correct_prompt()
    ok("génération en cours : refus", len(INFO) == n + 1 and app.correction_dialog is None)
    t2i.worker = None
    # modèle absent : erreur affichée, pas de plantage
    app.prompt_ia.model_var.set("absent:latest")
    setp("un chien")
    app.after(300, s5)
def s5():
    ok("bouton réactivé", str(t2i.correct_btn.cget("state")) == "normal")
    t2i._correct_prompt()
    app.after(1500, s6)
def s6():
    d = app.correction_dialog
    ok("modèle absent : erreur claire", ERR and "absent" in ERR[-1] and "Échec" in d.status.cget("text"))
    ok("modèle absent : Recommencer actif", str(d.again_btn.cget("state")) == "normal")
    d._close()
    app.prompt_ia.model_var.set("huihui_ai/gemma-4-abliterated:12b-qat")
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
