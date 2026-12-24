import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, threading
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
ERR, INFO, ASK = [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), False)[1]
IMG = "/tmp/wan_start.png"; Image.new("RGB", (832, 480), (120, 90, 80)).save(IMG)
app = gui_app.App(); s2v = app.s2v; R = []
def ok(n, c): R.append((n, bool(c)))
def setp(w, text, neg=""):
    for t, v in ((w.prompt, text), (w.negative, neg)):
        t.delete("1.0", "end"); t.insert("1.0", v); t.edit_separator()
def s1():
    ok("⑤ : bouton « Corriger pour Wan »", "Corriger pour Wan" in app.correct_btn.cget("text"))
    ok("⑥ : bouton « Corriger pour Wan »", "Corriger pour Wan" in s2v.correct_btn.cget("text"))
    ok("② : toujours « Corriger pour Chroma »", "Chroma" in app.t2i.correct_btn.cget("text"))
    app._load_image(IMG); app.frames_var.set(81); app.fps_var.set(16); app.cfg_var.set(3.5)
    setp(app, "elle tourne la tête lentement, zoom avant")
    app.correct_btn.invoke()
    d = app.correction_dialog
    ok("⑤ : fenêtre Wan (image → vidéo)", d.target == "i2v" and "image → vidéo" in d.title())
    ok("⑤ : image envoyée, durée annoncée", "Image de départ : envoyée" in d.info.cget("text") and "5,1 s" in d.info.cget("text"))
    ok("⑤ : vignette de l'image", d._thumb is not None)
    ok("⑤ : consigne correction_wan par défaut", "Consigne : par défaut" in d.info.cget("text"))
    app.after(2500, s2)
def s2():
    d = app.correction_dialog
    ok("⑤ : prompt corrigé", d.after_text.get("1.0", "end").startswith("The man slowly turns"))
    ok("⑤ : alerte ⚠ affichée en orange", "⚠" in d.notes.cget("text") and str(d.notes.cget("foreground")) == gui_app.WARNING)
    ok("⑤ : négatif proposé (vide)", d.negative_box.winfo_ismapped() and "frozen frame" in d.negative.get("1.0", "end"))
    d._replace()
    ok("⑤ : prompt et négatif remplacés", app.prompt.get("1.0", "end").startswith("The man slowly") and "frozen" in app.negative.get("1.0", "end"))
    app.prompt.edit_undo()
    ok("⑤ : Ctrl+Z rend l'ancien", app.prompt.get("1.0", "end").strip() == "elle tourne la tête lentement, zoom avant")
    # ⑥
    s2v._load_image(IMG); s2v.to_end_var.set(False); s2v.duration_var.set(10.0)
    setp(s2v, "il chante, bouge la tête", "blurry")
    s2v._correct_prompt()
    d = app.correction_dialog
    ok("⑥ : fenêtre Wan (son → vidéo)", d.target == "s2v" and "son → vidéo" in d.title() and "10,0 s" in d.info.cget("text"))
    app.after(2500, s3)
def s3():
    d = app.correction_dialog
    ok("⑥ : négatif existant, rien proposé", not d.job.want_negative and not d.negative_box.winfo_ismapped())
    ok("⑥ : prompt corrigé reçu", d.after_text.get("1.0", "end").startswith("The man"))
    d._replace()
    ok("⑥ : prompt remplacé, négatif gardé", s2v.prompt.get("1.0", "end").startswith("The man") and s2v.negative.get("1.0", "end").strip() == "blurry")
    # jusqu'à la fin du son : pas de durée
    s2v.to_end_var.set(True)
    ok("⑥ : jusqu'à la fin → durée inconnue", s2v._correction_context()["seconds"] is None)
    # modèle sans vision connu : image non envoyée
    app.prompt_ia.ollama_vision = False
    setp(app, "il sourit"); app.cfg_var.set(1.0)
    app._correct_prompt()
    d = app.correction_dialog
    ok("⑤ : modèle sans vision → image non lue", "non lue" in d.info.cget("text") and d.job.image_path is None)
    ok("⑤ AIO CFG 1 : négatif vide mais non proposé, affiché", d.job.no_negative and not d.job.want_negative and "CFG 1 : sans négatif" in d.info.cget("text"))
    app.after(2000, s4)
def s4():
    app.correction_dialog._close(); app.prompt_ia.ollama_vision = None
    # génération ⑤ en cours : boutons grisés partout
    ev = threading.Event(); th = threading.Thread(target=ev.wait, daemon=True); th.start(); app.worker = th
    app.after(400, s5)
def s5():
    ok("génération ⑤ : boutons ✨ grisés (⑤ ⑥ ②)", all(str(w.correct_btn.cget("state")) == "disabled" for w in (app, s2v, app.t2i)))
    n = len(INFO); app._correct_prompt()
    ok("génération ⑤ : refus", len(INFO) == n + 1 and app.correction_dialog is None)
    app.worker = None
    # sans image de départ
    app.clear_i2v_input() if hasattr(app, "clear_i2v_input") else None
    app.after(400, s6)
def s6():
    ok("boutons réactivés", str(app.correct_btn.cget("state")) == "normal")
    app.image_path = None
    setp(app, "il marche")
    app._correct_prompt()
    d = app.correction_dialog
    ok("⑤ sans image : « aucune »", "Image de départ : aucune" in d.info.cget("text") and d._thumb is None)
    app.after(2000, end)
def end():
    app.correction_dialog._close()
    ok("aucune erreur affichée", not ERR)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
