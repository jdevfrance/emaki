import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, threading, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, PngImagePlugin
ERR, INFO = [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: True
os.makedirs("/tmp/imp", exist_ok=True)
def png(path, **fields):
    meta = PngImagePlugin.PngInfo()
    for k, v in fields.items(): meta.add_text(k, str(v))
    Image.new("RGB", (512, 512), (120, 100, 90)).save(path, pnginfo=meta)
png("/tmp/imp/a.png", prompt="A black and white full body photograph of a man standing.", negative_prompt="blurry", seed=12345, cfg=3.8)
png("/tmp/imp/b.png", prompt="Second prompt.", negative_prompt="blurry", seed=777, cfg=3.8)
png("/tmp/imp/flash.png", prompt="A photo, no blur.", seed=9, cfg=1.0)
png("/tmp/imp/prive.png", seed=5, cfg=3.8)
app = gui_app.App(); t2i = app.t2i; R = []
def ok(n, c): R.append((n, bool(c)))
def s1():
    ok("② : bouton « Améliorer d'après l'image »", t2i.improve_btn is not None and "Améliorer" in t2i.improve_btn.cget("text"))
    ok("④ : bouton aussi", app.i2i.improve_btn is not None)
    ok("sans image : bouton grisé", str(t2i.improve_btn.cget("state")) == "disabled")
    t2i._open_improve()
    ok("sans image : message, pas de fenêtre", INFO and "Pas encore d'image" in INFO[-1] and getattr(app, "improve_dialog", None) is None)
    t2i.prompt.delete("1.0", "end"); t2i.prompt.insert("1.0", "prompt retouché depuis")
    t2i._show_image("/tmp/imp/a.png")
    app.after(300, s2)
def s2():
    ok("avec une image : bouton actif", str(t2i.improve_btn.cget("state")) == "normal")
    t2i.improve_btn.invoke()
    d = app.improve_dialog
    ok("fenêtre : prompt lu dans le PNG (pas celui du champ)", d.before.get("1.0", "end").strip() == "A black and white full body photograph of a man standing." and "lu dans le PNG" in d.source_label.cget("text"))
    ok("fenêtre : seed et CFG affichés", "seed 12345" in d.caption.cget("text") and "CFG 3,8" in d.caption.cget("text"))
    t2i._open_improve()
    ok("une seule fenêtre", app.improve_dialog is d)
    d.remark.insert("1.0", "les pieds sont coupés")
    d.analyze_btn.invoke()
    ok("analyse : GPU occupé, boutons ② grisés", app.gpu_busy())
    app.after(2500, s3)
def s3():
    d = app.improve_dialog
    seen = json.load(open("/tmp/fake_improve_seen.json"))
    ok("envoyé : image jointe, remarque, négatif actuel", seen["images"] == 1 and "les pieds sont coupés" in seen["text"] and "<current_negative>\nblurry" in seen["text"])
    ok("envoyé : règles d'ordre et plusieurs personnes", "Reorder the details" in seen["text"] and "several people" in seen["text"])
    ok("prompt amélioré affiché", d.after_text.get("1.0", "end").startswith("A black and white full body photograph") and "ISSUES" not in d.after_text.get("1.0", "end"))
    ok("différences surlignées", d.after_text.tag_ranges("added"))
    ok("écarts constatés (orange)", "les pieds sont coupés alors que" in d.issues.cget("text"))
    ok("conseils", "CFG à 4,5" in d.advice.cget("text"))
    ok("négatif amélioré (CFG 3,8), négatif actuel rappelé", d.negative_box.winfo_ismapped() and "cropped feet" in d.negative.get("1.0", "end") and "actuel : blurry" in d.negative_label.cget("text"))
    ok("boutons Remplacer actifs", str(d.generate_btn.cget("state")) == "normal")
    # Remplacer et générer : génération simulée, nouvelle image
    def fake_generate():
        ev = threading.Event(); th = threading.Thread(target=lambda: time.sleep(0.6), daemon=True); th.start()
        t2i.worker = th
        app.after(900, lambda: t2i._show_image("/tmp/imp/b.png"))
    t2i._generate = fake_generate
    d.generate_btn.invoke()
    ok("remplacé : prompt de ②", t2i.prompt.get("1.0", "end").startswith("A black and white full body photograph of a man in his early thirties"))
    ok("remplacé : négatif de ②", "cropped feet" in t2i.negative.get("1.0", "end"))
    ok("même seed : Aléatoire décoché, seed 12345", t2i.random_seed.get() is False and t2i.seed_var.get() == "12345")
    ok("attente de la nouvelle image", d.waiting and "Génération en cours" in d.status.cget("text"))
    t2i.prompt.edit_undo()
    ok("Ctrl+Z dans ② : ancien prompt", t2i.prompt.get("1.0", "end").strip() == "prompt retouché depuis")
    app.after(1800, s4)
def s4():
    d = app.improve_dialog
    ok("nouvelle image chargée dans la fenêtre", d.image_path == "/tmp/imp/b.png" and not d.waiting and d.before.get("1.0", "end").strip() == "Second prompt.")
    ok("résultats précédents effacés", not d.after_text.get("1.0", "end").strip() and not d.issues.cget("text"))
    # génération annulée : pas de nouvelle image
    def gen_cancel():
        th = threading.Thread(target=lambda: time.sleep(0.3), daemon=True); th.start(); t2i.worker = th
    t2i._generate = gen_cancel
    d.after_text.insert("1.0", "x"); d.replace_btn.configure(state="normal"); d.generate_btn.configure(state="normal")
    d._replace(generate=True)
    app.after(3200, s4b)
def s4b():
    d = app.improve_dialog
    ok("génération sans nouvelle image : attente levée, signalée", not d.waiting and "Pas de nouvelle image" in d.status.cget("text"))
    d._load_image("/tmp/imp/flash.png")
    d.analyze_btn.invoke()
    ok("CFG 1 : sans négatif, signalé", d.job.no_negative and not d.job.want_negative and "CFG 1" in d.info.cget("text"))
    app.after(2200, s5)
def s5():
    d = app.improve_dialog
    ok("CFG 1 : pas de négatif proposé", not d.negative_box.winfo_ismapped())
    t2i.prompt.delete("1.0", "end"); t2i.prompt.insert("1.0", "prompt du champ")
    d._load_image("/tmp/imp/prive.png")
    ok("PNG sans prompt : prompt du champ, signalé", d.before.get("1.0", "end").strip() == "prompt du champ" and "le PNG ne contient pas" in d.source_label.cget("text"))
    app.prompt_ia.ollama_vision = False
    n = len(INFO); d.start()
    ok("modèle sans vision : message, pas d'analyse", len(INFO) == n + 1 and "ne lit pas les images" in INFO[-1] and d.worker is None or not d.worker.is_alive())
    app.prompt_ia.ollama_vision = None
    open("/tmp/fake_delay.txt", "w").write("20")
    d.start()
    app.after(800, s6)
def s6():
    d = app.improve_dialog
    t = time.time(); d._close()
    ok("fermer pendant l'analyse : fenêtre fermée, GPU libre", app.improve_dialog is None and not d.winfo_exists())
    app.after(400, s7)
def s7():
    os.remove("/tmp/fake_delay.txt")
    ok("GPU libre après fermeture", not app.gpu_busy())
    ok("aucune erreur", not ERR)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
