"""⑦ Séquence : barre d'étapes, « Étape suivante », aide au premier usage de « Créer avec Ollama »."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, tempfile, time, subprocess
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import sequence, i2v
ERR, WARN, ASK, INFO = [], [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showwarning = lambda *a, **k: WARN.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
TMP = Path(tempfile.mkdtemp())
def fake_t2i(s, log, progress, status, cancel):
    out = TMP / "chroma.png"; img = Image.new("RGB", (s.width, s.height), (20, 90, 160)); img.save(out); return img, str(out)
gui_app.generate_t2i = fake_t2i
def fake_generate(s, log, progress, status, cancel, session=None):
    w, h = s.width, s.height
    frames = [Image.open(s.image).convert("RGB").resize((w, h))] + [Image.new("RGB", (w, h), (k * 9 % 255, 50, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", s.output],
                   input=np.stack([np.asarray(f) for f in frames]).tobytes(), check=True)
    return frames, s.output
i2v.generate = fake_generate
app = gui_app.App(); tab = app.sequence_tab; R = []
gui_app.check_models = lambda *a, **k: ("aio", [])
app.t2i._missing_models = lambda: []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def setp(w, t): w.delete("1.0", "end"); w.insert("1.0", t); tab.update()
dlg = lambda: getattr(app, "sequence_dialog", None)
styles = lambda: {k: str(b.cget("style")) for k, b in tab.step_buttons.items()}
nxt = lambda: tab.next_btn.cget("text")
def wait(cond, then, timeout=30, t0=None):
    t0 = t0 or time.time()
    if cond() or time.time() - t0 > timeout: app.after(150, then)
    else: app.after(100, lambda: wait(cond, then, timeout, t0))
idle_tab = lambda: not (tab.worker and tab.worker.is_alive())

def s1():
    app.notebook.select(tab); tab.root_var.set(str(TMP / "seqs")); app.prompt_ia.model_var.set("huihui_ai/gemma-4-abliterated:12b-qat")
    app.prompt_ia.think_var.set(False); app.update()
    ok("barre d'étapes affichée", tab.next_btn.winfo_ismapped() and all(b.winfo_ismapped() for b in tab.step_buttons.values()))
    ok("début : Décrire en cours", styles() == {"describe": "StepCurrent.TButton", "image": "Step.TButton", "adapt": "Step.TButton",
       "generate": "Step.TButton", "review": "Step.TButton"} and nxt() == "Étape suivante : Créer avec Ollama  →")
    tab.show_step("adapt")
    ok("clic sur une étape : bouton qui clignote", str(tab.adapt_btn.cget("style")) == "Flash.TButton")
    tab.next_step(); app.update()
    d = dlg()
    ok("étape suivante : fenêtre Créer", d is not None and d.mode == "create")
    ok("aide : exemple grisé, proposition vide expliquée", d.placeholder.winfo_ismapped() and "Pour commencer" in d.empty.cget("text"))
    d.use_example(0); app.update()
    ok("exemple chargé", d.source.get("1.0", "end").startswith("Un homme marche lentement vers la mer") and not d.placeholder.winfo_ismapped()
       and d.length_var.get() == "15 s" and d.camera.get("1.0", "end").startswith("plan moyen") and "Exemple « Plage" in d.status.cget("text"))
    ok("menu Exemples : 4 modèles", d.examples_menu.index("end") == 3)
    d.source.edit_undo(); d._update_placeholder(); app.update()
    ok("Ctrl+Z : texte d'avant, exemple grisé revenu", not d.source.get("1.0", "end").strip() and d.placeholder.winfo_ismapped())
    d._close(force=True)
    # plans écrits à la main, un vide
    setp(tab.prompt, "il marche"); tab.add_plan(); app.update()
    ok("plan vide : écrire le plan 2", nxt() == "Étape suivante : Écrire le plan 2  →")
    tab.next_step(); app.update()
    ok("le plan 2 est sélectionné", tab.current == 1)
    setp(tab.prompt, "il s'assoit")
    ok("Décrire fait, image en cours", styles()["describe"] == "StepDone.TButton" and tab.step_buttons["describe"].cget("text").startswith("✓")
       and styles()["image"] == "StepCurrent.TButton" and nxt() == "Étape suivante : Choisir l'image de départ  →")
    tab.start_mode_var.set("prompt"); tab._on_start_mode(); tab._update_buttons()
    ok("départ par prompt vide : l'écrire", nxt() == "Étape suivante : Écrire le prompt de départ  →")
    setp(tab.start_prompt, "A color photograph of a man on a beach"); tab._update_buttons()
    ok("prompt écrit : créer l'image", nxt() == "Étape suivante : Créer l'image de départ  →")
    tab.next_step()
    ok("pendant la création : bouton grisé", str(tab.next_btn.cget("state")) == "disabled" or not idle_tab())
    wait(idle_tab, s2)

def s2():
    tab._update_buttons()
    ok("image faite, adapter en cours", tab.seq.start_image is not None and styles()["image"] == "StepDone.TButton"
       and styles()["adapt"] == "StepCurrent.TButton" and nxt() == "Étape suivante : Adapter les plans à l'image  →")
    tab.next_step(); app.update()
    d = dlg()
    ok("adapter : fenêtre lancée", d is not None and d.mode == "adapt" and "Ollama relit" in d.empty.cget("text"))
    wait(lambda: d.worker is None and str(d.start_btn.cget("state")) == "normal", s3)

def s3():
    d = dlg(); d._apply(); app.update(); tab._update_buttons()
    ok("adapté : générer en cours", tab.seq.adapted_image == sequence.file_signature(tab.seq.start_image)
       and styles()["adapt"] == "StepDone.TButton" and nxt() == "Étape suivante : Générer la séquence  →")
    tab.next_step()
    wait(idle_tab, s4, 60)

def s4():
    tab._update_buttons()
    ok("généré : vérifier en cours (aperçu auto ne compte pas)", tab.seq.output and styles()["generate"] == "StepDone.TButton"
       and styles()["review"] == "StepCurrent.TButton" and nxt() == "Étape suivante : Voir la séquence  →")
    tab.next_step(); app.update()
    ok("tout fait", all(v == "StepDone.TButton" for v in styles().values()) and nxt() == "✓ Séquence terminée : la revoir  →")
    tab.save(); data = json.loads((tab.seq.path / "sequence.json").read_text(encoding="utf-8"))
    ok("étapes enregistrées", data["adapted_image"] and data["reviewed"])
    tab.add_plan(); setp(tab.prompt, "il regarde l'horizon"); tab._update_buttons()
    ok("plan ajouté : reprendre au plan 4", styles()["generate"] == "StepCurrent.TButton" and nxt() == "Étape suivante : Reprendre au plan 4  →")
    tab.seq.adapted_image = ""; tab._update_buttons()
    ok("adapter passée", styles()["adapt"] == "Step.TButton" and "(passée)" in tab.step_buttons["adapt"].cget("text"))
    ok("pas d'erreur", not ERR)
    app._on_close()

app.after(1500, s1); app.mainloop()
bad = [n for n, c in R if not c]
print(f"{len(R) - len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
