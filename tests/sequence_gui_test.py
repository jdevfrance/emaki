"""Onglet ⑦ Séquence : plans, image de départ, génération chaînée (Wan simulé), Ollama au fil de l'eau et à la
demande, reprise, sauvegarde, préférences."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, threading, json, os, shutil, subprocess, tempfile, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import sequence, i2v
ERR, INFO, ASK, WARN = [], [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.showwarning = lambda *a, **k: WARN.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
for f in ("/tmp/fake_seq_seen.json", "/tmp/fake_unloaded.txt"):
    if os.path.exists(f): os.remove(f)
ROOTDIR = Path(tempfile.mkdtemp()) / "seqs"
IMG = "/tmp/seq_start.png"; Image.new("RGB", (640, 360), (200, 120, 60)).save(IMG)
CALLS = []
SESSIONS = []
def fake_generate(s, log, progress, status, cancel, session=None):
    SESSIONS.append(session)
    CALLS.append(s)
    status(type="stage", stage="load", state="active")
    progress(0.5, "Sampling"); time.sleep(0.3)
    if cancel is not None and cancel.is_set():
        raise gui_app.Cancelled()
    w, h = s.width, s.height
    src = Image.open(s.image).convert("RGB").resize((w, h))
    frames = [src] + [Image.new("RGB", (w, h), (len(CALLS) * 60 % 255, k * 3 % 255, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    raw = np.stack([np.asarray(f) for f in frames]).tobytes()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    s.output], input=raw, check=True)
    return frames, s.output
i2v.generate = fake_generate

app = gui_app.App(); tab = app.sequence_tab; R = []
gui_app.check_models = lambda *a, **k: ("aio", [])
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def setp(text):
    tab.prompt.delete("1.0", "end"); tab.prompt.insert("1.0", text); tab.update()
def wait(cond, then, timeout=30, t0=None):
    t0 = t0 or time.time()
    if cond() or time.time() - t0 > timeout:
        app.after(50, then)
    else:
        app.after(100, lambda: wait(cond, then, timeout, t0))
idle = lambda: not (tab.worker and tab.worker.is_alive())

def s1():
    names = [app.notebook.tab(t, "text") for t in app.notebook.tabs()]
    ok("onglet ⑦ après ⑥", names[-1] == "⑦  Séquence" and names[-2] == "⑥  Son → Vidéo")
    ok("roue dentée", any(c.cget("text") == "⚙" for c in app.nametowidget(tab.paned.panes()[0]).bottom.winfo_children()))
    app.notebook.select(tab)
    tab.root_var.set(str(ROOTDIR))
    ok("pas de dossier créé à l'ouverture", not ROOTDIR.exists() and tab.seq.folder == "")
    ok("un plan au départ", len(tab.tree.get_children()) == 1)
    ok("durées proposées", len(tab.frames_combo.cget("values")) == 4 and "5,1 s" in tab.frames_var.get())
    tab._generate()
    ok("sans image : avertissement", WARN and "image de départ" in WARN[-1])
    tab.name_var.set("Plage à l'aube")
    tab.set_start_image(IMG)
    ok("dossier créé avec l'image", tab.seq.folder and Path(tab.seq.folder).parent == ROOTDIR
       and Path(tab.seq.folder).name.startswith("Plage_a_l_aube_") and (Path(tab.seq.folder) / "depart.png").is_file())
    ok("vignette de départ", tab.image_label.cget("image") != "")
    setp("il marche vers la mer")
    ok("prompt du plan 1 gardé", tab.seq.plans[0].prompt == "il marche vers la mer")
    tab.frames_var.set(tab._frames_label(33)); tab._on_frames()
    tab.add_plan(); setp("il s'assoit sur le sable")
    tab.frames_var.set(tab._frames_label(33)); tab._on_frames()
    tab.auto_var.set(True); tab._on_auto()
    tab.add_plan(); setp("")
    tab.auto_var.set(False); tab._on_auto()
    ok("3 plans", len(tab.tree.get_children()) == 3 and tab.tree.set("1", "prompt").endswith("✨"))
    tab.thread.insert("1.0", "Un homme seul sur une plage au lever du soleil."); tab.update()
    ok("fil conducteur", tab.seq.thread.startswith("Un homme seul"))
    WARN.clear(); tab._generate()
    ok("prompt vide : refusé", WARN and "plan 3" in WARN[-1] and tab.current == 2)
    setp("il regarde l'horizon")
    tab.frames_var.set(tab._frames_label(33)); tab._on_frames()
    app.prompt_ia.model_var.set("huihui_ai/gemma-4-abliterated:12b-qat")
    tab._generate()
    ok("génération lancée", tab.worker is not None and tab.worker.is_alive())
    ok("GPU occupé pour les autres onglets", app.gpu_busy())
    ok("champs grisés", str(tab.prompt.cget("state")) == "disabled" and str(tab.new_btn.cget("state")) == "disabled")
    wait(idle, s2, 60)

def s2():
    seq = tab.seq
    ok("pas d'erreur", not ERR)
    ok("3 plans faits", all(p.done for p in seq.plans))
    ok("chaînage des images", [Path(c.image).name for c in CALLS] == ["depart.png", "plan_01_raccord.png", "plan_02_raccord.png"])
    ok("taille fixée d'après ⑤", CALLS[0].width == CALLS[2].width and CALLS[0].width % 16 == 0 and seq.width == CALLS[0].width)
    ok("réglages de ⑤", CALLS[0].steps == int(app.steps_var.get()) and CALLS[0].negative_prompt == "")
    ok("plan 2 amélioré par Ollama", CALLS[1].prompt.startswith("The man slowly sits down") and seq.plans[1].prompt == "il s'assoit sur le sable")
    ok("plans 1 et 3 : prompt tel quel", CALLS[0].prompt == "il marche vers la mer" and CALLS[2].prompt == "il regarde l'horizon")
    seen = [json.loads(l) for l in open("/tmp/fake_seq_seen.json")]
    ok("Ollama : image du plan, fil, plan précédent", len(seen) == 1 and seen[0]["images"] == 1
       and "Un homme seul" in seen[0]["text"] and "Shot 1: il marche vers la mer" in seen[0]["text"] and "shot 2 of 3" in seen[0]["text"])
    ok("Wan gardé en mémoire : même session pour les 3 plans", len(SESSIONS) == 3 and SESSIONS[0] is not None
       and all(x is SESSIONS[0] for x in SESSIONS))
    ok("session rendue à la fin", SESSIONS[0].key is None and not SESSIONS[0].loaded)
    ok("Ollama déchargé avant Wan", "huihui_ai/gemma-4-abliterated:12b-qat" in open("/tmp/fake_unloaded.txt").read())
    out = Path(seq.folder) / "sequence.mp4"
    ok("sequence.mp4 assemblée", out.is_file() and seq.output == "sequence.mp4")
    ok("séquence affichée", len(tab.player.frames) == 33 * 3 - 2 and "Séquence" in tab.video_name.cget("text"))
    ok("raccords : départ + 3 fins", len(tab.strip.winfo_children()) == 4)
    ok("couleurs recalées par défaut", tab.color_fix_var.get() == "Recalées sur le départ" and seq.plans[0].link_frame == "plan_01_raccord.png"
       and (Path(seq.folder) / "plan_02_raccord.png").is_file())
    ok("journal : recalage", "recalées sur l'image de départ" in tab.panel.log.get("1.0", "end") if hasattr(tab.panel, "log") else True)
    tab.color_fix_var.set("Telles quelles"); tab._on_color_fix()
    ok("réglage changé : enregistré dans la séquence", seq.color_fix == 0.0)
    tab.color_fix_var.set("Recalées sur le départ"); tab._on_color_fix()
    ok("bouton : assembler à nouveau", tab.generate_btn.cget("text") == "Assembler à nouveau")
    ok("état des plans", all(tab.tree.set(str(i), "state") == "✓ fait" for i in range(3)))
    ok("champs rendus", str(tab.prompt.cget("state")) == "normal")
    tab.select_plan(1)
    ok("plan 2 : prompt envoyé affiché", "amélioré par Ollama" in tab.used_label.cget("text"))
    ok("plan 2 : sa vidéo à l'écran", "Plan 2" in tab.video_name.cget("text"))
    # modification du plan 2 → plans 2 et 3 à refaire
    setp("il s'assoit lentement sur le sable")
    ok("plans 2-3 à refaire", [p.status for p in seq.plans] == ["done", "todo", "todo"] and seq.output == "")
    ok("bouton : reprendre au plan 2", tab.generate_btn.cget("text") == "Reprendre au plan 2")
    data = json.loads((Path(seq.folder) / "sequence.json").read_text()) if not tab.save() else None
    data = json.loads((Path(seq.folder) / "sequence.json").read_text())
    ok("sequence.json à jour", data["plans"][1]["status"] == "todo" and data["thread"].startswith("Un homme"))
    # amélioration à la demande
    tab.improve_now()
    d = app.correction_dialog
    ok("fenêtre ✨ séquence", d.target == "sequence" and "séquence" in d.title() and d._thumb is not None)
    wait(lambda: not (d.worker and d.worker.is_alive()), s3, 20)

def s3():
    d = app.correction_dialog
    ok("proposition reçue", d.after_text.get("1.0", "end").startswith("The man slowly sits down"))
    ok("pas de négatif proposé", not d.negative_box.winfo_ismapped())
    ok("consigne sequence.json", "par défaut" in d.info.cget("text"))
    d._replace(); tab.update()
    ok("prompt du plan remplacé", tab.seq.plans[1].prompt.startswith("The man slowly sits down"))
    tab.prompt.edit_undo(); tab.update()
    ok("Ctrl+Z rend l'ancien", tab.seq.plans[1].prompt == "il s'assoit lentement sur le sable")
    # un seul plan
    CALLS.clear()
    tab.select_plan(2)
    ok("plan 3 : bouton grisé (plan 2 à refaire)", str(tab.plan_btn.cget("state")) == "disabled")
    tab.select_plan(1)
    tab.seq.plans[1].auto_improve = False
    tab.generate_plan()
    wait(idle, s4, 30)

def s4():
    seq = tab.seq
    ok("un seul plan : pas de session", SESSIONS[-1] is None)
    ok("plan 2 seul refait", len(CALLS) == 1 and Path(CALLS[0].image).name == "plan_01_raccord.png" and seq.plans[1].done)
    ok("plan 3 encore à faire", not seq.plans[2].done and not seq.output)
    # annulation
    CALLS.clear()
    tab._generate()
    app.after(100, tab._request_cancel)
    # fin du fil ET message de fin traité (sous charge, le statut « Annulé » arrive au tour de _poll suivant)
    wait(lambda: idle() and "Annulation demandée" not in tab.panel.status.cget("text"), s5, 30)

def s5():
    seq = tab.seq
    ok("annulé : plan 3 à faire", not seq.plans[2].done and "Annulé" in tab.panel.status.cget("text"))
    ok("pas d'erreur après annulation", not ERR)
    # sauvegarde + réouverture
    app._save_state()
    state = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("état sauvé", state["sequence"]["folder"] == seq.folder and state["sequence"]["root"] == str(ROOTDIR))
    folder = seq.folder
    tab.new_sequence()
    ok("nouvelle séquence vide", tab.seq.folder == "" and len(tab.seq.plans) == 1 and tab.prompt.get("1.0", "end").strip() == "")
    tab.open_sequence(Path(folder) / "sequence.json")
    ok("séquence rouverte", tab.seq.folder == folder and len(tab.seq.plans) == 3 and tab.seq.plans[0].done
       and tab.thread.get("1.0", "end").startswith("Un homme"))
    ok("nom rouvert", tab.name_var.get() == "Plage à l'aube")
    tab.set_state({"folder": folder, "root": str(ROOTDIR), "current": 1})
    ok("set_state", tab.current == 1 and tab.seq.plans[1].done)
    ok("option gardée dans l'état", state["sequence"]["keep_wan"] is True)
    tab.keep_wan_var.set(False); SESSIONS.clear()
    # supprimer / déplacer
    tab.select_plan(0); tab.move_plan(1)
    ok("plans échangés → tous à refaire", [p.status for p in tab.seq.plans] == ["todo"] * 3 and tab.current == 1)
    tab.delete_plan()
    ok("plan supprimé", len(tab.seq.plans) == 2)
    # préférences
    app.open_preferences("sequence")
    w = app.prefs_window if hasattr(app, "prefs_window") else None
    ok("page ⑦ des préférences", any("Séquence" in str(v) for v in [p["title"] for p in app._pref_pages()]))
    # Ollama absent : génération au fil de l'eau quand même
    app.after(300, s6)

def s6():
    for win in app.winfo_children():
        if isinstance(win, gui_app.tk.Toplevel):
            win.destroy()
    os.environ["OLLAMA_HOST"] = "127.0.0.1:59998"
    gui_app.prompt_ia.HOST = "http://127.0.0.1:59998" if hasattr(gui_app.prompt_ia, "HOST") else None
    CALLS.clear()
    tab.seq.plans[0].auto_improve = True
    tab.app.prompt_ia.model_var.set("absent:latest")
    tab._generate()
    wait(idle, s7, 60)

def s7():
    ok("option décochée : pas de session", SESSIONS and all(x is None for x in SESSIONS))
    ok("modèle absent : plan généré quand même", tab.seq.plans[0].done and CALLS and CALLS[0].prompt == tab.seq.plans[0].prompt)
    ok("pas de plantage", not ERR)
    app._on_close()

app.after(2000, s1)
app.mainloop()
bad = [n for n, c in R if not c]
for n, c in R:
    print(("OK   " if c else "ÉCHEC"), n)
print(f"{len(R) - len(bad)}/{len(R)}"); print("ERR", ERR[:3])
sys.exit(1 if bad else 0)
