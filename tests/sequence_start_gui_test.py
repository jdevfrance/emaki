"""⑦ Séquence : départ par une image ou par un prompt (image créée par Chroma avec les réglages de ②)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, tempfile, time, subprocess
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
T2I, WAN, ORDER = [], [], []
def fake_t2i(s, log, progress, status, cancel):
    T2I.append(s); ORDER.append("chroma")
    progress(0.5, "Chroma"); time.sleep(0.2)
    out = TMP / f"chroma_{len(T2I)}.png"
    img = Image.new("RGB", (s.width, s.height), (30 * len(T2I), 100, 150)); img.save(out)
    return img, str(out)
gui_app.generate_t2i = fake_t2i
SESSIONS = []
def fake_generate(s, log, progress, status, cancel, session=None):
    SESSIONS.append(session)
    WAN.append(s); ORDER.append("wan:" + Path(s.image).name)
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
idle = lambda: not (tab.worker and tab.worker.is_alive())
def wait(cond, then, timeout=40, t0=None):
    t0 = t0 or time.time()
    if cond() or time.time() - t0 > timeout: app.after(50, then)
    else: app.after(100, lambda: wait(cond, then, timeout, t0))

def s1():
    app.notebook.select(tab); tab.root_var.set(str(TMP / "seqs")); app.update()
    ok("mode image par défaut", tab.start_mode_var.get() == "image" and tab.start_image_box.winfo_ismapped()
       and not tab.start_prompt_box.winfo_ismapped())
    tab.start_mode_var.set("prompt"); tab._on_start_mode(); app.update()
    ok("mode prompt : champ du prompt affiché", tab.start_prompt_box.winfo_ismapped() and not tab.start_image_box.winfo_ismapped()
       and "créée par Chroma" in tab.image_label.cget("text"))
    tab.create_start_image()
    ok("sans prompt : message", INFO and "prompt" in INFO[-1] and not T2I)
    setp(tab.start_prompt, "A color photograph of a man standing on a beach at sunrise")
    ok("prompt gardé", tab.seq.start_prompt.startswith("A color photograph") and "pas encore créée" in tab.start_state.cget("text"))
    tab.start_format_var.set("Paysage 16:9 · 1344×768"); tab._on_start_format()
    app.t2i.generic_var.set(True)
    tab.create_start_image()
    ok("création lancée", tab.worker is not None and app.gpu_busy())
    wait(idle, s2)

def s2():
    s = T2I[-1]
    ok("Chroma : prompt, format, négatif générique, sans aperçu", s.prompt.startswith("A color photograph") and (s.width, s.height) == (1344, 768)
       and s.negative_prompt == app.t2i.generic_negative() and not s.preview and not s.influence)
    ok("réglages de ②", s.steps == int(app.t2i.steps_var.get()) and s.guidance_scale == float(app.t2i.cfg_var.get()))
    ok("depart.png créée", tab.seq.start_image and Image.open(tab.seq.start_image).size == (1344, 768)
       and tab.seq.start_image_prompt.startswith("A color photograph"))
    ok("état : image créée", "créée à partir de ce prompt" in tab.start_state.cget("text") and tab.image_label.cget("image") != "")
    ok("info image", "créée par Chroma" in tab.image_info.cget("text"))
    # prompt modifié, aucun plan fait : la génération recrée l'image d'abord
    setp(tab.start_prompt, "A color photograph of a man standing on a beach at dawn")
    ok("prompt modifié signalé", "Prompt modifié" in tab.start_state.cget("text"))
    setp(tab.prompt, "he walks to the sea"); tab.frames_var.set(tab._frames_label(33)); tab._on_frames()
    tab.add_plan(); setp(tab.prompt, "he sits down")
    T2I.clear(); ORDER.clear()
    tab._generate()
    wait(idle, s3)

def s3():
    ok("ordre : Chroma puis les plans", ORDER == ["chroma", "wan:depart.png", "wan:plan_01_raccord.png"], )
    ok("image recréée avec le nouveau prompt", T2I[0].prompt.endswith("at dawn") and tab.seq.start_image_prompt.endswith("at dawn"))
    ok("séquence assemblée", tab.seq.output == "sequence.mp4" and all(p.done for p in tab.seq.plans))
    ok("taille vidéo d'après l'image 16:9", WAN[0].width > WAN[0].height)
    # plans faits, prompt de départ modifié : question, puis tout est refait
    setp(tab.start_prompt, "A color photograph of a man standing on a beach at noon")
    ok("état : plans à refaire annoncés", "tous les plans seront à refaire" in tab.start_state.cget("text"))
    ASK.clear(); ORDER.clear()
    tab._generate()
    ok("question posée", ASK and "Recréer l'image de départ" in ASK[-1])
    wait(idle, s4)

def s4():
    ok("tout refait depuis la nouvelle image", ORDER == ["chroma", "wan:depart.png", "wan:plan_01_raccord.png"]
       and tab.seq.start_image_prompt.endswith("at noon"))
    # texte : ligne Départ
    out = tab.export_text(TMP / "plans.txt")
    text = Path(out).read_text(encoding="utf-8")
    ok("texte : ligne « Départ : »", "Départ : A color photograph of a man standing on a beach at noon" in text)
    folder = tab.seq.folder
    tab.new_sequence()
    ok("nouvelle séquence : mode image", tab.start_mode_var.get() == "image" and tab.start_prompt.get("1.0", "end").strip() == "")
    ok("texte rechargé", tab.import_text(TMP / "plans.txt"))
    ok("départ par prompt rechargé", tab.seq.start_mode == "prompt" and tab.start_mode_var.get() == "prompt"
       and tab.start_prompt.get("1.0", "end").strip().endswith("at noon") and len(tab.seq.plans) == 2)
    # rechargement de la séquence
    tab.open_sequence(Path(folder) / "sequence.json")
    ok("séquence rouverte : mode, prompt, format", tab.seq.start_mode == "prompt" and tab.start_prompt.get("1.0", "end").strip().endswith("at noon")
       and tab.start_format_var.get() == "Paysage 16:9 · 1344×768" and tab.seq.done_count() == 2)
    # repasser à une image choisie
    img = TMP / "photo.png"; Image.new("RGB", (640, 480), (1, 2, 3)).save(img)
    tab.start_mode_var.set("image"); tab._on_start_mode()
    ASK.clear(); tab.set_start_image(str(img))
    ok("image choisie : mode image, plans à refaire", tab.seq.start_mode == "image" and tab.seq.start_image_prompt == ""
       and tab.seq.done_count() == 0 and ASK)
    ok("prompt de départ gardé (pas utilisé)", tab.seq.start_prompt.endswith("at noon") and not tab.seq.start_prompt_changed())
    tab.start_mode_var.set("prompt"); tab._on_start_mode(); app.update()
    ok("retour au prompt : image à recréer signalée", "Prompt modifié" in tab.start_state.cget("text"))
    ok("pas d'erreur", not ERR)
    app._on_close()

app.after(1500, s1); app.mainloop()
bad = [n for n, c in R if not c]
print(f"{len(R) - len(bad)}/{len(R)}", "ERR", ERR[:2]); sys.exit(1 if bad else 0)
