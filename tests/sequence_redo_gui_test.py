"""⑦ Séquence : « ↻ Refaire » sous un raccord de la bande (le plan qui y finit et les suivants, autres seeds)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, tempfile, time, subprocess
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import sequence, i2v
ERR, ASK = [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
ANSWER = [True]
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), ANSWER[0])[1]
TMP = Path(tempfile.mkdtemp())
IMG = TMP / "start.png"; Image.new("RGB", (640, 360), (200, 120, 60)).save(IMG)
CALLS = []
def fake_generate(s, log, progress, status, cancel, session=None):
    CALLS.append(s); w, h = s.width, s.height
    frames = [Image.open(s.image).convert("RGB").resize((w, h))] + [Image.new("RGB", (w, h), (k * 9 % 255, 50, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", s.output],
                   input=np.stack([np.asarray(f) for f in frames]).tobytes(), check=True)
    return frames, s.output
i2v.generate = fake_generate
app = gui_app.App(); tab = app.sequence_tab; R = []
gui_app.check_models = lambda *a, **k: ("aio", [])
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def setp(t): tab.prompt.delete("1.0", "end"); tab.prompt.insert("1.0", t); tab.update()
idle = lambda: not (tab.worker and tab.worker.is_alive())
def wait(cond, then, timeout=60, t0=None):
    t0 = t0 or time.time()
    if cond() or time.time() - t0 > timeout: app.after(150, then)
    else: app.after(100, lambda: wait(cond, then, timeout, t0))
def redo_buttons():
    return [w for box in tab.strip.winfo_children() for w in box.winfo_children()
            if isinstance(w, gui_app.ttk.Button) and w.cget("text").startswith("↻")]

def s1():
    app.notebook.select(tab); tab.root_var.set(str(TMP / "seqs"))
    tab.set_start_image(str(IMG))
    for i, t in enumerate(["il marche", "il s'arrête", "il s'assoit"]):
        if i: tab.add_plan()
        setp(t); tab.frames_var.set(tab._frames_label(33)); tab._on_frames()
    tab.seed_var.set("100"); tab._on_seed()
    ok("avant génération : pas de bouton Refaire", not redo_buttons())
    tab._generate(); wait(idle, s2)

def s2():
    seq = tab.seq
    ok("3 plans faits", all(p.done for p in seq.plans) and [c.seed for c in CALLS] == [100, 101, 102])
    buttons = redo_buttons()
    ok("un « ↻ Refaire » sous chaque raccord", len(buttons) == 3 and all(str(b.cget("state")) == "normal" for b in buttons))
    ANSWER[0] = False; CALLS.clear(); buttons[1].invoke(); app.update()
    ok("Non : rien ne change", not CALLS and all(p.done for p in seq.plans) and "plan 2 et le suivant" in ASK[-1] and "Le plan 1 est gardé" in ASK[-1])
    ANSWER[0] = True; redo_buttons()[1].invoke(); app.update()
    ok("Oui : reprise lancée au plan 2", tab.worker is not None and tab.current == 1 and [p.status for p in seq.plans][0] == "done")
    ok("pendant la reprise : boutons grisés", all(str(b.cget("state")) == "disabled" for b in redo_buttons()))
    wait(idle, s3)

def s3():
    seq = tab.seq
    ok("plans 2 et 3 refaits seulement, depuis la fin du plan 1", len(CALLS) == 2 and Path(CALLS[0].image).name == "plan_01_raccord.png")
    ok("autres seeds", [c.seed for c in CALLS] == [100 + 1000003 + 1, 100 + 1000003 + 2] and seq.plans[0].seed == 100)
    ok("séquence réassemblée", seq.output == "sequence.mp4" and all(p.done for p in seq.plans))
    CALLS.clear(); redo_buttons()[2].invoke(); app.update()
    ok("dernier raccord : le plan 3 seul", "Refaire le plan 3, avec" in ASK[-1] and "Les plans 1 à 2 sont gardés" in ASK[-1])
    wait(idle, s4)

def s4():
    ok("plan 3 refait seul", len(CALLS) == 1 and Path(CALLS[0].image).name == "plan_02_raccord.png")
    ok("pas d'erreur", not ERR)
    app._on_close()

app.after(1500, s1); app.mainloop()
bad = [n for n, c in R if not c]
print(f"{len(R) - len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
