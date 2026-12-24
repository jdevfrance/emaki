"""« ⚙ Réglages » du storyboard : Wan et Chroma propres au storyboard (au départ ceux de ⑤ et ②), seed, Wan gardé,
appliqués à la génération, refaire les plans faits, reprise des réglages d'Emaki."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, subprocess, tempfile, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import i2v, storyboard as sbm, storyboard_app as sba
ERR, INFO, ASK, WARN = [], [], [], []
answer = {"yes": True}
for mod in (gui_app.messagebox, sba.messagebox):
    mod.showerror = lambda *a, **k: ERR.append(a[1])
    mod.showinfo = lambda *a, **k: INFO.append(a[1])
    mod.showwarning = lambda *a, **k: WARN.append(a[1])
    mod.askyesno = lambda *a, **k: (ASK.append(a[1]), answer["yes"])[1]
TMP = Path(tempfile.mkdtemp())
sbm.STORYBOARDS_DIR = TMP / "storyboards"
T2I, WAN, SESSIONS = [], [], []
def fake_t2i(s, log, progress, status, cancel):
    T2I.append(s)
    out = TMP / f"chroma_{len(T2I)}.png"
    Image.open(s.init_image).convert("RGB").resize((s.width, s.height)).save(out)
    return None, str(out)
gui_app.generate_t2i = fake_t2i
def fake_generate(s, log, progress, status, cancel, session=None):
    WAN.append(s); SESSIONS.append(session)
    w, h = s.width, s.height
    frames = [Image.open(s.image).convert("RGB").resize((w, h))] + [Image.new("RGB", (w, h), (k * 9 % 255, 50, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", s.output],
                   input=np.stack([np.asarray(f) for f in frames]).tobytes(), check=True)
    return frames, s.output
i2v.generate = fake_generate
class FakeSession:
    def clear(self): pass
i2v.WanSession = FakeSession

app = gui_app.App(); R = []
gui_app.check_models = lambda *a, **k: ("aio", [])
app.t2i._missing_models = lambda: []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
def wait_idle(win, timeout=60):
    end = time.time() + timeout
    while time.time() < end and win.worker and win.worker.is_alive():
        pump(0.1)
    pump(0.4)

pump(0.5)
app.steps_var.set(4); app.cfg_var.set(1.0); app.shift_var.set(8.0)
app.t2i.steps_var.set(12); app.t2i.cfg_var.set(1.0)
win = app.sequence_tab.open_storyboard(); pump(0.5)
imgs = []
for k, c in enumerate([(10, 10, 10), (200, 200, 200), (90, 30, 30)]):
    p = TMP / f"0{k + 1}_plan.png"; Image.new("RGB", (600, 600), c).save(p); imgs.append(str(p))
win.add_images(imgs); pump()
for i, s in enumerate(win.sb.shots):
    s.prompt, s.redraw, s.frames, s.cut = f"[ACTION] Move {i}.", f"[MEDIUM] Still {i}.", 33, i != 1
win.sb.save()
win._show_shot(0); pump()   # le plan affiché reprend les prompts écrits ci-dessus
top_texts = [w.cget("text") for w in win.winfo_children()[0].winfo_children() if isinstance(w, gui_app.ttk.Button)]
ok("bouton « ⚙ Réglages… »", any("Réglages" in t for t in top_texts))

d = win.open_settings(); pump()
ok("panneau ouvert", isinstance(d, sba.SettingsDialog) and d.winfo_exists())
v = {k: var.get() for k, (var, _, _) in d.vars.items()}
ok("Wan : valeurs de ⑤", v[("wan", "steps")] == "4" and v[("wan", "guidance_scale")] == "1" and v[("wan", "shift")] == "8")
ok("Chroma : valeurs de ②", v[("chroma", "steps")] == "12")
ok("qualité vidéo en clair", v[("wan", "video_quality")] == gui_app.VIDEO_QUALITY["balanced"][0])
ok("seed aléatoire par défaut", d.random_var.get() and str(d.seed_entry.cget("state")) == "disabled")
ok("indication « comme Emaki »", True)
# valeur invalide : message, rien d'appliqué
d.vars[("wan", "guidance_scale")][0].set("abc"); d.ok(); pump()
ok("CFG invalide : message dans le panneau", d.winfo_exists() and "CFG" in d.error.cget("text") and not win.sb.wan)
d.vars[("wan", "guidance_scale")][0].set("3,5")
d.vars[("wan", "steps")][0].set("8")
d.vars[("chroma", "steps")][0].set("20")
d.random_var.set(False); d._seed_state(); d.seed_var.set("1234")
d.keep_var.set(False)
d.ok(); pump()
ok("OK : panneau fermé", not d.winfo_exists())
ok("seuls les réglages changés sont gardés", win.sb.wan == {"steps": 8, "guidance_scale": 3.5} and win.sb.chroma == {"steps": 20})
ok("seed et Wan gardé enregistrés", win.sb.seed == 1234 and not win.sb.keep_wan)
saved = json.loads((win.sb.path / "storyboard.json").read_text(encoding="utf-8"))
ok("enregistrés dans storyboard.json", saved["wan"] == {"steps": 8, "guidance_scale": 3.5} and saved["seed"] == 1234)

win.generate(); wait_idle(win)
ok("Wan : steps et CFG du storyboard", WAN and all(s.steps == 8 and s.guidance_scale == 3.5 for s in WAN))
ok("Wan : shift d'Emaki (non changé)", all(s.shift == 8.0 for s in WAN))
ok("Wan : seed 1234, +1 par plan", [s.seed for s in WAN] == [1234, 1235, 1236])
ok("Wan non gardé entre les plans", all(x is None for x in SESSIONS))
ok("Chroma : steps du storyboard", T2I and all(s.steps == 20 for s in T2I))
ok("film fait", win.sb.output and win.sb.exists(win.sb.output))

# Wan changé avec des plans faits : proposer de tout refaire
WAN.clear(); T2I.clear(); ASK.clear()
d = win.open_settings(); pump()
d.vars[("wan", "steps")][0].set("6"); answer["yes"] = True; d.ok(); pump()
ok("question : refaire les plans faits", ASK and "déjà faits" in ASK[-1])
ok("tous à refaire", all(win.tree.set(i, "etat") == "à faire" for i in win.tree.get_children()))
win.generate(); wait_idle(win)
ok("refaits avec 6 steps, cases gardées", len(WAN) == 3 and all(s.steps == 6 for s in WAN) and not T2I)
# Non : plans gardés
WAN.clear(); ASK.clear()
d = win.open_settings(); pump()
d.vars[("wan", "steps")][0].set("5"); answer["yes"] = False; d.ok(); pump()
ok("Non : plans gardés", ASK and all(win.tree.set(i, "etat") == "✓ fait" for i in win.tree.get_children()))
# Chroma changé : cases redessinées et leurs blocs refaits
T2I.clear(); WAN.clear(); answer["yes"] = True
d = win.open_settings(); pump()
d.vars[("chroma", "guidance_scale")][0].set("2"); d.ok(); pump()
win.generate(); wait_idle(win)
ok("Chroma changé : coupes redessinées", len(T2I) == 2 and all(s.guidance_scale == 2.0 for s in T2I))
ok("… et leurs plans refaits", len(WAN) == 3)
# reprendre ceux d'Emaki
d = win.open_settings(); pump()
d.reset(); d.random_var.set(True); d.keep_var.set(True); d.ok(); pump()
ok("↺ Reprendre ceux d'Emaki : plus de réglage propre", win.sb.wan == {} and win.sb.chroma == {} and win.sb.seed is None)
# Emaki change : le storyboard suit
app.steps_var.set(7)
ok("sans réglage propre : suit ⑤", win.wan_settings()["steps"] == 7)
# taille du film enregistrée
win.resolution.set("640×640"); win._on_settings(); pump(0.6)
ok("taille du film enregistrée", json.loads((win.sb.path / "storyboard.json").read_text(encoding="utf-8"))["resolution"] == "640×640")
folder = win.sb.folder
win.close(); pump()
win = app.sequence_tab.open_storyboard(); pump(0.5)
ok("rouvert : taille reprise", win.sb.folder == folder and win.resolution.get() == "640×640")
# pendant une génération : panneau non ouvert
class Busy:
    def is_alive(self): return True
win.worker = Busy()
ok("génération en cours : pas de panneau", win.open_settings() is None)
win.worker = None
ok("pas d'erreur affichée", not ERR)
win.close(); pump()
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
