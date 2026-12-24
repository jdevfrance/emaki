"""Moteur des séquences (sequence.py) : chaînage, sauvegarde, reprise, invalidation, assemblage ffmpeg."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, tempfile, threading, json, subprocess
from dataclasses import dataclass
from pathlib import Path
sys.path.insert(0, _EMAKI)
import sequence as sq
from PIL import Image

ok = fail = 0
def check(cond, msg):
    global ok, fail
    if cond: ok += 1
    else:
        fail += 1; print("ÉCHEC :", msg)

@dataclass
class FakeSettings:
    image: str
    prompt: str
    negative_prompt: str = "x"
    width: int = 64
    height: int = 48
    area: int = 64 * 48
    num_frames: int = 81
    seed: int = None
    fps: int = 16
    output: str = None
    output_dir: str = None
    video_quality: str = "balanced"

calls = []
def fake_generate(s, log, progress, status, cancel):
    calls.append(s)
    progress(0.5, "Sampling")
    src = Image.open(s.image).convert("RGB").resize((s.width, s.height))
    colors = [(int(255 * k / (s.num_frames - 1)), 40 * len(calls) % 255, 100) for k in range(s.num_frames)]
    frames = [src] + [Image.new("RGB", (s.width, s.height), c) for c in colors[1:]]
    import imageio_ffmpeg, numpy as np
    raw = np.stack([np.asarray(f) for f in frames]).tobytes()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{s.width}x{s.height}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", s.output], input=raw, check=True)
    return frames, s.output

def count_frames(path):
    import imageio_ffmpeg
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path), "-map", "0:v", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    import re
    return int(re.findall(r"frame=\s*(\d+)", out)[-1])

root = Path(tempfile.mkdtemp())
check(sq.slug("Plage à l'aube !") == "Plage_a_l_aube", sq.slug("Plage à l'aube !"))
check(sq.slug("") == "sequence", "slug vide")
seq = sq.new_sequence("Plage à l'aube", root)
check(seq.path.parent == root and seq.path.name.startswith("Plage_a_l_aube_"), seq.path)
check((seq.path / "sequence.json").is_file(), "sequence.json créé")
seq2 = sq.new_sequence("Plage à l'aube", root)
check(seq2.path != seq.path, "dossiers distincts")

src = root / "photo.jpg"
Image.new("RGB", (200, 150), (10, 200, 30)).save(src)
seq.set_start_image(src)
check(seq.start_image and seq.start_image.name == "depart.png", "depart.png")
seq.plans = [sq.Plan("he walks", 33), sq.Plan("he sits down", 17, auto_improve=True), sq.Plan("he smiles", 17)]
seq.seed = 100
seq.save()
check(abs(seq.total_seconds() - (33 + 17 + 17 - 2) / 16) < 1e-9, seq.total_seconds())

# erreur : prompt vide
seq.plans[2].prompt = ""
try:
    sq.run(seq, FakeSettings("", ""), fake_generate, log=lambda m: None); check(False, "prompt vide accepté")
except ValueError as e:
    check("plan 3" in str(e), e)
seq.plans[2].prompt = "he smiles"

improved = []
def improve(i, image, prompt):
    improved.append((i, Path(image).name, prompt)); return "IMPROVED " + prompt
events = []
logs = []
out = sq.run(seq, FakeSettings("", ""), fake_generate, improve=improve, log=logs.append,
             on_plan=lambda i, e, **k: events.append((i, e)))
check(out == seq.path / "sequence.mp4" and out.is_file(), out)
check([Path(c.image).name for c in calls] == ["depart.png", "plan_01_raccord.png", "plan_02_raccord.png"],
      [c.image for c in calls])
check([c.seed for c in calls] == [100, 101, 102], [c.seed for c in calls])
check(all(c.negative_prompt == "" for c in calls), "négatif vide")
check(calls[0].width == 64 and calls[0].height == 48, (calls[0].width, calls[0].height))
check(improved == [(1, "plan_01_raccord.png", "he sits down")], improved)
check(calls[1].prompt == "IMPROVED he sits down" and seq.plans[1].used_prompt == "IMPROVED he sits down", "prompt amélioré")
check(calls[1].prompt != seq.plans[1].prompt, "prompt écrit gardé")
check((1, "prompt") in events and (2, "done") in events, events)
check(count_frames(out) == 33 + 17 + 17 - 2, count_frames(out))
check(all(p.done for p in seq.plans), "tous faits")

# rechargement
again = sq.Sequence.load(seq.path)
check(again.name == "Plage à l'aube" and len(again.plans) == 3 and again.plans[1].auto_improve, "rechargé")
check(all(p.done for p in again.plans) and again.output == "sequence.mp4", "état rechargé")
check(sq.Sequence.load(seq.path / "sequence.json").name == again.name, "chargement par le json")

# invalidation
changed = again.invalidate_from(1)
check(changed == [1, 2] and again.first_todo() == 1 and again.output == "", (changed, again.first_todo()))
check(again.start_for(1).name == "plan_01_raccord.png" and again.start_for(2) is None, "départs")
calls.clear()
sq.run(again, FakeSettings("", ""), fake_generate, log=lambda m: None)
check([Path(c.image).name for c in calls] == ["plan_01_raccord.png", "plan_02_raccord.png"], "reprise au plan 2")

# fichier disparu → à refaire
(again.path / "plan_02.mp4").unlink()
re3 = sq.Sequence.load(again.path)
check(re3.first_todo() == 1 and not re3.plans[2].done, "plan sans fichier à refaire")

# annulation
cancel_ev = threading.Event()
def gen_cancel(s, log, progress, status, cancel=None):
    cancel_ev.set(); raise sq.Cancelled()
try:
    sq.run(re3, FakeSettings("", ""), gen_cancel, log=lambda m: None, cancel=cancel_ev); check(False, "pas annulé")
except sq.Cancelled:
    check(re3.plans[1].status == "todo", "annulé : à refaire")

# erreur de génération
def gen_err(s, log, progress, status, cancel=None):
    raise RuntimeError("CUDA out of memory")
try:
    sq.run(re3, FakeSettings("", ""), gen_err, log=lambda m: None); check(False, "erreur avalée")
except RuntimeError:
    check(re3.plans[1].status == "error" and "memory" in re3.plans[1].error, "erreur enregistrée")

# amélioration en échec : prompt écrit utilisé
calls.clear()
re3.plans[1].auto_improve = True
def bad_improve(i, image, prompt): raise ConnectionError("Ollama absent")
logs = []
sq.run(re3, FakeSettings("", ""), fake_generate, improve=bad_improve, log=logs.append)
check(calls[0].prompt == "he sits down", calls[0].prompt)
check(any("amélioration impossible" in m for m in logs), logs)

# un seul plan refait : les suivants à refaire
calls.clear()
sq.run(re3, FakeSettings("", ""), fake_generate, log=lambda m: None, only=0)
check(len(calls) == 1 and re3.first_todo() == 1 and re3.output == "", re3.first_todo())

# seeds
s = sq.Sequence(seed=5, seed_mode="fixed")
check(s.seed_for(3) == 5, "fixe")
s.seed_mode = "random"
check(0 <= s.seed_for(0) < 2**32, "aléatoire")

# json corrompu partiel
d = re3.to_dict(); d["seed_mode"] = "nimporte"; d["plans"].append("pas un dict"); d["inconnu"] = 1
s = sq.Sequence.from_dict(d, re3.path)
check(s.seed_mode == "incremented" and len(s.plans) == 3, "json tolérant")

# fit_size
check(sq.fit_size(1920, 1080, 832 * 480) == (848, 480), sq.fit_size(1920, 1080, 832 * 480))

# texte simple
check((again.path / "plans.txt").is_file() and "1 (2,1 s) : he walks" in (again.path / "plans.txt").read_text(encoding="utf-8"),
      "plans.txt tenu à jour")
t = sq.plans_to_text(sq.Sequence(name="x", thread="Fil\nsur deux lignes", plans=[sq.Plan("a"), sq.Plan("b\nc")]))
check(t.splitlines()[2] == "Fil conducteur : Fil" and "1 (5,1 s) : a" in t and "2 (5,1 s) : b" in t, t)
check(sq.parse_plans_text(t) == ("Fil sur deux lignes", ["a", "b c"]), sq.parse_plans_text(t))
check(sq.parse_plans_text("# x\nFil : histoire\n\n1 : un\nsuite\n2. deux\nPlan 3 : trois\n4) quatre\n10 - dix") ==
      ("histoire", ["un suite", "deux", "trois", "quatre", "dix"]), sq.parse_plans_text("1 : un"))
check(sq.parse_plans_text("il marche\n\nil s'assoit\nlentement") == ("", ["il marche", "il s'assoit lentement"]),
      "sans numéros : paragraphes")
check(sq.parse_plans_text("") == ("", []), "vide")
for fps in (16, 24, 30):
    seqd = sq.Sequence(fps=fps, plans=[sq.Plan("a", n) for n in (33, 49, 65, 81, 121)])
    check([n for _, n in sq.parse_plans(sq.plans_to_text(seqd), fps)[1]] == [33, 49, 65, 81, 121], f"durées {fps} FPS")
check(sq.parse_plans("1 [81 images] : a\n2 (3s) : b\n3 (81) : c\n4 : d\nPlan 5 (4 s). e\n6 (500 s) : f", 16)[1] ==
      [("a", 81), ("b", 49), ("c", 81), ("d", None), ("e", 65), ("f", 161)], "formats de durée")
check(sq.parse_plans_text("1 : Fil : pas un fil") == ("", ["Fil : pas un fil"]), "fil dans un plan")

# départ par prompt
d = sq.read_plans_text("Départ : a man on a beach\n  at sunrise\nFil conducteur : calme\n\n1 (5 s) : he walks")
check(d["start"] == "a man on a beach at sunrise" and d["thread"] == "calme" and d["plans"] == [("he walks", 81)], d)
check(sq.read_plans_text("Image de départ : x\n1 : y")["start"] == "x" and sq.read_plans_text("depart: z\n1 : y")["start"] == "z", "variantes")
check(sq.read_plans_text("1 : y\nDépart : pas un départ")["start"] == "", "départ après les plans : suite du plan")
sp = sq.Sequence(start_mode="prompt", start_prompt="a man", plans=[sq.Plan("x")])
check("Départ : a man" in sq.plans_to_text(sp), "export départ")
sp.start_mode = "image"
check("Départ" not in sq.plans_to_text(sp).split("\n", 2)[2], "pas de départ en mode image")
# run : image de départ créée d'abord
sp = sq.new_sequence("prompt", root)
sp.start_mode, sp.start_prompt, sp.plans = "prompt", "a beach", [sq.Plan("he walks", 17)]
made = []
def make(prompt):
    made.append(prompt); out = root / "made.png"; Image.new("RGB", (96, 64), (5, 5, 5)).save(out); return str(out)
calls.clear()
sq.run(sp, FakeSettings("", ""), fake_generate, log=lambda m: None, make_start=make)
check(made == ["a beach"] and sp.start_image_prompt == "a beach" and Path(calls[0].image).name == "depart.png", made)
calls.clear(); made.clear()
sp.plans[0].prompt = "he runs"; sp.invalidate_from(0)
sq.run(sp, FakeSettings("", ""), fake_generate, log=lambda m: None, make_start=make)
check(made == [] and len(calls) == 1, "prompt inchangé : image gardée")
sp.start_prompt = "a lake"; made.clear()
sq.run(sp, FakeSettings("", ""), fake_generate, log=lambda m: None, make_start=make)
check(made == [], "plans faits : image gardée (assemblage seul)")
sp.invalidate_from(0)
sq.run(sp, FakeSettings("", ""), fake_generate, log=lambda m: None, make_start=make)
check(made == ["a lake"], "plans à refaire : image recréée")
sp2 = sq.Sequence.load(sp.path)
check(sp2.start_mode == "prompt" and sp2.start_image_prompt == "a lake" and not sp2.start_prompt_changed(), "rechargé")
try:
    s3 = sq.new_sequence("vide", root); s3.start_mode = "prompt"; s3.plans = [sq.Plan("x")]
    sq.run(s3, FakeSettings("", ""), fake_generate, log=lambda m: None, make_start=make); check(False, "sans prompt")
except ValueError as e:
    check("prompt de l'image de départ" in str(e), e)

# couleurs aux raccords
import numpy as np, cv2
ref = Image.new("RGB", (120, 80)); px = np.zeros((80, 120, 3), np.uint8)
px[..., 0] = np.linspace(40, 200, 120)[None, :]; px[..., 1] = 110; px[..., 2] = np.linspace(60, 140, 80)[:, None]
ref = Image.fromarray(px)
drift = np.clip(px.astype(np.float32) * 1.12 + np.array([14, -6, 10]), 0, 255).astype(np.uint8)   # plus clair, teinté
drifted = Image.fromarray(drift)
def lab_stats(im):
    lab = cv2.cvtColor(np.asarray(im, np.float32) / 255, cv2.COLOR_RGB2LAB)
    return [(lab[..., c].mean(), lab[..., c].std()) for c in range(3)]
fixed, info = sq.match_colors(drifted, ref, 1.0)
r, d, f = lab_stats(ref), lab_stats(drifted), lab_stats(fixed)
check(all(abs(f[c][0] - r[c][0]) < abs(d[c][0] - r[c][0]) * 0.35 + 0.3 for c in range(3)), (r, d, f))
check(abs(f[0][1] - r[0][1]) < abs(d[0][1] - r[0][1]) * 0.35 + 0.3, "contraste recalé")
half, _ = sq.match_colors(drifted, ref, 0.5)
h = lab_stats(half)
check(abs(h[0][0] - (d[0][0] + r[0][0]) / 2) < 1.0, ("léger : à mi-chemin", h[0][0], d[0][0], r[0][0]))
same, info0 = sq.match_colors(ref, ref, 1.0)
check(np.abs(np.asarray(same, np.int16) - np.asarray(ref, np.int16)).max() <= 2 and abs(info0["L"]["shift"]) < 0.05, "image déjà juste : inchangée")
dark = Image.fromarray((px * 0.3).astype(np.uint8))   # vrai changement de lumière : correction bornée
fd, infod = sq.match_colors(dark, ref, 1.0)
check(abs(infod["L"]["shift"]) <= sq.FIX_LIMITS["shift"][0] + 1e-6 and lab_stats(fd)[0][0] < r[0][0] - 10, "écarts bornés")
check("luminosité" in sq.describe_fix(info) and "," in sq.describe_fix(info), sq.describe_fix(info))
# dans la séquence : réglage 0 → raccord brut ; réglage changé ensuite → raccord refait
sc = sq.new_sequence("couleurs", root)
sc.set_start_image(src); sc.plans = [sq.Plan("a", 17), sq.Plan("b", 17), sq.Plan("c", 17)]
sc.color_fix = 0.0; calls.clear()
sq.run(sc, FakeSettings("", ""), fake_generate, log=lambda m: None, only=0)
check(sc.plans[0].link_frame == "" and sc.start_for(1).name == "plan_01_fin.png", "sans recalage : image brute")
sc.color_fix = 1.0; logs = []
sq.run(sc, FakeSettings("", ""), fake_generate, log=logs.append)
check(sc.plans[0].link_frame == "plan_01_raccord.png" and Path(calls[1].image).name == "plan_01_raccord.png", [c.image for c in calls])
check(any("couleurs du raccord recalées" in m for m in logs), logs)
reload_ = sq.Sequence.load(sc.path)
check(reload_.color_fix == 1.0 and reload_.plans[1].link_frame == "plan_02_raccord.png", "rechargé")
(sc.path / "plan_02_raccord.png").unlink()
check(sq.Sequence.load(sc.path).start_for(2).name == "plan_02_fin.png", "raccord disparu : image brute")
d = sc.to_dict(); d["color_fix"] = "x"
check(sq.Sequence.from_dict(d, sc.path).color_fix == 1.0, "réglage invalide")

# étapes
se = sq.new_sequence("étapes", root)
st = se.step_states()
check(st == {"describe": "current", "image": "todo", "adapt": "todo", "generate": "todo", "review": "todo"}, st)
se.plans = [sq.Plan("a", 17), sq.Plan("", 17)]
check(se.current_step() == "describe", "plan vide : décrire")
se.plans[1].prompt = "b"
check(se.current_step() == "image", se.step_states())
se.set_start_image(src)
check(se.current_step() == "adapt", se.step_states())
se.mark_adapted()
check(se.current_step() == "generate" and se.step_states()["adapt"] == "done", se.step_states())
sq.run(se, FakeSettings("", ""), fake_generate, log=lambda m: None)
check(se.current_step() == "review", se.step_states())
se.mark_reviewed()
check(se.current_step() is None and all(v == "done" for v in se.step_states().values()), se.step_states())
se.save(); re_ = sq.Sequence.load(se.path)
check(re_.current_step() is None and re_.adapted_image and re_.reviewed, "étapes rechargées")
se.adapted_image = ""
check(se.step_states()["adapt"] == "skipped" and se.current_step() is None, "adapter passée")
se.plans.append(sq.Plan("c", 17))
check(se.current_step() == "generate", se.step_states())
se.start_mode, se.start_prompt = "prompt", "a beach"
check(se.current_step() == "image", "prompt de départ changé : image à recréer")
se.start_mode = "image"
import time as _t; _t.sleep(0.01)
se.set_start_image(src)
check(se.step_states()["adapt"] == "current" and se.current_step() == "adapt", "nouvelle image : adapter à refaire")
check(sq.file_signature(root / "absent.png") == "" and sq.file_signature(src), "signature")

# refaire depuis un raccord
sr = sq.new_sequence("refaire", root)
sr.set_start_image(src); sr.plans = [sq.Plan("a", 17), sq.Plan("b", 17), sq.Plan("c", 17)]; sr.seed = 10
calls.clear(); sq.run(sr, FakeSettings("", ""), fake_generate, log=lambda m: None)
before = [c.seed for c in calls]
check(before == [10, 11, 12], before)
check(sr.redo_from(1) == [1, 2] and [p.status for p in sr.plans] == ["done", "todo", "todo"] and sr.output == "", "redo_from")
calls.clear(); sq.run(sr, FakeSettings("", ""), fake_generate, log=lambda m: None)
check(len(calls) == 2 and Path(calls[0].image).name == "plan_01_raccord.png", [c.image for c in calls])
check([c.seed for c in calls] == [(10 + 1000003 + 1) % 2**32, (10 + 1000003 + 2) % 2**32] and sr.plans[0].seed == 10, [c.seed for c in calls])
check(sr.redo_from(9) == [], "hors limites")
sr.seed_mode = "fixed"
check(sr.seed_for(0) == 10 and sr.seed_for(1) == 10 + 1000003, "fixe : plan refait, autre seed")
check(sq.Sequence.load(sr.path).plans[2].reseed == 1, "reseed enregistré")

print(f"{ok} ok, {fail} échec(s)")
sys.exit(1 if fail else 0)
