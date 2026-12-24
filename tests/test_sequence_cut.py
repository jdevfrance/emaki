"""Coupes dans une séquence (sequence.py, Plan.cut) : départ propre, blocs indépendants, assemblage sans retrait."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, tempfile, json, subprocess, re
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
    height: int = 64
    area: int = 64 * 64
    num_frames: int = 9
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
    frames = [src] + [Image.new("RGB", (s.width, s.height), (20 * k, 30 * len(calls) % 255, 90))
                      for k in range(1, s.num_frames)]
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
    return int(re.findall(r"frame=\s*(\d+)", out)[-1])

root = Path(tempfile.mkdtemp())
def img(name, color):
    p = root / name
    Image.new("RGB", (64, 64), color).save(p)
    return p

start, cutA, cutB = img("a.png", (10, 10, 10)), img("b.png", (200, 200, 200)), img("c.png", (90, 30, 30))
seq = sq.new_sequence("coupes", root)
seq.set_start_image(start)
seq.plans = [sq.Plan(prompt=f"p{i}", frames=9) for i in range(5)]
seq.seed = 7
# plans : 0 1 | 2 3 | 4   (coupes en 2 et 4)
seq.set_cut(2, cutA); seq.set_cut(4, cutB)
check(seq.plans[2].cut == "plan_03_coupe.png" and (seq.path / "plan_03_coupe.png").is_file(), "image de coupe copiée")
check(not seq.is_cut(0) and not seq.is_cut(1) and seq.is_cut(2) and seq.is_cut(4), "is_cut")
check([seq.block_start(i) for i in range(5)] == [0, 0, 2, 2, 4], [seq.block_start(i) for i in range(5)])
check([seq.block_end(i) for i in range(5)] == [1, 1, 3, 3, 4], [seq.block_end(i) for i in range(5)])
check(seq.start_for(2) == seq.path / "plan_03_coupe.png", "départ d'une coupe : son image, même plan 2 à faire")
check(seq.start_for(1) is None, "suite : attend la fin du plan précédent")
check(seq.start_for(len(seq.plans)) is None, "fin du dernier plan (index = nombre de plans) : sans erreur")
check(seq.reference_for(3) == seq.path / "plan_03_coupe.png" and seq.reference_for(1) == seq.start_image,
      "couleurs des raccords : image du bloc")
try:
    seq.set_cut(0, cutA); check(False, "pas de coupe au plan 1")
except ValueError:
    check(True, "")
check(abs(seq.total_seconds() - (45 - 2) / 16) < 1e-9, f"durée : seules les suites perdent une image {seq.total_seconds()}")

out = sq.run(seq, FakeSettings(image="", prompt=""), fake_generate, log=lambda m: None)
check(len(calls) == 5 and all(p.done for p in seq.plans), "5 plans générés")
check(Path(calls[2].image).name == "plan_03_coupe.png" and Path(calls[4].image).name == "plan_05_coupe.png",
      "coupes : Wan part de l'image de la coupe")
check(Path(calls[1].image).name == "plan_01_raccord.png" and Path(calls[3].image).name == "plan_03_raccord.png",
      [Path(c.image).name for c in calls])
check(count_frames(out) == 45 - 2, f"assemblage : 1re image retirée seulement aux suites ({count_frames(out)})")
cmd = sq.assemble_command("ffmpeg", ["a", "b", "c"], "o.mp4", [], [False, True, False])
graph = cmd[cmd.index("-filter_complex") + 1]
check("[1:v]setpts" in graph and "[2:v]trim=start_frame=1" in graph, graph)

# raccord du bloc 2 recalé sur l'image de la coupe (claire), pas sur depart.png (sombre)
with Image.open(seq.path / seq.plans[2].link_frame) as linked, Image.open(seq.path / seq.plans[0].link_frame) as l0:
    check(sum(linked.convert("L").getdata()) > sum(l0.convert("L").getdata()), "recalage sur l'image du bloc")

# changer un plan : seul son bloc est à refaire
changed = seq.invalidate_from(2)
check(changed == [2, 3] and seq.plans[4].done and seq.plans[1].done, f"invalidation limitée au bloc {changed}")
calls.clear()
sq.run(seq, FakeSettings(image="", prompt=""), fake_generate, log=lambda m: None)
check([Path(c.output).name for c in calls] == ["plan_03.mp4", "plan_04.mp4"], [Path(c.output).name for c in calls])
# refaire seul le plan 1 : le plan 2 (suite) à refaire, le bloc après la coupe gardé
calls.clear()
sq.run(seq, FakeSettings(image="", prompt=""), fake_generate, log=lambda m: None, only=0)
check(not seq.plans[1].done and seq.plans[2].done and seq.plans[4].done, "only=0 : suite à refaire, coupes gardées")
redo = seq.redo_from(2)
check(redo == [2, 3] and seq.plans[4].done, f"↻ Refaire limité au bloc {redo}")

# sauvegarde / relecture
seq.save()
again = sq.Sequence.load(seq.path)
check(again.plans[2].cut == "plan_03_coupe.png" and again.plans[4].done, "relu : coupes et blocs faits")
check(not again.plans[1].done and not again.plans[3].done, "relu : plans à refaire propagés dans leur bloc")
(seq.path / "plan_05_coupe.png").unlink()
again = sq.Sequence.load(seq.path)
check(again.plans[4].cut == "", "image de coupe disparue : redevient une suite")
# retirer une coupe
again.plans[2].status = "done"
changed = again.set_cut(2, None)
check(again.plans[2].cut == "" and 2 in changed, "coupe retirée : plan à refaire")
# ancienne séquence (sans champ cut) : lue comme avant
data = json.loads((seq.path / "sequence.json").read_text(encoding="utf-8"))
for p in data["plans"]:
    p.pop("cut", None)
old = sq.Sequence.from_dict(data, seq.path)
check(all(p.cut == "" for p in old.plans), "ancienne séquence : aucune coupe")
check(sq.plans_to_text(old).count("\n") > 3, "plans_to_text inchangé")

print(f"{ok} ok, {fail} échec(s)")
sys.exit(1 if fail else 0)
