"""Storyboard → film (storyboard.py) : découpe d'une planche, analyse Ollama, coupes, redessin, génération, reprise."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, tempfile, subprocess, re, shutil, threading
from dataclasses import dataclass
from pathlib import Path
os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
sys.path.insert(0, _EMAKI)
import storyboard as sbm
import sequence as sq
import prompt_parts
from PIL import Image, ImageDraw

ok = fail = 0
def check(cond, msg):
    global ok, fail
    if cond: ok += 1
    else:
        fail += 1; print("ÉCHEC :", msg)

root = Path(tempfile.mkdtemp())

# ------------------------------------------------------------------ planche (la vraie, et une synthétique 2×2)
REAL = _os.path.join(_TESTS, "donnees", "planche_8mm.png")
if os.path.exists(REAL):
    found = sbm.detect_panels(Image.open(REAL))
    check(len(found) == 9, f"planche 8 mm : 9 cases ({len(found)})")
    boxes = [b for b, _ in found]
    check(abs(boxes[0][0] - 6) <= 3 and abs(boxes[0][1] - 40) <= 3 and abs(boxes[8][2] - 1212) <= 3,
          f"bords des cases {boxes[0]} {boxes[8]}")
    check(abs(boxes[3][1] - 453) <= 3 and abs(boxes[3][3] - 803) <= 3, f"case claire (soldats) trouvée {boxes[3]}")
    check(all(c is not None and c[1] >= b[3] - 4 for b, c in found), "légende sous chaque case")
    check([b[0] < b2[0] for (b, _), (b2, _) in zip(found[:2], found[1:3])] == [True, True], "ordre de lecture")

board = Image.new("RGB", (640, 600), (240, 232, 224))
d = ImageDraw.Draw(board)
colors = [(10, 10, 10), (60, 60, 60), (200, 200, 200), (120, 30, 30)]
for k, (x, y) in enumerate([(20, 20), (330, 20), (20, 310), (330, 310)]):
    d.rectangle((x, y, x + 289, y + 239), fill=colors[k])
    d.text((x + 5, y + 250), f"0{k + 1}  Plan", fill=(30, 30, 30))
board_path = root / "planche.png"; board.save(board_path)
sb = sbm.new_storyboard("Essai 8 mm", root)
check(sb.path.name.startswith("Essai_8_mm_") and (sb.path / "storyboard.json").is_file(), sb.path)
added = sbm.import_board(sb, board_path)
check(added == [0, 1, 2, 3], added)
check(all(Image.open(sb.file(s.panel)).size == (512, 512) for s in sb.shots), "cases carrées 512")
check(Image.open(sb.file(sb.shots[2].panel)).getpixel((256, 256)) == (200, 200, 200), "case 3 au bon endroit")
check(all(s.caption and sb.exists(s.caption) for s in sb.shots), "légendes découpées")
check(sb.board is not None and sb.shots[0].cut and not sb.shots[1].cut, "planche copiée ; plan 1 coupe, autres suites")
try:
    sbm.import_board(sb, root / "vide.png") if Image.new("RGB", (300, 300), (240, 232, 224)).save(root / "vide.png") is None else None
    check(False, "planche sans case : erreur")
except ValueError:
    check(True, "")

# images par plan (titres tirés des noms)
imgs = []
for name, c in (("05_contrechamp.png", (50, 50, 50)), ("06_vers_les_etoiles.jpg", (5, 5, 5))):
    p = root / name; Image.new("RGB", (800, 600), c).save(p); imgs.append(p)
added = sbm.add_images(sb, imgs)
check(added == [4, 5] and sb.shots[4].title == "Contrechamp" and sb.shots[5].title == "Vers les etoiles",
      [s.title for s in sb.shots])
check(sb.shots[4].panel == "cases/case_05.png" and Image.open(sb.file(sb.shots[5].panel)).size == (512, 512), sb.shots[4].panel)

# photo à la place d'une case
photo = root / "porte.webp"; Image.new("RGB", (1536, 1536), (30, 40, 30)).save(photo)
sbm.set_photo(sb, 0, photo)
check(sb.shots[0].photo.startswith("photos/") and sb.image_of(0) == sb.file(sb.shots[0].photo), "photo choisie")
check(sb.start_for(0) == sb.file(sb.shots[0].photo) and not sb.needs_redraw(0), "photo : départ tel quel")

# ------------------------------------------------------------------ analyse Ollama (faux serveur)
open("/tmp/fake_sb_seen.json", "w").close()
for i in range(len(sb.shots)):
    res = sbm.analyze_shot(sb, i)
    sbm.apply_analysis(sb, i, res)
seen = [json.loads(l) for l in open("/tmp/fake_sb_seen.json") if l.strip()]
check(len(seen) == 6, len(seen))
check(seen[0]["images"] == 3 and "first shot" in seen[0]["text"], f"plan 1 : photo, légende, suivante ({seen[0]['images']})")
check(seen[1]["images"] == 4 and "caption" in seen[1]["text"], f"plan 2 : case, légende, avant, après ({seen[1]['images']})")
check(seen[5]["images"] == 2 and "last shot" in seen[5]["text"], "dernier plan : case + précédente (titre connu)")
check("Contrechamp" in seen[4]["text"] and "keep it as TITLE" in seen[4]["text"], "titre connu transmis")
check(sb.shots[1].title == "Plan 2 lu" and sb.shots[4].title == "Contrechamp", "titre lu ; titre connu gardé")
check([s.cut for s in sb.shots] == [True, True, False, True, False, False], [s.cut for s in sb.shots])
check(sb.shots[2].note == "raccord à vérifier" and sb.shots[1].note == "", "remarque d'Ollama")
check(prompt_parts.parse(sb.shots[1].prompt, "wan").values["ACTION"].startswith("They walk"), sb.shots[1].prompt)
check(prompt_parts.parse(sb.shots[1].redraw, "chroma").values["SETTING"] == "A dark hangar.", sb.shots[1].redraw)
check(sb.shots[1].frames == 81 and sb.shots[2].frames == 49, [s.frames for s in sb.shots])
check(sb.blocks() == [[0], [1, 2], [3, 4, 5]], sb.blocks())
p = sbm.parse_analysis("### TITLE: Décollage\n**CUT:** oui\nSECONDS: 4,5 s\nPROMPT:\nSUBJECT: Ships.\nACTION: They lift off.\nNOTE: rien")
check(p["title"] == "Décollage" and p["cut"] and p["frames"] == 65 and "[ACTION] They lift off." in p["prompt"]
      and "note" not in p, p)
p = sbm.parse_analysis("PROMPT: The ships rise slowly.")
check(prompt_parts.parse(p["prompt"], "wan").values["ACTION"] == "The ships rise slowly.", p)   # sans catégorie : le mouvement
# modèle sans vision : message clair
import prompt_ia
try:
    sbm.analyze_shot(sb, 1, model="novision2:latest"); check(False, "sans vision : erreur")
except prompt_ia.PromptIAError as e:
    check("ne lit pas les images" in str(e), str(e))
# Ollama absent : erreur propre (pas de plantage)
os.environ["OLLAMA_HOST"] = "127.0.0.1:1"
try:
    sbm.analyze_shot(sb, 1); check(False, "Ollama absent : erreur")
except prompt_ia.PromptIAError:
    check(True, "")
os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"

# style commun
sb.style = "black and white 8mm film, heavy grain"
check("8mm" in prompt_parts.parse(sb.wan_prompt(1), "wan").values["MOOD"], "style dans l'ambiance Wan")
check("8mm" in prompt_parts.parse(sb.redraw_prompt(1), "chroma").values["RENDERING"], "style dans le rendu Chroma")
sb.shots[2].prompt = "[ACTION] Fog. [MOOD] Calm and silent."
check(prompt_parts.parse(sb.wan_prompt(2), "wan").values["MOOD"] == "Calm and silent. Black and white 8mm film, heavy grain.",
      prompt_parts.parse(sb.wan_prompt(2), "wan").values["MOOD"])
sb.shots[2].prompt = "[ACTION] Fog. [MOOD] Calm, black and white 8mm film, heavy grain."
check(prompt_parts.parse(sb.wan_prompt(2), "wan").values["MOOD"].count("8mm") == 1, "style déjà présent : pas répété")
sb.shots[2].prompt = "[ACTION] Fog. [MOOD] Calm and silent."
# réponses mal rangées
p = sbm.parse_analysis("PROMPT: [MOOD] Majestic. [FREE] The three astronauts walk. [THE STARS] Twinkle softly.")
v = prompt_parts.parse(p["prompt"], "wan").values
check(v["ACTION"] == "The three astronauts walk. The stars twinkle softly." and v["MOOD"] == "Majestic." and not v["FREE"], v)
check(prompt_parts.plain(p["prompt"], "wan").startswith("The three astronauts walk"), "l'action part en premier, pas l'ambiance")
p = sbm.parse_analysis("REDRAW: A dark hangar with three ships.")
check(prompt_parts.parse(p["redraw"], "chroma").values["SETTING"] == "A dark hangar with three ships.", p)
# personnages récurrents et coupes dans la demande
sb.cast = "three astronauts in bulky dark padded spacesuits"
text, _ = sbm.analysis_request(sb, 2)
check("RECURRING CHARACTERS" in text and "bulky dark padded spacesuits" in text, "personnages transmis")
check("NEXT shot is a CUT" in text, "plan suivant coupé signalé")
sb.cast = ""
check("never invent other labels" in sbm.ANALYSIS_SYSTEM and "figures" in sbm.ANALYSIS_SYSTEM, "consigne renforcée")
check("stays completely still by DEFAULT" in sbm.ANALYSIS_SYSTEM and "DIRECTOR'S INTENTION" in sbm.ANALYSIS_SYSTEM, "caméra fixe par défaut, intention")
# intentions
ints = sbm.read_intents("# film\n1 : Porte fermée.\nCaméra fixe.\n2) Zoom avant\n\nPlan 9 - hors film\n")
check(ints == {1: "Porte fermée. Caméra fixe.", 2: "Zoom avant", 9: "hors film"}, ints)
changed = sbm.apply_intents(sb, ints)
check(changed == [0, 1] and sb.shots[0].intent == "Porte fermée. Caméra fixe.", changed)
text, _ = sbm.analysis_request(sb, 1)
check("DIRECTOR'S INTENTION" in text and "Zoom avant" in text, "intention transmise")
text, _ = sbm.analysis_request(sb, 3)
check("No intention given" in text, "sans intention : consigne simple")
sb.shots[0].intent = sb.shots[1].intent = ""
# la caméra une seule fois, dans sa case
p = sbm.parse_analysis("PROMPT: [ACTION] They walk away. The camera slowly pushes in. [CAMERA] The camera stays completely still (locked-off shot). [ENDING] Same place. The camera stays centered.")
v = prompt_parts.parse(p["prompt"], "wan").values
check(v["ACTION"] == "They walk away." and v["ENDING"] == "Same place." and v["CAMERA"].startswith("The camera stays"), v)
# ambiance : le support est retiré (le style le dit)
m = prompt_parts.parse(sbm.with_style("[ACTION] Walk. [MOOD] Grand and expectant; black and white 8mm film, heavy grain.",
                                      "black and white 8mm film, heavy grain", "wan"), "wan").values["MOOD"]
check(m == "Grand and expectant. Black and white 8mm film, heavy grain.", m)
# négations retirées (Wan comprend « does not open » comme « open »)
r = sbm.parse_analysis("PROMPT: [ACTION] The light flickers. The door remains perfectly still and does not open. "
                       "[CAMERA] The camera stays completely still (locked-off shot). [ENDING] Nobody appears. Same frame.")
v = prompt_parts.parse(r["prompt"], "wan").values
check(v["ACTION"] == "The light flickers." and v["ENDING"] == "Same frame." and "open" not in r["prompt"], v)
check("négative" in r.get("note", ""), r.get("note"))
check("NO NEGATIONS" in sbm.ANALYSIS_SYSTEM, "consigne : pas de négation")
# Cutter : arrêt avant toute réponse
import socket, threading as _th
srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
port = srv.getsockname()[1]
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{port}"
cut = sbm.Cutter()
def stopper():
    import time as _t; _t.sleep(0.4); cut.cancel()
_th.Thread(target=stopper, daemon=True).start()
import time as _time
t0 = _time.time()
try:
    sbm.analyze_shot(sb, 1, cutter=cut); check(False, "annulation attendue")
except sbm.Cancelled:
    check(_time.time() - t0 < 2, f"Cutter : arrêt immédiat avant le premier mot ({_time.time() - t0:.1f} s)")
srv.close()
os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"

# ------------------------------------------------------------------ génération (faux Wan, faux Chroma)
@dataclass
class FakeSettings:
    image: str = ""
    prompt: str = ""
    negative_prompt: str = ""
    width: int = None
    height: int = None
    area: int = 64 * 64
    num_frames: int = 9
    seed: int = None
    fps: int = 16
    output: str = None
    output_dir: str = None
    video_quality: str = "balanced"

calls, redraws = [], []
def fake_generate(s, log, progress, status, cancel, **extra):
    calls.append(s)
    progress(0.5, "Sampling")
    src = Image.open(s.image).convert("RGB").resize((s.width, s.height))
    frames = [src] + [Image.new("RGB", (s.width, s.height), (10 * k, 25 * len(calls) % 255, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    raw = np.stack([np.asarray(f) for f in frames]).tobytes()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{s.width}x{s.height}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", s.output], input=raw, check=True)
    return frames, s.output

def fake_redraw(source, prompt, strength, size):
    redraws.append((Path(source).name, prompt, strength, size))
    out = root / f"redraw_{len(redraws)}.png"
    Image.open(source).convert("RGB").resize((size, size)).save(out)
    return str(out)

def count_frames(path):
    import imageio_ffmpeg
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(path), "-map", "0:v", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    return int(re.findall(r"frame=\s*(\d+)", out)[-1])

for s in sb.shots:
    s.frames = 33
units = sbm.plan_units(sb)
check(units["redraws"] == [1, 3] and units["plans"] == [0, 1, 2, 3, 4, 5], units)
check(units["total"] == 2 * sbm.REDRAW_WEIGHT + 6 * 33, units["total"])
events, progress = [], []
out = sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None,
              progress=lambda f, t: progress.append((f, t)), on_shot=lambda i, e, **k: events.append((i, e)))
check(out == sb.output_path() and out.is_file() and sb.output == out.name, f"film {out}")
check([r[0] for r in redraws] == ["case_02.png", "case_04.png"], redraws)
check(redraws[0][2] == sbm.DEFAULT_STRENGTH and redraws[0][3] == 1024 and "8mm" in redraws[0][1]
      and "[" not in redraws[0][1], redraws[0])
check(len(calls) == 6, len(calls))
check(Path(calls[0].image).name == "depart.png" and Path(calls[1].image).name == "plan_02_coupe.png"
      and Path(calls[2].image).name == "plan_02_raccord.png" and Path(calls[3].image).name == "plan_04_coupe.png",
      [Path(c.image).name for c in calls])
check(all("[" not in c.prompt for c in calls) and "8mm" in calls[1].prompt, calls[1].prompt)
check((calls[0].width, calls[0].height) == (64, 64), "taille du film : surface de base (carré)")
check(count_frames(out) == 6 * 33 - 3, f"assemblage : coupes gardées, suites sans doublon ({count_frames(out)})")
check(progress[-1][0] == 1.0 and all(b[0] >= a[0] - 1e-9 for a, b in zip(progress, progress[1:])),
      "avancement global croissant jusqu'à 1")
check(any("redessin" in t for _, t in progress) and any(t.startswith("Plan 4/6") for _, t in progress), progress[:3])
check(("1", "redraw_done") in [(str(i), e) for i, e in events] and (5, "done") in events, events[:6])
check(sb.shots[1].start == "departs/depart_case_02.png" and sb.start_for(1) is not None, sb.shots[1].start)

# reprise : rien à refaire
calls.clear(); redraws.clear()
check(sbm.plan_units(sb)["total"] == 0, sbm.plan_units(sb))
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check(not calls and not redraws, "tout fait : assemblage seul")
# prompt du plan 5 changé : seuls 5 et 6 (même bloc) refaits
sb.shots[4].prompt = "[ACTION] They turn around."
units = sbm.plan_units(sb)
check(units["plans"] == [4, 5] and not units["redraws"], units)
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check([Path(c.output).name for c in calls] == ["plan_05.mp4", "plan_06.mp4"], [Path(c.output).name for c in calls])
# force du redessin changée : coupes redessinées, leurs blocs refaits ; la photo (plan 1) ne bouge pas
calls.clear(); redraws.clear()
sb.strength = 0.7
units = sbm.plan_units(sb)
check(units["redraws"] == [1, 3] and units["plans"] == [1, 2, 3, 4, 5], units)
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check(len(redraws) == 2 and [Path(c.output).name for c in calls] == [f"plan_0{i}.mp4" for i in range(2, 7)],
      [Path(c.output).name for c in calls])
# plan 3 devient une coupe
calls.clear(); redraws.clear()
sb.shots[2].cut = True
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check([r[0] for r in redraws] == ["case_03.png"] and [Path(c.output).name for c in calls] == ["plan_03.mp4"],
      (redraws, [Path(c.output).name for c in calls]))
# annulation
import threading as th
cancel = th.Event(); cancel.set()
try:
    sb.shots[5].prompt = "[ACTION] Stars."
    sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None, cancel=cancel)
    check(False, "annulation")
except (sbm.Cancelled, sq.Cancelled):
    check(True, "")
# prompt vide : message
sb.shots[3].prompt = ""
try:
    sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None); check(False, "prompt vide")
except ValueError as e:
    check("plan 4" in str(e), str(e))
sb.shots[3].prompt = "[ACTION] Walk."

# photo sur une suite : référence pour Ollama, Wan part de la fin du plan précédent
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)   # film à jour d'abord
calls.clear(); redraws.clear()
check(not sb.is_cut(4), "plan 5 : suite")
sbm.set_photo(sb, 4, photo)
check(not sb.is_cut(4) and sb.shots[4].photo, "photo sur une suite : le plan reste une suite")
text, imgs = sbm.analysis_request(sb, 4)
check("should look like" in text and "starts from the end of the previous shot" in text, "Ollama : photo de référence")
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check(not calls and not redraws, "photo de référence sur une suite : rien à refaire (le départ ne change pas)")
check(sq.Sequence.load(sb.film_path).plans[4].cut == "", "film : le plan 5 part toujours de la fin du plan 4")
sb.shots[4].cut = True
check(sb.is_cut(4) and sb.start_for(4) == sb.file(sb.shots[4].photo), "même plan en coupe : départ = la photo")
text, _ = sbm.analysis_request(sb, 4)
check("the shot starts from it" in text, "Ollama : photo de départ")
calls.clear()
sbm.run(sb, FakeSettings(), fake_generate, fake_redraw, log=lambda m: None)
check(Path(calls[0].image).name == "plan_05_coupe.png" and not redraws, [Path(c.image).name for c in calls])
r = sbm.apply_analysis(sb, 4, {"cut": False, "prompt": sb.shots[4].prompt})
check(not sb.shots[4].cut and "suite" in r, "analyse : peut proposer une suite même avec une photo")
sbm.clear_photo(sb, 4)

# sauvegarde / relecture
sb.save()
again = sbm.Storyboard.load(sb.path)
check(len(again.shots) == 6 and again.shots[0].photo == sb.shots[0].photo and again.strength == 0.7, "relu")
data = json.loads((sb.path / "storyboard.json").read_text(encoding="utf-8"))
data["shots"][1]["frames"] = 70; data["shots"][1]["panel"] = "cases/disparue.png"; data["inconnu"] = 1
again = sbm.Storyboard.from_dict(data, sb.path)
check(again.shots[1].frames == 65 and again.shots[1].panel == "", "valeurs corrigées, fichier disparu oublié")
# déplacer / retirer
k = sbm.move_shot(again, 1, -1)
check(k == 0 and again.shots[0].cut and again.shots[0].title == "Plan 2 lu", "déplacé en tête : coupe")
sbm.remove_shot(again, 0)
check(len(again.shots) == 5 and again.shots[0].cut, "retiré")
check(sbm.title_from_name("09_les_etoiles.png") == "Les etoiles" and sbm.title_from_name("0001.png") == "", "titres")

# réglages propres au storyboard (⚙ Réglages)
check(sbm.clean_settings({"steps": "6", "guidance_scale": "x", "sampler": "", "inconnu": 1, "shift": 5}, sbm.WAN_KEYS)
      == {"steps": 6, "shift": 5.0}, "réglages nettoyés")
@dataclass
class Base:
    steps: int = 4
    guidance_scale: float = 1.0
    shift: float = 8.0
    sampler: str = "euler"
    scheduler: str = "beta"
b2 = sbm.apply_settings(Base(), {"steps": 8, "video_quality": "high"}, sbm.WAN_KEYS)
check(b2.steps == 8 and b2.shift == 8.0, "réglages appliqués (champs connus seulement)")
check(sbm.apply_settings(Base(), {}, sbm.WAN_KEYS) == Base(), "sans réglage propre : Emaki")
sig = sb.start_signature(1)
sb.chroma = {"steps": 20}
check(sb.start_signature(1) != sig and sb.needs_redraw(1), "Chroma changé : case à redessiner")
sb.chroma = {}
check(sb.start_signature(1) == sig, "signature d'avant sans réglage Chroma propre")
done_before = [i for i, p in enumerate(sq.Sequence.load(sb.film_path).plans) if p.done]
redone = sbm.redo_all(sb)
check(redone == done_before and not any(p.done for p in sq.Sequence.load(sb.film_path).plans), "tout à refaire")
data = sb.to_dict(); data.update(wan={"steps": "7", "bad": 1}, chroma=[], seed="12", keep_wan=False, resolution="640×640")
again = sbm.Storyboard.from_dict(data, sb.path)
check(again.wan == {"steps": 7} and again.chroma == {} and again.seed == 12 and not again.keep_wan, "relu : réglages")
data["cast"] = "three astronauts"
check(sbm.Storyboard.from_dict(data, sb.path).cast == "three astronauts", "relu : personnages")

print(f"{ok} ok, {fail} échec(s)")
sys.exit(1 if fail else 0)
