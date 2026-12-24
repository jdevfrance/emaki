"""Correction de prompt vidéo pour Wan : moteur (prompt_ia), sans interface."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, tempfile, time, subprocess
sys.path.insert(0, _EMAKI)
import prompt_ia as p
from PIL import Image
R = []
def ok(n, c): R.append((n, bool(c)))
img = tempfile.mktemp(suffix=".png"); Image.new("RGB", (832, 480), "gray").save(img)
code = p.load_data(tempfile.mkdtemp())
ok("consigne Wan par défaut", code["wan_correction_system"].startswith("You correct prompts for Wan") and code["wan_correction_negative"])
ok("consigne Chroma inchangée", code["correction_system"].startswith("You correct prompts for Chroma1-HD"))
d = tempfile.mkdtemp(); p.export_defaults(d)
ok("correction_wan.json exporté", os.path.isfile(f"{d}/correction_wan.json"))
ok("modèles livrés à jour", not p.templates_up_to_date())
c = json.load(open(f"{d}/correction_wan.json", encoding="utf-8"))
c["system_prompt"] = ["Wan custom."]; c["options"] = {"temperature": 0.2}; c["propose_negative"] = False
json.dump(c, open(f"{d}/correction_wan.json", "w", encoding="utf-8"))
data = p.load_data(d)
ok("surcharge correction_wan.json", data["wan_correction_system"] == "Wan custom." and data["wan_correction_options"]["temperature"] == 0.2
   and data["wan_correction_negative"] is False and data["correction_system"] == code["correction_system"])
open(f"{d}/correction_wan.json", "w").write("{pas du json")
data = p.load_data(d)
ok("correction_wan.json fautif ignoré, signalé", data["wan_correction_system"] == code["wan_correction_system"] and any(w.startswith("correction_wan.json") for w in data["warnings"]))

j = p.Job("m", "il tourne la tête", image_path=img, correct=True, want_negative=True, target="i2v", seconds=81 / 16, data=code)
pl = j._payload()
msg = pl["messages"][1]
ok("i2v : consigne Wan", pl["messages"][0]["content"] == code["wan_correction_system"])
ok("i2v : image de départ jointe", len(msg.get("images", [])) == 1)
ok("i2v : durée et image annoncées", "about 5.1 seconds" in msg["content"] and "start image (first frame" in msg["content"])
ok("i2v : prompt entre balises + négatif demandé", "<prompt>\nil tourne la tête\n</prompt>" in msg["content"] and "NEGATIVE block for" in msg["content"])
j = p.Job("m", "chante", image_path=img, correct=True, target="s2v", seconds=10, data=code)
msg = j._payload()["messages"][1]["content"]
ok("s2v : son → vidéo, segments", "driven by a sound" in msg and "5-second segments" in msg and "Do not write a NEGATIVE" in msg)
j = p.Job("m", "x", correct=True, target="i2v", data=code)
msg = j._payload()["messages"][1]
ok("sans image : annoncé, rien joint", "No start image" in msg["content"] and "images" not in msg)
j = p.Job("m", "x", image_path=img, correct=True, target="chroma", data=code)
ok("Chroma : jamais d'image", "images" not in j._payload()["messages"][1])
ok("cible inconnue → Chroma", p.Job("m", "x", correct=True, target="zzz", data=code).target == "chroma")

j = p.Job("m", "il tourne la tête, pas de flou, sans mouvement de caméra", image_path=img, correct=True, want_negative=True,
          target="i2v", seconds=5, data=code, no_negative=True)
msg = j._payload()["messages"][1]["content"]
ok("Wan AIO (CFG 1) : pas de négatif demandé", not j.want_negative and "also write a NEGATIVE" not in msg and "Do not write a NEGATIVE" in msg)
ok("Wan AIO (CFG 1) : négations réécrites en positif", "without a negative prompt (CFG 1)" in msg and "the camera stays still" in msg)
j = p.Job("m", "chat, no blur", correct=True, want_negative=True, data=code, no_negative=True)
msg = j._payload()["messages"][1]["content"]
ok("Chroma Flash (CFG 1) : même règle", "without a negative prompt" in msg and not j.want_negative)
custom = dict(code, wan_correction_system="Wan custom.")
msg = p.Job("m", "x", correct=True, target="i2v", data=custom, no_negative=True)._payload()["messages"][1]["content"]
ok("règle CFG 1 gardée avec une consigne personnalisée", "without a negative prompt" in msg)
ok("CFG > 1 : règle absente", "without a negative" not in p.Job("m", "x", correct=True, target="i2v", data=code)._payload()["messages"][1]["content"])
srv = subprocess.Popen([sys.executable, _os.path.join(_TESTS, "fake_ollama.py")]); time.sleep(1)
ok("détection : message Multimodal", p.no_vision_error("Multimodal data provided, but model does not support multimodal requests."))
ok("détection : anciens messages image", p.no_vision_error("this model does not support images") and p.no_vision_error("this model is missing data required for image input"))
ok("détection : autre erreur ignorée", not p.no_vision_error("model 'x' not found") and not p.no_vision_error("out of memory"))
try:
    os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
    logs = []
    j = p.Job(p.DEFAULT_MODEL, "elle tourne la tête", image_path=img, correct=True, want_negative=True, target="i2v", seconds=5, think=True)
    r = p.parse_correction(j.run(log=logs.append))
    ok("faux Ollama : prompt Wan", r["prompt"].startswith("The man slowly turns") and "static image" in r["negative"])
    ok("faux Ollama : alerte ⚠ lue", any(n.startswith("⚠") for n in r["notes"]))
    ok("pas de mesure du cadrage en correction", not any("adrage" in l for l in logs))
    logs = []
    j = p.Job("novision:latest", "elle tourne la tête", image_path=img, correct=True, target="i2v")
    r = p.parse_correction(j.run(log=logs.append))
    ok("modèle sans vision : nouvel essai sans l'image", r["prompt"] and any("ne lit pas les images" in l for l in logs) and j.image_path is None)
    logs = []
    j = p.Job("novision2:latest", "elle tourne la tête", image_path=img, correct=True, target="i2v")
    r = p.parse_correction(j.run(log=logs.append))
    ok("message « Multimodal… » : nouvel essai sans l'image", r["prompt"] and any("ne lit pas les images" in l for l in logs) and j.image_path is None)
    try:
        p.Job("novision2:latest", "un homme marche", image_path=img).run(log=lambda m: None)
        ok("Prompt IA avec photo, modèle sans vision : erreur claire", False)
    except p.PromptIAError as e:
        ok("Prompt IA avec photo, modèle sans vision : erreur claire", "ne lit pas les images" in str(e) and "Multimodal" not in str(e))
    out = subprocess.run([sys.executable, _os.path.join(_EMAKI, "prompt_ia.py"), "--corriger-wan", "il", "sourit"], capture_output=True, text=True)
    ok("ligne de commande --corriger-wan", "The man slowly" in out.stdout and '"notes"' in out.stdout)
finally:
    srv.terminate()
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
