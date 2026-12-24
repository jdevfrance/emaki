"""Amélioration d'après l'image : moteur (prompt_ia)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, tempfile
sys.path.insert(0, _EMAKI)
import prompt_ia as p
from PIL import Image
R = []
def ok(n, c): R.append((n, bool(c)))
img = tempfile.mktemp(suffix=".png"); Image.new("RGB", (1024, 1024), "gray").save(img)
code = p.load_data(tempfile.mkdtemp())
ok("consigne par défaut", code["improve_system"].startswith("You improve a prompt") and code["improve_options"]["temperature"] == 0.4)
ok("consigne : comparer sans inventer, garder l'intention, conseils", all(k in p.IMPROVE_PROMPT for k in ("never invent", "Keep the intention", "ADVICE", "ISSUES")))
d = tempfile.mkdtemp(); p.export_defaults(d)
ok("amelioration.json exporté, modèle livré à jour", os.path.isfile(f"{d}/amelioration.json") and not p.templates_up_to_date())
json.dump({"system_prompt": ["Perso."], "options": {"temperature": 0.2}}, open(f"{d}/amelioration.json", "w", encoding="utf-8"))
data = p.load_data(d)
ok("surcharge amelioration.json", data["improve_system"] == "Perso." and data["improve_options"]["temperature"] == 0.2 and data["improve_options"]["num_ctx"] == 8192 and "amelioration.json" in data["used"])
open(f"{d}/amelioration.json", "w").write("{cassé")
ok("amelioration.json fautif ignoré, signalé", any(w.startswith("amelioration.json") for w in p.load_data(d)["warnings"]))
j = p.Job("m", "A photo of a man.", image_path=img, correct=True, target="improve", data=code, negative="blurry", remark="les pieds sont coupés", want_negative=True)
pl = j._payload(); msg = pl["messages"][1]
ok("payload : consigne d'amélioration, image jointe", pl["messages"][0]["content"] == code["improve_system"] and len(msg["images"]) == 1)
ok("payload : prompt, négatif actuel, remarque prioritaire", "<prompt>\nA photo of a man.\n</prompt>" in msg["content"] and "<current_negative>\nblurry" in msg["content"] and "User remark (in French, it has priority): les pieds sont coupés" in msg["content"])
ok("payload : négatif demandé, réglages d'amélioration", "Also write a NEGATIVE block." in msg["content"] and pl["options"]["temperature"] == 0.4)
ok("payload : pas de mesure du cadrage, pas de style", j.style is None and not j.studio)
m2 = p.Job("m", "x", image_path=img, correct=True, target="improve", data=code, no_negative=True, want_negative=True)._payload()["messages"][1]["content"]
ok("CFG 1 : sans négatif, négations réécrites", "without a negative prompt (CFG 1)" in m2 and "Also write a NEGATIVE" not in m2)
m3 = p.Job("m", "x", image_path=img, correct=True, target="improve", data=code)._payload()["messages"][1]["content"]
ok("sans remarque : le modèle cherche lui-même", "No remark from the user: find the problems yourself." in m3)
r = p.parse_improve("PROMPT:\nA better photo.\n\nNEGATIVE:\nblurry, cropped feet\n\nISSUES:\n- pieds coupés\n- peau plastique\n\nADVICE:\n- monter le CFG\n")
ok("lecture : prompt, négatif, écarts, conseils", r == dict(prompt="A better photo.", negative="blurry, cropped feet", issues=["pieds coupés", "peau plastique"], advice=["monter le CFG"]))
ok("lecture : « aucun » conseil retiré", p.parse_improve("PROMPT:\nA.\nISSUES:\n- aucun écart visible\nADVICE:\n- aucun")["advice"] == [])
ok("lecture tolérante (markdown)", p.parse_improve("**PROMPT:** A.\n**ISSUES:**\n- x")["issues"] == ["x"])
ok("parse() inchangé avec ISSUES/ADVICE", p.parse("PROMPT:\nA.\n\nISSUES:\n- x\nADVICE:\n- y")["prompt"] == "A.")
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
