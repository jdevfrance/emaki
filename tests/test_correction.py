"""Correction de prompt pour Chroma : moteur (prompt_ia), sans interface."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, tempfile, threading, time, subprocess
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))

code = p.load_data(tempfile.mkdtemp())
ok("consigne de correction par défaut", code["correction_system"].startswith("You correct prompts") and code["correction_negative"])
ok("réglages de correction (température basse)", code["correction_options"]["temperature"] == 0.3)
d = tempfile.mkdtemp(); p.export_defaults(d)
ok("correction.json exporté", os.path.isfile(f"{d}/correction.json"))
ok("export = valeurs du code", p.load_data(d)["correction_system"] == code["correction_system"])
ok("modèle livré à jour", not p.templates_up_to_date())
c = json.load(open(f"{d}/correction.json", encoding="utf-8"))
c["system_prompt"] = ["Custom correction."]; c["options"] = {"temperature": 0.1}; c["propose_negative"] = False
json.dump(c, open(f"{d}/correction.json", "w", encoding="utf-8"))
data = p.load_data(d)
ok("surcharge correction.json appliquée", data["correction_system"] == "Custom correction." and data["correction_options"]["temperature"] == 0.1
   and data["correction_options"]["num_ctx"] == 8192 and data["correction_negative"] is False and "correction.json" in data["used"])
open(f"{d}/correction.json", "w").write('{"system_prompt": ""}')
data = p.load_data(d)
ok("correction.json fautif ignoré, signalé", data["correction_system"] == code["correction_system"] and any(w.startswith("correction.json") for w in data["warnings"]))
ok("autres fichiers non touchés", data["system_full"] == code["system_full"])

# message et payload
j = p.Job("m", "(masterpiece:1.2), homme nu, plage", correct=True, want_negative=True, think=False, data=code, raw=True,
          image_path="/x.png", style="MAPPLETHORPE", studio=True)
pl = j._payload()
ok("payload : consigne de correction", pl["messages"][0]["content"] == code["correction_system"] and len(pl["messages"]) == 2)
ok("payload : prompt entre balises", "<prompt>\n(masterpiece:1.2), homme nu, plage\n</prompt>" in pl["messages"][1]["content"])
ok("payload : négatif demandé", "also write a NEGATIVE block" in pl["messages"][1]["content"])
ok("payload : ni image, ni style, ni mode brut", "images" not in pl["messages"][1] and not j.raw and j.style is None)
ok("payload : options de correction", pl["options"]["temperature"] == 0.3 and pl["think"] is False)
j2 = p.Job("m", "x", correct=True, want_negative=False, think=True, data=code)
pl2 = j2._payload()
ok("négatif non demandé", "Do not write a NEGATIVE block" in pl2["messages"][1]["content"])
ok("réflexion : contexte élargi", pl2["think"] is True and pl2["options"]["num_predict"] >= 8000)
try:
    p.Job("m", "   ", correct=True).run(); ok("prompt vide refusé", False)
except p.PromptIAError as e:
    ok("prompt vide refusé", "rien à corriger" in str(e))

# lecture
r = p.parse_correction("PROMPT:\nA photo of a man.\n\nNEGATIVE:\nblurry, text\n\nNOTES:\n- traduit en anglais\n• poids retirés\n")
ok("lecture prompt/négatif/notes", r == dict(prompt="A photo of a man.", negative="blurry, text", notes=["traduit en anglais", "poids retirés"]))
r = p.parse_correction("**PROMPT:** A photo.\n**NOTES:**\n- rien à corriger")
ok("lecture tolérante (markdown, sans négatif)", r["prompt"] == "A photo." and r["negative"] == "" and r["notes"] == ["rien à corriger"])
ok("lecture : sans en-tête", p.parse_correction("A photo of a man.")["prompt"] == "A photo of a man.")
ok("parse() inchangé avec NOTES", p.parse("PROMPT:\nA.\n\nNOTES:\n- x")["prompt"] == "A.")

# différences
rm, add = p.word_diff("a man, 8k, beach", "A man on a beach.")
ok("diff : mots retirés", [("a man, 8k, beach"[s:e]) for s, e in rm] == ["8k,"])
ok("diff : mots ajoutés", [("A man on a beach."[s:e]) for s, e in add] == ["on a"])
ok("diff : identique (casse/ponctuation)", p.word_diff("A man.", "a man") == ([], []))

# sans Ollama : erreur claire, pas de plantage
os.environ["OLLAMA_HOST"] = "127.0.0.1:59999"
try:
    p.Job("m", "x", correct=True).run(); ok("sans Ollama : erreur claire", False)
except p.PromptIAError as e:
    ok("sans Ollama : erreur claire", "Ollama" in str(e))

# avec le faux Ollama
srv = subprocess.Popen([sys.executable, _os.path.join(_TESTS, "fake_ollama.py")]); time.sleep(1)
try:
    os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
    j = p.Job(p.DEFAULT_MODEL, "homme nu plage coucher de soleil", correct=True, want_negative=True, think=True)
    text = j.run()
    r = p.parse_correction(text)
    ok("faux Ollama : prompt corrigé", r["prompt"].startswith("A color photograph") and r["negative"] and len(r["notes"]) == 3)
    ok("faux Ollama : réflexion reçue à part", "Let me look" in j.thinking and "Let me" not in r["prompt"])
    out = subprocess.run([sys.executable, _os.path.join(_EMAKI, "prompt_ia.py"), "--corriger", "homme", "nu"], capture_output=True, text=True,
                         env=dict(os.environ, OLLAMA_HOST="127.0.0.1:51234"))
    ok("ligne de commande --corriger", '"notes"' in out.stdout and "A color photograph" in out.stdout)
finally:
    srv.terminate()
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
