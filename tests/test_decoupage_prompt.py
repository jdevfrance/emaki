"""prompt_ia : cibles « decoupage » et « adaptation » (⑦) ; sequence.split_ollama_answer."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, _EMAKI)
import prompt_ia as p, sequence as sq
R = []
def ok(n, c): R.append((n, bool(c)))
ok("cibles", {"decoupage", "adaptation"} <= set(p.CORRECTION_TARGETS) and "decoupage.json" in p.DATA_FILES and "adaptation.json" in p.DATA_FILES)
d = p.load_data(tempfile.mkdtemp())
ok("consignes par défaut", d["decoupage_system"].startswith("You plan a short video sequence") and d["adaptation_system"].startswith("You adapt the shots"))
m = p.build_decoupage_message("Il marche puis s'assoit.", dict(seconds=20, plans=4), False)
ok("message créer : durée, plans, Départ", "about 20 seconds" in m and "exactly 4" in m and 'write the "Départ" line' in m and "<description>\nIl marche puis s'assoit.\n</description>" in m)
m2 = p.build_decoupage_message("x", {}, True)
ok("message créer : auto, image", "choose it from the description" in m2 and "The start image is attached" in m2)
m3 = p.build_adaptation_message("1 (5 s) : a", True)
ok("message adapter", "Adapt these shots to the attached start image" in m3 and "<shots>\n1 (5 s) : a\n</shots>" in m3)
ok("adapter sans image", "No start image could be attached" in p.build_adaptation_message("1 : a", False))
j = p.Job("m", "desc", correct=True, target="decoupage", sequence=dict(seconds=10), data=d, want_negative=True)
pay = j._payload()
ok("Job créer : consigne, options, sans négatif", pay["messages"][0]["content"] == d["decoupage_system"] and j.no_negative
   and not j.want_negative and j.options["num_predict"] >= 3000 and "about 10 seconds" in pay["messages"][1]["content"])
j2 = p.Job("m", "1 : a", correct=True, target="adaptation", data=d)
ok("Job adapter", j2._payload()["messages"][0]["content"] == d["adaptation_system"])
folder = Path(tempfile.mkdtemp())
(folder / "decoupage.json").write_text(json.dumps({"system_prompt": "Perso", "options": {"temperature": 0.9}}), encoding="utf-8")
d2 = p.load_data(folder)
ok("surcharge decoupage.json", d2["decoupage_system"] == "Perso" and d2["decoupage_options"]["temperature"] == 0.9
   and d2["decoupage_options"]["num_predict"] == p.DECOUPAGE_OPTIONS["num_predict"])
for name, prompt in (("decoupage.json", p.DECOUPAGE_PROMPT), ("adaptation.json", p.ADAPTATION_PROMPT)):
    tpl = json.loads((p.TEMPLATES_DIR / name).read_text(encoding="utf-8"))
    ok(f"modèle livré {name}", "\n".join(tpl["system_prompt"]) == prompt.rstrip() and tpl["_aide"])
t, notes = sq.split_ollama_answer("```text\n**Départ :** A photo\nFil conducteur : x\n\n1 (5 s) : a\n2 (2 s) : b\n```\n**NOTES:** première\n- seconde\n* troisième")
c = sq.read_plans_text(t)
ok("réponse : markdown retiré", c["start"] == "A photo" and c["thread"] == "x" and c["plans"] == [("a", 81), ("b", 33)])
ok("réponse : notes", notes == ["première", "seconde", "troisième"])
ok("réponse sans notes", sq.split_ollama_answer("1 : a")[1] == [] and sq.read_plans_text(sq.split_ollama_answer("1 : a")[0])["plans"] == [("a", None)])
mt = p.build_decoupage_message("x", dict(thread="Calme. Caméra : fixe"), False)
ok("message créer : fil actuel à compléter", "<current_thread>\nCalme. Caméra : fixe\n</current_thread>" in mt and "keep its intent" in mt)
ok("sans fil actuel : rien", "<current_thread>" not in p.build_decoupage_message("x", {}, False))
ok("consignes : règle de caméra dans le fil", "Caméra :" in p.DECOUPAGE_PROMPT and "FRAMING" in p.DECOUPAGE_PROMPT
   and "camera rule" in p.ADAPTATION_PROMPT and "KEEPING THE SUBJECT IN FRAME" in p.SEQUENCE_PROMPT)
ok("consignes : correction de la règle de l'utilisateur", "kept in its INTENT, but corrected" in p.DECOUPAGE_PROMPT
   and "⚠ Caméra :" in p.DECOUPAGE_PROMPT and "⚠ Caméra :" in p.ADAPTATION_PROMPT and "⚠ Caméra :" in p.SEQUENCE_PROMPT)
bad = [n for n, c in R if not c]
for n, c in R: print("OK  " if c else "ÉCHEC", n)
print(f"{len(R)-len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
