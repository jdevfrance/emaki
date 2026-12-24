"""prompt_ia : cible « sequence » (⑦) : consigne, message, surcharge sequence.json, sans négatif."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
ok("cible connue", "sequence" in p.CORRECTION_TARGETS and "sequence.json" in p.DATA_FILES)
d = p.load_data(tempfile.mkdtemp())
ok("consigne par défaut", d["sequence_system"].startswith("You improve the prompt of ONE shot") and d["sequence_options"])
m = p.build_sequence_message("il s'assoit", dict(thread="Plage à l'aube", previous=["il marche", ""], index=1, total=3), 2.0625, True)
ok("message : rang, durée, image, fil, plans précédents", "shot 2 of 3" in m and "about 2.1 seconds" in m
   and "last frame of the previous shot" in m and "<thread>\nPlage à l'aube\n</thread>" in m and "Shot 1: il marche" in m
   and "Shot 2:" not in m and "<prompt>\nil s'assoit\n</prompt>" in m)
m1 = p.build_sequence_message("x", dict(index=0, total=1), None, True)
ok("plan 1 : image de départ, sans fil ni plans", "start image of the sequence" in m1 and "<thread>" not in m1 and "<previous_shots>" not in m1)
ok("sans image", "No start frame" in p.build_sequence_message("x", None, 5, False))
ok("sans négatif (CFG 1)", p.NO_NEGATIVE_RULE in m)
j = p.Job("m", "il s'assoit", image_path=None, correct=True, target="sequence", want_negative=True, seconds=5,
          sequence=dict(thread="T", previous=["a"], index=1, total=2), data=d)
ok("Job : jamais de négatif", j.no_negative and not j.want_negative and j.options == d["sequence_options"])
pay = j._payload()
ok("payload : consigne et message", pay["messages"][0]["content"] == d["sequence_system"]
   and "shot 2 of 2" in pay["messages"][1]["content"])
folder = Path(tempfile.mkdtemp())
(folder / "sequence.json").write_text(json.dumps({"system_prompt": ["Perso", "séquence"], "options": {"temperature": 0.1}}), encoding="utf-8")
d2 = p.load_data(folder)
ok("surcharge sequence.json", d2["sequence_system"] == "Perso\nséquence" and d2["sequence_options"]["temperature"] == 0.1
   and d2["sequence_options"]["num_ctx"] == p.SEQUENCE_OPTIONS["num_ctx"] and "sequence.json" in d2["used"])
(folder / "sequence.json").write_text(json.dumps({"system_prompt": ""}), encoding="utf-8")
d3 = p.load_data(folder)
ok("surcharge invalide ignorée", d3["sequence_system"] == p.SEQUENCE_PROMPT.rstrip() and d3["warnings"])
tpl = json.loads((p.TEMPLATES_DIR / "sequence.json").read_text(encoding="utf-8"))
ok("modèle livré à jour", "\n".join(tpl["system_prompt"]) == p.SEQUENCE_PROMPT.rstrip() and tpl["_aide"])
r = p.parse_correction("PROMPT:\nThe man sits.\n\nNOTES:\n- raccord précisé")
ok("réponse lue", r["prompt"] == "The man sits." and r["notes"] == ["raccord précisé"])
bad = [n for n, c in R if not c]
for n, c in R: print("OK  " if c else "ÉCHEC", n)
print(f"{len(R)-len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
