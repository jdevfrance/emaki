"""negatif_specifique.json : négatif propre à l'image écrit par « ✨ Corriger pour Chroma »."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
d = p.load_data(tempfile.mkdtemp())
ok("par défaut : activé, 15 termes, règles du code", d["specific_negative_enabled"] and d["specific_negative_max"] == 15
   and d["specific_negative_system"].startswith("SPECIFIC NEGATIVE"))
ok("fichier dans la liste des consignes, avec son aide", "negatif_specifique.json" in p.DATA_FILES and p.HELP["negatif_specifique.json"])
tpl = json.loads((p.TEMPLATES_DIR / "negatif_specifique.json").read_text(encoding="utf-8"))
ok("modèle livré identique au code", tpl == json.loads(json.dumps(p.default_files()["negatif_specifique.json"])) if hasattr(p, "default_files") else "max_terms" in tpl)
folder = Path(tempfile.mkdtemp())
(folder / "negatif_specifique.json").write_text(json.dumps({"enabled": False, "max_terms": 8, "system_prompt": ["SPECIFIC NEGATIVE x", "- règle"]}), encoding="utf-8")
d2 = p.load_data(folder)
ok("surcharge : enabled, max_terms, system_prompt (liste de lignes)", not d2["specific_negative_enabled"] and d2["specific_negative_max"] == 8
   and d2["specific_negative_system"] == "SPECIFIC NEGATIVE x\n- règle" and "negatif_specifique.json" in d2["used"])
(folder / "negatif_specifique.json").write_text(json.dumps({"max_terms": 0}), encoding="utf-8")
d3 = p.load_data(folder)
ok("max_terms invalide : fichier ignoré, avertissement", d3["specific_negative_max"] == 15 and any(w.startswith("negatif_specifique.json") for w in d3["warnings"]))
m = p.build_correction_message("un homme rasé", True, False, dict(current="beard", generic="bad hands", max_terms=12))
ok("message : demande, négatif actuel, générique, nombre de termes", "SPECIFIC NEGATIVE rules, at most 12 terms" in m
   and "<current_negative>\nbeard\n</current_negative>" in m and "<generic_negative>\nbad hands\n</generic_negative>" in m)
m = p.build_correction_message("un homme rasé", True, False, dict(current="", generic=""))
ok("message : négatif actuel vide, sans générique", "The current image negative is empty." in m and "There is no generic negative." in m
   and "at most 15 terms" in m)
ok("sans négatif spécifique : ancien message inchangé", p.build_correction_message("x", False) .endswith("Do not write a NEGATIVE block."))
job = p.Job("m", "un homme rasé", correct=True, target="chroma", data=d, specific_negative=dict(current="beard", generic="g"))
sysmsg = job._payload(False)["messages"][0]["content"]
ok("Job : négatif demandé, règles ajoutées après la consigne de correction", job.want_negative and job.specific["max_terms"] == 15
   and sysmsg.startswith(d["correction_system"][:40]) and sysmsg.rstrip().endswith(d["specific_negative_system"].rstrip()))
job = p.Job("m", "x", correct=True, target="chroma", data=d, no_negative=True, specific_negative=dict(current="", generic=""))
ok("Job CFG 1 : ni négatif ni règles", not job.want_negative and job.specific is None and "Do not write a NEGATIVE block." in job._payload(False)["messages"][1]["content"])
job = p.Job("m", "x", correct=True, target="chroma", data=d2, specific_negative=dict(current="", generic=""))
ok("Job enabled false : règles non ajoutées", job.specific is None and "SPECIFIC NEGATIVE x" not in job._payload(False)["messages"][0]["content"])
job = p.Job("m", "x", correct=True, target="i2v", data=d, specific_negative=dict(current="", generic=""))
ok("Job Wan (⑤ ⑥) : pas concerné", job.specific is None)
r = p.parse_correction("PROMPT:\nA photo.\n\nNEGATIVE:\nbeard, stubble, studio lighting\n\nNOTES:\n- rien à corriger\n")
ok("lecture de la réponse : négatif", r["negative"] == "beard, stubble, studio lighting")
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
