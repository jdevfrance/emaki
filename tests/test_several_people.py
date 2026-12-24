"""Plusieurs personnes : section de la consigne, surcharge, cadrage du groupe, corrections."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os, sys, tempfile
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
code = p.load_data(tempfile.mkdtemp())
f = code["system_full"]
ok("section « SEVERAL PEOPLE » dans la consigne par défaut", "SEVERAL PEOPLE" in f and "whose hand rests on which part of whose body" in f)
ok("placée avant le format de réponse et les styles", f.index("SEVERAL PEOPLE") < f.index("OUTPUT FORMAT") < f.index("STYLE PRESETS"))
ok("règles clés : étiquette, une personne à la fois, contact, non sexuel, négatif", all(k in p.SEVERAL_PEOPLE for k in ("distinct label", "his or her own sentences", "points of contact", "non-sexual", "merged bodies")))
d = tempfile.mkdtemp()
json.dump({"system_prompt": ["Ma consigne perso.", "OUTPUT FORMAT", "PROMPT: ..."]}, open(f"{d}/system.json", "w", encoding="utf-8"))
data = p.load_data(d)
ok("system.json perso sans « several_people » : section ajoutée quand même", data["system_full"].startswith("Ma consigne perso.") and "SEVERAL PEOPLE" in data["system_full"] and data["system_full"].index("SEVERAL PEOPLE") < data["system_full"].index("OUTPUT FORMAT"))
json.dump({"system_prompt": ["Ma consigne perso."], "several_people": []}, open(f"{d}/system.json", "w", encoding="utf-8"))
ok("« several_people » : [] → aucune section", "SEVERAL PEOPLE" not in p.load_data(d)["system_full"])
json.dump({"several_people": ["MES REGLES GROUPE"]}, open(f"{d}/system.json", "w", encoding="utf-8"))
data = p.load_data(d)
ok("« several_people » personnalisée, consigne du code gardée", "MES REGLES GROUPE" in data["system_full"] and "SEVERAL PEOPLE" not in data["system_full"] and data["system"] == p.SYSTEM_BASE)
ok("modèle livré system.json : clé several_people", "several_people" in json.load(open(_os.path.join(_EMAKI, "templates/prompt_ia/system.json"), encoding="utf-8")) and not p.templates_up_to_date())
fr = dict(bottom_edge_cuts_body_at="knees", subject_position="right", camera_angle="eye level")
ok("cadrage d'un groupe : nombre de personnes et position du groupe", p.framing_sentence(dict(fr, people=3)).startswith("3 people in the frame") and "group on the right" in p.framing_sentence(dict(fr, people=3)))
ok("cadrage d'une personne : inchangé", "people" not in p.framing_sentence(dict(fr, people=1)) and "subject on the right" in p.framing_sentence(dict(fr, people=1)))
ok("cadrage : valeur « people » absente ou bizarre sans effet", "people" not in p.framing_sentence(dict(fr)) and "people" not in p.framing_sentence(dict(fr, people=True)))
ok("question du cadrage : personne la plus proche + groupe", "closest to the camera" in p.FRAMING_QUESTION and "group" in p.FRAMING_QUESTION)
ok("correction Chroma : règle plusieurs personnes dans le message", p.SEVERAL_PEOPLE_CORRECTION in p.build_correction_message("deux hommes", True))
ok("correction Wan : règle plusieurs personnes dans le message", p.SEVERAL_PEOPLE_WAN in p.build_wan_correction_message("ils s'enlacent", False, "i2v", 5, True))
custom = dict(code, correction_system="Perso.")
msg = p.Job("m", "deux femmes", correct=True, data=custom)._payload()["messages"][1]["content"]
ok("règle gardée avec un correction.json personnalisé", p.SEVERAL_PEOPLE_CORRECTION in msg)
ok("mode brut : une ligne plusieurs personnes", "Several people: describe each one in separate sentences" in p.chroma_only_system())
msgs = p.Job("m", "deux hommes s'enlacent", data=code)._payload()["messages"]
ok("onglet ✍ : la section part dans la consigne envoyée", "SEVERAL PEOPLE" in msgs[0]["content"])
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
