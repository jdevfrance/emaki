"""Correction ✨ : remise en ordre des phrases par catégorie (Chroma et Wan)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, tempfile, json
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
c = p.CORRECTION_PROMPT; w = p.WAN_CORRECTION_PROMPT
ok("Chroma : remise en ordre même pour un prompt en phrases", "Reorder by category, even when the prompt is already written in sentences" in c)
ok("Chroma : phrase ajoutée à la fin → sa catégorie", "a sentence added at the end" in c and "moves to its category" in c)
ok("Chroma : « déjà bien écrit » seulement si déjà dans l'ordre", "already in the right order, return it unchanged" in c)
ok("Chroma : contradiction → la plus récente gagne", "keep the later one" in c and "keep the first one" not in c)
ok("Chroma : ordre complet (vêtements, cadrage)", "pose, body and nudity, clothing, setting, lighting, camera and crop, rendering" in c and "shot type" in c)
ok("Wan : remise en ordre même en phrases, actions dans l'ordre du temps", "Reorder even when the prompt is already written in sentences" in w and "actions keep their order in time" in w)
ok("Wan : « déjà bien écrit » seulement si déjà dans l'ordre", "already in the right order, return it unchanged" in w)
msg = p.build_correction_message("homme assis. La lumière vient de la gauche.", True)
ok("message Chroma : règle de remise en ordre", p.REORDER_CORRECTION in msg and msg.index(p.REORDER_CORRECTION) < msg.index("<prompt>"))
ok("message Wan : règle de remise en ordre", p.REORDER_WAN in p.build_wan_correction_message("il sourit. zoom avant.", False, "i2v", 5, True))
d = tempfile.mkdtemp()
json.dump({"system_prompt": ["Ma consigne de correction perso."]}, open(f"{d}/correction.json", "w", encoding="utf-8"))
data = p.load_data(d)
m = p.Job("m", "x", correct=True, data=data)._payload()["messages"]
ok("correction.json personnalisé : la règle part quand même (message)", m[0]["content"] == "Ma consigne de correction perso." and p.REORDER_CORRECTION in m[1]["content"])
json.dump({"system_prompt": ["Ma consigne Wan perso."]}, open(f"{d}/correction_wan.json", "w", encoding="utf-8"))
m = p.Job("m", "x", correct=True, target="i2v", data=p.load_data(d))._payload()["messages"]
ok("correction_wan.json personnalisé : la règle part quand même", p.REORDER_WAN in m[1]["content"])
ok("modèles livrés à jour", not p.templates_up_to_date())
for n, cc in R: print(("OK    " if cc else "ÉCHEC ") + n)
print(f"{sum(cc for _, cc in R)}/{len(R)}")
