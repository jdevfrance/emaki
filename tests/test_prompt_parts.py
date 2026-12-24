"""Prompts par catégories (prompt_parts.py) : ordre, étiquettes, texte du modèle, consignes d'Ollama."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.path.insert(0, _EMAKI)
import prompt_parts as pp, prompt_ia, sequence
R = []
def ok(n, c): R.append((n, bool(c)))

ok("ordre Chroma", pp.tags("chroma") == ["MEDIUM", "ARRANGEMENT", "PERSON", "FACE", "POSE", "ACTION", "BODY",
                                          "CLOTHING", "OBJECTS", "SETTING", "LIGHTING", "CAMERA", "RENDERING", "FREE"])
ok("ordre Wan", pp.tags("wan") == ["SUBJECT", "PERSON", "ACTION", "OBJECTS", "SECONDARY", "CAMERA", "ENDING", "MOOD",
                                    "FREE"])
p = pp.PromptParts("chroma", {"LIGHTING": "soft light", "MEDIUM": "A photo of a man"}, ["The man on the left smiles"])
ok("texte du modèle : ordre de lecture, ponctuation", p.join() == "A photo of a man. The man on the left smiles. soft light")
ok("forme étiquetée", p.labeled() == "[MEDIUM] A photo of a man\n[PERSON 1] The man on the left smiles\n[LIGHTING] soft light")
ok("aller-retour", pp.parse(p.labeled()).labeled() == p.labeled())
ok("libellés français relus", pp.parse(p.display()).labeled() == p.labeled() and "[Lumière]" in p.display())
ok("sans étiquette : texte libre", pp.parse("just text").values["FREE"] == "just text" and pp.plain("just text") == "just text")
ok("étiquettes en ligne", pp.parse("[SETTING] a beach [CAMERA] eye level").values["CAMERA"] == "eye level")
ok("markdown et autres noms", pp.parse("**[Light]** hard sun\n[BACKGROUND] wall\n[PROPS] a glass").values
   == {**pp.PromptParts().values, "LIGHTING": "hard sun", "SETTING": "wall", "OBJECTS": "a glass"})
ok("texte avant la 1re étiquette : libre", pp.parse("intro [POSE] standing").values["FREE"] == "intro")
ok("crochets ordinaires gardés", "[sic]" in pp.parse("[POSE] he says [sic] hello").values["POSE"])
w = pp.parse("[MEDIUM] photo of a man [SETTING] a beach [LIGHTING] sunset", "wan")
ok("Chroma lu dans Wan : rangé au plus proche", w.values["SUBJECT"] == "photo of a man" and w.values["MOOD"] == "sunset"
   and w.values["FREE"] == "a beach")
ok("plain d'un texte étiqueté", pp.plain("[ACTION] he walks [CAMERA] static") == "he walks. static")
ok("devine le modèle", pp.guess_scheme("[SUBJECT] x [ENDING] y") == "wan" and pp.guess_scheme("[FACE] x") == "chroma")
ok("personnes numérotées", pp.parse("[PERSON 2] b [PERSON 1] a").persons == ["a", "b"])

# étiquettes écrites autrement par les modèles locaux
for label, form in (("MEDIUM:", "MEDIUM: A photo.\nLIGHTING: Soft."), ("**MEDIUM:**", "**MEDIUM:** A photo.\n**LIGHTING:** Soft."),
                    ("**Medium**:", "**Medium**: A photo.\n- **Lighting**: Soft."), ("### MEDIUM", "### MEDIUM\nA photo.\n### LIGHTING\nSoft.")):
    r = pp.parse(prompt_ia.parse("PROMPT:\n" + form + "\n\nNEGATIVE:\nx")["prompt"])
    ok(f"forme {label} reconnue", r.values["MEDIUM"] == "A photo." and r.values["LIGHTING"] == "Soft." and not r.values["FREE"])
ok("PERSON 2: reconnu", pp.parse("PERSON 1: a\nPERSON 2: b").persons == ["a", "b"])
ok("prose : pas d'étiquette inventée", pp.parse("A man walks. Light falls from the left: soft.").values["FREE"]
   == "A man walks. Light falls from the left: soft.")
ok("« Note: » inconnu : texte", pp.parse("Note: keep it simple.").values["FREE"] == "Note: keep it simple.")

# toutes les réponses d'Ollama, toutes les formes d'étiquettes (2026.12.22-3)
FORMS = {
 "[X]": lambda a: "\n".join(f"[{t}] {v}" for t, v in a),
 "X:": lambda a: "\n".join(f"{t}: {v}" for t, v in a),
 "**X:**": lambda a: "\n".join(f"**{t}:** {v}" for t, v in a),
 "### X": lambda a: "\n".join(f"### {t}\n{v}" for t, v in a),
 "en ligne": lambda a: " ".join(f"{t}: {v}" for t, v in a),
}
CH = (("MEDIUM", "A photo of a man."), ("POSE", "He stands."), ("LIGHTING", "Soft light."))
WN = (("SUBJECT", "The man."), ("ACTION", "He walks."), ("CAMERA", "Static camera."))
def full(text, scheme):
    parts = pp.parse(text, scheme)
    return sum(1 for t, v in parts.values.items() if v and t != "FREE") == 3 and not parts.values["FREE"]
for name, form in FORMS.items():
    ok(f"{name} : ✍ Prompt IA", full(prompt_ia.parse(f"PROMPT:\n{form(CH)}\n\nNEGATIVE:\nx")["prompt"], "chroma"))
    ok(f"{name} : ✨ Corriger (Chroma)", full(prompt_ia.parse_correction(f"PROMPT:\n{form(CH)}\n\nNOTES:\n- a")["prompt"], "chroma"))
    ok(f"{name} : ✨ Corriger (Wan, plans de ⑦)", full(prompt_ia.parse_correction(f"PROMPT:\n{form(WN)}\n\nNOTES:\n- a")["prompt"], "wan"))
    ok(f"{name} : 🔁 Améliorer", full(prompt_ia.parse_improve(f"PROMPT:\n{form(CH)}\n\nISSUES:\n- a")["prompt"], "chroma"))
    plans = sequence.read_plans_text(f"1 (5 s) :\n{form(WN)}\n2 (3 s) : {form(WN) if name == 'en ligne' else ''}", 16)["plans"]
    ok(f"{name} : ⑦ Créer / Adapter", full(plans[0][0], "wan"))
r = sequence.read_plans_text("Fil conducteur : Un homme.\nCaméra : plan moyen ; il reste au centre.\n\n1 (5 s) : SUBJECT: A.\n# note\n", 16)
ok("fil conducteur et sa règle de caméra intacts", sequence.split_camera(r["thread"]) == ("Un homme.", "plan moyen ; il reste au centre.")
   and r["plans"][0][0] == "[SUBJECT] A.")
ok("phrases ordinaires intactes", pp.normalize_labels("Light falls from the left: soft. At 10:30.") == "Light falls from the left: soft. At 10:30.")

# consignes d'Ollama : réponse par cases
ok("règle Chroma", "[MEDIUM]" in prompt_ia.parts_rule("generate") and "[OBJECTS]" in prompt_ia.parts_rule("chroma")
   and "[PERSON n]" in prompt_ia.parts_rule("improve"))
ok("règle Wan", "[ENDING]" in prompt_ia.parts_rule("i2v") and "[SUBJECT]" in prompt_ia.parts_rule("sequence"))
ok("règle plans", "in each plan line" in prompt_ia.parts_rule("decoupage"))
job = prompt_ia.Job("m", "un homme")
ok("message Prompt IA : mise en page", "PROMPT LAYOUT" in job._payload()["messages"][1]["content"])
job = prompt_ia.Job("m", "[ACTION] walks", correct=True, target="i2v")
ok("message correction Wan : mise en page", "[ENDING]" in job._payload()["messages"][1]["content"])
ok("mode brut : pas de mise en page", "LAYOUT" not in prompt_ia.Job("m", "x", raw=True)._payload()["messages"][1]["content"])
ok("ordre de la consigne : action et objets", "3b. Action and interaction" in prompt_ia.SYSTEM_PROMPT
   and "5b. Objects" in prompt_ia.SYSTEM_PROMPT)
ok("remise en ordre Wan", "moving objects" in prompt_ia.REORDER_WAN and "end of the shot" in prompt_ia.REORDER_WAN)
parsed = prompt_ia.parse("PROMPT:\n[MEDIUM] A photo.\n[LIGHTING] Soft.\n\nNEGATIVE:\nblurry")
ok("réponse d'Ollama : prompt étiqueté gardé", pp.parse(parsed["prompt"]).values["LIGHTING"] == "Soft."
   and parsed["negative"] == "blurry")

# séquence : Wan reçoit le texte sans étiquette, plans.txt garde les cases
import tempfile, os
folder = tempfile.mkdtemp()
seq = sequence.Sequence(name="t", folder=folder)
open(os.path.join(folder, sequence.START), "wb").write(b"x")
seq.start_mode, seq.start_prompt, seq.start_image_prompt = "prompt", "[MEDIUM] a man", "a man"
ok("départ inchangé si seul le rangement change", not seq.start_prompt_changed())
seq.plans = [sequence.Plan(prompt="[ACTION] he walks [CAMERA] static", frames=81)]
txt = sequence.plans_to_text(seq)
back = sequence.read_plans_text(txt, 16)
ok("plans.txt : cases gardées", back["plans"][0][0] == "[ACTION] he walks [CAMERA] static")

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
sys.exit(0 if all(c for _, c in R) else 1)
