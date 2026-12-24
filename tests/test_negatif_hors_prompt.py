"""Les mots du prompt négatif ne passent jamais dans le prompt positif envoyé aux modèles.

prompt_parts.split_negative / guard, réponses d'Ollama (prompt_ia.parse), Storyboard (parse_analysis), textes de
plans de ⑦ (read_plans_text), cases (parse/plain), et appel de guard par les 4 moteurs (Chroma, SDXL, Wan, S2V)
avant tout calcul. Plus l'ancrage du médium du constructeur (« not an illustration » retiré).
"""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, dataclasses
sys.path.insert(0, _EMAKI)
import prompt_parts as pp
import prompt_ia
import storyboard
import sequence

R = []
def ok(n, cond, detail=""):
    R.append((n, bool(cond)))
    if not cond and detail:
        print("   ", detail)

NEG = ("blurry", "watermark")
def clean(text):
    low = text.lower()
    return not any(w in low for w in NEG) and "negati" not in low and "négati" not in low

# --- split_negative : toutes les formes rencontrées -------------------------------------------------------
FORMS = {
    "dans la ligne": "A cat on a sofa. Negative prompt: blurry, watermark",
    "français": "A cat on a sofa.\n\nNÉGATIF :\nblurry, watermark",
    "prompt négatif": "A cat on a sofa.\nPrompt négatif : blurry, watermark",
    "parenthèse": "A cat on a sofa.\n\nNegative prompt (Chroma):\nblurry, watermark",
    "tiret": "A cat on a sofa.\n\nNegative prompt -\nblurry, watermark",
    "titre markdown": "A cat on a sofa.\n### Negative prompt\nblurry, watermark",
    "gras": "A cat on a sofa.\n**Negative:** blurry, watermark",
    "pluriel": "A cat on a sofa.\nNegatives: blurry, watermark",
    "avoid": "A cat on a sofa.\nAvoid: blurry, watermark",
    "étiquette [NEGATIVE]": "A cat on a sofa.\n[NEGATIVE] blurry, watermark",
    "seul sur sa ligne": "A cat on a sofa.\n\nNEGATIVE PROMPT\nblurry, watermark",
    "puces": "A cat on a sofa.\n- Negative:\n- blurry\n- watermark",
    "negative_prompt": "A cat on a sofa. negative_prompt: blurry, watermark",
}
for name, text in FORMS.items():
    pos, neg = pp.split_negative(text)
    ok(f"split : {name} → prompt propre", pos.strip() == "A cat on a sofa.", repr(pos))
    ok(f"split : {name} → négatif récupéré", neg == "blurry, watermark", repr(neg))

pos, neg = pp.split_negative("[MEDIUM] photo of a cat\n[NEGATIVE] blurry, watermark\n[LIGHTING] soft light")
ok("split : le négatif s'arrête à la case suivante", "[LIGHTING] soft light" in pos and neg == "blurry, watermark",
   repr((pos, neg)))
pos, neg = pp.split_negative("A cat.\nNEGATIVE: blurry\nNOTES:\n- ok")
ok("split : le négatif s'arrête à NOTES", neg == "blurry" and "NOTES" in pos, repr((pos, neg)))

for text in ("Shot on 35 mm colour negative film. A cat.", "A photo with negative space around the cat.",
             "A man avoids the puddle.", "Avoid the puddle, he says.", "Negative space fills the frame.",
             "A cat, wearing a hat", "", "The camera avoids his face: it stays on the hands."):
    ok(f"split : texte ordinaire intact « {text[:30]} »", pp.split_negative(text) == (text, ""),
       repr(pp.split_negative(text)))

# --- cases : un [NEGATIVE] n'entre dans aucune case ---------------------------------------------------------
labeled = "[MEDIUM] photo of a cat\n[NEGATIVE] blurry, watermark\n[LIGHTING] soft light"
ok("cases : plain sans le négatif", pp.plain(labeled) == "photo of a cat. soft light", repr(pp.plain(labeled)))
ok("cases : négatif gardé à part", pp.parse(labeled).negative == "blurry, watermark")
ok("cases : labeled sans le négatif", clean(pp.labeled(labeled)), pp.labeled(labeled))
ok("cases : prompt sans négatif inchangé", pp.plain("[MEDIUM] photo\n[LIGHTING] soft") == "photo. soft")

# --- merge_terms / shared_terms -----------------------------------------------------------------------------
ok("fusion : sans doublon", pp.merge_terms("dog, Blurry", "blurry, watermark") == "dog, Blurry, watermark")
ok("fusion : négatif sur plusieurs lignes mis sur une ligne", pp.merge_terms("blurry\nwatermark", "") == "blurry, watermark")
ok("fusion : une ligne inchangée au caractère près", pp.merge_terms("blurry,low quality", "") == "blurry,low quality")
ok("termes communs repérés", pp.shared_terms("A blurry photo of a cat, no watermark", "blurry, watermark, (text:1.2), dog")
   == ["blurry", "watermark"])
ok("termes communs : mots entiers seulement", pp.shared_terms("A bluish sky, textile", "blue, text") == [])
ok("termes communs : expression entière", pp.shared_terms("extra arms raised", "extra fingers, bad hands") == [])

@dataclasses.dataclass
class S:
    prompt: str
    negative_prompt: str = ""
logs = []
s = pp.guard(S("A cat on a sofa.\n\nNEGATIVE:\nblurry, watermark", "dog"), logs.append)
ok("guard : prompt nettoyé", s.prompt == "A cat on a sofa.", repr(s.prompt))
ok("guard : termes mis dans le négatif", s.negative_prompt == "dog, blurry, watermark", repr(s.negative_prompt))
ok("guard : message dans le journal", any("Bloc négatif" in m for m in logs), logs)
logs.clear()
base = S("A cat on a sofa.", "dog")
ok("guard : rien à faire → mêmes réglages", pp.guard(base, logs.append) is base and not logs)
pp.guard(S("A blurry cat.", "blurry, dog"), logs.append)
ok("guard : avertit d'un terme du négatif écrit dans le prompt", any("« blurry »" in m for m in logs), logs)

# --- réponses d'Ollama --------------------------------------------------------------------------------------
ANSWERS = {
    "dans la ligne": "PROMPT: A cat on a sofa. Negative prompt: blurry, watermark",
    "français": "PROMPT:\nA cat on a sofa.\n\nNÉGATIF :\nblurry, watermark",
    "parenthèse": "PROMPT:\nA cat on a sofa.\n\nNegative prompt (Chroma):\nblurry, watermark",
    "gras": "**PROMPT:** A cat on a sofa.\n**Negative Prompt:** blurry, watermark",
    "titres markdown": "### Prompt\nA cat on a sofa.\n### Negative prompt\nblurry, watermark\n### Notes\n- ok",
    "sans en-tête PROMPT": "A cat on a sofa.\nNegative prompt: blurry, watermark",
    "avoid dans le bloc": "PROMPT:\nA cat on a sofa.\nNEGATIVE: blurry\nAvoid: watermark",
    "forme normale": "PROMPT:\nA cat on a sofa.\n\nNEGATIVE:\nblurry, watermark",
}
for name, text in ANSWERS.items():
    r = prompt_ia.parse(text)
    ok(f"Ollama : {name} → prompt propre", r["prompt"] == "A cat on a sofa.", repr(r["prompt"]))
    ok(f"Ollama : {name} → négatif", r["negative"] == "blurry, watermark", repr(r["negative"]))
r = prompt_ia.parse("PROMPT:\n[MEDIUM] photo\n[SUBJECT] A cat on a sofa.\n[NEGATIVE] blurry, watermark")
ok("Ollama : [NEGATIVE] en case → hors du prompt", clean(r["prompt"]) and r["negative"] == "blurry, watermark", repr(r))
c = prompt_ia.parse_correction("PROMPT:\nA cat.\nNegative prompt: blurry\nNOTES:\n- corrigé\n- ok")
ok("correction : prompt propre, notes gardées", c["prompt"] == "A cat." and c["negative"] == "blurry"
   and c["notes"] == ["corrigé", "ok"], repr(c))
i = prompt_ia.parse_improve("### Prompt\nA cat.\n### Issues\n- trop court\n### Advice\n- aucun")
ok("amélioration : titres markdown lus", i["prompt"] == "A cat." and i["issues"] == ["trop court"] and i["advice"] == [],
   repr(i))

# --- Storyboard : une ligne « NEGATIVE: » ne s'ajoute plus au prompt Wan --------------------------------------
a = storyboard.parse_analysis("TITLE: The door\nCUT: yes\nPROMPT: [ACTION] A thin sliver of light vibrates.\n"
                              "[CAMERA] Locked-off shot.\nNEGATIVE: door opening, people, blurry\n"
                              "REDRAW: [SETTING] A tall dark door. Negative prompt: color, watermark\nNOTE: nothing")
ok("storyboard : prompt Wan sans le négatif", "door opening" not in a["prompt"] and "people" not in a["prompt"]
   and "[CAMERA] Locked-off shot." in a["prompt"], repr(a.get("prompt")))
ok("storyboard : case redessinée sans le négatif", clean(a["redraw"]) and "color" not in a["redraw"], repr(a.get("redraw")))
ok("storyboard : signalé dans la note", "négatif proposé ignoré" in a.get("note", "") and "door opening" in a["note"],
   repr(a.get("note")))
ok("storyboard : pas de clé negative dans le résultat", "negative" not in a)

# --- textes de plans de ⑦ ------------------------------------------------------------------------------------
d = sequence.read_plans_text("Fil : a man in a room\n1 : He walks. Negative prompt: blurry\n2 : He sits.\n"
                             "NEGATIVE: static, watermark\n3 (5 s) : He stands.")
ok("plans : négatifs retirés des plans", [p for p, _ in d["plans"]] == ["He walks.", "He sits.", "He stands."],
   repr(d["plans"]))
ok("plans : durée gardée", d["plans"][2][1] == 81)
d = sequence.read_plans_text("1 : He  walks.\n2 : He sits.")
ok("plans : texte sans négatif inchangé", [p for p, _ in d["plans"]] == ["He  walks.", "He sits."], repr(d["plans"]))

# --- les 4 moteurs appellent guard avant tout calcul -----------------------------------------------------------
class Stop(Exception):
    pass

def spy(settings, log=print):
    raise Stop(settings)

import torch, chroma_t2i, sdxl_i2i, i2v, s2v
real_cuda = torch.cuda.is_available
torch.cuda.is_available = lambda: True
try:
    engines = (
        ("Chroma", chroma_t2i, lambda: chroma_t2i.generate_t2i(chroma_t2i.T2ISettings(prompt="P", negative_prompt="N", transformer="t", text_encoder="e", vae="v")),
         [("check_t2i_models", lambda s: [])]),
        ("SDXL", sdxl_i2i, lambda: sdxl_i2i.generate(chroma_t2i.T2ISettings(prompt="P", negative_prompt="N", transformer="t", text_encoder="e", vae="v",
                                                                           init_image="x.png")),
         [("check_models", lambda *a: [])]),
        ("Wan", i2v, lambda: i2v.generate(i2v.Settings(image="x.png", prompt="P", negative_prompt="N")), []),
        ("S2V", s2v, lambda: s2v.generate(s2v.S2VSettings(image="x.png", audio="a.wav", prompt="P",
                                                          negative_prompt="N")),
         [("check_models", lambda s: [])]),
    )
    for name, module, call, patches in engines:
        saved = [(attr, getattr(module, attr)) for attr, _ in patches]
        for attr, fn in patches:
            setattr(module, attr, fn)
        real_guard = module.prompt_parts.guard
        module.prompt_parts.guard = spy
        try:
            call()
            ok(f"moteur {name} : guard appelé", False, "pas d'appel à guard")
        except Stop as e:
            ok(f"moteur {name} : guard appelé avec ses réglages", e.args[0].prompt == "P"
               and e.args[0].negative_prompt == "N")
        except Exception as e:
            ok(f"moteur {name} : guard appelé", False, f"{type(e).__name__}: {e}")
        finally:
            module.prompt_parts.guard = real_guard
            for attr, fn in saved:
                setattr(module, attr, fn)
finally:
    torch.cuda.is_available = real_cuda

# --- constructeur : l'ancrage du médium ne nomme plus un mot du négatif ------------------------------------------
data = json.load(open(_os.path.join(_EMAKI, "prompt_builder_data.json"), encoding="utf-8"))
anchors = " ".join(row[1] for row in data["tables"]["medium"] if len(row) > 1) if "tables" in data else \
    json.dumps(data, ensure_ascii=False)
ok("constructeur : plus de « not an illustration »", "not an illustration" not in anchors)

for n, cond in R:
    if not cond:
        print("ÉCHEC " + n)
print(f"{sum(cond for _, cond in R)} ok, {len(R) - sum(cond for _, cond in R)} échec(s)")
