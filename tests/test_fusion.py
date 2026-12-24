"""Moteur de fusion des consignes (fusion.py), sans interface."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import copy, json, os, sys, tempfile
sys.path.insert(0, _EMAKI)
import fusion, prompt_ia
R = []
def ok(n, c): R.append((n, bool(c)))

h = fusion.load_history()
ok("historique livré : toutes les consignes", set(h) == set(prompt_ia.default_files()))
ok("historique : version actuelle incluse", all(prompt_ia.default_files()[n] in h[n] for n in h))
ok("historique : plusieurs versions de system.json", len(h["system.json"]) >= 4)

# texte ou réglage
ok("liste de lignes = texte", fusion._is_text(["a", "b", "c"]))
ok("nombre = réglage", not fusion._is_text(0.3))
ok("mot court = réglage", not fusion._is_text("emaki"))
ok("long texte = texte", fusion._is_text("x" * 80))

# 3 voies sur des lignes
base = ["A", "B", "C", "D"]
mine = ["A", "B mine", "C", "D", "E mine"]
theirs = ["A", "B", "C theirs", "D", "F"]
kinds = {b["kind"] for b in fusion.text_blocks(mine, theirs, base) if b["kind"] != "same"}
ok("3 voies : toi, Emaki, conflit", kinds == {fusion.MINE, fusion.THEIRS, fusion.CONFLICT})
nb = [b for b in fusion.text_blocks(mine, theirs, None) if b["kind"] != "same"]
ok("sans base : à voir", all(b["kind"] in (fusion.UNKNOWN, fusion.ADDED) for b in nb))
ok("sans base : ajout pur = ajout", fusion.text_blocks(["A"], ["A", "Z"], None)[-1]["kind"] == fusion.ADDED)
rows = fusion.rows(mine, theirs, fusion.text_blocks(mine, theirs, base))
ok("lignes alignées : même nombre à gauche et à droite", all(len(r) == 4 for r in rows)
   and [r[0] for r in rows if r[0] is not None] == mine and [r[1] for r in rows if r[1] is not None] == theirs)

# fichier entier : base retrouvée dans l'historique, prise, enregistrement, restauration
d = tempfile.mkdtemp()
old = copy.deepcopy(h["system.json"][0]); m = copy.deepcopy(old)
m["system_prompt"].append("- My own final rule.")
json.dump(m, open(f"{d}/system.json", "w"), ensure_ascii=False)
merges = fusion.pending(d)
fm = merges[0]
ok("base retrouvée dans l'historique", fm.base == old)
ok("_aide suit la consigne livrée", fm.mine["_aide"] == prompt_ia.default_files()["system.json"]["_aide"])
n = fm.take_all()
ok("tout prendre : changements d'Emaki", n > 0 and fm.counts()[fusion.THEIRS] == 0)
ok("ta règle gardée", "- My own final rule." in fm.lines(("system_prompt",)))
ok("résultat = consigne actuelle + ta règle",
   [l for l in fm.lines(("system_prompt",)) if l != "- My own final rule."]
   == prompt_ia.default_files()["system.json"]["system_prompt"])
bak = fusion.save(d, fm)
ok("sauvegarde .bak", bak and bak.exists() and json.load(open(bak)) == m)
ok("base gardée", json.load(open(f"{d}/.base/system.json")) == prompt_ia.default_files()["system.json"])
again = fusion.pending(d)
ok("ensuite : seulement ta modification", fusion.needs_update(again) == 0 and again[0].counts()[fusion.MINE] == 1)
ok("restaurer", fusion.restore(d, "system.json", bak) and json.load(open(f"{d}/system.json")) == m
   and not os.path.exists(f"{d}/.base/system.json"))

# réglages
c = copy.deepcopy(prompt_ia.default_files()["correction.json"]); c["options"]["temperature"] = 0.9
fm = fusion.FileMerge("correction.json", c, prompt_ia.default_files()["correction.json"],
                      prompt_ia.default_files()["correction.json"])
s = fm.settings()
ok("réglage à toi", len(s) == 1 and s[0]["kind"] == fusion.MINE and s[0]["path"] == ("options", "temperature"))
fm.take_setting(("options", "temperature"))
ok("réglage pris", fm.settings() == [] and fm.mine["options"]["temperature"] == 0.3)

# styles : liste d'objets repérés par leur clé ; nouveau style ajouté chez Emaki
st = copy.deepcopy(prompt_ia.default_files()["styles.json"]); theirs_st = copy.deepcopy(st)
theirs_st["styles"].append({"label": "Nouveau", "key": "NEW", "description": ["A brand new style description line here, long enough."] * 3})
fm = fusion.FileMerge("styles.json", st, theirs_st, st)
path = next(p for p in fm.text_paths() if "key=NEW" in str(p))
ok("nouveau style proposé", fm.blocks(path)[0]["kind"] == fusion.THEIRS)
fm.take_all()
ok("nouveau style pris (objet entier)", any(x.get("key") == "NEW" and x.get("label") == "Nouveau" for x in fm.mine["styles"]))

# fichier illisible, Ollama absent : rien ne plante
open(f"{d}/options.json", "w").write("{pas du json")
ok("fichier illisible signalé", any(isinstance(x, dict) and x["name"] == "options.json" for x in fusion.pending(d)))

# historique : ajout d'une nouvelle version
hp = os.path.join(tempfile.mkdtemp(), "h.json.gz")
ok("historique : créé", fusion.update_history(hp) and fusion.update_history(hp) == [])
ok("export : base gardée", prompt_ia.export_defaults(d2 := tempfile.mkdtemp()) and os.path.exists(f"{d2}/.base/system.json"))
ok("modèles livrés : pas de .base", not os.path.exists(os.path.join(prompt_ia.TEMPLATES_DIR, ".base")))

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
sys.exit(0 if all(c for _, c in R) else 1)
