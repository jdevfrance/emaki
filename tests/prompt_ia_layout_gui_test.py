"""✍ Prompt IA : réponse en direct (réflexion) visible à côté des cases ; pas de réajustement en boucle (2026.12.22-1)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
app = gui_app.App(); app.geometry("1500x950+0+0"); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t):
    end = time.time() + t; worst = 0
    while time.time() < end:
        a = time.time(); app.update(); worst = max(worst, time.time() - a); time.sleep(0.01)
    return worst
pump(0.6)
ia = app.prompt_ia
app.notebook.select(ia); pump(0.5)
fits = {"n": 0}
orig = gui_app.PromptPartsEditor._fit
def fit(self, box):
    fits["n"] += 1
    return orig(self, box)
gui_app.PromptPartsEditor._fit = fit
ok("réponse en direct à droite des cases, haute", ia.raw.winfo_ismapped() and ia.raw.winfo_height() > 300
   and ia.raw.winfo_rootx() > ia.prompt_parts.winfo_rootx() + ia.prompt_parts.winfo_width() - 5)
ok("zone des cases à défilement", ia.prompt_parts.canvas is not None)
ia.think_var.set(True)
ia.request.delete("1.0", "end"); ia.request.insert("1.0", "un homme qui marche")
ia._start()
end = time.time() + 15
while time.time() < end and "Réflexion" not in ia.raw.get("1.0", "end"):
    pump(0.2)
ok("réflexion affichée en direct", "Réflexion du modèle" in ia.raw.get("1.0", "end"))
fits["n"] = 0
worst = 0
for tab in (app.t2i, ia, app.s2v, ia, app.sequence_tab, ia):
    app.notebook.select(tab); worst = max(worst, pump(0.4))
ok("changer d'onglet : aucun réajustement en série", fits["n"] < 30)
ok("interface réactive", worst < 0.5)
end = time.time() + 20
while time.time() < end and ia.worker is not None and ia.worker.is_alive():
    pump(0.2)
pump(0.5)
ok("prompt reçu", ia.prompt.get("1.0", "end").strip() != "")
end = time.time() + 15   # réponse sans catégories : ✂ Répartir automatique
while time.time() < end and not ia.prompt_parts.boxes["MEDIUM"].get("1.0", "end-1c").strip():
    pump(0.2)
ok("réponse sans catégories : rangée automatiquement", ia.prompt_parts.boxes["MEDIUM"].get("1.0", "end-1c").strip() != ""
   and ia.prompt_parts.boxes["FREE"].get("1.0", "end-1c").strip() == "")
ok("message « rangé dans les cases »", "rangé dans les cases" in ia.status.cget("text"))
raw = ia.raw.get("1.0", "end")
ok("✂ dans ✍ : rangement et sa réflexion affichés", "Rangement dans les cases (✂ Répartir, automatique)" in raw
   and "The first sentence is the medium." in raw)
import json as _json
ok("✂ avec réflexion demandée à Ollama", _json.load(open("/tmp/fake_split_seen.json")).get("think") is True)
# ✂ à la main, réflexion décochée : pas de réflexion
ia.think_var.set(False)
ia.prompt_parts.set_text("A man walks. Soft light from the left.")
ia._split(); end = time.time() + 15
while time.time() < end and getattr(ia.prompt_parts, "_splitting", False):
    pump(0.2)
pump(0.3)
ok("✂ à la main, sans réflexion", _json.load(open("/tmp/fake_split_seen.json")).get("think") is False
   and ia.prompt_parts.boxes["LIGHTING"].get("1.0", "end-1c") == "Soft light from the left.")
for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
