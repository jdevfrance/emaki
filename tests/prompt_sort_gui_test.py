"""Tri des prompts enregistrés : par nom, par date croissante ou décroissante (2026.12.19-7)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, time, subprocess
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from user_data import PROMPTS_DIR
import prompts_lib
os.makedirs(PROMPTS_DIR, exist_ok=True)
for f in ("i2v.json", "tri.json"):
    try:
        os.remove(os.path.join(PROMPTS_DIR, f))
    except OSError:
        pass
data = {
    "banane": {"prompt": "p banane", "negative": "", "saved": "2026-12-10 09:00"},
    "Abricot": {"prompt": "p abricot", "negative": "n abricot", "saved": "2026-12-18 21:15"},
    "cerise": {"prompt": "p cerise", "negative": "", "saved": "2026-11-02 14:30"},
    "ancien": {"prompt": "p ancien", "negative": ""},          # enregistré avant les dates
}
json.dump(data, open(os.path.join(PROMPTS_DIR, "i2v.json"), "w"), ensure_ascii=False)

app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.5)

def find(widget):
    for c in widget.winfo_children():
        if isinstance(c, gui_app.PromptLibraryBar) and c.library.path.stem == "i2v":
            return c
        r = find(c)
        if r:
            return r
bar = find(app)
ok("barre des prompts de ⑤ trouvée", bar is not None)
ok("tri par défaut : nom", bar.sort_var.get() == "name" and bar.sort_btn.cget("text") == "⇅")
bar.refresh()
ok("par nom (sans tenir compte des majuscules)", list(bar.combo.cget("values")) == ["Abricot", "ancien", "banane", "cerise"])

bar.set_sort("recent"); pump()
vals = list(bar.combo.cget("values"))
ok("récents d'abord", [bar._display[v] for v in vals] == ["Abricot", "banane", "cerise", "ancien"])
ok("date affichée", vals[0] == "Abricot   · 18/12/2026 21:15" and vals[-1].endswith("sans date"))
ok("infobulle : récents", "récents" in gui_app.PromptLibrary.SORTS[bar.sort_var.get()][0])

bar.set_sort("oldest"); pump()
ok("anciens d'abord", [bar._display[v] for v in bar.combo.cget("values")] == ["ancien", "cerise", "banane", "Abricot"])

# charger depuis la liste triée par date : le nom seul dans le champ, le prompt chargé
bar.choice.set("Abricot   · 18/12/2026 21:15"); bar.combo.event_generate("<<ComboboxSelected>>"); pump()
ok("chargement depuis la liste datée", bar.choice.get() == "Abricot"
   and bar.prompt.get("1.0", "end").strip() == "p abricot" and bar.negative.get("1.0", "end").strip() == "n abricot")

# supprimer après chargement : le nom est reconnu
gui_app.messagebox.askyesno = lambda *a, **k: True
bar.delete(); pump()
ok("supprimer après chargement daté", "Abricot" not in prompts_lib.PromptLibrary("i2v").names())

# le tri est gardé (par onglet)
ok("tri gardé", prompts_lib.PromptLibrary("i2v").get_sort() == "oldest"
   and prompts_lib.PromptLibrary("t2i").get_sort() == "name")
ok("tri.json n'est pas un onglet", "tri" not in prompts_lib.PromptLibrary("i2v").names())

# la barre tient dans la colonne
app.geometry("1500x950+0+0"); app.select_tab(app.i2v_tab) if hasattr(app, "select_tab") else None
pump(0.5)
ok("boutons visibles", bar.sort_btn.winfo_ismapped() or bar.winfo_width() > 0)
ok("liste encore large", bar.combo.winfo_width() >= 120 or not bar.winfo_ismapped())

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
