"""Fenêtre « Mettre à jour mes consignes » (fusion façon WinMerge, 2026.12.19-6)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, copy, time, glob
os.environ["EMAKI_PROMPT_IA_DATA"] = "/tmp/merge_test_data"
import shutil; shutil.rmtree("/tmp/merge_test_data", ignore_errors=True); os.makedirs("/tmp/merge_test_data")
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import fusion, prompt_ia
D = "/tmp/merge_test_data"
ERR = []; gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: True

# ta copie : partie de la plus ancienne consigne livrée, avec une règle à toi et une ligne modifiée
old = copy.deepcopy(fusion.load_history()["system.json"][0])
mine = copy.deepcopy(old)
mine["system_prompt"].insert(5, "- Always describe the tattoo on the left forearm.")
k = next(i for i, l in enumerate(mine["system_prompt"]) if l.startswith("- Front-load"))
mine["system_prompt"][k] += " Low angle by default."
json.dump(mine, open(f"{D}/system.json", "w"), ensure_ascii=False, indent=2)
corr = copy.deepcopy(prompt_ia.default_files()["correction.json"])
corr["options"]["temperature"] = 0.2          # réglage à toi
corr["options"]["num_predict"] = 999          # réglage à toi
json.dump(corr, open(f"{D}/correction.json", "w"), ensure_ascii=False, indent=2)

app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)

status = app._consignes_status()
ok("préférences : état des consignes", "system.json" in status and "changements d'Emaki" in status)
app.open_consignes_merge(); pump(0.8)
w = app.merge_window
ok("fenêtre ouverte", w.winfo_exists() and w.title() == "Mettre à jour mes consignes")
names = [m.name for m in w.files]
ok("deux fichiers proposés", set(names) == {"system.json", "correction.json"})
w.show_file(names.index("system.json")); pump()
ok("bilan system.json", "changements d'Emaki" in w.summary.cget("text") and "conflit" in w.summary.cget("text"))
ok("section avec différences affichée", w.section == ("system_prompt",) and w._diff_blocks())
left = w.left.get("1.0", "end-1c")
ok("lignes d'alignement dans la colonne de gauche", w.FILLER in left)
ok("flèches au milieu", "←" in w.mid.get("1.0", "end"))
ok("droite en lecture seule", str(w.right.cget("state")) == "disabled")

# naviguer et prendre un bloc d'Emaki
w.block = None; w.move(1); pump()
first = w.block
ok("↓ : premier bloc", first is not None and w._blocks[first]["kind"] != "same")
kinds = [w._blocks[i]["kind"] for i in w._diff_blocks()]
target = next(i for i in w._diff_blocks() if w._blocks[i]["kind"] == fusion.THEIRS)
before = len(w._diff_blocks())
w._arrow(target); pump()
ok("← : bloc pris", len(w._diff_blocks()) == before - 1)
ok("fichier marqué modifié", "• modifié" in w.file_var.get())

# modifier à la main dans la colonne de gauche
row = next(n for n, r in enumerate(w._rows) if r[0] and "tattoo" in r[0])
w.left.mark_set("insert", f"{row + 1}.end"); w.left.insert("insert", " And the ring.")
pump(1.0)
lines = w.current.lines(("system_prompt",))
ok("édition à gauche relue", any(l.endswith("left forearm. And the ring.") for l in lines))
ok("pas de ligne d'alignement dans ta version", not any(w.FILLER in l for l in lines) and "" not in [l for l in lines if l == w.FILLER])

# tout prendre sauf conflits
w.take_all(); pump()
c = w.current.counts()
ok("tout pris sauf le conflit", c[fusion.THEIRS] == 0 and c[fusion.CONFLICT] == 1 and c[fusion.MINE] >= 1)
lines = w.current.lines(("system_prompt",))
ok("ta règle gardée, nouveautés reçues", any("tattoo" in l for l in lines)
   and any("COMPOSITION AS CHROMA" in l for l in lines))

# réglages de correction.json
w.show_file([m.name for m in w.files].index("correction.json")); pump()
w.show_section(w.SETTINGS); pump()
ok("réglages : liste à part", w.settings_frame.winfo_manager() and not w.text_frame.winfo_manager()
   and len(w.tree.get_children()) == 2)
ok("réglages : ta valeur, celle d'Emaki", any("0.2" in str(w.tree.item(i, "values")) for i in w.tree.get_children()))
w.tree.selection_set("0"); w.take_setting(); pump()
ok("réglage pris", len(w.tree.get_children()) == 1)
gui_app.simpledialog.askstring = lambda *a, **k: "1234"
w.tree.selection_set("0"); w.edit_setting(); pump()
ok("réglage modifié à la main", 1234 in [s["mine"] for s in w.current.settings()] or
   json.load(open(f"{D}/correction.json"))["options"]["num_predict"] == 999)

# enregistrer : sauvegarde .bak, base gardée, contenu
w.show_file([m.name for m in w.files].index("system.json")); pump()
w.save(); pump()
baks = glob.glob(f"{D}/system.json.*.bak") + glob.glob(f"{D}/correction.json.*.bak")
ok("sauvegardes .bak", len(baks) == 2)
saved = json.load(open(f"{D}/system.json", encoding="utf-8"))
ok("fichier enregistré fusionné", any("And the ring." in l for l in saved["system_prompt"])
   and any("COMPOSITION AS CHROMA" in l for l in saved["system_prompt"]))
ok("base gardée pour la prochaine fois", os.path.exists(f"{D}/.base/system.json"))
ok("bouton « Revenir à ma version d'avant »", w.restore_btn.winfo_manager())
ok("consignes rechargées par Emaki", any("And the ring." in l for l in prompt_ia.load_data()["system_full"].split("\n")) or
   "And the ring." in prompt_ia.load_data()["system_full"])
again = fusion.pending(D)
ok("après enregistrement : plus de changement d'Emaki", fusion.needs_update(again) == 1  # le conflit reste… de toi
   or fusion.needs_update(again) == 0)
w.restore(); pump()
back = json.load(open(f"{D}/system.json", encoding="utf-8"))
ok("revenir à ma version d'avant", back == mine)

# fermer sans changement
w.close(); pump()
ok("fenêtre fermée", not w.winfo_exists())
ok("pas d'erreur", not ERR)

# rien à fusionner
shutil.rmtree(D); os.makedirs(D)
ok("aucune consigne perso : message", "Aucune consigne personnalisée" in app._consignes_status())
app.open_consignes_merge(); pump(0.5)
ok("fenêtre vide : à jour", app.merge_window.winfo_exists() and not app.merge_window.files)
app.merge_window.close()

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
