import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import json, os
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import prompt_ia
infos = []
gui_app.messagebox.askyesno = lambda *a, **k: True
gui_app.messagebox.showinfo = lambda *a, **k: infos.append(a[1])
app = gui_app.App(); tab = app.prompt_ia; R = []
def ok(n, c): R.append((n, bool(c)))
def t():
    ok("dossier vide : consignes par défaut", tab.data_status.cget("text") == "Consignes par défaut")
    ok("styles du code dans la liste", list(tab.style_combo.cget("values")) == list(prompt_ia.STYLES))
    tab._open_data_dir()
    ok("📁 Consignes… crée les 12 fichiers", sorted(x.name for x in prompt_ia.DATA_DIR.glob("*.json")) == ["adaptation.json", "amelioration.json", "brut.json", "cadrage.json", "correction.json", "correction_wan.json", "decoupage.json", "negatif_specifique.json", "options.json", "sequence.json", "styles.json", "system.json"])
    st = json.load(open(prompt_ia.DATA_DIR / "styles.json", encoding="utf-8"))
    st["styles"].append({"label": "Mon style", "key": "MINE", "description": ["Mine."]})
    json.dump(st, open(prompt_ia.DATA_DIR / "styles.json", "w", encoding="utf-8"), ensure_ascii=False)
    tab._refresh_styles()
    ok("style ajouté visible sans relancer", "Mon style" in tab.style_combo.cget("values"))
    ok("statut : consignes personnalisées", tab.data_status.cget("text").startswith("Consignes personnalisées"))
    open(prompt_ia.DATA_DIR / "options.json", "w").write("{cassé")
    tab._refresh_styles()
    ok("fichier abîmé signalé, onglet intact", "options.json ignoré" in tab.data_status.cget("text"))
    tab.raw_var.set(True); tab._update_raw_mode()
    ok("mode brut : brut.json signalé, options.json abîmé non signalé", tab.data_status.cget("text").startswith("Mode brut : consigne Chroma personnalisée (brut.json)"))
    tab.raw_var.set(False); tab._update_raw_mode()
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    app._on_close()
app.after(1500, t); app.mainloop()
