"""Fenêtre des préférences : une roue dentée par onglet, pages, Appliquer / Annuler / OK, défauts, recherche."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.askyesno = lambda *a, **k: True
gui_app.messagebox.showinfo = lambda *a, **k: None
import preferences_window as pw
R = []
def ok(n, c): R.append((n, bool(c)))
app = gui_app.App()
def mapped_texts(widget):
    out, stack = [], [widget]
    while stack:
        w = stack.pop(); stack.extend(w.winfo_children())
        try:
            if w.winfo_ismapped() and "text" in w.keys(): out.append(str(w.cget("text")))
        except Exception: pass
    return out
def s1():
    app.update()
    keys = [p["key"] for p in app._prefs]
    ok("pages : Général puis une par onglet", keys == ["general", "builder", "prompt_ia", "t2i", "faceswap", "i2i", "i2v", "s2v", "sequence"])
    # roue dentée de chaque onglet
    gears = {}
    for attr, key in app.PREF_TABS:
        paned = app.paned if attr == "i2v_tab" else getattr(app, attr).paned
        sidebar = app.nametowidget(paned.panes()[0])
        gears[key] = [w for w in sidebar.bottom.winfo_children() if str(w.cget("text")) == "⚙"]
    ok("une roue dentée ⚙ dans chacun des 8 onglets", all(len(v) == 1 for v in gears.values()) and len(gears) == 8)
    # les réglages déplacés ne sont plus affichés dans les onglets
    app.notebook.select(app.t2i); app.update()
    texts = mapped_texts(app.t2i)
    ok("② : chemins, FP8, SageAttention, aperçu… hors de l'onglet",
       not any(t.startswith(("Transformer Chroma", "Calcul FP8", "SageAttention", "Images à partager", "Lecture du prompt", "Encodeur de texte")) for t in texts))
    ok("② : APG, négatif générique, Réglages recommandés restent", any("Anti-saturation" in t for t in texts) and any("négatif générique" in t for t in texts))
    ok("② : ligne résumé avec le transformer", any(t.startswith("Transformer :") for t in texts))
    # ouverture depuis la roue de ④
    gears["i2i"][0].invoke(); app.update()
    win = app.prefs_window
    ok("roue de ④ : fenêtre ouverte sur la page ④", win.current == "i2i" and win.tree.selection() == ("i2i",))
    gears["s2v"][0].invoke(); app.update()
    ok("une seule fenêtre ; roue de ⑥ : page ⑥", app.prefs_window is win and win.current == "s2v")
    # modification sans appliquer, annuler
    old = app.t2i.output_dir.get()
    win.show("t2i"); win.temps[str(app.t2i.output_dir)].set("/tmp/sortie_test")
    ok("avant Appliquer : l'onglet garde l'ancienne valeur", app.t2i.output_dir.get() == old)
    win.cancel(); app.update()
    ok("Annuler : rien n'a changé", app.t2i.output_dir.get() == old)
    # Appliquer
    win = app.open_preferences("t2i")
    win.temps[str(app.t2i.output_dir)].set("/tmp/sortie_test")
    win.temps[str(app.t2i.fp8_var)].set(False)
    win.temps[str(app.t2i.transformer)].set("/models/Chroma1-HD-Flash-Q8_0.gguf")
    changed = win.apply(); app.update()
    ok("Appliquer : valeurs écrites dans l'onglet", app.t2i.output_dir.get() == "/tmp/sortie_test" and app.t2i.fp8_var.get() is False)
    ok("Appliquer : page modifiée signalée", changed == ["t2i"])
    saved = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("Appliquer : réglages enregistrés sur disque", saved["t2i"].get("output_dir") == "/tmp/sortie_test" or "/tmp/sortie_test" in json.dumps(saved))
    texts = mapped_texts(app.t2i)
    ok("résumé de ② mis à jour", any("Chroma1-HD-Flash-Q8_0.gguf" in t for t in texts))
    ok("④ suit le transformer de ② (même transformer)", app.i2i.transformer.get() == "/models/Chroma1-HD-Flash-Q8_0.gguf")
    ok("fenêtre : page ④ relue après Appliquer", win.temps[str(app.i2i.transformer)].get() == "/models/Chroma1-HD-Flash-Q8_0.gguf")
    # défauts de la page
    win.reset_page()
    ok("Rétablir : FP8 et dossier de sortie par défaut", win.temps[str(app.t2i.fp8_var)].get() is True
       and win.temps[str(app.t2i.output_dir)].get() == str(gui_app.IMAGES_DIR))
    ok("Rétablir : chemin sans défaut gardé", win.temps[str(app.t2i.transformer)].get() == "/models/Chroma1-HD-Flash-Q8_0.gguf")
    win.ok(); app.update()
    ok("OK : appliqué et fenêtre fermée", app.t2i.fp8_var.get() is True and not win.winfo_exists())
    # recherche
    win = app.open_preferences("general")
    win.search.event_generate("<FocusIn>"); win.search_var.set("fp8"); app.update()
    shown = win.tree.get_children()
    ok(f"recherche « fp8 » : pages ②, ④, ⑤ et ⑥ (fichiers fp8) ({', '.join(shown)})", set(shown) == {"t2i", "i2i", "i2v", "s2v"})
    styles = [str(w.cget("style")) for w in win.page_frame.winfo_children() if "style" in w.keys()]
    ok("recherche : réglage surligné", any(st.startswith("PrefMatch") for st in styles))
    win.search_var.set("lora"); app.update()
    ok("recherche « lora » : page ⑥", win.tree.get_children() == ("s2v",) and win.current == "s2v")
    win.search_var.set(""); app.update()
    ok("recherche vide : toutes les pages", len(win.tree.get_children()) == 9)
    win.search_var.set("theme"); app.update()
    ok("recherche sans accent (« theme » → Thème)", win.tree.get_children() == ("general",))
    win.search_var.set("")
    # Général : thème, taille, Ollama
    win.show("general")
    win.temps[str(app._theme_pref)].set("Clair")
    win.temps[str(app._font_pref)].set(14)
    win.temps[str(app.prompt_ia.model_var)].set("gemma3:12b")
    win.apply(); app.update()
    ok("thème clair appliqué en direct", gui_app.THEME == "light")
    ok("taille du texte des prompts appliquée", int(gui_app.prompt_font().cget("size")) == 14)
    ok("modèle Ollama changé (libellé de Prompt IA)", app.prompt_ia.model_label.cget("text") == "gemma3:12b")
    win.close()
    # Ctrl+, : page de l'onglet affiché
    app.notebook.select(app.faceswap); app.update()
    app.event_generate("<Control-comma>"); app.update()
    ok("Ctrl+, : page de l'onglet affiché (③)", app.prefs_window.current == "faceswap")
    app.prefs_window.close()
    # négatif générique : liste par défaut réglable
    win = app.open_preferences("t2i")
    win.temps[str(app.t2i.generic_default_var)].set("bad hands, extra fingers")
    win.ok(); app.update()
    app.t2i._reset_generic()
    ok("↺ du négatif générique : liste des préférences", app.t2i.negative_generic.get("1.0", "end").strip() == "bad hands, extra fingers")
    # ⑥ : LoRA et qualité
    win = app.open_preferences("s2v")
    win.temps[str(app.s2v.lora_var)].set("/models/lightx2v.safetensors"); win.temps[str(app.s2v.lora_strength)].set(0.8)
    win.ok(); app.update()
    ok("⑥ : LoRA et force appliqués", app.s2v.lora_var.get() == "/models/lightx2v.safetensors" and abs(app.s2v.lora_strength.get() - 0.8) < 1e-9)
    app.notebook.select(app.s2v); app.update()
    ok("⑥ : résumé du LoRA", any("lightx2v.safetensors · force 0.8" in t for t in mapped_texts(app.s2v)))
    # ① : boutons d'entretien
    win = app.open_preferences("builder"); app.update()
    ok("① : Exporter / Importer / Modifier le JSON / Listes d'origine", {"Exporter…", "Importer…", "Modifier le JSON", "Listes d'origine"} <= set(mapped_texts(win.page_frame)))
    win.close()
    app.after(300, s2)
def s2():
    app._on_close()
app.after(1500, s1); app.mainloop()
# relance : thème, taille, chemins relus
app = gui_app.App()
def s3():
    ok("relance : thème clair relu", gui_app.THEME == "light")
    ok("relance : dossier de sortie relu", app.t2i.output_dir.get() == str(gui_app.IMAGES_DIR))
    ok("relance : liste par défaut du générique relue", app.t2i.generic_default_var.get() == "bad hands, extra fingers")
    ok("relance : LoRA de ⑥ relu", app.s2v.lora_var.get() == "/models/lightx2v.safetensors")
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s3); app.mainloop()
