"""Switch ▦ Catégories / ¶ Texte des zones de prompt (2026.12.22-4)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, time
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import prompt_parts as pp
app = gui_app.App(); app.geometry("1500x950+0+0"); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.6)
t2i, ed = app.t2i, app.t2i.prompt_parts
ok("mode par défaut : catégories", ed.mode_var.get() == "categories" and not ed.text_mode)
ed.set_text("[MEDIUM] A photo of a man\n[LIGHTING] Soft light"); pump()

# passage en mode Texte : texte des cases, zone modifiable comme avant
ed.set_mode("texte"); pump()
ok("Texte : cases masquées", not ed.rows_container.winfo_ismapped() and not ed.tools.winfo_ismapped())
ok("Texte : zone haute, modifiable", int(t2i.prompt.cget("height")) == 8 and t2i.prompt._key(type("E", (), {"keysym": "a", "state": 0})()) is None)
ok("Texte : le texte des cases", t2i.prompt.get("1.0", "end-1c") == "A photo of a man. Soft light")

# retour sans modification : cases gardées
ed.set_mode("categories"); pump()
ok("retour sans modification : cases gardées", ed.boxes["LIGHTING"].get("1.0", "end-1c") == "Soft light"
   and ed.rows_container.winfo_ismapped())

# modification en mode Texte (comme une frappe) : au retour, en texte libre
ed.set_mode("texte"); pump()
gui_app.tk.Text.insert(t2i.prompt, "end", " and a dog")   # frappe (pas par le programme)
ok("Texte : le modèle reçoit ce qui est écrit", t2i.prompt.get("1.0", "end-1c") == "A photo of a man. Soft light and a dog")
ok("Texte : forme transmise = texte tel quel", gui_app.prompt_for_transfer(t2i.prompt) == "A photo of a man. Soft light and a dog")
ed.set_mode("categories"); pump()
ok("retour après modification : texte libre", ed.boxes["FREE"].get("1.0", "end-1c") == "A photo of a man. Soft light and a dog"
   and ed.boxes["MEDIUM"].get("1.0", "end-1c") == "")

# prompt étiqueté reçu en mode Texte (✨, autre onglet) : affiché en clair, cases retrouvées au retour
ed.set_mode("texte"); pump()
gui_app.replace_text_undoable(t2i.prompt, "[POSE] He stands\n[CAMERA] Eye level")
ok("Texte : prompt reçu affiché en clair", t2i.prompt.get("1.0", "end-1c") == "He stands. Eye level")
ed.set_mode("categories"); pump()
ok("retour : cases du prompt reçu", ed.boxes["POSE"].get("1.0", "end-1c") == "He stands"
   and ed.boxes["CAMERA"].get("1.0", "end-1c") == "Eye level")

# Ctrl+Z en mode Texte : annulation normale
ed.set_mode("texte"); pump()
gui_app.tk.Text.insert(t2i.prompt, "end", " xyz"); t2i.prompt.edit_separator()
try:
    t2i.prompt.edit_undo()
except gui_app.tk.TclError:
    pass
ok("Texte : Ctrl+Z annule la frappe", " xyz" not in t2i.prompt.get("1.0", "end-1c"))

# grisé pendant une génération
t2i.prompt.configure(state="disabled")
ok("Texte : grisé pendant une génération", str(t2i.prompt.cget("state")) == "disabled")
t2i.prompt.configure(state="normal")

# mémorisé par zone
modes = json.loads(gui_app.PromptPartsEditor.MODES_FILE.read_text(encoding="utf-8"))
ok("mode gardé pour ② seulement", modes.get("t2i") == "texte" and modes.get("i2v", "categories") == "categories")
other = gui_app.PromptPartsEditor(app.t2i, "chroma", name="t2i")
ok("nouvelle zone ② : reprend le mode Texte", other.text_mode)
other.destroy()

# ✍ : zone à défilement, le composant reste affiché
ia = app.prompt_ia
app.notebook.select(ia); pump(0.3)
ia.prompt_parts.set_mode("texte"); pump()
ok("✍ Texte : cases masquées, zone affichée", not ia.prompt_parts.rows_container.winfo_ismapped()
   and ia.prompt_parts.text.winfo_ismapped())
ia.prompt_parts.set_text("A man walks. Soft light.")
n = len(ia.raw.get("1.0", "end"))
ia._auto_split(); pump(0.5)
ok("✍ Texte : pas de rangement automatique", len(ia.raw.get("1.0", "end")) == n)
ia.prompt_parts.set_mode("categories"); pump()
ok("✍ retour : cases affichées", ia.prompt_parts.rows_container.winfo_ismapped())
ed.set_mode("categories")

for n_, c in R:
    print(("OK    " if c else "ÉCHEC ") + n_)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
