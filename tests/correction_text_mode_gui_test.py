"""⑤ en mode ¶ Texte : « Remplacer le prompt » (✨ Corriger pour Wan) et prompts reçus écrits dans la zone (2026.12.23-2)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
ERR, INFO, ASK = [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
IMG = "/tmp/wan_start.png"; Image.new("RGB", (832, 480), (120, 90, 80)).save(IMG)
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.5)
ed = app.prompt.editor
ed.set_mode("texte"); pump()
ok("⑤ en mode Texte", ed.text_mode)
app._load_image(IMG)
app.prompt.delete("1.0", "end"); app.prompt.insert("1.0", "elle tourne la tête lentement"); app.prompt.edit_separator()
app.correct_btn.invoke()
d = app.correction_dialog
end = time.time() + 15
while time.time() < end and not d.after_text.get("1.0", "end").strip().startswith("The man"):
    pump(0.2)
pump(0.5)
ok("correction reçue", d.after_text.get("1.0", "end").strip().startswith("The man"))
d._replace(); pump()
shown = app.prompt.get("1.0", "end").strip()
ok("Remplacer : prompt corrigé affiché dans la zone", shown.startswith("The man slowly"))
ok("Remplacer : texte lisible, sans [ÉTIQUETTE]", "[" not in shown)
ok("Remplacer : envoyé au modèle = corrigé", gui_app.prompt_for_model(app.prompt).startswith("The man slowly"))
app.prompt.edit_undo(); pump()
ok("Ctrl+Z : l'ancien prompt en une fois", app.prompt.get("1.0", "end").strip() == "elle tourne la tête lentement")
app.prompt.edit_redo() if False else None

# prompt reçu étiqueté (autre onglet, ✍) en mode Texte
gui_app.set_prompt_widget(app.prompt, "[SUBJECT] A woman\n[ACTION] She walks forward\n[CAMERA] Slow dolly in")
pump()
t = app.prompt.get("1.0", "end").strip()
ok("prompt étiqueté reçu : écrit en clair", t.startswith("A woman") and "walks forward" in t and "[" not in t)
ed.set_mode("categories"); pump()
ok("retour Catégories : cases du prompt reçu", ed.boxes["SUBJECT"].get("1.0", "end").strip() == "A woman"
   and "walks" in ed.boxes["ACTION"].get("1.0", "end"))
ed.set_mode("texte"); pump()
# vidage en mode Texte
ed.clear(); pump()
ok("vider en mode Texte : zone vide", app.prompt.get("1.0", "end").strip() == "")
# saisie à la main toujours libre
app.prompt.insert("1.0", "texte tapé"); pump()
ok("saisie libre après", app.prompt.get("1.0", "end").strip() == "texte tapé")
ed.set_mode("categories"); pump()
ok("pas d'erreur", not ERR)
for n_, c in R:
    print(("OK    " if c else "ÉCHEC ") + n_)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
