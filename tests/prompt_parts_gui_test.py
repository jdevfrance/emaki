"""Cases par catégorie dans ②, ④, ⑤, ⑥, ⑦ et Prompt IA (2026.12.21-1)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, time
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import prompt_parts as pp
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.6)
t2i, ed = app.t2i, app.t2i.prompt_parts

ok("② : cases Chroma dans l'ordre", list(ed.boxes) == [t for t in pp.tags("chroma") if t != pp.PERSON])
ok("⑤ : cases Wan", list(app.prompt_parts.boxes) == [t for t in pp.tags("wan") if t != pp.PERSON])
ok("⑥ : cases Wan", list(app.s2v.prompt_parts.boxes)[0] == "SUBJECT")
ok("Prompt IA : cases Chroma", app.prompt_ia.prompt_parts.scheme == "chroma")
ok("⑦ : départ Chroma, plan Wan", app.sequence_tab.start_prompt_parts.scheme == "chroma"
   and app.sequence_tab.prompt_parts.scheme == "wan")

# taper dans les cases : l'aperçu (texte du modèle) suit, dans l'ordre de lecture
ed.boxes["LIGHTING"].insert("1.0", "Soft light from the left")
ed.boxes["MEDIUM"].insert("1.0", "A black and white photograph of a man")
pump()
ok("aperçu = cases mises bout à bout", t2i.prompt.get("1.0", "end-1c")
   == "A black and white photograph of a man. Soft light from the left")
ok("aperçu non modifiable au clavier", t2i.prompt.bind("<Key>") != "")

# un texte étiqueté écrit par le programme est rangé ; un texte suivi va dans « Texte libre »
gui_app.replace_text_undoable(t2i.prompt, "[SETTING] A beach\n[CAMERA] Eye level")
ok("texte étiqueté rangé", ed.boxes["SETTING"].get("1.0", "end-1c") == "A beach"
   and ed.boxes["MEDIUM"].get("1.0", "end-1c") == "")
t2i.prompt.insert("end", " and a dog")
ok("ajout de texte : texte libre, cases gardées", ed.boxes["FREE"].get("1.0", "end-1c") == "and a dog"
   and ed.boxes["CAMERA"].get("1.0", "end-1c") == "Eye level")
gui_app.replace_text_undoable(t2i.prompt, "an old prompt written in one paragraph")
ok("ancien prompt : texte libre", ed.boxes["FREE"].get("1.0", "end-1c") == "an old prompt written in one paragraph")

# plusieurs personnes
ed.clear(); pump()
ed.add_person("The man on the left wears a hat"); ed.add_person("The man on the right holds a rifle"); pump()
ok("＋ Personne : deux cases", len(ed.person_rows) == 2 and "[PERSON 2]" in ed.labeled())
ed.remove_person(ed.person_rows[0][1]); pump()
ok("✕ : personne retirée, renumérotée", len(ed.person_rows) == 1
   and ed.labeled() == "[PERSON 1] The man on the right holds a rifle")

# grisé pendant une génération
t2i.prompt.configure(state="disabled")
ok("grisé : cases aussi", str(ed.boxes["POSE"].cget("state")) == "disabled")
t2i.prompt.configure(state="normal")
t2i.prompt["state"] = "disabled"
ok("grisé par zone[\"state\"] : cases aussi", str(ed.boxes["POSE"].cget("state")) == "disabled")
t2i.prompt["state"] = "normal"
ok("dégrisé : cases modifiables", str(ed.boxes["POSE"].cget("state")) == "normal")

# prompts enregistrés : les cases sont gardées
ed.set_text("[MEDIUM] A portrait [LIGHTING] Hard light [PERSON 1] The woman smiles")
pump()
gui_app.simpledialog.askstring = lambda *a, **k: "essai cases"
gui_app.messagebox.askyesno = lambda *a, **k: True
def find_bar(w, kind):
    for c in w.winfo_children():
        if isinstance(c, gui_app.PromptLibraryBar) and c.library.path.stem == kind:
            return c
        r = find_bar(c, kind)
        if r:
            return r
bar = find_bar(t2i, "t2i")
bar.save(); ed.clear(); pump()
bar.choice.set("essai cases"); bar.load(); pump()
ok("prompt enregistré : cases retrouvées", ed.boxes["LIGHTING"].get("1.0", "end-1c") == "Hard light"
   and len(ed.person_rows) == 1)

# état mémorisé
state = t2i.get_state()
ok("état : forme étiquetée", "[LIGHTING] Hard light" in state["prompt"])

# ② -> ④ et ② -> ⑤
app.i2i._copy_t2i_prompt(); pump()
ok("② -> ④ : mêmes cases", app.i2i.prompt_parts.labeled() == ed.labeled())
gui_app.messagebox.askyesno = lambda *a, **k: True
app.receive_prompt(gui_app.prompt_for_transfer(t2i.prompt)); pump()
ok("② -> ⑤ : rangé dans les cases Wan", app.prompt_parts.boxes["SUBJECT"].get("1.0", "end-1c").startswith("A portrait")
   and app.prompt_parts.boxes["MOOD"].get("1.0", "end-1c") == "Hard light")

# ⑤ : mouvement de caméra dans la case Caméra, action dans la case Action
app.prompt_parts.clear(); pump()
app._append_to_prompt("the camera pans to the left", tag="CAMERA")
app._append_to_prompt("he turns around", tag="ACTION"); pump()
ok("⑤ : caméra et action dans leur case", app.prompt_parts.boxes["CAMERA"].get("1.0", "end-1c")
   == "the camera pans to the left" and app.prompt_parts.boxes["ACTION"].get("1.0", "end-1c") == "he turns around")
ok("⑤ : texte du modèle sans étiquette", app.prompt.get("1.0", "end-1c")
   == "he turns around. the camera pans to the left")

# ✨ Corriger : une ligne par catégorie, libellés lisibles ; Remplacer range dans les cases
gui_app.messagebox.showerror = lambda *a, **k: None
dlg = gui_app.PromptCorrectionDialog(t2i, "chroma")
end = time.time() + 20
while time.time() < end and (dlg.worker is None or dlg.worker.is_alive()):
    pump(0.2)
pump(0.3)
before = dlg.before.get("1.0", "end-1c")
ok("✨ : ligne par catégorie", "[Genre, plan, sujet] A portrait" in before and "[Lumière] Hard light" in before)
gui_app.PromptCorrectionDialog._set_text(dlg.after_text, "[Genre, plan, sujet] A portrait.\n[Lumière] Soft window light")
dlg.replace_btn.configure(state="normal")
dlg._replace(); pump()
ok("✨ Remplacer : rangé dans les cases", ed.boxes["LIGHTING"].get("1.0", "end-1c") == "Soft window light")

# ⑦ : plan
seq_tab = app.sequence_tab
if not seq_tab.seq.plans:
    seq_tab.seq.plans.append(__import__("sequence").Plan())
seq_tab.current = 0
seq_tab.prompt_parts.set_text("[ACTION] He walks toward the camera\n[CAMERA] The camera moves backward")
pump(0.5)
plan = seq_tab.seq.plans[0]
ok("⑦ : plan gardé avec ses cases (une ligne)", plan.prompt == "[ACTION] He walks toward the camera [CAMERA] The camera moves backward")
ok("⑦ : liste des plans sans étiquette", "[" not in pp.plain(plan.prompt, "wan"))

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
