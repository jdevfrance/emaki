"""⑦ Séquence : fenêtre « ✨ Créer avec Ollama… » (règle de caméra, plans en lignes, ↻ réécrire un plan, texte brut,
Affiner, versions ← →, réflexion repliable, Remplacer et créer l'image) et « 🔁 Adapter les plans… »."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, tempfile, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import sequence
ERR, WARN, ASK, INFO = [], [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showwarning = lambda *a, **k: WARN.append(a[1])
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
if os.path.exists("/tmp/fake_decoup_seen.json"): os.remove("/tmp/fake_decoup_seen.json")
TMP = Path(tempfile.mkdtemp())
T2I = []
def fake_t2i(s, log, progress, status, cancel):
    T2I.append(s); out = TMP / "chroma.png"; img = Image.new("RGB", (s.width, s.height), (20, 90, 160)); img.save(out); return img, str(out)
gui_app.generate_t2i = fake_t2i
app = gui_app.App(); tab = app.sequence_tab; R = []
app.t2i._missing_models = lambda: []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def seen(): return [json.loads(l) for l in open("/tmp/fake_decoup_seen.json")]
dlg = lambda: getattr(app, "sequence_dialog", None)
def wait(cond, then, timeout=30, t0=None):
    t0 = t0 or time.time()
    if cond() or time.time() - t0 > timeout: app.after(80, then)
    else: app.after(100, lambda: wait(cond, then, timeout, t0))
idle = lambda d: d.worker is None and str(d.start_btn.cget("state")) == "normal"
st = lambda w: str(w.cget("state"))

def s1():
    app.notebook.select(tab); tab.root_var.set(str(TMP / "seqs"))
    app.prompt_ia.model_var.set("huihui_ai/gemma-4-abliterated:12b-qat"); app.prompt_ia.think_var.set(True)
    INFO.clear(); tab.open_ollama("adapt")
    ok("adapter sans image : message", INFO and "image de départ" in INFO[-1] and dlg() is None)
    tab.thread.insert("1.0", "Un homme seul, ambiance calme. Caméra : garder le cadrage"); tab.update()
    d = tab.open_ollama("create"); app.update()
    ok("règle de caméra reprise du fil conducteur", d.camera.get("1.0", "end").strip() == "garder le cadrage"
       and d.thread_story == "Un homme seul, ambiance calme.")
    ok("sans proposition : boutons grisés", st(d.apply_btn) == "disabled" and st(d.refine_btn) == "disabled"
       and not d.apply_image_btn.winfo_ismapped() and "Pour commencer" in d.empty.cget("text"))
    ok("fenêtre indépendante (Agrandir de Windows)", not str(d.wm_transient()))
    d.toggle_zoom(); app.update()
    ok("plein écran", d.zoomed and d._is_zoomed() and d.zoom_btn.cget("text").startswith("🗗") and tab.dialog_zoomed)
    ok("F11 liée", bool(d.bind("<F11>")))
    d.toggle_zoom(); app.update()
    ok("F11 : taille normale", not d.zoomed and not d._is_zoomed() and d.zoom_btn.cget("text").startswith("⛶") and not tab.dialog_zoomed)
    d.toggle_zoom(); app.update()
    d.start()
    ok("description vide : refusé", "Écrivez d'abord" in d.status.cget("text") and d.job is None)
    d.source.insert("1.0", "Un homme marche vers la mer, s'arrête au bord de l'eau, puis s'assoit sur le sable.")
    d.length_var.set("15 s"); d.count_var.set("3")
    d.start()
    ok("demande en cours : GPU occupé, boutons grisés", app.gpu_busy() and st(d.start_btn) == "disabled" and d.cancel_btn.cget("text").startswith("■"))
    wait(lambda: idle(d), s2)

def s2():
    d = dlg(); v = d._current()
    m = seen()[-1]
    ok("message : règle de caméra et fil (sans la règle) envoyés", "<camera_rule>\ngarder le cadrage\n</camera_rule>" in m["text"]
       and "<current_thread>\nUn homme seul, ambiance calme.\n</current_thread>" in m["text"] and "about 15 seconds" in m["text"])
    ok("info : règle vérifiée", "Règle de caméra : envoyée, vérifiée pour Wan" in d.info.cget("text"))
    ok("plans en lignes", len(d.rows) == 3 and [r["var"].get() for r in d.rows] == ["5 s", "3 s", "4 s"]
       and d.rows[0]["text"].get("1.0", "end").startswith("The man walks slowly"))
    ok("départ et fil affichés", d.row_start.get("1.0", "end").startswith("A color photograph") and "Caméra :" in d.row_thread.get("1.0", "end"))
    ok("titre : plans et durée", "3 plans · 12 s" in d.prop_title.cget("text") and d.version_label.cget("text") == "version 1/2".replace("2", "1"))
    ok("règle corrigée signalée, garder ma version proposé", d.camera_note.cget("text").startswith("⚠ Corrigée pour Wan")
       and "distance constante" in d.camera_note.cget("text") and d.keep_btn.winfo_ismapped())
    ok("notes en orange", "⚠ Caméra" in d.notes.cget("text"))
    ok("boutons prêts", st(d.apply_btn) == "normal" and d.apply_image_btn.winfo_ismapped() and st(d.refine_btn) == "normal"
       and st(d.prev_btn) == "disabled" and st(d.next_btn) == "disabled")
    ok("réflexion gardée, repliée après la réponse", d.think_box.winfo_ismapped() and "Let me look" in d.thinking.get("1.0", "end") and "mots" in d.think_title.cget("text") and not d.think_open)
    ok("réflexion repliée", not d.think_body.winfo_ismapped() and d.think_title.cget("text").startswith("▸"))
    d._toggle_think(); app.update()
    ok("réflexion dépliée", d.think_body.winfo_ismapped() and d.think_title.cget("text").startswith("▾"))
    d._toggle_think(); app.update()
    d._keep_camera()
    ok("garder ma version", "Caméra : garder le cadrage" in d._current()["thread"] and "gardée" in d.camera_note.cget("text")
       and not d.keep_btn.winfo_ismapped() and d._current()["thread"].startswith("Un homme seul face à la mer"))
    d.rows[2]["var"].set("2 s"); d._on_duration(d.rows[2])
    ok("durée changée", d._current()["plans"][2][1] == 33 and "10 s" in d.prop_title.cget("text"))
    d.rows[0]["text"].delete("1.0", "end"); d.rows[0]["text"].insert("1.0", "The man walks toward the sea, edited.")
    d._toggle_view(); app.update()
    raw = d.result.get("1.0", "end")
    ok("texte brut à jour", d.result.winfo_ismapped() and "1 (5,1 s) : The man walks toward the sea, edited." in raw
       and "3 (2,1 s)" in raw and "Caméra : garder le cadrage" in raw and d.view_btn.cget("text") == "Vue par plans")
    d.result.delete("1.0", "end"); d.result.insert("1.0", raw.replace("1 (5,1 s)", "1 (4,1 s)"))
    d._toggle_view(); app.update()
    ok("retour aux lignes : modification du texte gardée", d.rows_frame.winfo_ismapped() and d.rows[0]["var"].get() == "4 s"
       and d._current()["plans"][0] == ("The man walks toward the sea, edited.", 65))
    d.rewrite(1)
    ok("réécriture : ligne marquée", d.pending == ("rewrite", 1) and st(d.rows[0]["btn"]) == "disabled")
    wait(lambda: idle(d), s3)

def s3():
    d = dlg(); v = d._current()
    m = seen()[-1]
    ok("message : plan 2 à réécrire, séquence actuelle", "<rewrite_shot>2</rewrite_shot>" in m["text"] and "<current_sequence>" in m["text"]
       and "1 (4,1 s) : The man walks toward the sea, edited." in m["text"] and "Caméra : garder le cadrage" in m["text"])
    ok("plan 2 réécrit seul, durée gardée", v["plans"][1][0].startswith("The man stops at the water's edge and turns his head")
       and v["plans"][1][1] == 49 and v["plans"][0][0] == "The man walks toward the sea, edited." and v["plans"][2][1] == 33)
    ok("nouvelle version", d.version_label.cget("text") == "version 2/2" and st(d.prev_btn) == "normal")
    d._go(-1)
    ok("← version 1", d.version_label.cget("text") == "version 1/2" and "turns his head" not in d.rows[1]["text"].get("1.0", "end"))
    d._go(1)
    d.refine(); 
    ok("affiner vide : message", "champ « Affiner »" in d.status.cget("text"))
    d.refine_var.set("plan 2 plus lent"); d.refine()
    wait(lambda: idle(d), s4)

def s4():
    d = dlg(); v = d._current()
    m = seen()[-1]
    ok("message : retouche demandée", "<change>\nplan 2 plus lent\n</change>" in m["text"] and "<current_sequence>" in m["text"])
    ok("proposition retouchée", "very slowly" in v["plans"][1][0] and d.version_label.cget("text") == "version 3/3" and d.refine_var.get() == "")
    ok("départ gardé", v["start"].startswith("A color photograph"))
    d._apply(create_image=True); app.update()
    ok("plans remplacés, fenêtre fermée", dlg() is None and len(tab.seq.plans) == 3 and "very slowly" in tab.seq.plans[1].prompt
       and tab.seq.start_mode == "prompt" and tab.seq.start_prompt.startswith("A color photograph"))
    wait(lambda: T2I and not (tab.worker and tab.worker.is_alive()), s5)

def s5():
    ok("image de départ créée dans la foulée", tab.seq.start_image is not None and T2I[-1].prompt.startswith("A color photograph"))
    d = tab.open_ollama("adapt")
    ok("adapter : lancé tout de suite", d.mode == "adapt" and "1 (5,1 s)" in d.source.get("1.0", "end"))
    wait(lambda: idle(d), s6)

def s6():
    d = dlg(); m = seen()[-1]
    ok("adapter : image envoyée", m["kind"] == "adapt" and m["images"] == 1)
    ok("adapter : plans en lignes, pas d'image à créer", len(d.rows) == 3 and "blue jacket" in d.rows[0]["text"].get("1.0", "end")
       and not d.apply_image_btn.winfo_ismapped())
    ASK.clear(); d._apply(); app.update()
    ok("plans adaptés, durées gardées", tab.seq.plans[0].prompt.startswith("The man in a blue jacket") and [p.frames for p in tab.seq.plans] == [81, 49, 65])
    d = tab.open_ollama("create")
    app.after(400, lambda: s6b(d))

def s6b(d):
    ok("rouverte en plein écran", d.zoomed and d.zoom_btn.cget("text").startswith("🗗"))
    ok("description reprise, image cochée", d.source.get("1.0", "end").startswith("Un homme marche") and d.use_image_var.get())
    d.start()
    wait(lambda: idle(d), s7)

def s7():
    d = dlg(); m = seen()[-1]
    ok("depuis l'image : pas de Départ", m["images"] == 1 and d.row_start is None and not d.apply_image_btn.winfo_ismapped())
    ASK.clear(); d._apply(); app.update()
    ok("2 plans, image gardée", len(tab.seq.plans) == 2 and tab.seq.start_image is not None and ASK)
    app.prompt_ia.model_var.set("absent:latest")
    d = tab.open_ollama("create"); d.start()
    wait(lambda: idle(d), s8)

def s8():
    d = dlg()
    ok("modèle absent : erreur, rien ne plante", ERR and "Échec" in d.status.cget("text") and st(d.start_btn) == "normal")
    d._close(force=True)
    ok("molette : zone retirée", all(not str(c).startswith(str(d)) for c in app._scroll_canvases))
    app._save_state()
    state = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("plein écran retenu", state["sequence"]["dialog_zoomed"] is True)
    ok("description sauvée", state["sequence"]["description"].startswith("Un homme marche"))
    app._on_close()

app.after(1500, s1); app.mainloop()
bad = [n for n, c in R if not c]
print(f"{len(R) - len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
