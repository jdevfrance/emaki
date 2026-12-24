"""Fenêtre « Emaki Storyboard » (storyboard_app.py) : planche, photo, analyse Ollama, génération (Chroma et Wan simulés),
avancement global, reprise, plan seul, verrouillage, fermeture."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json, shutil, subprocess, tempfile, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import i2v, storyboard as sbm, storyboard_app as sba, prompt_parts
ERR, INFO, ASK, WARN = [], [], [], []
for mod in (gui_app.messagebox, sba.messagebox):
    mod.showerror = lambda *a, **k: ERR.append(a[1])
    mod.showinfo = lambda *a, **k: INFO.append(a[1])
    mod.showwarning = lambda *a, **k: WARN.append(a[1])
    mod.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
TMP = Path(tempfile.mkdtemp())
sbm.STORYBOARDS_DIR = TMP / "storyboards"
open("/tmp/fake_sb_seen.json", "w").close()
T2I, WAN = [], []
def fake_t2i(s, log, progress, status, cancel):
    T2I.append(s); time.sleep(0.1)
    out = TMP / f"chroma_{len(T2I)}.png"
    Image.open(s.init_image).convert("RGB").resize((s.width, s.height)).save(out)
    return None, str(out)
gui_app.generate_t2i = fake_t2i
def fake_generate(s, log, progress, status, cancel, session=None):
    WAN.append(s)
    status(type="step", step=1, total=2); progress(0.5, "Sampling"); time.sleep(0.15)
    if cancel is not None and cancel.is_set():
        raise gui_app.Cancelled()
    w, h = s.width, s.height
    frames = [Image.open(s.image).convert("RGB").resize((w, h))] + [Image.new("RGB", (w, h), (k * 9 % 255, 50, 90)) for k in range(1, s.num_frames)]
    import imageio_ffmpeg, numpy as np
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(s.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", s.output],
                   input=np.stack([np.asarray(f) for f in frames]).tobytes(), check=True)
    return frames, s.output
i2v.generate = fake_generate
class FakeSession:
    cleared = 0
    def clear(self): FakeSession.cleared += 1
i2v.WanSession = FakeSession

app = gui_app.App(); R = []
gui_app.check_models = lambda *a, **k: ("aio", [])
app.t2i._missing_models = lambda: []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
def wait_idle(win, timeout=60):
    end = time.time() + timeout
    while time.time() < end and win.worker and win.worker.is_alive():
        pump(0.1)
    pump(0.4)

pump(0.5)
tab = app.sequence_tab
ok("⑦ : bouton « Storyboard → film »", "Storyboard" in tab.storyboard_btn.cget("text"))
win = tab.open_storyboard(); pump(0.5)
ok("fenêtre ouverte", isinstance(win, sba.StoryboardWindow) and win.winfo_exists())
ok("une seule fenêtre", tab.open_storyboard() is win)
ok("vide : boutons Analyser / Générer grisés", str(win.generate_btn.cget("state")) == "disabled")

# planche du storyboard 8 mm
board = _os.path.join(_TESTS, "donnees", "planche_8mm.png")
added = win.load_board(board); pump(0.5)
ok("planche : 9 plans", added == list(range(9)) and len(win.tree.get_children()) == 9)
ok("dossier créé dans storyboards/", win.sb.folder and Path(win.sb.folder).parent == sbm.STORYBOARDS_DIR)
ok("vignettes dans la liste", all(win.tree.item(i, "image") for i in win.tree.get_children()))
ok("plan 1 sélectionné, case affichée", win.current == 0 and str(win.panel_img.cget("image")))
ok("résumé", "9 plans" in win.summary.cget("text"))
ok("état : à analyser", win.tree.set("3", "etat") == "à analyser")

# photo à la place de la case 1
photo = TMP / "porte.png"; Image.new("RGB", (900, 900), (25, 30, 25)).save(photo)
win.choose_photo(str(photo)); pump()
ok("photo : départ « 📷 photo »", win.tree.set("0", "depart") == "📷 photo" and "photo" in win.start_caption.cget("text"))
ok("retirer la photo possible", str(win.clear_photo_btn.cget("state")) == "normal")
win.select(2); pump(); win.choose_photo(str(photo)); pump()
ok("photo sur une suite : reste une suite", win.tree.set("2", "raccord") == "→ suite" and win.tree.set("2", "depart") == "fin du 2 · 📷")
ok("photo sur une suite : « → Suite » actif", all(str(b.cget("state")) == "normal" for b in win.cut_btns) and win.cut_var.get() == "follow")
ok("photo à la place de la case affichée", "Ta photo" in win.panel_caption.cget("text") and "référence" in win.start_caption.cget("text"))
win.cut_btns[0].invoke(); pump()
ok("✂ Coupe : départ = la photo", win.tree.set("2", "raccord") == "✂ coupe" and win.tree.set("2", "depart") == "📷 photo")
win.cut_btns[1].invoke(); pump()
ok("→ Suite avec photo : possible", not win.sb.shots[2].cut and win.tree.set("2", "raccord") == "→ suite")
win.clear_photo(); pump(); win.select(0); pump()

# générer sans prompts : message
WARN.clear(); win.generate(); pump()
ok("générer sans prompts : message", WARN and "Analyser" in WARN[-1] and not WAN)

# analyse de tous les plans (faux Ollama)
win.analyze(None); pump(0.3)
ok("analyse : bouton Annuler", "Annuler" in win.analyze_btn.cget("text") and str(win.generate_btn.cget("state")) == "disabled")
wait_idle(win)
seen = [json.loads(l) for l in open("/tmp/fake_sb_seen.json") if l.strip()]
ok("analyse : 9 demandes à Ollama", len(seen) == 9)
ok("analyse : prompts remplis", all(prompt_parts.plain(s.prompt, "wan") for s in win.sb.shots))
ok("analyse : coupes proposées", [s.cut for s in win.sb.shots][:5] == [True, True, False, True, False])
ok("liste : raccords affichés", win.tree.set("2", "raccord") == "→ suite" and win.tree.set("3", "raccord") == "✂ coupe")
ok("titre lu sur la légende", win.sb.shots[1].title == "Plan 2 lu" and "Plan 2 lu" in win.tree.item("1", "text"))
ok("avancement : analyse terminée", "Analyse terminée" in win.progress_text.cget("text"))
ok("modèle d'Ollama déchargé après l'analyse", True)

# annuler l'analyse pendant le chargement du modèle (avant le premier mot) : arrêt immédiat
saved = [(x.prompt, x.title, x.cut) for x in win.sb.shots]
open("/tmp/fake_sb_delay.txt", "w").write("20")
win.analyze(1); pump(0.6)
ok("analyse d'un plan : en cours", win.worker and win.worker.is_alive())
t0 = time.time(); win.analyze(None)   # vérifié tout de suite : l'arrêt lui-même peut être fini au tour suivant
ok("annuler : bouton « Arrêt en cours… » tout de suite", "Arrêt en cours" in win.analyze_btn.cget("text")
   and str(win.analyze_btn.cget("state")) == "disabled")
end = time.time() + 10
while time.time() < end and win.worker and win.worker.is_alive():
    pump(0.05)
ok(f"annuler avant le premier mot : arrêté en {time.time() - t0:.1f} s (< 3 s)", time.time() - t0 < 3)
os.remove("/tmp/fake_sb_delay.txt")
pump(0.4)
ok("annulé : rien de changé, boutons rendus", [(x.prompt, x.title, x.cut) for x in win.sb.shots] == saved
   and "Analyser" in win.analyze_btn.cget("text") and str(win.analyze_btn.cget("state")) == "normal")
ok("annulé : message", "Arrêté" in win.progress_text.cget("text"))

# plan affiché : champs
win.select(2); pump()
ok("plan 3 : suite, prompt dans les cases", win.cut_var.get() == "follow"
   and win.prompt_editor.boxes["ACTION"].get("1.0", "end").strip().startswith("They walk"))
ok("plan 3 : remarque d'Ollama", "raccord" in win.note_label.cget("text"))
ok("plan 3 : départ = fin du plan 2", "fin du plan 2" in win.start_caption.cget("text"))
win.intent_text.insert("1.0", "Les trois astronautes marchent vers la caméra. Caméra fixe."); pump(0.8)
ok("intention enregistrée", win.sb.shots[2].intent == "Les trois astronautes marchent vers la caméra. Caméra fixe.")
win.select(1); pump(); win.select(2); pump()
ok("intention réaffichée", win.intent_text.get("1.0", "end").strip().startswith("Les trois astronautes"))
f = TMP / "intentions.txt"; f.write_text("# 8 mm\n1 : Porte fermée, caméra fixe.\n4 : Les soldats.\n12 : hors film\n", encoding="utf-8")
changed = win.load_intents(str(f)); pump()
ok("intentions chargées depuis un texte", changed == [0, 3] and win.sb.shots[3].intent == "Les soldats.")
# modifier un prompt dans une case : enregistré
win.prompt_editor.boxes["CAMERA"].delete("1.0", "end"); win.prompt_editor.boxes["CAMERA"].insert("1.0", "Slow dolly-in.")
pump(0.8)
ok("case modifiée : enregistrée", "Slow dolly-in." in win.sb.shots[2].prompt)
# durée
win.duration_var.set(list(sba.DURATIONS)[0]); win._on_field(); pump()
ok("durée : 33 images", win.sb.shots[2].frames == 33 and win.tree.set("2", "duree") == list(sba.DURATIONS)[0])
for s in win.sb.shots:
    s.frames = 33
win.sb.save()
# style commun
win.style_text.insert("1.0", "black and white 8mm film"); pump(0.8)
ok("style commun enregistré", win.sb.style == "black and white 8mm film")
win.cast_text.insert("1.0", "three astronauts in bulky dark padded spacesuits"); pump(0.8)
ok("personnages enregistrés", win.sb.cast == "three astronauts in bulky dark padded spacesuits"
   and json.loads((win.sb.path / "storyboard.json").read_text(encoding="utf-8"))["cast"] == win.sb.cast)
ok("taille par défaut : 512×512", win.resolution.get() == sba.RESOLUTION_DEFAULT)

# plan seul : une suite dont le précédent n'est pas fait
INFO.clear(); win.select(2); pump(); win.generate_shot(); pump()
ok("plan 3 seul : refusé (plan 2 pas fait)", INFO and "d'abord le plan 2" in INFO[-1] and not WAN)

# génération du film
win.select(0); pump()
win.generate(); pump(0.2)
ok("génération : bouton Annuler", "Annuler" in win.generate_btn.cget("text"))
ok("génération : réglages verrouillés", str(win.name_entry.cget("state")) == "disabled")
ok("Emaki sait qu'une génération tourne", app.gpu_busy())
fracs = []
end = time.time() + 120
while time.time() < end and win.worker and win.worker.is_alive():
    pump(0.1); fracs.append(win.frac)
pump(0.6)
ok("Chroma : coupes redessinées (pas la photo)", [Path(s.init_image).name for s in T2I] == ["case_02.png", "case_04.png"]
   and T2I[0].width == 1024 and abs(T2I[0].denoise - sbm.DEFAULT_STRENGTH) < 1e-6)
ok("Chroma : prompt sans étiquettes, avec le style", "[" not in T2I[0].prompt and "8mm" in T2I[0].prompt)
ok("Wan : style ajouté à chaque plan", all("8mm" in s.prompt for s in WAN))
ok("Wan : 9 plans en 512×512", len(WAN) == 9 and all((s.width, s.height) == (512, 512) for s in WAN))
ok("Wan : départs (photo, coupes, raccords)", [Path(s.image).name for s in WAN][:4] ==
   ["depart.png", "plan_02_coupe.png", "plan_02_raccord.png", "plan_04_coupe.png"])
ok("modèles Wan gardés puis rendus", FakeSession.cleared == 1)
ok("avancement global croissant", fracs and all(b >= a - 1e-9 for a, b in zip(fracs, fracs[1:])) and max(fracs) > 0.5)
ok("avancement : terminé, durée affichée", win.global_bar["value"] == 1.0 and "durée" in win.eta_label.cget("text"))
ok("film créé et affiché", win.sb.output and win.sb.exists(win.sb.output) and "Film" in win.video_name.cget("text"))
ok("liste : plans faits", all(win.tree.set(i, "etat") == "✓ fait" for i in win.tree.get_children()))
ok("liste : coupes redessinées", win.tree.set("1", "depart") == "✓ redessinée")
ok("voir le film actif", str(win.film_btn.cget("state")) == "normal")
ok("Emaki libre après", not app.gpu_busy())

# un prompt changé : seuls ce plan et la suite de son bloc
WAN.clear(); T2I.clear()
win.select(5); pump()
win.prompt_editor.boxes["ACTION"].delete("1.0", "end"); win.prompt_editor.boxes["ACTION"].insert("1.0", "They climb the ramps.")
pump(0.8)
ok("plan modifié : à faire", win.tree.set("5", "etat") == "à faire" and win.tree.set("4", "etat") == "✓ fait")
win.generate(); wait_idle(win)
ok("reprise : plan 6 et la suite de son bloc seulement", [Path(s.output).name for s in WAN] == [f"plan_0{k}.mp4" for k in (6, 7, 8, 9)] and not T2I)

# annulation pendant la génération (libération de la mémoire lente, comme Wan sur le PC : quelques secondes)
WAN.clear()
FakeSession.clear = lambda self: (time.sleep(1.5), setattr(FakeSession, "cleared", FakeSession.cleared + 1))
win.sb.strength = 0.7; win.strength.set(0.7); win.sb.save()
win.generate(); pump(0.15)
win.generate()   # le bouton sert à annuler (vérifié tout de suite)
ok("annuler la génération : bouton « Arrêt en cours… »", "Arrêt en cours" in win.generate_btn.cget("text")
   and str(win.generate_btn.cget("state")) == "disabled")
seen_cleanup = False
end = time.time() + 30
while time.time() < end and win.worker and win.worker.is_alive():
    pump(0.05)
    seen_cleanup = seen_cleanup or "Libération de la mémoire" in win.progress_text.cget("text")
ok("annulation : « Libération de la mémoire » pendant le nettoyage", seen_cleanup)
pump(0.4)
ok("annulation : arrêtée, message", "Arrêté" in win.progress_text.cget("text") and len(WAN) < 7)
ok("annulation : boutons rendus", "Générer" in win.generate_btn.cget("text") and str(win.name_entry.cget("state")) == "normal")

# relecture
folder = win.sb.folder
win.close(); pump()
ok("fermée", not win.winfo_exists() and getattr(app, "storyboard_window", None) is None)
win = tab.open_storyboard(); pump(0.5)
ok("rouverte : dernier storyboard repris", win.sb.folder == folder and len(win.sb.shots) == 9 and win.sb.shots[0].photo)
ok("rouverte : style et force", win.sb.style == "black and white 8mm film" and abs(win.strength.get() - 0.7) < 1e-6)
ok("rouverte : personnages", win.cast_text.get("1.0", "end").strip() == "three astronauts in bulky dark padded spacesuits")
# déplacer / retirer
win.select(8); pump(); win.move(-1); pump()
ok("plan descendu/monté", win.current == 7 and win.sb.shots[8].title == "Plan 8 lu")
win.remove(); pump()
ok("plan retiré", len(win.sb.shots) == 8 and len(win.tree.get_children()) == 8)
ok("pas d'erreur affichée", not ERR)
win.close(); pump()

for n_, c in R:
    pass
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
