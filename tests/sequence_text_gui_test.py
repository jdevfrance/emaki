"""⑦ Séquence : enregistrer les plans en texte « 1 : … » et les recharger."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, tempfile, time
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from pathlib import Path
from PIL import Image
import sequence
ERR, WARN, ASK = [], [], []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
gui_app.messagebox.showwarning = lambda *a, **k: WARN.append(a[1])
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), True)[1]
TMP = Path(tempfile.mkdtemp())
IMG = TMP / "start.png"; Image.new("RGB", (640, 360), (200, 120, 60)).save(IMG)
app = gui_app.App(); tab = app.sequence_tab; R = []
def ok(n, c): R.append((n, bool(c))); print(("OK   " if c else "ÉCHEC"), n, flush=True)
def setp(t): tab.prompt.delete("1.0", "end"); tab.prompt.insert("1.0", t); tab.update()
def s1():
    tab.root_var.set(str(TMP / "seqs"))
    tab.set_start_image(str(IMG))
    tab.thread.insert("1.0", "Un homme seul sur la plage."); tab.update()
    setp("il marche vers la mer")
    tab.frames_var.set(tab._frames_label(49)); tab._on_frames()
    tab.add_plan(); setp("il s'assoit"); tab.frames_var.set(tab._frames_label(65)); tab._on_frames()
    out = tab.export_text(TMP / "plans.txt")
    text = Path(out).read_text(encoding="utf-8")
    ok("fichier texte « 1 : … »", "1 (3,1 s) : il marche vers la mer" in text and "2 (4,1 s) : il s'assoit" in text
       and "Fil conducteur : Un homme seul sur la plage." in text)
    tab.save()
    ok("plans.txt dans le dossier de la séquence", (tab.seq.path / "plans.txt").read_text(encoding="utf-8") == text)
    # plans 1 fait (simulé) puis chargement d'un texte modifié
    p0 = tab.seq.plans[0]
    (tab.seq.path / "plan_01.mp4").write_bytes(b"x"); Image.new("RGB", (8, 8)).save(tab.seq.path / "plan_01_fin.png")
    p0.status, p0.video, p0.last_frame = "done", "plan_01.mp4", "plan_01_fin.png"
    p1 = tab.seq.plans[1]
    (tab.seq.path / "plan_02.mp4").write_bytes(b"x"); Image.new("RGB", (8, 8)).save(tab.seq.path / "plan_02_fin.png")
    p1.status, p1.video, p1.last_frame = "done", "plan_02.mp4", "plan_02_fin.png"
    (TMP / "edit.txt").write_text("Fil conducteur : Un homme, la mer, le matin.\n\n1 : il marche vers la mer\n"
                                  "2 : il s'assoit lentement\n   sur le sable\n3 (2 s) : il regarde l'horizon\n", encoding="utf-8")
    ASK.clear()
    ok("chargement accepté", tab.import_text(TMP / "edit.txt"))
    seq = tab.seq
    ok("3 plans, prompts du fichier", [p.prompt for p in seq.plans] == ["il marche vers la mer",
       "il s'assoit lentement sur le sable", "il regarde l'horizon"])
    ok("plan 1 inchangé : reste fait", seq.plans[0].done and seq.plans[0] is p0)
    ok("plan 2 changé : à refaire", seq.plans[1].status == "todo" and ASK and "plans 2 et suivants" in ASK[0])
    ok("durée : gardée sans durée, lue sinon", seq.plans[0].frames == 49 and seq.plans[1].frames == 65 and seq.plans[2].frames == 33)
    ok("fil conducteur chargé", seq.thread == "Un homme, la mer, le matin." and tab.thread.get("1.0", "end").strip() == seq.thread)
    ok("liste et champ à jour", len(tab.tree.get_children()) == 3 and tab.prompt.get("1.0", "end").strip() == seq.plans[tab.current].prompt)
    tab.select_plan(1); tab.update()
    ok("champ du plan 2", tab.prompt.get("1.0", "end").strip() == "il s'assoit lentement sur le sable")
    # ANSI (Bloc-notes ancien) et sans numéros
    (TMP / "ansi.txt").write_bytes("il marche\n\nil s'arrête près de l'eau\n".encode("cp1252"))
    ok("ANSI, un plan par paragraphe", tab.import_text(TMP / "ansi.txt") and [p.prompt for p in tab.seq.plans] == ["il marche", "il s'arrête près de l'eau"])
    (TMP / "dur.txt").write_text("1 (5 s) : il marche\n2 (3,1 s) : il s'arrête près de l'eau\n", encoding="utf-8")
    before = tab.seq.plans[0]
    tab.import_text(TMP / "dur.txt")
    ok("durée changée : plan à refaire, durée lue", tab.seq.plans[0] is not before and tab.seq.plans[0].frames == 81
       and tab.seq.plans[1].frames == 49 and tab.frames_var.get() == tab._frames_label(tab.seq.plans[tab.current].frames))
    (TMP / "vide.txt").write_text("# rien\n\n", encoding="utf-8")
    ok("fichier sans plan : refusé", not tab.import_text(TMP / "vide.txt") and WARN and len(tab.seq.plans) == 2)
    tab.save()
    again = sequence.Sequence.load(tab.seq.path)
    ok("enregistré", [p.prompt for p in again.plans] == ["il marche", "il s'arrête près de l'eau"])
    ok("pas d'erreur", not ERR)
    app._on_close()
app.after(1500, s1); app.mainloop()
bad = [n for n, c in R if not c]
print(f"{len(R) - len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
