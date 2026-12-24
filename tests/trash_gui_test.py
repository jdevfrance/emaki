"""« 🗑 » sous l'aperçu : supprimer du disque l'image ou la vidéo générée, avec confirmation (2026.12.21-3)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, time, shutil
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
ASK, INFO, ERR = [], [], []
answer = {"yes": True}
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), answer["yes"])[1]
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.5)
OUT = gui_app.ROOT / "outputs" / "images" / "_test_corbeille"
OUT.mkdir(parents=True, exist_ok=True)
t2i = app.t2i

def make(name, folder=OUT):
    p = folder / name
    Image.new("RGB", (64, 64), "red").save(p)
    return p

# bouton présent sous le ✕
buttons = [w for w in t2i.viewer.winfo_children() if isinstance(w, gui_app.ttk.Button)]
ok("② : ✕ et 🗑 dans l'aperçu", {b.cget("text") for b in buttons} >= {"✕", "🗑"})
trash = next(b for b in buttons if b.cget("text") == "🗑")
ok("🗑 placé sous le ✕", int(trash.place_info()["y"]) > 6)
ok("⑤, ⑥, ④, face swap : 🗑 aussi", all(any(isinstance(w, gui_app.ttk.Button) and w.cget("text") == "🗑"
                                            for w in area.winfo_children())
                                        for area in (app.player.screen.master, app.s2v.player.screen.master,
                                                     app.i2i.viewer, app.faceswap.viewer if hasattr(app, "faceswap")
                                                     else app.i2i.viewer)))

# rien d'affiché : message, rien supprimé
t2i.clear_output(quiet=True)
t2i.delete_output()
ok("rien d'affiché : message", INFO and "rien à supprimer" in INFO[-1])

# image générée + version retouchée : confirmation, les deux supprimées, aperçu vidé
img = make("chroma_essai_1.png"); ret = make("chroma_essai_1_retouche.png")
t2i._show_image(str(ret)) if hasattr(t2i, "_show_image") else None
t2i.last_image = str(ret); pump()
answer["yes"] = False
t2i.delete_output()
ok("refus : fichiers gardés", img.exists() and ret.exists() and t2i.last_image == str(ret))
ok("confirmation : noms et Corbeille/définitif", "chroma_essai_1_retouche.png" in ASK[-1] and "chroma_essai_1.png" in ASK[-1]
   and ("Corbeille" in ASK[-1] or "définitive" in ASK[-1]))
answer["yes"] = True
t2i.delete_output(); pump()
ok("oui : original et retouche supprimés", not img.exists() and not ret.exists())
ok("aperçu vidé", t2i.last_image is None)

# image hors des dossiers de sortie : avertissement
other = gui_app.Path("/tmp/_photo_perso_test"); other.mkdir(exist_ok=True)
mine = make("ma_photo.png", other)
t2i.last_image = str(mine)
answer["yes"] = False
t2i.delete_output()
ok("hors outputs : avertissement « une de vos propres images »", "propres images" in ASK[-1] and mine.exists())

# image servant de départ dans ⑤ : avertissement
used = make("chroma_essai_2.png")
app.image_path = str(used); t2i.last_image = str(used)
t2i.delete_output()
ok("image de départ de ⑤ : avertissement", "image de départ dans ⑤" in ASK[-1])
app.image_path = None

# onglet en cours de génération : rien
class Busy:
    def is_alive(self): return True
t2i.worker = Busy(); answer["yes"] = True
n = len(ASK)
t2i.delete_output()
ok("onglet qui génère : rien supprimé", used.exists() and len(ASK) == n)
t2i.worker = None

# ⑤ vidéo
vid = OUT / "film_essai.mp4"; vid.write_bytes(b"x")
app.last_video = str(vid)
app.delete_i2v_output(); pump()
ok("⑤ : vidéo supprimée, aperçu vidé", not vid.exists() and app.last_video is None)

# ⑥ vidéo et sa version sans son
s2v = app.s2v
v = OUT / "chant_s2v.mp4"; v.write_bytes(b"x"); silent = OUT / "chant_s2v_sans_son.mp4"; silent.write_bytes(b"x")
s2v.last_video = str(v)
s2v.delete_output(); pump()
ok("⑥ : vidéo et version sans son supprimées", not v.exists() and not silent.exists() and s2v.last_video is None)

# fonction seule : suppression définitive
f = make("a_supprimer.png")
ok("send_to_trash définitif", gui_app.send_to_trash([f], permanent=True) == [] and not f.exists())
ok("pas d'erreur affichée", not ERR)

shutil.rmtree(OUT, ignore_errors=True); shutil.rmtree(other, ignore_errors=True)
for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
