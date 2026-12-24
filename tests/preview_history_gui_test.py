"""« ← » / « → » sous le 🗑 de l'aperçu : parcourir les essais du dossier de sortie (2026.12.23-1 ; après 🗑 : la précédente par date, 2026.12.24-4)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, time, shutil
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
import numpy as np, imageio
ASK, INFO, ERR = [], [], []
answer = {"yes": True}
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), answer["yes"])[1]
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
BASE = gui_app.Path("/tmp/_emaki_historique")
shutil.rmtree(BASE, ignore_errors=True)
IMG, FS, VID = BASE / "images", BASE / "faceswap", BASE / "videos"
for d in (IMG, FS, VID):
    d.mkdir(parents=True)
gui_app.face_swap_engine.OUTPUT_DIR = FS
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.5)
t2i, i2i, fs, s2v = app.t2i, app.i2i, app.faceswap, app.s2v
t2i.output_dir.set(str(IMG)); i2i.output_dir.set(str(IMG)); s2v.output_dir.set(str(VID)); app.output_dir.set(str(VID))
clock = [time.time() - 1000]

def stamp(p):
    clock[0] += 10
    os.utime(p, (clock[0], clock[0]))
    return p

def img(name, folder=IMG, color="red"):
    p = folder / name
    Image.new("RGB", (64, 48), color).save(p)
    return stamp(p)

def vid(name):
    p = VID / name
    imageio.mimsave(p, [np.full((48, 64, 3), 40 * i, np.uint8) for i in range(4)], fps=8)
    return stamp(p)

def texts(area):
    return [w.cget("text") for w in area.winfo_children() if isinstance(w, gui_app.ttk.Button)]

# boutons présents, sous le 🗑, dans les cinq aperçus
areas = {"②": t2i.viewer, "④": i2i.viewer, "③": fs.viewer, "⑤": app.player.screen.master,
         "⑥": s2v.player.screen.master}
ok("← et → dans ②③④⑤⑥", all({"✕", "🗑", "←", "→"} <= set(texts(a)) for a in areas.values()))
ok("← sous 🗑, → sous ←", int(t2i.history.prev_btn.place_info()["y"]) > 44
   and int(t2i.history.next_btn.place_info()["y"]) > int(t2i.history.prev_btn.place_info()["y"]))

# dossier vide : boutons inactifs, rien ne se passe
t2i.clear_output(quiet=True); t2i.history.refresh()
ok("dossier vide : ← et → grisés", str(t2i.history.prev_btn.cget("state")) == "disabled"
   and str(t2i.history.next_btn.cget("state")) == "disabled")
ok("dossier vide : infobulle claire", "Aucune image générée" in t2i.history._tip(-1, "x"))

# ② : chronologie, sans les images de ④ ni les retouches
a = img("chroma_20261201-100000_1.png"); b = img("chroma_20261201-110000_2.png")
b_ret = img("chroma_20261201-110000_2_retouche.png", color="blue")
x = img("chroma_i2i_20261201-113000_9.png"); c = img("chroma_20261201-120000_3.png")
y = img("sdxl_i2i_20261201-123000_8.png")
ok("② : liste = ses essais, du plus ancien au plus récent", t2i._history_files() == [a, b, c])
ok("④ : liste = ses essais", i2i._history_files() == [x, y])
t2i.history.refresh()
ok("rien d'affiché : ← actif, → grisé", str(t2i.history.prev_btn.cget("state")) == "normal"
   and str(t2i.history.next_btn.cget("state")) == "disabled")
t2i.history.go(-1); pump()
ok("← : la plus récente", t2i.last_image == str(c) and t2i.base_image is not None)
ok("nom affiché dans l'en-tête", c.name in t2i.image_name.cget("text"))
t2i.history.go(-1); pump()
ok("← encore : la précédente", t2i.last_image == str(b))
t2i.history.go(-1); pump()
ok("← encore : la plus ancienne", t2i.last_image == str(a))
ok("au début : ← grisé", str(t2i.history.prev_btn.cget("state")) == "disabled")
ok("infobulle : déjà la plus ancienne", "déjà la plus ancienne" in t2i.history._tip(-1, "x"))
ok("← au début : rien ne change", t2i.history.go(-1) is False and t2i.last_image == str(a))
t2i.history.go(1); pump()
ok("→ : la suivante (plus récente)", t2i.last_image == str(b))
ok("infobulle → : nom et position", c.name in t2i.history._tip(1, "x") and "3 / 3" in t2i.history._tip(1, "x"))

# une retouche affichée se repère par son original
t2i._show_image(str(b_ret)); pump()
t2i.history.go(1); pump()
ok("retouche affichée : → donne l'essai d'après", t2i.last_image == str(c))
ok("à la fin : → grisé", str(t2i.history.next_btn.cget("state")) == "disabled")

# image d'ailleurs affichée : ← repart du plus récent
other = BASE / "perso"; other.mkdir()
t2i._show_image(str(img("ma_photo.png", other))); pump()
t2i.history.go(-1); pump()
ok("image d'ailleurs : ← donne la plus récente", t2i.last_image == str(c))

# 🗑 : l'essai précédent par date s'affiche (sinon le plus proche), quelle que soit la façon dont l'image est venue
t2i.history.go(-1); pump()                     # b
answer["yes"] = True
t2i.delete_output(); pump()
ok("🗑 : supprime l'image affichée (et sa retouche)", not b.exists() and not b_ret.exists() and a.exists() and c.exists())
ok("🗑 : la précédente par date s'affiche", t2i.last_image == str(a) and a.name in t2i.image_name.cget("text"))
d = img("chroma_20261201-130000_4.png"); e = img("chroma_20261201-140000_5.png")
t2i.history.go(1); pump()                      # c, en descendant (→)
t2i.delete_output(); pump()
ok("🗑 après → : la précédente aussi (pas la suivante)", not c.exists() and t2i.last_image == str(a))
t2i.history.go(1); pump(); t2i.history.go(1); pump()   # e, la plus récente
t2i.delete_output(); pump()
ok("🗑 sur la plus récente : la précédente s'affiche", not e.exists() and t2i.last_image == str(d))
ok("flèches à jour après 🗑", str(t2i.history.next_btn.cget("state")) == "disabled"
   and str(t2i.history.prev_btn.cget("state")) == "normal")
g = img("chroma_20261201-150000_7.png"); t2i._show_image(str(g)); pump()   # comme une nouvelle génération
t2i.delete_output(); pump()
ok("🗑 juste après une génération : la précédente s'affiche (plus de zone vierge)", not g.exists() and t2i.last_image == str(d))
# image ouverte d'ailleurs : placée d'après sa date
o = BASE / "perso" / "ancienne.png"; Image.new("RGB", (64, 48), "white").save(o)
os.utime(o, (os.path.getmtime(a) + 1, os.path.getmtime(a) + 1))   # juste après a, avant d
t2i._show_image(str(o)); pump()
t2i.delete_output(); pump()
ok("🗑 sur une image d'ailleurs : la plus proche par date avant elle", not o.exists() and t2i.last_image == str(a))
t2i.history.go(-1); pump()   # a (la plus ancienne, déjà affichée : ← grisé)
t2i._show_image(str(a)); pump()
t2i.delete_output(); pump()
ok("🗑 sur la plus ancienne : la plus proche (après elle) s'affiche", not a.exists() and t2i.last_image == str(d))
answer["yes"] = False
t2i.delete_output(); pump()
ok("🗑 refusé : rien ne change", d.exists() and t2i.last_image == str(d))
answer["yes"] = True
t2i.delete_output(); pump()
ok("🗑 sur la dernière qui reste : aperçu vide", not d.exists() and t2i.last_image is None)
h = img("chroma_20261201-160000_8.png")
t2i.history.go(-1); pump()
# ✕ agit sur l'image chargée
t2i.clear_output(); pump()
ok("✕ : aperçu vidé, fichier gardé", t2i.last_image is None and h.exists())

# onglet qui génère : on ne parcourt pas
class Busy:
    def is_alive(self): return True
t2i.worker = Busy(); n = len(INFO)
ok("génération : ← refusé avec message", t2i.history.go(-1) is False and len(INFO) == n + 1
   and "parcourir" in INFO[-1] and t2i.last_image is None)
t2i.history.refresh()
ok("génération : boutons grisés", str(t2i.history.prev_btn.cget("state")) == "disabled")
t2i.worker = None

# ④ : le résultat chargé, l'image de départ inchangée
src_img = img("dessin.png", other, "green")
i2i.load_source(str(src_img)); pump()
i2i.history.go(-1); pump()
ok("④ : ← = son dernier essai", i2i.last_image == str(y))
ok("④ : image de départ gardée", i2i.source_path == str(src_img))
i2i.history.go(-1); pump()
ok("④ : ← encore", i2i.last_image == str(x))

# ③ face swap
f1 = img("faceswap_20261201-100000.png", FS); f2 = img("faceswap_20261201-110000.png", FS)
fs.history.go(-1); pump()
ok("③ : ← = dernier résultat", fs.last_image == str(f2) and fs.result_image is not None)
ok("③ : nom affiché", f2.name in fs.status.cget("text"))
fs.history.go(-1); pump()
ok("③ : ← encore", fs.last_image == str(f1))
answer["yes"] = True
fs.delete_output(); pump()
ok("③ : 🗑 sur le résultat chargé, le plus proche s'affiche", not f1.exists() and f2.exists() and fs.last_image == str(f2))

# ⑤ / ⑥ : vidéos du même dossier, séparées par le nom
v1 = vid("depart_20261201-100000_1.mp4"); s1 = vid("chant_s2v_20261201-103000_5.mp4")
s1_silent = vid("chant_s2v_20261201-103000_5_sans_son.mp4"); v2 = vid("depart_20261201-110000_2.mp4")
s2 = vid("voix_s2v_20261201-113000_6_sans_son.mp4")   # son raté : seule la version sans son existe
ok("⑤ : ses vidéos seulement", app._history_files() == [v1, v2])
ok("⑥ : ses vidéos, sans son cachée si la vidéo avec son existe", s2v._history_files() == [s1, s2])
app.history.go(-1); pump()
ok("⑤ : ← = dernière vidéo", app.last_video == str(v2) and v2.name in app.video_name.cget("text"))
app.history.go(-1); pump()
ok("⑤ : ← encore", app.last_video == str(v1))
app.history.go(1); pump()
ok("⑤ : → revient", app.last_video == str(v2))
s2v.history.go(-1); pump()
ok("⑥ : ← = dernière vidéo", s2v.last_video == str(s2))
s2v.history.go(-1); pump()
ok("⑥ : ← encore", s2v.last_video == str(s1))
s2v.delete_output(); pump()
ok("⑥ : 🗑 sur la vidéo chargée (et sa version sans son), la voisine s'affiche", not s1.exists() and not s1_silent.exists() and s2.exists() and s2v.last_video == str(s2))
app.clear_i2v_output(); pump()
ok("⑤ : ✕ vide, fichier gardé", app.last_video is None and v2.exists())

# vidéo illisible : message, l'aperçu ne change pas
bad = VID / "casse_20261201-120000_3.mp4"; bad.write_bytes(b"pas une video"); stamp(bad)
app.history.go(-1); pump()
ok("⑤ : vidéo illisible : erreur et rien chargé", ERR and app.last_video is None)
ERR.clear()

# dossier de sortie absent
s2v.output_dir.set(str(BASE / "absent"))
ok("dossier absent : liste vide, pas d'erreur", s2v._history_files() == [] and s2v.history.go(-1) is False)

ok("pas d'autre erreur affichée", not ERR)
shutil.rmtree(BASE, ignore_errors=True)
for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
