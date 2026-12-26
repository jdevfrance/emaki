"""Touches des aperçus ② à ⑥ : flèche droite = →, flèche gauche = ←, Suppr = 🗑 (2026.12.26-1).
Pas dans les champs de texte ni les listes ; sur la barre des onglets, les flèches parcourent les essais des onglets
qui ont un aperçu (et changent d'onglet ailleurs) ; un clic sur l'aperçu y amène le curseur."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, time, shutil, threading, inspect
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image
import numpy as np, imageio
ASK, INFO, ERR = [], [], []
answer = {"yes": True}
gui_app.messagebox.askyesno = lambda *a, **k: (ASK.append(a[1]), answer["yes"])[1]
gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
BASE = gui_app.Path("/tmp/_emaki_touches")
shutil.rmtree(BASE, ignore_errors=True)
IMG, FS, VID = BASE / "images", BASE / "faceswap", BASE / "videos"
for d in (IMG, FS, VID):
    d.mkdir(parents=True)
gui_app.face_swap_engine.OUTPUT_DIR = FS
app = gui_app.App(); R = []
def ok(n, c, detail=""):
    R.append((n, bool(c)))
    if not c and detail:
        print("   ", detail)
def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)
pump(0.5)
app.focus_force(); pump(0.3)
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

def key(name, widget=None):
    """Envoie la touche au widget qui a le curseur (comme le clavier)."""
    widget = widget or app.focus_get()
    widget.event_generate(f"<{name}>")
    pump(0.25)

def select(tab):
    app.notebook.select(tab); pump(0.3)

def focus(widget):
    widget.focus_set(); pump(0.15)

def texts_of(root):
    out, todo = [], [root]
    while todo:
        w = todo.pop()
        if w.winfo_class() == "Text" and str(w.cget("state")) == "normal":
            out.append(w)
        todo.extend(w.winfo_children())
    return out

a = img("chroma_20261201-100000_1.png"); b = img("chroma_20261201-110000_2.png"); c = img("chroma_20261201-120000_3.png")
t2i.clear_output(quiet=True)

# --- ② : flèches sur l'aperçu ----------------------------------------------------------------------------------
select(t2i)
ok("② : l'aperçu de l'onglet est trouvé", gui_app.preview_for_tab(app) is t2i.history)
focus(t2i.viewer)
key("Left")
ok("flèche gauche = ← : la plus récente", t2i.last_image == str(c), t2i.last_image)
key("Left")
ok("flèche gauche encore : la précédente", t2i.last_image == str(b))
key("Right")
ok("flèche droite = → : la suivante", t2i.last_image == str(c))
bells = []
real_bell = t2i.bell
t2i.bell = lambda *a: bells.append(1)
key("Right")
ok("au bout : rien ne change, un bip, pas de fenêtre", t2i.last_image == str(c) and bells and not INFO)
t2i.bell = real_bell

# --- dans un champ de texte : les touches restent au texte ------------------------------------------------------
field = texts_of(t2i)[0]
field.delete("1.0", "end"); field.insert("1.0", "abcdef"); field.mark_set("insert", "1.3")
focus(field)
key("Left", field)
ok("champ de texte : flèche gauche déplace le curseur du texte", field.index("insert") == "1.2", field.index("insert"))
ok("champ de texte : l'aperçu ne bouge pas", t2i.last_image == str(c))
ASK.clear()
key("Delete", field)
ok("champ de texte : Suppr efface un caractère", field.get("1.0", "end-1c") == "abdef", field.get("1.0", "end-1c"))
ok("champ de texte : pas de suppression de fichier demandée", not ASK and c.exists())
field.delete("1.0", "end")

# --- clic sur l'aperçu : le curseur quitte le champ ------------------------------------------------------------
focus(field)
t2i.viewer.screen.event_generate("<Button-1>", x=5, y=5); pump(0.2)
ok("clic sur l'image : curseur sur l'aperçu", app.focus_get() is t2i.viewer, str(app.focus_get()))
key("Left")
ok("puis flèche gauche : la précédente", t2i.last_image == str(b))

# --- liste déroulante : les touches ne vont pas à l'aperçu ------------------------------------------------------
combos = []
todo = [t2i]
while todo:
    w = todo.pop()
    if w.winfo_class() == "TCombobox" and w.winfo_ismapped():
        combos.append(w)
    todo.extend(w.winfo_children())
if combos:
    focus(combos[0])
    before = t2i.last_image
    ok("liste déroulante : touche ignorée par l'aperçu", app.focus_get() is combos[0]
       and gui_app.preview_key(app, None, "prev") is None and t2i.last_image == before, str(app.focus_get()))

# --- Suppr = 🗑 -------------------------------------------------------------------------------------------------
focus(t2i.viewer)
key("Right")
ok("de nouveau sur la plus récente", t2i.last_image == str(c))
ASK.clear(); answer["yes"] = False
key("Delete")
ok("Suppr : confirmation demandée", len(ASK) == 1 and c.name in ASK[0])
ok("Suppr refusé : fichier gardé", c.exists() and t2i.last_image == str(c))
ASK.clear(); answer["yes"] = True
key("Delete")
ok("Suppr accepté : fichier supprimé", not c.exists())
ok("Suppr : la précédente par date s'affiche", t2i.last_image == str(b), t2i.last_image)

# --- barre des onglets : flèches = essais sur ②, onglet suivant sur ① ------------------------------------------
select(t2i)
focus(app.notebook)
key("Left", app.notebook)
ok("barre des onglets sur ② : flèche gauche = ←, on reste sur ②",
   app.notebook.select() == str(t2i) and t2i.last_image == str(a), (app.notebook.select(), t2i.last_image))
select(app.builder_tab)
focus(app.notebook)
ok("① : pas d'aperçu", gui_app.preview_for_tab(app) is None)
key("Right", app.notebook)
ok("barre des onglets sur ① : flèche droite change d'onglet (comme avant)", app.notebook.select() != str(app.builder_tab))

# --- les autres onglets : ④ ③ ⑤ ⑥ ------------------------------------------------------------------------------
x = img("chroma_i2i_20261201-113000_9.png"); y = img("sdxl_i2i_20261201-123000_8.png")
f1 = img("swap_20261201-100000.png", FS); f2 = img("swap_20261201-110000.png", FS)
v1 = vid("wan_20261201-100000.mp4"); v2 = vid("wan_20261201-110000.mp4")
s1 = vid("wan_s2v_20261201-100000.mp4"); s2 = vid("wan_s2v_20261201-110000.mp4")
for tab, history, latest, older, attr in (
        (i2i, i2i.history, y, x, "last_image"), (fs, fs.history, f2, f1, "last_image"),
        (app.i2v_tab if hasattr(app, "i2v_tab") else None, app.history, v2, v1, "last_video"),
        (s2v, s2v.history, s2, s1, "last_video")):
    owner = history.tab
    page = tab
    if page is None:   # ⑤ : la page de l'onglet qui contient l'aperçu
        page = next(app.nametowidget(p) for p in app.notebook.tabs()
                    if str(history.area).startswith(p + "."))
    select(page)
    name = app.notebook.tab(page, "text").split()[0]
    ok(f"{name} : l'aperçu de l'onglet est trouvé", gui_app.preview_for_tab(app) is history)
    focus(history.area)
    key("Left")
    ok(f"{name} : flèche gauche = la plus récente", getattr(owner, attr) == str(latest), getattr(owner, attr))
    key("Left")
    ok(f"{name} : flèche gauche encore = la précédente", getattr(owner, attr) == str(older))
    key("Right")
    ok(f"{name} : flèche droite = la suivante", getattr(owner, attr) == str(latest))
    ASK.clear(); answer["yes"] = True
    key("Delete")
    ok(f"{name} : Suppr = 🗑 (fichier supprimé, la précédente affichée)", not latest.exists()
       and getattr(owner, attr) == str(older) and len(ASK) == 1, (latest.exists(), getattr(owner, attr), ASK))

# ③ : le clic sur un visage marche toujours (liaison de l'onglet gardée)
ok("③ : clic sur un visage toujours relié", bool(fs.viewer.screen.bind("<Button-1>")))

# --- génération en cours : un bip, rien d'autre ------------------------------------------------------------------
select(t2i); focus(t2i.viewer)
t2i.worker = threading.Thread(target=lambda: time.sleep(1.5)); t2i.worker.start()
before = t2i.last_image; INFO.clear(); bells.clear()
t2i.bell = lambda *a: bells.append(1)
key("Left")
ok("génération en cours : aperçu inchangé, bip, pas de fenêtre", t2i.last_image == before and bells and not INFO)
ASK.clear()
key("Delete")
ok("génération en cours : Suppr ne supprime rien", not ASK and (not before or gui_app.Path(before).exists()))
t2i.worker.join(); t2i.worker = None; t2i.bell = real_bell

# --- autre fenêtre : touches pour elle ---------------------------------------------------------------------------
win = gui_app.tk.Toplevel(app); entry = gui_app.ttk.Button(win, text="x"); entry.pack(); pump(0.3)
focus(entry)
ok("autre fenêtre : touche ignorée par l'aperçu", gui_app.preview_key(app, None, "prev") is None)
win.destroy(); pump(0.2)

# --- infobulles -------------------------------------------------------------------------------------------------
img("chroma_20261201-130000_4.png")
t2i.clear_output(quiet=True)
ok("infobulle ← : la touche est indiquée", "flèche gauche" in t2i.history._tip(-1, "x"), t2i.history._tip(-1, "x"))
t2i.history.go(-1); t2i.history.go(-1)
ok("infobulle → : la touche est indiquée", "flèche droite" in t2i.history._tip(1, "x"), t2i.history._tip(1, "x"))
ok("infobulle 🗑 : Suppr indiqué", "Suppr" in inspect.getsource(gui_app.preview_trash_button))

for n, cond in R:
    if not cond:
        print("ÉCHEC " + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
app.destroy()
