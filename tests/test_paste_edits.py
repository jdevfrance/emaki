"""Éditeur de collage : torsion (grille façon Photoshop) et gomme, report en pleine résolution."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("import gui_app")[0]
exec(compile(src, "fakes", "exec"))
from types import SimpleNamespace as E
import numpy as np
from PIL import Image, ImageDraw
import tkinter as tk
import paste_editor as pe
R = []
def ok(n, c): R.append((n, bool(c)))
root = tk.Tk(); root.geometry("1200x900")
target = Image.new("RGB", (1000, 750), (60, 80, 100))
part = Image.new("RGBA", (200, 300), (0, 0, 0, 0)); ImageDraw.Draw(part).rectangle((20, 20, 180, 280), fill=(220, 180, 150, 255))
ImageDraw.Draw(part).ellipse((95, 145, 105, 155), fill=(255, 0, 0, 255))   # point rouge au centre
ImageDraw.Draw(part).ellipse((61, 95, 71, 105), fill=(0, 0, 255, 255))      # point bleu sous le point (1, 1) de la grille
pe.messagebox.askyesno = lambda *a, **k: True
ed = pe.PasteEditor(root, target, part, start=dict(cx=500, cy=375))
root.update(); ed.update()
def red_center(img):
    a = np.asarray(img.convert("RGBA")).astype(int)
    m = (a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 3] > 200)
    ys, xs = np.nonzero(m); return (xs.mean(), ys.mean()) if len(xs) else None
def blue_center(img):
    a = np.asarray(img.convert("RGBA")).astype(int)
    m = (a[..., 2] > 200) & (a[..., 0] < 60) & (a[..., 3] > 200)
    ys, xs = np.nonzero(m); return (xs.mean(), ys.mean()) if len(xs) else None
pw, ph = ed._pad
ok("marge transparente autour de la partie", ed.part.size == (200 + 2 * pw, 300 + 2 * ph) and pw == 40)
ok("sans retouche : edits() = None", ed.edits() is None)
# repère écran -> partie, vérifié contre la vraie transformation PIL
for scale, angle, flip in ((1.0, 0, False), (0.7, 25, False), (1.3, -40, True), (0.5, 90, True)):
    ed.p.update(scale=scale, angle=angle, flip=flip)
    shown = pe.paste_centered(Image.new("RGBA", target.size), pe.transform_part(ed.part, scale, angle, flip), 500, 375)
    X, Y = red_center(shown)
    u, v = ed._image_to_part(X, Y)
    ok(f"repère : taille {scale}, rotation {angle}°, miroir {flip}", abs(u - (100 + pw)) < 2 and abs(v - (150 + ph)) < 2)
ed.p.update(scale=1.0, angle=0, flip=False)
# --- fonctions de torsion (sans interface) ---
box = (10.0, 20.0, 210.0, 320.0)
rest = pe.mesh_rest(box, 3)
fx, fy = pe.mesh_fields(rest, box, 3, (240, 360))
ok("grille au repos : champ nul", not fx.any() and not fy.any())
for n in (2, 3, 6):
    t = np.linspace(0, n, 37)
    w = pe._cr_weights(t, n)
    ok(f"spline {n}×{n} : poids de somme 1, droite reproduite, points interpolés",
       np.allclose(w.sum(1), 1) and np.allclose(w @ np.arange(n + 1), t)
       and np.allclose(pe._cr_weights(np.arange(n + 1), n), np.eye(n + 1)))
rng = np.random.default_rng(3)
mesh = rest + rng.normal(0, 14, rest.shape)
fx, fy = pe.mesh_fields(mesh, box, 3, (240, 360))
ys, xs = rng.uniform(30, 300, 400), rng.uniform(20, 200, 400)
qx, qy = xs + pe._bilinear(fx, xs, ys), ys + pe._bilinear(fy, xs, ys)
Dx, Dy = pe.mesh_displacement(mesh, box, 3, qx, qy)
err = np.hypot(qx + Dx - xs, qy + Dy - ys)
ok(f"champ à rebours = inverse de la torsion (écart moyen {err.mean():.2f} px, max {err.max():.2f})", err.mean() < 0.3 and err.max() < 1.5)
Dx, Dy = pe.mesh_displacement(mesh, box, 3, rest[..., 0], rest[..., 1])
ok("chaque point de la grille passe exactement par sa position", np.allclose(rest[..., 0] + Dx, mesh[..., 0]) and np.allclose(rest[..., 1] + Dy, mesh[..., 1]))
# --- torsion dans l'éditeur ---
ed.tool.set("warp"); ed._tool_changed(); root.update()
ok("outil Torsion : grille 3 × 3 (16 points) dessinée", ed._n == 3 and ed.mesh.shape == (4, 4, 2) and len(ed.canvas.find_withtag("mesh")) > 16)
ok("libellé de l'outil", any("Torsion" in str(w.cget("text")) for w in ed.winfo_children()[2].winfo_children() if isinstance(w, tk.Widget) and "text" in w.keys()))
# repère partie -> écran (inverse exact, rotation et miroir compris)
for scale, angle, flip in ((1.0, 0, False), (0.8, 30, True), (1.4, -65, False)):
    ed.p.update(scale=scale, angle=angle, flip=flip)
    sx, sy = ed._part_to_screen(57.0, 133.0)
    u, v = ed._screen_to_part(sx, sy)
    ok(f"repère partie -> écran : taille {scale}, rotation {angle}°, miroir {flip}", abs(u - 57) < 1e-6 and abs(v - 133) < 1e-6)
ed.p.update(scale=1.0, angle=0, flip=False); root.update()
d, ox, oy = ed._view()
# curseur
px, py = ed._part_to_screen(*ed.mesh[1, 1])
ed._hover(E(x=px, y=py)); c1 = str(ed.canvas.cget("cursor"))
cx0, cy0 = ed._part_to_screen(100 + pw, 150 + ph)
ed._hover(E(x=cx0 + 3, y=cy0 + 3)); c2 = str(ed.canvas.cget("cursor"))
ed._hover(E(x=ox + 3, y=oy + 3)); c3 = str(ed.canvas.cget("cursor"))
ok(f"curseur : main sur un point ({c1}), croix dans la grille ({c2}), normal dehors ({c3!r})", c1 == "hand2" and c2 == "fleur" and c3 == "")
# clic hors de la grille : rien
n_undo = len(ed._undo)
ed._press(E(x=ox + 3, y=oy + 3, state=0)); ed._move(E(x=ox + 40, y=oy + 40, state=0)); ed._release(E(x=0, y=0))
ok("clic hors de la grille : rien ne bouge", ed.edits() is None and len(ed._undo) == n_undo)
# 1) glisser un point de la grille : le pixel sous le point le suit exactement
bx0, by0 = blue_center(ed.part)
ed._press(E(x=px, y=py, state=0))
for k in range(1, 11):
    ed._move(E(x=px + 2 * d * k, y=py + 1 * d * k, state=0))
ed._release(E(x=0, y=0)); root.update()
bx1, by1 = blue_center(ed.part)
ok(f"point de la grille : le point bleu le suit (+{bx1 - bx0:.1f}, +{by1 - by0:.1f} px)", abs(bx1 - bx0 - 20) < 1.5 and abs(by1 - by0 - 10) < 1.5)
ok("point de la grille déplacé, les autres immobiles",
   np.allclose(ed.mesh[1, 1] - pe.mesh_rest(ed._box, 3)[1, 1], (20, 10), atol=0.6)
   and np.allclose(np.delete(ed.mesh.reshape(-1, 2), 5, 0), np.delete(pe.mesh_rest(ed._box, 3).reshape(-1, 2), 5, 0)))
ok("bord de la partie immobile (lignes du bord de la grille)", np.abs(ed.dx[ph + 5:ph + 295, pw + 199]).max() < 0.6 and np.abs(ed.dy[ph + 299, pw + 5:pw + 195]).max() < 0.6)
ok("retouche → edits() renseigné, bouton Annuler actif", ed.edits() is not None and str(ed.undo_btn.cget("state")) == "normal")
after_point = ed.part.copy()
ed._undo_edit()
ok("Ctrl+Z : la torsion est annulée", ed.edits() is None and np.allclose(ed.mesh, pe.mesh_rest(ed._box, 3)))
ed.part = after_point
# 2) glisser l'intérieur de la grille : le pixel saisi suit le curseur, la zone se tord
ed._press(E(x=cx0, y=cy0, state=0))
for k in range(1, 11):
    ed._move(E(x=cx0 + 2 * d * k, y=cy0, state=0))
ed._release(E(x=0, y=0)); root.update()
cx, cy = red_center(ed.part)
ok(f"intérieur de la grille : le point rouge suit le curseur (+{cx - (100 + pw):.1f} px)", abs(cx - (100 + pw) - 20) < 1.5 and abs(cy - (150 + ph)) < 1.5)
inner = ed.mesh - pe.mesh_rest(ed._box, 3)
ok("intérieur : les 4 points de la case suivent, le bord ne bouge pas", np.all(inner[1:3, 1:3, 0] > 5) and np.allclose(inner[[0, 3]], 0) and np.allclose(inner[:, [0, 3]], 0))
ok("mouvement doux : le point bleu (voisin) bouge moins que le point rouge", 0 < blue_center(ed.part)[0] - bx0 < 20)
moved = ed.part.copy()
# 3) finesse de la grille : la torsion est reprise par la nouvelle grille
ed.grid_n.set(pe.GRID_LABELS[6]); ed._grid_changed(); root.update()
c6 = red_center(ed.part)
ok(f"grille 6 × 6 : 49 points, torsion conservée (point rouge à +{c6[0] - (100 + pw):.1f} px)", ed.mesh.shape == (7, 7, 2) and abs(c6[0] - cx) < 2 and abs(c6[1] - cy) < 2)
ed._undo_edit()
ok("Ctrl+Z : retour à la grille 3 × 3", ed._n == 3 and ed.grid_n.get() == pe.GRID_LABELS[3] and np.array_equal(np.asarray(ed.part), np.asarray(moved)))
# gomme
ed.tool.set("erase"); ed._tool_changed(); ed.brush = 40
ok("Gommer : grille masquée", not ed.canvas.find_withtag("mesh"))
ex, ey = ox + (500 - 100 + 30) * d, oy + (375 - 150 + 30) * d
ed._press(E(x=ex, y=ey, state=0)); ed._release(E(x=0, y=0))
alpha = np.asarray(ed.part)[..., 3]
ok("gommer : pixels effacés sous le pinceau", alpha[ph + 30, pw + 30] == 0)
ok("gommer : le reste intact", alpha[ph + 250, pw + 100] == 255)
ed._press_rot(E(x=ex, y=ey, state=0)); ed._release(E(x=0, y=0))
ok("clic droit : restaurer", np.asarray(ed.part)[ph + 30, pw + 30, 3] == 255)
ed._undo_edit()
ok("Ctrl+Z : la restauration est annulée", np.asarray(ed.part)[ph + 30, pw + 30, 3] == 0)
ed._undo_edit()
ok("Ctrl+Z : la gomme est annulée", np.array_equal(np.asarray(ed.part), np.asarray(moved)))
# la gomme suit la torsion : gommer sous le point (1, 2) de la grille puis le descendre
ed._reset_edits(); ed.brush = 12
gx, gy = ed._part_to_screen(*ed.mesh[2, 1])
ed._press(E(x=gx, y=gy, state=0)); ed._release(E(x=0, y=0))
hole = (int(round(ed.mesh[2, 1][1])), int(round(ed.mesh[2, 1][0])))
ok("gomme sous un point de la grille", np.asarray(ed.part)[hole][3] < 30)
ed.tool.set("warp"); ed._tool_changed()
ed._press(E(x=gx, y=gy, state=0)); ed._move(E(x=gx, y=gy + 15 * d, state=0)); ed._release(E(x=0, y=0))
a2 = np.asarray(ed.part)[..., 3]
ok(f"la gomme suit la torsion (trou descendu de 15 px : {a2[hole[0] + 15, hole[1]]})", a2[hole[0] + 15, hole[1]] < 60 and a2[hole] > 200)
# remet la torsion du point rouge pour le report
ed._reset_edits(); ed.brush = 40
ed._press(E(x=cx0, y=cy0, state=0)); ed._move(E(x=cx0 + 20 * d, y=cy0, state=0)); ed._release(E(x=0, y=0))
# report pleine résolution (×3)
edits = ed.edits()
full = part.resize((600, 900), Image.Resampling.NEAREST)
out = pe.apply_edits(full, edits)
ok("pleine résolution : même marge à l'échelle", out.size == (600 + 2 * 120, 900 + 2 * 180))
fx, fy = red_center(out)
ok(f"pleine résolution : torsion à l'échelle (point rouge à +{fx - (300 + 120):.0f} px)", 54 < fx - (300 + 120) < 66)
small_alpha = np.asarray(ed.part)[..., 3] > 127
big_alpha = np.asarray(out.resize(ed.part.size, Image.Resampling.BILINEAR))[..., 3] > 127
ok(f"pleine résolution : même forme ({(small_alpha == big_alpha).mean() * 100:.1f} % identiques)", (small_alpha == big_alpha).mean() > 0.98)
ok("sans retouches : partie inchangée", pe.apply_edits(full, None) is full)
# Effacer les retouches
ed._reset_edits()
ok("Effacer les retouches", ed.edits() is None and np.array_equal(np.asarray(ed.part)[ph:ph + 300, pw:pw + 200], np.asarray(part))
   and np.allclose(ed.mesh, pe.mesh_rest(ed._box, ed._n)))
ed.tool.set("warp"); sc = ed.p["scale"]; ed._wheel(E(x=10, y=10, delta=120, state=0))
ok("molette sans effet en Torsion", ed.p["scale"] == sc)
# molette : taille du pinceau
ed.tool.set("erase"); b = ed.brush; ed._wheel(E(x=10, y=10, delta=120, state=0))
ok("molette : taille du pinceau (outil de retouche)", ed.brush > b and ed.p["scale"] == 1.0)
ed.tool.set("move"); ed._wheel(E(x=10, y=10, delta=120, state=0))
ok("molette : taille de la partie (Placer)", ed.p["scale"] > 1.0)
# Valider : retouches dans le placement
got = {}
ed.on_done = lambda p: got.update(p=p)
ed.tool.set("erase"); ed.p["scale"] = 1.0; ed._press(E(x=ex, y=ey, state=0)); ed._release(E(x=0, y=0))
ed._ok()
ok("Valider : retouches transmises au montage", got["p"]["edits"] is not None and got["p"]["edits"]["pad"] == (pw, ph))
# montage réel avec gomme
os.makedirs("/tmp/pe", exist_ok=True)
target.save("/tmp/pe/t.png"); srcim = Image.new("RGB", (800, 600), (220, 180, 150)); srcim.save("/tmp/pe/s.png")
import detourage
sw, _ = detourage.working_copy(srcim)
smask = Image.new("L", sw.size, 0); ImageDraw.Draw(smask).rectangle((200, 150, 500, 450), fill=255)
cut = pe.cut_out(sw, smask)
ed2 = pe.PasteEditor(root, target, cut, start=dict(cx=500, cy=375)); root.update(); ed2.update()
ed2.tool.set("erase"); ed2.brush = 30
d2, ox2, oy2 = ed2._view()
ed2._press(E(x=ox2 + 500 * d2, y=oy2 + 375 * d2, state=0)); ed2._release(E(x=0, y=0))
place = dict(ed2.p, edits=ed2.edits())
path, seam, zones = pe.build_montage("/tmp/pe/t.png", "/tmp/pe/s.png", smask, place, "/tmp/pe/out")
mont = np.asarray(Image.open(path)).astype(int)
ok("montage : le centre gommé laisse voir la photo cible", np.abs(mont[375, 500] - np.array([60, 80, 100])).max() < 8)
ok(f"montage : le reste de la partie est collé ({mont[375, 620].tolist()})", np.abs(mont[375, 500 + 120] - np.array([60, 80, 100])).max() > 30)
ed2._cancel()
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
