import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, types, importlib.abc, importlib.machinery
from unittest import mock
sys.path.insert(0, _EMAKI)
class Fake(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        m = mock.MagicMock(); setattr(self, n, m); return m
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("onnxruntime", "torch"): return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec): m = Fake(spec.name); m.__path__ = []; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, F())
import numpy as np
from PIL import Image, ImageDraw
import paste_editor, portion_fit, detourage
tgt = Image.new("RGB", (1600, 1200), (90, 110, 140)); tgt.save("/tmp/fz_t.png")
src = Image.new("RGB", (1400, 1000), (200, 60, 60)); src.save("/tmp/fz_s.png")
tw, _ = detourage.working_copy(tgt); sw, _ = detourage.working_copy(src)
dst = Image.new("L", tw.size, 0); ImageDraw.Draw(dst).ellipse((400, 250, 650, 600), fill=255)
sel = Image.new("L", sw.size, 0); ImageDraw.Draw(sel).ellipse((300, 200, 560, 560), fill=255)
fit = portion_fit.fit_portions(sel, dst, soft=True, log=lambda m: None)
place = dict(cx=None, cy=None, scale=1.0, angle=0, flip=False)
# placement « calé » : centre de la portion de destination
ys, xs = np.nonzero(np.asarray(dst) > 127); place.update(cx=xs.mean(), cy=ys.mean())
path, seam, zones = paste_editor.build_fitted_montage("/tmp/fz_t.png", "/tmp/fz_s.png", sel, dst, fit, place, "/tmp/fz_out", log=lambda m: None)
r, g, b = (np.asarray(c) > 127 for c in zones.split())
print("OK    montage calé : zones cœur/bords/ombres non vides" if r.any() and g.any() and b.any() else "ÉCHEC zones vides")
print("OK    masque pleine résolution" if seam.size == tgt.size else "ÉCHEC taille")
# retouches de l'éditeur sur une portion calée
import tkinter as tk
from types import SimpleNamespace as E
root = tk.Tk(); root.geometry("1200x900")
fitted, (left, top) = portion_fit.warp_portion(sw, sel, 1.0, fit, dst, 1.0, tw.size)
ed = paste_editor.PasteEditor(root, tw, fitted, start=dict(cx=left + fitted.width / 2, cy=top + fitted.height / 2), outline=dst)
root.update(); ed.update()
ed.tool.set("erase"); ed.brush = 25
d, ox, oy = ed._view()
cx, cy = ed.p["cx"], ed.p["cy"]
ed._press(E(x=ox + cx * d, y=oy + cy * d, state=0)); ed._release(E(x=0, y=0))
place2 = dict(ed.p, edits=ed.edits())
path2, seam2, zones2 = paste_editor.build_fitted_montage("/tmp/fz_t.png", "/tmp/fz_s.png", sel, dst, fit, place2, "/tmp/fz_out", log=lambda m: None)
m2 = np.asarray(Image.open(path2)).astype(int)
print("OK    portion calée + gomme : le centre gommé laisse voir la cible" if np.abs(m2[round(cy), round(cx)] - [90, 110, 140]).max() < 10 else f"ÉCHEC centre {m2[round(cy), round(cx)]}")
ed._cancel()
