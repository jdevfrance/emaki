"""Calage automatique d'une portion : pas de rotation parasite (partie « tournée vers la gauche »)."""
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
import portion_fit as pf
R = []
def ok(n, c): R.append((n, bool(c)))
def shape(size, box, kind="ellipse", angle=0):
    m = Image.new("L", size, 0); d = ImageDraw.Draw(m)
    (d.ellipse if kind == "ellipse" else d.rectangle)(box, fill=255)
    return m.rotate(angle, center=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)) if angle else m
def angle_of(fit):
    a = fit["M"][:, :2]; return float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
quiet = lambda m: None
cases = [
    ("chemise haute -> zone large", shape((800, 1000), (250, 200, 550, 800)), shape((1000, 800), (200, 250, 800, 600)), 0),
    ("torse haut -> zone presque carrée", shape((800, 1000), (300, 150, 500, 750), "rect"), shape((900, 900), (250, 250, 650, 600), "rect"), 0),
    ("zone large -> zone haute", shape((1000, 800), (200, 250, 800, 600)), shape((800, 1000), (250, 200, 550, 800)), 0),
    ("mêmes proportions", shape((800, 1000), (250, 200, 550, 800)), shape((800, 1000), (280, 150, 560, 850)), 0),
]
for name, src, dst, expected in cases:
    fit = pf.fit_portions(src, dst, soft=False, log=quiet)
    a = angle_of(fit)
    ok(f"{name} : rotation {a:.0f}° (attendu ≈ {expected}°)", abs(a - expected) < 12)
# une vraie rotation reste trouvée : bras fin à 40° vers un bras vertical
arm_src = shape((800, 800), (370, 150, 430, 650), "rect")
arm_dst = shape((800, 800), (370, 150, 430, 650), "rect", angle=40)
a = angle_of(pf.fit_portions(arm_src, arm_dst, soft=False, log=quiet))
ok(f"rotation réelle (forme fine à 40°) : trouvée ({a:.0f}°)", abs(abs(a) - 40) < 10)
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
