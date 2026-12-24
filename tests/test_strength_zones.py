"""Force variable : zones du collage (paste_editor) et carte de force."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, time, os
EMAKI = _EMAKI; sys.path.insert(0, EMAKI)
import importlib.abc, importlib.machinery, types
from unittest import mock
class Fake(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        m = mock.MagicMock(); setattr(self, n, m); return m
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("onnxruntime", "cv2", "torch", "scipy"): return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec): m = Fake(spec.name); m.__path__ = []; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, F())
import numpy as np
from PIL import Image, ImageDraw
import paste_editor as pe
R = []
def ok(n, c): R.append((n, bool(c)))
W, H = 4000, 3000
el = Image.new("L", (W, H), 0); ImageDraw.Draw(el).ellipse((1500, 1000, 2500, 2200), fill=255)
seam = pe.dilate(el, 80)
t = time.time(); mask, zones = pe.strength_zones(el, seam); dt = time.time() - t
ok(f"zones calculées vite sur 12 Mpx ({dt:.2f} s)", dt < 3)
ok("zones réduites (≤ 1024), masque pleine résolution", max(zones.size) <= 1024 and mask.size == (W, H))
r, g, b = (np.asarray(c) > 127 for c in zones.split())
ok("zones disjointes", not (r & g).any() and not (r & b).any() and not (g & b).any())
ok("cœur au centre de la partie collée", r[zones.height * 1600 // H, zones.width // 2])
m = np.asarray(mask) > 127; s = np.asarray(seam) > 127
ok("masque = jonction + anneau d'ombre (plus grand)", m.mean() > s.mean() and (m | ~s).all())
sm = pe.strength_map(zones, 0.35, 0.8, 0.5); a = np.asarray(sm) / 255
cy, cx = zones.height * 1600 // H, zones.width // 2
ok("force au cœur ≈ 0,35", abs(a[cy, cx] - 0.35) < 0.02)
edge_y = zones.height * 1000 // H   # haut de l'ellipse : bord
ok("force aux bords ≈ 0,8", abs(a[edge_y, cx] - 0.8) < 0.08)
ok("hors zone : 0", a[3, 3] == 0)
ring = b & ~np.isclose(a, 0)
ok("anneau d'ombre entre 0 et 0,8, ≈ 0,5 au milieu", 0.4 < np.median(a[b]) <= 0.55)
ok("transitions adoucies (pas que 3 valeurs)", len(np.unique(np.round(a, 2))) > 10)
big = pe.strength_map(zones, 0.3, 0.9, 0.0, size=(W, H))
ok("carte à la taille demandée, ombres coupées", big.size == (W, H) and np.asarray(big)[np.asarray(mask.resize(big.size)) > 127].max() >= 0.85 * 255)
# partie fine : une bretelle de 30 px de large
thin = Image.new("L", (W, H), 0); ImageDraw.Draw(thin).rectangle((1900, 500, 1930, 2500), fill=255)
_, tz = pe.strength_zones(thin, pe.dilate(thin, 80))
tr = np.asarray(tz.split()[0]) > 127; ta = (np.asarray(thin.resize(tz.size)) > 127).sum()
ok("partie fine : un cœur est gardé (bande réduite)", tr.sum() > 0.2 * ta)
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
