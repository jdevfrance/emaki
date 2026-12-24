"""Calcul FP8 natif (wan_aio.fp8_linear) : exactitude, découpage, repli. Exécuté sur CPU (PyTorch 2.15)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, types, importlib.abc, importlib.machinery
from unittest import mock
sys.path.insert(0, _EMAKI)
FAKE = ("diffusers", "accelerate", "transformers", "safetensors", "gguf", "sageattention", "triton", "torchsde", "ftfy", "sentencepiece", "imageio", "cv2")
class Fake(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        m = mock.MagicMock(); setattr(self, n, m); return m
class F(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in FAKE: return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec): m = Fake(spec.name); m.__path__ = []; return m
    def exec_module(self, m): pass
sys.meta_path.insert(0, F())
import torch, torch.nn.functional as Fn
import wan_aio as w
R = []
def ok(n, c): R.append((n, bool(c)))
torch.manual_seed(0)
BF = torch.bfloat16
def ref_linear(x, wq, scale, bias):   # chemin actuel : poids déquantifié en bf16
    return Fn.linear(x, wq.to(BF) * scale.to(BF), bias.to(BF) if bias is not None else None)
def rel(a, b): return float((a.float() - b.float()).norm() / b.float().norm())
K, N = 512, 768
wt = torch.randn(N, K) * 0.04; scale = torch.tensor(0.01); wq = (wt / scale).to(w.FP8)
bias = torch.randn(N, dtype=BF)
for mode in ("rowwise", "tensor"):
    x = torch.randn(300, K, dtype=BF); x[:, 3] *= 25
    out = w.fp8_linear(x, wq, scale, bias, mode); ref = ref_linear(x, wq, scale, bias)
    e = rel(out, ref)
    ok(f"{mode} : écart {e * 100:.2f} % (< 6 %)", e < 0.06 and out.dtype == BF and out.shape == ref.shape)
x = torch.randn(300, K, dtype=BF); x[:, 3] *= 25
er, et = rel(w.fp8_linear(x, wq, scale, bias, "rowwise"), ref_linear(x, wq, scale, bias)), rel(w.fp8_linear(x, wq, scale, bias, "tensor"), ref_linear(x, wq, scale, bias))
ok(f"rowwise plus précis que tensor avec des canaux forts ({er*100:.2f} % < {et*100:.2f} %)", er <= et)
# 3D, lignes non multiples de 16, plusieurs morceaux
old = w.FP8_CHUNK_ROWS; w.FP8_CHUNK_ROWS = 64
x3 = torch.randn(2, 157, K, dtype=BF)
o3 = w.fp8_linear(x3, wq, scale, None, "rowwise")
ok("entrée 3D, 314 lignes, morceaux de 64, sans biais", o3.shape == (2, 157, N) and rel(o3, ref_linear(x3, wq, scale, None)) < 0.06)
w.FP8_CHUNK_ROWS = old
o1 = w.fp8_linear(torch.randn(1, K, dtype=BF), wq, scale, bias, "rowwise")
ok("une seule ligne (complétée à 16)", o1.shape == (1, N))
try:
    w.fp8_linear(torch.randn(4, 500, dtype=BF), (torch.randn(N, 500) * 0.1).to(w.FP8), scale, None, "rowwise"); ok("dimension non multiple de 16 : refusée", False)
except ValueError:
    ok("dimension non multiple de 16 : refusée", True)
xz = torch.zeros(32, K, dtype=BF)
ok("activations nulles : pas de division par zéro", torch.isfinite(w.fp8_linear(xz, wq, scale, bias, "rowwise").float()).all())
# couche : chemin rapide, repli
layer = w.ScaledFP8Linear(wq, scale, bias)
w._fp8_input_ok = lambda x: True     # sur CPU pour le test
layer.fast_fp8 = "rowwise"
x = torch.randn(64, K, dtype=BF)
ok("couche : chemin FP8 utilisé", rel(layer(x), ref_linear(x, wq, scale, bias)) < 0.06)
called = {}
real = w.fp8_linear
w.fp8_linear = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("carte refusée"))
y = layer(x)
ok("couche : erreur → repli bf16 exact, définitif pour la couche", layer.fast_fp8 is None and torch.equal(y, ref_linear(x, wq, scale, bias)))
w.fp8_linear = real
layer.fast_fp8 = None
ok("couche sans FP8 : résultat identique à l'ancien", torch.equal(layer(x), ref_linear(x, wq, scale, bias)))
w._fp8_input_ok = lambda x: x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
layer.fast_fp8 = "rowwise"
ok("entrée hors GPU : ancien calcul (aucun risque)", torch.equal(layer(x), ref_linear(x, wq, scale, bias)))
# set_fp8_matmul sur un modèle
model = torch.nn.Sequential(w.ScaledFP8Linear(wq, scale), torch.nn.ReLU(), w.ScaledFP8Linear(wq, scale))
w._FP8_MODE.clear(); w.fp8_matmul_mode = lambda device="cuda": "rowwise"
ok("activation sur toutes les couches fp8", w.set_fp8_matmul(model, True) == "rowwise" and all(m.fast_fp8 == "rowwise" for m in model if isinstance(m, w.ScaledFP8Linear)))
ok("désactivation", w.set_fp8_matmul(model, False) is None and all(m.fast_fp8 is None for m in model if isinstance(m, w.ScaledFP8Linear)))
# taille réelle d'un bloc Wan (lignes réduites) : FFN descente 13824 -> 5120
xr = torch.randn(256, 13824, dtype=BF) * 0.5; wr = (torch.randn(5120, 13824) * 0.01).to(w.FP8); sr = torch.tensor(1.0)
e = rel(real(xr, wr, sr, None, "rowwise"), ref_linear(xr, wr, sr, None))
ok(f"dimensions Wan (13824 → 5120) : écart {e * 100:.2f} %", e < 0.06)
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
