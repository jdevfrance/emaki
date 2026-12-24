"""FP8 natif pour Chroma : poids bf16 quantifiés à la volée, couches GGUF Q8_0 (diffusers), sur CPU."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
exec(open(_os.path.join(_TESTS, "test_fp8_linear.py")).read().split("import torch, torch.nn.functional as Fn")[0].replace('FAKE = ("diffusers", "accelerate", "transformers", "safetensors", "gguf", "sageattention", "triton", ', 'FAKE = ("sageattention", '))
import numpy as np, torch, torch.nn.functional as Fn, gguf
import wan_aio as w
R = []
def ok(n, c): R.append((n, bool(c)))
BF = torch.bfloat16
def rel(a, b): return float((a.float() - b.float()).norm() / b.float().norm())
torch.manual_seed(1)
W = torch.randn(384, 512) * 0.03; W[5] *= 20   # une ligne de poids forte
for mode in ("rowwise", "tensor"):
    q, sc = w.quantize_fp8(W.to(BF), mode)
    back = q.float() * (sc[:, None] if sc.numel() > 1 else sc)
    ok(f"quantize_fp8 {mode} : poids reconstruit à {rel(back, W) * 100:.2f} %", rel(back, W) < 0.05 and q.dtype == w.FP8)
qr, sr = w.quantize_fp8(W.to(BF), "rowwise"); qt, st = w.quantize_fp8(W.to(BF), "tensor")
ok("rowwise : une échelle par ligne de sortie", sr.shape == (384,) and st.shape == ())
ok("rowwise plus fidèle avec une ligne forte", rel(qr.float() * sr[:, None], W) < rel(qt.float() * st, W))
x = torch.randn(200, 512, dtype=BF); bias = torch.randn(384, dtype=BF)
ref = Fn.linear(x, W.to(BF), bias)
ok(f"fp8_linear avec échelle par ligne : écart {rel(w.fp8_linear(x, qr, sr, bias, 'rowwise'), ref) * 100:.2f} %", rel(w.fp8_linear(x, qr, sr, bias, "rowwise"), ref) < 0.06)
try:
    w.fp8_linear(x, qr, sr, bias, "tensor"); ok("échelle par ligne en mode tensor : refusée", False)
except ValueError:
    ok("échelle par ligne en mode tensor : refusée", True)
# Chroma : FP8 natif seulement sur des poids déjà fp8
w._fp8_input_ok = lambda t: True
bf = w.ScaledFP8Linear(W.to(BF), None, bias)
f8 = w.ScaledFP8Linear(qr.to(w.FP8) if False else w.quantize_fp8(W.to(BF), "tensor")[0], w.quantize_fp8(W.to(BF), "tensor")[1], bias)
model = torch.nn.Sequential(bf, torch.nn.ReLU(), f8)
w.fp8_matmul_mode = lambda device="cuda": "tensor"
ok("set_fp8_matmul : FP8 sur la couche fp8 seulement", w.set_fp8_matmul(model, True) == "tensor" and f8.fast_fp8 == "tensor" and bf.fast_fp8 is None)
x = torch.randn(64, 512, dtype=BF)
ok("couche bf16 : calcul d'origine (pas de conversion à chaque step)", torch.equal(bf(x), Fn.linear(x, W.to(BF), bias)))
only_bf = torch.nn.Sequential(w.ScaledFP8Linear(W.to(BF), None, bias))
ok("modèle sans poids fp8 (Chroma bf16) : FP8 non activé (None)", w.set_fp8_matmul(only_bf, True) is None and not w.has_fp8_weights(only_bf))
ok("modèle avec poids fp8 : détecté", w.has_fp8_weights(model))
# GGUF : plus de branchement FP8
from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
import chroma_t2i as ct
Wn = (np.random.default_rng(0).standard_normal((384, 512)) * 0.03).astype(np.float32)
gl = GGUFLinear(512, 384, bias=False, compute_dtype=BF)
gl.weight = GGUFParameter(torch.from_numpy(gguf.quants.quantize(Wn, gguf.GGMLQuantizationType.Q8_0)), requires_grad=False, quant_type=gguf.GGMLQuantizationType.Q8_0)
gmodel = torch.nn.Sequential(gl)
ok("GGUF (Q8) : FP8 natif non activé, calcul d'origine", w.set_fp8_matmul(gmodel, True) is None and not hasattr(ct, "_enable_gguf_fp8") and torch.equal(gl(x), GGUFLinear.forward(gl, x)))
w._fp8_input_ok = lambda t: t.is_cuda and t.dtype in (torch.bfloat16, torch.float16)
import io, contextlib
torch.cuda.get_device_capability = lambda d=None: (8, 9); torch.cuda.get_device_name = lambda d=None: "CPU (test)"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    w.bench_fp8(rows=128, repeat=1, device="cpu", model="chroma")
ok("mesure Chroma : 57 blocs, dimensions Chroma", "Chroma en safetensors fp8, 1024×1024" in buf.getvalue() and "×57 blocs" in buf.getvalue())
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
