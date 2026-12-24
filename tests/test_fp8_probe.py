import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
exec(open(_os.path.join(_TESTS, "test_fp8_linear.py")).read().split("import torch, torch.nn.functional as Fn")[0])
import torch, wan_aio as w
R = []
def ok(n, c): R.append((n, bool(c)))
torch.cuda.get_device_capability = lambda d=None: (8, 9)
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_name = lambda d=None: "CPU (test)"
w._FP8_MODE.clear()
ok("essai sur une carte Ada (simulée) : rowwise retenu", w.fp8_matmul_mode("cpu") == "rowwise")
ok("résultat de l'essai gardé (une seule fois)", w._FP8_MODE == {0: "rowwise"})
torch.cuda.get_device_capability = lambda d=None: (8, 6); w._FP8_MODE.clear()
ok("carte RTX 30 (8.6) : pas de FP8 natif", w.fp8_matmul_mode("cpu") is None)
torch.cuda.get_device_capability = lambda d=None: (8, 9); w._FP8_MODE.clear()
real = w.fp8_linear
w.fp8_linear = lambda x, wq, s, b, mode: real(x, wq, s, b, mode) * 1.2   # calcul faux : écart 20 %
ok("écart trop grand à l'essai : refusé (bf16)", w.fp8_matmul_mode("cpu") is None)
w.fp8_linear = real; w._FP8_MODE.clear()
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    w.bench_fp8(rows=256, repeat=1, device="cpu")
out = buf.getvalue(); print(out)
ok("mesure : trois tailles de couche et total par step", out.count("écart") == 3 and "×40 blocs par step" in out)
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
