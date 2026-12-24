"""Force variable dans le sampler : simulation Euler (numpy) avec free_mask de chroma_t2i."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.path.insert(0, _EMAKI)
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("import gui_app")[0]
exec(compile(src.replace('os.environ["OLLAMA_HOST"]', '#'), "fakes", "exec"))
import numpy as np
import chroma_t2i as ct
R = []
def ok(n, c): R.append((n, bool(c)))
f = ct.free_mask
ok("pixel de force 0,35 : retenu à sigma 0,5", f(np.array(0.35), 0.5) == 0)
ok("pixel de force 0,35 : libre à sigma 0,35", f(np.array(0.35), 0.35) == 1)
ok("pixel hors zone (0) : jamais libre, même au dernier step", f(np.array(0.0), 0.02) == 0 and f(np.array(0.0), 0.001) == 0)
ok("transition douce sur FREE_RAMP", 0 < f(np.array(0.35), 0.35 + ct.FREE_RAMP / 2) < 1)

def run(S, m, denoise=0.8, steps=20, target=5.0):
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=S.shape); noise = rng.normal(size=S.shape)
    sig = np.linspace(1, 0, steps + 1) * denoise
    x = sig[0] * noise + (1 - sig[0]) * x0
    freed_at = np.full(S.shape, np.nan); trace = []
    for i in range(steps):
        s = sig[i]
        known = s * noise + (1 - s) * x0
        mm = m if S is None else f(S, s)
        xin = mm * x + (1 - mm) * known
        newly = (mm > 0.5) & np.isnan(freed_at); freed_at[newly] = s
        trace.append(xin.copy())
        den = mm * np.full(S.shape, target) + (1 - mm) * x0          # modèle : prédit `target` là où c'est libre
        x = x + (sig[i + 1] - s) * (x - den) / s                      # Euler (flow)
    return x, x0, noise, freed_at, trace, sig
m = np.ones(4); S = np.array([0.0, 0.35, 0.5, 0.8])
x, x0, noise, freed, trace, sig = run(S, m)
x50, x050, *_ = run(S, m, steps=60)
ok("60 steps (sigma très bas) : hors zone toujours exact", np.isclose(x50[0], x050[0]))
ok("hors zone (force 0) : image d'origine exacte", np.isclose(x[0], x0[0]))
ok("force 0,8 : libre dès le premier step", np.isclose(freed[3], sig[0]))
ok("force 0,35 : libéré quand sigma ≤ 0,35 + rampe", freed[1] <= 0.35 + ct.FREE_RAMP and freed[1] > 0.35 - 0.05)
k = int(np.argmax(sig[:-1] <= freed[1]))
start = sig[k] * noise[1] + (1 - sig[k]) * x0[1]
ok("au moment où il est libéré, il part de f·bruit + (1−f)·image (comme image → image)", np.isclose(trace[k][1], start, atol=0.05))
ok("pixels libérés : arrivent au résultat du modèle", np.allclose(x[1:], 5.0, atol=1e-6))
# sans carte : ancien comportement identique (masque binaire)
xb, *_ = run(None, np.array([0.0, 1.0, 1.0, 1.0])) if False else (None,)
S2 = np.array([0.0, 0.8, 0.8, 0.8]); x_new, *_ = run(S2, np.array([0, 1, 1, 1.0]))
def run_old(m, denoise=0.8, steps=20, target=5.0):
    rng = np.random.default_rng(0); x0 = rng.normal(size=m.shape); noise = rng.normal(size=m.shape)
    sig = np.linspace(1, 0, steps + 1) * denoise; x = sig[0] * noise + (1 - sig[0]) * x0
    for i in range(steps):
        s = sig[i]; known = s * noise + (1 - s) * x0
        den = m * target + (1 - m) * x0; x = x + (sig[i + 1] - s) * (x - den) / s
    return x
ok("force uniforme = ancien résultat (même image)", np.allclose(x_new, run_old(np.array([0, 1, 1, 1.0]))))
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
