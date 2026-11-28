"""Samplers et schedulers repris de ComfyUI (comfy/k_diffusion/sampling.py, comfy/samplers.py, v0.28), pour les
modèles « flow » (Wan, Chroma) : x_sigma = (1 - sigma) * x0 + sigma * bruit.

Le modèle est une fonction `model(x, sigma) -> x0` (image débruitée prédite, CFG déjà appliqué).
"""

import math
from functools import partial

import numpy as np
import scipy.stats
import torch

SCHEDULERS = ["beta", "simple", "normal", "sgm_uniform", "karras", "exponential"]
SAMPLERS = ["euler", "euler_ancestral", "heun", "ipndm", "dpmpp_2m", "dpmpp_sde"]
ALIASES = {"euler_a": "euler_ancestral"}  # ancien nom utilisé par Emaki
# Appels du modèle par step (pour la barre d'avancement) : heun et dpmpp_sde évaluent deux fois.
MODEL_CALLS = {"heun": 2, "dpmpp_sde": 2}


SAMPLER_NOTES = {
    "euler": "Simple et stable. Workflow officiel de Chroma.",
    "euler_ancestral": "Ajoute du bruit à chaque step (plus de variété). Recommandé pour Wan Rapid AIO v10.",
    "heun": "Plus précis, mais 2 passages du modèle par step (≈ 2× plus lent).",
    "ipndm": "Multi-pas, bon à peu de steps. Recommandé pour Wan Rapid AIO MEGA v1 à v3.",
    "dpmpp_2m": "DPM++ 2M : multi-pas précis et net.",
    "dpmpp_sde": "DPM++ SDE : 2 passages par step, bruit brownien. Recommandé pour Wan Rapid AIO MEGA v12.",
}
SCHEDULER_NOTES = {
    "beta": "Recommandé (Wan Rapid AIO, Chroma).",
    "simple": "Répartition régulière, bon choix polyvalent.",
    "normal": "Répartition linéaire du temps.",
    "sgm_uniform": "Recommandé pour Wan Rapid AIO MEGA v1.",
    "karras": "⚠ Conçu pour SD1.5/SDXL : sur Wan et Chroma, image floue à peu de steps.",
    "exponential": "⚠ Conçu pour SD1.5/SDXL : sur Wan et Chroma, image floue à peu de steps.",
}


def canonical(sampler):
    return ALIASES.get(sampler, sampler)


class FlowSampling:
    """Équivalent de ModelSamplingDiscreteFlow de ComfyUI (ModelSamplingSD3 pour Wan, AuraFlow pour Chroma)."""

    def __init__(self, shift=1.0, multiplier=1000, timesteps=1000):
        self.shift, self.multiplier = shift, multiplier
        self.sigmas = self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps) * multiplier)
        self.sigma_min, self.sigma_max = self.sigmas[0], self.sigmas[-1]

    def sigma(self, timestep):
        t = torch.as_tensor(timestep, dtype=torch.float32) / self.multiplier
        return self.shift * t / (1 + (self.shift - 1) * t)  # time_snr_shift

    def timestep(self, sigma):
        return sigma * self.multiplier

    def percent_to_sigma(self, percent):
        if percent <= 0.0:
            return 1.0
        if percent >= 1.0:
            return 0.0
        return float(self.sigma(torch.tensor((1.0 - percent) * self.multiplier)))


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------


def _simple(ms, steps):
    ss = len(ms.sigmas) / steps
    return [float(ms.sigmas[-(1 + int(x * ss))]) for x in range(steps)] + [0.0]


def _normal(ms, steps, sgm=False):
    start, end = ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min)
    append_zero = True
    if sgm:
        timesteps = torch.linspace(start, end, steps + 1)[:-1]
    else:
        if math.isclose(float(ms.sigma(end)), 0, abs_tol=0.00001):
            steps += 1
            append_zero = False
        timesteps = torch.linspace(start, end, steps)
    sigs = [float(ms.sigma(ts)) for ts in timesteps]
    return sigs + [0.0] if append_zero else sigs


def _beta(ms, steps, alpha=0.6, beta=0.6):
    total = len(ms.sigmas) - 1
    ts = 1 - np.linspace(0, 1, steps, endpoint=False)
    ts = np.rint(scipy.stats.beta.ppf(ts, alpha, beta) * total)
    sigs, last = [], -1
    for t in ts:
        if t != last:
            sigs.append(float(ms.sigmas[int(t)]))
        last = t
    return sigs + [0.0]


def _karras(ms, steps, rho=7.0):
    ramp = torch.linspace(0, 1, steps)
    min_inv, max_inv = float(ms.sigma_min) ** (1 / rho), float(ms.sigma_max) ** (1 / rho)
    return [float(s) for s in (max_inv + ramp * (min_inv - max_inv)) ** rho] + [0.0]


def _exponential(ms, steps):
    sigs = torch.linspace(math.log(float(ms.sigma_max)), math.log(float(ms.sigma_min)), steps).exp()
    return [float(s) for s in sigs] + [0.0]


def get_sigmas(scheduler, steps, shift, beta_params=(0.6, 0.6), multiplier=1000):
    """Liste des sigmas (terminée par 0) pour `steps` steps, comme le nœud de scheduler de ComfyUI."""
    ms = FlowSampling(shift, multiplier)
    if scheduler == "beta":
        return _beta(ms, steps, *beta_params)
    if scheduler == "simple":
        return _simple(ms, steps)
    if scheduler == "normal":
        return _normal(ms, steps)
    if scheduler == "sgm_uniform":
        return _normal(ms, steps, sgm=True)
    if scheduler == "karras":
        return _karras(ms, steps)
    if scheduler == "exponential":
        return _exponential(ms, steps)
    raise ValueError(f"Scheduler inconnu : {scheduler}")


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def _to_d(x, sigma, denoised):
    return (x - denoised) / sigma


def _ancestral_step(sigma_from, sigma_to, eta=1.0):
    if not eta:
        return sigma_to, 0.0
    sigma_up = min(sigma_to, eta * (sigma_to ** 2 * (sigma_from ** 2 - sigma_to ** 2) / sigma_from ** 2) ** 0.5)
    sigma_down = (sigma_to ** 2 - sigma_up ** 2) ** 0.5
    return sigma_down, sigma_up


def _brownian_noise(x, sigmas, seed):
    """Bruit « arbre brownien » de dpmpp_sde (torchsde), comme ComfyUI ; bruit gaussien si torchsde absent."""
    try:
        import torchsde
    except ImportError:
        return None
    positive = [s for s in sigmas if s > 0]
    t0, t1 = torch.tensor(min(positive)), torch.tensor(max(sigmas))
    tree = torchsde.BrownianTree(t0, torch.zeros_like(x, device="cpu"), t1, entropy=seed)

    def sample(sigma, sigma_next):
        a, b = sorted((float(sigma), float(sigma_next)))
        sign = 1 if float(sigma) < float(sigma_next) else -1
        w = tree(torch.tensor(a), torch.tensor(b)).to(x.device, x.dtype) * sign
        return w / abs(b - a) ** 0.5

    return sample


def sample(name, model, x, sigmas, generator=None, seed=0, shift=1.0, on_step_start=None, on_step_end=None,
           cancel_check=None):
    """Échantillonne avec le sampler `name` (noms ComfyUI). `x` = bruit initial déjà à l'échelle de sigmas[0].
    on_step_start(i, n, sigma) / on_step_end(i, n) : i de 1 à n. Renvoie le latent final."""
    name = canonical(name)
    sigmas = [float(s) for s in sigmas]
    n = len(sigmas) - 1
    device = x.device

    def noise():
        return torch.randn(x.shape, generator=generator, device="cpu", dtype=torch.float32).to(device)

    def step_start(i):
        if cancel_check:
            cancel_check()
        if on_step_start:
            on_step_start(i + 1, n, sigmas[i])

    def step_end(i):
        if on_step_end:
            on_step_end(i + 1, n)

    if name == "euler":
        for i in range(n):
            step_start(i)
            denoised = model(x, sigmas[i])
            x = x + _to_d(x, sigmas[i], denoised) * (sigmas[i + 1] - sigmas[i])
            step_end(i)
        return x

    if name == "euler_ancestral":  # version « rectified flow » de ComfyUI pour les modèles flow, eta = 1
        for i in range(n):
            step_start(i)
            s, s_next = sigmas[i], sigmas[i + 1]
            denoised = model(x, s)
            if s_next == 0:
                x = denoised
            else:
                sigma_down = s_next * (s_next / s)
                alpha_next, alpha_down = 1 - s_next, 1 - sigma_down
                renoise = max(s_next ** 2 - sigma_down ** 2 * alpha_next ** 2 / alpha_down ** 2, 0.0) ** 0.5
                ratio = sigma_down / s
                x = ratio * x + (1 - ratio) * denoised
                x = (alpha_next / alpha_down) * x + noise() * renoise
            step_end(i)
        return x

    if name == "heun":
        for i in range(n):
            step_start(i)
            denoised = model(x, sigmas[i])
            d = _to_d(x, sigmas[i], denoised)
            dt = sigmas[i + 1] - sigmas[i]
            if sigmas[i + 1] == 0:
                x = x + d * dt
            else:
                x_2 = x + d * dt
                d_2 = _to_d(x_2, sigmas[i + 1], model(x_2, sigmas[i + 1]))
                x = x + (d + d_2) / 2 * dt
            step_end(i)
        return x

    if name == "ipndm":
        buffer, max_order = [], 4
        for i in range(n):
            step_start(i)
            t_cur, t_next = sigmas[i], sigmas[i + 1]
            denoised = model(x, t_cur)
            d_cur = (x - denoised) / t_cur
            order = min(max_order, i + 1)
            if t_next == 0:
                x_next = denoised
            elif order == 1:
                x_next = x + (t_next - t_cur) * d_cur
            elif order == 2:
                x_next = x + (t_next - t_cur) * (3 * d_cur - buffer[-1]) / 2
            elif order == 3:
                x_next = x + (t_next - t_cur) * (23 * d_cur - 16 * buffer[-1] + 5 * buffer[-2]) / 12
            else:
                x_next = x + (t_next - t_cur) * (55 * d_cur - 59 * buffer[-1] + 37 * buffer[-2] - 9 * buffer[-3]) / 24
            if len(buffer) == max_order - 1:
                buffer = buffer[1:] + [d_cur]
            else:
                buffer.append(d_cur)
            x = x_next
            step_end(i)
        return x

    if name == "dpmpp_2m":
        old_denoised = None
        t_fn = lambda s: -math.log(s) if s > 0 else math.inf  # noqa: E731
        for i in range(n):
            step_start(i)
            denoised = model(x, sigmas[i])
            t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
            h = t_next - t
            ratio = sigmas[i + 1] / sigmas[i]  # sigma_fn(t_next) / sigma_fn(t)
            coef = -math.expm1(-h)
            if old_denoised is None or sigmas[i + 1] == 0:
                x = ratio * x + coef * denoised
            else:
                r = (t - t_fn(sigmas[i - 1])) / h
                x = ratio * x + coef * ((1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised)
            old_denoised = denoised
            step_end(i)
        return x

    if name == "dpmpp_sde":
        lambda_fn = lambda s: math.log((1 - s) / s)  # noqa: E731  (logit inversé : log(alpha / sigma))
        sigma_fn = lambda lam: 1 / (1 + math.exp(lam))  # noqa: E731
        brownian = _brownian_noise(x, sigmas, seed)  # bornes calculées avant le décalage, comme ComfyUI
        noise_at = brownian or (lambda a, b: noise())
        if sigmas[0] >= 1:  # logSNR infini à sigma = 1 : ComfyUI décale légèrement le premier sigma
            sigmas = [FlowSampling(shift).percent_to_sigma(1e-4)] + sigmas[1:]
        r, fac = 0.5, 1.0  # fac = 1 / (2 r)
        for i in range(n):
            step_start(i)
            denoised = model(x, sigmas[i])
            if sigmas[i + 1] == 0:
                x = denoised
            else:
                lambda_s, lambda_t = lambda_fn(sigmas[i]), lambda_fn(sigmas[i + 1])
                h = lambda_t - lambda_s
                lambda_s_1 = lambda_s + r * h
                sigma_s_1 = sigma_fn(lambda_s_1)
                alpha_s = sigmas[i] * math.exp(lambda_s)
                alpha_s_1 = sigma_s_1 * math.exp(lambda_s_1)
                alpha_t = sigmas[i + 1] * math.exp(lambda_t)
                # Step 1
                sd, su = _ancestral_step(math.exp(-lambda_s), math.exp(-lambda_s_1))
                h_ = -math.log(sd) - lambda_s
                x_2 = (alpha_s_1 / alpha_s) * math.exp(-h_) * x - alpha_s_1 * math.expm1(-h_) * denoised
                x_2 = x_2 + alpha_s_1 * noise_at(sigmas[i], sigma_s_1) * su
                denoised_2 = model(x_2, sigma_s_1)
                # Step 2
                sd, su = _ancestral_step(math.exp(-lambda_s), math.exp(-lambda_t))
                h_ = -math.log(sd) - lambda_s
                denoised_d = (1 - fac) * denoised + fac * denoised_2
                x = (alpha_t / alpha_s) * math.exp(-h_) * x - alpha_t * math.expm1(-h_) * denoised_d
                x = x + alpha_t * noise_at(sigmas[i], sigmas[i + 1]) * su
            step_end(i)
        return x

    raise ValueError(f"Sampler inconnu : {name}")
