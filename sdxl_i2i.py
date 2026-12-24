"""Image -> image avec un checkpoint SDXL (Juggernaut XL, Lustify, BadBoysPhoto…) : 2e passage « photo » sur une
image Chroma (peau, lumière, grain), sans ComfyUI.

Fichiers utilisés :
  - checkpoint : un .safetensors SDXL tout-en-un (UNet + 2 encodeurs CLIP + VAE), format ComfyUI / A1111
  - configs + tokenizers : models/sdxl-base (copie locale de stabilityai/stable-diffusion-xl-base-1.0, sans poids)

Mémoire (8 Go de VRAM) : les modèles Chroma sont libérés avant ; chaque composant SDXL ne monte sur le GPU que le
temps de son calcul (UNet ~5 Go en fp16) puis retourne en RAM, où le pipeline reste en cache entre deux images.
Prompt : les encodeurs CLIP de SDXL ne lisent que 77 tokens à la fois ; un prompt plus long est lu en morceaux
de 75 tokens mis bout à bout, comme ComfyUI et A1111 (voir encode_long_prompt).
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import functools
import json
import random
import struct
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

import chroma_t2i
import prompt_parts
import wan_aio

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
SDXL_BASE = ROOT / "models" / "sdxl-base"
REQUIRED_BASE_FILES = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
                       "text_encoder_2/config.json", "tokenizer/vocab.json", "tokenizer_2/vocab.json",
                       "unet/config.json", "vae/config.json"]
MAX_TOKENS = 77  # encodeurs CLIP de SDXL (début et fin de séquence compris)
CHUNK = MAX_TOKENS - 2  # tokens de texte par morceau d'un prompt long
SAMPLER_LABEL = "DPM++ 2M"
SCHEDULER_LABEL = "karras"
# Négatif courant des checkpoints SDXL photo : repousse le rendu peint / plastique.
DEFAULT_NEGATIVE = ("cartoon, painting, illustration, 3d render, cgi, plastic skin, airbrushed, oversaturated, "
                    "blurry, low quality, deformed, watermark, text")

_cache = {}


def is_sdxl(path):
    return bool(path) and chroma_t2i.transformer_family(path) == "SDXL"


def recommended():
    """Réglages courants des checkpoints SDXL photo. Les steps sont ceux d'un rendu complet : en image → image,
    le pipeline n'en fait que la part « force » (30 steps à force 0,35 -> 10 steps calculés). Force 0,3 : texture
    et lumière refaites, composition, tenue et visage à peu près gardés (au-delà, le visage change vite)."""
    return dict(steps=30, guidance_scale=5.0, denoise=0.3)


@functools.lru_cache(maxsize=8)
def _unet_in_channels(path, _mtime):
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    shape = header.get("model.diffusion_model.input_blocks.0.0.weight", {}).get("shape", [0, 4])
    return shape[1]


def check_models(path):
    """Fichiers manquants ou inutilisables (vide si tout va bien)."""
    if not path or not Path(path).is_file():
        return [f"checkpoint SDXL : {path or '(aucun)'}"]
    missing = []
    if not is_sdxl(path):
        missing.append(f"{Path(path).name} n'est pas un checkpoint SDXL.")
    elif _unet_in_channels(str(path), Path(path).stat().st_mtime) != 4:
        missing.append(f"{Path(path).name} est un modèle d'inpainting SDXL : pas pris en charge pour l'instant, "
                       f"choisissez un checkpoint SDXL normal.")
    missing += [f"config SDXL manquante : {SDXL_BASE / f}" for f in REQUIRED_BASE_FILES
                if not (SDXL_BASE / f).is_file()]
    return missing


def split_chunks(ids, tokenizer):
    """Découpe des tokens (sans début ni fin de séquence) en morceaux de CHUNK tokens au plus, comme A1111 /
    ComfyUI : un morceau plein est coupé de préférence après la dernière virgule ou le dernier point, s'il y en a
    un dans ses 20 derniers tokens (une phrase coupée en deux perd son sens à la jonction)."""
    breaks = {tokenizer.convert_tokens_to_ids(t) for t in (",</w>", ".</w>", ";</w>")}
    chunks, current = [], []
    for token in ids:
        current.append(token)
        if len(current) == CHUNK:
            cut = max((i + 1 for i, t in enumerate(current) if t in breaks), default=0)
            if cut and CHUNK - cut <= 20:
                chunks.append(current[:cut])
                current = current[cut:]
            else:
                chunks.append(current)
                current = []
    if current or not chunks:
        chunks.append(current)
    return chunks


@torch.no_grad()
def _encode_chunk(pipe, ids, device):
    """Un morceau -> (états cachés des deux encodeurs CLIP concaténés (1, 77, 2048), vecteur global (1, 1280)),
    exactement comme StableDiffusionXLPipeline.encode_prompt pour un prompt court."""
    hidden, pooled = [], None
    for tokenizer, encoder in ((pipe.tokenizer, pipe.text_encoder), (pipe.tokenizer_2, pipe.text_encoder_2)):
        row = [tokenizer.bos_token_id] + ids + [tokenizer.eos_token_id]
        row += [tokenizer.pad_token_id] * (MAX_TOKENS - len(row))
        out = encoder(torch.tensor([row], device=device), output_hidden_states=True)
        pooled = out[0]  # dernier encodeur (CLIP-G avec projection) : vecteur global du texte
        hidden.append(out.hidden_states[-2])
    return torch.cat(hidden, dim=-1), pooled


def encode_long_prompt(pipe, prompt, negative, cfg, device, log=print):
    """Prompt de longueur quelconque : morceaux encodés séparément puis mis bout à bout (l'UNet accepte une
    séquence de n'importe quelle longueur ; seul l'encodeur CLIP est limité à 77). Vecteur global : celui du
    premier morceau. Le négatif est complété par des morceaux vides jusqu'au même nombre de morceaux (CFG en un
    batch). Renvoie (embeds, embeds négatifs, global, global négatif), négatifs None sans CFG."""
    tokenizer = pipe.tokenizer
    pos = split_chunks(tokenizer(prompt, add_special_tokens=False).input_ids, tokenizer)
    neg = split_chunks(tokenizer(negative or "", add_special_tokens=False).input_ids, tokenizer) if cfg else []
    n = max(len(pos), len(neg))
    if len(pos) > 1 or len(neg) > 1:
        log(f"Texte : prompt de {sum(map(len, pos))} tokens lu en {len(pos)} morceaux"
            + (f", négatif en {len(neg)}" if cfg else "") + " (comme ComfyUI)")

    def encode(chunks):
        parts = [_encode_chunk(pipe, c, device) for c in chunks + [[]] * (n - len(chunks))]
        return torch.cat([p[0] for p in parts], dim=1), parts[0][1]

    embeds, pooled = encode(pos)
    if not cfg:
        return embeds, None, pooled, None
    neg_embeds, neg_pooled = encode(neg)  # négatif vide : chaîne vide encodée, comme diffusers avec ""
    return embeds, neg_embeds, pooled, neg_pooled


def release():
    """Libère le pipeline SDXL gardé en RAM (avant une vidéo Wan, qui a besoin de toute la mémoire)."""
    if _cache.pop("pipe", None) is not None:
        wan_aio.free_memory()


def _load(path, log):
    key = (str(path), Path(path).stat().st_mtime)
    entry = _cache.get("pipe")
    if entry and entry[0] == key:
        return entry[1], True
    release()
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline  # import tardif (ouverture)

    log(f"Chargement du checkpoint SDXL : {Path(path).name}…")
    pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
        str(path), config=str(SDXL_BASE), torch_dtype=torch.float16, local_files_only=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.enable_model_cpu_offload()  # chaque composant sur le GPU le temps de son calcul seulement
    pipe.set_progress_bar_config(disable=True)
    _cache["pipe"] = (key, pipe)
    return pipe, False


def generate(s: chroma_t2i.T2ISettings, log=print, progress=None, status=None, cancel=None):
    """Image → image SDXL. Mêmes réglages (T2ISettings, `transformer` = checkpoint SDXL), mêmes callbacks et même
    `cancel` que chroma_t2i.generate_t2i. Renvoie (image PIL, chemin du .png)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : un GPU NVIDIA est nécessaire.")
    missing = check_models(s.transformer)
    if missing:
        raise FileNotFoundError("Modèle indisponible :\n  " + "\n  ".join(missing))
    if not s.init_image:
        raise ValueError("SDXL n'est utilisé ici qu'en image → image : choisissez une image de départ.")
    if s.mask:
        raise ValueError("La retouche par zone n'est pas encore disponible avec SDXL : retirez le masque, ou "
                         "choisissez un modèle Chroma pour retoucher une zone.")
    s = prompt_parts.guard(s, log)   # bloc négatif glissé dans le prompt : retiré, mis dans le négatif
    progress = progress or (lambda frac, text: None)
    status = status or (lambda **event: None)
    try:
        return _generate(s, log, progress, status, cancel)
    except torch.cuda.OutOfMemoryError:
        release()
        raise RuntimeError("Mémoire GPU insuffisante : réduisez la taille de l'image ou fermez les applications "
                           "qui utilisent la carte graphique, puis relancez.")


def _generate(s, log, progress, status, cancel):
    width, height = s.width // 8 * 8, s.height // 8 * 8
    seed = s.seed if s.seed is not None else random.randrange(2**32)
    t0 = time.time()
    started = {}

    def stage(key, state):
        if state == "active":
            wan_aio.raise_if_cancelled(cancel)
            started[key] = time.time()
            status(type="stage", stage=key, state=state)
        else:
            status(type="stage", stage=key, state=state, duration=time.time() - started[key])

    real_steps = min(int(s.steps * s.denoise), s.steps)  # calcul du pipeline (get_timesteps)
    if real_steps < 1:
        raise ValueError(f"Force {s.denoise:.2f} trop faible pour {s.steps} steps : aucun step à calculer.")
    log(f"SDXL : {Path(s.transformer).name} — {width}x{height}, force {s.denoise:.2f} : {real_steps} steps calculés "
        f"sur {s.steps}, CFG {s.guidance_scale}, {SAMPLER_LABEL} {SCHEDULER_LABEL}, seed {seed}")
    if s.denoise >= 0.95:
        log("⚠ Force ≥ 0,95 : l'image de départ est quasiment ignorée, SDXL dessine une nouvelle image d'après le "
            "prompt. Pour affiner l'image, force 0,25 à 0,35.")
    status(type="job", width=width, height=height, frames=1, seed=seed, steps=real_steps,
           model=Path(s.transformer).name, kind="t2i")

    # 1. Modèle : Chroma libéré (la VRAM et une partie de la RAM servent à SDXL), pipeline SDXL en cache
    stage("load", "active")
    progress(0.02, "Chargement du modèle SDXL")
    if chroma_t2i._cache:
        chroma_t2i.release_cache()
        log("Modèles Chroma libérés (rechargés au prochain rendu Chroma)")
    pipe, hit = _load(s.transformer, log)
    log(f"Checkpoint SDXL : {'déjà chargé (cache)' if hit else 'chargé'}")
    stage("load", "done")

    # 2. Texte : prompt long lu en morceaux de 75 tokens
    stage("text", "active")
    progress(0.1, "Encodage du texte")
    cfg = s.guidance_scale > 1.0
    embeds, neg_embeds, pooled, neg_pooled = encode_long_prompt(
        pipe, s.prompt, s.negative_prompt, cfg, torch.device("cuda"), log)
    stage("text", "done")

    # 3. Sampling (le pipeline encode l'image de départ, bruite à la force voulue et ne calcule que la fin)
    stage("sample", "active")
    image = ImageOps.exif_transpose(Image.open(s.init_image)).convert("RGB")
    image = ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)  # recadrage centré si autre format
    log(f"Image de départ : {Path(s.init_image).name}, force {s.denoise:.2f}")
    clock = {"t": time.time()}

    def noise_level(scheduler):
        """Part de bruit restante (0 à 1) d'après le sigma courant du scheduler."""
        index = scheduler.step_index
        if index is None or index >= len(scheduler.sigmas):
            return 0.0
        sig = float(scheduler.sigmas[index])
        return sig / (1 + sig * sig) ** 0.5

    def on_step_end(pipeline, i, _t, kwargs):
        wan_aio.raise_if_cancelled(cancel)
        total = pipeline.num_timesteps
        duration = time.time() - clock["t"]
        status(type="step_end", step=i + 1, steps=total, duration=duration)
        progress(0.15 + 0.75 * (i + 1) / total, f"Sampling : {i + 1}/{total} steps terminés")
        log(f"  step {i + 1}/{total} en {duration:.1f} s ({time.time() - t0:.0f} s au total)")
        if i + 1 < total:
            clock["t"] = time.time()
            status(type="step_start", step=i + 2, steps=total, sigma=noise_level(pipeline.scheduler))
        else:
            stage("sample", "done")
            stage("decode", "active")
            progress(0.92, "Décodage VAE")
        return kwargs

    status(type="step_start", step=1, steps=real_steps, sigma=s.denoise)
    clock["t"] = time.time()
    with torch.no_grad():
        result = pipe(image=image, strength=s.denoise, num_inference_steps=s.steps,
                      guidance_scale=s.guidance_scale, prompt_embeds=embeds, negative_prompt_embeds=neg_embeds,
                      pooled_prompt_embeds=pooled, negative_pooled_prompt_embeds=neg_pooled,
                      generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=on_step_end,
                      output_type="pil").images[0]
    torch.cuda.empty_cache()
    stage("decode", "done")

    # 4. Export PNG (paramètres enregistrés dans le fichier ; sans le prompt si s.private)
    stage("save", "active")
    output_dir = Path(s.output_dir) if s.output_dir else chroma_t2i.IMAGES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"sdxl_i2i_{time.strftime('%Y%m%d-%H%M%S')}_{seed}.png"
    fields = (("prompt", s.prompt), ("negative_prompt", s.negative_prompt), ("seed", seed),
              ("steps", s.steps), ("cfg", s.guidance_scale), ("sampler", SAMPLER_LABEL),
              ("scheduler", SCHEDULER_LABEL), ("model", Path(s.transformer).name),
              ("init_image", Path(s.init_image).name), ("denoise", s.denoise))
    result.save(output, pnginfo=chroma_t2i.png_info(fields, s.private))
    stage("save", "done")
    progress(1.0, "Terminé")
    log(f"Image enregistrée : {output} ({time.time() - t0:.0f} s)")
    return result, str(output)
