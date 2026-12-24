"""Son -> vidéo avec Wan 2.2 S2V, sans ComfyUI : un personnage (image de référence) chante ou parle sur un son.

Même déroulé que le workflow ComfyUI « Wan2.2-S2V Audio-Driven Video Generation » : le son est découpé en
segments de 80 frames (5 s à 16 i/s) ; le 1er segment part de l'image de référence, chaque segment suivant
reprend les 19 derniers latents générés comme mouvement passé (nœud « Video S2V Extend »). Tous les latents sont
décodés d'un seul tenant à la fin, puis le son est ajouté à la vidéo.

Exemple :
    .venv\\Scripts\\python.exe s2v.py inputs\\chanteur.png chanson.mp3 -p "the man sings passionately" ^
        --checkpoint models\\wan2.2_s2v_14B_fp8_scaled.safetensors --audio-encoder models\\wav2vec2_large_english_fp16.safetensors ^
        --text-encoder models\\wan22_aio.safetensors --vae models\\wan22_aio.safetensors --start 30 --duration 10
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import math
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import samplers
import prompt_parts
import wan_aio
import wan_s2v
from i2v import BASE_DIR, OUTPUTS_DIR, VIDEO_QUALITY, encode_video

DEVICE = "cuda"
FPS = wan_s2v.FPS
CHUNK_LATENTS = 20                 # latents générés par segment (77 frames dans ComfyUI, 80 ici : voir decode)
CHUNK_FRAMES = CHUNK_LATENTS * 4   # frames vidéo (et embeddings audio) par segment
SIZE_MULTIPLE = 64                 # tailles du code officiel ; FramePack (4x) et la modulation tombent juste
# Prompt négatif du workflow ComfyUI officiel (Wan, en chinois).
DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
    "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
    "三条腿，背景人很多，倒着走")
AUDIO_TYPES = "*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus *.wma *.mp4 *.mkv *.mov *.webm"


@dataclass
class S2VSettings:
    image: str
    audio: str
    prompt: str
    negative_prompt: str = DEFAULT_NEGATIVE
    checkpoint: str | None = None      # transformer S2V (wan2.2_s2v_14B_fp8_scaled.safetensors)
    audio_encoder: str | None = None   # wav2vec2_large_english_fp16.safetensors
    text_encoder: str | None = None    # checkpoint AIO, ou umt5_xxl_fp8_e4m3fn_scaled.safetensors
    vae: str | None = None             # checkpoint AIO, ou wan_2.1_vae.safetensors
    loras: list = field(default_factory=list)  # [(chemin, force)], ex. lightx2v 4 steps
    base_dir: str | None = None        # configs + tokenizer (models/wan21-i2v-base)
    start: float = 0.0                 # début de l'extrait dans le son (s)
    duration: float | None = None      # durée de l'extrait (s) ; None : jusqu'à la fin
    width: int | None = None           # None : calculé depuis l'image et `area`
    height: int | None = None
    area: int = 832 * 480
    steps: int = 4
    guidance_scale: float = 1.0
    shift: float = 8.0
    sampler: str = "uni_pc"
    scheduler: str = "simple"
    seed: int | None = None
    output: str | None = None
    output_dir: str | None = None
    vae_fp32: bool = False
    sage_attention: bool = True
    video_quality: str = "balanced"


STAGES = [
    ("audio", "Audio"),
    ("text", "Texte"),
    ("image", "Image"),
    ("load", "Modèle"),
    ("sample", "Sampling"),
    ("decode", "Décodage"),
    ("save", "Export"),
]


# ---------------------------------------------------------------------------
# Son (ffmpeg d'imageio-ffmpeg, déjà installé pour l'export vidéo)
# ---------------------------------------------------------------------------


def _ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def audio_duration(path):
    """Durée du son en secondes (lue dans l'en-tête par ffmpeg)."""
    proc = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True,
                          creationflags=_NO_WINDOW)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr.decode(errors="replace"))
    if not match:
        raise ValueError(f"Son illisible : {path}")
    h, m, s = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_audio(path, start=0.0, duration=None, rate=wan_s2v.AUDIO_RATE):
    """Extrait mono à `rate` Hz, en float32 (numpy)."""
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError("Lecture du son impossible :\n" + proc.stderr.decode(errors="replace")[-400:])
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size < rate // 10:
        raise ValueError("Extrait audio trop court (moins de 0,1 s).")
    return audio


def mux_audio(video, audio, start, duration, output, log=print):
    """Ajoute l'extrait sonore à la vidéo (flux vidéo copié tel quel, son en AAC 192 kb/s)."""
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-shortest", "-movflags", "+faststart", str(output)]
    proc = subprocess.run(cmd, capture_output=True, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError("Ajout du son impossible :\n" + proc.stderr.decode(errors="replace")[-400:])
    log("Son ajouté à la vidéo (AAC 192 kb/s)")


# ---------------------------------------------------------------------------
# Encodeur de texte et VAE : depuis un checkpoint AIO ou depuis les fichiers séparés de ComfyUI
# ---------------------------------------------------------------------------


class ComponentFile:
    """Vue d'un .safetensors qui répond à aio.load(préfixe AIO) quel que soit le préfixe réel du fichier."""

    def __init__(self, path, wanted, marker, candidates):
        self.ckpt = wan_aio.AIOCheckpoint(path)
        keys = set(self.ckpt.keys)
        self.prefix = next((p for p in (wanted, *candidates) if p + marker in keys), None)
        if self.prefix is None:
            raise ValueError(f"{Path(path).name} : composant introuvable ({marker}).")

    def load(self, _prefix, mmap=False):
        sd = self.ckpt.load(self.prefix, mmap=mmap)
        if "shared.weight" not in sd and "encoder.embed_tokens.weight" in sd:  # UMT5 sans « shared »
            sd["shared.weight"] = sd["encoder.embed_tokens.weight"]
        return sd


def text_encoder_file(path):
    return ComponentFile(path, wan_aio.TEXT_ENCODER_PREFIX, "encoder.final_layer_norm.weight",
                         ("", "umt5xxl.transformer.", "text_encoders.umt5xxl.", "text_encoder."))


def vae_file(path):
    return ComponentFile(path, wan_aio.VAE_PREFIX, "decoder.conv1.weight", ("", "first_stage_model.", "vae_model."))


BASE_FILES = ["text_encoder/config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
              "vae/config.json"]


def check_models(s):
    """Liste des problèmes (fichiers absents, formats non reconnus) ; vide si tout est prêt."""
    problems = []
    error = wan_s2v.check_s2v_file(s.checkpoint)
    if error:
        problems.append(error)
    error = wan_s2v.check_audio_encoder(s.audio_encoder)
    if error:
        problems.append(error)
    for label, path, opener in (("encodeur de texte", s.text_encoder, text_encoder_file), ("VAE", s.vae, vae_file)):
        if not path or not Path(path).is_file():
            problems.append(f"{label} : {path or '(aucun)'}")
            continue
        try:
            opener(path)
        except Exception as e:
            problems.append(f"{label} : {e}")
    for path, _ in s.loras:
        if path and not Path(path).is_file():
            problems.append(f"LoRA : {path}")
    base = Path(s.base_dir) if s.base_dir else BASE_DIR
    problems += [str(base / f) for f in BASE_FILES if not (base / f).is_file()]
    return problems


# ---------------------------------------------------------------------------
# Image, tailles, décodage
# ---------------------------------------------------------------------------


def fit_size(image_w, image_h, area, multiple=SIZE_MULTIPLE):
    scale = (area / (image_w * image_h)) ** 0.5
    w = max(multiple, round(image_w * scale / multiple) * multiple)
    h = max(multiple, round(image_h * scale / multiple) * multiple)
    return w, h


def prepare_image(path, width, height, area):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if not width or not height:
        width, height = fit_size(*image.size, area)
    width, height = width // SIZE_MULTIPLE * SIZE_MULTIPLE, height // SIZE_MULTIPLE * SIZE_MULTIPLE
    return image, ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS, centering=(0.5, 0.5))


@torch.no_grad()
def decode_streaming(vae, latents, device, on_frame=None, cancel=None):
    """Décodage du VAE Wan latent par latent (comme AutoencoderKLWan._decode, cache causal compris), chaque groupe
    de frames passant aussitôt en RAM : la VRAM ne contient jamais toute la vidéo, quelle que soit sa durée."""
    mean, std = wan_aio._latent_stats(vae, device)
    z = (latents.to(device).float() * std + mean).to(vae.dtype)
    frames = []
    vae.clear_cache()
    try:
        x = vae.post_quant_conv(z)
        for i in range(x.shape[2]):
            wan_aio.raise_if_cancelled(cancel)
            vae._conv_idx = [0]
            out = vae.decoder(x[:, :, i:i + 1], feat_cache=vae._feat_map, feat_idx=vae._conv_idx, first_chunk=(i == 0))
            out = ((out.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            frames += [Image.fromarray(f) for f in out[0].permute(1, 2, 3, 0).cpu().numpy()]
            if on_frame:
                on_frame(i + 1, x.shape[2])
    finally:
        vae.clear_cache()
    return frames


# ---------------------------------------------------------------------------
# Génération
# ---------------------------------------------------------------------------

_CACHE = {"prompts": {}, "audio": {}}


def _remember(kind, key, value, limit):
    entries = _CACHE[kind]
    entries.pop(key, None)
    entries[key] = value
    while len(entries) > limit:
        entries.pop(next(iter(entries)))


def plan(s):
    """(début, durée, frames, segments) de l'extrait demandé."""
    total = audio_duration(s.audio)
    start = min(max(0.0, float(s.start or 0.0)), total)
    duration = total - start if s.duration is None else min(float(s.duration), total - start)
    if duration <= 0.1:
        raise ValueError(f"Extrait vide : le son dure {total:.1f} s, début demandé à {start:.1f} s.")
    frames = math.ceil(duration * FPS)
    return start, duration, frames, math.ceil(frames / CHUNK_FRAMES)


def generate(s: S2VSettings, log=print, progress=None, status=None, cancel=None):
    """Génère la vidéo parlante / chantante. Renvoie (frames PIL, chemin du .mp4 avec le son).
    Callbacks et annulation : mêmes conventions que i2v.generate (événements job, stage, step_start, block,
    step_end ; `cancel` = threading.Event)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : un GPU NVIDIA est nécessaire.")
    problems = check_models(s)
    if problems:
        raise FileNotFoundError("Modèle indisponible :\n  " + "\n  ".join(problems))
    s = prompt_parts.guard(s, log)   # bloc négatif glissé dans le prompt : retiré, mis dans le négatif
    device = DEVICE
    progress = progress or (lambda frac, text: None)
    status = status or (lambda **event: None)
    base_dir = Path(s.base_dir) if s.base_dir else BASE_DIR
    seed = s.seed if s.seed is not None else random.randrange(2**32)
    stage_started = {}
    t0 = time.time()

    def stage(key, state):
        if state == "active":
            wan_aio.raise_if_cancelled(cancel)
            stage_started[key] = time.time()
            status(type="stage", stage=key, state=state)
        else:
            status(type="stage", stage=key, state=state, duration=time.time() - stage_started[key])

    start, duration, num_frames, chunks = plan(s)
    original, image = prepare_image(s.image, s.width, s.height, s.area)
    width, height = image.size
    total_steps = chunks * s.steps
    log(f"Extrait {start:.2f} → {start + duration:.2f} s ({duration:.2f} s) : {num_frames} frames à {FPS} i/s, "
        f"{chunks} segment(s) de {CHUNK_FRAMES} frames · vidéo {width}x{height} · seed {seed}")
    status(type="job", width=width, height=height, frames=num_frames, seed=seed, steps=total_steps,
           model=Path(s.checkpoint).name, kind="s2v")

    # 1. Son -> embeddings wav2vec2, un par frame vidéo
    stage("audio", "active")
    progress(0.01, "Analyse du son")
    audio_file = Path(s.audio).resolve()
    audio_key = (str(audio_file), audio_file.stat().st_mtime, round(start, 3), round(duration, 3),
                 str(s.audio_encoder))
    bucket = _CACHE["audio"].get(audio_key)
    if bucket is not None:
        log("Son : déjà analysé (cache)")
    else:
        wav = load_audio(audio_file, start, duration)
        log(f"wav2vec2 : {len(wav) / wan_s2v.AUDIO_RATE:.1f} s de son…")
        encoder = wan_s2v.load_wav2vec2(s.audio_encoder, device)
        states = encoder(torch.from_numpy(wav)[None].to(device))
        del encoder
        bucket = wan_s2v.audio_bucket([st.float().cpu() for st in states], CHUNK_FRAMES)
        del states
        wan_aio.free_memory()
        _remember("audio", audio_key, bucket, limit=2)
    stage("audio", "done")

    # 2. Texte
    stage("text", "active")
    progress(0.04, "Encodage du texte")
    cfg = s.guidance_scale != 1.0
    prompt_key = (str(s.text_encoder), s.prompt, s.negative_prompt if cfg else None)
    cached = _CACHE["prompts"].get(prompt_key)
    if cached:
        log("Texte : prompt déjà encodé (cache)")
        prompt_embeds, negative_embeds = (t.to(device) if t is not None else None for t in cached)
    else:
        log("Encodeur de texte UMT5 (fp8)…")
        tokenizer, te, embedding = wan_aio.load_text_encoder(text_encoder_file(s.text_encoder), base_dir, device)
        prompt_embeds = wan_aio.encode_prompt(tokenizer, te, embedding, s.prompt, device)
        negative_embeds = wan_aio.encode_prompt(tokenizer, te, embedding, s.negative_prompt, device) if cfg else None
        del tokenizer, te, embedding
        wan_aio.free_memory()
        _remember("prompts", prompt_key, (prompt_embeds.cpu(), negative_embeds.cpu() if cfg else None), limit=8)
    stage("text", "done")

    # 3. Image de référence -> latent
    stage("image", "active")
    progress(0.07, "Encodage de l'image")
    vae = wan_aio.load_vae(vae_file(s.vae), base_dir, torch.float32 if s.vae_fp32 else torch.bfloat16)
    vae.to(device)
    wan_aio.configure_vae_tiling(vae, width, height)
    ref_latent = wan_aio._encode(vae, wan_aio.image_to_tensor(image).unsqueeze(2), device)
    vae.to("cpu")
    wan_aio.free_memory()
    stage("image", "done")

    # 4. Transformer S2V (+ LoRA)
    stage("load", "active")
    progress(0.1, "Chargement du transformer")
    log("Chargement du transformer S2V 14B (poids lus directement dans le fichier)…")
    model = wan_s2v.load_s2v(s.checkpoint, device)
    for path, strength in s.loras:
        if path and strength:
            wan_s2v.apply_lora(model, path, strength, log=log)
    model.sage = bool(s.sage_attention) and _sage_ok()
    log("Attention : SageAttention (INT8)" if model.sage else "Attention : PyTorch standard")
    log("Opérations fusionnées : " + ("compilées (Triton)" if _fast_ops() else "non compilées (Triton indisponible)"))
    lat_h, lat_w = height // 8, width // 8
    tokens = CHUNK_LATENTS * (lat_h // 2) * (lat_w // 2)
    tokens += (lat_h // 2) * (lat_w // 2) * 2 + (lat_h // 4) * (lat_w // 4) + (lat_h // 8) * (lat_w // 8)
    budget = torch.cuda.mem_get_info()[0] - wan_aio.activation_reserve_gib(tokens) * 2**30
    streamer = wan_aio.BlockStreamer(model.units, device, budget)
    log(f"Poids : {streamer.resident_count}/{len(model.units)} blocs résidents sur le GPU "
        f"({streamer.resident_bytes / 2**30:.1f} Gio), les autres préchargés pendant le calcul")
    stage("load", "done")

    # 5. Sampling, segment par segment
    stage("sample", "active")
    sampler = samplers.canonical(s.sampler)
    sigmas = samplers.sigmas_for(sampler, s.scheduler, s.steps, s.shift)
    log(f"Sampling {sampler} / {s.scheduler}, {s.steps} steps x {chunks} segment(s), CFG {s.guidance_scale}, "
        f"shift {s.shift}")
    per_step = len(model.units) * (2 if cfg else 1) * samplers.MODEL_CALLS.get(sampler, 1)
    counter = {"done": 0, "step_t0": 0.0, "offset": 0}

    def on_block(*_):
        wan_aio.raise_if_cancelled(cancel)
        counter["done"] += 1
        status(type="block", done=min(counter["done"], per_step), total=per_step)

    hooks = [u.register_forward_hook(on_block) for u in model.units]

    def on_step_start(i, n, sigma):
        wan_aio.raise_if_cancelled(cancel)
        counter["done"], counter["step_t0"] = 0, time.time()
        status(type="step_start", step=counter["offset"] + i, steps=total_steps, sigma=sigma)
        status(type="block", done=0, total=per_step)

    def on_step(i, n):
        step = counter["offset"] + i
        took = time.time() - counter["step_t0"]
        status(type="step_end", step=step, steps=total_steps, duration=took)
        progress(0.12 + 0.76 * step / total_steps, f"Segment {counter['chunk'] + 1}/{chunks} : step {i}/{n}")
        log(f"  segment {counter['chunk'] + 1}/{chunks}, step {i}/{n} en {took:.1f} s "
            f"({time.time() - t0:.0f} s au total)")

    latents = []
    shape = (1, 16, CHUNK_LATENTS, lat_h, lat_w)
    try:
        for k in range(chunks):
            counter["chunk"], counter["offset"] = k, k * s.steps
            audio = bucket[..., k * CHUNK_FRAMES:(k + 1) * CHUNK_FRAMES]
            if audio.shape[-1] < CHUNK_FRAMES:
                audio = torch.nn.functional.pad(audio, (0, CHUNK_FRAMES - audio.shape[-1]))
            audio = audio.to(device)
            pos_audio = model.encode_audio(audio, CHUNK_LATENTS)
            neg_audio = model.encode_audio(audio * 0.0, CHUNK_LATENTS) if cfg else None
            motion = torch.cat(latents, dim=2)[:, :, -wan_s2v.MOTION_LATENTS:].to(device) if latents else None
            extra = dict(ref_latent=ref_latent, motion_latent=motion)

            def denoise(x, sigma):
                timestep = torch.tensor([sigma * 1000.0], device=device)
                inp = x.to(wan_aio.COMPUTE_DTYPE)
                v = model(inp, timestep, prompt_embeds, audio=pos_audio, **extra)
                if cfg:
                    v_neg = model(inp, timestep, negative_embeds, audio=neg_audio, **extra)
                    v = v_neg + s.guidance_scale * (v - v_neg)
                return x - sigma * v

            generator = torch.Generator("cpu").manual_seed(seed + k)
            x = torch.randn(shape, generator=generator, dtype=torch.float32).to(device) * sigmas[0]
            lat = samplers.sample(sampler, denoise, x, sigmas, generator=generator, seed=seed + k, shift=s.shift,
                                  on_step_start=on_step_start, on_step_end=on_step)
            latents.append(lat.float().cpu())
    finally:
        for h in hooks:
            h.remove()
        streamer.close()
    if streamer.misses:
        log(f"Préchargement : {streamer.misses} blocs chargés sans anticipation")
    model = streamer = None  # libère le transformer (ses poids restent dans le fichier projeté)
    wan_aio.free_memory()
    stage("sample", "done")

    # 6. Décodage : [référence, segments…] d'un seul tenant (continuité temporelle du VAE causal), puis la frame
    # de référence est retirée : la frame k correspond alors exactement à l'instant k / 16 s du son.
    stage("decode", "active")
    progress(0.9, "Décodage VAE")
    vae.to(device)
    all_latents = torch.cat([ref_latent.float().cpu()] + latents, dim=2)
    log(f"Décodage VAE de {all_latents.shape[2]} latents, frame par frame…")
    frames = decode_streaming(vae, all_latents, device, cancel=cancel,
                              on_frame=lambda i, n: progress(0.9 + 0.07 * i / n, f"Décodage VAE {i}/{n}"))
    frames = frames[1:num_frames + 1]
    del vae
    wan_aio.free_memory()
    stage("decode", "done")

    # 7. Export : vidéo H.264 puis ajout du son
    stage("save", "active")
    progress(0.98, "Encodage H.264 et ajout du son")
    output_dir = Path(s.output_dir) if s.output_dir else OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(s.output or output_dir / f"{Path(s.image).stem}_s2v_{time.strftime('%Y%m%d-%H%M%S')}_{seed}.mp4")
    silent = output.with_name(output.stem + "_sans_son.mp4")
    encode_video(frames, silent, FPS, s.video_quality, log=log)
    try:
        mux_audio(silent, s.audio, start, duration, output, log=log)
        silent.unlink(missing_ok=True)
    except RuntimeError as e:
        log(f"{e}\nVidéo gardée sans le son.")
        output = silent
    stage("save", "done")
    progress(1.0, "Terminé")
    log(f"Vidéo enregistrée : {output} ({time.time() - t0:.0f} s)")
    return frames, str(output)


def _sage_ok():
    return wan_aio.sage_available()


def _fast_ops():
    import wan_fast

    return wan_fast.compile_ops()


def main():
    p = argparse.ArgumentParser(description="Son -> vidéo avec Wan 2.2 S2V (sans ComfyUI)")
    p.add_argument("image")
    p.add_argument("audio")
    p.add_argument("-p", "--prompt", default="")
    p.add_argument("-n", "--negative-prompt", default=DEFAULT_NEGATIVE)
    p.add_argument("--checkpoint", required=True, help="transformer S2V (.safetensors, fp8 scaled ou bf16)")
    p.add_argument("--audio-encoder", required=True, help="wav2vec2_large_english_fp16.safetensors")
    p.add_argument("--text-encoder", required=True, help="checkpoint AIO ou umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    p.add_argument("--vae", required=True, help="checkpoint AIO ou wan_2.1_vae.safetensors")
    p.add_argument("--lora", action="append", default=[], metavar="FICHIER[:FORCE]",
                   help="LoRA (ex. lightx2v 4 steps) ; répétable")
    p.add_argument("--start", type=float, default=0.0, help="début de l'extrait (s)")
    p.add_argument("--duration", type=float, help="durée de l'extrait (s) ; défaut : jusqu'à la fin")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--area", type=int, default=832 * 480)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", type=float, default=1.0, dest="guidance_scale")
    p.add_argument("--shift", type=float, default=8.0)
    p.add_argument("--sampler", choices=samplers.SAMPLERS + list(samplers.ALIASES), default="uni_pc")
    p.add_argument("--scheduler", choices=samplers.SCHEDULERS, default="simple")
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--output")
    p.add_argument("--output-dir")
    p.add_argument("--base-dir")
    p.add_argument("--vae-fp32", action="store_true")
    p.add_argument("--no-sage", action="store_false", dest="sage_attention")
    p.add_argument("--quality", choices=list(VIDEO_QUALITY), default="balanced", dest="video_quality")
    args = vars(p.parse_args())
    loras = []
    for item in args.pop("lora"):
        path, _, strength = item.rpartition(":") if re.search(r":[\d.]+$", item) else (item, "", "1")
        loras.append((path, float(strength)))
    generate(S2VSettings(loras=loras, **args))


if __name__ == "__main__":
    main()
