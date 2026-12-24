"""Image -> vidéo avec un checkpoint ComfyUI "Wan 2.2 I2V Rapid AIO", sans ComfyUI.

Exemple :
    .venv\\Scripts\\python.exe i2v.py inputs\\photo.jpg -p "la caméra avance lentement, elle sourit"
"""

import os

# Génération 100 % locale : aucune requête vers Hugging Face (tout est lu dans models/).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

import samplers
import prompt_parts
import wan_aio

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
MODELS_DIR = ROOT / "models"
BASE_DIR = MODELS_DIR / "wan21-i2v-base"
OUTPUTS_DIR = ROOT / "outputs"


@dataclass
class Settings:
    image: str
    prompt: str
    negative_prompt: str = ""
    checkpoint: str | None = None
    width: int | None = None  # None : calculé depuis l'image et `area`
    height: int | None = None
    area: int = 832 * 480
    num_frames: int = 81
    steps: int = 4
    guidance_scale: float = 1.0
    shift: float = 8.0
    sampler: str = "euler_ancestral"  # noms ComfyUI, voir samplers.SAMPLERS
    scheduler: str = "beta"  # voir samplers.SCHEDULERS
    vace_strength: float = 1.0  # modèles MEGA : force du conditionnement VACE (1re frame)
    seed: int | None = None
    fps: int = 16
    output: str | None = None
    output_dir: str | None = None  # défaut : outputs/
    base_dir: str | None = None  # configs + tokenizer + CLIP vision ; défaut : models/wan21-i2v-base
    vae_fp32: bool = False
    sage_attention: bool = True  # SageAttention si le paquet est installé (repli automatique sinon)
    fp8_matmul: bool = True      # Linear des blocs calculées en FP8 natif (RTX 40 et +), repli bf16 automatique
    video_quality: str = "balanced"  # clé de VIDEO_QUALITY


# Niveaux de qualité de l'encodage H.264 : (libellé, CQ pour NVENC, CRF équivalent pour le repli libx264).
# Plus la valeur est basse, meilleure est la qualité (et plus gros le fichier). Calibré sur une sortie Wan
# 832x480 : CQ 23 ≈ 44,6 dB PSNR (≈ x264 CRF 18, visuellement sans perte), CQ 27 ≈ 43,9 dB.
VIDEO_QUALITY = {
    "high": ("Haute (CQ 19)", 19, 16),
    "balanced": ("Équilibrée (CQ 23)", 23, 18),
    "compact": ("Compacte (CQ 27)", 27, 22),
}


def encode_video(frames, path, fps, quality="balanced", log=print):
    """Encode les frames PIL en MP4 H.264 : NVENC (GPU) en priorité, libx264 (CPU) en repli.

    Réglages NVENC orientés rapport qualité/taille : preset p7 + tune hq, débit variable à qualité
    constante (CQ), double passe pleine résolution, AQ spatiale et temporelle, B-frames en référence,
    lookahead ; couleurs BT.709, yuv420p (lisible partout), moov en tête (lecture web immédiate).
    """
    import subprocess

    import imageio_ffmpeg
    import numpy as np

    _, cq, crf = VIDEO_QUALITY.get(quality, VIDEO_QUALITY["balanced"])
    width, height = frames[0].size
    raw = np.stack([np.asarray(f.convert("RGB")) for f in frames]).tobytes()
    common_in = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    common_out = [
        # RGB -> YUV 4:2:0 BT.709 ; setparams inscrit aussi primaires et courbe de transfert dans le flux.
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
               "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-profile:v", "high", "-movflags", "+faststart", "-an",
    ]
    encoders = [
        ("NVENC", ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(cq),
                   "-b:v", "0", "-multipass", "fullres", "-spatial-aq", "1", "-temporal-aq", "1",
                   "-aq-strength", "8", "-bf", "3", "-b_ref_mode", "middle", "-rc-lookahead", "32",
                   "-g", str(fps * 4)]),
        ("libx264", ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-g", str(fps * 4)]),
    ]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # pas de console sous pythonw
    errors = []
    for name, codec in encoders:
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               *common_in, *codec, *common_out, str(path)]
        proc = subprocess.run(cmd, input=raw, capture_output=True, creationflags=flags)
        if proc.returncode == 0:
            size = Path(path).stat().st_size / 1e6
            log(f"Encodage H.264 {name}, {VIDEO_QUALITY.get(quality, VIDEO_QUALITY['balanced'])[0]} : "
                f"{size:.2f} Mo")
            return name
        errors.append(f"{name} : {proc.stderr.decode(errors='replace').strip()[-300:]}")
        log(f"Encodeur {name} indisponible, essai suivant…")
    raise RuntimeError("Échec de l'encodage vidéo :\n" + "\n".join(errors))


# Fichiers locaux requis en plus du checkpoint AIO (issus de Wan-AI/Wan2.1-I2V-14B-480P-Diffusers).
REQUIRED_BASE_FILES = [
    "text_encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "vae/config.json",
]
CLIP_FILES = [  # seulement pour les modèles I2V classiques
    "image_encoder/config.json",
    "image_encoder/model.safetensors",
    "image_processor/preprocessor_config.json",
]


def check_models(checkpoint, base_dir):
    """(type de modèle ou None, liste des problèmes : fichiers manquants, format non pris en charge)."""
    if not checkpoint or not Path(checkpoint).is_file():
        return None, [f"checkpoint AIO : {checkpoint or '(aucun)'}"]
    try:
        kind = wan_aio.checkpoint_kind(checkpoint)
    except Exception as e:
        return None, [f"checkpoint AIO : {e}"]
    files = REQUIRED_BASE_FILES + (CLIP_FILES if kind == "i2v" else [])
    return kind, [str(Path(base_dir) / f) for f in files if not (Path(base_dir) / f).is_file()]


def find_checkpoint():
    candidates = sorted(p for p in MODELS_DIR.glob("*.safetensors"))
    if not candidates:
        raise FileNotFoundError(f"Aucun fichier .safetensors dans {MODELS_DIR}. Déposez-y le checkpoint AIO.")
    return str(candidates[0])


def fit_size(image_w, image_h, area, multiple=16):
    """Taille (w, h) multiple de 16, de surface ~`area`, au format de l'image."""
    scale = (area / (image_w * image_h)) ** 0.5
    w = max(multiple, round(image_w * scale / multiple) * multiple)
    h = max(multiple, round(image_h * scale / multiple) * multiple)
    return w, h


def prepare_image(path, width, height, area):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if not width or not height:
        width, height = fit_size(*image.size, area)
    width, height = width // 16 * 16, height // 16 * 16
    # Redimensionne + recadre au centre, comme le nœud WanImageToVideo de ComfyUI.
    resized = ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    return image, resized


# Cache entre deux générations (petits tenseurs gardés en RAM) : prompts encodés et image de départ encodée.
# Relancer avec le même prompt ou la même image (autre seed, autre force VACE…) évite ces étapes.
_CACHE = {"prompts": {}, "conditions": {}}


def _remember(kind, key, value, limit):
    entries = _CACHE[kind]
    entries.pop(key, None)
    entries[key] = value
    while len(entries) > limit:
        entries.pop(next(iter(entries)))


class WanSession:
    """Modèles Wan gardés en mémoire d'une génération à l'autre, pour les séquences (onglet ⑦) : sans elle,
    chaque plan relit et reconstruit l'encodeur de texte, le VAE et le transformer.

    Entre deux générations, tout est rangé dans la RAM (le GPU est entièrement libre : Ollama ou Chroma peuvent
    passer entre deux plans) ; les gros poids fp8 restent adossés au fichier. Coût : quelques Gio de RAM
    (embedding du texte, couches déquantifiées, VAE). Une session ne sert que pour un même checkpoint et un même
    dossier de base ; clear() rend tout (fin de séquence, erreur, annulation)."""

    def __init__(self):
        self.key = None
        self.aio = None
        self.text = None          # (tokenizer, modèle, embedding)
        self.vae = None
        self.transformer = None
        self.uses = 0             # générations servies (la 1re charge, les suivantes réutilisent)

    def bind(self, key):
        if self.key != key:
            self.clear()
            self.key = key

    def clear(self):
        if self.transformer is not None:
            streamer = getattr(self.transformer, "_streamer", None)
            if streamer is not None:
                streamer.release()
        self.key = self.aio = self.text = self.vae = self.transformer = None
        self.uses = 0
        wan_aio.free_memory()

    @property
    def loaded(self):
        return self.transformer is not None


# Étapes du pipeline, dans l'ordre (clé, libellé affiché).
STAGES = [
    ("text", "Texte"),
    ("image", "Image"),
    ("load", "Modèle"),
    ("sample", "Sampling"),
    ("decode", "Décodage"),
    ("save", "Export"),
]


def generate(s: Settings, log=print, progress=None, status=None, cancel=None, session=None):
    """Génère la vidéo. Renvoie (liste de frames PIL, chemin du .mp4).

    `session` : WanSession optionnelle (séquences de ⑦) ; les modèles y sont gardés en mémoire pour la
    génération suivante au lieu d'être libérés. Sans session : tout est libéré à la fin (onglet ⑤).

    `cancel` : threading.Event optionnel ; s'il est déclenché, la génération s'arrête au prochain bloc du
    transformer (ou à la prochaine étape) en levant wan_aio.Cancelled.

    Callbacks (tous optionnels) :
      log(texte)                 messages du journal
      progress(fraction, texte)  avancement global
      status(**événement)        suivi détaillé, `type` parmi :
        job         width, height, frames, seed, steps, model, kind
        stage       stage (clé de STAGES), state ("active" | "done"), duration (si done)
        step_start  step, steps, sigma
        block       done, total          (blocs du transformer calculés dans le step en cours)
        step_end    step, steps, duration
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : un GPU NVIDIA est nécessaire.")
    if (s.num_frames - 1) % 4:
        raise ValueError("Le nombre de frames doit être de la forme 4k+1 (ex. 33, 49, 81).")
    s = prompt_parts.guard(s, log)   # bloc négatif glissé dans le prompt : retiré, mis dans le négatif
    device = "cuda"
    progress = progress or (lambda frac, text: None)
    status = status or (lambda **event: None)
    stage_started = {}

    def stage(key, state):
        if state == "active":
            wan_aio.raise_if_cancelled(cancel)
            stage_started[key] = time.time()
            status(type="stage", stage=key, state=state)
        else:
            status(type="stage", stage=key, state=state, duration=time.time() - stage_started[key])
    checkpoint = s.checkpoint or find_checkpoint()
    base_dir = Path(s.base_dir) if s.base_dir else BASE_DIR
    kind, missing = check_models(checkpoint, base_dir)
    if missing:
        raise FileNotFoundError("Modèle indisponible :\n  " + "\n  ".join(missing))
    seed = s.seed if s.seed is not None else random.randrange(2**32)
    t0 = time.time()

    original, image = prepare_image(s.image, s.width, s.height, s.area)
    log(f"Image {original.size[0]}x{original.size[1]} -> vidéo {image.size[0]}x{image.size[1]}, "
        f"{s.num_frames} frames, seed {seed}")

    if session is not None:
        session.bind((str(Path(checkpoint).resolve()), str(Path(base_dir).resolve()), kind))
        if session.aio is None:
            session.aio = wan_aio.AIOCheckpoint(checkpoint)
        aio = session.aio
        if session.uses:
            log("Modèles Wan gardés en mémoire depuis le plan précédent : pas de rechargement")
    else:
        aio = wan_aio.AIOCheckpoint(checkpoint)
    log(f"Modèle : {Path(checkpoint).name} — {wan_aio.KIND_LABELS[kind]}")
    # Lecture anticipée du transformer, en arrière-plan pendant l'encodage de l'image et le chargement : sans
    # elle, si Windows a sorti le fichier de son cache, le premier step attend que chaque poids soit lu à la
    # demande. Lancée seulement après l'étape texte : l'encodeur de texte est dans le même fichier, et deux
    # lectures simultanées sur le même disque se ralentissent (x2,5 mesuré sur un disque USB).
    warm_stop = threading.Event()

    def warm():
        t = time.time()
        n = aio.warm(wan_aio.TRANSFORMER_PREFIX, stop=lambda: warm_stop.is_set() or bool(cancel and cancel.is_set()))
        log(f"Lecture anticipée du transformer : {n / 2**30:.1f} Gio en {time.time() - t:.1f} s")
    status(type="job", width=image.size[0], height=image.size[1], frames=s.num_frames, seed=seed,
           steps=s.steps, model=Path(checkpoint).name, kind=kind)

    stage("text", "active")
    progress(0.02, "Encodage du texte")
    cfg = s.guidance_scale != 1.0
    prompt_key = (str(checkpoint), s.prompt, s.negative_prompt if cfg else None)
    cached = _CACHE["prompts"].get(prompt_key)
    if cached:
        log("Texte : prompt déjà encodé (cache)")
        prompt_embeds, negative_embeds = (t.to(device) if t is not None else None for t in cached)
    else:
        if session is not None and session.text is not None:
            log("Encodeur de texte UMT5 (fp8, gardé en mémoire)…")
            tokenizer, te, embedding = session.text
            te.encoder.to(device)
        else:
            log("Encodeur de texte UMT5 (fp8)…")
            tokenizer, te, embedding = wan_aio.load_text_encoder(aio, base_dir, device)
        prompt_embeds = wan_aio.encode_prompt(tokenizer, te, embedding, s.prompt, device)
        negative_embeds = None
        if cfg:
            negative_embeds = wan_aio.encode_prompt(tokenizer, te, embedding, s.negative_prompt, device)
        if session is not None:   # rangé dans la RAM pour le plan suivant
            te.encoder.to("cpu")
            session.text = (tokenizer, te, embedding)
        del tokenizer, te, embedding
        wan_aio.free_memory()
        _remember("prompts", prompt_key, (prompt_embeds.cpu(), negative_embeds.cpu() if cfg else None), limit=8)
    stage("text", "done")
    threading.Thread(target=warm, daemon=True).start()

    stage("image", "active")
    progress(0.08, "Encodage de l'image")
    vae_dtype = torch.float32 if s.vae_fp32 else torch.bfloat16
    if session is not None and session.vae is not None and next(session.vae.parameters()).dtype == vae_dtype:
        vae = session.vae
    else:
        vae = wan_aio.load_vae(aio, base_dir, vae_dtype)
        if session is not None:
            session.vae = vae
    image_file = Path(s.image).resolve()
    condition_key = (str(checkpoint), kind, str(image_file), image_file.stat().st_mtime, image_file.stat().st_size,
                     image.size, s.num_frames, s.vae_fp32)
    cached = _CACHE["conditions"].get(condition_key)
    if cached:
        log("Image : déjà encodée pour ces réglages (cache)")
        model_inputs = {k: v.to(device) for k, v in cached.items()}
    else:
        vae.to(device)
        tiled = wan_aio.configure_vae_tiling(vae, *image.size)
        if kind == "i2v":
            log(f"CLIP vision + VAE : encodage de l'image{' (par tuiles)' if tiled else ''}…")
            image_embeds = wan_aio.encode_image_clip(original, base_dir, device)
            concat = wan_aio.encode_condition(vae, image, s.num_frames, device)
            model_inputs = dict(concat=concat, encoder_hidden_states_image=image_embeds)
        else:
            log(f"VAE : contexte VACE (1re frame imposée){' par tuiles' if tiled else ''}…")
            context = wan_aio.encode_vace_condition(vae, image, s.num_frames, device)
            model_inputs = dict(control_hidden_states=context.to(wan_aio.COMPUTE_DTYPE))
        vae.to("cpu")
        _remember("conditions", condition_key, {k: v.cpu() for k, v in model_inputs.items()}, limit=2)
    if kind == "vace":
        log(f"Force VACE : {s.vace_strength}")
    latent_shape = (1, 16, (s.num_frames - 1) // 4 + 1, image.size[1] // 8, image.size[0] // 8)
    wan_aio.free_memory()
    stage("image", "done")

    stage("load", "active")
    progress(0.12, "Chargement du transformer")
    num_tokens = latent_shape[2] * (latent_shape[3] // 2) * (latent_shape[4] // 2)
    reserve = wan_aio.activation_reserve_gib(num_tokens)
    if session is not None and session.transformer is not None:
        log("Transformer 14B gardé en mémoire : remis sur le GPU…")
        transformer = session.transformer
        transformer.to(device)
        wan_aio.attach_streamer(transformer, device, reserve)
    else:
        log("Chargement du transformer 14B (fp8, lu directement dans le fichier)…")
        transformer = wan_aio.load_transformer(aio, base_dir, device, kind, vram_reserve_gib=reserve)
        if session is not None:
            session.transformer = transformer
    streamer = transformer._streamer
    log("Opérations fusionnées : " + ("compilées (Triton)" if transformer._fast_ops_compiled
                                      else "non compilées (Triton indisponible)"))
    log(f"Poids : {streamer.resident_count}/{len(streamer.blocks)} blocs résidents sur le GPU "
        f"({streamer.resident_bytes / 2**30:.1f} Gio), les autres préchargés pendant le calcul")
    if s.sage_attention:
        sage = wan_aio.enable_sage_attention(transformer)
        log("Attention : SageAttention (INT8)" if sage else "Attention : PyTorch standard (SageAttention indisponible)")
    else:
        log("Attention : PyTorch standard")
    fp8 = wan_aio.set_fp8_matmul(transformer, s.fp8_matmul, device)
    if fp8:
        log("Linear des blocs : FP8 natif (tensor cores, échelle " + ("par ligne)" if fp8 == "rowwise" else
                                                                     "par tenseur)"))
    elif s.fp8_matmul:
        log("Linear des blocs : bf16 (FP8 natif indisponible sur cette carte ou ce PyTorch)")
    else:
        log("Linear des blocs : bf16 (FP8 natif désactivé)")
    if kind == "vace":
        n = len(transformer.config.vace_layers)
        model_inputs["control_hidden_states_scale"] = torch.full((n,), float(s.vace_strength), device=device)

    stage("load", "done")

    stage("sample", "active")
    sampler = samplers.canonical(s.sampler)
    sigmas = samplers.sigmas_for(sampler, s.scheduler, s.steps, s.shift)
    log(f"Sampling {sampler} / {s.scheduler}, {s.steps} steps, CFG {s.guidance_scale}, shift {s.shift}")

    # Avancement à l'intérieur d'un step : un hook compte chaque bloc calculé (blocs VACE compris,
    # et deux passages par step quand le CFG est actif).
    blocks = list(transformer.blocks) + list(getattr(transformer, "vace_blocks", []))
    per_step = len(blocks) * (2 if s.guidance_scale != 1.0 else 1) * samplers.MODEL_CALLS.get(sampler, 1)
    counter = {"done": 0, "step_t0": 0.0}

    def on_block(*_):
        wan_aio.raise_if_cancelled(cancel)
        counter["done"] += 1
        status(type="block", done=min(counter["done"], per_step), total=per_step)

    hooks = [b.register_forward_hook(on_block) for b in blocks]

    def on_step_start(i, n, sigma):
        wan_aio.raise_if_cancelled(cancel)
        counter["done"], counter["step_t0"] = 0, time.time()
        status(type="step_start", step=i, steps=n, sigma=sigma)
        status(type="block", done=0, total=per_step)

    def on_step(i, n):
        duration = time.time() - counter["step_t0"]
        status(type="step_end", step=i, steps=n, duration=duration)
        progress(0.2 + 0.7 * i / n, f"Sampling : {i}/{n} steps terminés")
        log(f"  step {i}/{n} en {duration:.1f} s ({time.time() - t0:.0f} s au total)")

    progress(0.2, "Sampling")
    try:
        latents = wan_aio.sample(
            transformer,
            latent_shape,
            prompt_embeds,
            sigmas,
            sampler=sampler,
            guidance_scale=s.guidance_scale,
            negative_embeds=negative_embeds,
            generator=torch.Generator("cpu").manual_seed(seed),
            seed=seed,
            shift=s.shift,
            callback=on_step,
            on_step_start=on_step_start,
            **model_inputs,
        )
    finally:
        warm_stop.set()
        for h in hooks:
            h.remove()
        if session is not None:   # gardé pour le plan suivant, mais plus rien sur le GPU (place au décodage)
            streamer.release()
            transformer.to("cpu")
        else:
            streamer.close()
    if streamer.misses:
        log(f"Préchargement : {streamer.misses} blocs chargés sans anticipation (ordre des blocs imprévu)")
    del transformer, model_inputs, blocks, streamer
    wan_aio.free_memory()
    stage("sample", "done")

    stage("decode", "active")
    progress(0.92, "Décodage VAE")
    vae.to(device)
    tiled = wan_aio.configure_vae_tiling(vae, image.size[0], image.size[1])
    log(f"Décodage VAE{' (par tuiles, VRAM insuffisante pour le décodage direct)' if tiled else ''}…")
    frames = wan_aio.decode_latents(vae, latents, device)
    if session is not None:
        vae.to("cpu")
        session.uses += 1
    del vae
    wan_aio.free_memory()
    stage("decode", "done")

    stage("save", "active")
    progress(0.98, "Encodage H.264 (NVENC)")
    output_dir = Path(s.output_dir) if s.output_dir else OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = s.output or str(output_dir / f"{Path(s.image).stem}_{time.strftime('%Y%m%d-%H%M%S')}_{seed}.mp4")
    encode_video(frames, output, s.fps, s.video_quality, log=log)
    stage("save", "done")
    progress(1.0, "Terminé")
    log(f"Vidéo enregistrée : {output} ({time.time() - t0:.0f} s)")
    return frames, output


def main():
    p = argparse.ArgumentParser(description="Image -> vidéo avec Wan 2.2 Rapid AIO (sans ComfyUI)")
    p.add_argument("image")
    p.add_argument("-p", "--prompt", default="")
    p.add_argument("-n", "--negative-prompt", default="")
    p.add_argument("--checkpoint", help="fichier .safetensors AIO (défaut : le premier de models/)")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--area", type=int, default=832 * 480, help="surface cible si width/height absents")
    p.add_argument("--frames", type=int, default=81, dest="num_frames")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--cfg", type=float, default=1.0, dest="guidance_scale")
    p.add_argument("--shift", type=float, default=8.0)
    p.add_argument("--sampler", choices=samplers.SAMPLERS + list(samplers.ALIASES), default="euler_ancestral")
    p.add_argument("--scheduler", choices=samplers.SCHEDULERS, default="beta")
    p.add_argument("--vace-strength", type=float, default=1.0, help="modèles MEGA : force VACE")
    p.add_argument("--seed", type=int)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("-o", "--output")
    p.add_argument("--output-dir")
    p.add_argument("--base-dir", help="configs + tokenizer + CLIP vision (défaut : models/wan21-i2v-base)")
    p.add_argument("--vae-fp32", action="store_true")
    p.add_argument("--no-sage", action="store_false", dest="sage_attention", help="désactive SageAttention")
    p.add_argument("--quality", choices=list(VIDEO_QUALITY), default="balanced", dest="video_quality",
                   help="qualité H.264 : high (CQ 19), balanced (CQ 23), compact (CQ 27)")
    generate(Settings(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
