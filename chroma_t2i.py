"""Texte -> image avec Chroma (Chroma1-HD / Chroma1-HD-Flash, GGUF ou safetensors) sans ComfyUI.

Fichiers utilisés (ceux de ComfyUI conviennent tels quels) :
  - transformer : Chroma1-HD*.gguf (models/unet) ou Chroma1-HD.safetensors (models/diffusion_models)
  - encodeur de texte : t5xxl_fp8_e4m3fn_scaled.safetensors ou t5xxl_fp16.safetensors
  - VAE : ae.safetensors (VAE Flux)
  - configs + tokenizer : models/chroma-base (copie locale de lodestones/Chroma1-HD, quelques Mo)

Vitesse avec 8 Go de VRAM (le transformer ne tient pas entier sur le GPU) :
  - les modèles restent chargés entre deux générations (cache), les prompts déjà encodés sont réutilisés ;
  - la VRAM libre sert à garder des blocs du transformer en permanence sur le GPU ;
  - les autres blocs restent en RAM (mmap ou GGUF) et sont transférés au moment de leur calcul ;
  - avec CFG, prompt et négatif passent en un seul batch : les poids ne transitent qu'une fois par step.
Sampling identique au workflow ComfyUI officiel : euler, scheduler beta (0.45/0.45), shift 1, CFG réel.
"""

import os

# Génération 100 % locale : aucune requête vers Hugging Face.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import functools
import json
import random
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKL,
    ChromaPipeline,
    ChromaTransformer2DModel,
    FlowMatchEulerDiscreteScheduler,
    GGUFQuantizationConfig,
)
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_flux import FluxAttnProcessor, apply_rotary_emb
from diffusers.models.transformers.transformer_flux import _get_qkv_projections as _get_flux_qkv_projections
from PIL import Image, ImageFilter, ImageOps, PngImagePlugin
from transformers import T5Config, T5EncoderModel, T5TokenizerFast

import samplers
import prompt_parts
import wan_aio

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
CHROMA_BASE = ROOT / "models" / "chroma-base"
IMAGES_DIR = ROOT / "outputs" / "images"
DTYPE = torch.bfloat16
BLOCK_LISTS = ("transformer_blocks", "single_transformer_blocks")
# VRAM gardée libre pour les calculs (activations en batch 2, décodage VAE) ; le reste accueille des blocs.
VRAM_RESERVE_GIB = 3.5

STAGES_T2I = [
    ("text", "Texte"),
    ("load", "Modèle"),
    ("sample", "Sampling"),
    ("decode", "Décodage"),
    ("save", "Export"),
]

# Prompt négatif proposé par l'auteur de Chroma (utile seulement si CFG > 1).
DEFAULT_NEGATIVE = ("low quality, ugly, unfinished, out of focus, deformed, disfigure, blurry, smudged, "
                    "restricted palette, flat colors")

# Négatif générique : défauts de corps qu'on veut éviter sur toutes les images. Saisi à part dans ② et ④, il est
# ajouté à la suite du négatif propre à l'image au moment de générer (termes déjà présents non répétés).
DEFAULT_GENERIC_NEGATIVE = ("bad anatomy, deformed body, disproportionate body, malformed limbs, extra limbs, "
                            "missing limbs, extra arms, fused arms, deformed elbows, extra legs, deformed hands, "
                            "bad hands, extra fingers, missing fingers, fused fingers, deformed feet, deformed face, "
                            "asymmetrical eyes, disfigured, mutated")


def negative_terms(text):
    """Termes d'un prompt négatif (séparés par des virgules ou des retours à la ligne), espaces nettoyés."""
    return [" ".join(t.split()) for t in re.split(r"[,\n]", text or "") if t.strip(" \t\r.;")]


def _term_key(term):
    return " ".join(term.lower().strip(" \t\r.;").split())


def merge_negatives(specific, generic):
    """Négatif envoyé au modèle : celui de l'image tel quel, puis les termes du générique qu'il n'a pas déjà.
    Sans terme nouveau, le négatif de l'image est rendu inchangé (même image à seed égal)."""
    specific = (specific or "").strip()
    seen = {_term_key(t) for t in negative_terms(specific)}
    extra = []
    for term in negative_terms(generic):
        key = _term_key(term)
        if key and key not in seen:
            seen.add(key)
            extra.append(term)
    if not extra:
        return specific
    if not specific:
        return ", ".join(extra)
    return specific.rstrip(" ,") + ", " + ", ".join(extra)


def strip_generic_terms(text, generic):
    """Retire d'un négatif (proposé par Prompt IA, la correction, lu dans un PNG…) les termes du générique, qui
    sont déjà ajoutés à la génération. Rendu inchangé si aucun terme n'est retiré."""
    keys = {_term_key(t) for t in negative_terms(generic)}
    if not keys or not text:
        return text
    terms = negative_terms(text)
    kept = [t for t in terms if _term_key(t) not in keys]
    return text if len(kept) == len(terms) else ", ".join(kept)

# Préréglage « Rendu naturel » : négatif qui repousse la sursaturation au lieu des couleurs ternes,
# CFG un peu plus bas et APG (anti-saturation).
NATURAL_NEGATIVE = ("low quality, ugly, unfinished, out of focus, deformed, disfigure, blurry, smudged, "
                    "oversaturated, overexposed, harsh contrast, HDR, overprocessed, cartoonish")
NATURAL_PRESET = dict(guidance_scale=3.0, negative_prompt=NATURAL_NEGATIVE, apg=True)

REQUIRED_BASE_FILES = [
    "transformer/config.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/spiece.model",
    "vae/config.json",
]


@dataclass
class T2ISettings:
    prompt: str
    transformer: str
    text_encoder: str
    vae: str
    negative_prompt: str = ""
    base_dir: str | None = None
    width: int = 1024
    height: int = 1024
    steps: int = 12
    guidance_scale: float = 1.0
    shift: float = 1.0
    sampler: str = "euler"  # noms ComfyUI, voir samplers.SAMPLERS (euler = workflow officiel)
    scheduler: str = "beta"  # voir samplers.SCHEDULERS (beta 0.45/0.45 = workflow officiel)
    seed: int | None = None
    output_dir: str | None = None
    sage_attention: bool = True  # SageAttention si le paquet est installé (repli automatique sinon)
    fp8_matmul: bool = True      # Linear des blocs calculées en FP8 natif (RTX 40 et +), repli bf16 automatique
    # Anti-saturation : Adaptive Projected Guidance (Sadat et al., 2024) au lieu du CFG classique.
    apg: bool = False
    apg_eta: float = 0.0        # part gardée de la guidance parallèle à l'image (1 = CFG classique)
    apg_momentum: float = -0.5  # moyenne glissante de la guidance entre steps (négative = amortit)
    apg_threshold: float = 0.0  # borne de la guidance (écart-type par élément), 0 = désactivée
    # Image → image : image de départ (recadrée à width × height) et force de transformation = part de bruit au
    # départ (1 = ignore l'image, 0,3 = la retouche à peine). `colorize` : dessin noir et blanc colorisé d'abord.
    init_image: str | None = None
    denoise: float = 1.0
    colorize: bool = False
    # Retouche par zone : masque en niveaux de gris (blanc = zone redessinée), même taille que l'image de départ.
    # Hors du masque, l'image de départ est conservée telle quelle ; `feather` = fondu des bords en pixels.
    mask: str | None = None
    feather: int = 16
    # Force variable par pixel (« differential diffusion ») : carte en niveaux de gris, valeur = force du pixel
    # (255 = 1,0), dans la zone du masque. `denoise` est alors la force la plus haute de la carte. Sert au collage
    # d'une portion d'une autre photo : cœur de la partie collée peu redessiné, bords et ombres raccordés.
    strength_map: str | None = None
    preview: bool = False  # aperçu de l'image à chaque step (événement status type="preview")
    preview_full: bool = False  # aperçu net : décodage VAE complet de chaque step (au lieu de l'aperçu approché)
    # Carte d'influence des mots : part de l'attention que chaque zone de l'image porte à chaque token du prompt,
    # mesurée dans les blocs doubles à chaque step (événement status type="influence" à la fin).
    influence: bool = False
    # Image partageable : le PNG ne contient ni le prompt, ni le prompt négatif, ni le nom de l'image de départ
    # (le seed et les réglages techniques restent, pour « Reprendre le seed »).
    private: bool = False


PRIVATE_FIELDS = ("prompt", "negative_prompt", "init_image")


def png_info(fields, private=False):
    """Métadonnées texte du PNG (comme ComfyUI). `private` : sans les champs de PRIVATE_FIELDS."""
    meta = PngImagePlugin.PngInfo()
    for key, value in fields:
        if not (private and key in PRIVATE_FIELDS):
            meta.add_text(key, str(value))
    return meta


def recommended(transformer_path):
    """Réglages par défaut selon le modèle : Flash = peu de steps sans CFG ; HD = workflow officiel."""
    if "flash" in Path(transformer_path or "").name.lower():
        return dict(steps=12, guidance_scale=1.0)
    return dict(steps=26, guidance_scale=3.8)


@functools.lru_cache(maxsize=32)
def _tensor_names(path, _mtime, _size):
    """Noms des tenseurs d'un .safetensors (en-tête seul) ou d'un .gguf (index seul) : rien n'est chargé."""
    if path.lower().endswith(".gguf"):
        import gguf
        return tuple(t.name for t in gguf.GGUFReader(path).tensors)
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 100 * 2**20:
            raise ValueError("en-tête invalide")
        return tuple(k for k in json.loads(f.read(size)) if k != "__metadata__")


def transformer_family(path):
    """Famille du modèle d'après ses tenseurs : "Chroma", ou le nom de l'autre famille reconnue (le chargement
    planterait sur une erreur incompréhensible), ou None si le fichier est illisible."""
    try:
        st = Path(path).stat()
        names = _tensor_names(str(path), st.st_mtime, st.st_size)
    except Exception:
        return None
    text = " ".join(names)
    if "double_blocks." in text:
        return "Chroma" if "distilled_guidance_layer" in text else "Flux (pas Chroma)"
    if "conditioner.embedders" in text:
        return "SDXL"
    if "model.diffusion_model.input_blocks" in text:
        return "Stable Diffusion 1.5"
    if "cross_attn" in text and "blocks.39." in text:
        return "Wan (vidéo)"
    return "inconnu"


def check_t2i_models(s: T2ISettings):
    """Liste des fichiers manquants ou inutilisables (vide si tout est présent)."""
    missing = []
    for label, path in (("transformer Chroma", s.transformer), ("encodeur T5", s.text_encoder), ("VAE", s.vae)):
        if not path or not Path(path).is_file():
            missing.append(f"{label} : {path or '(aucun)'}")
    if s.transformer and Path(s.transformer).is_file():
        family = transformer_family(s.transformer)
        if family not in ("Chroma", None):
            missing.append(f"{Path(s.transformer).name} est un modèle {family}, pas un transformer Chroma : "
                           f"Emaki ne génère des images qu'avec Chroma (Chroma1-HD ou Chroma1-HD-Flash).")
    base = Path(s.base_dir) if s.base_dir else CHROMA_BASE
    missing += [str(base / f) for f in REQUIRED_BASE_FILES if not (base / f).is_file()]
    return missing


# ---------------------------------------------------------------------------
# Cache des modèles entre deux générations
# ---------------------------------------------------------------------------

_cache = {}


def release_cache():
    """Libère les modèles Chroma gardés en mémoire (appelé avant une génération vidéo Wan)."""
    if _cache:
        for slot in list(_cache):
            _drop(slot)
        wan_aio.free_memory()


def _drop(slot):
    entry = _cache.pop(slot, None)
    streamer = getattr(entry[1], "_streamer", None) if isinstance(entry, tuple) else None
    if streamer is not None:
        streamer.close()


def _total_ram():
    """RAM physique totale (octets), Windows ; 32 Gio si indisponible."""
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                  "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                  "ullAvailExtendedVirtual")]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys
    except Exception:
        pass
    return 32 * 2**30


def keep_text_encoder(transformer_path, text_encoder_path):
    """Garder le T5 en RAM entre deux prompts seulement si transformer + T5 tiennent largement en mémoire ;
    sinon sa place sert au cache disque du transformer (bien plus coûteux à relire)."""
    size = os.path.getsize(transformer_path) + os.path.getsize(text_encoder_path)
    return size < 0.6 * _total_ram()


def _cached(key, loader):
    """Renvoie (objet, déjà_en_cache). Un nouveau fichier remplace l'ancien (libéré d'abord)."""
    slot, ident = key
    entry = _cache.get(slot)
    if entry and entry[0] == ident:
        return entry[1], True
    _drop(slot)
    wan_aio.free_memory()
    obj = loader()
    _cache[slot] = (ident, obj)
    return obj, False


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------


def load_t5(path, base_dir):
    """T5-XXL depuis un fichier ComfyUI (fp8 "scaled" ou fp16) ; poids transférés couche par couche.
    Le fichier est lu d'un bloc en RAM (lecture séquentielle rapide), puis libéré après l'encodage."""
    config = T5Config.from_pretrained(f"{base_dir}/text_encoder")
    ckpt = wan_aio.AIOCheckpoint(path, in_memory=True)
    sd = ckpt.load("", mmap=True)
    sd.pop("scaled_fp8", None)
    with init_empty_weights():
        model = T5EncoderModel(config)
    wan_aio._quantize_linears(model, sd, stream_dtypes=(wan_aio.FP8, torch.float16, torch.bfloat16, torch.float32))
    sd = wan_aio._dequantize_rest(sd, lambda k: DTYPE)
    sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
    wan_aio._load_remaining(model, sd, "Encodeur T5")
    model.eval()
    model._checkpoint = ckpt  # garde la projection mémoire ouverte
    return model


def load_transformer(path, base_dir, device):
    gguf = str(path).lower().endswith(".gguf")
    if gguf:
        # GGUF : diffusers garde les poids quantifiés et les déquantifie à la volée.
        model = ChromaTransformer2DModel.from_single_file(
            str(path), config=str(base_dir), subfolder="transformer", torch_dtype=DTYPE,
            quantization_config=GGUFQuantizationConfig(compute_dtype=DTYPE)).eval()
    else:
        # safetensors (format ComfyUI, bf16 ou fp8) : lecture mmap sans copie ; les couches linéaires des blocs
        # sont transférées au moment de leur calcul (comme pour Wan), ~16 Go restent adossés au fichier.
        from diffusers.loaders.single_file_utils import convert_chroma_transformer_checkpoint_to_diffusers

        ckpt = wan_aio.AIOCheckpoint(path)
        sd = convert_chroma_transformer_checkpoint_to_diffusers(ckpt.load("", mmap=True))
        with init_empty_weights():
            model = ChromaTransformer2DModel.from_config(
                ChromaTransformer2DModel.load_config(f"{base_dir}/transformer"))
        wan_aio._quantize_linears(model, sd, prefixes=tuple(f"{n}." for n in BLOCK_LISTS),
                                  stream_dtypes=(wan_aio.FP8, torch.bfloat16, torch.float16, torch.float32))
        sd = wan_aio._dequantize_rest(sd, lambda k: DTYPE)
        wan_aio._load_remaining(model, sd, "Transformer Chroma")
        model.eval()
        model._checkpoint = ckpt  # garde la projection mémoire ouverte
    for child_name, child in model.named_children():
        if child_name not in BLOCK_LISTS:
            child.to(device)
    if not gguf:  # petits paramètres des blocs (normes, biais…) : toujours sur le GPU
        for list_name in BLOCK_LISTS:
            for block in getattr(model, list_name):
                block.to(device)
    # Attention sans le masque flottant défaillant de diffusers (voir KeyMaskedFluxProcessor).
    blocks = [b for name in BLOCK_LISTS for b in getattr(model, name)]
    for block in blocks:
        block.attn.set_processor(KeyMaskedFluxProcessor())
    # Blocs : résidents dans la VRAM libre (moins la réserve de calcul), sinon préchargés pendant le calcul.
    budget = torch.cuda.mem_get_info()[0] - VRAM_RESERVE_GIB * 2**30
    model._streamer = wan_aio.BlockStreamer(blocks, device, budget)
    model._placement = (model._streamer.resident_count, len(blocks), model._streamer.resident_bytes / 2**30)
    return model


def load_vae(path, base_dir, device):
    vae = AutoencoderKL.from_single_file(str(path), config=str(base_dir), subfolder="vae", torch_dtype=DTYPE)
    return vae.to(device).eval()


class KeyMaskedFluxProcessor(FluxAttnProcessor):
    """Attention de Chroma sans le masque flottant de diffusers.

    diffusers construit le masque de texte en 0/1 flottants : PyTorch l'interprète comme un bonus ajouté aux
    scores, si bien que les tokens de remplissage n'étaient en réalité pas masqués. Ici, les tokens de texte
    sont déjà réduits aux tokens utiles (+ 1 de remplissage, comme le modèle officiel / ComfyUI) ; il ne reste
    à exclure que ceux du prompt le plus court quand prompt et négatif sont calculés ensemble (CFG) : pour cet
    échantillon, l'attention ne voit que ses tokens valides comme clés. Sans masque, le backend d'attention
    choisi (SageAttention compris) est utilisé tel quel.
    """

    # Par échantillon : indices des tokens valides (tenseur sur le GPU) ou None si tous valides ;
    # None au lieu de la liste si tout est valide. Calculé une fois avant le sampling (pas de synchronisation).
    key_index = None
    capture = None  # InfluenceCapture pendant une génération avec carte d'influence, sinon None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 image_rotary_emb=None):
        query, key, value, encoder_query, encoder_key, encoder_value = _get_flux_qkv_projections(
            attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))
        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (-1, attn.head_dim)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (-1, attn.head_dim)))
            encoder_value = encoder_value.unflatten(-1, (-1, attn.head_dim))
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        if self.capture is not None and encoder_hidden_states is not None:  # blocs doubles seulement
            self.capture.add(query, key, encoder_hidden_states.shape[1])

        index = self.key_index
        if index is None:
            hidden_states = dispatch_attention_fn(query, key, value, backend=self._attention_backend)
        else:
            outputs = []
            for b, idx in enumerate(index):
                k, v = key[b:b + 1], value[b:b + 1]
                if idx is not None:
                    k, v = k[:, idx], v[:, idx]
                outputs.append(dispatch_attention_fn(query[b:b + 1], k, v, backend=self._attention_backend))
            hidden_states = torch.cat(outputs)
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            hidden_states = attn.to_out[1](attn.to_out[0](hidden_states.contiguous()))
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())
            return hidden_states, encoder_hidden_states
        return hidden_states


class InfluenceCapture:
    """Carte d'influence des mots : pour chaque zone de l'image (token d'image) et chaque token du prompt, part de
    l'attention texte portée à ce token, moyenne des têtes, des blocs doubles et des steps.

    Mesurée sur l'échantillon du prompt (le premier du batch CFG), softmax sur ses seuls tokens de texte valides
    (prompt + fin + remplissage gardé) : on voit à quels mots chaque zone « regarde » quand elle consulte le texte.
    Coût : un produit requête × clé par bloc double, quelques centaines de Mo au plus (têtes traitées par paquets)."""

    HEADS_PER_PASS = 6

    def __init__(self, n_prompt, n_valid, seq, device):
        self.n_prompt, self.n_valid = n_prompt, n_valid
        self.sum = torch.zeros(n_prompt, seq, dtype=torch.float32, device=device)
        self.count = 0

    @torch.no_grad()
    def add(self, query, key, n_txt):
        q = query[0, n_txt:]                      # (zones de l'image, têtes, dim)
        k = key[0, :self.n_valid]                 # (tokens de texte valides, têtes, dim)
        heads, scale = q.shape[1], q.shape[-1] ** -0.5
        acc = torch.zeros_like(self.sum)
        for h in range(0, heads, self.HEADS_PER_PASS):
            scores = torch.einsum("lhd,thd->htl", q[:, h:h + self.HEADS_PER_PASS], k[:, h:h + self.HEADS_PER_PASS])
            probs = (scores.float() * scale).softmax(dim=1)
            acc += probs[:, :self.n_prompt].sum(0)
            del scores, probs
        self.sum += acc / heads
        self.count += 1

    def result(self, grid_h, grid_w):
        """(tokens du prompt, grid_h, grid_w) en float32 sur le CPU."""
        maps = (self.sum / max(self.count, 1)).reshape(self.n_prompt, grid_h, grid_w)
        return maps.cpu().numpy()


class _Pipeline(ChromaPipeline):
    """Les composants sont répartis entre RAM et GPU : on impose le GPU comme périphérique de calcul."""

    @property
    def _execution_device(self):
        return torch.device("cuda")


def apg_velocity(x, sigma, v_pos, v_neg, s, running):
    """Adaptive Projected Guidance (Sadat et al., 2024 ; nœud « APG » de ComfyUI), calculée sur les
    prédictions d'image débruitée x0 = x - sigma * v.

    La guidance (x0 prompt - x0 négatif) est décomposée en une composante parallèle à x0 prompt, qui ne fait
    qu'amplifier contraste et saturation, et une composante orthogonale, qui porte le respect du prompt.
    Résultat : x0 = x0_prompt + (cfg - 1) * (orthogonale + eta * parallèle). Avec eta = 1, sans momentum ni
    borne, c'est exactement le CFG classique. Renvoie (vitesse guidée, état du momentum)."""
    x0_pos, x0_neg = x - sigma * v_pos, x - sigma * v_neg
    guidance = x0_pos - x0_neg
    if s.apg_momentum:
        running = guidance if running is None else s.apg_momentum * running + guidance
        guidance = running
    if s.apg_threshold > 0:
        limit = s.apg_threshold * guidance.numel() ** 0.5  # borne exprimée en écart-type par élément
        guidance = guidance * torch.clamp(limit / guidance.norm(), max=1.0)
    unit = x0_pos / x0_pos.norm()
    parallel = (guidance * unit).sum() * unit
    x0 = x0_pos + (s.guidance_scale - 1) * (guidance - parallel + s.apg_eta * parallel)
    return (x - x0) / sigma, running


# ---------------------------------------------------------------------------
# Génération
# ---------------------------------------------------------------------------


# Aperçu pendant le sampling : conversion linéaire latent (16 canaux, espace du modèle) -> RVB, ajustée sur des
# images encodées par le VAE Flux (corrélation ~0,95 avec les vraies couleurs). Résolution 1/8, quasi gratuite.
PREVIEW_FACTORS = [[-0.0373, 0.0202, 0.0773], [0.0187, 0.0498, 0.0887], [0.0207, -0.0522, -0.0441],
                   [-0.0244, 0.0105, 0.062], [0.0993, 0.0834, 0.0422], [-0.0134, 0.0073, 0.014],
                   [0.1071, 0.1478, 0.1461], [-0.0396, -0.0438, -0.0524], [-0.0674, -0.0095, 0.0991],
                   [0.132, 0.087, -0.037], [-0.0191, 0.0297, 0.0083], [0.096, 0.0653, 0.0438],
                   [0.0347, 0.0202, 0.0248], [-0.046, 0.0097, -0.0777], [-0.0111, -0.0531, -0.0217],
                   [-0.0745, -0.0397, -0.0194]]
PREVIEW_BIAS = [0.0982, 0.0681, 0.028]


@torch.no_grad()
def decode_latents(pipe, vae, x, width, height):
    """Latent empaqueté -> image PIL nette (décodage VAE complet, celui de la fin de génération)."""
    vae.enable_tiling() if width * height > 1536 * 1024 else vae.disable_tiling()
    lat = pipe._unpack_latents(x.to(DTYPE), height, width, pipe.vae_scale_factor)
    lat = lat / vae.config.scaling_factor + vae.config.shift_factor
    decoded = vae.decode(lat.to(vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


@torch.no_grad()
def decode_preview(pipe, vae, x, width, height):
    """Aperçu net d'un step : vrai décodage VAE, en demi-taille au-delà de ~800 000 pixels. Pendant le sampling,
    une partie du transformer occupe la VRAM : en pleine taille (1024²) le VAE manque de place et un décodage
    prend 6 à 8 s, contre 0,1 s en demi-taille (mesuré, RTX 4070 8 Go). L'aperçu reste plus grand que l'écran."""
    if width * height <= 800_000:
        return decode_latents(pipe, vae, x, width, height)
    vae.disable_tiling()
    lat = pipe._unpack_latents(x.to(DTYPE), height, width, pipe.vae_scale_factor).float()
    lat = torch.nn.functional.interpolate(lat, scale_factor=0.5, mode="bilinear", antialias=True)
    lat = lat / vae.config.scaling_factor + vae.config.shift_factor
    decoded = vae.decode(lat.to(vae.dtype), return_dict=False)[0]
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0]


@torch.no_grad()
def latent_preview(pipe, x, width, height):
    """Image approchée (PIL, 1/8 de la taille) d'un latent empaqueté : la prédiction de l'image finale."""
    lat = pipe._unpack_latents(x.float(), height, width, pipe.vae_scale_factor)[0]  # (16, h, w)
    factors = torch.tensor(PREVIEW_FACTORS, device=lat.device)
    rgb = torch.einsum("chw,cr->hwr", lat, factors) + torch.tensor(PREVIEW_BIAS, device=lat.device)
    rgb = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
    return Image.fromarray(rgb)


def fit_init_size(path, long_side=1024):
    """Taille de sortie (largeur, hauteur) multiple de 16 au format de l'image de départ, côté long `long_side`."""
    with Image.open(path) as im:
        w, h = ImageOps.exif_transpose(im).size
    scale = long_side / max(w, h)
    return max(256, round(w * scale / 16) * 16), max(256, round(h * scale / 16) * 16)


def colorize_drawing(image):
    """Dessin noir et blanc -> image aux teintes de peau et de fond chaudes (ombres brun foncé, tons moyens
    carnés, blancs crème). Donne au modèle des couleurs de départ : sans elles, le gris retient l'image dans le
    dessin et il faut beaucoup de bruit (donc perdre la ressemblance) pour obtenir une photo."""
    gray = ImageOps.grayscale(image)
    return ImageOps.colorize(gray, black=(38, 28, 24), mid=(176, 128, 100), white=(236, 226, 214))


def is_grayscale(image, tolerance=12):
    """Vrai si l'image n'a quasiment pas de couleur (dessin au crayon, à l'encre, noir et blanc)."""
    small = image.convert("RGB").resize((96, 96))
    return all(max(px) - min(px) <= tolerance for px in small.getdata())


@torch.no_grad()
def encode_init_image(pipe, vae, path, width, height, device, colorize=False):
    """Image de départ -> latents « empaquetés » du transformer (même format que pipe.prepare_latents)."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image = ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)  # recadrage centré si autre format
    if colorize:
        image = colorize_drawing(image)
    pixels = pipe.image_processor.preprocess(image, height=height, width=width).to(device, vae.dtype)
    if width * height > 1536 * 1024:
        vae.enable_tiling()
    else:
        vae.disable_tiling()
    lat = vae.encode(pixels).latent_dist.mode()
    lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
    return pipe._pack_latents(lat.to(DTYPE), 1, lat.shape[1], lat.shape[2], lat.shape[3])


def load_mask(path, width, height, feather):
    """Masque de la retouche par zone, recadré comme l'image de départ, bords adoucis : PIL « L » (0 à 255)."""
    mask = ImageOps.exif_transpose(Image.open(path)).convert("L")
    mask = ImageOps.fit(mask, (width, height), Image.Resampling.BILINEAR)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather / 2))
    return mask


FREE_RAMP = 0.04   # force variable : un pixel passe de « image d'origine » à « libre » sur cet écart de sigma


def load_strength(path, width, height):
    """Carte de force (force variable), recadrée comme l'image de départ, sans fondu : PIL « L »."""
    strength = ImageOps.exif_transpose(Image.open(path)).convert("L")
    return ImageOps.fit(strength, (width, height), Image.Resampling.BILINEAR)


def free_mask(strength, sigma, ramp=FREE_RAMP):
    """Force variable : part « libre » de chaque pixel à ce sigma. Un pixel de force f reste l'image d'origine
    bruitée tant que sigma > f + ramp, puis il est redessiné comme en image → image de force f (même point de
    départ : f · bruit + (1 − f) · image). Marche sur un tenseur torch ou un tableau numpy."""
    x = (strength - float(sigma)) / ramp + 1.0
    x = x.clamp(0.0, 1.0) if hasattr(x, "clamp") else x.clip(0.0, 1.0)
    return x * (strength > 0.5 / 255)   # force nulle : jamais redessiné, même aux tout derniers steps


def pack_mask(pipe, mask, width, height, channels, device):
    """Masque -> même forme que les latents empaquetés (1, jetons, canaux × 4), valeurs 0 à 1."""
    small = mask.resize((width // pipe.vae_scale_factor, height // pipe.vae_scale_factor), Image.Resampling.BILINEAR)
    m = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0)[None, None].to(device)
    m = m.expand(1, channels, m.shape[2], m.shape[3])
    return pipe._pack_latents(m, 1, channels, m.shape[2], m.shape[3])


def generate_t2i(s: T2ISettings, log=print, progress=None, status=None, cancel=None):
    """Génère une image. Renvoie (image PIL, chemin du .png). Mêmes callbacks et même `cancel` que
    i2v.generate (annulation au prochain bloc du transformer, exception wan_aio.Cancelled)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : un GPU NVIDIA est nécessaire.")
    missing = check_t2i_models(s)
    if missing:
        raise FileNotFoundError("Modèle indisponible :\n  " + "\n  ".join(missing))
    s = prompt_parts.guard(s, log)   # bloc négatif glissé dans le prompt : retiré, mis dans le négatif
    try:
        return _generate(s, log, progress or (lambda frac, text: None), status or (lambda **event: None), cancel)
    except torch.cuda.OutOfMemoryError:
        release_cache()
        raise RuntimeError("Mémoire GPU insuffisante : réduisez la taille de l'image ou fermez les applications "
                           "qui utilisent la carte graphique, puis relancez.")


def _generate(s, log, progress, status, cancel):
    device = "cuda"
    base_dir = Path(s.base_dir) if s.base_dir else CHROMA_BASE
    width, height = s.width // 16 * 16, s.height // 16 * 16
    seed = s.seed if s.seed is not None else random.randrange(2**32)
    cfg = s.guidance_scale != 1.0
    t0 = time.time()
    started = {}

    def stage(key, state):
        if state == "active":
            wan_aio.raise_if_cancelled(cancel)
            started[key] = time.time()
            status(type="stage", stage=key, state=state)
        else:
            status(type="stage", stage=key, state=state, duration=time.time() - started[key])

    log(f"Chroma : {Path(s.transformer).name} — {width}x{height}, {s.steps} steps, CFG {s.guidance_scale}, "
        f"seed {seed}")
    status(type="job", width=width, height=height, frames=1, seed=seed, steps=s.steps,
           model=Path(s.transformer).name, kind="t2i")

    # 1. Texte (T5 gardé en cache, prompts déjà encodés réutilisés)
    stage("text", "active")
    progress(0.02, "Encodage du texte")
    tokenizer = T5TokenizerFast.from_pretrained(f"{base_dir}/tokenizer")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(f"{base_dir}/scheduler", shift=1.0,
                                                                use_dynamic_shifting=False)
    te_key = (str(s.text_encoder), str(base_dir))
    embeds_key = (te_key, s.prompt, s.negative_prompt if cfg else None)
    cached_embeds = _cache.get("embeds", {}).get(embeds_key)
    if cached_embeds:
        log("Texte : prompt déjà encodé (cache)")
        embeds, text_ids, mask, neg_embeds, neg_mask = cached_embeds
    else:
        # Le T5 n'est gardé en RAM que si la mémoire le permet (voir keep_text_encoder) ; sinon il est relu
        # à chaque nouveau prompt et sa place sert au cache disque du transformer.
        keep = keep_text_encoder(s.transformer, s.text_encoder)
        if keep:
            te, hit = _cached(("te", te_key), lambda: load_t5(s.text_encoder, base_dir))
        else:
            _cache.pop("te", None)
            te, hit = load_t5(s.text_encoder, base_dir), False
        log(f"Encodeur T5 : {Path(s.text_encoder).name}{' (cache)' if hit else ''}…")
        te.to(device)
        pipe = _Pipeline(scheduler=scheduler, vae=None, text_encoder=te, tokenizer=tokenizer, transformer=None)
        with torch.no_grad():
            # Pas de coupure à 512 tokens (comme ComfyUI) : longueur commune au prompt et au négatif, au moins 512.
            length = max([512] + [len(tokenizer(t).input_ids) + 1 for t in (s.prompt, s.negative_prompt if cfg else "")])
            embeds, text_ids, mask, neg_embeds, _, neg_mask = pipe.encode_prompt(
                prompt=s.prompt, negative_prompt=s.negative_prompt if cfg else None,
                device=torch.device(device), do_classifier_free_guidance=cfg, max_sequence_length=length)
        te.to("cpu")  # seuls embedding et normes bougent ; les poids linéaires restent en RAM
        del pipe, te
        wan_aio.free_memory()
        _cache.setdefault("embeds", {})
        if len(_cache["embeds"]) > 16:
            _cache["embeds"].clear()
        _cache["embeds"][embeds_key] = (embeds, text_ids, mask, neg_embeds, neg_mask)
    stage("text", "done")

    # 2. Transformer + VAE (cache)
    stage("load", "active")
    progress(0.1, "Chargement du transformer")
    transformer, hit = _cached(("transformer", (str(s.transformer), str(base_dir))),
                               lambda: load_transformer(s.transformer, base_dir, device))
    resident, total, gib = transformer._placement
    log(f"Transformer : {'déjà chargé (cache)' if hit else 'chargé'} — {resident}/{total} blocs résidents "
        f"sur le GPU ({gib:.1f} Gio), les autres transférés à chaque step")
    # FP8 natif : seulement avec un transformer déjà en fp8. Avec un GGUF (Q8…) ou des poids bf16, la conversion
    # en fp8 à chaque step coûte plus qu'elle ne rapporte (mesuré sur RTX 4070 portable : 1,4 -> 1,9 s par step
    # en 512×512, 4,4 -> 4,8 s en 1024×1024).
    fp8 = wan_aio.set_fp8_matmul(transformer, s.fp8_matmul, device)
    if fp8:
        log("Linear des blocs : FP8 natif (tensor cores, échelle " + ("par ligne)" if fp8 == "rowwise" else
                                                                     "par tenseur)"))
    elif not s.fp8_matmul:
        log("Linear des blocs : bf16 (FP8 natif désactivé)")
    elif not wan_aio.has_fp8_weights(transformer):
        log("Linear des blocs : bf16 (poids non fp8 — GGUF, bf16 : le FP8 natif n'y gagne rien)")
    else:
        log("Linear des blocs : bf16 (FP8 natif indisponible sur cette carte ou ce PyTorch)")
    if s.sage_attention and wan_aio.enable_sage_attention(transformer):
        log("Attention : SageAttention (INT8)")
    else:
        transformer.reset_attention_backend()
        log("Attention : PyTorch standard" + (" (SageAttention indisponible)" if s.sage_attention else ""))
    vae, _ = _cached(("vae", (str(s.vae), str(base_dir))), lambda: load_vae(s.vae, base_dir, device))
    pipe = _Pipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=tokenizer, transformer=transformer)
    stage("load", "done")

    # 3. Sampling : euler sur les sigmas beta, CFG en un seul batch [prompt, négatif]
    stage("sample", "active")
    sampler = samplers.canonical(s.sampler)
    inpaint = bool(s.init_image and s.mask)
    img2img = bool(s.init_image) and (s.denoise < 1.0 or inpaint)
    # Scheduler « beta » : paramètres 0.45 / 0.45 du workflow ComfyUI officiel de Chroma.
    sigmas = samplers.sigmas_for(s.sampler, s.scheduler, s.steps, s.shift, beta_params=(0.45, 0.45), multiplier=1)
    if img2img:
        # Planning complet ramené à [force, 0] : la force est exactement la part de bruit au départ. (La méthode
        # ComfyUI, « garder les derniers steps d'un planning plus long », donne avec le scheduler beta un bruit
        # réel bien plus fort qu'affiché : force 0,85 -> 0,96, le dessin était presque entièrement effacé.)
        sigmas = [float(sig) * float(s.denoise) for sig in sigmas]
    n = len(sigmas) - 1
    blocks = [b for name in BLOCK_LISTS for b in getattr(transformer, name)]
    per_step = len(blocks) * samplers.MODEL_CALLS.get(sampler, 1)
    counter = {"done": 0, "t": 0.0}

    def on_block(*_):
        wan_aio.raise_if_cancelled(cancel)
        counter["done"] += 1
        status(type="block", done=min(counter["done"], per_step), total=per_step)

    hooks = [b.register_forward_hook(on_block) for b in blocks]
    log(f"Sampling {sampler} / {s.scheduler}, shift {s.shift}"
        + (" — CFG en un seul batch (prompt + négatif)" if cfg else "")
        + (f" — anti-saturation APG (eta {s.apg_eta}, momentum {s.apg_momentum})" if cfg and s.apg else ""))
    try:
        with torch.no_grad():
            latents, img_ids = pipe.prepare_latents(1, transformer.config.in_channels // 4, height, width, DTYPE,
                                                    torch.device(device), torch.Generator("cpu").manual_seed(seed))
            seq = latents.shape[1]
            # Le texte est rempli jusqu'à 512 tokens, masqués : on ne garde que les tokens utiles (+ le premier
            # de remplissage, comme le modèle d'origine). Résultat identique, ~10 % de calcul en moins, et plus
            # de masque du tout quand le prompt et le négatif ont la même longueur (ou sans CFG).
            n_txt = int(mask.sum().item())
            if cfg:
                n_txt = max(n_txt, int(neg_mask.sum().item()))
            text_ids = text_ids[:n_txt]
            masks = [mask[:, :n_txt]] + ([neg_mask[:, :n_txt]] if cfg else [])
            context = torch.cat([embeds[:, :n_txt]] + ([neg_embeds[:, :n_txt]] if cfg else []))
            valid = torch.cat([torch.cat(masks).bool(), torch.ones(len(masks), seq, dtype=torch.bool,
                                                                    device=device)], dim=1)
            KeyMaskedFluxProcessor.key_index = None if bool(valid.all()) else [
                None if bool(row.all()) else row.nonzero().squeeze(1) for row in valid]
            capture = None
            if s.influence:
                n_prompt = min(len(tokenizer(s.prompt, verbose=False).input_ids) - 1, n_txt)  # sans le token de fin
                if n_prompt > 0:
                    capture = InfluenceCapture(n_prompt, min(int(mask.sum().item()), n_txt), seq, device)
                    KeyMaskedFluxProcessor.capture = capture
                    log(f"Carte d'influence des mots : {n_prompt} tokens suivis")
            attn = None
            apg = {"state": None}

            def model(x, sigma):
                """Prédiction de l'image débruitée x0 (CFG ou APG appliqué) pour le sampler."""
                inp = x.to(DTYPE)
                if cfg:
                    inp = torch.cat([inp, inp])
                v = transformer(hidden_states=inp, timestep=torch.full((inp.shape[0],), sigma, device=device,
                                                                       dtype=DTYPE),
                                encoder_hidden_states=context, txt_ids=text_ids, img_ids=img_ids,
                                attention_mask=attn, return_dict=False)[0].float()
                if cfg:
                    v_pos, v_neg = v.chunk(2)
                    if s.apg:
                        v, apg["state"] = apg_velocity(x, sigma, v_pos, v_neg, s, apg["state"])
                    else:
                        v = v_neg + s.guidance_scale * (v_pos - v_neg)
                return x - sigma * v  # modèle "flow" : v = bruit - x0

            def step_start(i, total, sigma):
                counter["done"], counter["t"] = 0, time.time()
                status(type="step_start", step=i, steps=total, sigma=sigma)
                status(type="block", done=0, total=per_step)

            def step_end(i, total):
                duration = time.time() - counter["t"]
                status(type="step_end", step=i, steps=total, duration=duration)
                progress(0.15 + 0.75 * i / total, f"Sampling : {i}/{total} steps terminés")
                log(f"  step {i}/{total} en {duration:.1f} s ({time.time() - t0:.0f} s au total)")

            start = latents.float() * sigmas[0]
            if img2img:  # flow matching : x = sigma · bruit + (1 − sigma) · image encodée
                log(f"Image de départ : {Path(s.init_image).name}, force {s.denoise:.2f} "
                    f"(sigma de départ {float(sigmas[0]):.2f})")
                if s.colorize:
                    log("Dessin noir et blanc colorisé avant transformation (teintes de peau)")
                x0 = encode_init_image(pipe, vae, s.init_image, width, height, device,
                                       colorize=s.colorize and not inpaint).float()
                start = start + (1 - sigmas[0]) * x0
                if inpaint:
                    # Retouche par zone : à chaque step, hors du masque, l'image d'origine bruitée au niveau du step
                    # remplace l'état courant ; le modèle voit donc toute l'image et raccorde la zone redessinée
                    # (lumière, couleurs, perspective). Masque adouci : la force décroît en dégradé vers le bord.
                    pixel_mask = load_mask(s.mask, width, height, s.feather)
                    m = pack_mask(pipe, pixel_mask, width, height, x0.shape[-1] // 4, device)
                    noise = latents.float()
                    log(f"Retouche par zone : {float(m.mean()) * 100:.0f} % de l'image redessinée, fondu "
                        f"{s.feather} px")
                    strength = None
                    if s.strength_map:
                        # force variable : chaque pixel est libéré quand sigma descend à sa force (dans la zone)
                        strength = pack_mask(pipe, load_strength(s.strength_map, width, height), width, height,
                                             x0.shape[-1] // 4, device) * m
                        inside = strength[m > 0.5]
                        if inside.numel():
                            log(f"Force variable : de {float(inside.min()):.2f} à {float(inside.max()):.2f} dans "
                                "la zone (cœur peu redessiné, bords et ombres raccordés)")
                    full_model = model

                    def model(x, sigma):
                        known = float(sigma) * noise + (1 - float(sigma)) * x0
                        mm = m if strength is None else free_mask(strength, sigma)
                        pred = full_model(mm * x + (1 - mm) * known, sigma)
                        return mm * pred + (1 - mm) * x0
            latest = {}
            if s.preview:  # garde la dernière prédiction de l'image finale pour l'aperçu de fin de step
                predict = model

                def model(x, sigma):
                    latest["x0"] = predict(x, sigma)
                    return latest["x0"]

                end_of_step = step_end

                full = {"on": s.preview_full}
                # retouche par zone : l'aperçu montre l'image d'origine hors du masque (comme le résultat final),
                # sinon l'aperçu approché de toute l'image fait croire que tout est redessiné
                keep = None
                if img2img and inpaint:
                    keep = ImageOps.fit(ImageOps.exif_transpose(Image.open(s.init_image)).convert("RGB"),
                                        (width, height), Image.Resampling.LANCZOS)

                def step_end(i, total):
                    end_of_step(i, total)
                    if "x0" not in latest or i >= total:
                        return
                    image = None
                    if full["on"]:
                        try:  # même décodage qu'à la fin : image nette de la prédiction courante
                            image = decode_preview(pipe, vae, latest["x0"], width, height)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            full["on"] = False
                            log("Aperçu net : mémoire GPU insuffisante, aperçu rapide pour la suite")
                    if image is None:
                        image = latent_preview(pipe, latest["x0"], width, height)
                    if keep is not None:
                        image = Image.composite(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR),
                                                keep, pixel_mask)
                    status(type="preview", image=image, step=i, steps=total)

            x = samplers.sample(sampler, model, start, sigmas,
                                generator=torch.Generator("cpu").manual_seed(seed + 1), seed=seed, shift=s.shift,
                                on_step_start=step_start, on_step_end=step_end,
                                cancel_check=lambda: wan_aio.raise_if_cancelled(cancel))
    finally:
        KeyMaskedFluxProcessor.key_index = None
        KeyMaskedFluxProcessor.capture = None
        for h in hooks:
            h.remove()
    if capture is not None and capture.count:
        status(type="influence", prompt=s.prompt, maps=capture.result(height // 16, width // 16))
        del capture
    stage("sample", "done")

    # 4. Décodage VAE
    stage("decode", "active")
    progress(0.92, "Décodage VAE")
    image = decode_latents(pipe, vae, x, width, height)
    if img2img and inpaint:  # hors de la zone : pixels d'origine exacts (pas de perte due au VAE), fondu au bord
        original = ImageOps.fit(ImageOps.exif_transpose(Image.open(s.init_image)).convert("RGB"), (width, height),
                                Image.Resampling.LANCZOS)
        image = Image.composite(image, original, pixel_mask)
    del pipe, x
    torch.cuda.empty_cache()
    stage("decode", "done")

    # 5. Export PNG (paramètres enregistrés dans le fichier, comme ComfyUI ; sans le prompt si s.private)
    stage("save", "active")
    output_dir = Path(s.output_dir) if s.output_dir else IMAGES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{'chroma_i2i' if img2img else 'chroma'}_{time.strftime('%Y%m%d-%H%M%S')}_{seed}.png"
    fields = [("prompt", s.prompt), ("negative_prompt", s.negative_prompt), ("seed", seed),
              ("steps", s.steps), ("cfg", s.guidance_scale), ("shift", s.shift),
              ("sampler", s.sampler), ("scheduler", s.scheduler), ("model", Path(s.transformer).name),
              ("apg", f"eta {s.apg_eta}, momentum {s.apg_momentum}" if s.apg and cfg else "non"),
              ("linear", "fp8 natif" if fp8 else "bf16")]
    if img2img:
        fields += [("init_image", Path(s.init_image).name), ("denoise", s.denoise),
                   ("colorize", "oui" if s.colorize and not inpaint else "non"),
                   ("mask", f"oui, fondu {s.feather} px" if inpaint else "non")]
        if inpaint and s.strength_map:
            fields.append(("strength", "variable (carte de force)"))
    image.save(output, pnginfo=png_info(fields, s.private))
    stage("save", "done")
    progress(1.0, "Terminé")
    log(f"Image enregistrée : {output} ({time.time() - t0:.0f} s)")
    return image, str(output)
