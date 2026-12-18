"""Chargement d'un checkpoint ComfyUI "Wan 2.2 Rapid AIO" (Phr00t) sans ComfyUI.

Le fichier AIO contient trois sous-modèles, reconnus par leur préfixe :
  - model.diffusion_model.*              transformer Wan, fp8 e4m3 (avec ou sans scale_weight)
  - text_encoders.umt5xxl.transformer.*  encodeur de texte UMT5-XXL, fp8 "scaled" (poids * scale_weight)
  - vae.*                                VAE Wan 2.1, bf16

Deux familles de transformer sont prises en charge (détection automatique) :
  - "i2v"  : versions I2V v1..v10, archi Wan 2.1 I2V 14B (36 canaux + CLIP vision)
  - "vace" : versions MEGA, archi Wan T2V 14B + blocs VACE ; l'I2V passe par VACE
             (1re frame connue, les suivantes à générer), sans CLIP vision

Les configurations, le tokenizer et l'encodeur CLIP vision viennent du dépôt
Wan-AI/Wan2.1-I2V-14B-480P-Diffusers (copie locale dans models/wan21-i2v-base).

Stratégie mémoire (8 Go de VRAM, 32 Go de RAM) : chaque étape charge son modèle,
l'utilise puis le libère. Les poids fp8 ne sont jamais copiés : ils restent projetés
depuis le fichier (mmap) et chaque couche est envoyée sur le GPU au moment de son calcul,
puis déquantifiée à la volée en bf16 (voir ScaledFP8Linear).
"""

import gc
import json
import os
import math
import mmap
import struct
import threading
import warnings

import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKLWan, WanTransformer3DModel, WanVACETransformer3DModel
from diffusers.loaders.single_file_utils import (
    convert_wan_transformer_to_diffusers,
    convert_wan_vae_to_diffusers,
)
from diffusers.utils import logging as diffusers_logging
from PIL import Image
from transformers import (
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
    UMT5Config,
    UMT5EncoderModel,
)
from transformers.utils import logging as transformers_logging

import samplers

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()
diffusers_logging.set_verbosity_error()

TRANSFORMER_PREFIX = "model.diffusion_model."
TEXT_ENCODER_PREFIX = "text_encoders.umt5xxl.transformer."
VAE_PREFIX = "vae."

COMPUTE_DTYPE = torch.bfloat16
FP8 = torch.float8_e4m3fn

KIND_LABELS = {
    "i2v": "I2V classique (Wan 2.1 I2V + CLIP vision)",
    "vace": "MEGA (VACE) : I2V par la première frame",
}


class Cancelled(Exception):
    """Génération annulée par l'utilisateur."""


def raise_if_cancelled(cancel):
    """`cancel` : objet type threading.Event (ou None) ; lève Cancelled s'il est déclenché."""
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_CHUNK = 64 * 2**20


def read_file(path):
    """Lit tout le fichier en RAM par gros blocs séquentiels ; renvoie un bytearray."""
    buf = bytearray(os.path.getsize(path))
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as f:
        pos = 0
        while pos < len(buf):
            n = f.readinto(view[pos:pos + _CHUNK])
            if not n:
                break
            pos += n
    return buf


SAFETENSORS_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "BF16": torch.bfloat16,
    "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "U8": torch.uint8,
    "I8": torch.int8, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool,
}


class AIOCheckpoint:
    """Lecture du fichier AIO par préfixe, directement depuis une projection mémoire (mmap) du fichier.

    Avec `mmap=True` les tenseurs ne sont pas copiés : leurs pages restent adossées au fichier, Windows
    peut les libérer et les relire au besoin au lieu de les envoyer dans le fichier d'échange. C'est ce
    qui permet de garder ~17 Go de poids fp8 "en RAM" sur une machine de 32 Go.
    """

    def __init__(self, path, in_memory=False):
        """`in_memory=True` : le fichier est lu d'un seul bloc séquentiel en RAM (rapide sur un disque externe,
        là où la projection mémoire lirait par petits morceaux dispersés) ; à réserver aux fichiers utilisés
        brièvement puis libérés (encodeurs de texte)."""
        self.path = path
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.header.pop("__metadata__", None)
        self.keys = list(self.header)
        self._data_start = 8 + size
        self._mm = read_file(path) if in_memory else None
        self._lock = threading.Lock()

    def byte_ranges(self, prefix):
        """Plages (début, fin) du fichier occupées par les tenseurs dont le nom commence par `prefix`, dans l'ordre
        du fichier, les plages contiguës fusionnées. Les sous-modèles ne sont pas forcément d'un seul tenant : dans
        les AIO, l'encodeur de texte est réparti en 3 morceaux, dont un au milieu du transformer."""
        ranges = []
        for a, b in sorted(self.header[k]["data_offsets"] for k in self.keys if k.startswith(prefix)):
            a, b = a + self._data_start, b + self._data_start
            if ranges and a <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], b)
            elif b > a:
                ranges.append([a, b])
        return ranges

    def warm(self, prefix, stop=None):
        """Prépare, en arrière-plan, la partie du fichier qui contient `prefix` pour le calcul :
          1. lecture séquentielle par gros morceaux : elle passe dans le cache disque de Windows (sinon la
             projection mémoire la lirait page par page, à la demande, pendant le calcul) ;
          2. un accès à chaque page de 4 Ko dans la projection : elle est rattachée au processus d'avance
             (sinon chaque page coûte une interruption au premier accès, ~4,7 millions pour Wan 14B).
        Seules les plages du sous-modèle sont lues (voir byte_ranges). `stop()` renvoie True pour interrompre.
        Renvoie le nombre d'octets préparés."""
        mapped = self._mapped()
        touch = isinstance(mapped, mmap.mmap)
        buf = memoryview(bytearray(_CHUNK))
        total = 0
        with open(self.path, "rb", buffering=0) as f:
            for start, end in self.byte_ranges(prefix):
                f.seek(start)
                pos = start
                while pos < end:
                    if stop and stop():
                        return total
                    n = f.readinto(buf[:min(_CHUNK, end - pos)])
                    if not n:
                        break
                    if touch:
                        np.frombuffer(mapped, dtype=np.uint8, count=n, offset=pos)[::mmap.PAGESIZE].max()
                    pos += n
                    total += n
        return total

    def _mapped(self):
        with self._lock:  # warm() (thread de fond) et le chargement du modèle peuvent le demander en même temps
            if self._mm is None:
                with open(self.path, "rb") as f:
                    self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            return self._mm

    def tensor(self, key, copy=True):
        info = self.header[key]
        dtype, shape = SAFETENSORS_DTYPES[info["dtype"]], info["shape"]
        start, end = info["data_offsets"]
        if end == start:
            return torch.empty(shape, dtype=dtype)
        with warnings.catch_warnings():  # buffer en lecture seule : ces tenseurs ne sont jamais modifiés
            warnings.simplefilter("ignore")
            raw = torch.frombuffer(self._mapped(), dtype=torch.uint8, count=end - start,
                                   offset=self._data_start + start)
        if dtype.itemsize == 1:
            t = raw.view(dtype).reshape(shape)
            return t.clone() if copy else t
        return raw.clone().view(dtype).reshape(shape)  # copie : garantit l'alignement mémoire

    def load(self, prefix, mmap=False):
        return {k[len(prefix):]: self.tensor(k, copy=not mmap) for k in self.keys if k.startswith(prefix)}

    def shape(self, key):
        return self.header[key]["shape"]

    def kind(self):
        """'i2v' ou 'vace' ; lève ValueError pour un fichier non pris en charge."""
        keys = set(self.keys)
        patch = f"{TRANSFORMER_PREFIX}patch_embedding.weight"
        if patch not in keys:
            raise ValueError(f"{self.path} ne contient pas de transformer Wan au format ComfyUI.")
        if not any(k.startswith(TEXT_ENCODER_PREFIX) for k in keys) or not any(k.startswith(VAE_PREFIX) for k in keys):
            raise ValueError("Ce fichier n'est pas un « all in one » : encodeur de texte ou VAE absent.")
        if f"{TRANSFORMER_PREFIX}vace_patch_embedding.weight" in keys:
            return "vace"
        if self.shape(patch)[1] == 36 and f"{TRANSFORMER_PREFIX}img_emb.proj.0.weight" in keys:
            return "i2v"
        raise ValueError(
            f"Transformer à {self.shape(patch)[1]} canaux sans VACE : c'est une version T2V, "
            "non prise en charge (utilisez une version I2V ou MEGA)."
        )


def checkpoint_kind(path):
    return AIOCheckpoint(path).kind()


# ---------------------------------------------------------------------------
# Linear fp8 déquantifié à la volée (formats "fp8_e4m3fn" et "fp8 scaled" de ComfyUI)
# ---------------------------------------------------------------------------


# Calcul FP8 natif (cartes Ada / RTX 40 et plus récentes) : au lieu de déquantifier le poids fp8 en bf16 puis de
# calculer en bf16, les activations sont quantifiées en fp8 (une échelle par ligne, ou par tenseur si la carte
# refuse) et le produit fp8 × fp8 part directement sur les tensor cores (≈ 2× plus de débit). Les grosses Linear
# des blocs Wan représentent environ la moitié du calcul d'un step.
FP8_MAX = 448.0          # plus grande valeur de float8_e4m3fn
FP8_CHUNK_ROWS = 8192    # lignes traitées à la fois : temporaires bornés (pas de VRAM en plus au pic)
FP8_TOLERANCE = 0.06     # écart relatif maximal accepté à l'essai, par rapport au calcul bf16


def quantize_fp8(weight, mode):
    """Poids bf16 -> (poids float8_e4m3fn, échelle) : une échelle par ligne de sortie (« rowwise ») ou une seule
    (« tensor »). Sert à la mesure (--bench-fp8) ; en génération, seuls les poids déjà en fp8 passent en FP8
    natif (convertir à chaque step coûte plus que le gain, mesuré avec Chroma GGUF)."""
    if mode == "rowwise":
        scale = weight.abs().amax(dim=1).float().clamp(min=1e-12) / FP8_MAX
        q = (weight / scale.to(weight.dtype)[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    else:
        scale = (weight.abs().amax().float().clamp(min=1e-12) / FP8_MAX).reshape(())
        q = (weight / scale.to(weight.dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale


def fp8_linear(x, weight, scale, bias, mode):
    """y = x · (weight · scale)ᵀ + bias avec weight en float8_e4m3fn, calculé en fp8 (torch._scaled_mm).
    mode : « rowwise » (une échelle par ligne d'activation, plus précis) ou « tensor ». `scale` : échelle du
    poids, unique ou une par ligne de sortie (rowwise seulement). Lève une exception si la carte ou les
    dimensions ne le permettent pas (l'appelant revient alors au bf16)."""
    shape, dtype = x.shape, x.dtype
    n, k = weight.shape
    if k % 16 or n % 16:
        raise ValueError(f"dimensions {k}×{n} non multiples de 16")
    x2 = x.reshape(-1, k)
    rows = x2.shape[0]
    wt = weight.t()                                      # (k, n) en colonnes : ce qu'attend _scaled_mm
    w_scale = scale.to(device=x.device, dtype=torch.float32)
    b = bias.to(dtype) if bias is not None else None
    out = torch.empty(rows, n, device=x.device, dtype=dtype)
    if mode == "tensor":
        amax = x2.abs().amax().float().clamp(min=1e-12)
        sa = (amax / FP8_MAX).reshape(())
        if w_scale.numel() != 1:
            raise ValueError("échelle par ligne du poids : mode rowwise seulement")
        sb = w_scale.reshape(())
    else:
        sb = (w_scale.reshape(1, n) if w_scale.numel() == n else w_scale.reshape(()).expand(1, n)).contiguous()
    for start in range(0, rows, FP8_CHUNK_ROWS):
        chunk = x2[start:start + FP8_CHUNK_ROWS]
        m = chunk.shape[0]
        pad = (-m) % 16                                  # _scaled_mm : lignes multiples de 16
        if pad:
            chunk = F.pad(chunk, (0, 0, 0, pad))
        if mode == "tensor":
            a_scale = sa
        else:
            a_scale = (chunk.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / FP8_MAX)
        q = (chunk / a_scale.to(dtype)).clamp(-FP8_MAX, FP8_MAX).to(FP8)
        y = torch._scaled_mm(q, wt, scale_a=a_scale, scale_b=sb, bias=b, out_dtype=dtype)
        out[start:start + m] = y[:m]
    return out.reshape(*shape[:-1], n)


_FP8_MODE = {}   # carte -> mode retenu à l'essai (None : non disponible)


def _fp8_input_ok(x):
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)


def fp8_matmul_mode(device="cuda"):
    """Mode du calcul FP8 natif sur cette carte, testé une fois sur un petit calcul réel comparé au bf16 :
    « rowwise », « tensor » ou None (carte d'avant Ada, PyTorch trop ancien, écart trop grand)."""
    device = torch.device(device)
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key in _FP8_MODE:
        return _FP8_MODE[key]
    mode = None
    try:
        if torch.cuda.get_device_capability(device) >= (8, 9) and hasattr(torch, "_scaled_mm"):
            gen = torch.Generator(device=device).manual_seed(0)
            x = torch.randn(200, 512, device=device, dtype=COMPUTE_DTYPE, generator=gen)
            x[:, 7] *= 30   # quelques canaux forts, comme dans les vraies activations
            w = (torch.randn(256, 512, device=device, generator=gen) * 0.05)
            scale = torch.tensor(0.02, device=device)
            wq = (w / scale).to(FP8)
            bias = torch.randn(256, device=device, dtype=COMPUTE_DTYPE, generator=gen)
            ref = F.linear(x, wq.to(COMPUTE_DTYPE) * scale.to(COMPUTE_DTYPE), bias).float()
            for candidate in ("rowwise", "tensor"):
                try:
                    out = fp8_linear(x, wq, scale, bias, candidate).float()
                except Exception:
                    continue
                if float((out - ref).norm() / ref.norm()) < FP8_TOLERANCE:
                    mode = candidate
                    break
    except Exception:
        mode = None
    _FP8_MODE[key] = mode
    return mode


def _fp8_layers(model):
    """Couches dont le poids est déjà en fp8 : les seules où le calcul FP8 natif est rentable (pour un poids
    bf16 ou GGUF, la conversion à chaque step coûte plus que le gain)."""
    return [m for m in model.modules() if isinstance(m, ScaledFP8Linear) and m.qweight.dtype == FP8]


def has_fp8_weights(model):
    return bool(_fp8_layers(model))


def set_fp8_matmul(model, enabled, device="cuda"):
    """Active (ou coupe) le calcul FP8 natif sur les couches de `model` dont le poids est en fp8 ; renvoie le mode
    actif, ou None (désactivé, carte sans FP8, ou aucune couche fp8). Le transformer restant en cache d'une
    génération à l'autre, c'est réglé à chaque génération."""
    layers = _fp8_layers(model)
    mode = fp8_matmul_mode(device) if enabled and layers else None
    for module in model.modules():
        if isinstance(module, ScaledFP8Linear):
            module.fast_fp8 = mode if module in layers else None
    return mode


class ScaledFP8Linear(torch.nn.Module):
    """Linear dont le poids fp8 reste en RAM et n'est envoyé sur le GPU qu'au moment du calcul.

    `qweight` n'est volontairement ni un paramètre ni un buffer : `module.to("cuda")` ne le déplace pas.
    Il reste adossé au fichier (mmap) ; à chaque appel il est copié sur le GPU puis déquantifié
    (w = w_fp8 * scale), et libéré aussitôt. La VRAM ne contient donc jamais qu'une couche à la fois.
    """

    def __init__(self, qweight, scale=None, bias=None, compute_dtype=COMPUTE_DTYPE):
        super().__init__()
        self.qweight = qweight
        self.register_buffer("scale", (scale if scale is not None else torch.tensor(1.0)).to(torch.float32))
        self.register_buffer("bias", bias.to(compute_dtype) if bias is not None else None)
        # Certains modèles (UMT5) alignent le dtype des activations sur `module.weight.dtype` :
        # on expose le dtype de calcul et non le fp8, sinon les activations seraient converties en fp8.
        self.register_buffer("weight", torch.empty(0, dtype=compute_dtype), persistent=False)
        self.gpu_weight = None  # posé par BlockStreamer quand le poids a été préchargé sur le GPU
        self.fast_fp8 = None    # calcul FP8 natif : « rowwise » / « tensor » (voir set_fp8_matmul), None = bf16

    def forward(self, x):
        w = self.gpu_weight if self.gpu_weight is not None else self.qweight.to(x.device, non_blocking=True)
        if self.fast_fp8 and w.dtype == FP8 and _fp8_input_ok(x):   # poids déjà en fp8 (Wan, Chroma fp8)
            try:
                return fp8_linear(x, w, self.scale, self.bias, self.fast_fp8)
            except Exception as e:   # forme ou carte non prise en charge : bf16 pour cette couche, désormais
                self.fast_fp8 = None
                print(f"Calcul FP8 natif indisponible pour une couche ({e}) : bf16")
        w = w.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


class BlockStreamer:
    """Transfert des poids des blocs vers le GPU, en parallèle du calcul (même principe que ComfyUI) :

    - autant de blocs que le budget VRAM le permet restent en permanence sur le GPU ;
    - pour les autres, pendant que le GPU calcule le bloc N, un thread copie les poids du bloc suivant
      (depuis le fichier projeté en mémoire ou la RAM) dans un tampon en mémoire épinglée, puis un stream CUDA
      séparé les envoie sur le GPU (~9 Gio/s au lieu de ~5). Deux tampons alternent (double buffering) ;
    - le préchargement suit l'ordre d'exécution des blocs (`order`, sinon l'ordre de la liste) dès le premier
      passage, et le premier bloc part dès la création : le premier step est aussi rapide que les suivants.
      Ce premier passage vérifie l'ordre prévu ; s'il diffère, l'ordre réel le remplace (une anticipation
      erronée est simplement abandonnée, le bloc demandé est alors chargé sur-le-champ).

    Poids pris en charge : ceux des ScaledFP8Linear (Wan, T5, Chroma safetensors) et tout paramètre resté sur
    le CPU (poids quantifiés GGUF de Chroma, normes…), recréé à l'identique (GGUFParameter compris) sur le GPU.
    """

    ALIGN = 256

    def __init__(self, blocks, device, vram_budget=0, order=None):
        from concurrent.futures import ThreadPoolExecutor

        self.device = torch.device(device)
        self.blocks = list(blocks)
        self.layout, sizes = [], []  # par bloc : [(module, nom du paramètre ou None, tenseur CPU, offset, octets)]
        for block in self.blocks:
            offset, layout = 0, []
            for mod in block.modules():
                tensors = [(None, mod.qweight)] if isinstance(mod, ScaledFP8Linear) else []
                tensors += [(n, p) for n, p in mod._parameters.items() if p is not None and p.device.type == "cpu"]
                for name, tensor in tensors:
                    nbytes = tensor.numel() * tensor.element_size()
                    layout.append((mod, name, tensor, offset, nbytes))
                    offset += -(-nbytes // self.ALIGN) * self.ALIGN
            self.layout.append(layout)
            sizes.append(offset)

        self.resident = [False] * len(self.blocks)
        slot = max(sizes) if sizes else 0
        budget = vram_budget - 2 * slot  # les deux tampons GPU sont pris sur le budget
        for i, size in enumerate(sizes):
            if 0 < size <= budget:
                budget -= size
                self.resident[i] = True
                for mod, name, tensor, _, _ in self.layout[i]:
                    self._attach(mod, name, tensor, tensor.to(self.device))
        self.resident_count = sum(self.resident)
        self.resident_bytes = sum(s for s, r in zip(sizes, self.resident) if r)

        streamed = [i for i, r in enumerate(self.resident) if not r and sizes[i] > 0]
        self.pinned = [torch.empty(slot, dtype=torch.uint8, pin_memory=True) for _ in range(2)] if streamed else []
        self.gpu = [torch.empty(slot, dtype=torch.uint8, device=self.device) for _ in range(2)] if streamed else []
        self.copy_stream = torch.cuda.Stream(self.device)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.slot_of = {}            # bloc -> tampon qui contient ses poids
        self.pending = {}            # bloc -> future du préchargement
        self.ready = [None, None]    # événement : poids du tampon arrivés sur le GPU
        self.freed = [None, None]    # événement : le calcul qui utilisait le tampon est terminé
        self.last_slot = 1
        self.misses = 0              # blocs demandés sans avoir été préchargés
        expected = [i for i in (order if order is not None else range(len(self.blocks))) if i in streamed]
        self._set_order(expected + [i for i in streamed if i not in expected])
        self.seen, self.seen_set = [], set()  # ordre réel observé au premier passage
        self.hooks = []
        for i in streamed:
            self.hooks.append(self.blocks[i].register_forward_pre_hook(lambda m, a, i=i: self._before(i)))
            self.hooks.append(self.blocks[i].register_forward_hook(lambda m, a, o, i=i: self._after(i)))
        if self.order:  # le premier bloc se charge pendant la fin de la préparation
            self._prefetch(self.order[0], 0)

    def _set_order(self, order):
        self.order = list(order)
        self.position = {i: p for p, i in enumerate(self.order)}

    @staticmethod
    def _attach(mod, name, original, data):
        """Installe `data` à la place du poids d'origine (ou remet l'original si data is original)."""
        if name is None:  # ScaledFP8Linear
            if data is original:
                mod.gpu_weight = None
            elif data.device == original.device:
                mod.qweight = data
            else:
                mod.gpu_weight = data
            return
        if data is original:
            mod._parameters[name] = original
        elif hasattr(original, "quant_type"):  # GGUFParameter : garder le type de quantification
            mod._parameters[name] = type(original)(data, requires_grad=False, quant_type=original.quant_type)
        else:
            mod._parameters[name] = torch.nn.Parameter(data, requires_grad=False)

    # -- transfert d'un bloc dans un tampon (exécuté dans le thread de copie) --
    def _load(self, i, k):
        if self.ready[k] is not None:
            self.ready[k].synchronize()  # le tampon épinglé k n'est plus en cours d'envoi
        pinned = self.pinned[k]
        for _, _, tensor, offset, nbytes in self.layout[i]:
            pinned[offset:offset + nbytes].copy_(tensor.detach().reshape(-1).view(torch.uint8))
        with torch.cuda.stream(self.copy_stream):
            if self.freed[k] is not None:
                self.copy_stream.wait_event(self.freed[k])  # le bloc qui occupait ce tampon a fini de calculer
            end = self.layout[i][-1][3] + self.layout[i][-1][4]
            self.gpu[k][:end].copy_(pinned[:end], non_blocking=True)
            event = torch.cuda.Event()
            event.record(self.copy_stream)
        self.ready[k] = event

    def _prefetch(self, i, k):
        self.slot_of[i] = k
        self.pending[i] = self.executor.submit(self._load, i, k)

    def _before(self, i):
        if self.seen is not None:  # premier passage : l'ordre réel remplace l'ordre prévu s'il diffère
            if i in self.seen_set:
                if self.seen != self.order:
                    self._set_order(self.seen)
                self.seen = self.seen_set = None
            else:
                self.seen.append(i)
                self.seen_set.add(i)
        if i not in self.pending:  # bloc non anticipé : on laisse finir l'anticipation erronée, puis on l'oublie
            self.misses += 1
            for future in self.pending.values():
                future.result()
            self.pending.clear()
            self._prefetch(i, 1 - self.last_slot)
        self.pending.pop(i).result()
        k = self.last_slot = self.slot_of[i]
        torch.cuda.current_stream(self.device).wait_event(self.ready[k])
        buf = self.gpu[k]
        for mod, name, tensor, offset, nbytes in self.layout[i]:
            self._attach(mod, name, tensor, buf[offset:offset + nbytes].view(tensor.dtype).view(tensor.shape))
        # Précharge le bloc suivant dans l'autre tampon pendant le calcul.
        nxt = self.order[(self.position.get(i, -1) + 1) % len(self.order)]
        if nxt != i and nxt not in self.pending:
            self._prefetch(nxt, 1 - k)

    def _after(self, i):
        k = self.slot_of[i]
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        self.freed[k] = event
        for mod, name, tensor, _, _ in self.layout[i]:
            self._attach(mod, name, tensor, tensor)

    def release(self):
        """Comme close(), et rend aussi la VRAM des blocs résidents (poids d'origine remis, adossés au fichier ou à
        la RAM) : le modèle peut rester en mémoire sans rien occuper sur le GPU, puis recevoir un nouveau
        BlockStreamer à la génération suivante (séquences de ⑦, voir i2v.WanSession)."""
        self.close()
        for i, layout in enumerate(self.layout):
            if self.resident[i]:
                for mod, name, tensor, _, _ in layout:
                    self._attach(mod, name, tensor, tensor)
        self.resident = [False] * len(self.blocks)
        self.resident_count = self.resident_bytes = 0

    def close(self):
        """À appeler quand le modèle n'est plus utilisé (libère le thread et les tampons)."""
        for fut in self.pending.values():
            fut.result()
        self.pending.clear()
        self.executor.shutdown(wait=True)
        for h in self.hooks:
            h.remove()
        self.hooks, self.pinned, self.gpu = [], [], []
        for i, layout in enumerate(self.layout):
            if not self.resident[i]:
                for mod, name, tensor, _, _ in layout:
                    self._attach(mod, name, tensor, tensor)


def _quantize_linears(model, sd, prefixes=("",), stream_dtypes=(FP8,)):
    """Remplace les nn.Linear dont le poids (dans `sd`) a un dtype de `stream_dtypes` par des ScaledFP8Linear :
    poids gardé en RAM tel quel, transféré sur le GPU à chaque appel. Retire leurs clés de sd."""
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear) or not name.startswith(prefixes):
            continue
        weight = sd.get(f"{name}.weight")
        if weight is None or weight.dtype not in stream_dtypes:
            continue
        linear = ScaledFP8Linear(sd.pop(f"{name}.weight"), sd.pop(f"{name}.scale_weight", None),
                                 sd.pop(f"{name}.bias", None))
        parent, attr = name.rsplit(".", 1) if "." in name else ("", name)
        setattr(model.get_submodule(parent) if parent else model, attr, linear)


def _dequantize_rest(sd, dtype_for):
    """Applique les scale_weight restants puis convertit chaque tenseur au dtype voulu."""
    for key in [k for k in sd if k.endswith(".scale_weight")]:
        scale = sd.pop(key)
        wkey = key[: -len("scale_weight")] + "weight"
        sd[wkey] = sd[wkey].float() * scale.float()
    return {k: v.to(dtype_for(k)) for k, v in sd.items()}


def _load_remaining(model, sd, what):
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if not k.endswith((".scale", ".bias"))]
    if missing or unexpected:
        raise RuntimeError(f"{what} : clés manquantes {missing[:5]}, inattendues {unexpected[:5]}")
    meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if meta:
        raise RuntimeError(f"{what} : poids non chargés {meta[:5]}")


# ---------------------------------------------------------------------------
# Encodeur de texte UMT5-XXL
# ---------------------------------------------------------------------------


def load_text_encoder(aio, base_dir, device):
    config = UMT5Config.from_pretrained(f"{base_dir}/text_encoder")
    tokenizer = AutoTokenizer.from_pretrained(f"{base_dir}/tokenizer")
    sd = aio.load(TEXT_ENCODER_PREFIX, mmap=True)
    sd.pop("scaled_fp8", None)

    with init_empty_weights():
        model = UMT5EncoderModel(config)
    _quantize_linears(model, sd)
    sd = _dequantize_rest(sd, lambda k: COMPUTE_DTYPE)
    sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
    _load_remaining(model, sd, "Encodeur de texte")

    # L'embedding (256k x 4096, ~2 Go) reste sur le CPU ; normes et biais relatifs vont sur le GPU,
    # les poids fp8 (~4,6 Go) restent en RAM et sont transférés couche par couche.
    embedding = model.shared
    model.encoder.embed_tokens = None
    model.encoder.to(device)
    model.eval()
    return tokenizer, model, embedding


@torch.no_grad()
def encode_prompt(tokenizer, model, embedding, prompt, device, max_length=512):
    """Même traitement que ComfyUI : complété jusqu'à 512 tokens (embeddings du padding mis à zéro), et un prompt
    plus long est gardé entier, sans coupure (ComfyUI ne coupe pas non plus ; diffusers, lui, coupait à 512)."""
    length = max(max_length, len(tokenizer(prompt.strip()).input_ids))
    tokens = tokenizer(
        [prompt.strip()],
        padding="max_length",
        max_length=length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    inputs_embeds = embedding(tokens.input_ids).to(device)
    mask = tokens.attention_mask.to(device)
    hidden = model.encoder(inputs_embeds=inputs_embeds, attention_mask=mask).last_hidden_state
    hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
    return hidden.to(COMPUTE_DTYPE)


# ---------------------------------------------------------------------------
# CLIP vision (ViT-H/14) : absent du fichier AIO, fourni par le dépôt Wan 2.1 I2V diffusers
# ---------------------------------------------------------------------------


@torch.no_grad()
def encode_image_clip(image, base_dir, device):
    processor = CLIPImageProcessor.from_pretrained(f"{base_dir}/image_processor")
    model = CLIPVisionModel.from_pretrained(f"{base_dir}/image_encoder", torch_dtype=torch.float16).to(device)
    pixels = processor(images=image, return_tensors="pt").pixel_values.to(device, torch.float16)
    embeds = model(pixel_values=pixels, output_hidden_states=True).hidden_states[-2]
    del model
    free_memory()
    return embeds.to(COMPUTE_DTYPE)


# ---------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------


def load_vae(aio, base_dir, dtype=torch.bfloat16):
    config = AutoencoderKLWan.load_config(f"{base_dir}/vae")
    with init_empty_weights():
        vae = AutoencoderKLWan.from_config(config)
    sd = convert_wan_vae_to_diffusers(aio.load(VAE_PREFIX))
    sd = {k: v.to(dtype) for k, v in sd.items()}
    vae.load_state_dict(sd, strict=True, assign=True)
    return vae.eval()


def configure_vae_tiling(vae, width, height, margin_gib=0.8):
    """Découpage en tuiles seulement si nécessaire : sans tuiles, le VAE Wan est ~40 % plus rapide mais
    demande ~1 + 9,5 Gio par mégapixel d'image (mesuré : 3,3 Gio en 512x512, 4,8 Gio en 832x480).
    Au-delà de la VRAM libre, Windows déborderait sur la mémoire partagée (extrêmement lent). Renvoie True
    si les tuiles sont activées."""
    needed = 1.0 + 9.5 * width * height / 1e6
    free = torch.cuda.mem_get_info()[0] / 2**30
    if needed < free - margin_gib:
        vae.disable_tiling()
        return False
    vae.enable_tiling()
    return True


def _latent_stats(vae, device):
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device, torch.float32)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device, torch.float32)
    return mean, std


def _encode(vae, video, device):
    mean, std = _latent_stats(vae, device)
    latent = vae.encode(video.to(device, vae.dtype)).latent_dist.mode().float()
    return (latent - mean) / std


def image_to_tensor(image):
    """PIL -> tenseur [1, 3, H, W] dans [-1, 1]."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _first_frame_video(image, num_frames):
    """Vidéo [1, 3, F, H, W] : 1re frame = image, les suivantes à 0 (gris moyen)."""
    pixels = image_to_tensor(image)
    _, _, height, width = pixels.shape
    video = torch.zeros(1, 3, num_frames, height, width)
    video[:, :, 0] = pixels
    return video


@torch.no_grad()
def encode_condition(vae, image, num_frames, device):
    """Modèles "i2v" : [masque (4 canaux), latent de la vidéo image + gris] = 20 canaux concaténés au bruit.

    Équivalent du nœud WanImageToVideo de ComfyUI.
    """
    latent = _encode(vae, _first_frame_video(image, num_frames), device)
    num_latent_frames, lat_h, lat_w = latent.shape[2:]
    mask = torch.zeros(1, 4, num_latent_frames, lat_h, lat_w, device=device)
    mask[:, :, 0] = 1.0  # la 1re frame latente (= 1re frame pixel, x4 temporellement) est connue
    return torch.cat([mask, latent], dim=1)


@torch.no_grad()
def encode_vace_condition(vae, image, num_frames, device):
    """Modèles "vace" : contexte VACE à 96 canaux = [inactif (16), réactif (16), masque 8x8 (64)].

    Équivalent de VACEFirstToLastFrame (1re frame seulement) + WanVaceToVideo de ComfyUI,
    et de WanVACEPipeline.prepare_video_latents / prepare_masks de diffusers.
    """
    video = _first_frame_video(image, num_frames)
    _, _, frames, height, width = video.shape
    mask = torch.ones(1, 1, frames, height, width)
    mask[:, :, 0] = 0.0  # 0 = frame imposée, 1 = frame à générer

    inactive = _encode(vae, video * (1 - mask), device)
    reactive = _encode(vae, video * mask, device)
    num_latent_frames = inactive.shape[2]

    stride = 8  # compression spatiale du VAE Wan 2.1
    m = mask[0, 0].view(frames, height // stride, stride, width // stride, stride)
    m = m.permute(2, 4, 0, 1, 3).flatten(0, 1)  # [64, F, H/8, W/8]
    m = F.interpolate(m.unsqueeze(0), size=(num_latent_frames, height // stride, width // stride),
                      mode="nearest-exact")
    return torch.cat([inactive, reactive, m.to(device)], dim=1)


@torch.no_grad()
def decode_latents(vae, latents, device):
    mean, std = _latent_stats(vae, device)
    latents = (latents.float() * std + mean).to(vae.dtype)
    video = vae.decode(latents, return_dict=False)[0]  # [1, 3, F, H, W] dans [-1, 1]
    video = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return [Image.fromarray(f) for f in video[0].permute(1, 2, 3, 0).cpu().numpy()]


# ---------------------------------------------------------------------------
# Transformer Wan
# ---------------------------------------------------------------------------


def _hints_to_cpu(module, args, output):
    """Les 8 "hints" VACE sont calculés avant les blocs principaux et gardés jusqu'à leur couche :
    en 480p x 81 frames ils pèseraient ~2,7 Go de VRAM, on les parque en RAM."""
    hint, control = output
    return (hint.to("cpu") if hint is not None else None), control


def sage_available():
    try:
        import sageattention  # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        return False


def enable_sage_attention(model):
    """Active SageAttention (attention INT8, ~3,5x plus rapide sur une RTX 40xx) ; renvoie True si actif.
    Sans le paquet `sageattention`, ou s'il refuse de tourner, l'attention PyTorch standard est conservée."""
    if not sage_available():
        return False
    try:
        model.set_attention_backend("sage")
        # Petit essai réel : un échec ici (kernel absent pour cette carte…) déclenche le repli.
        from sageattention import sageattn

        q = torch.randn(1, 64, 2, 128, device="cuda", dtype=COMPUTE_DTYPE)
        sageattn(q, q, q, tensor_layout="NHD")
        return True
    except Exception:
        model.reset_attention_backend()
        return False


def activation_reserve_gib(num_tokens, dim=5120):
    """VRAM à garder libre pour les calculs d'un passage du transformer (ordre de grandeur mesuré)."""
    return max(3.0, 1.5 + num_tokens * dim * 2 * 10 / 2**30)


def load_transformer(aio, base_dir, device, kind, vram_reserve_gib=4.0):
    config = dict(WanTransformer3DModel.load_config(f"{base_dir}/transformer"))
    raw = aio.load(TRANSFORMER_PREFIX, mmap=True)  # les poids fp8 restent adossés au fichier
    raw.pop("scaled_fp8", None)

    if kind == "vace":
        num_layers = len({k.split(".")[1] for k in raw if k.startswith("blocks.")})
        num_vace = len({k.split(".")[1] for k in raw if k.startswith("vace_blocks.")})
        config.update(
            in_channels=raw["patch_embedding.weight"].shape[1],
            image_dim=None,
            added_kv_proj_dim=None,
            num_layers=num_layers,
            # Même répartition que ComfyUI : un bloc VACE toutes les num_layers // num_vace couches.
            vace_layers=list(range(0, num_layers, num_layers // num_vace)),
            vace_in_channels=raw["vace_patch_embedding.weight"].shape[1],
        )
        model_cls = WanVACETransformer3DModel
    else:
        model_cls = WanTransformer3DModel

    sd = convert_wan_transformer_to_diffusers(raw)
    del raw
    with init_empty_weights():
        model = model_cls.from_config(config)

    # Gros Linear des blocs : restent en fp8. Le reste (embeddings, normes, modulation…) est déquantifié :
    # fp32 pour les couches sensibles (_keep_in_fp32_modules), bf16 sinon.
    _quantize_linears(model, sd, prefixes=("blocks.", "vace_blocks."))
    keep_fp32 = tuple(model._keep_in_fp32_modules or ())
    sd = _dequantize_rest(sd, lambda k: torch.float32 if any(p in k for p in keep_fp32) else COMPUTE_DTYPE)
    _load_remaining(model, sd, "Transformer")
    del sd
    free_memory()

    model.eval()
    if kind == "vace":
        for block in model.vace_blocks:
            block.register_forward_hook(_hints_to_cpu)
    # Tout sauf les poids fp8 des blocs (~0,6 Go : embeddings, normes, modulations, biais) va sur le GPU ;
    # les poids fp8 restent en RAM et sont transférés couche par couche (voir ScaledFP8Linear).
    model.to(device)
    model._aio_checkpoint = aio  # garde la projection mémoire ouverte tant que le modèle vit
    # Opérations élément par élément fusionnées (RoPE, normes + modulation, additions à porte).
    import wan_fast

    model._fast_ops_compiled = wan_fast.install(model)
    attach_streamer(model, device, vram_reserve_gib)
    return model


def attach_streamer(model, device, vram_reserve_gib=4.0):
    """Poids des blocs : résidents dans la VRAM libre (moins la réserve de calcul), sinon préchargés en
    parallèle. Appelé au chargement, et à chaque réutilisation d'un transformer gardé en mémoire."""
    blocks = list(model.blocks) + list(getattr(model, "vace_blocks", []))
    budget = torch.cuda.mem_get_info()[0] - vram_reserve_gib * 2**30
    # Ordre d'exécution (diffusers) : les blocs VACE calculent d'abord les indices de contrôle, puis les blocs
    # principaux.
    main = len(model.blocks)
    model._streamer = BlockStreamer(blocks, device, budget, order=list(range(main, len(blocks))) + list(range(main)))
    return model._streamer


# ---------------------------------------------------------------------------
# Échantillonnage (reproduit ModelSamplingSD3(shift) + scheduler "beta" + euler / euler_ancestral de ComfyUI)
# ---------------------------------------------------------------------------


def beta_sigmas(steps, shift, alpha=0.6, beta=0.6, num_train_timesteps=1000):
    """Scheduler "beta" de ComfyUI appliqué à un modèle flow avec shift (ModelSamplingSD3)."""
    t = np.arange(1, num_train_timesteps + 1) / num_train_timesteps
    table = shift * t / (1 + (shift - 1) * t)  # sigma(t) décalé
    ts = 1 - np.linspace(0, 1, steps, endpoint=False)
    ts = np.rint(scipy.stats.beta.ppf(ts, alpha, beta) * (num_train_timesteps - 1)).astype(int)
    sigmas, last = [], -1
    for i in ts:
        if i != last:
            sigmas.append(float(table[i]))
        last = i
    return sigmas + [0.0]


@torch.no_grad()
def sample(
    transformer,
    latent_shape,
    prompt_embeds,
    sigmas,
    sampler="euler_ancestral",
    guidance_scale=1.0,
    negative_embeds=None,
    generator=None,
    callback=None,
    on_step_start=None,
    concat=None,
    seed=0,
    shift=8.0,
    **model_kwargs,
):
    """`concat` : latent concaténé au bruit sur les canaux (modèles "i2v") ;
    `model_kwargs` : entrées supplémentaires du transformer (image CLIP, contexte VACE…)."""
    device = prompt_embeds.device
    x = torch.randn(latent_shape, generator=generator, device="cpu", dtype=torch.float32).to(device) * sigmas[0]
    concat = concat.to(COMPUTE_DTYPE) if concat is not None else None

    def denoise(x, sigma):
        inp = x.to(COMPUTE_DTYPE) if concat is None else torch.cat([x.to(COMPUTE_DTYPE), concat], dim=1)
        kwargs = dict(hidden_states=inp, timestep=torch.tensor([sigma * 1000.0], device=device),
                      return_dict=False, **model_kwargs)
        v = transformer(encoder_hidden_states=prompt_embeds, **kwargs)[0].float()
        if guidance_scale != 1.0:
            v_neg = transformer(encoder_hidden_states=negative_embeds, **kwargs)[0].float()
            v = v_neg + guidance_scale * (v - v_neg)
        return x - sigma * v  # prédiction de x0 (modèle "flow" : v = bruit - x0)

    # Samplers ComfyUI (euler, euler_ancestral, heun, ipndm, dpmpp_2m, dpmpp_sde) : voir samplers.py
    return samplers.sample(sampler, denoise, x, sigmas, generator=generator, seed=seed, shift=shift,
                           on_step_start=on_step_start, on_step_end=callback)


BENCH_SHAPES = {   # (nom, entrée, sortie, couches de cette taille par bloc), lignes, blocs
    "wan": ((("attention q/k/v/o", 5120, 5120, 4), ("FFN montée", 5120, 13824, 1), ("FFN descente", 13824, 5120, 1)),
            32760, 40, "Wan 14B, 832×480, 81 frames"),
    "chroma": ((("attention q/k/v/o", 3072, 3072, 4), ("FFN montée", 3072, 12288, 1),
                ("FFN descente", 12288, 3072, 1)), 2 * 4352, 57,
               "Chroma en safetensors fp8, 1024×1024, CFG (2 passages groupés)"),
}


def bench_fp8(rows=None, repeat=10, device="cuda", model="wan"):
    """Mesure sur la carte : Linear d'un bloc (poids fp8) en bf16 (déquantifié, calcul actuel) et en FP8 natif.
    python wan_aio.py --bench-fp8 [chroma]."""
    import time as _time

    device = torch.device(device)
    print(f"Carte : {torch.cuda.get_device_name(device)} (calcul {'.'.join(map(str, torch.cuda.get_device_capability(device)))})")
    mode = fp8_matmul_mode(device)
    print(f"Calcul FP8 natif : {mode or 'indisponible sur cette carte / ce PyTorch'}")
    if not mode:
        return
    shapes, default_rows, n_blocks, what = BENCH_SHAPES[model]
    rows = rows or default_rows
    print(f"Modèle : {what}")
    total_bf16 = total_fp8 = 0.0
    for name, k, n, per_block in shapes:
        x = torch.randn(rows, k, device=device, dtype=COMPUTE_DTYPE)
        w = (torch.randn(n, k, device=device) * 0.02).to(FP8)
        scale = torch.tensor(1.0, device=device)
        layer = ScaledFP8Linear(w, scale).to(device)
        layer.gpu_weight = w
        timings = {}
        outputs = {}
        for label, fast in (("bf16", None), ("fp8", mode)):
            layer.fast_fp8 = fast
            outputs[label] = layer(x)
            _sync(device)
            t0 = _time.perf_counter()
            for _ in range(repeat):
                layer(x)
            _sync(device)
            timings[label] = (_time.perf_counter() - t0) / repeat
        err = float((outputs["fp8"].float() - outputs["bf16"].float()).norm() / outputs["bf16"].float().norm())
        total_bf16 += timings["bf16"] * per_block
        total_fp8 += timings["fp8"] * per_block
        print(f"  {name:18s} bf16 {timings['bf16'] * 1000:7.1f} ms · fp8 {timings['fp8'] * 1000:7.1f} ms · "
              f"×{timings['bf16'] / timings['fp8']:.2f} · écart {err * 100:.2f} %")
        del x, w, layer, outputs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Par bloc (Linear seules) : bf16 {total_bf16 * 1000:.0f} ms, fp8 {total_fp8 * 1000:.0f} ms "
          f"(×{total_bf16 / total_fp8:.2f}) ; ×{n_blocks} blocs par step : {total_bf16 * n_blocks:.1f} s -> "
          f"{total_fp8 * n_blocks:.1f} s")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


if __name__ == "__main__":   # python wan_aio.py --bench-fp8
    import sys

    if "--bench-fp8" in sys.argv:
        bench_fp8(model="chroma" if "chroma" in sys.argv else "wan")
