"""Wan 2.2 S2V (son -> vidéo) sans ComfyUI : modèle, chargement des fichiers ComfyUI, LoRA, encodeur audio.

Fichiers lus (les mêmes que le workflow ComfyUI « Wan2.2-S2V Audio-Driven Video Generation ») :
  - transformer S2V : diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors (ou bf16), noms de tenseurs de
    ComfyUI, avec ou sans le préfixe « model.diffusion_model. » ;
  - encodeur audio : audio_encoders/wav2vec2_large_english_fp16.safetensors (wav2vec2-large-xlsr-53-english) ;
  - encodeur de texte UMT5 et VAE Wan 2.1 : ceux du checkpoint AIO de l'onglet Image → Vidéo, ou les fichiers
    séparés de ComfyUI (umt5_xxl_fp8_e4m3fn_scaled.safetensors, wan_2.1_vae.safetensors) ;
  - LoRA facultatifs (ex. wan2.2_t2v_lightx2v_4steps_lora : 4 steps, CFG 1).

Le réseau reprend le calcul de WanModel_S2V (comfy/ldm/wan/model.py), avec les noms de modules de ComfyUI pour lire
les poids sans conversion. La modulation « timestep nul » des jetons de référence et de mouvement est écrite comme
dans le code officiel (coupure nette après les jetons bruités) ; ComfyUI l'obtient en répétant les timesteps par
groupes de jetons, ce qui revient au même pour les tailles de vidéo usuelles.

Mémoire (8 Go de VRAM) : comme pour l'AIO, les gros Linear des 40 blocs et des 12 injecteurs audio restent dans le
fichier projeté en mémoire (fp8) et passent sur le GPU au moment de leur calcul (wan_aio.BlockStreamer).
"""

import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import wan_aio
from wan_aio import COMPUTE_DTYPE, AIOCheckpoint, ScaledFP8Linear

S2V_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "")
AUDIO_INJECT_LAYERS_40 = [0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39]  # config officielle de Wan2.2-S2V-14B
MOTION_LATENTS = 19     # 73 frames de mouvement passé = 19 latents (1 + 18 x 4)
ZIP_FRAME_BUCKETS = (1, 2, 16)  # FramePack : 1 latent récent pleine résolution, 2 en 2x, 16 en 4x
REF_ROPE_T = 30         # position temporelle de l'image de référence (code officiel)


class Sizes:
    """Hyperparamètres lus dans le fichier (forme des tenseurs)."""

    def __init__(self, shapes, keys, inject_layers=None):
        self.dim = shapes["head.modulation"][-1]
        self.num_heads = self.dim // 128
        self.head_dim = self.dim // self.num_heads
        self.ffn_dim = shapes["blocks.0.ffn.0.weight"][0]
        self.num_layers = len({int(k.split(".")[1]) for k in keys if k.startswith("blocks.")})
        self.in_dim = shapes["patch_embedding.weight"][1]
        self.out_dim = shapes["head.head.weight"][0] // 4
        self.text_dim = shapes["text_embedding.0.weight"][1]
        self.freq_dim = shapes["time_embedding.0.weight"][1]
        self.audio_dim = shapes["casual_audio_encoder.encoder.conv1_local.conv.weight"][1]
        self.audio_layers = shapes["casual_audio_encoder.weights"][1]
        self.num_audio_token = shapes["casual_audio_encoder.encoder.conv1_local.conv.weight"][0] // (self.dim // 4)
        self.cond_dim = shapes["cond_encoder.weight"][1] if "cond_encoder.weight" in shapes else 0
        self.adain = any(k.startswith("audio_injector.injector_adain_layers.") for k in keys)
        n_inject = len({int(k.split(".")[2]) for k in keys if k.startswith("audio_injector.injector.")})
        if inject_layers is not None and len(inject_layers) == n_inject:  # modèles de test
            self.inject_layers = list(inject_layers)
        elif n_inject == len(AUDIO_INJECT_LAYERS_40) and self.num_layers == 40:
            self.inject_layers = list(AUDIO_INJECT_LAYERS_40)
        else:
            raise ValueError(f"Transformer S2V inattendu : {self.num_layers} blocs, {n_inject} injecteurs audio.")


# ---------------------------------------------------------------------------
# Opérations de base
# ---------------------------------------------------------------------------


def _ops():
    """Opérations fusionnées de wan_fast (compilées avec Triton si possible, sinon version de référence)."""
    import wan_fast

    return wan_fast.OPS


def _linear(module, x):
    """Linear « léger » (hors blocs) : entrée convertie au dtype du poids, sortie en float32."""
    return F.linear(x.to(module.weight.dtype), module.weight, module.bias).float()


def _rms_norm(norm, x):
    return F.rms_norm(x.float(), (x.shape[-1],), norm.weight.float(), norm.eps).to(x.dtype)


def attention(q, k, v, sage=False):
    """q, k, v : [B, L, H, D] -> [B, L, H * D]."""
    if sage:
        from sageattention import sageattn

        out = sageattn(q, k, v, tensor_layout="NHD")
    else:
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    return out.flatten(2)


def sinusoidal_embedding(dim, position):
    """Comme sinusoidal_embedding_1d de Wan : [cos | sin], calcul en float64 puis float32."""
    half = dim // 2
    position = position.to(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half, dtype=torch.float64,
                                                                    device=position.device).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).float()


# ---------------------------------------------------------------------------
# RoPE 3D (EmbedND de ComfyUI : axes t / h / w, theta 10000)
# ---------------------------------------------------------------------------


def rope_axes(head_dim):
    return [head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6)]


def rope_grid(head_dim, t_pos, h_pos, w_pos):
    """cos / sin [L, head_dim / 2] (float32) pour la grille t x h x w ; positions en float (peuvent être
    fractionnaires ou négatives, comme dans ComfyUI)."""
    t_pos, h_pos, w_pos = (torch.as_tensor(p, dtype=torch.float64) for p in (t_pos, h_pos, w_pos))
    angles = []
    for pos, dim in zip((t_pos, h_pos, w_pos), rope_axes(head_dim)):
        scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64)
        omega = 1.0 / (10000.0 ** scale)
        angles.append(pos.to(torch.float32).double()[:, None] * omega[None])
    nt, nh, nw = len(t_pos), len(h_pos), len(w_pos)
    full = torch.cat([
        angles[0][:, None, None, :].expand(nt, nh, nw, -1),
        angles[1][None, :, None, :].expand(nt, nh, nw, -1),
        angles[2][None, None, :, :].expand(nt, nh, nw, -1),
    ], dim=-1).reshape(nt * nh * nw, -1)
    return torch.cos(full).float(), torch.sin(full).float()


def _linspace(start, length, steps):
    """Positions de rope_encode de ComfyUI : `steps` valeurs de start à start + length - 1."""
    return torch.linspace(start, start + (length - 1), steps=steps, dtype=torch.float32)


def rope_encode(head_dim, t, h, w, t_start=0, steps_t=None, steps_h=None, steps_w=None):
    """Équivalent de WanModel.rope_encode (h, w en unités latentes ; patch 1x2x2)."""
    t_len, h_len, w_len = t, (h + 1) // 2, (w + 1) // 2
    return rope_grid(head_dim,
                     _linspace(t_start, t_len, steps_t or t_len),
                     _linspace(0, h_len, steps_h or h_len),
                     _linspace(0, w_len, steps_w or w_len))


# ---------------------------------------------------------------------------
# Réseau (noms de modules identiques à ComfyUI)
# ---------------------------------------------------------------------------


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)


class CrossAttention(SelfAttention):
    def forward(self, x, context, sage=False):
        n = self.num_heads
        q = _rms_norm(self.norm_q, self.q(x)).unflatten(2, (n, -1))
        k = _rms_norm(self.norm_k, self.k(context)).unflatten(2, (n, -1))
        v = self.v(context).unflatten(2, (n, -1))
        return self.o(attention(q, k, v, sage))


class Block(nn.Module):
    """WanAttentionBlock (t2v) : self-attention + cross-attention texte + FFN, modulés par le timestep."""

    CHUNK = 16384  # jetons par passe des opérations élément par élément et du FFN (même calcul, pic de VRAM réduit)

    def __init__(self, dim, ffn_dim, num_heads, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.norm1 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.norm3 = nn.LayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = CrossAttention(dim, num_heads, eps)
        self.norm2 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))

    def _pieces(self, segments):
        for a0, b0, m in segments:
            for a in range(a0, b0, self.CHUNK):
                yield a, min(b0, a + self.CHUNK), m

    def forward(self, x, ctx):
        ops = _ops()
        s = ctx.seq_len
        # Deux jeux de modulation : jetons bruités (timestep t) et jetons de référence / mouvement (timestep 0).
        mods = [(self.modulation.float() + e).chunk(6, dim=1) for e in ctx.e0]
        pieces = list(self._pieces([(0, s, mods[0]), (s, x.shape[1], mods[1])]))

        # Self-attention
        h = torch.empty_like(x)
        for a, b, m in pieces:
            h[:, a:b] = ops.adaln(x[:, a:b], m[1], m[0], self.eps)
        attn = self.self_attn
        n = attn.num_heads
        q = ops.rope(_rms_norm(attn.norm_q, attn.q(h)).unflatten(2, (n, -1)), ctx.cos, ctx.sin)
        k = ops.rope(_rms_norm(attn.norm_k, attn.k(h)).unflatten(2, (n, -1)), ctx.cos, ctx.sin)
        v = attn.v(h).unflatten(2, (n, -1))
        del h
        y = attn.o(attention(q, k, v, ctx.sage))
        del q, k, v
        for a, b, m in pieces:
            x[:, a:b] = ops.gate_add(x[:, a:b], y[:, a:b], m[2])
        del y

        # Cross-attention (texte)
        norm3 = self.norm3
        h = torch.empty_like(x)
        for a, b, _ in pieces:
            h[:, a:b] = ops.norm_affine(x[:, a:b], norm3.weight, norm3.bias, norm3.eps)
        x += self.cross_attn(h, ctx.context, ctx.sage)
        del h

        # FFN
        for a, b, m in pieces:
            y = self.ffn(ops.adaln(x[:, a:b], m[4], m[3], self.eps))
            x[:, a:b] = ops.gate_add(x[:, a:b], y, m[5])
        return x


class Head(nn.Module):
    def __init__(self, dim, out_dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.norm = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * 4)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim))

    def forward(self, x, e):
        shift, scale = (self.modulation.float() + e.unsqueeze(1)).chunk(2, dim=1)
        return _linear(self.head, _ops().adaln(x, scale, shift, self.eps))


class CausalConv1d(nn.Module):
    def __init__(self, chan_in, chan_out, kernel_size=3, stride=1):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(chan_in, chan_out, kernel_size, stride=stride)

    def forward(self, x):
        x = F.pad(x, (self.pad, 0), mode="replicate")
        return F.conv1d(x.to(self.conv.weight.dtype), self.conv.weight, self.conv.bias, self.conv.stride)


class MotionEncoder(nn.Module):
    """MotionEncoder_tc : encodeur audio causal (jetons locaux par frame + jeton global pour l'AdaIN)."""

    def __init__(self, in_dim, hidden_dim, num_heads, need_global=True):
        super().__init__()
        self.num_heads = num_heads
        self.need_global = need_global
        self.conv1_local = CausalConv1d(in_dim, hidden_dim // 4 * num_heads, 3)
        if need_global:
            self.conv1_global = CausalConv1d(in_dim, hidden_dim // 4, 3)
            self.final_linear = nn.Linear(hidden_dim, hidden_dim)
        self.conv2 = CausalConv1d(hidden_dim // 4, hidden_dim // 2, 3, stride=2)
        self.conv3 = CausalConv1d(hidden_dim // 2, hidden_dim, 3, stride=2)
        self.padding_tokens = nn.Parameter(torch.empty(1, 1, 1, hidden_dim))

    @staticmethod
    def _norm_act(x):  # [N, C, T] : LayerNorm sans affine sur C (eps 1e-6) puis SiLU ; float32
        x = x.float().transpose(1, 2)
        return F.silu(F.layer_norm(x, (x.shape[-1],), eps=1e-6)).transpose(1, 2)

    def _tail(self, x):
        x = self._norm_act(self.conv2(x))
        return self._norm_act(self.conv3(x)).transpose(1, 2)  # [N, T, C]

    def forward(self, x):  # x [B, T, C_audio]
        b = x.shape[0]
        x_ori = x.transpose(1, 2)
        x = self.conv1_local(x_ori)  # [B, n * c, T]
        x = x.unflatten(1, (self.num_heads, -1)).flatten(0, 1)  # [(B n), c, T]
        x = self._tail(self._norm_act(x))  # [(B n), T', C]
        x = x.unflatten(0, (b, self.num_heads)).transpose(1, 2)  # [B, T', n, C]
        padding = self.padding_tokens.float().expand(b, x.shape[1], 1, -1)
        x_local = torch.cat([x, padding], dim=2)
        if not self.need_global:
            return None, x_local
        g = self._tail(self._norm_act(self.conv1_global(x_ori)))  # [B, T', C]
        g = _linear(self.final_linear, g)
        return g.unsqueeze(2), x_local  # [B, T', 1, C], [B, T', n + 1, C]


class CausalAudioEncoder(nn.Module):
    def __init__(self, dim, num_layers, out_dim, num_token, need_global):
        super().__init__()
        self.encoder = MotionEncoder(dim, out_dim, num_token, need_global)
        self.weights = nn.Parameter(torch.empty(1, num_layers, 1, 1))

    def forward(self, features):  # [B, couches, C_audio, F]
        weights = F.silu(self.weights.float())
        feat = ((features.float() * weights) / weights.sum(dim=1, keepdim=True)).sum(dim=1)  # [B, C, F]
        return self.encoder(feat.transpose(1, 2))


class AdaLayerNorm(nn.Module):
    def __init__(self, embedding_dim, output_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.linear = nn.Linear(embedding_dim, output_dim)

    def forward(self, x, temb):
        shift, scale = self.linear(F.silu(temb)).float().chunk(2, dim=1)
        return _ops().adaln(x, scale[:, None], shift[:, None], self.eps)


class AudioInjector(nn.Module):
    def __init__(self, dim, num_heads, inject_layers, adain):
        super().__init__()
        self.injected_block_id = {layer: i for i, layer in enumerate(inject_layers)}
        self.adain = adain
        self.injector = nn.ModuleList([CrossAttention(dim, num_heads) for _ in inject_layers])
        if adain:
            self.injector_adain_layers = nn.ModuleList([AdaLayerNorm(dim, dim * 2) for _ in inject_layers])

    def inject(self, i, x, ctx):
        """Cross-attention de chaque frame (ses jetons vidéo) vers ses jetons audio, ajoutée aux jetons bruités."""
        frames = ctx.audio_local.shape[1]
        s = ctx.seq_len
        hidden = x[:, :s].unflatten(1, (frames, -1)).flatten(0, 1)  # [(B t), n, C]
        if self.adain:
            hidden = self.injector_adain_layers[i](hidden, ctx.audio_global.flatten(0, 1)[:, 0].to(x.dtype))
        else:
            hidden = F.layer_norm(hidden.float(), (hidden.shape[-1],), eps=1e-6).to(x.dtype)
        audio = ctx.audio_local.flatten(0, 1).to(x.dtype)  # [(B t), jetons, C]
        out = self.injector[i](hidden, audio, sage=False)  # contexte de 5 jetons : attention PyTorch
        x[:, :s] = x[:, :s] + out.unflatten(0, (x.shape[0], frames)).flatten(1, 2)
        return x


class FramePackMotioner(nn.Module):
    def __init__(self, inner_dim, in_dim=16):
        super().__init__()
        self.proj = nn.Conv3d(in_dim, inner_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(in_dim, inner_dim, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(in_dim, inner_dim, kernel_size=(4, 8, 8), stride=(4, 8, 8))

    @staticmethod
    def _conv(conv, x):
        return F.conv3d(x.to(conv.weight.dtype), conv.weight, conv.bias, conv.stride)

    def forward(self, motion_latents, head_dim):
        """Jetons du mouvement passé (19 derniers latents, complétés par des zéros au début) et leur RoPE.
        Mode « padd » du modèle officiel, avec les 3 groupes (add_last_motion = 2)."""
        b, c, _, lat_h, lat_w = motion_latents.shape
        total = sum(ZIP_FRAME_BUCKETS)
        padd = torch.zeros(b, c, total, lat_h, lat_w, device=motion_latents.device, dtype=motion_latents.dtype)
        overlap = min(total, motion_latents.shape[2])
        if overlap > 0:
            padd[:, :, -overlap:] = motion_latents[:, :, -overlap:]
        lat_4x, lat_2x, lat_post = padd.split(list(ZIP_FRAME_BUCKETS[::-1]), dim=2)  # 16, 2, 1
        post = self._conv(self.proj, lat_post)
        x2 = self._conv(self.proj_2x, lat_2x)
        x4 = self._conv(self.proj_4x, lat_4x)
        tokens = torch.cat([t.flatten(2).transpose(1, 2) for t in (post, x2, x4)], dim=1)
        ropes = [
            rope_encode(head_dim, 1, lat_h, lat_w, t_start=-1),
            rope_encode(head_dim, 1, lat_h, lat_w, t_start=-3, steps_h=x2.shape[-2], steps_w=x2.shape[-1]),
            rope_encode(head_dim, 4, lat_h, lat_w, t_start=-19, steps_h=x4.shape[-2], steps_w=x4.shape[-1]),
        ]
        cos = torch.cat([r[0] for r in ropes])
        sin = torch.cat([r[1] for r in ropes])
        return tokens, cos, sin


class Unit(nn.Module):
    """Un bloc et, s'il y en a un après lui, son injecteur audio : unité transférée d'un seul tenant vers le GPU
    (les modules restent aussi enregistrés à leur place d'origine dans le modèle)."""

    def __init__(self, block, injector=None, index=None):
        super().__init__()
        self.block = block
        self.injector_parts = nn.ModuleList()
        if injector is not None:
            self.injector_parts.append(injector.injector[index])
            if injector.adain:
                self.injector_parts.append(injector.injector_adain_layers[index])
        # Référence simple (pas un sous-module) : sinon chaque unité contiendrait les 12 injecteurs.
        self.__dict__["_injector"] = injector
        self._index = index

    def forward(self, x, ctx):
        x = self.block(x, ctx)
        if self._injector is not None and ctx.audio_local is not None:
            x = self._injector.inject(self._index, x, ctx)
        return x


class Context:
    """Entrées partagées par les blocs pendant un passage du modèle."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class S2VModel(nn.Module):
    def __init__(self, sz: Sizes):
        super().__init__()
        self.sz = sz
        dim = sz.dim
        self.patch_embedding = nn.Conv3d(sz.in_dim, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.text_embedding = nn.Sequential(nn.Linear(sz.text_dim, dim), nn.GELU(approximate="tanh"),
                                            nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(sz.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([Block(dim, sz.ffn_dim, sz.num_heads) for _ in range(sz.num_layers)])
        self.head = Head(dim, sz.out_dim)
        self.trainable_cond_mask = nn.Embedding(3, dim)
        self.casual_audio_encoder = CausalAudioEncoder(sz.audio_dim, sz.audio_layers, dim, sz.num_audio_token,
                                                       sz.adain)
        if sz.cond_dim:
            self.cond_encoder = nn.Conv3d(sz.cond_dim, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.audio_injector = AudioInjector(dim, sz.num_heads, sz.inject_layers, sz.adain)
        self.frame_packer = FramePackMotioner(dim)
        self.units = None  # créées par build_units() après le chargement
        self.sage = False
        self._rope_cache = {}  # (cos, sin) sur le GPU, par taille d'entrée : identiques à chaque step

    def build_units(self):
        inj = self.audio_injector
        self.units = [Unit(block, inj if i in inj.injected_block_id else None, inj.injected_block_id.get(i))
                      for i, block in enumerate(self.blocks)]
        return self.units

    def _time(self, timestep):
        t = _linear(self.time_embedding[2], F.silu(_linear(self.time_embedding[0],
                                                           sinusoidal_embedding(self.sz.freq_dim, timestep))))
        e0 = _linear(self.time_projection[1], F.silu(t)).unflatten(1, (6, self.sz.dim))
        return t, e0

    def encode_audio(self, audio_embed, frames):
        """Jetons audio d'un segment : audio_embed [B, couches, C, F] -> (global, local) pour `frames` latents."""
        return self.casual_audio_encoder(audio_embed[..., :frames * 4])

    @torch.no_grad()
    def forward(self, x, timestep, context, audio=None, ref_latent=None, motion_latent=None, dtype=COMPUTE_DTYPE):
        """x [B, 16, T, H, W] ; timestep [B] (sigma x 1000) ; context [B, L, 4096] déjà encodé par UMT5 ;
        audio : (global, local) de encode_audio, ou None ; ref_latent [B, 16, 1, H, W] ; motion_latent
        [B, 16, n, H, W] ou None (1er segment). Renvoie la prédiction [B, 16, T, H, W] en float32."""
        b, _, frames, lat_h, lat_w = x.shape
        sz, hd = self.sz, self.sz.head_dim
        dev = x.device
        h = F.conv3d(x.float(), self.patch_embedding.weight.float(), self.patch_embedding.bias.float(),
                     stride=(1, 2, 2))
        grid = h.shape[2:]
        h = h.flatten(2).transpose(1, 2)
        if sz.cond_dim:  # pas de vidéo de pose : cond_encoder(zéros) = son biais
            h = h + self.cond_encoder.bias.float()
        mask = self.trainable_cond_mask.weight.float()
        h = (h + mask[0]).to(dtype)
        seq_len = h.shape[1]
        parts = [h]
        if ref_latent is not None:
            ref = F.conv3d(ref_latent.float(), self.patch_embedding.weight.float(),
                           self.patch_embedding.bias.float(), stride=(1, 2, 2)).flatten(2).transpose(1, 2)
            parts.append((ref + mask[1]).to(dtype))
        motion_rope = None
        if motion_latent is not None:
            mot, *motion_rope = self.frame_packer(motion_latent.to(dtype), hd)
            parts.append((mot.float() + mask[2]).to(dtype))
        h = torch.cat(parts, dim=1)

        # RoPE : identique à chaque step pour une même taille d'entrée, calculée une fois puis gardée sur le GPU.
        key = (frames, lat_h, lat_w, None if ref_latent is None else ref_latent.shape[2], motion_latent is not None,
               str(dev))
        if key not in self._rope_cache:
            ropes = [rope_encode(hd, frames, lat_h, lat_w)]
            if ref_latent is not None:
                ropes.append(rope_encode(hd, ref_latent.shape[2], lat_h, lat_w,
                                         t_start=max(REF_ROPE_T, frames + 9)))
            if motion_rope is not None:
                ropes.append(motion_rope)
            self._rope_cache = {key: tuple(torch.cat([r[i] for r in ropes]).to(dev)[None, :, None, :]
                                           for i in (0, 1))}
        cos, sin = self._rope_cache[key]

        t_emb, e0 = self._time(timestep.float())
        _, e0_zero = self._time(torch.zeros_like(timestep, dtype=torch.float32))
        context = _linear(self.text_embedding[2], F.gelu(_linear(self.text_embedding[0], context),
                                                         approximate="tanh")).to(dtype)
        audio_global, audio_local = audio if audio is not None else (None, None)
        ctx = Context(seq_len=seq_len, e0=(e0, e0_zero), cos=cos, sin=sin, context=context, sage=self.sage,
                      audio_global=audio_global, audio_local=audio_local)
        for unit in self.units or self.build_units():
            h = unit(h, ctx)
        out = self.head(h[:, :seq_len], t_emb)  # [B, L, 64] float32
        c = sz.out_dim
        out = out.view(b, *grid, 1, 2, 2, c)
        out = torch.einsum("bfhwpqrc->bcfphqwr", out)
        return out.reshape(b, c, grid[0], grid[1] * 2, grid[2] * 2)


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------


def find_prefix(keys, marker):
    for prefix in S2V_PREFIXES:
        if prefix + marker in keys:
            return prefix
    return None


def check_s2v_file(path):
    """Message d'erreur (str) si le fichier n'est pas un transformer Wan S2V au format ComfyUI, sinon None."""
    if not path:
        return "transformer S2V : (aucun)"
    if str(path).lower().endswith(".gguf"):
        return ("transformer S2V : les fichiers GGUF ne sont pas pris en charge, utilisez "
                "wan2.2_s2v_14B_fp8_scaled.safetensors")
    try:
        keys = set(AIOCheckpoint(path).keys)
    except Exception as e:
        return f"transformer S2V : {e}"
    if find_prefix(keys, "casual_audio_encoder.encoder.final_linear.weight") is None:
        return f"{path} n'est pas un transformer Wan 2.2 S2V (format ComfyUI)."
    return None


def _normalize_keys(sd):
    """Formats fp8 de ComfyUI : « scale_weight » (ancien) ou « weight_scale » (récent) ; marqueurs retirés."""
    out = {}
    for k, v in sd.items():
        if k == "scaled_fp8" or k.endswith((".comfy_quant", ".input_scale")):
            continue
        if k.endswith(".weight_scale"):
            k = k[: -len("weight_scale")] + "scale_weight"
        out[k] = v
    return out


def _stream_linears(model, sd, prefixes, compute_dtype):
    """Les nn.Linear sous `prefixes` deviennent des ScaledFP8Linear : poids gardé tel quel (fp8, bf16…) dans le
    fichier projeté, transféré sur le GPU au moment du calcul."""
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or not name.startswith(prefixes):
            continue
        weight = sd.pop(f"{name}.weight")
        linear = ScaledFP8Linear(weight, sd.pop(f"{name}.scale_weight", None), sd.pop(f"{name}.bias", None),
                                 compute_dtype=compute_dtype)
        parent, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), attr, linear)


FP32_KEYS = ("patch_embedding.", "time_embedding.", ".modulation", "casual_audio_encoder.weights",
             "trainable_cond_mask.", "padding_tokens")


def load_s2v(path, device, compute_dtype=COMPUTE_DTYPE, stream=True, inject_layers=None):
    """Construit le S2VModel depuis un fichier ComfyUI. `stream=False` (tests) : tout est déquantifié en mémoire."""
    ckpt = AIOCheckpoint(path)
    keys = set(ckpt.keys)
    prefix = find_prefix(keys, "casual_audio_encoder.encoder.final_linear.weight")
    if prefix is None:
        raise ValueError(f"{path} n'est pas un transformer Wan 2.2 S2V.")
    sd = _normalize_keys(ckpt.load(prefix, mmap=True))
    return build_s2v(sd, device, compute_dtype, stream, keepalive=ckpt, inject_layers=inject_layers)


def build_s2v(sd, device, compute_dtype=COMPUTE_DTYPE, stream=True, keepalive=None, inject_layers=None):
    sd = dict(sd)
    sz = Sizes({k: list(v.shape) for k, v in sd.items()}, set(sd), inject_layers)
    with torch.device("meta"):
        model = S2VModel(sz)
    if stream:
        _stream_linears(model, sd, ("blocks.", "audio_injector."), compute_dtype)
    sd = wan_aio._dequantize_rest(sd, lambda k: torch.float32 if (any(p in k for p in FP32_KEYS) or not stream)
                                  else compute_dtype)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if not k.endswith((".scale", ".bias"))]  # tampons des ScaledFP8Linear
    if missing or unexpected:
        raise RuntimeError(f"Transformer S2V : clés manquantes {missing[:5]}, inattendues {unexpected[:5]}")
    meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if meta:
        raise RuntimeError(f"Transformer S2V : poids non chargés {meta[:5]}")
    model.eval().requires_grad_(False)
    model.to(device)  # les poids des ScaledFP8Linear (qweight) ne bougent pas : ils restent dans le fichier
    model._checkpoint = keepalive
    model.build_units()
    return model


# ---------------------------------------------------------------------------
# LoRA (formats ComfyUI / kohya / diffusers : lora_up/lora_down, lora_A/lora_B, alpha, diff, diff_b)
# ---------------------------------------------------------------------------

_DIFFUSERS_NAMES = [
    ("attn1.to_q", "self_attn.q"), ("attn1.to_k", "self_attn.k"), ("attn1.to_v", "self_attn.v"),
    ("attn1.to_out.0", "self_attn.o"), ("attn2.to_q", "cross_attn.q"), ("attn2.to_k", "cross_attn.k"),
    ("attn2.to_v", "cross_attn.v"), ("attn2.to_out.0", "cross_attn.o"), ("ffn.net.0.proj", "ffn.0"),
    ("ffn.net.2", "ffn.2"),
]
_LORA_SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha",
                  ".diff", ".diff_b", ".lora_mid.weight", ".dora_scale")


def _lora_module_name(name, kohya):
    for p in ("model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
        if name.startswith(p):
            name = name[len(p):]
            break
    if name.startswith("lora_unet_"):
        return kohya.get(name[len("lora_unet_"):])
    for old, new in _DIFFUSERS_NAMES:
        name = re.sub(rf"\.{re.escape(old)}$", "." + new, name)
    return name


def apply_lora(model, path, strength=1.0, log=print):
    """Ajoute un LoRA au modèle. Les matrices basses-rang des blocs restent en RAM (paramètres CPU) et voyagent
    avec leur bloc vers le GPU ; diff / diff_b (normes, biais) sont ajoutés directement. Renvoie (appliqués,
    ignorés)."""
    ckpt = AIOCheckpoint(path)
    modules = dict(model.named_modules())
    kohya = {name.replace(".", "_"): name for name in modules}
    groups = {}
    for key in ckpt.keys:
        for suffix in _LORA_SUFFIXES:
            if key.endswith(suffix):
                groups.setdefault(key[: -len(suffix)], {})[suffix] = key
                break
    applied, skipped = 0, 0
    for base, parts in groups.items():
        name = _lora_module_name(base, kohya)
        module = modules.get(name) if name else None
        if module is None:
            skipped += 1
            continue
        down = parts.get(".lora_down.weight") or parts.get(".lora_A.weight")
        up = parts.get(".lora_up.weight") or parts.get(".lora_B.weight")
        done = False
        if down and up and isinstance(module, (ScaledFP8Linear, nn.Linear)):
            d, u = ckpt.tensor(down).float(), ckpt.tensor(up).float()
            rank = d.shape[0]
            alpha = float(ckpt.tensor(parts[".alpha"]).float()) if ".alpha" in parts else rank
            scale = strength * alpha / rank
            if isinstance(module, ScaledFP8Linear):
                add_linear_lora(module, d.to(COMPUTE_DTYPE), (u * scale).to(COMPUTE_DTYPE))
            else:
                module.weight.data += (u @ d * scale).to(module.weight.device, module.weight.dtype)
            done = True
        if ".diff" in parts:
            target = getattr(module, "weight", None)
            if isinstance(target, torch.Tensor) and target.numel() > 0 and not isinstance(module, ScaledFP8Linear):
                target.data += (ckpt.tensor(parts[".diff"]).float() * strength).to(target.device, target.dtype)
                done = True
        if ".diff_b" in parts and getattr(module, "bias", None) is not None:
            module.bias.data += (ckpt.tensor(parts[".diff_b"]).float() * strength).to(module.bias.device,
                                                                                     module.bias.dtype)
            done = True
        applied += done
        skipped += not done
    log(f"LoRA {path.replace(chr(92), '/').rsplit('/', 1)[-1]} (force {strength:g}) : {applied} modules modifiés, "
        f"{skipped} clés sans correspondance dans le S2V")
    return applied, skipped


def _lora_forward(self, x):
    y = ScaledFP8Linear.forward(self, x)
    for i in range(self._lora_count):
        down, up = getattr(self, f"lora_down{i}"), getattr(self, f"lora_up{i}")
        y = y + F.linear(F.linear(x, down.to(x.dtype)), up.to(x.dtype))
    return y


class LoRAScaledLinear(ScaledFP8Linear):
    forward = _lora_forward


def add_linear_lora(module, down, up):
    """Matrices LoRA en paramètres CPU : BlockStreamer les envoie sur le GPU avec le reste du bloc."""
    if not isinstance(module, LoRAScaledLinear):
        module.__class__ = LoRAScaledLinear
        module._lora_count = 0
    i = module._lora_count
    module.register_parameter(f"lora_down{i}", nn.Parameter(down.contiguous(), requires_grad=False))
    module.register_parameter(f"lora_up{i}", nn.Parameter(up.contiguous(), requires_grad=False))
    module._lora_count += 1


# ---------------------------------------------------------------------------
# Encodeur audio wav2vec2 (wav2vec2-large-xlsr-53-english, noms de tenseurs transformers / ComfyUI)
# ---------------------------------------------------------------------------


class Wav2Vec2(nn.Module):
    """Wav2Vec 2.0 « large » (stable layer norm) : renvoie les 25 états cachés, comme ComfyUI."""

    def __init__(self, embed_dim=1024, num_heads=16, num_layers=24, conv_dim=512, ffn_dim=4096):
        super().__init__()
        self.num_heads = num_heads
        kernels, strides = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)
        self.conv = nn.ModuleList([nn.Conv1d(1 if i == 0 else conv_dim, conv_dim, k, stride=s)
                                   for i, (k, s) in enumerate(zip(kernels, strides))])
        self.conv_norm = nn.ModuleList([nn.LayerNorm(conv_dim) for _ in kernels])
        self.proj_norm = nn.LayerNorm(conv_dim)
        self.proj = nn.Linear(conv_dim, embed_dim)
        self.pos_conv = nn.Conv1d(embed_dim, embed_dim, 128, padding=64, groups=16)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            layer.q, layer.k, layer.v, layer.o = (nn.Linear(embed_dim, embed_dim) for _ in range(4))
            layer.norm1, layer.norm2 = nn.LayerNorm(embed_dim), nn.LayerNorm(embed_dim)
            layer.fc1, layer.fc2 = nn.Linear(embed_dim, ffn_dim), nn.Linear(ffn_dim, embed_dim)
            self.layers.append(layer)
        self.final_norm = nn.LayerNorm(embed_dim)

    @torch.no_grad()
    def forward(self, audio):
        """audio [B, échantillons] mono 16 kHz (float32) -> liste de 25 tenseurs [B, T(50 Hz), 1024]."""
        audio = audio.float()
        x = ((audio - audio.mean()) / torch.sqrt(audio.var() + 1e-7)).unsqueeze(1).to(self.proj.weight.dtype)
        for conv, norm in zip(self.conv, self.conv_norm):
            x = F.gelu(norm(conv(x).transpose(1, 2)).transpose(1, 2))
        x = self.proj(self.proj_norm(x.transpose(1, 2)))
        x = x + F.gelu(self.pos_conv(x.transpose(1, 2))[:, :, :-1]).transpose(1, 2)
        states = []
        b, t, c = x.shape
        for layer in self.layers:
            states.append(x)
            h = layer.norm1(x)
            q, k, v = (proj(h).view(b, t, self.num_heads, -1).transpose(1, 2) for proj in (layer.q, layer.k, layer.v))
            h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, c)
            x = x + layer.o(h)
            x = x + layer.fc2(F.gelu(layer.fc1(layer.norm2(x))))
        states.append(self.final_norm(x))
        return states


_W2V_RENAMES = [
    (r"^feature_extractor\.conv_layers\.(\d+)\.conv\.", r"conv.\1."),
    (r"^feature_extractor\.conv_layers\.(\d+)\.layer_norm\.", r"conv_norm.\1."),
    (r"^feature_projection\.layer_norm\.", "proj_norm."),
    (r"^feature_projection\.projection\.", "proj."),
    (r"^encoder\.layers\.(\d+)\.attention\.q_proj\.", r"layers.\1.q."),
    (r"^encoder\.layers\.(\d+)\.attention\.k_proj\.", r"layers.\1.k."),
    (r"^encoder\.layers\.(\d+)\.attention\.v_proj\.", r"layers.\1.v."),
    (r"^encoder\.layers\.(\d+)\.attention\.out_proj\.", r"layers.\1.o."),
    (r"^encoder\.layers\.(\d+)\.layer_norm\.", r"layers.\1.norm1."),
    (r"^encoder\.layers\.(\d+)\.final_layer_norm\.", r"layers.\1.norm2."),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.intermediate_dense\.", r"layers.\1.fc1."),
    (r"^encoder\.layers\.(\d+)\.feed_forward\.output_dense\.", r"layers.\1.fc2."),
    (r"^encoder\.layer_norm\.", "final_norm."),
    (r"^encoder\.pos_conv_embed\.conv\.bias$", "pos_conv.bias"),
]


def convert_wav2vec2(sd):
    """Noms transformers / ComfyUI -> Wav2Vec2 ci-dessus. La convolution de position est stockée en weight_norm
    (weight_g / weight_v, ou parametrizations.weight.original0 / 1) : on recalcule le poids complet."""
    sd = {re.sub(r"^wav2vec2\.", "", k): v for k, v in sd.items()}
    g = sd.get("encoder.pos_conv_embed.conv.weight_g", sd.get("encoder.pos_conv_embed.conv.parametrizations.weight.original0"))
    v = sd.get("encoder.pos_conv_embed.conv.weight_v", sd.get("encoder.pos_conv_embed.conv.parametrizations.weight.original1"))
    out = {}
    if "encoder.pos_conv_embed.conv.weight" in sd:
        out["pos_conv.weight"] = sd["encoder.pos_conv_embed.conv.weight"]
    elif g is not None and v is not None:
        out["pos_conv.weight"] = torch._weight_norm(v.float(), g.float(), 2)
    for k, t in sd.items():
        for pattern, repl in _W2V_RENAMES:
            new = re.sub(pattern, repl, k)
            if new != k:
                out[new] = t
                break
    return out


def check_audio_encoder(path):
    if not path:
        return "encodeur audio : (aucun)"
    try:
        keys = AIOCheckpoint(path).keys
    except Exception as e:
        return f"encodeur audio : {e}"
    if not any(k.endswith("encoder.layer_norm.bias") for k in keys):
        return f"{path} n'est pas un encodeur wav2vec2."
    return None


def load_wav2vec2(path, device, dtype=torch.float16):
    return build_wav2vec2(convert_wav2vec2(AIOCheckpoint(path).load("")), device, dtype)


def build_wav2vec2(sd, device, dtype=torch.float16):
    if "conv_norm.1.weight" not in sd or "final_norm.bias" not in sd:  # wav2vec2 « base » : autre architecture
        raise ValueError("Encodeur audio : wav2vec2 « large » attendu (wav2vec2_large_english_fp16.safetensors).")
    embed_dim = sd["final_norm.bias"].shape[0]
    with torch.device("meta"):
        model = Wav2Vec2(embed_dim, num_heads=embed_dim // 64,
                         num_layers=len({k.split(".")[1] for k in sd if k.startswith("layers.")}),
                         conv_dim=sd["conv.0.weight"].shape[0], ffn_dim=sd["layers.0.fc1.weight"].shape[0])
    sd = {k: v.to(dtype) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if missing:
        raise RuntimeError(f"Encodeur audio : clés manquantes {missing[:5]}")
    return model.eval().requires_grad_(False).to(device)


# ---------------------------------------------------------------------------
# Audio -> embeddings par frame vidéo (wan_sound_to_video de ComfyUI)
# ---------------------------------------------------------------------------

AUDIO_RATE = 16000
VIDEO_RATE = 30   # les états wav2vec2 (50 Hz) sont d'abord interpolés à 30 Hz
FPS = 16          # cadence des vidéos S2V


def linear_interpolation(features, input_fps, output_fps):
    """features [couches, T, C] -> [couches, T * output_fps / input_fps, C] (interpolation linéaire)."""
    output_len = int(features.shape[1] / float(input_fps) * output_fps)
    out = F.interpolate(features.transpose(1, 2), size=output_len, align_corners=True, mode="linear")
    return out.transpose(1, 2)


def _sample_indices(original_fps, total_frames, target_fps, num_sample):
    required_duration = num_sample / target_fps
    if required_duration > total_frames / original_fps:
        raise ValueError("required_duration must be less than video length")
    time_points = np.linspace(0, required_duration, num_sample, endpoint=False)
    return np.clip(np.round(time_points * original_fps).astype(int), 0, total_frames - 1)


def audio_bucket(states, batch_frames):
    """États wav2vec2 (liste de 25 [1, T, C]) -> embeddings [1, 25, C, N] : un par frame vidéo à 16 i/s, N multiple
    de `batch_frames` (zéros après la fin du son). Reprend get_audio_embed_bucket_fps (m = 0)."""
    feat = linear_interpolation(torch.cat(states).float(), 50, VIDEO_RATE)  # [25, T30, C]
    layers, frames, dim = feat.shape
    scale = VIDEO_RATE / FPS
    batches = int(frames / (batch_frames * scale)) + 1
    bucket = batches * batch_frames
    pad = math.ceil(batches * batch_frames / FPS * VIDEO_RATE) - frames
    idx = _sample_indices(VIDEO_RATE, frames + pad, FPS, bucket)
    out = torch.zeros(bucket, layers, dim)
    valid = idx < frames
    out[torch.from_numpy(valid)] = feat[:, idx[valid]].permute(1, 0, 2)
    return out.permute(1, 2, 0).unsqueeze(0)  # [1, 25, C, N]
