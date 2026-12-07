"""Opérations fusionnées pour les blocs Wan (l'équivalent des noyaux « comfy_kitchen » de ComfyUI).

Dans diffusers, chaque bloc enchaîne beaucoup de petites opérations élément par élément sur des tenseurs
énormes (26 000 tokens x 5 120 en 512x512x101 frames) : RoPE (avec des fréquences en float64 !), normes
fp32 + modulation, additions à porte. Mesuré sur RTX 4070 : ~6,9 s par passe de 40 blocs. Compilées avec
torch.compile (Triton), chaque groupe devient un seul noyau : ~1,0 s par passe, sans changer les calculs.

Les fonctions `forward` de remplacement reprennent à l'identique la logique de diffusers 0.40
(WanTransformerBlock, WanVACETransformerBlock, WanAttnProcessor). Si la compilation échoue (Triton absent…),
les mêmes fonctions tournent sans compilation : résultat identique, seulement moins rapide.
"""

import types

import torch
import torch.nn.functional as F
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import (
    WanAttnProcessor,
    _get_added_kv_projections,
    _get_qkv_projections,
)


# ---------------------------------------------------------------------------
# Opérations élémentaires (versions de référence, compilées si possible)
# ---------------------------------------------------------------------------


def _rope(x, cos_half, sin_half):
    """RoPE de Wan : paires (pair, impair) tournées ; cos/sin = moitiés déjà extraites, en float32."""
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((x1 * cos_half - x2 * sin_half, x1 * sin_half + x2 * cos_half), -1).flatten(-2).to(x.dtype)


def _adaln(x, scale, shift, eps: float):
    """LayerNorm fp32 sans affine + modulation (norm1 / norm3 des blocs)."""
    return (F.layer_norm(x.float(), (x.shape[-1],), eps=eps) * (1 + scale) + shift).to(x.dtype)


def _norm_affine(x, weight, bias, eps: float):
    """LayerNorm fp32 avec affine (norm2 des blocs, cross_attn_norm)."""
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)


def _gate_add(x, y, gate):
    """x + y * gate, calculé en fp32 puis ramené au dtype de x."""
    return (x.float() + y.float() * gate).to(x.dtype)


IMAGE_CONTEXT_TOKENS = 257  # jetons d'image CLIP placés avant le texte (modèles I2V Wan 2.1)


class _Ops:
    # staticmethod : sinon, appelées sur l'instance OPS, elles recevraient OPS en 1er argument (version non compilée)
    rope, adaln, norm_affine, gate_add = map(staticmethod, (_rope, _adaln, _norm_affine, _gate_add))
    compiled = False


OPS = _Ops()


def compile_ops():
    """Compile les opérations fusionnées (une fois par session). Renvoie True si la compilation a réussi."""
    if OPS.compiled:
        return True
    try:
        fns = {name: torch.compile(fn, dynamic=True) for name, fn in
               (("rope", _rope), ("adaln", _adaln), ("norm_affine", _norm_affine), ("gate_add", _gate_add))}
        # Essai réel sur de petits tenseurs : déclenche la compilation et valide le résultat.
        x = torch.randn(1, 64, 4, 8, device="cuda", dtype=torch.bfloat16)
        c, s = torch.randn(1, 64, 1, 4, device="cuda"), torch.randn(1, 64, 1, 4, device="cuda")
        torch.testing.assert_close(fns["rope"](x, c, s), _rope(x, c, s), atol=0.05, rtol=0.05)
        h = torch.randn(1, 64, 32, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 1, 32, device="cuda")
        torch.testing.assert_close(fns["adaln"](h, v, v, 1e-6), _adaln(h, v, v, 1e-6), atol=0.05, rtol=0.05)
        torch.testing.assert_close(fns["norm_affine"](h, v[0, 0], v[0, 0], 1e-6),
                                   _norm_affine(h, v[0, 0], v[0, 0], 1e-6), atol=0.05, rtol=0.05)
        torch.testing.assert_close(fns["gate_add"](h, h, v), _gate_add(h, h, v), atol=0.05, rtol=0.05)
    except Exception:
        return False
    for name, fn in fns.items():
        setattr(OPS, name, fn)
    OPS.compiled = True
    return True


# ---------------------------------------------------------------------------
# Remplacements des forward de diffusers
# ---------------------------------------------------------------------------


class FastWanAttnProcessor(WanAttnProcessor):
    """WanAttnProcessor avec RoPE fusionné (même calcul, sans passage par le float64)."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # Contexte = [image CLIP | texte]. La taille de l'image est fixe (257 jetons CLIP ViT-H/14 à 224 px) ;
            # diffusers la déduit en supposant un texte de 512 tokens exactement, faux pour un prompt plus long.
            image_context_length = IMAGE_CONTEXT_TOKENS
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:
            cos_half, sin_half = rotary_emb
            query = OPS.rope(query, cos_half, sin_half)
            key = OPS.rope(key, cos_half, sin_half)

        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            hidden_states_img = dispatch_attention_fn(query, key_img, value_img, attn_mask=None, dropout_p=0.0,
                                                      is_causal=False, backend=self._attention_backend,
                                                      parallel_config=None)
            hidden_states_img = hidden_states_img.flatten(2, 3).type_as(query)

        hidden_states = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, dropout_p=0.0,
                                              is_causal=False, backend=self._attention_backend,
                                              parallel_config=None)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


def _modulation(block, temb):
    return (block.scale_shift_table.to(temb.device) + temb.float()).chunk(6, dim=1)


def _cross_norm(block, hidden_states):
    if isinstance(block.norm2, torch.nn.LayerNorm):
        return OPS.norm_affine(hidden_states, block.norm2.weight, block.norm2.bias, block.norm2.eps)
    return hidden_states


def fast_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    """WanTransformerBlock.forward (Wan 2.1 / 2.2 14B : temb de forme [B, 6, dim])."""
    if temb.ndim == 4:  # variante Wan 2.2 5B : on garde le code d'origine
        return self._diffusers_forward(hidden_states, encoder_hidden_states, temb, rotary_emb)
    shift, scale, gate, c_shift, c_scale, c_gate = _modulation(self, temb)
    attn_output = self.attn1(OPS.adaln(hidden_states, scale, shift, self.norm1.eps), None, None, rotary_emb)
    hidden_states = OPS.gate_add(hidden_states, attn_output, gate)
    attn_output = self.attn2(_cross_norm(self, hidden_states), encoder_hidden_states, None, None)
    hidden_states = hidden_states + attn_output
    ff_output = self.ffn(OPS.adaln(hidden_states, c_scale, c_shift, self.norm3.eps))
    return OPS.gate_add(hidden_states, ff_output, c_gate)


def fast_vace_block_forward(self, hidden_states, encoder_hidden_states, control_hidden_states, temb, rotary_emb):
    """WanVACETransformerBlock.forward."""
    if self.proj_in is not None:
        control_hidden_states = self.proj_in(control_hidden_states) + hidden_states
    shift, scale, gate, c_shift, c_scale, c_gate = _modulation(self, temb)
    c = control_hidden_states
    attn_output = self.attn1(OPS.adaln(c, scale, shift, self.norm1.eps), None, None, rotary_emb)
    c = OPS.gate_add(c, attn_output, gate)
    attn_output = self.attn2(_cross_norm(self, c), encoder_hidden_states, None, None)
    c = c + attn_output
    ff_output = self.ffn(OPS.adaln(c, c_scale, c_shift, self.norm3.eps))
    c = OPS.gate_add(c, ff_output, c_gate)
    conditioning_states = self.proj_out(c) if self.proj_out is not None else None
    return conditioning_states, c


def _rope_forward_half(rope_module, original_forward):
    """Le module RoPE renvoie directement les moitiés cos/sin en float32 (au lieu de float64 complets)."""

    def forward(hidden_states):
        freqs_cos, freqs_sin = original_forward(hidden_states)
        return (freqs_cos[..., 0::2].float().contiguous(), freqs_sin[..., 1::2].float().contiguous())

    return forward


def install(model):
    """Branche les opérations fusionnées dans un WanTransformer3DModel / WanVACETransformer3DModel.
    Renvoie True si la version compilée est active (sinon : même calcul, non compilé)."""
    compiled = compile_ops()
    model.rope.forward = _rope_forward_half(model.rope, model.rope.forward)
    for block in model.blocks:
        block._diffusers_forward = block.forward
        block.forward = types.MethodType(fast_block_forward, block)
    for block in getattr(model, "vace_blocks", []):
        block.forward = types.MethodType(fast_vace_block_forward, block)
    for block in list(model.blocks) + list(getattr(model, "vace_blocks", [])):
        for attn in (block.attn1, block.attn2):
            attn.set_processor(FastWanAttnProcessor())
    return compiled
