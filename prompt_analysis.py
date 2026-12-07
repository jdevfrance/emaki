"""Lecture du prompt par l'encodeur de texte (T5 pour Chroma, CLIP pour SDXL) et carte d'influence des mots.

Sans torch : découpage en tokens (tokenizer « fast » avec positions dans le texte), regroupement en mots et en
éléments, avertissements, et rendu des cartes d'influence. Les cartes elles-mêmes sont mesurées pendant la
génération par chroma_t2i.InfluenceCapture.
"""

from __future__ import annotations

import re

import numpy as np
from PIL import Image, ImageFilter

MAX_TOKENS = 512

# Mots outils français fréquents : un prompt qui en contient plusieurs est probablement en français.
FRENCH_WORDS = {"le", "la", "les", "des", "une", "un", "du", "avec", "dans", "sur", "sous", "est", "et", "au",
                "aux", "pour", "par", "qui", "son", "ses", "sa", "très", "plus", "entre", "devant", "derrière"}
WEIGHT_RE = re.compile(r"\(\s*[^()]+?\s*:\s*\d+(?:[.,]\d+)?\s*\)|\[\s*[^\[\]]+?\s*\]|\(\(+")
SEPARATOR_RE = re.compile(r"[,;\n]|\.(?=\s|$)")     # le point de « 1.3 » ne sépare pas
WORD_RE = re.compile(r"[^\s,;()\[\]{}]+")


def _word_spans(text):
    spans = []
    for m in WORD_RE.finditer(text):
        a, b = m.start(), m.end()
        while b > a and text[b - 1] in ".:!?\"'»":
            b -= 1
        while a < b and text[a] in "\"'«":
            a += 1
        if b > a:
            spans.append((a, b))
    return spans


def _segment_spans(text):
    spans, start = [], 0
    for m in list(SEPARATOR_RE.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        part = text[start:end]
        if part.strip():
            lead = len(part) - len(part.lstrip())
            spans.append((start + lead, start + len(part.rstrip())))
        start = m.end() if m else end
    return spans


def _owner(spans, start, end, strict=False):
    """Indice du mot / de l'élément qui contient le token [start, end) ; sinon (ponctuation entre deux) le plus
    proche avant, ou None si `strict`."""
    mid = (start + max(end, start + 1)) / 2
    best = None
    for i, (a, b) in enumerate(spans):
        if a <= mid < b or a <= start < b:
            return i
        if a <= start:
            best = i
    return None if strict else best


def tokenize(tokenizer, text):
    """Tokens dans l'ordre de lecture : dict(piece, start, end, unknown). Sans token de fin."""
    if not text.strip():
        return []
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    unk = getattr(tokenizer, "unk_token_id", None)
    pieces = tokenizer.convert_ids_to_tokens(enc.input_ids)
    out = []
    for tid, piece, (a, b) in zip(enc.input_ids, pieces, enc.offset_mapping):
        out.append(dict(piece=piece, start=a, end=b, unknown=tid == unk and unk is not None))
    return out


def analyze(tokenizer, prompt, negative="", cfg=True, max_tokens=MAX_TOKENS, chunk=None):
    """Tout ce qu'on peut savoir du prompt avant de générer.

    Renvoie dict(tokens, words, segments, negative_tokens, total, warnings, chunk). `chunk` : taille des
    morceaux pour un encodeur CLIP (SDXL, 75), None pour T5 (tout est lu d'un bloc)."""
    tokens = tokenize(tokenizer, prompt)
    words = [dict(start=a, end=b, text=prompt[a:b], tokens=[]) for a, b in _word_spans(prompt)]
    segments = [dict(start=a, end=b, text=prompt[a:b], tokens=[]) for a, b in _segment_spans(prompt)]
    for i, tok in enumerate(tokens):
        tok["index"] = i
        tok["beyond"] = chunk is None and i + 1 >= max_tokens   # + le token de fin
        w = _owner([(x["start"], x["end"]) for x in words], tok["start"], tok["end"], strict=True)
        s = _owner([(x["start"], x["end"]) for x in segments], tok["start"], tok["end"])
        tok["word"], tok["segment"] = w, s
        if w is not None:
            words[w]["tokens"].append(i)
        if s is not None:
            segments[s]["tokens"].append(i)
    total = len(tokens) + 1
    warnings = []
    unknown = sorted({prompt[t["start"]:t["end"]] or "?" for t in tokens if t["unknown"]})
    if unknown:
        warnings.append(("danger", "Caractères inconnus de l'encodeur, ignorés : " + "  ".join(unknown)
                         + "  (emoji, accolades, symboles…)."))
    if WEIGHT_RE.search(prompt):
        warnings.append(("warning", "Syntaxe de poids détectée, par exemple (mot:1.3) ou [mot] : elle n'existe pas "
                                    "ici. Parenthèses, crochets et chiffres sont lus comme du texte. Pour insister, "
                                    "décrivez plus précisément ou répétez autrement."))
    lower = re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", prompt.lower())
    french = [w for w in lower if w in FRENCH_WORDS]
    if len(french) >= 3 and len(french) >= 0.08 * max(len(lower), 1):
        warnings.append(("warning", "Le prompt semble en français. T5 a été entraîné surtout sur de l'anglais : "
                                    "les mots français sont souvent mal compris. Le constructeur ① écrit en "
                                    "anglais."))
    if chunk is None and total > max_tokens:
        warnings.append(("warning", f"{total} tokens : tout est lu, mais au-delà de {max_tokens} (longueur "
                                    "d'entraînement) les éléments de la fin pèsent moins."))
    if chunk:
        parts = -(-len(tokens) // chunk)
        if parts > 1:
            warnings.append(("info", f"Encodeur CLIP (SDXL) : lu en {parts} morceaux de {chunk} tokens, chacun "
                                     "compris séparément."))
    def pieces(word):   # morceaux de lettres (sans l'espace « ▁ » seul ni la ponctuation)
        return sum(1 for i in word["tokens"] if re.search(r"[A-Za-zÀ-ÿ]", tokens[i]["piece"]))

    split = [w for w in words if pieces(w) >= 4 and re.fullmatch(r"[A-Za-zÀ-ÿœ'’]{4,}", w["text"])]
    if split:
        warnings.append(("info", "Mots découpés en nombreux morceaux : " + ", ".join(w["text"] for w in split[:12])
                         + ("…" if len(split) > 12 else "") + ". Souvent compris quand même ; à vérifier si c'est "
                         "un mot rare, un nom propre, une faute de frappe ou un mot d'une autre langue."))
    negative_tokens = tokenize(tokenizer, negative) if negative.strip() else []
    if negative.strip() and not cfg:
        warnings.append(("info", "CFG = 1 : le prompt négatif n'est pas utilisé."))
    if not warnings:
        warnings.append(("ok", "Rien à signaler : tous les mots sont lus."))
    return dict(tokens=tokens, words=words, segments=segments, negative_tokens=negative_tokens, total=total,
                warnings=warnings, chunk=chunk)


# ---------------------------------------------------------------------------------------------------------------
# Carte d'influence
# ---------------------------------------------------------------------------------------------------------------

def group_maps(maps, groups):
    """Cartes par mot ou par élément : somme des cartes de leurs tokens. maps : (tokens, h, w)."""
    out = []
    for g in groups:
        idx = [i for i in g["tokens"] if i < len(maps)]
        out.append(maps[idx].sum(0) if idx else np.zeros(maps.shape[1:], np.float32))
    return np.stack(out) if out else np.zeros((0,) + maps.shape[1:], np.float32)


def shares(group_maps_):
    """Part de l'attention (en %) portée à chaque groupe, sur l'ensemble des groupes."""
    totals = group_maps_.reshape(len(group_maps_), -1).mean(1)
    s = totals.sum()
    return totals / s * 100 if s > 0 else totals


def _colormap(v):
    """Échelle de couleurs sombre → rouge → jaune → blanc (v dans [0, 1])."""
    stops = np.array([[0, 0, 0], [80, 18, 120], [200, 40, 70], [250, 140, 20], [255, 240, 150]], np.float32)
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


def overlay(image, heat, strength=0.75):
    """Image assombrie en niveaux de gris + carte d'influence colorée (normalisée sur son 99e centile)."""
    heat = np.asarray(heat, np.float32)
    top = np.percentile(heat, 99) or heat.max() or 1.0
    small = Image.fromarray((np.clip(heat / top, 0, 1) * 255).astype(np.uint8))
    big = small.resize(image.size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(max(image.width, 1) / 160))
    v = np.asarray(big, np.float32) / 255
    base = np.asarray(image.convert("L").convert("RGB"), np.float32) * 0.45
    col = _colormap(v)
    alpha = (np.clip(v * 1.4, 0, 1) * strength)[..., None]
    return Image.fromarray(np.clip(base * (1 - alpha) + col * alpha, 0, 255).astype(np.uint8))
