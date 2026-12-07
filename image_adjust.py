"""Retouches simples d'une image avant de l'animer : balance des blancs (température, teinte), luminosité,
contraste, gamma, saturation ; et correction automatique d'une dominante de couleur."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, PngImagePlugin

NEUTRAL = {"temperature": 0.0, "tint": 0.0, "brightness": 0.0, "contrast": 0.0, "gamma": 1.0, "saturation": 0.0}

# (libellé, minimum, maximum, pas) pour l'interface
CONTROLS = {
    "temperature": ("Température", -100.0, 100.0, 1.0),
    "tint": ("Teinte", -100.0, 100.0, 1.0),
    "brightness": ("Luminosité", -100.0, 100.0, 1.0),
    "contrast": ("Contraste", -100.0, 100.0, 1.0),
    "gamma": ("Gamma", 0.5, 2.0, 0.01),
    "saturation": ("Saturation", -100.0, 100.0, 1.0),
}

# Balance des blancs : gains par canal. Température > 0 = plus chaud (rouge +, bleu −), < 0 = plus froid ;
# teinte > 0 = plus magenta (vert −), < 0 = plus vert. ±100 = ±30 % sur les canaux concernés.
_WB_STEP = 0.003


def is_neutral(params):
    return all(abs(params.get(k, v) - v) < 1e-6 for k, v in NEUTRAL.items())


def _white_balance(img, temperature, tint):
    gains = (1 + _WB_STEP * temperature, 1 - _WB_STEP * tint, 1 - _WB_STEP * temperature)
    lut = [min(255, max(0, round(i * gain))) for gain in gains for i in range(256)]
    return img.point(lut)


def apply(image, temperature=0.0, tint=0.0, brightness=0.0, contrast=0.0, gamma=1.0, saturation=0.0):
    """Applique les retouches (valeurs en % pour température/teinte/luminosité/contraste/saturation,
    gamma > 1 = plus clair). La balance des blancs passe en premier, sur les couleurs d'origine."""
    img = image.convert("RGB")
    if temperature or tint:
        img = _white_balance(img, temperature, tint)
    if abs(gamma - 1.0) > 1e-6:
        lut = [round(255 * (i / 255) ** (1 / gamma)) for i in range(256)]
        img = img.point(lut * 3)
    if brightness:
        img = ImageEnhance.Brightness(img).enhance(1 + brightness / 100)
    if contrast:
        img = ImageEnhance.Contrast(img).enhance(1 + contrast / 100)
    if saturation:
        img = ImageEnhance.Color(img).enhance(1 + saturation / 100)
    return img


def measure_cast(image):
    """Couleur moyenne (R, G, B) des zones qui devraient être neutres : les 30 % les plus clairs, peu saturés
    (murs, plafond, vêtements blancs ou gris). None si l'image n'en contient presque pas."""
    small = image.convert("RGB")
    small.thumbnail((512, 512))
    a = np.asarray(small, dtype=np.float32)
    lum = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    top = a.max(-1)
    sat = (top - a.min(-1)) / np.maximum(top, 1)
    mask = (lum >= np.percentile(lum, 70)) & (sat < 0.25) & (top < 250)  # sans les zones brûlées
    if mask.mean() < 0.01:
        return None
    return tuple(float(a[..., c][mask].mean()) for c in range(3))


def auto_white_balance(image):
    """Température et teinte qui ramènent les zones neutres de l'image au gris. Renvoie
    {"temperature", "tint"} (bornés à ±100), ou None si l'image n'a pas de zone neutre exploitable."""
    small = image.convert("RGB")
    small.thumbnail((512, 512))
    clamp = lambda v: max(-100.0, min(100.0, v))
    temperature = tint = 0.0
    for _ in range(3):  # les zones neutres se déplacent un peu une fois corrigées : on affine
        cast = measure_cast(_white_balance(small, temperature, tint) if temperature or tint else small)
        if cast is None:
            return None if temperature == tint == 0 else {"temperature": round(temperature), "tint": round(tint)}
        r, g, b = cast
        gray = (r + g + b) / 3
        gain_r, gain_g, gain_b = gray / max(r, 1), gray / max(g, 1), gray / max(b, 1)
        scale = (gain_r + gain_b) / 2  # facteur commun : la luminosité ne change presque pas
        # Gains déjà appliqués × gains mesurés -> nouveaux réglages (même modèle de gains que _white_balance).
        new_r = (1 + _WB_STEP * temperature) * gain_r / scale
        new_g = (1 - _WB_STEP * tint) * gain_g / scale
        new_b = (1 - _WB_STEP * temperature) * gain_b / scale
        common = (new_r + new_b) / 2
        temperature = clamp((new_r - new_b) / (2 * _WB_STEP * common))
        tint = clamp((1 - new_g / common) / _WB_STEP)
    return {"temperature": round(temperature), "tint": round(tint)}


def describe(params):
    parts = []
    for key, (label, *_rest) in CONTROLS.items():
        value = params.get(key, NEUTRAL[key])
        if abs(value - NEUTRAL[key]) > 1e-6:
            parts.append(f"{label.lower()} {value:.2f}" if key == "gamma" else f"{label.lower()} {value:+.0f}")
    return ", ".join(parts) or "aucune"


def save_adjusted(source_path, params, target_path):
    """Enregistre la version retouchée en pleine résolution, en conservant les métadonnées PNG d'origine
    (prompt, seed…) et en y ajoutant les retouches appliquées. Renvoie le chemin enregistré."""
    original = Image.open(source_path)
    meta = PngImagePlugin.PngInfo()
    for key, value in getattr(original, "text", {}).items():
        meta.add_text(key, str(value))
    meta.add_text("retouche", describe(params))
    apply(original, **params).save(target_path, pnginfo=meta)
    return str(target_path)


def save_without_metadata(image, target_path, quality=95):
    """Copie à partager : les pixels seuls, sans aucune métadonnée (texte PNG avec prompt et seed, EXIF, XMP,
    profil). PNG ou JPEG selon l'extension. Renvoie le chemin enregistré."""
    target_path = Path(target_path)
    jpeg = target_path.suffix.lower() in (".jpg", ".jpeg")
    mode = "RGB" if jpeg or image.mode not in ("RGB", "RGBA", "L") else image.mode
    clean = Image.new(mode, image.size)          # image neuve : aucun champ « info » hérité
    clean.paste(image.convert(mode))
    if jpeg:
        clean.save(target_path, "JPEG", quality=quality)
    else:
        clean.save(target_path, "PNG")
    return str(target_path)
