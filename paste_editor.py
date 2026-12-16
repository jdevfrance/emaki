"""Collage d'une partie d'une photo source sur une photo cible, pour l'onglet « ④ Image → Image ».

Deux usages : remplacer une portion de personne de la cible par la portion correspondante de la source (calage
automatique, voir portion_fit.py, puis build_fitted_montage), ou placer librement une partie (build_montage).

1. La partie à prendre est sélectionnée sur la photo source (éditeur de masque, ou détourage automatique).
2. PasteEditor : on la place sur la cible (glisser, molette = taille, Maj+molette ou clic droit = rotation,
   M = miroir, flèches = ajustement fin), avec un réglage d'opacité pour aligner sur la partie remplacée.
3. build_montage : montage en pleine résolution (cible et source à leur vraie taille), couleurs de la partie
   collée rapprochées de la zone qu'elle recouvre, et masque de jonction (partie collée + marge + zone d'ombre)
   prêt pour l'harmonisation dans ④.
4. strength_zones / strength_map : force variable pour cette harmonisation. Le cœur de la partie collée est peu
   redessiné (forme et détails gardés), ses bords et la marge le sont fortement (raccord, lumière ambiante), et un
   anneau autour l'est modérément (ombres de contact, lumière renvoyée), au lieu d'une seule force pour toute la
   zone qui laissait l'effet « copier-coller ».
"""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageFilter, ImageTk

import detourage
from centering import center_window

HELP = ("Glisser : déplacer · Molette : taille · Maj + molette ou clic droit glissé : rotation · M : miroir · "
        "Flèches : ajustement fin (Maj : ×10) · Entrée : valider · Échap : annuler")
GRID_LABELS = {2: "2 × 2", 3: "3 × 3", 4: "4 × 4", 6: "6 × 6"}   # cases de la grille de torsion
GRID_DEFAULT = 3                                                    # comme Photoshop
HELP_TOOLS = {
    "move": HELP,
    "warp": ("Torsion : glisser un point de la grille, ou l'intérieur de la grille pour tordre la zone · "
             "Grille : plus de points pour un réglage plus local · Ctrl+Z : annuler · Entrée : valider"),
    "erase": ("Gommer : clic gauche glissé efface, clic droit glissé restaure · Molette : taille du pinceau · "
              "Ctrl+Z : annuler le dernier coup · Entrée : valider"),
}


# --- retouches de la partie (torsion, gomme) ----------------------------------------------------------------
# Définies dans le repère de la partie elle-même (pixels de la copie de travail) : elles suivent la partie quand on
# la déplace, la tourne ou la met en miroir, et se reportent sur la partie pleine résolution (même cadrage, à une
# échelle près) avant le montage. dx, dy : déplacement « à rebours » (pixel de sortie p <- base(p + d(p))) ;
# erase : 1 = gardé, 0 = gommé, dans le repère de la base (la gomme suit donc les pixels déformés).
def _bilinear(arr, x, y):
    """Lecture bilinéaire de `arr` (H×W ou H×W×C) aux positions flottantes x, y (bornées au bord)."""
    h, w = arr.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    if arr.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bottom = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


# --- torsion (grille façon Photoshop) ------------------------------------------------------------------------
# Une grille de (n + 1) × (n + 1) points posée sur la partie (sans sa marge). Chaque point peut être déplacé ; la
# surface qui passe par les points (spline de Catmull-Rom, interpolante : chaque pixel sous un point le suit
# exactement) donne le déplacement « vers l'avant » D(q) des pixels de la base. Le champ « à rebours » dx, dy utilisé
# par apply_edits s'en déduit en inversant q + D(q) = p (point fixe amorti), sur une grille réduite puis agrandie :
# la torsion est lisse, le champ réduit suffit. Au-delà de la grille, le déplacement du bord est prolongé.
def _cr_weights(t, n):
    """Poids des n + 1 points d'une ligne de grille aux paramètres t (0..n) : Catmull-Rom, points fictifs aux bouts
    prolongés en ligne droite (grille au repos reproduite exactement)."""
    t = np.clip(np.asarray(t, np.float64).ravel(), 0, n)
    i = np.minimum(np.floor(t).astype(np.int64), n - 1)
    s = t - i
    w = np.zeros((t.size, n + 3))
    rows = np.arange(t.size)
    for k, b in enumerate(((-s ** 3 + 2 * s ** 2 - s) / 2, (3 * s ** 3 - 5 * s ** 2 + 2) / 2,
                           (-3 * s ** 3 + 4 * s ** 2 + s) / 2, (s ** 3 - s ** 2) / 2)):
        np.add.at(w, (rows, i + k), b)                 # colonne c <-> point c - 1
    out = w[:, 1:n + 2].copy()
    out[:, 0] += 2 * w[:, 0]                           # P(-1) = 2 P(0) - P(1)
    out[:, 1] -= w[:, 0]
    out[:, n] += 2 * w[:, n + 2]                       # P(n + 1) = 2 P(n) - P(n - 1)
    out[:, n - 1] -= w[:, n + 2]
    return out


def mesh_rest(box, n):
    """Grille au repos sur la boîte x0, y0, x1, y1 : tableau (n + 1, n + 1, 2) [ligne, colonne, (x, y)]."""
    x0, y0, x1, y1 = box
    xx, yy = np.meshgrid(np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1))
    return np.stack([xx, yy], -1)


def mesh_params(box, n, x, y):
    x0, y0, x1, y1 = box
    return (np.asarray(x, np.float64) - x0) / max(1e-6, x1 - x0) * n, \
        (np.asarray(y, np.float64) - y0) / max(1e-6, y1 - y0) * n


def mesh_displacement(mesh, box, n, qx, qy):
    """Déplacement vers l'avant D(q) aux points de la base qx, qy (mêmes formes)."""
    qx, qy = np.asarray(qx, np.float64), np.asarray(qy, np.float64)
    u, v = mesh_params(box, n, qx, qy)
    wx, wy = _cr_weights(u, n), _cr_weights(v, n)
    g = mesh - mesh_rest(box, n)
    dx = np.einsum("mj,ji,mi->m", wy, g[..., 0], wx).reshape(qx.shape)
    dy = np.einsum("mj,ji,mi->m", wy, g[..., 1], wx).reshape(qx.shape)
    return dx, dy


def _interp_matrix(n_out, n_in):
    """Matrice (n_out, n_in) d'interpolation linéaire, bords alignés."""
    a = np.zeros((n_out, n_in), np.float32)
    if n_in == 1:
        a[:, 0] = 1
        return a
    pos = np.arange(n_out) * (n_in - 1) / max(1, n_out - 1)
    i0 = np.minimum(np.floor(pos).astype(np.int64), n_in - 2)
    f = (pos - i0).astype(np.float32)
    rows = np.arange(n_out)
    a[rows, i0] = 1 - f
    a[rows, i0 + 1] += f
    return a


def mesh_fields(mesh, box, n, size, low=160, iterations=30):
    """Champ à rebours dx, dy (taille `size` = w, h) de la torsion : la sortie en p montre la base en p + d(p)."""
    w, h = size
    if not np.any(np.abs(mesh - mesh_rest(box, n)) > 1e-9):
        return np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    lw, lh = min(w, max(16, min(low, -(-w // 4)))), min(h, max(16, min(low, -(-h // 4))))
    px, py = np.meshgrid(np.linspace(0, w - 1, lw), np.linspace(0, h - 1, lh))
    qx, qy = px.copy(), py.copy()
    for k in range(iterations):                      # q + D(q) = p ; amorti : torsions fortes comprises
        dx, dy = mesh_displacement(mesh, box, n, qx, qy)
        step = 1.0 if k < 4 else 0.7
        qx += step * (px - dx - qx)
        qy += step * (py - dy - qy)
    ax, ay = _interp_matrix(w, lw), _interp_matrix(h, lh)
    fx = ay @ (qx - px).astype(np.float32) @ ax.T
    fy = ay @ (qy - py).astype(np.float32) @ ax.T
    return fx.astype(np.float32), fy.astype(np.float32)


def _remap(arr, mx, my):
    """Lecture bilinéaire de `arr` aux positions mx, my (OpenCV si présent, bords prolongés)."""
    mx, my = np.asarray(mx, np.float32), np.asarray(my, np.float32)
    try:
        import cv2
        out = cv2.remap(np.ascontiguousarray(arr, np.float32), np.ascontiguousarray(mx),
                        np.ascontiguousarray(my), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if isinstance(out, np.ndarray) and out.shape == mx.shape + arr.shape[2:]:
            return out
    except Exception:   # OpenCV absent ou carte refusée : lecture numpy
        pass
    return _bilinear(arr, mx, my)


def edits_empty(edits) -> bool:
    return (edits is None or (not np.any(edits["dx"]) and not np.any(edits["dy"])
                              and bool(np.all(edits["erase"] >= 0.999))))


def apply_edits(part: Image.Image, edits) -> Image.Image:
    """Retouches de l'éditeur (torsion, gomme) appliquées à la partie RGBA `part`, de même cadrage que la partie
    de l'éditeur à une échelle près (pleine résolution : champs agrandis, déplacements mis à l'échelle)."""
    if edits_empty(edits):
        return part
    w0, h0 = edits["size"]
    pw, ph = edits.get("pad", (0, 0))
    if pw or ph:   # même marge transparente que dans l'éditeur (pixels poussés au-delà du bord), à l'échelle
        fw, fh = round(pw * part.width / max(1, w0 - 2 * pw)), round(ph * part.height / max(1, h0 - 2 * ph))
        padded = Image.new("RGBA", (part.width + 2 * fw, part.height + 2 * fh), (0, 0, 0, 0))
        padded.paste(part.convert("RGBA"), (fw, fh))
        part = padded
    w, h = part.size
    sx, sy = w / w0, h / h0
    def grow(a):
        if (w, h) == (w0, h0):
            return a.astype(np.float32)
        img = Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(img, np.float32)
    dx, dy = grow(edits["dx"]) * sx, grow(edits["dy"]) * sy
    base = np.asarray(part.convert("RGBA"), np.float32)
    base = base.copy()
    base[..., 3] *= grow(edits["erase"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = _remap(base, xx + dx, yy + dy)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGBA")


def cut_out(image: Image.Image, mask: Image.Image, soften: float = 1.5) -> Image.Image:
    """Partie sélectionnée en RGBA, recadrée sur la sélection (bord adouci de `soften` px)."""
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.BILINEAR)
    if soften > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(soften))
    box = mask.point(lambda v: 255 if v > 8 else 0).getbbox()
    if not box:
        raise ValueError("La sélection de la photo source est vide.")
    part = image.crop(box).convert("RGBA")
    part.putalpha(mask.crop(box))
    return part


def transform_part(part: Image.Image, scale: float, angle: float, flip: bool) -> Image.Image:
    if flip:
        part = part.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    size = (max(1, round(part.width * scale)), max(1, round(part.height * scale)))
    part = part.resize(size, Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC)
    if angle:
        part = part.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    return part


def paste_centered(base: Image.Image, part: Image.Image, cx: float, cy: float) -> Image.Image:
    out = base.copy()
    out.paste(part, (round(cx - part.width / 2), round(cy - part.height / 2)), part)
    return out


def match_colours(part: Image.Image, target: Image.Image, cx, cy, strength=0.7) -> Image.Image:
    """Moyenne et écart type par canal de la partie collée rapprochés de ceux de la zone qu'elle recouvre sur la
    cible (même éclairage, même peau). `strength` : 0 = aucun changement, 1 = correspondance complète."""
    arr = np.asarray(part, np.float32)
    alpha = arr[..., 3] > 128
    if alpha.sum() < 50:
        return part
    left, top = round(cx - part.width / 2), round(cy - part.height / 2)
    canvas = Image.new("RGB", part.size)
    canvas.paste(target.crop((left, top, left + part.width, top + part.height)), (0, 0))
    under = np.asarray(canvas, np.float32)
    inside = (alpha & (under.sum(-1) > 0))   # pixels de la cible réellement recouverts
    if inside.sum() < 50:
        return part
    rgb = arr[..., :3]
    src_mean, src_std = rgb[alpha].mean(0), rgb[alpha].std(0) + 1e-3
    dst_mean, dst_std = under[inside].mean(0), under[inside].std(0) + 1e-3
    matched = (rgb - src_mean) / src_std * dst_std + dst_mean
    rgb = rgb + (matched - rgb) * strength
    arr[..., :3] = np.clip(rgb, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def _norm_blur(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Flou gaussien pondéré (normalisé) : seuls les pixels de poids > 0 comptent, pas de halo au bord. Grand
    flou calculé sur une version réduite puis agrandie (basse fréquence : aucune perte, et rapide en 40 Mpx)."""
    from scipy.ndimage import gaussian_filter

    h, w = values.shape
    k = max(1.0, sigma / 6.0)
    if k > 1.5:
        small = (max(4, round(w / k)), max(4, round(h / k)))
        shrink = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize(small, Image.Resampling.BOX),  # noqa: E731
                                      np.float32)
        num = gaussian_filter(shrink(values * weight), sigma / k, mode="nearest")
        den = gaussian_filter(shrink(weight), sigma / k, mode="nearest")
        grow = lambda a: np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BILINEAR), np.float32)  # noqa: E731
        num, den = grow(num), grow(den)
    else:
        num = gaussian_filter(values * weight, sigma, mode="nearest")
        den = gaussian_filter(weight, sigma, mode="nearest")
    return num / np.maximum(den, 1e-4), den


def relight_from_destination(part: Image.Image, target: Image.Image, dst_zone: Image.Image, cx, cy,
                             sigma_ratio=0.08, strength=1.0) -> Image.Image:
    """La partie collée garde ses détails fins et reçoit le modelé lumineux à grande échelle (direction de la
    lumière, dégradés, ombres larges) de la portion de la cible qu'elle recouvre.

    Séparation de fréquences sur la luminance : luminance basse fréquence de la cible / celle de la partie,
    appliquée en facteur à la partie (teinte et détail conservés). `dst_zone` : portion cible (« L », taille de
    `target`). Flou de `sigma_ratio` × la taille de la partie : assez large pour la lumière, pas pour recopier
    les muscles de la personne d'origine."""
    arr = np.asarray(part, np.float32)
    alpha = arr[..., 3] / 255.0
    if (alpha > 0.5).sum() < 50:
        return part
    left, top = round(cx - part.width / 2), round(cy - part.height / 2)
    box = (left, top, left + part.width, top + part.height)
    under = np.asarray(_crop_padded(target.convert("RGB"), box), np.float32)
    zone = np.asarray(_crop_padded(dst_zone.convert("L"), box), np.float32) / 255.0
    lum = lambda a: a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114  # noqa: E731
    sigma = max(2.0, sigma_ratio * max(part.size))
    low_src, _ = _norm_blur(lum(arr[..., :3]) + 1.0, alpha, sigma)
    w_dst = alpha * zone
    low_dst, cover = _norm_blur(lum(under) + 1.0, w_dst, sigma)
    ratio = np.clip(low_dst / np.maximum(low_src, 1.0), 0.25, 4.0)
    # là où la cible n'apporte pas d'information (hors de sa portion), facteur ramené vers 1 en douceur
    trust = np.clip(cover / max(float(cover.max()), 1e-4) * 3.0, 0.0, 1.0)
    factor = (1.0 + (ratio - 1.0) * trust) ** strength
    arr[..., :3] = np.clip(arr[..., :3] * factor[..., None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


LIGHT_MODES = {"full": "complète (peau sur peau)", "relative": "relative (vêtement, accessoire)", "none": "aucune"}


def _robust_plane(u, v, values, weight, iterations=4):
    """Plan values ≈ a·u + b·v + c ajusté par moindres carrés pondérés, rendus robustes (poids de Cauchy) :
    les détails du contenu (un short sombre, un motif) pèsent peu face à la tendance générale de la lumière."""
    w = weight.astype(np.float64).copy()
    design = np.stack([u, v, np.ones_like(u)], 1).astype(np.float64)
    coef = np.zeros(3)
    for _ in range(iterations):
        sw = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(design * sw, values * sw[:, 0], rcond=None)
        res = values - design @ coef
        scale = 1.4826 * np.median(np.abs(res[w > 0])) + 1e-6
        w = weight / (1.0 + (res / (2.0 * scale)) ** 2)
    return coef


def relight_relative(part: Image.Image, target: Image.Image, cx, cy, ring_ratio=0.15, strength=1.0,
                     max_gain=0.35) -> Image.Image:
    """Lumière relative : la partie garde sa luminosité propre (un kilt clair reste clair) et ne prend que la
    DIRECTION de la lumière de la cible.

    La direction est estimée par un plan de luminance (log), ajusté de façon robuste sur la zone recouverte et
    ses abords dans la cible ; celui de la partie est retiré, celui de la cible appliqué, centré (niveau moyen
    inchangé) et borné (±`max_gain` en log, environ ±40 %)."""
    arr = np.asarray(part, np.float32)
    alpha = arr[..., 3] / 255.0
    if (alpha > 0.5).sum() < 50:
        return part
    h, w = alpha.shape
    side = max(w, h)
    step = max(1, side // 256)
    ring = ring_ratio * side
    lum = lambda a: np.log(a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114 + 8.0)  # noqa: E731
    # plan de la partie (sa propre lumière, à retirer)
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    a_s = alpha[::step, ::step]
    keep = a_s > 0.5
    u, v = (xs - w / 2) / side, (ys - h / 2) / side
    src_coef = _robust_plane(u[keep], v[keep], lum(arr[::step, ::step, :3])[keep], np.ones(keep.sum()))
    # plan de la cible : zone recouverte (poids 1) et abords (poids 0,5), sur une emprise élargie
    pad = int(ring)
    left, top = round(cx - w / 2) - pad, round(cy - h / 2) - pad
    box = (left, top, left + w + 2 * pad, top + h + 2 * pad)
    under = np.asarray(_crop_padded(target.convert("RGB"), box), np.float32)
    inside = np.zeros(under.shape[:2], np.float32)
    inside[pad:pad + h, pad:pad + w] = alpha
    near = np.asarray(Image.fromarray((inside * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(max(1.0, ring / 2))), np.float32) / 255.0
    valid = np.asarray(_crop_padded(Image.new("L", target.size, 255), box), np.float32) / 255.0  # hors image : 0
    weight = np.maximum(inside, 0.5 * (near > 0.02)) * valid
    ys2, xs2 = np.mgrid[0:under.shape[0]:step, 0:under.shape[1]:step]
    wt = weight[::step, ::step]
    sel = wt > 0
    u2, v2 = (xs2 - pad - w / 2) / side, (ys2 - pad - h / 2) / side
    dst_coef = _robust_plane(u2[sel], v2[sel], lum(under[::step, ::step])[sel], wt[sel])
    # correction : plan cible − plan partie, centré sur la partie, borné
    yy, xx = np.mgrid[0:h, 0:w]
    uu, vv = (xx - w / 2) / side, (yy - h / 2) / side
    delta = (dst_coef[0] - src_coef[0]) * uu + (dst_coef[1] - src_coef[1]) * vv
    delta -= (delta * alpha).sum() / max(alpha.sum(), 1e-6)
    delta = np.clip(delta * strength, -max_gain, max_gain)
    arr[..., :3] = np.clip(arr[..., :3] * np.exp(delta)[..., None], 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def apply_light(part, target, zone, cx, cy, mode):
    """mode « full » : luminosité et lumière de la zone remplacée (peau sur peau) ; « relative » : direction de la
    lumière seulement ; « none » : rien. Sans portion de destination, « full » devient « relative »."""
    if mode == "full" and zone is not None:
        return relight_from_destination(part, target, zone, cx, cy)
    if mode in ("full", "relative"):
        return relight_relative(part, target, cx, cy)
    return part


def _crop_padded(image: Image.Image, box):
    """Recadrage qui accepte une zone débordant de l'image (complétée en noir / zéro)."""
    canvas = Image.new(image.mode, (box[2] - box[0], box[3] - box[1]))
    canvas.paste(image.crop(box), (0, 0))
    return canvas


# --- force variable (harmonisation du collage) -------------------------------------------------------------
EDGE_RATIO = 0.02     # bande des bords, de chaque côté du contour (part du grand côté de l'image)
SHADOW_RATIO = 0.05   # anneau d'ombre autour de la zone (part du grand côté)
ZONES_SIZE = 1024     # zones calculées sur une copie réduite (rapide même pour une photo de 40 Mpx)
DEFAULT_STRENGTHS = dict(core=0.35, edge=0.8, shadow=0.5)


def _erode(mask: Image.Image, px: float) -> Image.Image:
    """Masque binaire rétréci d'environ `px` pixels (élargissement de l'extérieur)."""
    from PIL import ImageOps
    return ImageOps.invert(dilate(ImageOps.invert(mask), px))


def strength_zones(element: Image.Image, zone: Image.Image):
    """Zones de la force variable, à partir de la partie collée (`element`, alpha « L ») et de la zone de jonction
    (`zone`, « L », partie collée + marge, portion remplacée comprise). Renvoie (zone élargie de l'anneau d'ombre,
    pleine résolution, « L » binaire : le nouveau masque ; zones réduites « RGB » : R = cœur, G = bords, B = ombres).
    Pour une partie fine (bretelle, bras), la bande des bords est réduite pour garder un cœur."""
    full = element.size
    factor = max(1.0, max(full) / ZONES_SIZE)
    small = (max(1, round(full[0] / factor)), max(1, round(full[1] / factor)))
    elem = element.convert("L").resize(small, Image.Resampling.BILINEAR).point(lambda v: 255 if v > 64 else 0)
    z = np.maximum(np.asarray(zone.convert("L").resize(small, Image.Resampling.BILINEAR)) > 127,
                   np.asarray(elem) > 127)
    zone_small = Image.fromarray(z.astype(np.uint8) * 255)
    band = max(2.0, max(small) * EDGE_RATIO)
    area = (np.asarray(elem) > 127).sum()
    core = _erode(elem, band)
    while area and (np.asarray(core) > 127).sum() < 0.4 * area and band > 2:   # partie fine : bande réduite
        band = max(2.0, band / 2)
        core = _erode(elem, band)
    ext = dilate(zone_small, max(band + 2, max(small) * SHADOW_RATIO))
    c, zz, e = (np.asarray(im) > 127 for im in (core, zone_small, ext))
    edge = zz & ~c
    shadow = e & ~zz
    zones = Image.merge("RGB", [Image.fromarray(a.astype(np.uint8) * 255) for a in (c, edge, shadow)])
    mask = ext.resize(full, Image.Resampling.BILINEAR).point(lambda v: 255 if v > 127 else 0)
    return mask, zones


def strength_map(zones: Image.Image, core=0.35, edge=0.8, shadow=0.5, size=None) -> Image.Image:
    """Carte de force (« L », 255 = 1,0) : cœur, bords et ombres à leur force, transitions adoucies. À la taille
    des zones, ou `size`."""
    r, g, b = (np.asarray(ch, dtype=np.float32) / 255 for ch in zones.convert("RGB").split())
    hard = core * r + edge * g + shadow * b   # zones disjointes
    img = Image.fromarray(np.clip(hard * 255, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(max(1.0, max(zones.size) * 0.008)))
    return img.resize(size, Image.Resampling.BILINEAR) if size and tuple(size) != zones.size else img


def build_montage(target_path, source_path, source_mask, placement, out_dir, harmonize=True, margin_ratio=0.02,
                  light="relative"):
    """Montage pleine résolution.

    placement : dict(cx, cy, scale, angle, flip) en coordonnées de la copie de travail de la cible, la partie
    étant mesurée sur la copie de travail de la source. Renvoie (chemin du montage, masque de jonction « L » à la
    taille du montage : blanc = partie collée + marge + anneau d'ombre, la zone à harmoniser dans ④ ; zones de la
    force variable, voir strength_zones)."""
    target = detourage.open_rgb(target_path)
    source = detourage.open_rgb(source_path)
    _, t_factor = detourage.working_copy(target)
    _, s_factor = detourage.working_copy(source)
    part = cut_out(source, source_mask, soften=1.5 * s_factor)
    part = apply_edits(part, placement.get("edits"))   # torsion et gomme de l'éditeur
    scale = placement["scale"] * t_factor / s_factor   # échelle travail -> échelle pleine résolution
    part = transform_part(part, scale, placement["angle"], placement["flip"])
    cx, cy = placement["cx"] * t_factor, placement["cy"] * t_factor
    if harmonize:
        part = match_colours(part, target, cx, cy)
    part = apply_light(part, target, None, cx, cy, light)
    montage = paste_centered(target, part, cx, cy)
    # masque de jonction : la partie collée élargie d'une marge (couture, ombres, raccord de peau)
    alpha = Image.new("L", target.size, 0)
    alpha.paste(part.getchannel("A"), (round(cx - part.width / 2), round(cy - part.height / 2)))
    margin = max(3, round(max(target.size) * margin_ratio))
    seam = dilate(alpha.point(lambda v: 255 if v > 64 else 0), margin)
    seam, zones = strength_zones(alpha, seam)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"montage_{time.strftime('%Y%m%d-%H%M%S')}.png"
    montage.save(out, compress_level=4)
    return str(out), seam, zones


def build_fitted_montage(target_path, source_path, src_mask, dst_mask, fit, placement, out_dir, harmonize=True,
                         margin_ratio=0.02, log=print, light="full", keep_shape=False):
    """Montage pleine résolution d'une portion source calée sur une portion cible (portion_fit.fit_portions).

    src_mask / dst_mask : masques de travail (source / cible). placement : réglage fin de l'éditeur, relatif à la
    portion calée (cx, cy en travail cible, scale, angle, flip). light : « full » / « relative » / « none ».
    keep_shape : pas de déformation du contour ni de découpe sur la portion cible (vêtements : coupe et plis
    gardés). Renvoie (chemin du montage, masque de jonction : portion cible ∪ portion collée, élargies, avec
    l'anneau d'ombre ; zones de la force variable)."""
    import portion_fit

    target = detourage.open_rgb(target_path)
    source = detourage.open_rgb(source_path)
    _, t_factor = detourage.working_copy(target)
    _, s_factor = detourage.working_copy(source)
    log(f"Ré-échantillonnage de la portion source en pleine résolution ({target.width}×{target.height})")
    if keep_shape:
        fit = dict(fit, field=None)
    part, _ = portion_fit.warp_portion(source, src_mask, s_factor, fit, dst_mask, t_factor, target.size,
                                       clip=not keep_shape)
    if not edits_empty(placement.get("edits")):
        log("Retouches de l'éditeur (torsion, gomme) en pleine résolution")
        part = apply_edits(part, placement["edits"])
    part = transform_part(part, placement["scale"], placement["angle"], placement["flip"])
    cx, cy = placement["cx"] * t_factor, placement["cy"] * t_factor
    dst_full = dst_mask.convert("L").resize(target.size, Image.Resampling.BILINEAR)
    if harmonize:
        part = match_colours(part, target, cx, cy)
    if light != "none":
        log(f"Lumière de la destination : {LIGHT_MODES.get(light, light)}")
    part = apply_light(part, target, dst_full, cx, cy, light)
    montage = paste_centered(target, part, cx, cy)
    alpha = Image.new("L", target.size, 0)
    alpha.paste(part.getchannel("A"), (round(cx - part.width / 2), round(cy - part.height / 2)))
    zone = Image.fromarray(np.maximum(np.asarray(alpha) > 64, np.asarray(dst_full) > 127).astype(np.uint8) * 255)
    seam = dilate(zone, max(3, round(max(target.size) * margin_ratio)))
    log("Zones de la force variable (cœur, bords, ombres)")
    seam, zones = strength_zones(alpha, seam)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"montage_{time.strftime('%Y%m%d-%H%M%S')}.png"
    log("Enregistrement du montage")
    montage.save(out, compress_level=4)
    return str(out), seam, zones


def dilate(mask: Image.Image, px: float) -> Image.Image:
    """Masque binaire élargi d'environ `px` pixels. Calculé sur une copie réduite (flou puis seuil) : rapide même
    sur une photo de 40 Mpx, là où un filtre max de cette taille serait très lent."""
    factor = max(1.0, max(mask.size) / 1024)
    small = mask.resize((max(1, round(mask.width / factor)), max(1, round(mask.height / factor))),
                        Image.Resampling.BILINEAR)
    r = max(1.0, px / factor)
    grown = small.filter(ImageFilter.GaussianBlur(r / 2)).point(lambda v: 255 if v > 6 else 0)
    return grown.resize(mask.size, Image.Resampling.BILINEAR).point(lambda v: 255 if v > 127 else 0)


class PasteEditor(tk.Toplevel):
    """Placement de la partie découpée sur la cible (copies de travail). on_done(placement | None)."""

    def __init__(self, parent, target: Image.Image, part: Image.Image, on_done=None, colors=None, harmonize=True,
                 start=None, outline=None, title=None, shape_options=None, light=None):
        super().__init__(parent)
        colors = colors or {}
        self.title(title or "Collage — placer la partie sur la photo cible")
        self.configure(bg=colors.get("BG", "#1e1f22"))
        self.transient(parent.winfo_toplevel())
        try:
            self.state("zoomed")
        except tk.TclError:   # sans plein écran fenêtré (hors Windows) : centrée sur l'écran
            center_window(self, 1400, 900)
        self.target, self.part, self.on_done = target, part, on_done
        self.shown_target = target
        if outline is not None:   # portion cible teintée : on voit ce que la partie doit recouvrir
            zone = outline.convert("L").resize(target.size, Image.Resampling.BILINEAR).point(lambda v: 90 if v > 127 else 0)
            tint = Image.new("RGB", target.size, colors.get("ACCENT", "#3b82f6"))
            self.shown_target = Image.composite(tint, target, zone)
        if start is not None:
            self.p = dict(cx=start["cx"], cy=start["cy"], scale=1.0, angle=0.0, flip=False)
        else:
            rel = max(target.size) / max(1, max(part.size)) * 0.5   # départ : la moitié de la cible
            self.p = dict(cx=target.width / 2, cy=target.height / 2, scale=min(1.0, rel), angle=0.0, flip=False)
        self.opacity = tk.DoubleVar(value=1.0)
        self.harmonize = tk.BooleanVar(value=harmonize)
        self.zone = outline.convert("L").resize(target.size, Image.Resampling.BILINEAR) if outline is not None else None
        # lumière : complète par défaut en mode calé (peau sur peau), relative en placement libre (vêtement)
        self.light = tk.StringVar(value=LIGHT_MODES[light or ("full" if self.zone is not None else "relative")])
        # « Garder la forme » : variantes de la partie calée sans / avec déformation du contour
        self.shape_options = shape_options
        self.keep_shape = tk.BooleanVar(value=False)
        self._dragging = False
        self._drag = None
        self._job = None
        self._cache = None   # (scale, angle, flip, display) -> partie transformée à l'échelle d'affichage
        self.tool = tk.StringVar(value="move")   # move : placer ; warp : torsion ; erase : gommer
        self.grid_n = tk.StringVar(value=GRID_LABELS[GRID_DEFAULT])
        self.brush = 40.0                        # rayon du pinceau, en pixels d'écran
        self._version = 0
        self._init_edits(self.part)

        bar = ttk.Frame(self, padding=(12, 8, 12, 2))
        bar.pack(side="top", fill="x")
        self.help = ttk.Label(bar, text=HELP)
        self.help.pack(side="left")
        ttk.Button(bar, text="Valider", style="Accent.TButton", command=self._ok).pack(side="right")
        ttk.Button(bar, text="Annuler", command=self._cancel).pack(side="right", padx=(0, 8))
        opts = ttk.Frame(self, padding=(12, 2, 12, 6))
        opts.pack(side="top", fill="x")
        ttk.Label(opts, text="Lumière de la destination :").pack(side="left")
        light_box = ttk.Combobox(opts, textvariable=self.light, values=list(LIGHT_MODES.values()), state="readonly",
                                 width=30)
        light_box.pack(side="left", padx=(6, 16))
        light_box.bind("<<ComboboxSelected>>", lambda e: self._schedule())
        ttk.Checkbutton(opts, text="Rapprocher les couleurs", variable=self.harmonize,
                        command=self._schedule).pack(side="left", padx=(0, 16))
        if self.shape_options:
            ttk.Checkbutton(opts, text="Garder la forme (sans déformation du contour)", variable=self.keep_shape,
                            command=self._toggle_shape).pack(side="left", padx=(0, 16))
        ttk.Button(opts, text="Miroir (M)", command=self._flip).pack(side="left", padx=(0, 16))
        ttk.Label(opts, text="Opacité (aperçu)").pack(side="left", padx=(0, 6))
        ttk.Scale(opts, from_=0.2, to=1.0, variable=self.opacity, length=140,
                  command=lambda v: self._schedule()).pack(side="left")
        tools = ttk.Frame(self, padding=(12, 0, 12, 6))
        tools.pack(side="top", fill="x")
        ttk.Label(tools, text="Outil :").pack(side="left")
        for value, label in (("move", "✥ Placer"), ("warp", "⌗ Torsion"), ("erase", "⌫ Gommer")):
            ttk.Radiobutton(tools, text=label, value=value, variable=self.tool,
                            command=self._tool_changed).pack(side="left", padx=(8, 0))
        ttk.Label(tools, text="Grille :").pack(side="left", padx=(16, 0))
        grid_box = ttk.Combobox(tools, textvariable=self.grid_n, values=list(GRID_LABELS.values()),
                                state="readonly", width=6)
        grid_box.pack(side="left", padx=(6, 0))
        grid_box.bind("<<ComboboxSelected>>", lambda e: self._grid_changed())
        self.undo_btn = ttk.Button(tools, text="↶ Annuler (Ctrl+Z)", command=self._undo_edit, state="disabled")
        self.undo_btn.pack(side="left", padx=(16, 0))
        self.reset_btn = ttk.Button(tools, text="Effacer les retouches", command=self._reset_edits,
                                    state="disabled")
        self.reset_btn.pack(side="left", padx=(8, 0))
        self.brush_info = ttk.Label(tools, text="")
        self.brush_info.pack(side="left", padx=(16, 0))
        self.info = ttk.Label(self, text="", padding=(12, 0, 12, 6))
        self.info.pack(side="top", fill="x")
        self.canvas = tk.Canvas(self, bg=colors.get("PLAYER_BG", "#141517"), highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        c = self.canvas
        c.bind("<Configure>", lambda e: self._schedule())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._move)
        c.bind("<ButtonPress-3>", self._press_rot)
        c.bind("<B3-Motion>", self._rotate_drag)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<ButtonRelease-3>", self._release)
        c.bind("<Motion>", self._hover)
        c.bind("<Leave>", lambda e: (setattr(self, "_mouse", None), self.canvas.delete("brush")))
        c.bind("<MouseWheel>", self._wheel)                  # Windows
        c.bind("<Button-4>", lambda e: self._zoom(1.05))     # Linux
        c.bind("<Button-5>", lambda e: self._zoom(1 / 1.05))
        self.bind("<KeyPress-m>", lambda e: self._flip())
        self.bind("<KeyPress-M>", lambda e: self._flip())
        for key, d in (("Left", (-1, 0)), ("Right", (1, 0)), ("Up", (0, -1)), ("Down", (0, 1))):
            self.bind(f"<{key}>", lambda e, d=d: self._nudge(d, 1))
            self.bind(f"<Shift-{key}>", lambda e, d=d: self._nudge(d, 10))
        self.bind("<Control-z>", lambda e: self._undo_edit())
        self.bind("<Control-Z>", lambda e: self._undo_edit())
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.focus_set()
        self.grab_set()

    # --- vue ---
    def _view(self):
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        d = min(cw / self.target.width, ch / self.target.height)
        ox, oy = (cw - self.target.width * d) / 2, (ch - self.target.height * d) / 2
        return d, ox, oy

    def _schedule(self):
        if self._job is None:
            self._job = self.after(15, self._render)

    def _render(self):
        self._job = None
        d, ox, oy = self._view()
        size = (max(1, round(self.target.width * d)), max(1, round(self.target.height * d)))
        if getattr(self, "_sized", (None,))[0] != size:   # images à la taille d'affichage, gardées en cache
            self._sized = (size, self.shown_target.resize(size, Image.Resampling.BILINEAR),
                           self.target.resize(size, Image.Resampling.BILINEAR),
                           self.zone.resize(size, Image.Resampling.BILINEAR) if self.zone is not None else None)
        base, plain, zone = self._sized[1:]
        key = (round(self.p["scale"], 4), round(self.p["angle"], 2), self.p["flip"], round(d, 4), self._version)
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, transform_part(self.part, self.p["scale"] * d, self.p["angle"], self.p["flip"]))
        part = self._cache[1]
        if not self._dragging:   # aperçu fidèle au montage (suspendu pendant le glisser, pour la fluidité)
            cx, cy = self.p["cx"] * d, self.p["cy"] * d
            if self.harmonize.get():
                part = match_colours(part, plain, cx, cy)
            part = apply_light(part, plain, zone, cx, cy, self._light_mode())
        if self.opacity.get() < 0.999:
            a = part.getchannel("A").point(lambda v: int(v * self.opacity.get()))
            part = part.copy()
            part.putalpha(a)
        shown = paste_centered(base, part, self.p["cx"] * d, self.p["cy"] * d)
        self._photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self._photo)
        self._draw_mesh()
        self._draw_brush()
        self.info.configure(text=f"Taille {self.p['scale'] * 100:.0f} %  ·  rotation {self.p['angle']:.1f}°  ·  "
                                 f"{'miroir' if self.p['flip'] else 'sens normal'}  ·  centre "
                                 f"{self.p['cx']:.0f}, {self.p['cy']:.0f}")

    # --- interactions ---
    def _to_image(self, x, y):
        d, ox, oy = self._view()
        return (x - ox) / d, (y - oy) / d

    def _press(self, e):
        if self.tool.get() != "move":
            self._stroke_start(e, restore=False)
            return
        self._drag = (e.x, e.y, self.p["cx"], self.p["cy"])
        self._dragging = True

    def _release(self, e):
        self._drag = None
        if self._stroke and self._stroke.get("mesh0") is not None:
            self._stroke = None
            self._dragging = False
            self._apply_mesh()   # torsion définitive (dernier mouvement compris)
            return
        self._stroke = None
        self._dragging = False
        self._schedule()

    def _move(self, e):
        if self.tool.get() != "move":
            self._stroke_move(e)
            return
        if not self._drag:
            return
        d, _, _ = self._view()
        x0, y0, cx, cy = self._drag
        self.p["cx"], self.p["cy"] = cx + (e.x - x0) / d, cy + (e.y - y0) / d
        self._schedule()

    def _press_rot(self, e):
        if self.tool.get() == "erase":   # gomme : clic droit = restaurer
            self._stroke_start(e, restore=True)
            return
        if self.tool.get() != "move":
            return
        self._drag = (e.x, e.y, self.p["angle"], None)
        self._dragging = True

    def _rotate_drag(self, e):
        if self.tool.get() == "erase":
            self._stroke_move(e)
            return
        if not self._drag:
            return
        x0, _, angle, _ = self._drag
        self.p["angle"] = angle - (e.x - x0) * 0.3
        self._schedule()

    def _wheel(self, e):
        step = 1 if e.delta > 0 else -1
        if self.tool.get() == "warp":
            return
        if self.tool.get() != "move":   # gomme : taille du pinceau
            self._brush_size(1.1 if step > 0 else 1 / 1.1, e)
            return
        if e.state & 0x0001:   # Maj : rotation
            self.p["angle"] += step * 1.0
            self._schedule()
        else:
            self._zoom(1.05 if step > 0 else 1 / 1.05)

    def _zoom(self, factor):
        if self.tool.get() == "warp":
            return
        if self.tool.get() != "move":   # Linux (boutons 4 / 5) : taille du pinceau
            self._brush_size(factor)
            return
        self.p["scale"] = float(np.clip(self.p["scale"] * factor, 0.02, 20.0))
        self._schedule()

    # --- retouches : torsion et gomme ---
    UNDO_MAX = 12
    PAD_RATIO = 0.2    # marge transparente autour de la partie : la torsion peut l'étirer au-delà de son bord
    HIT = 9            # rayon de prise d'un point de la grille, en pixels d'écran

    def _init_edits(self, part):
        """Nouvelle partie (ou retouches effacées) : base avec marge, champs nuls, gomme à 1."""
        part = part.convert("RGBA")
        pw, ph = round(part.width * self.PAD_RATIO), round(part.height * self.PAD_RATIO)
        base = Image.new("RGBA", (part.width + 2 * pw, part.height + 2 * ph), (0, 0, 0, 0))
        base.paste(part, (pw, ph))
        self._pad = (pw, ph)
        self._base = np.asarray(base, np.float32)
        h, w = self._base.shape[:2]
        self.dx = np.zeros((h, w), np.float32)
        self.dy = np.zeros((h, w), np.float32)
        self.erase = np.ones((h, w), np.float32)
        self._box = (pw, ph, pw + part.width - 1, ph + part.height - 1)
        self._n = self._grid_value()
        self.mesh = mesh_rest(self._box, self._n)
        self._undo = []
        self._stroke = None
        self._mesh_job = None
        self._rebuild()

    def _rebuild(self, box=None):
        """Partie affichée recalculée (toute, ou seulement la boîte x0, y0, x1, y1 en pixels de la partie)."""
        h, w = self.dx.shape
        if box is None:
            box = (0, 0, w, h)
            self._out = np.zeros((h, w, 4), np.float32)
            self._eff = self._base.copy()   # base avec la gomme appliquée (mise à jour par zone ensuite)
            self._eff[..., 3] *= self.erase
        x0, y0, x1, y1 = (int(max(0, box[0])), int(max(0, box[1])), int(min(w, box[2])), int(min(h, box[3])))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            self._out[y0:y1, x0:x1] = _remap(self._eff, xx + self.dx[y0:y1, x0:x1], yy + self.dy[y0:y1, x0:x1])
        self.part = Image.fromarray(np.clip(self._out + 0.5, 0, 255).astype(np.uint8), "RGBA")
        self._version += 1
        self._cache = None
        if hasattr(self, "undo_btn"):
            self.undo_btn.configure(state="normal" if self._undo else "disabled")
            self.reset_btn.configure(state="disabled" if self._is_plain() else "normal")

    def _is_plain(self):
        return not np.any(self.dx) and not np.any(self.dy) and bool(np.all(self.erase >= 0.999))

    def edits(self):
        """Retouches pour le montage pleine résolution (None : aucune)."""
        if self._is_plain():
            return None
        h, w = self.dx.shape
        return dict(dx=self.dx.copy(), dy=self.dy.copy(), erase=self.erase.copy(), size=(w, h), pad=self._pad)

    def _screen_to_part(self, x, y):
        """Point de l'écran -> pixel de la partie (avant taille, rotation, miroir)."""
        d, _, _ = self._view()
        X, Y = self._to_image(x, y)
        return self._image_to_part(X, Y)

    def _image_to_part(self, X, Y):
        h, w = self.dx.shape
        th = np.radians(self.p["angle"])
        rx, ry = X - self.p["cx"], Y - self.p["cy"]
        ux = (rx * np.cos(th) - ry * np.sin(th)) / self.p["scale"]
        uy = (rx * np.sin(th) + ry * np.cos(th)) / self.p["scale"]
        if self.p["flip"]:
            ux = -ux
        return ux + w / 2, uy + h / 2

    def _part_radius(self):
        d, _, _ = self._view()
        return max(1.5, self.brush / (d * self.p["scale"]))

    def _snapshot(self):
        self._undo.append((self.dx.copy(), self.dy.copy(), self.erase.copy(), self.mesh.copy(), self._n))
        del self._undo[:-self.UNDO_MAX]

    def _stroke_start(self, e, restore):
        if self.tool.get() == "warp":
            self._mesh_start(e)
            return
        self._snapshot()
        self._stroke = dict(last=self._screen_to_part(e.x, e.y), restore=restore)
        self._dragging = True
        self._erase_at(*self._stroke["last"], restore)
        self._schedule()

    def _stroke_move(self, e):
        self._hover(e)
        if not self._stroke:
            return
        point = self._screen_to_part(e.x, e.y)
        if self._stroke.get("mesh0") is not None:   # torsion
            self._mesh_drag(point)
            return
        # gomme : points intermédiaires, trait continu même en glissant vite
        (ax, ay), (bx, by) = self._stroke["last"], point
        r = self._part_radius()
        n = max(1, int(np.hypot(bx - ax, by - ay) / max(1.0, r / 3)))
        for t in np.linspace(1 / n, 1, n):
            self._erase_at(ax + (bx - ax) * t, ay + (by - ay) * t, self._stroke["restore"])
        self._stroke["last"] = point
        self._schedule()

    # --- torsion ---
    def _grid_value(self):
        label = self.grid_n.get() if hasattr(self, "grid_n") else GRID_LABELS[GRID_DEFAULT]
        return next((k for k, v in GRID_LABELS.items() if v == label), GRID_DEFAULT)

    def _part_to_screen(self, px, py):
        """Pixel de la partie -> point de l'écran (inverse de _screen_to_part)."""
        d, ox, oy = self._view()
        h, w = self.dx.shape
        a = (np.asarray(px, np.float64) - w / 2) * self.p["scale"]
        b = (np.asarray(py, np.float64) - h / 2) * self.p["scale"]
        if self.p["flip"]:
            a = -a
        th = np.radians(self.p["angle"])
        rx, ry = a * np.cos(th) + b * np.sin(th), -a * np.sin(th) + b * np.cos(th)
        return ox + (self.p["cx"] + rx) * d, oy + (self.p["cy"] + ry) * d

    def _hit_point(self, x, y):
        """Point de la grille sous le curseur (ligne, colonne) ou None."""
        sx, sy = self._part_to_screen(self.mesh[..., 0], self.mesh[..., 1])
        dist = np.hypot(sx - x, sy - y)
        j, i = np.unravel_index(int(np.argmin(dist)), dist.shape)
        return (j, i) if dist[j, i] <= self.HIT else None

    def _mesh_param_at(self, x, y):
        """Paramètres (u, v) de la grille sous le point d'écran (via le champ actuel), None hors de la grille."""
        px, py = self._screen_to_part(x, y)
        h, w = self.dx.shape
        if not (0 <= px <= w - 1 and 0 <= py <= h - 1):
            return None
        qx = px + float(_bilinear(self.dx, np.float32(px), np.float32(py)))
        qy = py + float(_bilinear(self.dy, np.float32(px), np.float32(py)))
        u, v = mesh_params(self._box, self._n, qx, qy)
        n = self._n
        return (float(u), float(v)) if -1e-6 <= u <= n + 1e-6 and -1e-6 <= v <= n + 1e-6 else None

    def _mesh_start(self, e):
        hit = self._hit_point(e.x, e.y)
        n = self._n
        if hit is not None:
            weights = np.zeros((n + 1, n + 1))
            weights[hit] = 1.0
        else:
            uv = self._mesh_param_at(e.x, e.y)
            if uv is None:   # hors de la grille : rien à tordre
                self._stroke = None
                return
            # glisser l'intérieur : les points voisins suivent (atténuation bilinéaire), normalisés pour que le
            # pixel saisi suive exactement le curseur
            u, v = uv
            ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
            fall = np.clip(1 - np.abs(ii - u), 0, 1) * np.clip(1 - np.abs(jj - v), 0, 1)
            basis = _cr_weights([v], n)[0][:, None] * _cr_weights([u], n)[0][None, :]
            weights = fall / max(1e-6, float((basis * fall).sum()))
        self._snapshot()
        self._stroke = dict(start=self._screen_to_part(e.x, e.y), mesh0=self.mesh.copy(), weights=weights,
                            point=hit, restore=False)
        self._dragging = True
        self._schedule()

    def _mesh_drag(self, point):
        st = self._stroke
        ddx, ddy = point[0] - st["start"][0], point[1] - st["start"][1]
        self.mesh = st["mesh0"] + st["weights"][..., None] * np.array([ddx, ddy])
        self._draw_mesh()   # la grille suit le curseur tout de suite ; l'image dès que possible
        if self._mesh_job is None:
            self._mesh_job = self.after(12, lambda: self._apply_mesh(fast=True))

    def _apply_mesh(self, fast=False):
        """Champ de la torsion recalculé ; fast : pendant le glisser, champ plus grossier (recalculé finement au
        relâcher)."""
        if self._mesh_job is not None:
            try:
                self.after_cancel(self._mesh_job)
            except (tk.TclError, ValueError):
                pass
        self._mesh_job = None
        h, w = self.dx.shape
        self.dx, self.dy = mesh_fields(self.mesh, self._box, self._n, (w, h),
                                       **(dict(low=80, iterations=24) if fast else {}))
        self._rebuild()
        self._schedule()

    def _grid_changed(self):
        """Nouvelle finesse de grille : la torsion en cours est reprise par la nouvelle grille."""
        n = self._grid_value()
        if n == self._n:
            return
        self._snapshot()
        rest = mesh_rest(self._box, n)
        dx, dy = mesh_displacement(self.mesh, self._box, self._n, rest[..., 0], rest[..., 1])
        self.mesh = rest + np.stack([dx, dy], -1)
        self._n = n
        self._apply_mesh()

    def _draw_mesh(self):
        self.canvas.delete("mesh")
        if self.tool.get() != "warp":
            return
        n, steps = self._n, 12
        t = np.linspace(0, n, n * steps + 1)
        lines = []
        for k in range(n + 1):   # lignes de la grille, courbes : la surface évaluée le long de chaque ligne
            for u, v in ((t, np.full_like(t, k)), (np.full_like(t, k), t)):
                x0, y0, x1, y1 = self._box
                qx, qy = x0 + u / n * (x1 - x0), y0 + v / n * (y1 - y0)
                dx, dy = mesh_displacement(self.mesh, self._box, n, qx, qy)
                lines.append(self._part_to_screen(qx + dx, qy + dy))
        for colour, width in (("#000000", 3), ("#ffffff", 1)):
            for sx, sy in lines:
                self.canvas.create_line(*np.stack([sx, sy], 1).ravel().tolist(), fill=colour, width=width,
                                        tags="mesh")
        sx, sy = self._part_to_screen(self.mesh[..., 0], self.mesh[..., 1])
        active = self._stroke.get("point") if self._stroke else None
        for j in range(n + 1):
            for i in range(n + 1):
                r = 5 if active == (j, i) else 4
                self.canvas.create_rectangle(sx[j, i] - r, sy[j, i] - r, sx[j, i] + r, sy[j, i] + r,
                                             fill="#ffffff" if active != (j, i) else "#3b82f6", outline="#000000",
                                             tags="mesh")

    def _erase_at(self, px, py, restore):
        """Gomme (ou restauration) en un point de la partie affichée ; la gomme est posée sous les pixels
        déformés (repère de la base), elle les suit donc si on déforme ensuite."""
        h, w = self.dx.shape
        r = self._part_radius()
        qx = float(px + _bilinear(self.dx, np.float32(px), np.float32(py)))
        qy = float(py + _bilinear(self.dy, np.float32(px), np.float32(py)))
        x0, y0 = max(0, int(qx - r) - 1), max(0, int(qy - r) - 1)
        x1, y1 = min(w, int(qx + r) + 2), min(h, int(qy + r) + 2)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        wgt = np.clip(1.25 - np.sqrt((xx - qx) ** 2 + (yy - qy) ** 2) / r, 0, 1)   # bord doux sur 20 %
        zone = self.erase[y0:y1, x0:x1]
        self.erase[y0:y1, x0:x1] = np.maximum(zone, wgt) if restore else np.minimum(zone, 1 - wgt)
        self._eff[y0:y1, x0:x1, 3] = self._base[y0:y1, x0:x1, 3] * self.erase[y0:y1, x0:x1]
        reach = float(np.abs(self.dx).max() + np.abs(self.dy).max()) + r + 2
        self._rebuild((px - reach, py - reach, px + reach, py + reach))

    def _undo_edit(self):
        if not self._undo:
            return
        if self._mesh_job is not None:
            self.after_cancel(self._mesh_job)
            self._mesh_job = None
        self.dx, self.dy, self.erase, self.mesh, self._n = self._undo.pop()
        self.grid_n.set(GRID_LABELS[self._n])
        self._rebuild()
        self._schedule()

    def _reset_edits(self):
        if self._is_plain():
            return
        self._snapshot()
        self.dx[:] = 0
        self.dy[:] = 0
        self.erase[:] = 1
        self.mesh = mesh_rest(self._box, self._n)
        self._rebuild()
        self._schedule()

    def _tool_changed(self):
        tool = self.tool.get()
        self.help.configure(text=HELP_TOOLS[tool])
        self.canvas.configure(cursor="crosshair" if tool == "erase" else "")
        self.brush_info.configure(text=f"Pinceau : {self.brush:.0f} px" if tool == "erase" else "")
        self.canvas.delete("brush")
        self._draw_mesh()

    def _brush_size(self, factor, e=None):
        self.brush = float(np.clip(self.brush * factor, 4, 400))
        self.brush_info.configure(text=f"Pinceau : {self.brush:.0f} px")
        if e is not None:
            self._hover(e)

    def _hover(self, e):
        self._mouse = (e.x, e.y)
        if self.tool.get() == "warp" and not self._stroke:   # curseur : point saisissable / zone à tordre
            cursor = "hand2" if self._hit_point(e.x, e.y) else ("fleur" if self._mesh_param_at(e.x, e.y) else "")
            if str(self.canvas.cget("cursor")) != cursor:
                self.canvas.configure(cursor=cursor)
        self._draw_brush()

    def _draw_brush(self):
        self.canvas.delete("brush")
        mouse = getattr(self, "_mouse", None)
        if self.tool.get() != "erase" or mouse is None:
            return
        x, y, r = mouse[0], mouse[1], self.brush
        self.canvas.create_oval(x - r, y - r, x + r, y + r, outline="#ffffff", width=1, tags="brush")
        self.canvas.create_oval(x - r - 1, y - r - 1, x + r + 1, y + r + 1, outline="#000000", width=1,
                                tags="brush")

    def _flip(self):
        self.p["flip"] = not self.p["flip"]
        self._schedule()

    def _nudge(self, delta, amount):
        self.p["cx"] += delta[0] * amount
        self.p["cy"] += delta[1] * amount
        self._schedule()

    def _light_mode(self):
        label = self.light.get()
        return next((k for k, v in LIGHT_MODES.items() if v == label), "full")

    def _toggle_shape(self):
        """Bascule entre la partie calée déformée (contour épousé) et la partie calée sans déformation : le
        réglage fin déjà fait (décalage, taille, rotation, miroir) est conservé."""
        if not self._is_plain() and not messagebox.askyesno(
                "Garder la forme", "Les retouches (torsion, gomme) sont faites sur l'autre variante de la "
                                   "partie : elles seront effacées.\n\nChanger quand même ?", parent=self):
            self.keep_shape.set(not self.keep_shape.get())
            return
        old = self.shape_options[not self.keep_shape.get()]
        new = self.shape_options[self.keep_shape.get()]
        self.p["cx"] += new[1]["cx"] - old[1]["cx"]
        self.p["cy"] += new[1]["cy"] - old[1]["cy"]
        self._init_edits(new[0])
        self._schedule()

    def _ok(self):
        placement = dict(self.p, harmonize=bool(self.harmonize.get()), light=self._light_mode(),
                         keep_shape=bool(self.keep_shape.get()), edits=self.edits())
        self.grab_release()
        self.destroy()
        if self.on_done:
            self.on_done(placement)

    def _cancel(self):
        self.grab_release()
        self.destroy()
        if self.on_done:
            self.on_done(None)
