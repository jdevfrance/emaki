"""Ajustement automatique d'une portion de personne (photo source) sur une portion de personne (photo cible).

On délimite une portion sur chaque photo (ex. le torse de la source, le torse à remplacer sur la cible) ; la
portion source est calée sur la portion cible :

1. Calage global : centre, orientation et étendue des deux silhouettes (moments d'ordre 2), puis optimisation
   de la superposition (IoU) sur translation, rotation et échelles horizontale / verticale indépendantes
   (une épaule plus large, un torse plus long s'ajustent). Départs essayés : partie droite (sans rotation) et
   axes principaux alignés dans les deux sens ; la rotation est pénalisée (personnes en général droites sur les
   deux photos), une vraie inclinaison reste trouvée.
2. Déformation souple (option) : le contour de la portion source est rapproché de celui de la cible par une
   spline de plaque mince lissée et bornée (pas de déformation brutale à l'intérieur).
3. Warp pleine résolution : la portion source, à sa vraie taille, est ré-échantillonnée directement dans le
   repère de la photo cible (pas de double agrandissement), découpée sur la portion cible légèrement élargie.

Coordonnées : « travail » = copies réduites (detourage.working_copy) sur lesquelles on peint les masques.
fit["M"] : affine 2×3 qui envoie les coordonnées de travail de la source vers celles de la cible.
fit["field"] : petite correction (déformation souple) définie sur la grille de travail de la cible.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

ANALYSIS_SIDE = 384   # côté long des masques pour le calage (rapide, assez précis à l'échelle d'une portion)


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def _binary(mask: Image.Image, size=None) -> np.ndarray:
    m = mask.convert("L")
    if size is not None and m.size != size:
        m = m.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(m, np.float32) / 255.0


def _small(mask: Image.Image, side=ANALYSIS_SIDE):
    factor = max(mask.size) / side
    size = (max(8, round(mask.width / factor)), max(8, round(mask.height / factor)))
    return _binary(mask, size), factor


def _moments(a: np.ndarray):
    ys, xs = np.nonzero(a > 0.5)
    if len(xs) < 20:
        raise ValueError("Portion trop petite ou vide.")
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    vals, vecs = np.linalg.eigh(cov)          # valeurs croissantes
    order = vals.argsort()[::-1]
    return c, np.sqrt(np.maximum(vals[order], 1e-6)), vecs[:, order]


ROTATION_PENALTY = 0.15   # coût d'un quart de tour (en points de superposition) : les personnes sont en général
                          # droites sur les deux photos ; une vraie inclinaison (bras à 40°) reste trouvée


def _axis_spread(a: np.ndarray):
    """Étendue horizontale et verticale (écarts-types) d'une silhouette."""
    ys, xs = np.nonzero(a > 0.5)
    return np.array([max(xs.std(), 1e-3), max(ys.std(), 1e-3)])


def _rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def affine_from_params(p, c_src, c_dst):
    """p = (tx, ty, angle, log sx, log sy) : x_dst = R · S · (x_src - c_src) + c_dst + t."""
    tx, ty, ang, lsx, lsy = p
    a = _rot(ang) @ np.diag([np.exp(lsx), np.exp(lsy)])
    t = c_dst + np.array([tx, ty]) - a @ c_src
    return np.hstack([a, t[:, None]])


def invert_affine(m):
    a, t = m[:, :2], m[:, 2]
    ai = np.linalg.inv(a)
    return np.hstack([ai, (-ai @ t)[:, None]])


def warp_mask_np(src: np.ndarray, m_src_to_dst, out_shape) -> np.ndarray:
    """Masque source (H, W) ré-échantillonné dans le repère destination via l'affine source -> destination."""
    from scipy.ndimage import affine_transform

    inv = invert_affine(m_src_to_dst)                 # destination (x, y) -> source (x, y)
    # scipy travaille en (ligne, colonne) = (y, x)
    a = inv[:, :2][::-1, ::-1]
    t = inv[:, 2][::-1]
    return affine_transform(src, a, offset=t, output_shape=out_shape, order=1, mode="constant", cval=0.0)


def _iou(a, b):
    inter = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    return float(inter / max(union, 1e-6))


def _boundary(a: np.ndarray):
    from scipy.ndimage import binary_erosion

    m = a > 0.5
    edge = m & ~binary_erosion(m, iterations=1)
    ys, xs = np.nonzero(edge)
    return np.stack([xs, ys], 1).astype(np.float64)


# ---------------------------------------------------------------------------
# Calage
# ---------------------------------------------------------------------------


def fit_portions(src_mask: Image.Image, dst_mask: Image.Image, soft=True, allow_mirror=False, log=print):
    """Cale la portion source (masque sur la copie de travail de la source) sur la portion destination (masque
    sur la copie de travail de la cible). Renvoie un dict : M (affine travail source -> travail cible), field
    (correction souple ou None), mirror, iou_rigid, iou_soft."""
    from scipy.optimize import minimize

    s, fs = _small(src_mask)
    d, fd = _small(dst_mask)
    cs, sig_s, vec_s = _moments(s)
    cd, sig_d, vec_d = _moments(d)
    ang_s = np.arctan2(vec_s[1, 0], vec_s[0, 0])
    ang_d = np.arctan2(vec_d[1, 0], vec_d[0, 0])
    scale0 = sig_d / sig_s                              # étendues le long des axes principaux

    upright = _axis_spread(d) / _axis_spread(s)          # sans rotation : largeurs et hauteurs rapprochées
    best = None
    mirrors = (False, True) if allow_mirror else (False,)
    for mirror in mirrors:
        src = s[:, ::-1] if mirror else s
        c_src = np.array([src.shape[1] - 1 - cs[0], cs[1]]) if mirror else cs
        a_s = (np.pi - ang_s) if mirror else ang_s
        # Départs : « droit » (sans rotation, toujours essayé : sinon, quand la portion source est plus haute que
        # large et la destination plus large que haute, seuls des départs à ±90° étaient essayés et la partie
        # arrivait tournée d'un quart de tour), puis axes principaux alignés (dans les deux sens).
        starts = [np.array([0.0, 0.0, 0.0, np.log(upright[0]), np.log(upright[1])])]
        for flip_axis in (0.0, np.pi):                  # sens de l'axe principal ambigu
            ang0 = ang_d - a_s + flip_axis
            ang0 = (ang0 + np.pi) % (2 * np.pi) - np.pi
            # échelles initiales exprimées dans le repère des axes (approximation : axes alignés après rotation)
            starts.append(np.array([0.0, 0.0, ang0, np.log(scale0.mean()), np.log(scale0.mean())]))
        for p0 in starts:

            def cost(p, src=src, c_src=c_src):
                m = affine_from_params(p, c_src, cd)
                w = warp_mask_np(src, m, d.shape)
                ang = (p[2] + np.pi) % (2 * np.pi) - np.pi
                return (-_iou(w, d) + ROTATION_PENALTY * (ang / (np.pi / 2)) ** 2
                        + 0.05 * abs(p[3] - p[4]))

            res = minimize(cost, p0, method="Nelder-Mead",
                           options=dict(maxiter=600, xatol=1e-3, fatol=1e-4,
                                        initial_simplex=_simplex(p0, d.shape)))
            if best is None or res.fun < best[0]:
                best = (res.fun, res.x, mirror, c_src, src)

    _, p, mirror, c_src, src = best
    m_small = affine_from_params(p, c_src, cd)
    warped = warp_mask_np(src, m_small, d.shape)
    iou_rigid = _iou(warped, d)
    log(f"Calage : rotation {np.degrees(p[2]):.1f}°, échelles ×{np.exp(p[3]):.2f} / ×{np.exp(p[4]):.2f}"
        f"{', miroir' if mirror else ''} — superposition {iou_rigid * 100:.0f} %")

    # affine petite échelle -> coordonnées de travail (miroir compris)
    m_work = _to_work(m_small, fs, fd, mirror, s.shape[1])
    field = None
    iou_soft = iou_rigid
    if soft:
        field, iou_soft = _soft_field(warped, d, fd)
        log(f"Ajustement du contour : superposition {iou_soft * 100:.0f} %")
    return dict(M=m_work, field=field, mirror=mirror, iou_rigid=iou_rigid, iou_soft=iou_soft,
                dst_size=dst_mask.size, src_size=src_mask.size)


def _simplex(p0, shape):
    span = max(shape) * 0.08
    steps = np.array([span, span, 0.25, 0.15, 0.15])
    return np.vstack([p0] + [p0 + np.eye(5)[i] * steps[i] for i in range(5)])


def _to_work(m_small, fs, fd, mirror, small_w):
    """Affine (petite échelle, source éventuellement en miroir) -> affine travail source -> travail cible."""
    to_small = np.array([[1 / fs, 0, 0], [0, 1 / fs, 0], [0, 0, 1.0]])
    if mirror:
        to_small = np.array([[-1, 0, small_w - 1], [0, 1, 0], [0, 0, 1.0]]) @ to_small
    m3 = np.vstack([m_small, [0, 0, 1.0]])
    from_small = np.array([[fd, 0, 0], [0, fd, 0], [0, 0, 1.0]])
    return (from_small @ m3 @ to_small)[:2]


def _soft_field(warped: np.ndarray, dst: np.ndarray, fd: float, points=72, max_ratio=0.06):
    """Correction souple : pour des points du contour destination, décalage vers le contour source calé le plus
    proche ; interpolation en plaque mince lissée, bornée à `max_ratio` de la taille de la portion. Le champ
    (en pixels de travail de la cible) indique où lire dans l'image calée : q -> q + field(q)."""
    from scipy.interpolate import RBFInterpolator
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree

    bd, bs = _boundary(dst), _boundary(warped)
    if len(bd) < 12 or len(bs) < 12:
        return None, _iou(warped, dst)
    idx = np.linspace(0, len(bd) - 1, min(points, len(bd))).astype(int)
    # points du contour répartis autour du centre (ordre angulaire), pas seulement dans l'ordre des lignes
    c = bd.mean(0)
    order = np.argsort(np.arctan2(bd[:, 1] - c[1], bd[:, 0] - c[0]))
    pd = bd[order][idx]
    _, near = cKDTree(bs).query(pd)
    disp = bs[near] - pd                                       # où lire, depuis le contour destination
    ys, xs = np.nonzero(dst > 0.5)
    extent = max(xs.max() - xs.min(), ys.max() - ys.min())
    limit = max_ratio * extent
    norm = np.linalg.norm(disp, axis=1, keepdims=True)
    disp = disp * np.minimum(1.0, limit / np.maximum(norm, 1e-6))
    # points d'ancrage intérieurs à déplacement nul : l'intérieur bouge peu
    inner = np.stack([c, c + [extent * 0.2, 0], c - [extent * 0.2, 0], c + [0, extent * 0.2], c - [0, extent * 0.2]])
    pts = np.vstack([pd, inner])
    vals = np.vstack([disp, np.zeros((len(inner), 2))])
    rbf = RBFInterpolator(pts, vals, kernel="thin_plate_spline", smoothing=float(extent))
    h, w = dst.shape
    gy, gx = np.mgrid[0:h, 0:w]
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    field_small = rbf(grid).reshape(h, w, 2)
    norm = np.linalg.norm(field_small, axis=2, keepdims=True)
    field_small *= np.minimum(1.0, limit / np.maximum(norm, 1e-6))
    corrected = map_coordinates(warped, [gy + field_small[..., 1], gx + field_small[..., 0]], order=1, cval=0.0)
    iou = _iou(corrected, dst)
    if iou <= _iou(warped, dst):          # aucune amélioration : on garde le calage rigide
        return None, _iou(warped, dst)
    return dict(grid=field_small.astype(np.float32), scale=fd), iou


# ---------------------------------------------------------------------------
# Warp de la portion source dans le repère de la cible
# ---------------------------------------------------------------------------


def _field_at(field, qx, qy):
    """Correction (en pixels de travail cible) aux points (qx, qy) donnés en coordonnées de travail cible."""
    from scipy.ndimage import map_coordinates

    if field is None:
        return 0.0, 0.0
    g, f = field["grid"], field["scale"]
    sx, sy = qx / f, qy / f                                     # coordonnées sur la petite grille
    dx = map_coordinates(g[..., 0], [sy, sx], order=1, mode="nearest") * f
    dy = map_coordinates(g[..., 1], [sy, sx], order=1, mode="nearest") * f
    return dx, dy


def warp_portion(source: Image.Image, src_mask: Image.Image, src_factor: float, fit, dst_mask: Image.Image,
                 dst_factor: float, out_size, clip_margin=0.015, feather=1.5, clip=True):
    """Portion source ré-échantillonnée dans le repère de la cible, à l'échelle `dst_factor` (1 = copie de
    travail, >1 = pleine résolution). source : image source à l'échelle `src_factor` par rapport à sa copie de
    travail ; src_mask / dst_mask : masques de travail. Renvoie (RGBA recadré, (left, top)) dans ce repère, la
    transparence découpée sur la portion cible légèrement élargie (clip=False : pas de découpe, la partie garde
    toute sa silhouette — vêtements)."""
    from scipy.ndimage import map_coordinates

    from paste_editor import dilate

    ow, oh = out_size
    # emprise : portion cible ∪ portion source calée (en travail cible), élargie
    dst_bin = dst_mask.convert("L").point(lambda v: 255 if v > 127 else 0)
    src_w = warp_mask_np(_binary(src_mask), fit["M"], (dst_mask.height, dst_mask.width))
    union = np.maximum(np.asarray(dst_bin, np.float32) / 255.0, src_w)
    ys, xs = np.nonzero(union > 0.1)
    if len(xs) == 0:
        raise ValueError("La portion source calée ne recouvre pas la portion cible.")
    pad = max(dst_mask.size) * (0.03 if clip else 0.06)
    left = max(0, int((xs.min() - pad) * dst_factor))
    top = max(0, int((ys.min() - pad) * dst_factor))
    right = min(ow, int(np.ceil((xs.max() + pad) * dst_factor)))
    bottom = min(oh, int(np.ceil((ys.max() + pad) * dst_factor)))
    yy, xx = np.mgrid[top:bottom, left:right].astype(np.float64)
    qx, qy = (xx + 0.5) / dst_factor - 0.5, (yy + 0.5) / dst_factor - 0.5   # travail cible
    dx, dy = _field_at(fit["field"], qx, qy)
    inv = invert_affine(fit["M"])                                          # travail cible -> travail source
    px, py = qx + dx, qy + dy
    sx = inv[0, 0] * px + inv[0, 1] * py + inv[0, 2]
    sy = inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]
    # lecture dans l'image source à son échelle propre
    ix, iy = (sx + 0.5) * src_factor - 0.5, (sy + 0.5) * src_factor - 0.5
    src = np.asarray(source.convert("RGB"), np.float32)
    rgb = np.stack([map_coordinates(src[..., c], [iy, ix], order=1, mode="nearest") for c in range(3)], -1)
    alpha = map_coordinates(_binary(src_mask), [sy, sx], order=1, cval=0.0)
    if clip:   # découpe : la portion source ne déborde pas de la portion cible (légèrement élargie, bord doux)
        grown = dilate(dst_bin, max(2, max(dst_mask.size) * clip_margin))
        grown = grown.filter(ImageFilter.GaussianBlur(max(1.0, max(dst_mask.size) * clip_margin / 3)))
        alpha = alpha * map_coordinates(_binary(grown), [qy, qx], order=1, cval=0.0)
    alpha = np.clip(alpha, 0, 1)
    part = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    a = Image.fromarray((alpha * 255 + 0.5).astype(np.uint8), "L")
    if feather > 0:
        a = a.filter(ImageFilter.GaussianBlur(feather * dst_factor))
    part.putalpha(a)
    return part, (left, top)
