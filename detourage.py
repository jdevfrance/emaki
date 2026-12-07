"""Détourage du sujet et travail en pleine résolution pour l'onglet « ④ Image → Image ».

- Segmentation automatique du sujet avec un modèle ONNX local : BiRefNet (meilleurs contours, cheveux, poils)
  ou ISNet (plus léger). Mêmes fichiers et même prétraitement que rembg :
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
  Exécuté avec onnxruntime (déjà installé pour le face swap), sur le GPU si possible, sinon sur le processeur.
- Affinage des bords en pleine résolution (filtre guidé par l'image d'origine) : la segmentation se fait en
  1024 px, le masque final suit les contours de la photo à sa vraie taille.
- Export détouré : PNG transparent ou fond uni, à la résolution de la photo.
- Recomposition pleine résolution d'un résultat de ④ : Chroma travaille en 768-1280 px ; hors de la zone
  masquée, la photo garde ses pixels d'origine, dans la zone le résultat est agrandi et reçoit le détail fin de
  la photo (transfert de détail) quand la force est basse (structures alignées).

Aucune dépendance nouvelle : numpy, Pillow, scipy et onnxruntime sont déjà dans requirements.txt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

WORK_SIDE = 2048          # côté long de la copie de travail (éditeurs, segmentation)
SEG_SEARCH = ("*birefnet*.onnx", "*BiRefNet*.onnx", "*isnet*.onnx", "*ISNet*.onnx")
SEG_SUBDIRS = ("", "segmentation", "rembg", "birefnet", "isnet", "background_removal")

_session_cache: dict = {}


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def open_rgb(path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def working_copy(image: Image.Image, max_side: int = WORK_SIDE):
    """Copie réduite (côté long ≤ max_side) et facteur taille d'origine / copie (1.0 si déjà petite)."""
    long_side = max(image.size)
    if long_side <= max_side:
        return image, 1.0
    factor = long_side / max_side
    size = (max(1, round(image.width / factor)), max(1, round(image.height / factor)))
    return image.resize(size, Image.Resampling.LANCZOS), factor


def fit_box(size, target):
    """Zone (left, top, right, bottom) de l'image `size` que ImageOps.fit(…, target) recadre (centrage 0,5)."""
    w, h = size
    tw, th = target
    if w / h > tw / th:            # trop large : bandes coupées à gauche et à droite
        cw, ch = h * tw / th, h
    else:                          # trop haute : bandes coupées en haut et en bas
        cw, ch = w, w * th / tw
    left, top = (w - cw) / 2, (h - ch) / 2
    return round(left), round(top), round(left + cw), round(top + ch)


def _box_mean(a, r):
    from scipy.ndimage import uniform_filter

    return uniform_filter(a, size=2 * r + 1, mode="reflect")


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float = 1e-3) -> np.ndarray:
    """Filtre guidé (He et al.) en niveaux de gris, version rapide sous-échantillonnée : le masque `src` épouse
    les contours de `guide` (float32 0-1, même taille)."""
    h, w = guide.shape
    s = max(1, r // 4)
    if s > 1:
        small = (max(1, w // s), max(1, h // s))
        g = np.asarray(Image.fromarray(guide).resize(small, Image.Resampling.BILINEAR), np.float32)
        p = np.asarray(Image.fromarray(src).resize(small, Image.Resampling.BILINEAR), np.float32)
        rr = max(1, r // s)
    else:
        g, p, rr = guide, src, r
    mean_g, mean_p = _box_mean(g, rr), _box_mean(p, rr)
    var_g = _box_mean(g * g, rr) - mean_g * mean_g
    cov_gp = _box_mean(g * p, rr) - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a, mean_b = _box_mean(a, rr), _box_mean(b, rr)
    if s > 1:
        mean_a = np.asarray(Image.fromarray(mean_a).resize((w, h), Image.Resampling.BILINEAR), np.float32)
        mean_b = np.asarray(Image.fromarray(mean_b).resize((w, h), Image.Resampling.BILINEAR), np.float32)
    return np.clip(mean_a * guide + mean_b, 0.0, 1.0)


def refine_mask(image: Image.Image, mask: Image.Image, radius: int | None = None) -> Image.Image:
    """Masque (toute taille) agrandi à la taille de `image`, bords affinés sur les contours de l'image."""
    mask = mask.convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.BILINEAR)
    radius = radius or max(4, round(max(image.size) / 500))
    guide = np.asarray(ImageOps.grayscale(image), np.float32) / 255.0
    alpha = np.asarray(mask, np.float32) / 255.0
    refined = guided_filter(guide, alpha, radius, eps=1e-3)
    # zones franches gardées telles quelles : le filtre ne travaille que sur la bande de transition
    refined = np.where(alpha > 0.98, 1.0, np.where(alpha < 0.02, 0.0, refined))
    return Image.fromarray((refined * 255 + 0.5).astype(np.uint8), "L")


# ---------------------------------------------------------------------------
# Segmentation du sujet (BiRefNet / ISNet)
# ---------------------------------------------------------------------------


def find_seg_model(dirs) -> str | None:
    """Premier modèle de segmentation trouvé (BiRefNet de préférence) dans les dossiers donnés."""
    found = []
    for root in dirs:
        root = Path(root)
        for sub in SEG_SUBDIRS:
            folder = root / sub if sub else root
            if folder.is_dir():
                for pattern in SEG_SEARCH:
                    found += sorted(folder.glob(pattern))
    found = list(dict.fromkeys(found))
    found.sort(key=lambda p: (0 if "birefnet" in p.name.lower() else 1, p.name))
    return str(found[0]) if found else None


def model_kind(path) -> str:
    return "isnet" if "isnet" in Path(path).name.lower() else "birefnet"


def _session(path):
    import onnxruntime as ort

    key = str(path)
    if key in _session_cache:
        return _session_cache[key]
    try:
        import torch

        torch.cuda.is_available()  # DLL CUDA / cuDNN de PyTorch chargées avant celles d'onnxruntime
    except Exception:
        pass
    ort.set_default_logger_severity(3)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    available = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    session = ort.InferenceSession(key, options, providers=providers)
    _session_cache.clear()
    _session_cache[key] = session
    return session


def release():
    """Libère le modèle de segmentation (VRAM rendue avant une génération Chroma)."""
    _session_cache.clear()


def _input_size(session) -> tuple[int, int]:
    shape = session.get_inputs()[0].shape   # (1, 3, H, W), parfois symbolique
    h, w = shape[2], shape[3]
    return (w if isinstance(w, int) and w > 0 else 1024, h if isinstance(h, int) and h > 0 else 1024)


def segment_subject(image: Image.Image, model_path, log=print) -> Image.Image:
    """Masque du sujet (blanc = sujet) à la taille de `image`, avant affinage. Prétraitement de rembg."""
    session = _session(model_path)
    kind = model_kind(model_path)
    size = _input_size(session)
    im = np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), np.float32)
    im = im / max(float(im.max()), 1e-6)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([1.0, 1.0, 1.0] if kind == "isnet" else [0.229, 0.224, 0.225], np.float32)
    x = ((im - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    used = session.get_providers()[0].replace("ExecutionProvider", "")
    log(f"Détourage : {Path(model_path).name} ({kind}, {size[0]}×{size[1]}, {used})")
    outputs = session.run(None, {session.get_inputs()[0].name: x})
    maps = [o for o in outputs if getattr(o, "ndim", 0) == 4]
    pred = (maps[0] if kind == "isnet" or len(maps) == 1 else maps[-1])[0, 0].astype(np.float32)
    if pred.min() < 0.0 or pred.max() > 1.0:   # logits (BiRefNet) -> probabilités
        pred = 1.0 / (1.0 + np.exp(-pred))
    if kind == "isnet":                          # normalisation min-max, comme rembg
        lo, hi = float(pred.min()), float(pred.max())
        pred = (pred - lo) / max(hi - lo, 1e-6)
    mask = Image.fromarray((np.clip(pred, 0, 1) * 255 + 0.5).astype(np.uint8), "L")
    return mask.resize(image.size, Image.Resampling.BILINEAR)


def detect_subject(path, model_path, log=print):
    """Photo (toute taille) -> (masque du sujet à la taille de la photo, bords affinés). La segmentation tourne
    sur une copie de travail ; l'affinage se fait à la vraie taille."""
    image = open_rgb(path)
    work, _ = working_copy(image)
    mask = segment_subject(work, model_path, log)
    log(f"Affinage des bords à {image.width}×{image.height}")
    return refine_mask(image, mask)


# ---------------------------------------------------------------------------
# Exports pleine résolution
# ---------------------------------------------------------------------------


def _save(image: Image.Image, out_path) -> str:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        image.convert("RGB").save(out, quality=95, subsampling=0)
    elif ext in (".tif", ".tiff"):
        image.save(out, compression="tiff_lzw")
    else:
        image.save(out, compress_level=4)
    return str(out)


def export_cutout(path, subject_mask: Image.Image, out_path, background=None, refine=True) -> str:
    """Photo détourée à sa taille d'origine. background=None : PNG/TIFF transparent ; sinon couleur RGB du fond.
    `subject_mask` : blanc = sujet gardé (toute taille, agrandi et affiné ici)."""
    image = open_rgb(path)
    alpha = refine_mask(image, subject_mask) if refine else subject_mask.convert("L").resize(
        image.size, Image.Resampling.BILINEAR)
    if background is None:
        if Path(out_path).suffix.lower() in (".jpg", ".jpeg"):
            out_path = str(Path(out_path).with_suffix(".png"))   # le JPEG n'a pas de transparence
        result = image.copy()
        result.putalpha(alpha)
    else:
        result = Image.composite(image, Image.new("RGB", image.size, tuple(background)), alpha)
    return _save(result, out_path)


def upscale_merge(source_path, result_path, out_path, mask_path=None, feather=16, detail=True, log=print) -> str:
    # mask_path : chemin du masque, ou image PIL « L » (masque tel qu'au moment de la génération)
    """Recompose un résultat de ④ (768-1280 px) à la taille de la photo de départ.

    Hors de la zone masquée : pixels d'origine de la photo. Dans la zone (ou partout sans masque) : résultat
    agrandi, plus le détail fin de la photo si `detail` (force basse : structures alignées, la photo apporte la
    netteté et le grain, le résultat la lumière et la couleur)."""
    from chroma_t2i import load_mask

    source = open_rgb(source_path)
    result = Image.open(result_path).convert("RGB")
    w, h = result.size
    box = fit_box(source.size, (w, h))
    bw, bh = box[2] - box[0], box[3] - box[1]
    log(f"Recomposition : {w}×{h} -> {source.width}×{source.height} (zone {bw}×{bh})")
    crop = source.crop(box)
    up = result.resize((bw, bh), Image.Resampling.LANCZOS)
    inside = np.asarray(up, np.float32)
    if detail:
        scale = bw / w
        radius = max(1.0, scale * 1.2)
        src = np.asarray(crop, np.float32)
        low = np.asarray(crop.filter(ImageFilter.GaussianBlur(radius)), np.float32)
        inside = inside + (src - low)            # détail haute fréquence de la photo, lumière du résultat
    inside = np.clip(inside, 0, 255)
    if mask_path is not None:
        if isinstance(mask_path, Image.Image):   # masque gardé en mémoire au moment de la génération
            m = ImageOps.fit(mask_path.convert("L"), (w, h), Image.Resampling.BILINEAR)
            if feather > 0:
                m = m.filter(ImageFilter.GaussianBlur(feather / 2))
        else:
            m = load_mask(mask_path, w, h, feather)
        m = m.resize((bw, bh), Image.Resampling.BILINEAR)
        alpha = np.asarray(m, np.float32)[..., None] / 255.0
        merged = inside * alpha + np.asarray(crop, np.float32) * (1.0 - alpha)
    else:
        merged = inside
    out = source.copy()
    out.paste(Image.fromarray((merged + 0.5).astype(np.uint8), "RGB"), box[:2])
    return _save(out, out_path)
