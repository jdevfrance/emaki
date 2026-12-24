"""Remplacement de visage sur une image (onglet ③ Face swap), inspiré de face_swap/face_swap04_…py :
détection SCRFD + empreinte ArcFace (modèles InsightFace buffalo_l), remplacement inswapper_128, restauration
GFPGAN v1.4, fusion douce. Tout tourne en local : onnxruntime-gpu pour les modèles .onnx, PyTorch pour GFPGAN.

Les étapes d'InsightFace utiles ici (détection, alignement, empreinte, inswapper) sont réécrites d'après
insightface 0.7.3 (licence MIT) : le paquet compilé pour NumPy 1.x ne fonctionne pas avec le NumPy 2 d'Emaki.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
FACE_SWAP_DIR = ROOT / "face_swap"
DEFAULT_DETECTOR_DIR = Path(os.path.expanduser("~")) / ".insightface" / "models" / "buffalo_l"
DEFAULT_SWAPPER = FACE_SWAP_DIR / "inswapper_128.onnx"
DEFAULT_GFPGAN = FACE_SWAP_DIR / "experiments" / "pretrained_models" / "GFPGANv1.4.pth"
OUTPUT_DIR = ROOT / "outputs" / "faceswap"

# Points de référence (yeux, nez, coins de la bouche) : ArcFace 112 px et FFHQ 512 px (GFPGAN).
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                        [70.7299, 92.2041]], dtype=np.float32)
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)


@dataclass
class Face:
    bbox: np.ndarray            # x1, y1, x2, y2
    kps: np.ndarray             # 5 points (œil gauche, œil droit, nez, bouche gauche, bouche droite)
    score: float
    embedding: np.ndarray | None = field(default=None, repr=False)

    @property
    def area(self):
        return float((self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))

    @property
    def normed_embedding(self):
        return self.embedding / np.linalg.norm(self.embedding)


@dataclass
class SwapSettings:
    source: str                         # image du visage à mettre
    target: str                         # image dont on remplace le visage
    face_index: int = 0                 # visage cible (0 = le plus grand)
    restore: float = 0.7                # part de GFPGAN mêlée au visage remplacé (0 = aucun)
    blend_mask: float = 1.0             # 1 = visage remplacé plein, < 1 = mêlé à l'original
    color_match: bool = True            # ajuste la couleur de peau du nouveau visage sur la scène
    detector_dir: str | None = None
    swapper: str | None = None
    gfpgan: str | None = None
    det_size: int = 640
    output_dir: str | None = None


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def _providers():
    import onnxruntime as ort

    available = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]


def _session(path):
    import onnxruntime as ort

    torch.cuda.is_available()  # les DLL CUDA / cuDNN de PyTorch sont chargées avant celles d'onnxruntime
    ort.set_default_logger_severity(3)  # erreurs seulement (pas les avertissements sur les poids inutilisés)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=_providers())


def umeyama(src, dst):
    """Similitude (rotation, échelle, translation) qui envoie src sur dst au sens des moindres carrés (comme
    skimage SimilarityTransform, utilisé par InsightFace). Renvoie la matrice 2×3."""
    n = src.shape[0]
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    a = dst_d.T @ src_d / n
    d = np.ones(2)
    if np.linalg.det(a) < 0:
        d[1] = -1
    u, s, vt = np.linalg.svd(a)
    r = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_d.var(0).sum()
    m = np.zeros((2, 3), dtype=np.float32)
    m[:, :2] = scale * r
    m[:, 2] = dst_mean - scale * r @ src_mean
    return m


def arcface_matrix(kps, size):
    """Matrice d'alignement InsightFace (estimate_norm, mode arcface) pour un recadrage de `size` px."""
    if size % 112 == 0:
        ratio, diff_x = size / 112.0, 0.0
    else:
        ratio, diff_x = size / 128.0, 8.0 * size / 128.0
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    return umeyama(kps.astype(np.float32), dst)


def nms(dets, thresh=0.4):
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(overlap <= thresh)[0] + 1]
    return keep


# ---------------------------------------------------------------------------
# Modèles
# ---------------------------------------------------------------------------


class Detector:
    """SCRFD (det_10g.onnx de buffalo_l) : boîtes et 5 points des visages."""

    STRIDES = (8, 16, 32)

    def __init__(self, path):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def detect(self, img, size=640, thresh=0.5):
        h, w = img.shape[:2]
        if h / w > 1:
            new_h, new_w = size, int(size * w / h)
        else:
            new_w, new_h = size, int(size * h / w)
        scale = new_h / h
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(img, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})
        outs = [o[0] if o.ndim == 3 else o for o in outs]
        boxes, points, scores = [], [], []
        for i, stride in enumerate(self.STRIDES):
            score = outs[i].reshape(-1)
            bbox = outs[i + 3] * stride
            kps = outs[i + 6] * stride
            grid = size // stride
            centers = np.stack(np.mgrid[:grid, :grid][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0)  # 2 ancres par position
            keep = np.where(score >= thresh)[0]
            c = centers[keep]
            b = bbox[keep]
            boxes.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1))
            k = kps[keep].reshape(-1, 5, 2) + c[:, None, :]
            points.append(k)
            scores.append(score[keep])
        boxes = np.concatenate(boxes) / scale
        points = np.concatenate(points) / scale
        scores = np.concatenate(scores)
        if not len(scores):
            return []
        keep = nms(np.hstack([boxes, scores[:, None]]))
        faces = [Face(boxes[i], points[i], float(scores[i])) for i in keep]
        return sorted(faces, key=lambda f: f.area, reverse=True)


class Recognizer:
    """ArcFace (w600k_r50.onnx de buffalo_l) : empreinte du visage, utilisée par inswapper."""

    def __init__(self, path):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, img, face):
        aligned = cv2.warpAffine(img, arcface_matrix(face.kps, 112), (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        face.embedding = self.session.run(None, {self.input_name: blob})[0].reshape(-1)
        return face


class Swapper:
    """inswapper_128.onnx : visage 128 px de la cible, redessiné avec l'identité de la source, puis recollé."""

    def __init__(self, path):
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(path))
        self.emap = numpy_helper.to_array(model.graph.initializer[-1])
        self.session = _session(path)
        self.inputs = [i.name for i in self.session.get_inputs()]

    def swap(self, img, target, source):
        m = arcface_matrix(target.kps, 128)
        aligned = cv2.warpAffine(img, m, (128, 128), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1.0 / 255.0, (128, 128), (0.0, 0.0, 0.0), swapRB=True)
        latent = source.normed_embedding.reshape(1, -1) @ self.emap
        latent /= np.linalg.norm(latent)
        pred = self.session.run(None, {self.inputs[0]: blob, self.inputs[1]: latent.astype(np.float32)})[0]
        fake = np.clip(255 * pred.transpose(0, 2, 3, 1)[0], 0, 255).astype(np.uint8)[:, :, ::-1]
        return fake, m


def paste_back(img, face_crop, m, erode_ratio=10, blur_ratio=20):
    """Recolle un visage aligné dans l'image (même principe qu'inswapper : masque réduit puis adouci)."""
    h, w = img.shape[:2]
    inv = cv2.invertAffineTransform(m)
    size = face_crop.shape[0]
    warped = cv2.warpAffine(face_crop, inv, (w, h), borderValue=0.0).astype(np.float32)
    mask = cv2.warpAffine(np.full((size, size), 255, np.float32), inv, (w, h), borderValue=0.0)
    mask[mask > 20] = 255
    ys, xs = np.where(mask == 255)
    if len(ys) == 0:
        return img, np.zeros((h, w), np.float32)
    mask_size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k = max(mask_size // erode_ratio, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    k = max(mask_size // blur_ratio, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0) / 255.0
    merged = mask[:, :, None] * warped + (1 - mask[:, :, None]) * img.astype(np.float32)
    return merged.astype(np.uint8), mask


class Restorer:
    """GFPGAN v1.4 : redonne du détail au visage (inswapper produit un visage de 128 px)."""

    def __init__(self, path, device="cuda"):
        from gfpgan_arch import GFPGANv1Clean

        self.device = device if torch.cuda.is_available() else "cpu"
        net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                            fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1,
                            sft_half=True)
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
        self.net = net.eval().to(self.device)

    @torch.no_grad()
    def restore(self, img, face):
        m, _ = cv2.estimateAffinePartial2D(face.kps.astype(np.float32), FFHQ_512, method=cv2.LMEDS)
        crop = cv2.warpAffine(img, m, (512, 512), borderMode=cv2.BORDER_CONSTANT, borderValue=(135, 133, 132))
        t = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)
        out = self.net(t[None].to(self.device), return_rgb=False, weight=0.5)[0][0]
        out = ((out.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
        return paste_back(img, np.ascontiguousarray(out), m, erode_ratio=20, blur_ratio=20)[0]


def match_skin_colour(result, original, mask):
    """Rapproche la couleur moyenne du nouveau visage de celle de la scène (statistiques LAB dans le masque)."""
    inside = mask > 0.5
    if inside.sum() < 100:
        return result
    res_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)
    ori_lab = cv2.cvtColor(original, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = res_lab.copy()
    for c in range(3):
        r, o = res_lab[:, :, c][inside], ori_lab[:, :, c][inside]
        # Moyenne seulement (pas l'écart-type) et à moitié : garde le teint de la source, corrige la lumière.
        out[:, :, c] += (o.mean() - r.mean()) * 0.5
    adjusted = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    alpha = mask[:, :, None]
    return (alpha * adjusted + (1 - alpha) * result).astype(np.uint8)


# ---------------------------------------------------------------------------
# Chaîne complète
# ---------------------------------------------------------------------------

_models = {}


def models(s):
    """Modèles chargés une seule fois (gardés entre deux remplacements)."""
    det_dir = Path(s.detector_dir or DEFAULT_DETECTOR_DIR)
    key = (str(det_dir), str(s.swapper or DEFAULT_SWAPPER), str(s.gfpgan or DEFAULT_GFPGAN))
    if _models.get("key") != key:
        _models.clear()
        _models.update(key=key, detector=Detector(det_dir / "det_10g.onnx"),
                       recognizer=Recognizer(det_dir / "w600k_r50.onnx"),
                       swapper=Swapper(s.swapper or DEFAULT_SWAPPER), restorer=None)
    if s.restore > 0 and _models["restorer"] is None:
        _models["restorer"] = Restorer(s.gfpgan or DEFAULT_GFPGAN)
    return _models


def release():
    _models.clear()
    torch.cuda.empty_cache()


def check_models(s):
    det_dir = Path(s.detector_dir or DEFAULT_DETECTOR_DIR)
    needed = [det_dir / "det_10g.onnx", det_dir / "w600k_r50.onnx", Path(s.swapper or DEFAULT_SWAPPER)]
    if s.restore > 0:
        needed.append(Path(s.gfpgan or DEFAULT_GFPGAN))
    return [str(p) for p in needed if not p.is_file()]


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)  # chemins avec accents sous Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible : {path}")
    return img


def detect_faces(path, s):
    """Visages trouvés dans une image, du plus grand au plus petit."""
    return models(s)["detector"].detect(read_image(path), s.det_size)


def swap(s, log=print):
    """Remplace un visage de `s.target` par celui de `s.source`. Renvoie (image BGR, chemin du PNG, infos)."""
    missing = check_models(s)
    if missing:
        raise FileNotFoundError("Modèle introuvable :\n  " + "\n  ".join(missing))
    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < 2 * 2**30:
        import chroma_t2i  # VRAM occupée par les modèles Chroma gardés en cache : on la libère

        chroma_t2i.release_cache()
        log("Mémoire GPU libérée (modèles Chroma en cache)")
    m = models(s)
    source_img, target_img = read_image(s.source), read_image(s.target)
    sources = m["detector"].detect(source_img, s.det_size)
    if not sources:
        raise ValueError("Aucun visage détecté dans l'image source.")
    targets = m["detector"].detect(target_img, s.det_size)
    if not targets:
        raise ValueError("Aucun visage détecté dans l'image cible.")
    if s.face_index >= len(targets):
        raise ValueError(f"Visage n° {s.face_index + 1} introuvable : {len(targets)} visage(s) dans l'image cible.")
    source = m["recognizer"].embed(source_img, sources[0])
    target = targets[s.face_index]
    log(f"Visages : {len(sources)} dans la source, {len(targets)} dans la cible (n° {s.face_index + 1} remplacé)")

    fake, matrix = m["swapper"].swap(target_img, target, source)
    swapped, mask = paste_back(target_img, fake, matrix)
    if s.restore > 0:
        restored = m["restorer"].restore(swapped, target)
        swapped = cv2.addWeighted(restored, s.restore, swapped, 1 - s.restore, 0)
    if s.color_match:
        swapped = match_skin_colour(swapped, target_img, mask)
    if s.blend_mask < 1:
        alpha = (mask * s.blend_mask)[:, :, None]
        swapped = (alpha * swapped + (1 - alpha) * target_img).astype(np.uint8)
    # Ressemblance avec la source (empreinte du résultat comparée à celle de la source)
    after = m["detector"].detect(swapped, s.det_size)
    similarity = None
    if after:
        best = min(after, key=lambda f: np.linalg.norm(f.bbox[:2] - target.bbox[:2]))
        emb = m["recognizer"].embed(swapped, best).normed_embedding
        similarity = float(emb @ source.normed_embedding)
        log(f"Ressemblance avec la source : {similarity:.2f} (≥ 0,5 : même personne pour ArcFace)")

    out_dir = Path(s.output_dir or OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    import time

    path = out_dir / f"faceswap_{time.strftime('%Y%m%d-%H%M%S')}.png"
    cv2.imencode(".png", swapped)[1].tofile(str(path))
    return swapped, str(path), dict(similarity=similarity, faces=len(targets),
                                    bbox=[float(v) for v in target.bbox])   # cadre du visage remplacé
