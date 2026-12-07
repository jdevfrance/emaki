"""Téléchargement des modèles manquants (bouton « Télécharger » des onglets), rangés comme dans ComfyUI.

Seul ce module accède au réseau, et seulement quand l'utilisateur le demande : la génération reste hors ligne.
Téléchargement par urllib (proxy du système : variables HTTP(S)_PROXY), reprise d'un fichier interrompu
(.part + en-tête Range), vérification de la taille, archive .zip dépliée (InsightFace buffalo_l).
"""

import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
CHUNK = 4 * 2**20
USER_AGENT = "Emaki/1.0 (+https://github.com/jdevfrance/emaki)"
LOW_SPACE_MARGIN = 10 * 2**30  # espace à garder libre après le téléchargement (avertissement en dessous)


def hf(repo, path):
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


@dataclass
class Source:
    """Un modèle à télécharger : un fichier, ou un groupe de petits fichiers (configs), ou une archive .zip."""
    label: str
    files: list            # [(url, chemin relatif dans la destination)]
    size: int              # taille connue (octets) ; affinée en ligne pour les gros fichiers
    folder: str = ""       # sous-dossier dans le dossier des modèles (rangement ComfyUI) ; "" : chemin fixe
    zip: bool = False      # archive dépliée dans le dossier de destination
    note: str = ""

    @property
    def single(self):
        return len(self.files) == 1 and not self.zip

    @property
    def filename(self):
        return Path(self.files[0][1]).name


def _single(label, url, name, size, folder, note=""):
    return Source(label, [(url, name)], size, folder, note=note)


def _bundle(label, repo, paths, size, note=""):
    return Source(label, [(hf(repo, p), p) for p in paths], size, note=note)


# --- Catalogue (tailles relevées sur Hugging Face / GitHub) -------------------------------------------------

CHROMA_Q8 = _single("Chroma1-HD Q8_0 (GGUF)", hf("silveroxides/Chroma1-HD-GGUF", "Chroma1-HD-Q8_0.gguf"),
                    "Chroma1-HD-Q8_0.gguf", 9_735_409_824, "unet",
                    "Qualité quasi identique au bf16, moitié moins lourd.")
T5_FP8 = _single("Encodeur T5-XXL fp8", hf("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
                 "t5xxl_fp8_e4m3fn_scaled.safetensors", 5_157_348_688, "text_encoders")
FLUX_VAE = _single("VAE Flux (ae)", hf("Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors"),
                   "ae.safetensors", 335_304_388, "vae")
CHROMA_CONFIGS = _bundle("Configs + tokenizer Chroma (sans poids)", "lodestones/Chroma1-HD", [
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "tokenizer/added_tokens.json",
    "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
    "transformer/config.json", "vae/config.json"], 820_000)

AIO_REPO = "Phr00t/WAN2.2-14B-Rapid-AllInOne"
AIO_I2V = _single("Wan 2.2 Rapid AIO I2V v10", hf(AIO_REPO, "v10/wan2.2-i2v-rapid-aio-v10.safetensors"),
                  "wan2.2-i2v-rapid-aio-v10.safetensors", 23_387_046_451, "checkpoints",
                  "Version I2V classique : garde bien le visage de l'image de départ.")
AIO_MEGA = _single("Wan 2.2 Rapid AIO MEGA v12", hf(AIO_REPO, "Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors"),
                   "wan2.2-rapid-mega-aio-v12.safetensors", 23_284_017_800, "checkpoints",
                   "Version MEGA (VACE) : meilleur suivi de caméra, visage parfois moins fidèle.")
_WAN_REPO = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
_WAN_BASE = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
             "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer.json",
             "tokenizer/tokenizer_config.json", "transformer/config.json", "vae/config.json"]
_WAN_CLIP = ["image_encoder/config.json", "image_encoder/model.safetensors", "image_processor/preprocessor_config.json"]
WAN_CONFIGS_CLIP = _bundle("Configs, tokenizer et CLIP vision Wan 2.1", _WAN_REPO, _WAN_BASE + _WAN_CLIP,
                           1_285_830_000, "CLIP vision : utilisé par les versions I2V de l'AIO.")
WAN_CONFIGS = _bundle("Configs + tokenizer Wan 2.1 (sans poids)", _WAN_REPO, _WAN_BASE, 21_610_000)

WAN22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
WAN21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
S2V_FP8 = _single("Transformer Wan 2.2 S2V 14B fp8", hf(WAN22, "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors"),
                  "wan2.2_s2v_14B_fp8_scaled.safetensors", 16_394_832_474, "diffusion_models")
WAV2VEC2 = _single("Encodeur audio wav2vec2 large", hf(WAN22, "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors"),
                   "wav2vec2_large_english_fp16.safetensors", 630_997_322, "audio_encoders")
LIGHTX2V = _single("LoRA lightx2v 4 steps", hf(WAN22, "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"),
                   "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1_226_977_424, "loras",
                   "Facultatif : 4 steps au lieu de 20, environ 10 fois plus rapide.")
UMT5_FP8 = _single("Encodeur de texte UMT5-XXL fp8", hf(WAN21, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
                   "umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6_735_906_897, "text_encoders",
                   "Inutile si vous avez le checkpoint AIO de l'onglet ⑤ : il le contient.")
WAN_VAE = _single("VAE Wan 2.1", hf(WAN21, "split_files/vae/wan_2.1_vae.safetensors"), "wan_2.1_vae.safetensors",
                  253_815_318, "vae", "Inutile si vous avez le checkpoint AIO de l'onglet ⑤ : il le contient.")

BUFFALO_L = Source("InsightFace buffalo_l (détection + empreinte)",
                   [("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "buffalo_l.zip")],
                   288_000_000, zip=True, note="Modèles InsightFace : usage non commercial.")
INSWAPPER = _single("inswapper_128", hf("ezioruan/inswapper_128.onnx", "inswapper_128.onnx"), "inswapper_128.onnx",
                    554_253_681, "", "Modèle InsightFace : usage non commercial.")
GFPGAN = _single("GFPGAN v1.4 (restauration)",
                 "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth", "GFPGANv1.4.pth",
                 348_632_874, "")
_SDXL_TOK = ["merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]
SDXL_CONFIGS = _bundle("Configs + tokenizers SDXL (sans poids)", "stabilityai/stable-diffusion-xl-base-1.0",
                       ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
                        "text_encoder_2/config.json", "unet/config.json", "vae/config.json"]
                       + [f"tokenizer/{f}" for f in _SDXL_TOK] + [f"tokenizer_2/{f}" for f in _SDXL_TOK], 4_100_000)


@dataclass
class Need:
    """Un composant manquant d'un onglet : une ou plusieurs sources au choix, où le ranger, quoi mettre à jour."""
    title: str
    choices: list
    target: object = None          # fonction (source, dossier des modèles) -> chemin final ; None : rangement ComfyUI
    apply: object = None           # fonction (chemin final) appelée après le téléchargement
    optional: bool = False
    choice: int = 0
    enabled: bool = True

    @property
    def source(self):
        return self.choices[self.choice]

    def destination(self, models_root):
        if self.target is not None:
            return Path(self.target(self.source, models_root))
        return Path(models_root) / self.source.folder / self.source.filename

    def uses_models_root(self):
        return self.target is None


@dataclass
class Plan:
    """Téléchargements choisis : octets restant à télécharger et espace libre, par disque."""
    items: list = field(default_factory=list)  # [(need, destination)]

    def remaining(self, need, dest):
        """Octets encore à télécharger (moins ce qu'un téléchargement interrompu a déjà récupéré)."""
        total = need.source.size
        if need.source.single:
            part = _part(dest)
            if part.exists():
                total -= min(part.stat().st_size, total)
        return max(0, total)

    def by_disk(self):
        disks = {}
        for need, dest in self.items:
            anchor = existing_parent(dest)
            key = disk_id(anchor)
            entry = disks.setdefault(key, {"label": disk_label(anchor), "free": free_bytes(anchor), "needed": 0})
            entry["needed"] += self.remaining(need, dest)
        for entry in disks.values():
            entry["after"] = entry["free"] - entry["needed"]
            entry["status"] = ("insufficient" if entry["after"] < 0
                               else "low" if entry["after"] < LOW_SPACE_MARGIN else "ok")
        return disks


# ---------------------------------------------------------------------------
# Disque
# ---------------------------------------------------------------------------


def existing_parent(path):
    path = Path(path).absolute()
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def free_bytes(path):
    return shutil.disk_usage(existing_parent(path)).free


def disk_id(path):
    path = existing_parent(path)
    drive = os.path.splitdrive(str(path))[0]
    return drive.upper() if drive else os.stat(path).st_dev


def disk_label(path):
    path = existing_parent(path)
    drive = os.path.splitdrive(str(path))[0]
    if drive:
        return f"Disque {drive.upper()}"
    # Linux / macOS : point de montage
    mount = path
    while not os.path.ismount(mount) and mount.parent != mount:
        mount = mount.parent
    return f"Disque {mount}"


def fmt_size(n):
    n = float(n)
    for unit, scale in (("Go", 2**30), ("Mo", 2**20), ("ko", 2**10)):
        if abs(n) >= scale:
            return f"{n / scale:.1f} {unit}".replace(".", ",")
    return f"{int(n)} o"


# ---------------------------------------------------------------------------
# Réseau
# ---------------------------------------------------------------------------


class Cancelled(Exception):
    """Téléchargement annulé par l'utilisateur."""


def _request(url, start=0, end=None):
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    if start or end is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    return urllib.request.Request(url, headers=headers)


def remote_size(url, timeout=20):
    """Taille du fichier distant (octets) ou None : requête GET d'un seul octet (suit les redirections du CDN)."""
    try:
        with urllib.request.urlopen(_request(url, 0, 0), timeout=timeout) as resp:
            content_range = resp.headers.get("Content-Range", "")
            if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                return int(content_range.rsplit("/", 1)[1])
            if resp.status == 200 and resp.headers.get("Content-Length"):
                return int(resp.headers["Content-Length"])
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return None


def refresh_sizes(sources, stop=None):
    """Met à jour la taille des gros fichiers d'après le serveur (les tailles du catalogue restent sinon)."""
    for source in sources:
        if stop and stop():
            return
        if source.single or source.zip:
            size = remote_size(source.files[0][0])
            if size:
                source.size = size


def _part(dest):
    dest = Path(dest)
    return dest.with_name(dest.name + ".part")


def download_file(url, dest, progress=None, cancel=None, retries=3):
    """Télécharge `url` dans `dest` via un fichier .part, en reprenant où il s'était arrêté.
    progress(octets reçus, total ou None). Lève Cancelled si `cancel` (threading.Event) est déclenché."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = _part(dest)
    last_error = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        try:
            resp = urllib.request.urlopen(_request(url, have), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # déjà complet
                part.replace(dest)
                return dest
            last_error = e
            if e.code in (401, 403, 404):
                break
            time.sleep(2 * (attempt + 1))
            continue
        except (urllib.error.URLError, OSError) as e:
            last_error = e
            time.sleep(2 * (attempt + 1))
            continue
        with resp:
            if have and resp.status != 206:  # le serveur ignore la reprise : on repart de zéro
                have = 0
            length = resp.headers.get("Content-Length")
            total = have + int(length) if length and length.isdigit() else None
            done = have
            try:
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise Cancelled()
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                last_error = e
                time.sleep(2 * (attempt + 1))
                continue
        if total is not None and done != total:
            last_error = OSError(f"téléchargement incomplet ({done} / {total} octets)")
            continue
        part.replace(dest)
        return dest
    raise RuntimeError(f"Échec du téléchargement de {url} :\n{last_error}")


def extract_zip(archive, folder):
    """Déplie l'archive dans `folder` ; un dossier racine unique dans l'archive (ex. buffalo_l/) est retiré."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        tops = {n.split("/", 1)[0] for n in names}
        strip = next(iter(tops)) + "/" if len(tops) == 1 and all("/" in n for n in names) else ""
        for name in names:
            rel = name[len(strip):] if strip and name.startswith(strip) else name
            target = (folder / rel).resolve()
            if folder.resolve() not in target.parents:  # chemin suspect (../) : ignoré
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def fetch(need, dest, progress=None, cancel=None, log=print):
    """Télécharge la source choisie de `need` vers `dest` (fichier, dossier de configs ou dossier d'archive).
    progress(octets reçus pour ce composant, total du composant)."""
    source = need.source
    dest = Path(dest)
    if source.single:
        log(f"{source.label} → {dest}")
        download_file(source.files[0][0], dest, lambda d, t: progress and progress(d, t or source.size), cancel)
        return dest
    if source.zip:
        archive = dest.parent / source.filename
        log(f"{source.label} → {dest}")
        download_file(source.files[0][0], archive, lambda d, t: progress and progress(d, t or source.size), cancel)
        extract_zip(archive, dest)
        archive.unlink(missing_ok=True)
        return dest
    # Groupe de fichiers : seuls les manquants sont téléchargés.
    done = 0
    log(f"{source.label} → {dest}")
    for url, rel in source.files:
        target = dest / rel
        if target.is_file():
            continue
        before = done
        download_file(url, target, lambda d, t: progress and progress(before + d, source.size), cancel)
        done += target.stat().st_size
    return dest
