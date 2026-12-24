"""Téléchargement des modèles manquants (bouton « Télécharger » des onglets), rangés comme dans ComfyUI.

Seul ce module accède au réseau, et seulement quand l'utilisateur le demande : la génération reste hors ligne.
Téléchargement par urllib (proxy du système : variables HTTP(S)_PROXY), reprise d'un fichier interrompu
(.part + en-tête Range), archive .zip dépliée (InsightFace buffalo_l).

Sécurité : chaque dépôt Hugging Face est téléchargé à un commit précis (contenu figé, et non « main » qui peut
changer), et chaque gros fichier est vérifié par son empreinte SHA-256 avant d'être gardé ; HTTPS seulement ; le
jeton HF_TOKEN n'est envoyé qu'à huggingface.co, jamais aux serveurs vers lesquels il redirige.

Vérifier les modèles déjà installés :  python downloads.py --verifier [dossier ...]
"""

import hashlib
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
MODELS_DIR = ROOT / "models"
CHUNK = 4 * 2**20
USER_AGENT = "Emaki/1.0 (+https://github.com/jdevfrance/emaki)"
LOW_SPACE_MARGIN = 10 * 2**30  # espace à garder libre après le téléchargement (avertissement en dessous)


# Commit figé de chaque dépôt Hugging Face (relevé le 7 décembre 2026). Pour passer à une nouvelle version d'un
# modèle : mettre à jour le commit ici ET les empreintes SHA-256 des fichiers concernés plus bas.
REVISIONS = {
    "silveroxides/Chroma1-HD-GGUF": "d3b77bf4eb5b84c0b50e9a1e83f6e8074ed85f82",
    "comfyanonymous/flux_text_encoders": "6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5",
    "Comfy-Org/Lumina-Image-2": "5b072540ef86570fecb8249c505f23d5bdeb88cd",
    "lodestones/Chroma1-HD": "0e0c60ece1e82b17cb7f77342d765ba5024c40c0",
    "Phr00t/WAN2.2-14B-Rapid-AllInOne": "30e803babc766d791f140b197aa7bf7f18f6e36d",
    "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers": "b184e23a8a16b20f108f727c902e769e873ffc73",
    "Comfy-Org/Wan-2.2": "5df3a4a3ed0628002308022198249dbbbd045d09",
    "Comfy-Org/Wan-2.1": "d6258323e18f14c60d37899da97ca555f3118259",
    "ezioruan/inswapper_128.onnx": "6ffdf0e83c5996cc425e77b59913fc48d79441be",
    "stabilityai/stable-diffusion-xl-base-1.0": "462165984030d82259a11f4367a4eed129e94a7b",
    "mattmdjaga/segformer_b2_clothes": "584abc1e1d260e23c0fc627c5217a09b2b461046",
}


def hf(repo, path):
    return f"https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{path}"


@dataclass
class Source:
    """Un modèle à télécharger : un fichier, ou un groupe de petits fichiers (configs), ou une archive .zip."""
    label: str
    files: list            # [(url, chemin relatif dans la destination)]
    size: int              # taille connue (octets) ; affinée en ligne pour les gros fichiers
    folder: str = ""       # sous-dossier dans le dossier des modèles (rangement ComfyUI) ; "" : chemin fixe
    zip: bool = False      # archive dépliée dans le dossier de destination
    note: str = ""
    sha256: dict = field(default_factory=dict)  # {chemin relatif: empreinte SHA-256} des fichiers à vérifier

    @property
    def single(self):
        return len(self.files) == 1 and not self.zip

    @property
    def filename(self):
        return Path(self.files[0][1]).name


def _single(label, url, name, size, folder, note="", sha256=""):
    return Source(label, [(url, name)], size, folder, note=note, sha256={name: sha256} if sha256 else {})


def _bundle(label, repo, paths, size, note="", sha256=None):
    """Groupe de fichiers d'un dépôt. Les petits fichiers (configs JSON) sont figés par le commit ; les gros
    (fichiers LFS : tokenizer, CLIP vision) sont en plus vérifiés par leur empreinte."""
    hashes = {p: h for p, h in (sha256 or {}).items() if p in paths}
    return Source(label, [(hf(repo, p), p) for p in paths], size, note=note, sha256=hashes)


# --- Catalogue (tailles et empreintes SHA-256 relevées sur Hugging Face / GitHub) -----------------------------

CHROMA_Q8 = _single("Chroma1-HD Q8_0 (GGUF)", hf("silveroxides/Chroma1-HD-GGUF", "Chroma1-HD-Q8_0.gguf"),
                    "Chroma1-HD-Q8_0.gguf", 9_735_409_824, "unet",
                    "Qualité quasi identique au bf16, moitié moins lourd.",
                    "8c8d66177bfc584573dd21584399ebc1f00bde60acbbc48ac3cc8f58f10c6094")
T5_FP8 = _single("Encodeur T5-XXL fp8", hf("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
                 "t5xxl_fp8_e4m3fn_scaled.safetensors", 5_157_348_688, "text_encoders",
                 sha256="a498f0485dc9536735258018417c3fd7758dc3bccc0a645feaa472b34955557a")
FLUX_VAE = _single("VAE Flux (ae)", hf("Comfy-Org/Lumina-Image-2", "split_files/vae/ae.safetensors"),
                   "ae.safetensors", 335_304_388, "vae",
                   sha256="afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38")
CHROMA_CONFIGS = _bundle("Configs + tokenizer Chroma (sans poids)", "lodestones/Chroma1-HD", [
    "model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json", "tokenizer/added_tokens.json",
    "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer_config.json",
    "transformer/config.json", "vae/config.json"], 820_000,
    sha256={"tokenizer/spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"})

AIO_REPO = "Phr00t/WAN2.2-14B-Rapid-AllInOne"
AIO_I2V = _single("Wan 2.2 Rapid AIO I2V v10", hf(AIO_REPO, "v10/wan2.2-i2v-rapid-aio-v10.safetensors"),
                  "wan2.2-i2v-rapid-aio-v10.safetensors", 23_387_046_451, "checkpoints",
                  "Version I2V classique : garde bien le visage de l'image de départ.",
                  "fe9cb6ce4abfa2beed7a954d33550828d68dd48ff2d17cbb5e583b962dea7809")
AIO_MEGA = _single("Wan 2.2 Rapid AIO MEGA v12", hf(AIO_REPO, "Mega-v12/wan2.2-rapid-mega-aio-v12.safetensors"),
                   "wan2.2-rapid-mega-aio-v12.safetensors", 23_284_017_800, "checkpoints",
                   "Version MEGA (VACE) : meilleur suivi de caméra, visage parfois moins fidèle.",
                   "f7a5ac03b86bd8fc935fd7fa74b778b2842a80ab3228e5993fbeeab64239a5b8")
_WAN_REPO = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
_WAN_BASE = ["model_index.json", "scheduler/scheduler_config.json", "text_encoder/config.json",
             "tokenizer/special_tokens_map.json", "tokenizer/spiece.model", "tokenizer/tokenizer.json",
             "tokenizer/tokenizer_config.json", "transformer/config.json", "vae/config.json"]
_WAN_CLIP = ["image_encoder/config.json", "image_encoder/model.safetensors", "image_processor/preprocessor_config.json"]
_WAN_SHA = {"tokenizer/spiece.model": "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
            "tokenizer/tokenizer.json": "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef",
            "image_encoder/model.safetensors": "f5c0bbf4f43f319a80335387d371742333807589c5bb4130a1a2a5d4abf6bf72"}
WAN_CONFIGS_CLIP = _bundle("Configs, tokenizer et CLIP vision Wan 2.1", _WAN_REPO, _WAN_BASE + _WAN_CLIP,
                           1_285_830_000, "CLIP vision : utilisé par les versions I2V de l'AIO.", _WAN_SHA)
WAN_CONFIGS = _bundle("Configs + tokenizer Wan 2.1 (sans poids)", _WAN_REPO, _WAN_BASE, 21_610_000, sha256=_WAN_SHA)

WAN22 = "Comfy-Org/Wan-2.2"   # anciennement Comfy-Org/Wan_2.2_ComfyUI_Repackaged
WAN21 = "Comfy-Org/Wan-2.1"   # anciennement Comfy-Org/Wan_2.1_ComfyUI_repackaged
S2V_FP8 = _single("Transformer Wan 2.2 S2V 14B fp8", hf(WAN22, "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors"),
                  "wan2.2_s2v_14B_fp8_scaled.safetensors", 16_394_832_474, "diffusion_models",
                  sha256="140e75af5534ac3d91e710d9df756f7032addd64b341ba2c1c70e3e6da9aa216")
WAV2VEC2 = _single("Encodeur audio wav2vec2 large", hf(WAN22, "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors"),
                   "wav2vec2_large_english_fp16.safetensors", 630_997_322, "audio_encoders",
                   sha256="f0017a43ea57ef6b3d4866be607844bbd8cada6d30966f7d70044ed0d63d3f9e")
LIGHTX2V = _single("LoRA lightx2v 4 steps", hf(WAN22, "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"),
                   "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors", 1_226_977_424, "loras",
                   "Facultatif : 4 steps au lieu de 20, environ 10 fois plus rapide.",
                   "698321cb86bd30c4af06c9b84e656a1048c8cb54e06d50694536fb5de37fde41")
UMT5_FP8 = _single("Encodeur de texte UMT5-XXL fp8", hf(WAN21, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
                   "umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6_735_906_897, "text_encoders",
                   "Inutile si vous avez le checkpoint AIO de l'onglet ⑤ : il le contient.",
                   "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68")
WAN_VAE = _single("VAE Wan 2.1", hf(WAN21, "split_files/vae/wan_2.1_vae.safetensors"), "wan_2.1_vae.safetensors",
                  253_815_318, "vae", "Inutile si vous avez le checkpoint AIO de l'onglet ⑤ : il le contient.",
                  "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b")

# Pages Releases de GitHub : pas de commit à figer, l'empreinte relevée garantit le contenu.
BUFFALO_L = Source("InsightFace buffalo_l (détection + empreinte)",
                   [("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip", "buffalo_l.zip")],
                   288_621_354, zip=True, note="Modèles InsightFace : usage non commercial.",
                   sha256={"buffalo_l.zip": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"})
INSWAPPER = _single("inswapper_128", hf("ezioruan/inswapper_128.onnx", "inswapper_128.onnx"), "inswapper_128.onnx",
                    554_253_681, "", "Modèle InsightFace : usage non commercial.",
                    # même empreinte que le fichier publié par InsightFace sur GitHub (release v0.7)
                    "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af")
GFPGAN = _single("GFPGAN v1.4 (restauration)",
                 "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth", "GFPGANv1.4.pth",
                 348_632_874, "", sha256="e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad")
# Modèles facultatifs de l'onglet ④ (installés par telecharger_modeles.ps1 ; vérifiables avec --verifier)
BIREFNET = _single("Détourage BiRefNet",
                   "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
                   "BiRefNet-general-epoch_244.onnx", 972_666_916, "segmentation",
                   sha256="58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c")
SEGFORMER = _single("Zones de la personne (SegFormer vêtements)", hf("mattmdjaga/segformer_b2_clothes", "onnx/model.onnx"),
                    "segformer_b2_clothes.onnx", 110_039_290, "segmentation",
                    sha256="a93a8dac171b5c1fcc53632a8bfc180bfd9759ea69a3e207451bb07f76add54f")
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


class ChecksumError(RuntimeError):
    """Fichier téléchargé dont l'empreinte SHA-256 ne correspond pas : il est supprimé, jamais utilisé."""


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Suit les redirections (CDN de Hugging Face, stockage de GitHub) mais refuse de quitter HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != "https":
            raise urllib.error.HTTPError(newurl, code, f"redirection refusée hors HTTPS : {newurl}", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnlyRedirect)  # garde le proxy du système (HTTP(S)_PROXY)


def _is_hf(url):
    parts = urlparse(url)
    return parts.scheme == "https" and parts.hostname == "huggingface.co"


def _request(url, start=0, end=None):
    if urlparse(url).scheme != "https":
        raise ValueError(f"adresse non HTTPS refusée : {url}")
    headers = {"User-Agent": USER_AGENT}
    if start or end is not None:
        headers["Range"] = f"bytes={start}-{'' if end is None else end}"
    req = urllib.request.Request(url, headers=headers)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and _is_hf(url):
        # En-tête « non redirigé » : envoyé à huggingface.co seulement, pas au CDN ni à un autre serveur.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _open(url, start=0, end=None, timeout=60):
    return _OPENER.open(_request(url, start, end), timeout=timeout)


def remote_size(url, timeout=20):
    """Taille du fichier distant (octets) ou None : requête GET d'un seul octet (suit les redirections du CDN)."""
    try:
        with _open(url, 0, 0, timeout=timeout) as resp:
            content_range = resp.headers.get("Content-Range", "")
            if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                return int(content_range.rsplit("/", 1)[1])
            if resp.status == 200 and resp.headers.get("Content-Length"):
                return int(resp.headers["Content-Length"])
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return None


def file_sha256(path, cancel=None, progress=None):
    """Empreinte SHA-256 d'un fichier (lu par blocs ; progress(octets lus, taille))."""
    h = hashlib.sha256()
    total = Path(path).stat().st_size
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    return h


def _check(part, dest, digest, sha256, url):
    """Garde le fichier si son empreinte est la bonne ; sinon le supprime et lève ChecksumError."""
    if sha256 and digest != sha256.lower():
        part.unlink(missing_ok=True)
        raise ChecksumError(
            f"Empreinte SHA-256 incorrecte pour {Path(dest).name} : fichier supprimé, rien n'a été installé.\n"
            f"attendue : {sha256}\nobtenue  : {digest}\nsource   : {url}\n"
            "Le fichier a été modifié sur le serveur ou abîmé en route (proxy, antivirus). Réessayez ; si "
            "l'erreur persiste, ne l'utilisez pas.")
    part.replace(dest)
    return dest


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


def download_file(url, dest, progress=None, cancel=None, retries=3, sha256=None):
    """Télécharge `url` dans `dest` via un fichier .part, en reprenant où il s'était arrêté.
    progress(octets reçus, total ou None). Lève Cancelled si `cancel` (threading.Event) est déclenché.
    `sha256` : empreinte attendue, calculée pendant le téléchargement (la partie déjà reçue est relue à la
    reprise) ; un fichier qui ne correspond pas est supprimé (ChecksumError) au lieu d'être installé."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = _part(dest)
    last_error = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        # Partie déjà reçue relue avant de rouvrir la connexion (un gros fichier prend quelques secondes).
        prefix = file_sha256(part, cancel) if (sha256 and have) else None
        try:
            resp = _open(url, have)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # déjà complet
                return _check(part, dest, prefix.hexdigest() if prefix else None, sha256, url)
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
            if progress and have:
                progress(have, total)
            hasher = prefix if (have and prefix is not None) else hashlib.sha256()
            try:
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        if cancel is not None and cancel.is_set():
                            raise Cancelled()
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        hasher.update(chunk)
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
        return _check(part, dest, hasher.hexdigest() if sha256 else None, sha256, url)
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
    url, rel = source.files[0]
    if source.single:
        log(f"{source.label} → {dest}")
        download_file(url, dest, lambda d, t: progress and progress(d, t or source.size), cancel,
                      sha256=source.sha256.get(rel))
        return dest
    if source.zip:
        archive = dest.parent / source.filename
        log(f"{source.label} → {dest}")
        download_file(url, archive, lambda d, t: progress and progress(d, t or source.size), cancel,
                      sha256=source.sha256.get(rel))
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
        download_file(url, target, lambda d, t: progress and progress(before + d, source.size), cancel,
                      sha256=source.sha256.get(rel))
        done += target.stat().st_size
    return dest


# ---------------------------------------------------------------------------
# Vérification des modèles déjà installés
# ---------------------------------------------------------------------------


def known_hashes():
    """{nom de fichier: {empreintes possibles}} pour tous les fichiers du catalogue qui en ont une."""
    table = {}
    for value in globals().values():
        if isinstance(value, Source):
            for rel, digest in value.sha256.items():
                if not value.zip:
                    name = value.filename if value.single else Path(rel).name
                    table.setdefault(name, set()).add(digest)
    return table


def verify_installed(folders, log=print):
    """Recalcule l'empreinte des modèles connus trouvés dans `folders` ; renvoie (bons, mauvais)."""
    table = known_hashes()
    good, bad = [], []
    seen = set()
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.name not in table or not path.is_file() or path.resolve() in seen:
                continue
            seen.add(path.resolve())
            digest = file_sha256(path).hexdigest()
            ok = digest in table[path.name]
            (good if ok else bad).append(path)
            log(f"{'OK      ' if ok else 'DIFFÉRENT'}  {path}")
    return good, bad


def _main(argv):
    if not argv or argv[0] not in ("--verifier", "--verify"):
        print(__doc__)
        return 0
    folders = argv[1:] or [MODELS_DIR, ROOT / "face_swap"]
    print("Vérification des empreintes SHA-256 (quelques minutes pour les gros modèles)…")
    good, bad = verify_installed(folders)
    print(f"\n{len(good)} fichier(s) conforme(s), {len(bad)} différent(s).")
    if bad:
        print("Un fichier « DIFFÉRENT » n'est pas celui du catalogue : version plus récente installée à la main, "
              "ou fichier abîmé ou modifié. Dans le doute, supprimez-le et retéléchargez-le depuis Emaki.")
    return 1 if bad else 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
