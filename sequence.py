"""Séquences image → vidéo (onglet ⑦) : plusieurs clips Wan 2.2 enchaînés, chacun partant de la dernière image du
précédent, assemblés en une seule vidéo.

Une séquence vit dans son propre dossier, sous sequences/ (réglable dans les Préférences) :

    sequences/<nom>_<date>/
        sequence.json      plans, prompts, seeds, réglages : rouvrir la séquence, la reprendre, la modifier
        plans.txt          les prompts en texte simple (« 1 : … ») : Bloc-notes, rechargeable
        depart.png         image de départ du plan 1 (copie : la séquence ne dépend plus du fichier d'origine)
        plan_01.mp4        clip de chaque plan
        plan_01_fin.png    dernière image du plan (PNG, sans perte)
        plan_01_raccord.png  cette image aux couleurs recalées sur depart.png : image de départ du plan suivant
        …
        sequence.mp4       tous les plans bout à bout

Dérive des couleurs : chaque plan part d'une image déjà passée par le VAE de Wan ; sur plusieurs plans, saturation,
contraste et teinte dérivent. Avec color_fix > 0, la dernière image de chaque plan est recalée sur les couleurs de
l'image de départ (moyenne et écart type de chaque canal Lab, méthode de Reinhard, écarts bornés) avant de servir
de départ au plan suivant ; à décocher si la lumière doit changer au cours de la séquence.

Raccord net : le plan suivant commence sur la dernière image du précédent ; à l'assemblage, la 1re image des plans
2 et suivants (identique à la dernière du plan d'avant) est retirée, pour ne pas marquer d'arrêt.

Coupe (Plan.cut) : un plan peut repartir de sa propre image (plan_NN_coupe.png, dans le dossier) au lieu de la fin
du plan précédent : changement de plan franc, comme au montage. Il ne dépend alors plus des plans d'avant (refaire
un plan ne touche que les plans jusqu'à la coupe suivante) ; ses raccords sont recalés sur les couleurs de son
image, et sa 1re image est gardée à l'assemblage. Utilisé par le storyboard (storyboard.py).

Départ : une image choisie, ou un prompt (start_mode « prompt ») dont l'image est créée par Chroma (réglages de
l'onglet ②) avant le plan 1 ; le prompt qui a produit depart.png est gardé (start_image_prompt).

Ce module ne dépend ni de torch ni de Tk : la génération (i2v.generate) et l'amélioration du prompt (Ollama) lui
sont passées en paramètres, ce qui permet de le tester sans GPU.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import prompt_parts   # prompts par catégories : étiquetés ici, texte suivi pour Wan et Chroma

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
SEQUENCES_DIR = ROOT / "sequences"
FILE = "sequence.json"
START = "depart.png"
OUTPUT = "sequence.mp4"
TEXT = "plans.txt"                 # les prompts en texte simple (« 1 : … »), réécrit à chaque enregistrement
THREAD_LABEL = "Fil conducteur"
START_LABEL = "Départ"
START_MODES = ("image", "prompt")
# Étapes d'une séquence (barre d'étapes de l'onglet ⑦) : clé, libellé
STEPS = (("describe", "Décrire"), ("image", "Image de départ"), ("adapt", "Adapter"), ("generate", "Générer"),
         ("review", "Vérifier"))


def file_signature(path) -> str:
    """Taille et date d'un fichier : change dès qu'il est réécrit (image de départ, vidéo assemblée)."""
    try:
        st = Path(path).stat()
    except (OSError, TypeError):
        return ""
    return f"{st.st_size}:{st.st_mtime_ns}"
FORMAT = 1
FRAME_CHOICES = (33, 49, 65, 81)   # 4k+1 ; à 16 FPS : ≈ 2, 3, 4 et 5 s
SEED_MODES = {"incremented": "Incrémenté à chaque plan", "fixed": "Fixe (le même pour tous)",
              "random": "Aléatoire à chaque plan"}


class Cancelled(Exception):
    pass


@dataclass
class Plan:
    prompt: str = ""
    frames: int = 81
    auto_improve: bool = False     # améliorer avec Ollama juste avant de générer ce plan (au fil de l'eau)
    status: str = "todo"           # todo, done, error
    video: str = ""                # nom du fichier dans le dossier de la séquence
    last_frame: str = ""
    used_prompt: str = ""          # prompt réellement envoyé à Wan (après amélioration automatique)
    seed: int | None = None        # seed utilisé
    error: str = ""
    link_frame: str = ""           # dernière image aux couleurs recalées (départ du plan suivant), vide sinon
    reseed: int = 0                # +1 à chaque « ↻ Refaire » : un autre seed, donc un autre résultat
    cut: str = ""                  # coupe : image de départ propre au plan (fichier du dossier), vide = suite

    @property
    def done(self) -> bool:
        return self.status == "done"


@dataclass
class Sequence:
    name: str = "sequence"
    folder: str = ""
    thread: str = ""               # fil conducteur : l'histoire ou l'ambiance de toute la séquence
    plans: list = field(default_factory=lambda: [Plan()])
    width: int | None = None       # fixés au 1er plan (tous les plans ont la même taille)
    height: int | None = None
    fps: int = 16
    seed_mode: str = "incremented"
    seed: int | None = None        # seed du plan 1 (None : aléatoire)
    created: str = ""
    start_mode: str = "image"      # « image » : image choisie ; « prompt » : image créée par Chroma (onglet ②)
    start_prompt: str = ""         # prompt Chroma de l'image de départ (mode « prompt »)
    start_format: str = ""         # format de cette image (libellé des formats de ②) ; vide : celui de ②
    start_image_prompt: str = ""   # prompt qui a produit depart.png (vide : image choisie)
    color_fix: float = 1.0         # recalage des couleurs aux raccords : 0 aucun, 0.5 léger, 1 complet
    adapted_image: str = ""        # signature de depart.png quand les plans ont été écrits ou adaptés d'après elle
    reviewed: str = ""             # signature de sequence.mp4 quand elle a été regardée (étape « Vérifier »)
    output: str = ""               # vidéo assemblée

    # ------------------------------------------------------------------ fichiers
    @property
    def path(self) -> Path:
        return Path(self.folder)

    def file(self, name: str) -> Path | None:
        return self.path / name if name else None

    @property
    def start_image(self) -> Path | None:
        path = self.path / START
        return path if self.folder and path.is_file() else None

    def start_prompt_changed(self) -> bool:
        """Mode prompt : depart.png absente, ou créée depuis un autre prompt (à recréer)."""
        if self.start_mode != "prompt":
            return False
        return not self.start_image or not prompt_parts.same(
            self.start_prompt, self.start_image_prompt, "chroma")

    def set_start_image(self, source, prompt: str = "") -> Path:
        """Copie l'image dans le dossier (en PNG) ; les plans déjà générés ne valent plus rien. prompt : celui
        qui a créé l'image (mode prompt), vide pour une image choisie."""
        from PIL import Image, ImageOps

        self.path.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.save(self.path / START)
        self.start_image_prompt = prompt or ""
        self.width = self.height = None
        self.invalidate_from(0)
        return self.path / START

    def start_for(self, index: int) -> Path | None:
        """Image de départ du plan `index` : depart.png pour le 1er, l'image de la coupe pour un plan coupé, sinon
        la dernière image du plan précédent (sa version aux couleurs recalées s'il y en a une)."""
        if index == 0:
            return self.start_image
        if index < len(self.plans) and self.plans[index].cut:   # index = nombre de plans : fin du dernier
            path = self.file(self.plans[index].cut)
            return path if path.is_file() else None
        previous = self.plans[index - 1]
        if not previous.done:
            return None
        link = self.file(previous.link_frame)
        if link is not None and link.is_file():
            return link
        path = self.file(previous.last_frame)
        return path if path is not None and path.is_file() else None

    def is_cut(self, index: int) -> bool:
        return 0 < index < len(self.plans) and bool(self.plans[index].cut)

    def block_start(self, index: int) -> int:
        """Premier plan du bloc continu qui contient `index` (le plan 1 ou la dernière coupe avant lui)."""
        while index > 0 and not self.is_cut(index):
            index -= 1
        return max(index, 0)

    def block_end(self, index: int) -> int:
        """Dernier plan du bloc continu qui contient `index` (juste avant la coupe suivante)."""
        index += 1
        while index < len(self.plans) and not self.is_cut(index):
            index += 1
        return index - 1

    def reference_for(self, index: int) -> Path | None:
        """Image dont les raccords du plan `index` reprennent les couleurs : celle de la coupe du bloc, sinon
        depart.png."""
        first = self.block_start(index)
        return self.start_for(first) if first else self.start_image

    def cut_image_path(self, index: int) -> Path:
        return self.path / f"plan_{index + 1:02d}_coupe.png"

    def set_cut(self, index: int, source=None) -> list[int]:
        """Fait du plan `index` (pas le 1er) une coupe qui part de l'image `source` (copiée en PNG dans le
        dossier) ; source None : plus de coupe, le plan reprend la fin du précédent. Les plans qui en dépendaient
        sont à refaire ; renvoie ceux qui étaient faits."""
        if not 0 < index < len(self.plans):
            raise ValueError("Le premier plan part de l'image de départ de la séquence : pas de coupe possible.")
        plan = self.plans[index]
        if source is None:
            if not plan.cut:
                return []
            plan.cut = ""
            return self.invalidate_from(index)
        from PIL import Image, ImageOps

        self.path.mkdir(parents=True, exist_ok=True)
        target = self.cut_image_path(index)
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.save(target)
        plan.cut = target.name
        return self.invalidate_from(index)

    def plan_link_frame(self, index: int) -> Path:
        return self.path / f"plan_{index + 1:02d}_raccord.png"

    def refresh_link(self, index: int) -> dict | None:
        """Recalcule l'image de raccord du plan `index` (fait) avec le réglage actuel color_fix : recalée sur
        depart.png, ou aucune (le plan suivant part alors de la dernière image brute). Renvoie les écarts corrigés,
        ou None."""
        plan = self.plans[index]
        last = self.file(plan.last_frame)
        if not plan.done or last is None or not last.is_file():
            return None
        reference_path = self.reference_for(index)
        if self.color_fix <= 0 or not reference_path:
            plan.link_frame = ""
            return None
        from PIL import Image

        with Image.open(last) as image, Image.open(reference_path) as reference:
            fixed, info = match_colors(image, reference, self.color_fix)
        target = self.plan_link_frame(index)
        fixed.save(target)
        plan.link_frame = target.name
        return info

    def plan_video(self, index: int) -> Path:
        return self.path / f"plan_{index + 1:02d}.mp4"

    def plan_last_frame(self, index: int) -> Path:
        return self.path / f"plan_{index + 1:02d}_fin.png"

    # ------------------------------------------------------------------ étapes
    def mark_adapted(self):
        """Les plans viennent d'être écrits ou adaptés d'après l'image de départ actuelle."""
        self.adapted_image = file_signature(self.start_image) if self.start_image else ""

    def mark_reviewed(self):
        """La séquence assemblée a été regardée."""
        self.reviewed = file_signature(self.file(self.output)) if self.output else ""

    def step_states(self) -> dict:
        """État de chaque étape de STEPS : « done », « current » (la première à faire), « todo » ou « skipped »
        (Adapter, passée : des plans sont déjà générés sans adaptation)."""
        has_output = bool(self.output and self.file(self.output) is not None and self.file(self.output).is_file())
        done = {
            "describe": bool(self.plans) and all(p.prompt.strip() for p in self.plans),
            "image": bool(self.start_image) and not self.start_prompt_changed(),
            "adapt": bool(self.start_image) and self.adapted_image == file_signature(self.start_image),
            "generate": has_output and self.first_todo() is None,
            "review": has_output and self.first_todo() is None and
                      self.reviewed == file_signature(self.file(self.output)),
        }
        states, current = {}, None
        for key, _ in STEPS:
            if done[key]:
                states[key] = "done"
            elif key == "adapt" and (self.done_count() or done["generate"]):
                states[key] = "skipped"
            elif current is None:
                states[key] = current = "current"
            else:
                states[key] = "todo"
        return states

    def current_step(self) -> str | None:
        return next((k for k, v in self.step_states().items() if v == "current"), None)

    # ------------------------------------------------------------------ état
    def first_todo(self) -> int | None:
        return next((i for i, plan in enumerate(self.plans) if not plan.done), None)

    def done_count(self) -> int:
        """Plans faits d'affilée depuis le début (un plan fait après un plan à refaire ne compte pas)."""
        todo = self.first_todo()
        return len(self.plans) if todo is None else todo

    def invalidate_from(self, index: int) -> list[int]:
        """Le plan `index` change (prompt, durée, image de départ) : lui et les suivants sont à refaire, puisque
        chacun part de la dernière image du précédent, jusqu'à la coupe suivante (qui part de sa propre image).
        Renvoie les plans qui étaient faits."""
        changed = []
        index = max(index, 0)
        end = self.block_end(index) + 1 if index < len(self.plans) else index
        for i in range(index, end):
            plan = self.plans[i]
            if plan.status != "todo":
                changed.append(i)
            plan.status, plan.error = "todo", ""
        if changed:
            self.output = ""
        return changed

    def total_seconds(self) -> float:
        joins = sum(1 for i in range(1, len(self.plans)) if not self.is_cut(i))   # 1re image retirée (suite)
        frames = sum(p.frames for p in self.plans) - joins
        return max(frames, 0) / max(self.fps, 1)

    def seed_for(self, index: int, rng=None) -> int:
        import random

        rng = rng or random
        if self.seed_mode == "random" or self.seed is None:
            return rng.randrange(2 ** 32)
        reseed = self.plans[index].reseed if 0 <= index < len(self.plans) else 0
        base = int(self.seed) + reseed * 1000003   # plan refait : seed décalé, reproductible
        if self.seed_mode == "fixed":
            return base % (2 ** 32)
        return (base + index) % (2 ** 32)

    def redo_from(self, index: int) -> list[int]:
        """« ↻ Refaire » sous un raccord : le plan `index` (qui finit sur ce raccord) et les suivants du même bloc
        (jusqu'à la coupe suivante) sont à refaire, avec d'autres seeds ; les autres sont gardés. Renvoie les plans
        à refaire."""
        if not 0 <= index < len(self.plans):
            return []
        end = self.block_end(index) + 1
        for plan in self.plans[index:end]:
            plan.reseed += 1
        self.invalidate_from(index)
        self.output = ""
        return list(range(index, end))

    # ------------------------------------------------------------------ sauvegarde
    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("folder", None)
        data["format"] = FORMAT
        return data

    def save(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / FILE
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)   # jamais de fichier à moitié écrit
        try:   # copie lisible des prompts : à ouvrir dans le Bloc-notes, à recharger ailleurs
            (self.path / TEXT).write_text(plans_to_text(self), encoding="utf-8")
        except OSError:
            pass
        return target

    @classmethod
    def from_dict(cls, data: dict, folder) -> "Sequence":
        names = {f for f in cls.__dataclass_fields__ if f not in ("plans", "folder")}
        plan_names = set(Plan.__dataclass_fields__)
        plans = [Plan(**{k: v for k, v in p.items() if k in plan_names}) for p in data.get("plans") or []
                 if isinstance(p, dict)]
        seq = cls(folder=str(folder), plans=plans or [Plan()], **{k: v for k, v in data.items() if k in names})
        if seq.seed_mode not in SEED_MODES:
            seq.seed_mode = "incremented"
        if seq.start_mode not in START_MODES:
            seq.start_mode = "image"
        for plan in seq.plans:   # un plan marqué fait dont les fichiers ont disparu est à refaire
            if plan.done and not ((seq.path / plan.video).is_file() and (seq.path / plan.last_frame).is_file()):
                plan.status = "todo"
            if plan.link_frame and not (seq.path / plan.link_frame).is_file():
                plan.link_frame = ""
        for i, plan in enumerate(seq.plans):   # coupe dont l'image a disparu : le plan reprend la fin du précédent
            if plan.cut and (i == 0 or not (seq.path / plan.cut).is_file()):
                plan.cut = ""
        try:
            seq.color_fix = min(1.0, max(0.0, float(seq.color_fix)))
        except (TypeError, ValueError):
            seq.color_fix = 1.0
        for i, plan in enumerate(seq.plans):   # plan à refaire : les suivants du même bloc aussi
            if not plan.done and i + 1 < len(seq.plans) and not seq.is_cut(i + 1):
                seq.invalidate_from(i + 1)
        if seq.output and not (seq.path / seq.output).is_file():
            seq.output = ""
        return seq

    @classmethod
    def load(cls, folder) -> "Sequence":
        folder = Path(folder)
        if folder.is_file():   # sequence.json choisi directement
            folder = folder.parent
        data = json.loads((folder / FILE).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"{FILE} : objet JSON attendu")
        return cls.from_dict(data, folder)


# ---------------------------------------------------------------------- couleurs aux raccords
FIX_LIMITS = dict(scale=(0.75, 1.33), shift=(12.0, 8.0, 8.0))   # écarts corrigés au plus (L, a, b)
_RGB_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
_WHITE = (0.95047, 1.0, 1.08883)   # D65


def rgb_to_lab(rgb):
    """sRGB (tableau numpy float, 0 à 1) → Lab (L 0 à 100). En numpy seul : ni OpenCV ni scikit-image."""
    import numpy as np

    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array(_RGB_XYZ, dtype=np.float32).T / np.array(_WHITE, dtype=np.float32)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_rgb(lab):
    """Lab → sRGB (0 à 1, non borné)."""
    import numpy as np

    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array(_WHITE, dtype=np.float32)
    linear = np.clip(xyz @ np.linalg.inv(np.array(_RGB_XYZ, dtype=np.float32)).T, 0.0, None)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def match_colors(image, reference, strength=1.0):
    """Recale les couleurs de `image` sur `reference` (PIL), méthode de Reinhard dans l'espace Lab : pour chaque
    canal, la moyenne et l'écart type sont ramenés vers ceux de la référence. Écarts bornés (FIX_LIMITS) pour ne pas
    effacer un vrai changement de scène ; `strength` (0 à 1) dose la correction. Renvoie (image PIL, écarts)."""
    import numpy as np

    src = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    ref = reference.convert("RGB")
    if ref.size[0] * ref.size[1] > 1024 * 1024:   # statistiques : une version réduite suffit
        ref = ref.copy()
        ref.thumbnail((1024, 1024))
    ref = np.asarray(ref, dtype=np.float32) / 255.0
    lab = rgb_to_lab(src)
    ref_lab = rgb_to_lab(ref)
    strength = max(0.0, min(1.0, float(strength)))
    lo, hi = FIX_LIMITS["scale"]
    info = {}
    for c, name in enumerate(("L", "a", "b")):
        channel = lab[..., c]
        mean, std = float(channel.mean()), float(channel.std())
        ref_mean, ref_std = float(ref_lab[..., c].mean()), float(ref_lab[..., c].std())
        scale = min(hi, max(lo, ref_std / std)) if std > 1e-3 else 1.0
        limit = FIX_LIMITS["shift"][c]
        shift = min(limit, max(-limit, ref_mean - mean))
        target = (channel - mean) * scale + mean + shift
        lab[..., c] = channel + strength * (target - channel)
        info[name] = dict(shift=shift * strength, scale=1 + (scale - 1) * strength)
    out = (np.clip(lab_to_rgb(lab), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    from PIL import Image

    return Image.fromarray(out), info


def describe_fix(info) -> str:
    """Écarts corrigés, en mots : « luminosité +2,1, contraste ×0,95, couleurs a −1,3 b +0,4 »."""
    def num(x, sign=True):
        return (f"{x:+.1f}" if sign else f"{x:.2f}").replace(".", ",").replace("-", "−")
    return (f"luminosité {num(info['L']['shift'])}, contraste ×{num(info['L']['scale'], False)}, "
            f"couleurs a {num(info['a']['shift'])} b {num(info['b']['shift'])}, "
            f"saturation ×{num((info['a']['scale'] + info['b']['scale']) / 2, False)}")


# ---------------------------------------------------------------------- texte simple
def seconds_text(frames: int, fps: int) -> str:
    return f"{frames / max(int(fps or 16), 1):.1f} s".replace(".", ",")


def frames_for(value: float, unit: str, fps: int) -> int:
    """Durée lue dans le texte → nombre d'images de la forme 4k+1 (exigé par Wan), entre 5 et 161."""
    unit = (unit or "").lower()
    if unit.startswith(("i", "f")) or (not unit and value > 20):   # « 81 images », « 81 f », ou 81 tout court
        count = value
    else:                                                            # secondes : « 5 s », « 5,1 s », « 5 »
        count = value * max(int(fps or 16), 1)
    return int(min(161, max(5, 4 * round((count - 1) / 4) + 1)))


def plans_to_text(seq: Sequence) -> str:
    """Les plans en texte simple : une ligne « Fil conducteur : … » (s'il y en a un), puis « 1 (5,1 s) : prompt »,
    « 2 (3,1 s) : prompt »… (durée en secondes au FPS de la séquence). Un prompt sur plusieurs lignes garde ses
    lignes (les suivantes sans numéro)."""
    lines = [f"# Séquence Emaki : {seq.name}",
             f"# Durée de chaque plan entre parenthèses ({seq.fps} FPS) : « 1 (5 s) : … » ou « 1 (81 images) : … »"]
    start = (seq.start_prompt or "").strip()
    if start and seq.start_mode == "prompt":
        lines.append(f"{START_LABEL} : " + start.replace("\n", "\n    "))
    thread = (seq.thread or "").strip()
    if thread:
        lines.append(f"{THREAD_LABEL} : " + thread.replace("\n", "\n    "))
    lines.append("")
    for i, plan in enumerate(seq.plans):
        lines.append(f"{i + 1} ({seconds_text(plan.frames, seq.fps)}) : " + plan.prompt.strip().replace("\n", "\n    "))
    return "\n".join(lines) + "\n"


_NUMBERED = re.compile(r"^\s*(?:plan\s*)?(\d{1,3})\s*"
                       r"(?:[(\[]\s*(\d+(?:[.,]\d+)?)\s*(s|sec|secondes?|i|images?|f|frames?)?\.?\s*[)\]]\s*)?"
                       r"[:.)\-–]\s?(.*)$", re.IGNORECASE)
_THREAD = re.compile(r"^\s*fil(?:\s+conducteur)?\s*:\s?(.*)$", re.IGNORECASE)
_START = re.compile(r"^\s*(?:d[ée]part|image\s+de\s+d[ée]part|prompt\s+de\s+d[ée]part)\s*:\s?(.*)$", re.IGNORECASE)


def parse_plans(text: str, fps: int = 16) -> tuple[str, list[tuple[str, int | None]]]:
    """(fil conducteur, [(prompt, images ou None)]) : voir read_plans_text."""
    data = read_plans_text(text, fps)
    return data["thread"], data["plans"]


def parse_plans_text(text: str) -> tuple[str, list[str]]:
    """Comme parse_plans, sans les durées : (fil conducteur, prompts)."""
    thread, plans = parse_plans(text)
    return thread, [prompt for prompt, _ in plans]


def read_plans_text(text: str, fps: int = 16) -> dict:
    """Lit un texte « 1 : phrase », « 2 : phrase »… (aussi « 1. », « 1) », « Plan 1 : »), avec une durée
    facultative entre parenthèses ou crochets : « 1 (5 s) : », « 1 (5,1 s) : », « 1 [81 images] : ». Renvoie
    dict(start=prompt de l'image de départ (ligne « Départ : »), thread=fil conducteur, plans=[(prompt, images ou
    None)] dans l'ordre des lignes). Une ligne sans numéro continue le prompt
    précédent (ou le fil conducteur) ; lignes vides et lignes commençant par # ignorées. Sans aucun numéro : un plan
    par paragraphe."""
    thread, start, prompts, current, numbered, durations = [], [], [], None, False, []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if current is not thread:   # étiquettes « SUBJECT: », « ### SUBJECT »… des plans (pas la règle de caméra)
            labeled = prompt_parts.normalize_labels(line)
            if labeled != line:
                line = labeled.strip()
        if not line or line.startswith("#"):
            # ligne vide : fin du fil conducteur, et fin du plan si le texte n'a pas de numéros
            if not line and (current is thread or current is start or not numbered):
                current = None
            continue
        m = _START.match(line)
        if m and not prompts:
            start = [m.group(1).strip()]
            current = start
            continue
        m = _THREAD.match(line)
        if m and not prompts:
            thread = [m.group(1).strip()]
            current = thread
            continue
        m = _NUMBERED.match(line)
        if m:
            numbered = True
            prompts.append([prompt_parts.normalize_labels(m.group(4).strip()).strip()])
            durations.append(frames_for(float(m.group(2).replace(",", ".")), m.group(3), fps) if m.group(2) else None)
            current = prompts[-1]
        elif current is not None:
            current.append(line)
        else:
            prompts.append([line])   # texte sans numéros : un plan par paragraphe
            durations.append(None)
            current = prompts[-1]
    def text_of(parts):   # bloc « Negative prompt: … » laissé par Ollama ou un copier-coller : hors du prompt
        kept, negative = prompt_parts.split_negative("\n".join(p for p in parts if p))
        return " ".join(p for p in parts if p).strip() if not negative else " ".join(kept.split())
    joined = [text_of(parts) for parts in prompts]
    return dict(start=text_of(start), thread=text_of(thread), plans=list(zip(joined, durations)))


_CAMERA = re.compile(r"(?:^|[\s.;,])cam[ée]ra\s*:\s*", re.IGNORECASE)


def split_camera(thread: str) -> tuple[str, str]:
    """Fil conducteur → (histoire et ambiance, règle de caméra « Caméra : … »)."""
    text = (thread or "").strip()
    matches = list(_CAMERA.finditer(text))
    if not matches:
        return text, ""
    m = matches[-1]
    return text[:m.start()].strip().rstrip(";,").strip(), text[m.end():].strip()


def join_camera(story: str, camera: str) -> str:
    """Histoire + règle de caméra → fil conducteur « … Caméra : … »."""
    story, camera = (story or "").strip(), (camera or "").strip()
    if not camera:
        return story
    if story and story[-1] not in ".!?…":
        story += "."
    return f"{story} Caméra : {camera}".strip()


def proposal_text(start: str, thread: str, plans, fps: int = 16) -> str:
    """Proposition (prompt de départ, fil conducteur, [(prompt, images)]) → texte des plans « 1 (5,1 s) : … »."""
    lines = []
    if (start or "").strip():
        lines.append(f"{START_LABEL} : {start.strip()}")
    if (thread or "").strip():
        lines.append(f"{THREAD_LABEL} : {thread.strip()}")
    lines.append("")
    for i, (prompt, frames) in enumerate(plans):
        lines.append(f"{i + 1} ({seconds_text(frames or 81, fps)}) : {(prompt or '').strip()}")
    return "\n".join(lines) + "\n"


_NOTES = re.compile(r"^\s*\**\s*(notes?|remarques?)\s*\**\s*:\s*\**\s*(.*)$", re.IGNORECASE)


def split_ollama_answer(text: str) -> tuple[str, list[str]]:
    """Réponse d'Ollama (« ✨ Créer avec Ollama… », « 🔁 Adapter… ») → (texte des plans, notes). Retire les blocs
    de code markdown et le gras éventuels ; les notes commencent à la ligne « NOTES: »."""
    plans, notes, in_notes = [], [], False
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            continue
        m = _NOTES.match(line)
        if m and not in_notes:
            in_notes = True
            if m.group(2).strip():
                notes.append(m.group(2).strip())
            continue
        if in_notes:
            if line.strip():
                notes.append(line.strip().lstrip("-•* ").strip())
        else:
            plans.append(line.replace("**", ""))
    return "\n".join(plans).strip() + "\n", [n for n in notes if n]


def slug(name: str) -> str:
    """Nom de dossier sûr sous Windows (lettres, chiffres, - et _), accents retirés."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text[:40] or "sequence"


def new_folder(name: str, root=None) -> Path:
    root = Path(root or SEQUENCES_DIR)
    base = root / f"{slug(name)}_{time.strftime('%Y%m%d-%H%M%S')}"
    folder, n = base, 2
    while folder.exists():
        folder = base.with_name(f"{base.name}_{n}")
        n += 1
    return folder


def new_sequence(name: str, root=None) -> Sequence:
    folder = new_folder(name, root)
    folder.mkdir(parents=True)
    seq = Sequence(name=(name or "").strip() or "séquence", folder=str(folder), created=time.strftime("%Y-%m-%d %H:%M"))
    seq.save()
    return seq


def fit_size(width, height, area, multiple=16):
    """Comme i2v.fit_size (sans importer torch) : taille multiple de 16, de surface ~area, au format de l'image."""
    scale = (area / (width * height)) ** 0.5
    return (max(multiple, int(round(width * scale / multiple)) * multiple),
            max(multiple, int(round(height * scale / multiple)) * multiple))


# ---------------------------------------------------------------------- génération
def run(seq: Sequence, base, generate, improve=None, log=print, progress=lambda frac, text: None,
        on_plan=lambda index, event, **info: None, cancel=None, only=None, status=lambda **event: None,
        make_start=None, session=None):
    """Génère les plans à faire, du premier non fait jusqu'au dernier (ou seulement `only`), puis assemble.

    base : i2v.Settings de l'onglet ⑤ (modèle, steps, CFG, sampler…) ; image, prompt, frames, seed, taille et
    sortie sont remplacés pour chaque plan. generate(settings, log, progress, status, cancel) → (frames, mp4).
    improve(index, image, prompt) → prompt amélioré (Ollama, plans « améliorer juste avant ») ; en cas d'échec il
    renvoie le prompt d'origine. on_plan(index, event, …) : « start » (settings), « prompt », « done », « error ».
    status : événements détaillés de i2v.generate (étapes, steps), pour le suivi de l'onglet.
    make_start(prompt) → chemin d'une image : mode prompt, crée l'image de départ (Chroma) si elle manque ou si le
    prompt a changé (avant le plan 1 seulement : sinon les plans faits seraient perdus).
    session : i2v.WanSession passée à generate (modèles gardés entre les plans) ; c'est à l'appelant de la vider.
    Renvoie le chemin de la vidéo assemblée (ou None si un seul plan a été demandé)."""
    is_cancelled = (lambda: cancel is not None and cancel.is_set())
    start = seq.first_todo()
    if start is None and only is None:
        log("Tous les plans sont déjà faits : assemblage seul.")
        return assemble(seq, quality=getattr(base, "video_quality", "balanced"), log=log)
    if seq.start_mode == "prompt" and seq.start_prompt_changed() and (start == 0 or not seq.start_image):
        if make_start is None or not seq.start_prompt.strip():
            raise ValueError("Écrivez le prompt de l'image de départ (ou choisissez une image).")
        log("Image de départ : création par Chroma…")
        progress(0.0, "Image de départ (Chroma)")
        path = make_start(seq.start_prompt.strip())
        if is_cancelled():
            raise Cancelled()
        seq.set_start_image(path, prompt=seq.start_prompt.strip())
        seq.save()
        on_plan(-1, "start_image", image=str(seq.start_image))
        start = seq.first_todo()
    if not seq.start_image:
        raise ValueError("Choisissez d'abord l'image de départ de la séquence.")
    # plans à faire (après une coupe, un bloc déjà fait reste tel quel)
    indexes = [only] if only is not None else [i for i in range(start, len(seq.plans)) if not seq.plans[i].done]
    if only is not None and seq.start_for(only) is None and seq.start_image:
        raise ValueError(f"Le plan {only + 1} part de la fin du plan {only} : générez d'abord les plans précédents.")
    for i in indexes:
        if not seq.plans[i].prompt.strip():
            raise ValueError(f"Le prompt du plan {i + 1} est vide.")
    if seq.width is None or seq.height is None:
        from PIL import Image

        with Image.open(seq.start_image) as image:
            area = (base.width * base.height) if getattr(base, "width", None) and getattr(base, "height", None) \
                else getattr(base, "area", 832 * 480)
            seq.width, seq.height = fit_size(*image.size, area)
    seq.fps = int(getattr(base, "fps", seq.fps) or seq.fps)
    total = len(indexes)
    for n, i in enumerate(indexes):
        if is_cancelled():
            raise Cancelled()
        plan = seq.plans[i]
        if i > 0 and seq.plans[i - 1].done:   # réglage des couleurs changé depuis : raccord refait à l'identique
            try:
                seq.refresh_link(i - 1)
            except Exception as e:
                seq.plans[i - 1].link_frame = ""
                log(f"Recalage des couleurs impossible ({e}) ; raccord sans correction.")
        image = seq.start_for(i)
        if image is None:
            raise ValueError(f"Image de départ du plan {i + 1} introuvable : refaites le plan {i}.")
        prompt = plan.prompt.strip()
        if plan.auto_improve and improve is not None:
            log(f"Plan {i + 1} : amélioration du prompt avec Ollama…")
            progress(n / total, f"Plan {i + 1}/{len(seq.plans)} : Ollama")
            try:
                prompt = (improve(i, str(image), prompt) or prompt).strip()
            except Cancelled:
                raise
            except Exception as e:   # Ollama absent, modèle manquant… : le prompt écrit sert tel quel
                log(f"Plan {i + 1} : amélioration impossible ({e}) ; prompt écrit utilisé.")
            if is_cancelled():
                raise Cancelled()
            on_plan(i, "prompt", prompt=prompt)
        prompt = prompt_parts.plain(prompt, "wan")   # Wan lit les cases mises bout à bout, sans étiquette
        plan.used_prompt, plan.seed = prompt, seq.seed_for(i)
        settings = replace(base, image=str(image), prompt=prompt, negative_prompt="", num_frames=int(plan.frames),
                           seed=plan.seed, width=seq.width, height=seq.height, output=str(seq.plan_video(i)),
                           output_dir=str(seq.path))
        log(f"— Plan {i + 1}/{len(seq.plans)} ({plan.frames} images, seed {plan.seed}) —")
        on_plan(i, "start", settings=settings)

        def plan_progress(frac, text, n=n, i=i):
            progress((n + max(0.0, min(1.0, frac))) / total, f"Plan {i + 1}/{len(seq.plans)} : {text}")

        try:
            extra = {"session": session} if session is not None else {}
            frames, output = generate(settings, log=log, progress=plan_progress, status=status, cancel=cancel,
                                      **extra)
        except Exception as e:
            if is_cancelled() or type(e).__name__ == "Cancelled":
                plan.status, plan.error = "todo", ""
                seq.save()
                raise Cancelled() from e
            plan.status, plan.error = "error", str(e)
            seq.save()
            on_plan(i, "error", error=str(e))
            raise
        last = seq.plan_last_frame(i)
        frames[-1].convert("RGB").save(last)
        plan.video, plan.last_frame = Path(output).name, last.name
        plan.status, plan.error = "done", ""
        try:   # raccord : dernière image aux couleurs recalées, départ du plan suivant
            info = seq.refresh_link(i)
            if info:
                log(f"Plan {i + 1} : couleurs du raccord recalées sur l'image de départ ({describe_fix(info)})")
        except Exception as e:   # jamais bloquant : le plan suivant part de l'image brute
            plan.link_frame = ""
            log(f"Plan {i + 1} : recalage des couleurs impossible ({e}) ; raccord sans correction.")
        # plan refait seul : les suivants du bloc partaient de l'ancienne fin (pas ceux d'après une coupe)
        if only is not None and i + 1 < len(seq.plans) and not seq.is_cut(i + 1):
            seq.invalidate_from(i + 1)
        seq.output = ""
        seq.save()
        on_plan(i, "done", frames=frames, video=str(output))
    if only is not None and seq.first_todo() is not None:
        return None
    return assemble(seq, quality=getattr(base, "video_quality", "balanced"), log=log)


# ---------------------------------------------------------------------- assemblage
def assemble_command(ffmpeg, videos, output, codec, cuts=None):
    """Commande ffmpeg : concatène les clips en retirant la 1re image des clips 2 et suivants (raccord net), sauf
    après une coupe (cuts[i] vrai : le clip part de sa propre image, rien n'est en double)."""
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for video in videos:
        cmd += ["-i", str(video)]
    parts = []
    for i in range(len(videos)):
        trim = "trim=start_frame=1," if i and not (cuts and cuts[i]) else ""
        parts.append(f"[{i}:v]{trim}setpts=PTS-STARTPTS,format=yuv420p[v{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[v{i}]" for i in range(len(videos))) + \
        f"concat=n={len(videos)}:v=1:a=0[out]"
    return cmd + ["-filter_complex", graph, "-map", "[out]", *codec,
                  "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                  "-profile:v", "high", "-movflags", "+faststart", "-an", str(output)]


def _ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if not found:
            raise RuntimeError("ffmpeg introuvable (paquet imageio-ffmpeg).")
        return found


def assemble(seq: Sequence, quality="balanced", log=print, ffmpeg=None):
    """Assemble tous les plans faits en sequence.mp4 (NVENC, repli libx264), qualité de l'onglet ⑤."""
    todo = seq.first_todo()
    if todo is not None:
        raise ValueError(f"Le plan {todo + 1} n'est pas encore généré : assemblage impossible.")
    videos = [seq.path / p.video for p in seq.plans]
    missing = [v.name for v in videos if not v.is_file()]
    if missing:
        raise ValueError("Clips introuvables : " + ", ".join(missing))
    output = seq.path / OUTPUT
    if len(videos) == 1:
        shutil.copyfile(videos[0], output)
    else:
        qualities = {"high": (19, 16), "balanced": (23, 18), "compact": (27, 22)}
        cq, crf = qualities.get(quality, qualities["balanced"])
        fps = max(int(seq.fps or 16), 1)
        encoders = [
            ("NVENC", ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
                       "-spatial-aq", "1", "-temporal-aq", "1", "-bf", "3", "-g", str(fps * 4)]),
            ("libx264", ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-g", str(fps * 4)]),
        ]
        exe = ffmpeg or _ffmpeg()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        errors = []
        for name, codec in encoders:
            cuts = [seq.is_cut(i) for i in range(len(seq.plans))]
            proc = subprocess.run(assemble_command(exe, videos, output, codec, cuts), capture_output=True,
                                  creationflags=flags)
            if proc.returncode == 0:
                log(f"Assemblage {name} : {len(videos)} plans")
                break
            errors.append(f"{name} : {proc.stderr.decode(errors='replace').strip()[-300:]}")
        else:
            raise RuntimeError("Échec de l'assemblage :\n" + "\n".join(errors))
    seq.output = output.name
    seq.save()
    log(f"Séquence enregistrée : {output} ({seq.total_seconds():.1f} s)")
    return output
