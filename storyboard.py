"""Storyboard → film (programme « Emaki Storyboard », storyboard_app.py) : une planche de storyboard (ou une image par
plan) devient un film Wan 2.2, plan par plan, avec les coupes du storyboard.

Chaque case est un plan. Un plan est soit une **coupe** (il repart de sa propre image : la case redessinée par Chroma,
ou une photo choisie à sa place), soit une **suite** (il repart de la fin du plan précédent, même lieu, même caméra).
Ollama (modèle avec vision de l'onglet ✍) regarde chaque case avec ses voisines et propose : titre, coupe ou suite,
durée, prompt Chroma pour redessiner la case, prompt Wan du mouvement ; tout reste modifiable.

La génération réutilise le moteur des séquences d'Emaki (sequence.py, onglet ⑦) : tous les plans forment une seule
séquence où les coupes sont des plans à image de départ propre (Plan.cut). Enchaînement, raccords et recalage des
couleurs, modèles Wan gardés d'un plan à l'autre, assemblage : comme dans ⑦.

Un storyboard vit dans son dossier, sous storyboards/ :

    storyboards/<nom>_<date>/
        storyboard.json    plans, prompts, réglages
        planche.png        la planche d'origine (si elle a été chargée)
        cases/             une image par plan (case_01.png…) et la légende de chaque case (legende_01.png…)
        photos/            photos choisies à la place d'une case
        departs/           images de départ des coupes (cases redessinées par Chroma)
        film/              la séquence d'Emaki (sequence.json, plan_01.mp4…, sequence.mp4)
        <nom>.mp4          le film

Ce module ne dépend ni de torch ni de Tk : Wan, Chroma et Ollama lui sont passés en paramètres (tests sans GPU).
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import prompt_parts
import sequence

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
STORYBOARDS_DIR = ROOT / "storyboards"
FILE = "storyboard.json"
BOARD = "planche.png"
FILM = "film"
FORMAT = 1
FRAME_CHOICES = sequence.FRAME_CHOICES        # 33, 49, 65, 81 images : ≈ 2, 3, 4, 5 s à 16 FPS
DEFAULT_FRAMES = 65
DEFAULT_STRENGTH = 0.55     # force du redessin (denoise) : la composition de la case reste, les détails viennent
REDRAW_SIZE = 1024          # côté de l'image redessinée (Chroma) ; Wan la réduit ensuite à la taille du film
REDRAW_WEIGHT = 40          # un redessin compte comme ~40 images de Wan dans l'avancement global
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
# Réglages propres au storyboard (« ⚙ Réglages ») : seuls ceux qui diffèrent d'Emaki (⑤ pour Wan, ② pour Chroma)
# sont gardés ; les autres suivent Emaki. Noms des champs de i2v.Settings et chroma_t2i.T2ISettings.
WAN_KEYS = {"steps": int, "guidance_scale": float, "shift": float, "sampler": str, "scheduler": str,
            "video_quality": str}
CHROMA_KEYS = {"steps": int, "guidance_scale": float, "shift": float, "sampler": str, "scheduler": str}


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------- données
@dataclass
class Shot:
    title: str = ""
    intent: str = ""           # ce que l'auteur veut voir dans ce plan (une phrase) : Ollama s'y tient
    panel: str = ""            # image de la case (cases/case_NN.png), carrée
    caption: str = ""          # légende de la case sur la planche (cases/legende_NN.png), lue par Ollama
    photo: str = ""            # photo qui remplace la case (photos/…) : départ tel quel d'une coupe, sans redessin ;
                               # pour une suite, seulement la référence donnée à Ollama
    cut: bool = True           # coupe (repart de sa propre image) ; False : suite du plan précédent
    prompt: str = ""           # prompt Wan du plan (forme étiquetée, catégories de prompt_parts « wan »)
    redraw: str = ""           # prompt Chroma pour redessiner la case (forme étiquetée « chroma »)
    frames: int = DEFAULT_FRAMES
    start: str = ""            # image de départ préparée (departs/depart_NN.png) : case redessinée
    start_sig: str = ""        # ce qui l'a produite (case, prompt, force) : à refaire si ça change
    analyzed: bool = False     # proposé par Ollama (à vérifier)
    note: str = ""             # remarque d'Ollama (raccord, doute…)


@dataclass
class Storyboard:
    name: str = "storyboard"
    folder: str = ""
    style: str = ""            # style commun (ajouté à l'ambiance de Wan et au rendu de Chroma de chaque plan)
    cast: str = ""             # personnages et objets récurrents : description fixe donnée à Ollama pour chaque plan
    fps: int = 16
    strength: float = DEFAULT_STRENGTH
    color_fix: float = 1.0     # recalage des couleurs aux raccords (dans chaque bloc, sur l'image de sa coupe)
    seed: int | None = None    # seed de Wan (plan 1, puis +1 par plan) ; None : tiré au hasard une fois
    resolution: str = ""       # taille du film (libellé des tailles d'Emaki) ; vide : 512×512
    keep_wan: bool = True      # modèles Wan gardés en RAM d'un plan à l'autre
    wan: dict = field(default_factory=dict)      # réglages de Wan qui diffèrent de ⑤
    chroma: dict = field(default_factory=dict)   # réglages de Chroma (redessin) qui diffèrent de ②
    shots: list = field(default_factory=list)
    created: str = ""
    output: str = ""           # le film (<nom>.mp4)
    format: int = FORMAT

    # ------------------------------------------------------------------ fichiers
    @property
    def path(self) -> Path:
        return Path(self.folder)

    def file(self, name: str) -> Path | None:
        return self.path / name if name else None

    def exists(self, name: str) -> bool:
        path = self.file(name)
        return bool(path is not None and path.is_file())

    @property
    def board(self) -> Path | None:
        path = self.path / BOARD
        return path if self.folder and path.is_file() else None

    @property
    def film_path(self) -> Path:
        return self.path / FILM

    def output_path(self) -> Path:
        return self.path / f"{sequence.slug(self.name)}.mp4"

    def image_of(self, index: int) -> Path | None:
        """Image qui représente le plan : la photo choisie, sinon la case."""
        shot = self.shots[index]
        for name in (shot.photo, shot.panel):
            if self.exists(name):
                return self.file(name)
        return None

    # ------------------------------------------------------------------ coupes et départs
    def is_cut(self, index: int) -> bool:
        """Le 1er plan et un plan marqué coupe repartent de leur propre image (photo, ou case redessinée) ; une suite
        repart de la fin du plan précédent, même avec une photo (elle sert alors de référence à Ollama)."""
        return index == 0 or bool(self.shots[index].cut)

    def blocks(self) -> list[list[int]]:
        """Plans regroupés en blocs continus : chaque bloc commence par une coupe."""
        out = []
        for i in range(len(self.shots)):
            if self.is_cut(i) or not out:
                out.append([i])
            else:
                out[-1].append(i)
        return out

    def start_signature(self, index: int) -> str:
        """Entrées de l'image de départ d'une coupe : photo, ou case + prompt de redessin + force."""
        shot = self.shots[index]
        if shot.photo:
            return "photo:" + sequence.file_signature(self.file(shot.photo))
        parts = ["redraw", sequence.file_signature(self.file(shot.panel)),
                 prompt_parts.canonical(self.redraw_prompt(index), "chroma"), f"{self.strength:.2f}"]
        if self.chroma:   # réglages de Chroma propres au storyboard : les changer refait les redessins
            parts.append(json.dumps(self.chroma, sort_keys=True))
        return "|".join(parts)

    def start_for(self, index: int) -> Path | None:
        """Image de départ prête d'une coupe (photo telle quelle, ou case redessinée à jour), sinon None."""
        shot = self.shots[index]
        if shot.photo:
            return self.file(shot.photo) if self.exists(shot.photo) else None
        if self.exists(shot.start) and shot.start_sig == self.start_signature(index):
            return self.file(shot.start)
        return None

    def needs_redraw(self, index: int) -> bool:
        return self.is_cut(index) and not self.shots[index].photo and self.start_for(index) is None

    def redraw_prompt(self, index: int) -> str:
        """Prompt Chroma du redessin, avec le style commun (rendu)."""
        return with_style(self.shots[index].redraw, self.style, "chroma")

    def wan_prompt(self, index: int) -> str:
        """Prompt Wan du plan (étiqueté), avec le style commun (ambiance)."""
        return with_style(self.shots[index].prompt, self.style, "wan")

    def total_seconds(self) -> float:
        joins = sum(1 for i in range(1, len(self.shots)) if not self.is_cut(i))
        return max(sum(s.frames for s in self.shots) - joins, 0) / max(self.fps, 1)

    # ------------------------------------------------------------------ sauvegarde
    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("folder", None)
        return data

    def save(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / FILE
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def from_dict(cls, data: dict, folder) -> "Storyboard":
        names = {f for f in cls.__dataclass_fields__ if f not in ("shots", "folder")}
        shot_names = set(Shot.__dataclass_fields__)
        shots = [Shot(**{k: v for k, v in s.items() if k in shot_names}) for s in data.get("shots") or []
                 if isinstance(s, dict)]
        sb = cls(folder=str(folder), shots=shots, **{k: v for k, v in data.items() if k in names})
        for shot in sb.shots:
            if shot.frames not in FRAME_CHOICES:
                shot.frames = min(FRAME_CHOICES, key=lambda f: abs(f - int(shot.frames or DEFAULT_FRAMES)))
            for attr in ("panel", "caption", "photo", "start"):
                if getattr(shot, attr) and not sb.exists(getattr(shot, attr)):
                    setattr(shot, attr, "")
        try:
            sb.strength = min(1.0, max(0.05, float(sb.strength)))
        except (TypeError, ValueError):
            sb.strength = DEFAULT_STRENGTH
        sb.wan, sb.chroma = clean_settings(sb.wan, WAN_KEYS), clean_settings(sb.chroma, CHROMA_KEYS)
        if sb.seed is not None:
            try:
                sb.seed = int(sb.seed) % (2 ** 32)
            except (TypeError, ValueError):
                sb.seed = None
        if sb.output and not sb.exists(sb.output):
            sb.output = ""
        return sb

    @classmethod
    def load(cls, folder) -> "Storyboard":
        folder = Path(folder)
        if folder.is_file():   # storyboard.json choisi directement
            folder = folder.parent
        data = json.loads((folder / FILE).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"{FILE} : objet JSON attendu")
        return cls.from_dict(data, folder)


def clean_settings(values, keys: dict) -> dict:
    """Réglages lus d'un fichier : seulement les champs connus, au bon type."""
    out = {}
    for key, kind in keys.items():
        if isinstance(values, dict) and key in values:
            try:
                value = kind(values[key])
            except (TypeError, ValueError):
                continue
            if kind is str and not value.strip():
                continue
            out[key] = value
    return out


def apply_settings(base, values: dict, keys: dict):
    """base (i2v.Settings ou T2ISettings) avec les réglages propres au storyboard."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(base)}
    extra = {k: v for k, v in clean_settings(values, keys).items() if k in names}
    return dataclasses.replace(base, **extra) if extra else base


def redo_all(sb: Storyboard) -> list[int]:
    """Tous les plans du film à refaire (réglages de Wan changés) ; renvoie ceux qui étaient faits."""
    folder = sb.film_path
    if not (folder / sequence.FILE).is_file():
        return []
    film = sequence.Sequence.load(folder)
    done = [i for i, p in enumerate(film.plans) if p.done]
    for plan in film.plans:
        plan.status, plan.error = "todo", ""
    film.output = ""
    film.save()
    return done


_MEDIUM_WORDS = re.compile(r"black\s*(and|&)\s*white|monochrome|\b\d+\s?mm\b|\bfilm\b|grain|contrast|vignette|"
                           r"\bcolou?rs?\b|sepia", re.IGNORECASE)


def with_style(prompt: str, style: str, scheme: str) -> str:
    """Ajoute le style commun à la case d'ambiance (Wan) ou de rendu (Chroma), sauf s'il y est déjà : sans lui, Wan
    revient vite à la couleur et à son propre style (le modèle d'analyse remplit toujours l'ambiance)."""
    style = " ".join((style or "").split()).rstrip(".")
    if not style:
        return prompt or ""
    parts = prompt_parts.parse(prompt or "", scheme)
    tag = "MOOD" if scheme == "wan" else "RENDERING"
    current = parts.values.get(tag, "").strip()
    if scheme == "wan" and current:   # le style dit déjà le support : l'ambiance garde seulement le ton
        clauses = [c.strip() for c in re.split(r"[.;]|,\s(?=black|monochrome|\d+\s?mm|film|heavy|high|deep|soft)",
                                               current) if c.strip()]
        current = ", ".join(c for c in clauses if not _MEDIUM_WORDS.search(c)).strip(" ,")
    if style.lower() not in current.lower():
        parts.values[tag] = (current.rstrip(". ") + ". " if current else "") + style[:1].upper() + style[1:] + "."
    return parts.labeled()


def new_storyboard(name: str, root=None) -> Storyboard:
    root = Path(root or STORYBOARDS_DIR)
    base = root / f"{sequence.slug(name)}_{time.strftime('%Y%m%d-%H%M%S')}"
    folder, n = base, 2
    while folder.exists():
        folder = base.with_name(f"{base.name}_{n}")
        n += 1
    folder.mkdir(parents=True)
    sb = Storyboard(name=(name or "").strip() or "storyboard", folder=str(folder),
                    created=time.strftime("%Y-%m-%d %H:%M"))
    sb.save()
    return sb


def title_from_name(path) -> str:
    """« 05_contrechamp.png » → « Contrechamp » ; « vers_les_etoiles » → « Vers les etoiles »."""
    stem = re.sub(r"^[\s\d._\-]+", "", Path(path).stem)
    stem = " ".join(stem.replace("_", " ").replace("-", " ").split())
    return stem[:1].upper() + stem[1:] if stem else ""


# ---------------------------------------------------------------------- cases
def square(image, size=None):
    """Carré centré (le film est carré, 512×512) ; size : côté final (LANCZOS)."""
    from PIL import Image

    w, h = image.size
    s = min(w, h)
    image = image.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return image.resize((size, size), Image.Resampling.LANCZOS) if size and size != s else image


def detect_panels(image) -> list[tuple]:
    """Cases d'une planche : [(boîte de la case, boîte de sa légende ou None)], dans l'ordre de lecture (rangées
    de haut en bas, cases de gauche à droite). La couleur du fond est celle du bord de la planche ; les rangées de
    cases sont les bandes horizontales surtout « pleines », et dans chaque rangée les cases sont séparées par des
    colonnes de fond (gouttières). La légende est le texte entre la case et la rangée suivante."""
    import numpy as np

    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    h, w, _ = rgb.shape
    border = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3),
                             rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    content = np.abs(rgb - background).sum(axis=2) > 40

    def runs(mask, minimum):
        out, start = [], None
        for i, v in enumerate(list(mask) + [False]):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start >= minimum:
                    out.append((start, i))
                start = None
        return out

    rows = runs(content.mean(axis=1) > 0.3, max(24, h // 12))
    panels = []
    for r, (y0, y1) in enumerate(rows):
        band = content[y0:y1]
        cols = runs(band.mean(axis=0) > 0.02, max(24, w // 12))
        next_top = rows[r + 1][0] if r + 1 < len(rows) else h
        for x0, x1 in cols:
            cell = content[y0:y1, x0:x1]   # bords exacts : premières lignes / colonnes vraiment remplies
            ys = np.where(cell.mean(axis=1) > 0.5)[0]
            xs = np.where(cell.mean(axis=0) > 0.5)[0]
            box = (x0 + (int(xs[0]) if len(xs) else 0), y0 + (int(ys[0]) if len(ys) else 0),
                   x0 + (int(xs[-1]) + 1 if len(xs) else x1 - x0), y0 + (int(ys[-1]) + 1 if len(ys) else y1 - y0))
            caption = None
            below = content[box[3]:next_top, box[0]:box[2]]
            text_rows = np.where(below.mean(axis=1) > 0.005)[0] if below.size else []
            if len(text_rows):
                caption = (box[0], box[3] + int(text_rows[0]), box[2], box[3] + int(text_rows[-1]) + 1)
                caption = (caption[0], max(box[3], caption[1] - 4), caption[2], min(next_top, caption[3] + 4))
            panels.append((box, caption))
    return panels


def _shot_file(sb: Storyboard, folder: str, stem: str) -> Path:
    target = sb.path / folder
    target.mkdir(parents=True, exist_ok=True)
    return target / f"{stem}.png"


def _next_number(sb: Storyboard) -> int:
    used = [int(m.group(1)) for s in sb.shots for m in [re.search(r"case_(\d+)", s.panel or "")] if m]
    return max(used + [len(sb.shots)]) + 1


def import_board(sb: Storyboard, path, size=512) -> list[int]:
    """Planche entière : copiée (planche.png), découpée en cases carrées ; un plan par case, ajouté à la fin.
    Renvoie les plans ajoutés. ValueError si aucune case n'est trouvée."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    found = detect_panels(image)
    if not found:
        raise ValueError("Aucune case trouvée sur cette planche (cases sur fond uni attendues).")
    sb.path.mkdir(parents=True, exist_ok=True)
    image.save(sb.path / BOARD)
    added, number = [], _next_number(sb)
    for box, caption in found:
        inset = 3   # bord de la case (filet) laissé dehors
        cell = image.crop((box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset))
        panel = _shot_file(sb, "cases", f"case_{number:02d}")
        square(cell, size).save(panel)
        shot = Shot(panel=panel.relative_to(sb.path).as_posix(), cut=not sb.shots)
        if caption:
            legend = _shot_file(sb, "cases", f"legende_{number:02d}")
            image.crop(caption).save(legend)
            shot.caption = legend.relative_to(sb.path).as_posix()
        sb.shots.append(shot)
        added.append(len(sb.shots) - 1)
        number += 1
    sb.save()
    return added


def add_images(sb: Storyboard, paths, size=512) -> list[int]:
    """Une image par plan (dans l'ordre des noms) : case carrée, titre tiré du nom du fichier."""
    from PIL import Image, ImageOps

    added, number = [], _next_number(sb)
    for path in sorted((Path(p) for p in paths), key=lambda p: p.name.lower()):
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        panel = _shot_file(sb, "cases", f"case_{number:02d}")
        square(image, size).save(panel)
        sb.shots.append(Shot(title=title_from_name(path), panel=panel.relative_to(sb.path).as_posix(),
                             cut=not sb.shots))
        added.append(len(sb.shots) - 1)
        number += 1
    sb.save()
    return added


def set_photo(sb: Storyboard, index: int, path, size=512) -> Path:
    """Photo à la place de la case (carrée) : départ tel quel si le plan est une coupe, référence pour Ollama si
    c'est une suite ; le raccord ne change pas."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    target = _shot_file(sb, "photos", f"photo_{index + 1:02d}_{int(time.time())}")
    square(image, size).save(target)
    shot = sb.shots[index]
    old = sb.file(shot.photo) if shot.photo else None
    shot.photo = target.relative_to(sb.path).as_posix()
    if old is not None and old.is_file() and old != target:
        old.unlink(missing_ok=True)
    sb.save()
    return target


def clear_photo(sb: Storyboard, index: int):
    shot = sb.shots[index]
    if shot.photo:
        path = sb.file(shot.photo)
        shot.photo = ""
        if path is not None:
            path.unlink(missing_ok=True)
        sb.save()


_INTENT_LINE = re.compile(r"^\s*(?:plan\s*)?(\d{1,3})\s*[:.)\-–]\s*(.*)$", re.IGNORECASE)


def read_intents(text: str) -> dict:
    """Texte « 1 : … », « 2 : … » (une ligne sans numéro continue la précédente ; # : commentaire) →
    {numéro de plan (1…): intention}."""
    out, current = {}, None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            current = None if not line else current
            continue
        m = _INTENT_LINE.match(line)
        if m:
            current = int(m.group(1))
            out[current] = m.group(2).strip()
        elif current is not None:
            out[current] = (out[current] + " " + line).strip()
    return out


def apply_intents(sb: Storyboard, intents: dict) -> list[int]:
    """Range les intentions dans les plans (numéros 1…) ; renvoie les plans changés (index)."""
    changed = []
    for number, text in intents.items():
        i = number - 1
        if 0 <= i < len(sb.shots) and sb.shots[i].intent != text:
            sb.shots[i].intent = text
            changed.append(i)
    sb.save()
    return changed


def move_shot(sb: Storyboard, index: int, step: int) -> int:
    target = index + step
    if not (0 <= index < len(sb.shots) and 0 <= target < len(sb.shots)):
        return index
    sb.shots[index], sb.shots[target] = sb.shots[target], sb.shots[index]
    sb.shots[0].cut = True
    sb.save()
    return target


def remove_shot(sb: Storyboard, index: int):
    if 0 <= index < len(sb.shots):
        del sb.shots[index]
        if sb.shots:
            sb.shots[0].cut = True
        sb.save()


# ---------------------------------------------------------------------- Ollama : analyse des cases
ANALYSIS_SYSTEM = """You turn the panels of a film storyboard into instructions for two local models: Chroma (text to \
image, redraws a panel as a detailed still) and Wan 2.2 (image to video, animates ONE shot from its first image). \
Wan only knows the first image and your PROMPT: every word you write may appear on screen, and anything vague is \
invented by Wan (unnamed "figures" become random people in random clothes, "the depth of the doorway" opens the door).

For ONE shot you receive its panel and, when they exist, the previous and the next panels. Look at them carefully.

Decide:
- TITLE: the short title of the shot (read it on the caption image if there is one; otherwise invent 1 to 3 words, \
in French).
- CUT: "yes" if this shot starts from a new picture (new place, new camera angle, reverse shot, close-up of something \
else, a jump in time); "no" only if it is the direct continuation of the previous shot (same place, same camera \
axis, the previous movement simply goes on). The first shot is always "yes".
- SECONDS: 2, 3, 4 or 5 (enough time for the action; slow contemplative shots 4 or 5).
- REDRAW: a precise description of the panel as a still image, for Chroma, so that the panel can be redrawn with \
much more detail while keeping exactly its composition: what is where in the frame, sizes, light, camera angle, \
medium and rendering (keep black and white if the panel is black and white).
- PROMPT: the motion of the shot for Wan 2.2, in English, present tense, simple concrete sentences.

Rules for PROMPT (Wan follows short, literal prompts best: 40 to 70 words in all):
0. When a DIRECTOR'S INTENTION is given, it decides what happens in the shot: follow it exactly, never add, \
remove or reverse anything from it; the panels only tell you what things look like and where they are.
1. [ACTION] first: what moves and how, in the direction the panel shows (people seen from behind walk AWAY from the \
camera; small distant lights move away and get smaller…), at what speed. Only movements that can be seen.
2. Name every person or thing exactly: never "figures", "people", "silhouettes", "clusters" or "they" alone. Say \
what they are and what they wear, as the panel shows it (dark suits stay dark); when RECURRING CHARACTERS are \
given, copy their description word for word each time they appear, even as distant silhouettes.
3. Nothing new appears, nothing changes nature, nothing comes close to the camera unless the intention says so: no \
new people, no door opening, no room revealed, no explosion, no ship flying at the camera. When the NEXT shot is a \
cut, this shot stays in its own picture and does not lead to the next panel.
4. [CAMERA]: the camera stays completely still by DEFAULT: write "The camera stays completely still (locked-off \
shot)." Move it ONLY if the intention or the title asks for it, with one of these sentences: "The camera slowly \
pushes in toward …" (a title "Zoom avant" means this), "The camera slowly pulls back.", "The camera tracks backward \
in front of …, keeping them the same size.", "The camera pans slowly to the left/right.", "The camera tilts up/down." \
The camera is mentioned ONLY in [CAMERA], once.
5. [ENDING]: one short sentence on the last image, framed like the first (same subjects, same size, same place) \
unless the intention says otherwise; never "close-up", "fills the frame", "becomes the focus", "approaches".
6. [MOOD]: only the emotional tone, 2 to 4 words (e.g. "Silent and solemn."); the medium, colours and grain are \
added by the program, do not write them.
7. NO NEGATIONS, ever: no "not", "never", "no", "without", "does not", "remains closed and does not open". Wan \
reads the words, not the negation: "the door does not open" makes the door open. Describe only what is visible and \
what moves. When the intention says something must NOT happen (a door must stay closed, nobody appears), do not \
mention that thing or that action at all: describe instead what is there and how it moves ("A thin vertical line \
of cold light glows in the darkness and flickers faintly"), and give the shot a small harmless motion (light \
flickering, dust drifting, mist moving) so that Wan does not invent a bigger one.

Answer EXACTLY in this form, nothing else:
TITLE: ...
CUT: yes or no
SECONDS: ...
REDRAW: [MEDIUM] ... [ARRANGEMENT] ... [OBJECTS] ... [SETTING] ... [LIGHTING] ... [CAMERA] ... [RENDERING] ...
PROMPT: [ACTION] ... [SUBJECT] ... [OBJECTS] ... [CAMERA] ... [ENDING] ... [MOOD] ...
NOTE: one short remark in French (doubt, continuity), or nothing

Use ONLY these category labels, each followed by its text; never invent other labels in brackets; leave out a \
label that has nothing to say."""


def image_b64(path, side=512) -> str:
    """Image réduite (JPEG) pour le modèle de vision."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def analysis_request(sb: Storyboard, index: int) -> tuple[str, list[str]]:
    """Texte et images (base64) de la demande pour le plan `index` : la case, sa légende (si la planche en a
    une et que le titre est vide), la case d'avant et celle d'après."""
    shot = sb.shots[index]
    images, lines = [], []
    titles = [f"{i + 1}. {s.title or '?'}" for i, s in enumerate(sb.shots)]
    lines.append(f"SHOT {index + 1} of {len(sb.shots)}.")
    lines.append("All shots in order: " + " | ".join(titles))
    if sb.style.strip():
        lines.append("Common style of the film (keep it in REDRAW rendering and PROMPT mood): " + sb.style.strip())
    if sb.cast.strip():
        lines.append("RECURRING CHARACTERS AND OBJECTS (copy these descriptions word for word whenever they appear): "
                     + " ".join(sb.cast.split()))
    if index > 0 and sb.is_cut(index) and (shot.photo or shot.analyzed):
        lines.append("This shot is a CUT: it starts from its own picture (the panel).")
    current = sb.image_of(index)
    if current is not None:
        images.append(image_b64(current))
        if shot.photo and sb.is_cut(index):
            note = " (a real photograph chosen for this shot; the shot starts from it: describe it as it is)"
        elif shot.photo:
            note = (" (a real photograph showing what this shot should look like; the shot itself starts from the end "
                    "of the previous shot)")
        else:
            note = ""
        lines.append(f"Image {len(images)}: the panel of shot {index + 1}{note}.")
    if shot.caption and not shot.title.strip() and sb.exists(shot.caption):
        images.append(image_b64(sb.file(shot.caption), side=768))
        lines.append(f"Image {len(images)}: the caption written under this panel (read the title on it).")
    elif shot.title.strip():
        lines.append(f"Title of this shot: {shot.title.strip()} (keep it as TITLE).")
    if shot.intent.strip():
        lines.append("DIRECTOR'S INTENTION for this shot (it may be in French; follow it exactly, it overrides your own "
                     "reading of the panel): " + " ".join(shot.intent.split()))
    else:
        lines.append("No intention given: keep the shot simple; the camera stays still unless the title asks for a "
                     "movement.")
    if index > 0 and sb.image_of(index - 1) is not None:
        images.append(image_b64(sb.image_of(index - 1)))
        lines.append(f"Image {len(images)}: the PREVIOUS panel (shot {index}).")
    else:
        lines.append("This is the first shot: CUT is yes.")
    if index + 1 < len(sb.shots) and sb.image_of(index + 1) is not None:
        images.append(image_b64(sb.image_of(index + 1)))
        lines.append(f"Image {len(images)}: the NEXT panel (shot {index + 2}).")
        nxt = sb.shots[index + 1]
        if nxt.cut and (nxt.photo or nxt.analyzed):
            lines.append("The NEXT shot is a CUT (it starts from its own picture): this shot must not show or lead "
                         "to what the next panel shows.")
    else:
        lines.append("This is the last shot.")
    if shot.prompt.strip():
        lines.append("Current motion prompt (improve it, keep its intent): " + prompt_parts.plain(shot.prompt, "wan"))
    return "\n".join(lines), images


_FIELD = re.compile(r"^\s*[*#>\-\s]*(TITLE|CUT|SECONDS|REDRAW|PROMPT|NOTE|NEGATIVE(?:\s+PROMPT)?|NEGATIVES"
                    r"|N[ÉE]GATIF)\s*[*]*\s*:\s*[*]*\s?(.*)$", re.IGNORECASE)


def parse_analysis(text: str) -> dict:
    """Réponse d'Ollama → dict(title, cut, frames, redraw, prompt, note) ; tolérant (markdown, lignes en plus,
    étiquettes de catégories « MEDIUM: » au lieu de « [MEDIUM] »)."""
    fields, current = {}, None
    for raw in (text or "").replace("```", "").splitlines():
        m = _FIELD.match(raw)
        if m:
            current = m.group(1).upper()
            if current.startswith(("NEG", "NÉG")):   # bloc négatif : jamais dans un prompt (Wan à CFG 1 n'en a pas)
                current = "NEGATIVE"
            fields[current] = [m.group(2).strip()]
        elif current is not None and raw.strip():
            fields[current].append(raw.strip())
    get = {k: " ".join(v).strip().strip("*").strip() for k, v in fields.items()}
    out = {}
    if get.get("TITLE"):
        out["title"] = get["TITLE"].strip("\"'«» ")[:60]
    if get.get("CUT"):
        out["cut"] = get["CUT"].lower().startswith(("y", "o", "true", "1"))   # yes / oui
    if get.get("SECONDS"):
        m = re.search(r"\d+(?:[.,]\d+)?", get["SECONDS"])
        if m:
            seconds = float(m.group(0).replace(",", "."))
            out["frames"] = min(FRAME_CHOICES, key=lambda f: abs(f - (seconds * 16 + 1)))
    for key, scheme in (("REDRAW", "chroma"), ("PROMPT", "wan")):
        value = get.get(key, "")
        if value:
            value, stray = prompt_parts.split_negative(value)   # « Negative prompt: … » écrit dans le prompt
            if stray:
                out["negative"] = prompt_parts.merge_terms(out.get("negative", ""), stray)
            value = _plain_invented_labels(prompt_parts.normalize_labels(value))
            parts = prompt_parts.parse(value, scheme) if prompt_parts.has_labels(value) else \
                prompt_parts.PromptParts(scheme, {prompt_parts.FREE: value})
            free = parts.values.get(prompt_parts.FREE, "").strip()
            # texte hors catégories : c'est le mouvement (Wan) ou la scène (Chroma), pas une fin de prompt après
            # l'ambiance — sinon l'ambiance part en premier
            main = "ACTION" if scheme == "wan" else "SETTING"
            if free and not parts.values.get(main, "").strip():
                parts.values[main], parts.values[prompt_parts.FREE] = free, ""
            if scheme == "wan":   # phrases négatives retirées : pour Wan, « does not open » veut dire « open »
                dropped = 0
                for tag in parts.values:
                    if parts.values[tag]:
                        sentences = re.split(r"(?<=[.!?;])\s+", parts.values[tag].strip())
                        kept = [x for x in sentences if x and not _NEGATION.search(x)]
                        dropped += len([x for x in sentences if x]) - len(kept)
                        parts.values[tag] = " ".join(kept)
                if dropped:
                    out["negations"] = dropped
            if scheme == "wan" and parts.values.get("CAMERA", "").strip():   # la caméra : une fois, dans sa case
                for tag in parts.values:
                    if tag != "CAMERA" and parts.values[tag]:
                        kept = [x for x in re.split(r"(?<=[.!?])\s+", parts.values[tag].strip())
                                if x and not re.match(r"(the\s+)?camera\b", x.strip(), re.IGNORECASE)]
                        parts.values[tag] = " ".join(kept)
            out[key.lower()] = parts.labeled()
    if get.get("NEGATIVE"):
        out["negative"] = prompt_parts.merge_terms(get["NEGATIVE"], out.get("negative", ""))
    note = get.get("NOTE", "")
    if note and note.lower() not in ("nothing", "none", "rien", "-"):
        out["note"] = note
    if out.get("negations"):
        out["note"] = (out.get("note", "") + " — " if out.get("note") else "") + \
            f"{out['negations']} phrase(s) négative(s) retirée(s) du prompt Wan (Wan les comprend à l'envers)"
    if out.get("negative"):   # pas gardé : Wan à CFG 1 n'utilise pas de négatif, et ces mots montreraient l'inverse
        out["note"] = (out.get("note", "") + " — " if out.get("note") else "") + \
            f"négatif proposé ignoré, gardé hors du prompt : {out.pop('negative')}"
    return out


_NEGATION = re.compile(r"\b(not|never|no|none|nothing|nobody|neither|nor|without|cannot)\b|n't\b", re.IGNORECASE)
_INVENTED = re.compile(r"\[\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9 '’,&/-]{0,48}?)\s*\]\s*:?\s*(\S?)")


def _plain_invented_labels(text: str) -> str:
    """« [THE THREE SPACECRAFT] Hover steadily » (étiquette inventée par le modèle) → « The three spacecraft hover
    steadily » ; les étiquettes connues ([ACTION]…) restent."""
    def repl(m):
        if prompt_parts._known(m.group(1)):
            return m.group(0)
        words = m.group(1).strip().lower()
        nxt = m.group(2)
        return words[:1].upper() + words[1:] + (" " + nxt.lower() if nxt else " ")
    return _INVENTED.sub(repl, text or "")


class Cutter:
    """Coupe la demande en cours à Ollama depuis un autre fil (bouton « Annuler »), même pendant le chargement du
    modèle ou la lecture des images, avant le premier mot : la connexion est fermée, la lecture en attente se
    termine aussitôt et Ollama abandonne la demande."""

    def __init__(self):
        import threading

        self.cancelled = threading.Event()
        self.conn = None

    def is_set(self) -> bool:
        return self.cancelled.is_set()

    def cancel(self):
        import socket

        self.cancelled.set()
        conn = self.conn
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def post(self, path, payload, timeout):
        """POST à Ollama sur une connexion que cancel() peut couper ; erreur HTTP → urllib.error.HTTPError."""
        import urllib.error

        import prompt_ia

        if self.is_set():
            raise Cancelled()
        conn = prompt_ia._connection(prompt_ia.CONNECT_TIMEOUT)
        self.conn = conn
        try:
            conn.connect()
            conn.sock.settimeout(timeout)
            if self.is_set():
                raise Cancelled()
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status >= 400:
                body = response.read()
                raise urllib.error.HTTPError(prompt_ia.ollama_host() + path, response.status, response.reason,
                                             response.headers, io.BytesIO(body))
            return response
        except BaseException:
            try:
                conn.close()
            except Exception:
                pass
            if self.is_set():
                raise Cancelled() from None
            raise

    def done(self):
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def analyze_shot(sb: Storyboard, index: int, model=None, think=False, keep_loaded=True, on_thinking=None,
                 on_text=None, cancelled=lambda: False, timeout=900, cutter: Cutter | None = None) -> dict:
    """Demande à Ollama la proposition pour un plan (voir ANALYSIS_SYSTEM) ; renvoie parse_analysis. Lève
    prompt_ia.PromptIAError (Ollama absent, modèle sans vision…) ou Cancelled. cutter : Cutter dont cancel()
    arrête tout de suite (sinon l'arrêt attend le prochain mot d'Ollama)."""
    import urllib.error

    import prompt_ia

    cutter = cutter or Cutter()
    stop = (lambda: cutter.is_set() or cancelled())

    text, images = analysis_request(sb, index)
    options = {"temperature": 0.4, "num_ctx": 16384 if think else 12288, "num_predict": 8000 if think else 1500}
    payload = {"model": (model or prompt_ia.DEFAULT_MODEL).strip(), "stream": True, "think": bool(think),
               "keep_alive": "10m" if keep_loaded else 0, "options": options,
               "messages": [{"role": "system", "content": ANALYSIS_SYSTEM},
                            {"role": "user", "content": text, **({"images": images} if images else {})}]}
    answer = []
    try:
        try:
            response = cutter.post("/api/chat", payload, timeout)
        except urllib.error.HTTPError as e:
            detail = prompt_ia._error_text(e)   # lu une fois : le corps de la réponse est alors consommé
            if "think" not in detail.lower():
                raise urllib.error.HTTPError(e.url, e.code, e.msg, e.hdrs,
                                             io.BytesIO(json.dumps({"error": detail}).encode("utf-8"))) from None
            payload.pop("think")   # modèle sans réflexion : sans elle
            response = cutter.post("/api/chat", payload, timeout)
        with response:
            for raw in response:
                if stop():
                    raise Cancelled()
                raw = raw.strip()
                if not raw:
                    continue
                data = json.loads(raw.decode("utf-8"))
                message = data.get("message") or {}
                if message.get("thinking") and on_thinking:
                    on_thinking(message["thinking"])
                if message.get("content"):
                    answer.append(message["content"])
                    if on_text:
                        on_text(message["content"])
                if data.get("done"):
                    break
    except (Cancelled, prompt_ia.PromptIAError):
        raise
    except Exception as e:
        if stop():   # connexion coupée par « Annuler »
            raise Cancelled() from None
        if prompt_ia.no_vision_error(prompt_ia._error_text(e)):
            raise prompt_ia.PromptIAError(
                f"Le modèle {payload['model']} ne lit pas les images : choisissez un modèle avec vision dans "
                "l'onglet ✍ (Préférences › Général › Modèle).") from None
        raise prompt_ia._friendly(e, payload["model"]) from None
    finally:
        cutter.done()
    if stop():
        raise Cancelled()
    result = parse_analysis("".join(answer))
    if "prompt" not in result:
        raise prompt_ia.PromptIAError("Réponse d'Ollama incomplète (pas de PROMPT) ; rien n'a été changé.")
    return result


def apply_analysis(sb: Storyboard, index: int, result: dict, keep_title=True) -> list[str]:
    """Range la proposition dans le plan ; renvoie ce qui a changé (pour le journal)."""
    shot, changed = sb.shots[index], []
    if result.get("title") and (not keep_title or not shot.title.strip()):
        shot.title = result["title"]
        changed.append("titre")
    if "cut" in result and index > 0 and bool(result["cut"]) != shot.cut:
        shot.cut = bool(result["cut"])
        changed.append("coupe" if shot.cut else "suite")
    if result.get("frames") and result["frames"] != shot.frames:
        shot.frames = result["frames"]
        changed.append("durée")
    for key in ("redraw", "prompt"):
        if result.get(key) and result[key] != getattr(shot, key):
            setattr(shot, key, result[key])
            changed.append("redessin" if key == "redraw" else "prompt")
    shot.note = result.get("note", "")
    shot.analyzed = True
    sb.save()
    return changed


# ---------------------------------------------------------------------- génération
def sync_film(sb: Storyboard) -> sequence.Sequence:
    """La séquence d'Emaki du film (dossier film/), à jour des plans du storyboard : un plan dont le prompt, la
    durée, la coupe ou l'image de départ change est à refaire (avec les suivants de son bloc) ; les autres
    restent faits. Les images de départ des coupes doivent être prêtes (start_for)."""
    folder = sb.film_path
    if (folder / sequence.FILE).is_file():
        film = sequence.Sequence.load(folder)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        film = sequence.Sequence(name=sb.name, folder=str(folder), created=time.strftime("%Y-%m-%d %H:%M"))
    film.name, film.fps, film.color_fix, film.start_mode = sb.name, sb.fps, sb.color_fix, "image"
    if sb.seed is not None:
        film.seed, film.seed_mode = sb.seed, "incremented"
    elif film.seed is None:
        import random

        film.seed, film.seed_mode = random.randrange(2 ** 31), "incremented"
    old = list(film.plans)
    plans = []
    for i, shot in enumerate(sb.shots):
        prompt = sb.wan_prompt(i)
        plan = old[i] if i < len(old) else sequence.Plan()
        same = i < len(old) and prompt_parts.same(plan.prompt, prompt, "wan") and plan.frames == shot.frames
        plan.prompt, plan.frames = prompt, shot.frames
        if not same:
            plan.status, plan.error = "todo", ""
        plans.append(plan)
    film.plans = plans or [sequence.Plan()]
    # départ du film (plan 1) et coupes : image copiée si elle a changé (signature gardée dans storyboard)
    for i in range(len(sb.shots)):
        if not sb.is_cut(i):
            if film.plans[i].cut:
                film.set_cut(i, None)
            continue
        source = sb.start_for(i)
        if source is None:
            raise ValueError(f"Image de départ du plan {i + 1} pas prête.")
        mark = f"{Path(source).name}:{sequence.file_signature(source)}"   # quelle image, dans quel état
        if i == 0:
            if not film.start_image or _cut_mark(film, 0) != mark:
                film.set_start_image(source)
                _set_cut_mark(film, 0, mark)
        elif not film.plans[i].cut or _cut_mark(film, i) != mark:
            film.set_cut(i, source)
            _set_cut_mark(film, i, mark)
    for i in range(len(film.plans)):   # plan à refaire : les suivants de son bloc aussi
        if not film.plans[i].done and i + 1 < len(film.plans) and not film.is_cut(i + 1):
            film.invalidate_from(i + 1)
    film.output = film.output if film.first_todo() is None else ""
    film.save()
    return film


def _marks_file(film) -> Path:
    return film.path / "coupes.json"


def _cut_mark(film, index) -> str:
    try:
        return json.loads(_marks_file(film).read_text(encoding="utf-8")).get(str(index), "")
    except (OSError, ValueError, AttributeError):
        return ""


def _set_cut_mark(film, index, mark):
    try:
        data = json.loads(_marks_file(film).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data[str(index)] = mark
    _marks_file(film).write_text(json.dumps(data, indent=2), encoding="utf-8")


def plan_units(sb: Storyboard, film: sequence.Sequence | None = None) -> dict:
    """Travail restant pour l'avancement global : redessins à faire et images Wan des plans à faire (estimés
    avant la génération : plan pas fait, changé, ou dans un bloc dont la coupe est à redessiner)."""
    redraws = [i for i in range(len(sb.shots)) if sb.needs_redraw(i)]
    if film is None:
        todo = set(range(len(sb.shots)))
        if sb.film_path.joinpath(sequence.FILE).is_file():
            try:
                done = sequence.Sequence.load(sb.film_path)
                todo = {i for i in range(len(sb.shots)) if i >= len(done.plans) or not done.plans[i].done
                        or not prompt_parts.same(done.plans[i].prompt, sb.wan_prompt(i), "wan")
                        or done.plans[i].frames != sb.shots[i].frames}
            except Exception:
                pass
        blocks = sb.blocks()
        for block in blocks:   # un plan à refaire : les suivants de son bloc aussi ; coupe redessinée : tout le bloc
            first = next((n for n, i in enumerate(block) if i in todo or (n == 0 and i in redraws)), None)
            if first is not None:
                todo.update(block[first:])
        todo = sorted(todo)
    else:
        todo = [i for i, p in enumerate(film.plans) if not p.done]
    return dict(redraws=redraws, plans=todo, total=len(redraws) * REDRAW_WEIGHT +
                sum(sb.shots[i].frames for i in todo if i < len(sb.shots)))


def run(sb: Storyboard, base, generate, redraw=None, log=print, progress=lambda frac, text: None,
        on_shot=lambda index, event, **info: None, cancel=None, status=lambda **event: None, session=None,
        only=None, before_film=None):
    """Tout le film : images de départ des coupes à redessiner (Chroma), puis plans à faire (Wan, moteur des
    séquences), puis assemblage ; le film est copié en <nom>.mp4 dans le dossier du storyboard.

    base : i2v.Settings de l'onglet ⑤ (taille : surface base.area, ex. 512×512). generate : i2v.generate.
    redraw(source, prompt, strength, size) → chemin de l'image redessinée (Chroma image → image), appelé dans ce
    fil. progress(frac, texte) : avancement GLOBAL (redessins et plans pondérés par leur nombre d'images).
    on_shot(index, event, …) : « redraw_start », « redraw_done » (image), « start » (settings), « done » (frames,
    video), « error ». only : un seul plan (ses images de départ d'abord). before_film() : appelé entre les
    redessins et les plans (libérer Chroma). Renvoie le film (ou None si only)."""
    is_cancelled = (lambda: cancel is not None and cancel.is_set())
    if not sb.shots:
        raise ValueError("Le storyboard n'a aucun plan.")
    empty = [i + 1 for i, s in enumerate(sb.shots) if not prompt_parts.plain(s.prompt, "wan").strip()]
    if empty:
        raise ValueError("Prompt vide : plan " + ", ".join(map(str, empty))
                         + ". Lancez « ✨ Analyser » ou écrivez le prompt.")
    units = plan_units(sb)
    redraws = units["redraws"] if only is None else [i for i in units["redraws"] if i == only or
                                                       (i == 0 and sb.start_for(0) is None)]
    plans_left = list(units["plans"])
    total = max(len(redraws) * REDRAW_WEIGHT + sum(sb.shots[i].frames for i in plans_left), 1)
    state = {"done": 0.0}

    def report(extra, text):
        progress(min(1.0, (state["done"] + extra) / total), text)

    # 1) images de départ des coupes
    for n, i in enumerate(redraws):
        if is_cancelled():
            raise Cancelled()
        shot = sb.shots[i]
        if redraw is None:
            raise ValueError("Chroma indisponible : impossible de redessiner les cases.")
        if not sb.exists(shot.panel):
            raise ValueError(f"Plan {i + 1} : image de la case introuvable.")
        log(f"— Plan {i + 1} : case redessinée par Chroma ({n + 1}/{len(redraws)}, force {sb.strength:.2f}) —")
        report(0, f"Plan {i + 1} : redessin de la case (Chroma)")
        on_shot(i, "redraw_start")
        prompt = prompt_parts.plain(sb.redraw_prompt(i), "chroma")
        if not prompt.strip():
            raise ValueError(f"Plan {i + 1} : prompt de redessin vide (« ✨ Analyser » le propose).")
        output = redraw(str(sb.file(shot.panel)), prompt, sb.strength, REDRAW_SIZE)
        if is_cancelled():
            raise Cancelled()
        target = _shot_file(sb, "departs", "depart_" + Path(shot.panel).stem)   # propre à la case
        from PIL import Image

        with Image.open(output) as image:
            image.convert("RGB").save(target)
        shot.start, shot.start_sig = target.relative_to(sb.path).as_posix(), sb.start_signature(i)
        sb.save()
        state["done"] += REDRAW_WEIGHT
        on_shot(i, "redraw_done", image=str(target))
    if before_film is not None:   # ex. Chroma rendu : Wan a besoin de toute la mémoire
        before_film()
    # 2) plans (moteur des séquences) ; avancement recalé sur ce qu'il reste vraiment à faire
    film = sync_film(sb)
    remaining = [i for i, p in enumerate(film.plans) if not p.done and (only is None or i == only)]
    total = max(state["done"] + sum(film.plans[i].frames for i in remaining), 1)
    index_of = {str(film.plan_video(i)): i for i in range(len(film.plans))}

    def plan_generate(settings, log=log, progress=None, status=status, cancel=cancel, **extra):
        i = index_of.get(str(settings.output), 0)
        frames = sb.shots[i].frames if i < len(sb.shots) else settings.num_frames

        def inner(frac, text):
            report(max(0.0, min(1.0, frac)) * frames, f"Plan {i + 1}/{len(sb.shots)} : {text}")

        result = generate(settings, log=log, progress=inner, status=status, cancel=cancel, **extra)
        state["done"] += frames
        return result

    def plan_event(index, event, **info):
        on_shot(index, event, **info)

    output = sequence.run(film, base, plan_generate, log=log, progress=lambda frac, text: None,
                          on_plan=plan_event, cancel=cancel, only=only, status=status, session=session)
    if output is None:
        return None
    final = sb.output_path()
    shutil.copyfile(output, final)
    sb.output = final.name
    sb.save()
    progress(1.0, "Film terminé")
    log(f"Film : {final} ({film.total_seconds():.1f} s)")
    return final
