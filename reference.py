"""« Partir d'une référence » (onglet ④) : créer un nouveau personnage en gardant de la photo de référence ce que
l'on choisit — la pose (toujours), la tenue (au pixel près ou réinterprétée), les cheveux, le visage, le décor,
la lumière.

1. Découpage de la personne en zones : SegFormer B2 « clothes » (ONNX, ~110 Mo, local) — tenue, cheveux, visage,
   peau, fond. Sans ce modèle : silhouette seule par le détourage (BiRefNet / ISNet), zones à peindre.
2. Préparation de l'image de départ : ce qui est gardé conserve ses pixels (hors masque) ; ce qui est
   réinterprété garde ses couleurs mais est redessiné en partie (masque intermédiaire) ; le reste devient un
   mannequin gris (silhouette et volumes, sans couleur ni détail) entièrement redessiné.
3. Prompt : le nouveau personnage écrit par l'utilisateur, complété (option) par la description de ce qui est
   gardé, faite par un modèle de vision local via Ollama (gemma4:e4b par défaut).
"""

from __future__ import annotations

import base64
import io
import json
import time
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import ttk

import numpy as np
from PIL import Image, ImageFilter, ImageOps, ImageTk

import detourage
from centering import center_window

# --- SegFormer B2 clothes (étiquettes ATR) ---------------------------------------------------------------
PARSING_SEARCH = ("*segformer*clothes*.onnx", "*clothes*.onnx", "segformer_b2_clothes/onnx/model.onnx",
                  "segformer_b2_clothes/model.onnx", "segformer_b2_clothes.onnx")
LABELS = ("Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt",
          "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf")
GROUP_LABELS = {
    "outfit": (1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17),   # vêtements, chaussures, chapeau, lunettes, sac, écharpe
    "hair": (2,),
    "face": (11,),
    "skin": (12, 13, 14, 15),                         # bras et jambes
}
GROUP_NAMES = {"outfit": "Tenue", "hair": "Cheveux", "face": "Visage", "skin": "Peau (bras, jambes)",
               "person": "Personne entière"}
GROUP_COLORS = {"outfit": (29, 158, 117), "hair": (83, 74, 183), "face": (212, 83, 126), "skin": (240, 153, 123)}
OUTFIT_MODES = {"pixel": "Au pixel près", "reinterpret": "Réinterprétée", "none": "Non (nouvelle tenue)"}

PARTIAL = 0.55           # masque de la tenue réinterprétée : couleurs gardées, plis et rendu refaits
DEFAULT_VLM = "gemma4:e4b"
OLLAMA_HOST = "http://127.0.0.1:11434"


def find_parsing_model(dirs) -> str | None:
    for root in dirs:
        root = Path(root)
        for sub in ("", "segmentation"):
            folder = root / sub if sub else root
            if folder.is_dir():
                for pattern in PARSING_SEARCH:
                    hits = sorted(folder.glob(pattern))
                    if hits:
                        return str(hits[0])
    return None


def parse_person(image: Image.Image, model_path, log=print) -> np.ndarray:
    """Carte d'étiquettes (H, W) uint8 à la taille de `image`. Prétraitement SegformerImageProcessor : 512×512,
    valeurs 0-1, normalisation ImageNet ; sortie : logits au quart de la résolution, agrandis puis argmax."""
    session = detourage._session(model_path)
    shape = session.get_inputs()[0].shape
    h = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 512
    w = shape[3] if isinstance(shape[3], int) and shape[3] > 0 else 512
    x = np.asarray(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    used = session.get_providers()[0].replace("ExecutionProvider", "")
    log(f"Découpage des zones : {Path(model_path).name} ({used})")
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0]          # (18, h/4, w/4)
    planes = [np.asarray(Image.fromarray(c.astype(np.float32)).resize(image.size, Image.Resampling.BILINEAR))
              for c in logits]
    return np.argmax(np.stack(planes), 0).astype(np.uint8)


def groups_from_labels(labels: np.ndarray) -> dict:
    groups = {}
    for name, ids in GROUP_LABELS.items():
        groups[name] = Image.fromarray(np.isin(labels, ids).astype(np.uint8) * 255, "L")
    groups["person"] = Image.fromarray((labels > 0).astype(np.uint8) * 255, "L")
    return groups


def groups_from_subject(subject: Image.Image) -> dict:
    """Repli sans modèle de vêtements : la silhouette seule (détourage) ; tenue, cheveux, visage à peindre."""
    empty = Image.new("L", subject.size, 0)
    return dict(outfit=empty.copy(), hair=empty.copy(), face=empty.copy(), skin=empty.copy(),
                person=subject.convert("L").point(lambda v: 255 if v > 127 else 0))


def _f(mask: Image.Image, size) -> np.ndarray:
    m = mask.convert("L")
    if m.size != size:
        m = m.resize(size, Image.Resampling.BILINEAR)
    return np.asarray(m, np.float32) / 255.0


def prepare(image: Image.Image, groups: dict, keep: dict):
    """Image de départ, masque (« L », ou None) et force pour ④.

    keep : outfit ∈ {pixel, reinterpret, none}, hair / face / decor / light : bool. La pose est toujours gardée
    (silhouette et volumes du mannequin)."""
    size = image.size
    side = max(size)
    g = {k: _f(v, size) for k, v in groups.items()}
    person = np.maximum(g["person"], np.maximum.reduce([g["outfit"], g["hair"], g["face"], g["skin"]]))
    decor = 1.0 - person
    rgb = np.asarray(image.convert("RGB"), np.float32)

    # mannequin : luminance adoucie (volumes, direction de la lumière), sans couleur ni texture
    lum = np.asarray(ImageOps.grayscale(image), np.float32)
    blur = lambda a, r: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(  # noqa: E731
        ImageFilter.GaussianBlur(r)), np.float32)
    if keep.get("light", True):
        tone = 0.45 * 128 + 0.55 * blur(lum, max(2, side * 0.006))
    else:
        broad = blur(lum, max(4, side * 0.05))
        tone = 128 + 0.15 * (broad - broad.mean())
    mannequin = np.clip(tone, 0, 255)[..., None] * np.array([1.0, 0.95, 0.9], np.float32)
    flat_decor = np.full_like(rgb, 120.0)

    # redessin : 1 = redessiné (mannequin), PARTIAL = réinterprété, 0 = gardé tel quel
    redraw = person.copy()
    keep_mask = np.zeros_like(person)
    outfit_mode = keep.get("outfit", "none")
    if outfit_mode == "pixel":
        keep_mask = np.maximum(keep_mask, g["outfit"])
    for name in ("hair", "face"):
        if keep.get(name):
            keep_mask = np.maximum(keep_mask, g[name])
    redraw = np.clip(redraw - keep_mask, 0, 1)
    partial = g["outfit"] * (1 - keep_mask) if outfit_mode == "reinterpret" else np.zeros_like(person)

    out = rgb.copy()
    full = np.clip(redraw - partial, 0, 1)[..., None]
    out = out * (1 - full) + mannequin * full                       # redessiné : mannequin
    if keep.get("decor"):
        mask = np.maximum(full[..., 0], partial * PARTIAL)
    else:
        d = decor[..., None]
        out = out * (1 - d) + flat_decor * d                        # décor neuf : fond neutre
        mask = np.maximum(np.maximum(full[..., 0], decor), partial * PARTIAL)
    protected = keep_mask.max() > 0.5 or keep.get("decor") or outfit_mode == "reinterpret"
    prepared = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    if not protected:   # pose seule : image → image classique sur le mannequin
        return prepared, None, 0.87
    m = Image.fromarray((mask * 255 + 0.5).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(max(1, side * 0.002)))
    return prepared, m, 0.95


def summary(keep: dict) -> str:
    kept = ["pose"]
    if keep.get("outfit") == "pixel":
        kept.append("tenue au pixel près")
    elif keep.get("outfit") == "reinterpret":
        kept.append("tenue réinterprétée")
    kept += [n for n, label in (("hair", "cheveux"), ("face", "visage"), ("decor", "décor"), ("light", "lumière"))
             if keep.get(n)]
    return ", ".join(kept)


# --- description par un modèle de vision local (Ollama) ----------------------------------------------------
def _ollama(path, payload, timeout=240):
    # proxy d'entreprise : jamais pour l'adresse locale
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(OLLAMA_HOST + path, data=json.dumps(payload).encode() if payload else None,
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def describe(image: Image.Image, keep: dict, model=DEFAULT_VLM, log=print) -> dict:
    """Description en anglais (prompt) de ce qui est gardé : tenue, cheveux, décor, lumière. Le modèle est
    déchargé ensuite (keep_alive 0) pour rendre la VRAM à Chroma."""
    small = image.convert("RGB").copy()
    small.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=90)
    fields = {"outfit": "the clothing in full detail: each garment, colours, pattern, fabric, fit, accessories, "
                        "shoes",
              "hair": "hair style, length and colour, and any facial hair",
              "setting": "the background and place",
              "lighting": "direction, quality and colour of the light"}
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in fields}, "required": list(fields)}
    question = ("You write prompts for a photographic image generator. Look at the photo and fill each field "
                "with short comma-separated English phrases describing only what is visible: "
                + "; ".join(f"{k} = {v}" for k, v in fields.items())
                + ". Do not identify or name the person. If something is not visible, write an empty string.")
    t0 = time.time()
    log(f"Description par {model} (Ollama)…")
    answer = _ollama("/api/chat", {"model": model, "stream": False, "think": False, "keep_alive": 0,
                                   "format": schema, "options": {"temperature": 0.2},
                                   "messages": [{"role": "user", "content": question,
                                                 "images": [base64.b64encode(buf.getvalue()).decode()]}]})
    text = answer.get("message", {}).get("content", "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"Réponse inattendue de {model} : {text[:300]}")
    log(f"Description reçue en {time.time() - t0:.0f} s")
    return {k: str(data.get(k, "")).strip().rstrip(".") for k in fields}


def compose_prompt(character: str, keep: dict, desc: dict | None) -> str:
    parts = [character.strip().rstrip(".")] if character.strip() else ["A person"]
    if desc:
        if keep.get("outfit") in ("pixel", "reinterpret") and desc.get("outfit"):
            parts.append(f"wearing {desc['outfit']}")
        if keep.get("hair") and desc.get("hair"):
            parts.append(f"with {desc['hair']}")
        text = ", ".join(parts) + "."
        if keep.get("decor") and desc.get("setting"):
            text += f" Setting: {desc['setting']}."
        if keep.get("light") and desc.get("lighting"):
            text += f" Lighting: {desc['lighting']}."
        return text
    return ", ".join(parts) + "."


def vlm_available(model=DEFAULT_VLM) -> tuple[bool, str]:
    try:
        tags = _ollama("/api/tags", None, timeout=3)
    except Exception:
        return False, "Ollama ne répond pas (lancez Ollama)"
    names = [m.get("name", "") for m in tags.get("models", [])]
    wanted = model if ":" in model else model + ":latest"
    if wanted not in names:
        return False, f"{model} absent d'Ollama"
    return True, f"{model} disponible"


# --- fenêtre ----------------------------------------------------------------------------------------------
class ReferenceDialog(tk.Toplevel):
    """Choix de ce qui est gardé de la référence, aperçu de l'image préparée, prompt du nouveau personnage.
    on_done(dict(keep, groups, character, describe, vlm)) ou rien si annulé."""

    PREVIEW = 380

    def __init__(self, parent, image: Image.Image, groups: dict, note: str, on_done, open_editor,
                 character="", colors=None):
        super().__init__(parent)
        colors = colors or {}
        self.title("Partir d'une référence — choisir ce que l'on garde")
        self.configure(bg=colors.get("BG", "#1e1f22"))
        self.transient(parent.winfo_toplevel())
        self.image, self.groups, self.on_done, self.open_editor = image, groups, on_done, open_editor
        self.outfit = tk.StringVar(value=OUTFIT_MODES["pixel" if groups["outfit"].getbbox() else "none"])
        self.vars = {k: tk.BooleanVar(value=(k == "light")) for k in ("hair", "face", "decor", "light")}
        self.describe = tk.BooleanVar(value=True)
        self.vlm = tk.StringVar(value=DEFAULT_VLM)
        self.zone = tk.StringVar(value=GROUP_NAMES["outfit"])
        self._job = None

        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=note, style="Muted.TLabel").grid(row=0, column=0, columnspan=3, sticky="w",
                                                              pady=(0, 8))
        ttk.Label(body, text="1. Zones détectées").grid(row=1, column=0, sticky="w")
        ttk.Label(body, text="2. Garder de la référence").grid(row=1, column=1, sticky="w", padx=14)
        ttk.Label(body, text="3. Ce qui sera envoyé à Chroma (rouge : redessiné)").grid(row=1, column=2, sticky="w")
        self.zones_view = ttk.Label(body)
        self.zones_view.grid(row=2, column=0, sticky="n")
        opts = ttk.Frame(body)
        opts.grid(row=2, column=1, sticky="n", padx=14)
        self.prep_view = ttk.Label(body)
        self.prep_view.grid(row=2, column=2, sticky="n")

        pose = ttk.Checkbutton(opts, text="Pose (toujours)")
        pose.state(["selected", "disabled"])
        pose.pack(anchor="w")
        ttk.Label(opts, text="Tenue").pack(anchor="w", pady=(8, 0))
        box = ttk.Combobox(opts, textvariable=self.outfit, values=list(OUTFIT_MODES.values()), state="readonly",
                           width=24)
        box.pack(anchor="w")
        box.bind("<<ComboboxSelected>>", lambda e: self._schedule())
        for key, label in (("hair", "Cheveux"), ("face", "Visage"), ("decor", "Décor"), ("light", "Lumière")):
            ttk.Checkbutton(opts, text=label, variable=self.vars[key], command=self._schedule).pack(anchor="w",
                                                                                                    pady=(6, 0))
        ttk.Label(opts, text="Corriger une zone").pack(anchor="w", pady=(14, 0))
        zone_line = ttk.Frame(opts)
        zone_line.pack(anchor="w", fill="x")
        ttk.Combobox(zone_line, textvariable=self.zone, values=list(GROUP_NAMES.values()), state="readonly",
                     width=17).pack(side="left")
        ttk.Button(zone_line, text="✎ Peindre", command=self._edit_zone).pack(side="left", padx=(6, 0))
        ttk.Checkbutton(opts, text="Décrire ce qui est gardé (modèle de vision)",
                        variable=self.describe).pack(anchor="w", pady=(14, 0))
        vline = ttk.Frame(opts)
        vline.pack(anchor="w", fill="x")
        ttk.Label(vline, text="Modèle Ollama", style="Muted.TLabel").pack(side="left")
        ttk.Entry(vline, textvariable=self.vlm, width=14).pack(side="left", padx=(6, 0))

        ttk.Label(body, text="Nouveau personnage (prompt, en anglais de préférence)").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(12, 2))
        self.character = tk.Text(body, height=3, wrap="word")
        self.character.grid(row=4, column=0, columnspan=3, sticky="ew")
        self.character.insert("1.0", character or "A bearded adult man in his forties, natural skin texture")
        buttons = ttk.Frame(body)
        buttons.grid(row=5, column=0, columnspan=3, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Annuler", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text="Préparer l'image de départ", style="Accent.TButton",
                   command=self._ok).pack(side="right", padx=(0, 8))
        body.columnconfigure(2, weight=1)
        self.bind("<Escape>", lambda e: self.destroy())
        self._render()
        center_window(self)
        self.grab_set()

    def keep(self):
        mode = next(k for k, v in OUTFIT_MODES.items() if v == self.outfit.get())
        return dict(outfit=mode, **{k: bool(v.get()) for k, v in self.vars.items()})

    def _thumb(self, image):
        t = image.copy()
        t.thumbnail((self.PREVIEW, self.PREVIEW), Image.Resampling.LANCZOS)
        return t

    def _schedule(self):
        if self._job is None:
            self._job = self.after(30, self._render)

    def _render(self):
        self._job = None
        small = self._thumb(self.image)
        zones = small.copy()
        for name, colour in GROUP_COLORS.items():
            m = _f(self.groups[name], small.size)[..., None] * 0.55
            zones = Image.fromarray((np.asarray(zones, np.float32) * (1 - m) + np.array(colour) * m).astype(np.uint8))
        groups = {k: v.resize(small.size, Image.Resampling.BILINEAR) for k, v in self.groups.items()}
        prepared, mask, denoise = prepare(small, groups, self.keep())
        shown = prepared
        if mask is not None:
            red = Image.blend(prepared, Image.new("RGB", prepared.size, (226, 75, 74)), 0.45)
            shown = Image.composite(red, prepared, mask)
        self._zones_photo = ImageTk.PhotoImage(zones)
        self._prep_photo = ImageTk.PhotoImage(shown)
        self.zones_view.configure(image=self._zones_photo)
        self.prep_view.configure(image=self._prep_photo,
                                 text=f"force {denoise:.2f}" + ("" if mask is not None else " · sans masque"),
                                 compound="top")

    def _edit_zone(self):
        name = next(k for k, v in GROUP_NAMES.items() if v == self.zone.get())

        def done(mask):
            self.grab_set()   # l'éditeur de masque avait pris la main
            if mask is not None:
                self.groups[name] = mask.convert("L")
            else:
                self.groups[name] = Image.new("L", self.image.size, 0)
            self._schedule()

        self.open_editor(self, self.image, self.groups[name], f"Zone « {GROUP_NAMES[name]} » — peignez-la, puis "
                                                              "Valider", done)

    def _ok(self):
        result = dict(keep=self.keep(), groups=self.groups, character=self.character.get("1.0", "end-1c"),
                      describe=bool(self.describe.get()), vlm=self.vlm.get().strip() or DEFAULT_VLM)
        self.grab_release()
        self.destroy()
        self.on_done(result)
