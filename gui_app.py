"""Emaki 絵巻 — interface ttk : texte -> image (Chroma), image -> vidéo (Wan 2.2 Rapid AIO) et son -> vidéo
(Wan 2.2 S2V), sans ComfyUI.

Lancement : Emaki.bat  (gui.py affiche le splash screen puis ouvre cette fenêtre)
"""

import copy
import difflib
import dataclasses
import json
import math
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, font, messagebox, simpledialog, ttk

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk

from i2v import BASE_DIR, MODELS_DIR, OUTPUTS_DIR, STAGES, VIDEO_QUALITY, Settings, check_models, fit_size
from i2v import CLIP_FILES as WAN_CLIP_FILES
from i2v import REQUIRED_BASE_FILES as WAN_BASE_FILES
from s2v import AUDIO_TYPES as S2V_AUDIO_TYPES
from s2v import CHUNK_FRAMES as S2V_CHUNK_FRAMES
from s2v import DEFAULT_NEGATIVE as S2V_NEGATIVE
from s2v import STAGES as STAGES_S2V
from s2v import S2VSettings, audio_duration
from s2v import check_models as check_s2v_models
from s2v import fit_size as s2v_fit_size
from s2v import BASE_FILES as S2V_BASE_FILES
from wan_aio import KIND_LABELS, Cancelled, free_memory, sage_available
from prompts_lib import (
    ACTION_PRESETS,
    CAMERA_MOVES,
    CAMERA_SPEEDS,
    SUBJECTS,
    action_state,
    check_template,
    delete_action,
    is_turn_away,
    save_action,
    PromptLibrary,
    action_phrase,
    camera_phrase,
    suggest_name,
)
import detourage
import user_data
import version
import image_adjust
import face_swap_engine
import mask_editor
import paste_editor
import preferences_window
from centering import center_window
import prompt_analysis
import portion_fit
import reference
import prompt_ia
import prompt_parts
import prompt_builder as pb
import downloads
import samplers
import sdxl_i2i
import sequence
from chroma_t2i import REQUIRED_BASE_FILES as CHROMA_BASE_FILES
from chroma_t2i import (
    CHROMA_BASE,
    DEFAULT_GENERIC_NEGATIVE,
    DEFAULT_NEGATIVE,
    IMAGES_DIR,
    NATURAL_PRESET,
    STAGES_T2I,
    T2ISettings,
    check_t2i_models,
    fit_init_size,
    is_grayscale,
    generate_t2i,
    merge_negatives,
    strip_generic_terms,
    recommended,
)

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
CONFIG_FILE = user_data.SETTINGS_FILE  # réglages entre deux sessions : %USERPROFILE%\emaki.data (user_data.py)
IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tous les fichiers", "*.*")]
VIDEO_TYPES = [("Vidéos", "*.mp4 *.webm *.mov *.avi *.gif"), ("Tous les fichiers", "*.*")]
RESOLUTIONS = {
    "Rapide (~512×512)": 512 * 512,
    "480p (832×480)": 832 * 480,
    "576p (1024×576)": 1024 * 576,
    "640×640": 640 * 640,
    "720p (1280×720)": 1280 * 720,
}
SIDEBAR_WIDTH = 420

# Palettes : "dark" (par défaut) et "light". Chaque couleur a un rôle ; aucune couleur n'est écrite en dur ailleurs
# dans l'interface, ce qui permet de changer de thème en direct (voir apply_theme).
THEMES = {
    "dark": {  # gris anthracite neutre
        "BG": "#1e1f22", "CARD": "#2b2d31", "BORDER": "#3c3f45", "TEXT": "#e8e8e8", "MUTED": "#9a9ca0",
        "ACCENT": "#3b82f6", "ACCENT_HOVER": "#2563eb", "ACCENT_SOFT": "#2a3a55", "ACCENT_DISABLED": "#34507f",
        "PLAYER_BG": "#141517", "PLAYER_FG": "#7a7d82", "HOVER": "#35383d", "DISABLED_BG": "#303237",
        "DISABLED_FG": "#6b6e73", "TROUGH": "#3a3c41", "SOFT_BG": "#232428", "LOG_FG": "#d4d4d4",
        "PENDING": "#4d5056", "SUCCESS": "#3fb950", "DANGER": "#f85149", "DANGER_HOVER": "#da3633",
        "DANGER_DISABLED": "#6b3232", "WARNING": "#d29922", "TOOLTIP_BG": "#3f4247", "TOOLTIP_FG": "#f4f4f4",
    },
    "light": {
        "BG": "#f3f5f9", "CARD": "#ffffff", "BORDER": "#e3e7ee", "TEXT": "#1f2937", "MUTED": "#6b7280",
        "ACCENT": "#2563eb", "ACCENT_HOVER": "#1d4ed8", "ACCENT_SOFT": "#e8effd", "ACCENT_DISABLED": "#93b4f5",
        "PLAYER_BG": "#0f172a", "PLAYER_FG": "#94a3b8", "HOVER": "#f1f4f9", "DISABLED_BG": "#f5f6f8",
        "DISABLED_FG": "#9ca3af", "TROUGH": "#e9edf3", "SOFT_BG": "#f8fafc", "LOG_FG": "#374151",
        "PENDING": "#c3c9d4", "SUCCESS": "#16a34a", "DANGER": "#dc2626", "DANGER_HOVER": "#b91c1c",
        "DANGER_DISABLED": "#f3a3a3", "WARNING": "#d97706", "TOOLTIP_BG": "#1f2937", "TOOLTIP_FG": "#f9fafb",
    },
}
DEFAULT_THEME = "dark"
THEME = DEFAULT_THEME


def set_palette(name):
    """Choisit la palette : met à jour les couleurs globales (BG, CARD, TEXT…) utilisées par l'interface."""
    global THEME
    THEME = name if name in THEMES else DEFAULT_THEME
    globals().update(THEMES[THEME])


set_palette(DEFAULT_THEME)


def setup_style(root):
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
        font.nametofont(name).configure(family="Segoe UI", size=10)
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(bg=BG)

    style.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10), bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, focuscolor=ACCENT)
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD, relief="solid", borderwidth=1)
    style.configure("Inner.TFrame", background=CARD)
    style.configure("Header.TFrame", background=CARD)
    style.configure("TLabel", background=CARD, foreground=TEXT)
    style.configure("Bg.TLabel", background=BG)
    style.configure("Title.TLabel", background=CARD, font=("Segoe UI Semibold", 16))
    style.configure("Subtitle.TLabel", background=CARD, foreground=MUTED)
    style.configure("CardTitle.TLabel", background=CARD, font=("Segoe UI Semibold", 11))
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
    style.configure("Badge.TLabel", background=ACCENT_SOFT, foreground=ACCENT, font=("Segoe UI Semibold", 9),
                    padding=(8, 2))
    style.configure("Drop.TLabel", background=SOFT_BG, foreground=MUTED, anchor="center", relief="solid",
                    borderwidth=1, bordercolor=BORDER)
    style.configure("Player.TLabel", background=PLAYER_BG, foreground=PLAYER_FG, anchor="center",
                    font=("Segoe UI", 12))

    style.configure("TButton", background=CARD, foreground=TEXT, padding=(12, 7), relief="flat", borderwidth=1,
                    bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD, focusthickness=0)
    style.map("TButton", background=[("active", HOVER), ("disabled", DISABLED_BG)],
              foreground=[("disabled", DISABLED_FG)])
    style.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, font=("Segoe UI Semibold", 11), padding=(14, 11))
    style.map("Accent.TButton",
              background=[("disabled", ACCENT_DISABLED), ("pressed", ACCENT_HOVER), ("active", ACCENT_HOVER)],
              foreground=[("disabled", "white")],
              bordercolor=[("active", ACCENT_HOVER)])

    # barre d'étapes de ⑦ Séquence : étape faite (✓), en cours (encadrée), à venir (grisée) ; repère clignotant
    style.configure("Step.TButton", background=BG, foreground=MUTED, bordercolor=BG, lightcolor=BG, darkcolor=BG,
                    padding=(10, 6), font=("Segoe UI", 10))
    style.map("Step.TButton", background=[("active", HOVER)], bordercolor=[("active", HOVER)])
    style.configure("StepDone.TButton", background=BG, foreground=SUCCESS, bordercolor=BG, lightcolor=BG,
                    darkcolor=BG, padding=(10, 6), font=("Segoe UI", 10))
    style.map("StepDone.TButton", background=[("active", HOVER)], bordercolor=[("active", HOVER)])
    style.configure("StepCurrent.TButton", background=ACCENT_SOFT, foreground=TEXT, bordercolor=ACCENT,
                    lightcolor=ACCENT_SOFT, darkcolor=ACCENT_SOFT, padding=(10, 6), font=("Segoe UI Semibold", 10))
    style.map("StepCurrent.TButton", background=[("active", HOVER)])
    style.configure("StepSep.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 11))
    style.configure("Mini.TButton", background=CARD, foreground=TEXT, bordercolor=BORDER, lightcolor=CARD,
                    darkcolor=CARD, padding=(6, 2), font=("Segoe UI", 9))
    style.map("Mini.TButton", background=[("active", HOVER), ("disabled", DISABLED_BG)],
              foreground=[("disabled", DISABLED_FG)])
    style.configure("Flash.TButton", background=ACCENT_SOFT, foreground=TEXT, bordercolor=ACCENT, lightcolor=ACCENT,
                    darkcolor=ACCENT, padding=(12, 7))

    style.configure("Danger.TButton", background=DANGER, foreground="white", bordercolor=DANGER,
                    lightcolor=DANGER, darkcolor=DANGER, font=("Segoe UI Semibold", 11), padding=(14, 11))
    style.map("Danger.TButton", background=[("disabled", DANGER_DISABLED), ("pressed", DANGER_HOVER),
                                          ("active", DANGER_HOVER)],
              foreground=[("disabled", "white")], bordercolor=[("active", DANGER_HOVER)])

    field = dict(fieldbackground=CARD, background=CARD, bordercolor=BORDER, lightcolor=BORDER,
                 darkcolor=BORDER, arrowcolor=MUTED, padding=(6, 4))
    for w in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(w, **field)
        style.map(w, bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)],
                  fieldbackground=[("readonly", CARD), ("disabled", DISABLED_BG)],
                  foreground=[("disabled", DISABLED_FG)])
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")
    root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))

    style.configure("TCheckbutton", background=CARD, foreground=TEXT, indicatorbackground=CARD,
                    indicatorforeground=ACCENT, focuscolor=CARD)
    style.map("TCheckbutton", indicatorbackground=[("selected", CARD)], background=[("active", CARD)])
    style.configure("TRadiobutton", background=CARD, foreground=TEXT, indicatorbackground=CARD,
                    indicatorforeground=ACCENT, focuscolor=CARD)
    style.map("TRadiobutton", indicatorbackground=[("selected", CARD)], background=[("active", CARD)])
    style.configure("Horizontal.TProgressbar", troughcolor=TROUGH, background=ACCENT, bordercolor=TROUGH,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)
    style.configure("Horizontal.TScale", background=CARD, troughcolor=TROUGH, bordercolor=BORDER,
                    lightcolor=CARD, darkcolor=CARD)
    style.configure("Vertical.TScrollbar", background=CARD, troughcolor=CARD, bordercolor=CARD, arrowcolor=MUTED,
                    lightcolor=CARD, darkcolor=CARD)
    style.configure("Horizontal.TScrollbar", background=CARD, troughcolor=CARD, bordercolor=CARD, arrowcolor=MUTED,
                    lightcolor=CARD, darkcolor=CARD)
    # Listes (plans de ⑦ Séquence) aux couleurs du thème
    style.configure("Plans.Treeview", background=SOFT_BG, fieldbackground=SOFT_BG, foreground=TEXT, rowheight=26,
                    borderwidth=0, font=("Segoe UI", 10))
    style.map("Plans.Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", TEXT)])
    style.configure("Plans.Treeview.Heading", background=CARD, foreground=MUTED, relief="flat",
                    font=("Segoe UI Semibold", 10))
    style.map("Plans.Treeview.Heading", background=[("active", CARD)])
    # Poignée entre la colonne de gauche et l'aperçu (redimensionnable à la souris).
    style.configure("TPanedwindow", background=BG)
    style.configure("Sash", sashthickness=6, gripcount=0, background=BORDER, lightcolor=BORDER, bordercolor=BORDER)
    style.map("Sash", background=[("active", ACCENT)])
    # Onglets façon web : barre blanche, onglet actif en bleu, rattaché au fond gris du contenu.
    style.configure("TNotebook", background=CARD, borderwidth=0, tabmargins=(20, 4, 0, 0))
    style.configure("TNotebook.Tab", background=CARD, foreground=MUTED, padding=(22, 10), borderwidth=0,
                    font=("Segoe UI Semibold", 11), lightcolor=CARD, bordercolor=CARD, focuscolor=CARD)
    style.map("TNotebook.Tab", background=[("selected", BG), ("active", HOVER)],
              foreground=[("selected", ACCENT)], lightcolor=[("selected", BG)], bordercolor=[("selected", BG)],
              expand=[("selected", (0, 0, 0, 0))])
    # Sous-onglets (catégories du constructeur de prompt) : l'onglet actif prend la couleur de la carte.
    style.configure("Sub.TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
    style.configure("Sub.TNotebook.Tab", background=BG, foreground=MUTED, padding=(10, 7), borderwidth=0,
                    font=("Segoe UI Semibold", 9), lightcolor=BG, bordercolor=BG, focuscolor=BG)
    style.map("Sub.TNotebook.Tab", background=[("selected", CARD), ("active", HOVER)],
              foreground=[("selected", ACCENT)], lightcolor=[("selected", CARD)], bordercolor=[("selected", CARD)],
              expand=[("selected", (0, 0, 0, 0))])
    style.configure("Icon.TButton", padding=(8, 5))
    # ← → de l'aperçu : flèches grandes et grasses, couleur d'accent, pour se voir sur l'image
    style.configure("Arrow.TButton", padding=(6, 0), font=("Segoe UI Semibold", 15), foreground=ACCENT)
    style.map("Arrow.TButton", foreground=[("disabled", BORDER), ("active", ACCENT)])
    style.configure("Toolbutton", background=CARD, foreground=TEXT, padding=(10, 5), relief="flat")
    style.map("Toolbutton", background=[("selected", ACCENT), ("active", HOVER)],
              foreground=[("selected", "white")])
    style.configure("Score.TLabel", background=CARD, font=("Segoe UI Semibold", 26))
    style.configure("Level.TLabel", background=CARD, font=("Segoe UI Semibold", 12))


_COLOR_OPTIONS = ("background", "foreground", "insertbackground", "highlightbackground", "highlightcolor",
                  "selectbackground", "selectforeground", "troughcolor", "activebackground", "activeforeground")


def apply_theme(root, name):
    """Change de thème en direct : styles ttk régénérés, et chaque widget Tk classique (zones de texte,
    étiquettes, séparateurs, canevas, listes déroulantes) reçoit la couleur du même rôle dans la nouvelle
    palette."""
    old = THEMES[THEME]
    set_palette(name)
    new = THEMES[THEME]
    mapping = {}
    for key in old:  # si deux rôles partagent une couleur, le premier (le plus général : TEXT…) l'emporte
        mapping.setdefault(old[key].lower(), new[key])
    setup_style(root)
    stack = [root]
    while stack:
        widget = stack.pop()
        stack.extend(widget.winfo_children())
        options = _COLOR_OPTIONS if not isinstance(widget, ttk.Widget) else ("foreground",)
        for option in options:
            try:
                value = str(widget.cget(option)).lower()
            except (tk.TclError, ValueError):
                continue
            if value in mapping:
                try:
                    widget.configure(**{option: mapping[value]})
                except tk.TclError:
                    pass
        if isinstance(widget, ttk.Combobox):  # liste déroulante déjà créée
            try:
                listbox = widget.tk.eval(f"ttk::combobox::PopdownWindow {widget}") + ".f.l"
                widget.tk.call(listbox, "configure", "-background", CARD, "-foreground", TEXT,
                               "-selectbackground", ACCENT, "-selectforeground", "white")
            except tk.TclError:
                pass


def read_saved_theme(config_file):
    """Thème enregistré dans les réglages (sombre par défaut) ; lecture rapide, avant la création de l'UI."""
    try:
        return json.loads(Path(config_file).read_text(encoding="utf-8")).get("theme", DEFAULT_THEME)
    except (OSError, ValueError, AttributeError):
        return DEFAULT_THEME


def card(parent, title=None, badge=None):
    """Carte blanche bordée ; renvoie (cadre extérieur, contenu)."""
    outer = ttk.Frame(parent, style="Card.TFrame", padding=16)
    if title:
        head = ttk.Frame(outer, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text=title, style="CardTitle.TLabel").pack(side="left")
        if badge:
            ttk.Label(head, text=badge, style="Badge.TLabel").pack(side="right")
    body = ttk.Frame(outer, style="Inner.TFrame")
    body.pack(fill="both", expand=True)
    return outer, body


def clear_button(outer, command, tip):
    """Bouton « ✕ Vider » dans le titre d'une carte (cadre extérieur renvoyé par card())."""
    head = outer.winfo_children()[0]
    button = ttk.Button(head, text="✕ Vider", style="Icon.TButton", command=command)
    button.pack(side="right")
    Tooltip(button, lambda: tip)
    return button


def preview_clear_button(area, command, what="l'image"):
    """Petit « ✕ » posé dans le coin haut droit de l'aperçu (sans prendre de place dans l'en-tête, déjà plein) :
    vide l'image ou la vidéo affichée (le fichier reste sur le disque)."""
    button = ttk.Button(area, text="✕", width=2, style="Icon.TButton", command=command)
    button.place(relx=1.0, x=-6, y=6, anchor="ne")
    Tooltip(button, lambda: f"Vider l'aperçu : {what} n'est plus affichée ni rouverte au prochain lancement.\n"
                            "Le fichier reste sur le disque.")
    return button


def preview_trash_button(area, command, what="l'image"):
    """Petit « 🗑 » sous le « ✕ » de l'aperçu : supprime du disque le fichier généré affiché (après confirmation,
    à la Corbeille de Windows), pour ne pas encombrer le dossier outputs avec des essais."""
    button = ttk.Button(area, text="🗑", width=2, style="Icon.TButton", command=command)
    button.place(relx=1.0, x=-6, y=44, anchor="ne")
    Tooltip(button, lambda: f"Supprimer du disque {what} générée affichée (après confirmation) : pratique pour "
                            "ne pas garder les essais.\nElle va dans la Corbeille de Windows : récupérable.\n\n"
                            "Touche Suppr : pareil (hors des champs de texte).")
    return button


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _file_key(path) -> str:
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except (OSError, ValueError):
        return os.path.normcase(str(path))


def list_outputs(folder, exts, keep=None, skip_variant=None):
    """Fichiers générés d'un dossier (sans les sous-dossiers), du plus ancien au plus récent (date de modification,
    puis nom). keep(nom) : garde le fichier ; skip_variant(chemin) : chemin de l'original si c'est une variante
    (« _retouche », « _sans_son ») à cacher quand l'original existe."""
    try:
        entries = [e for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(exts)]
    except OSError:
        return []
    files = []
    names = {e.name for e in entries}
    for e in entries:
        if keep and not keep(e.name):
            continue
        original = skip_variant(Path(e.path)) if skip_variant else None
        if original is not None and original.name in names:
            continue
        try:
            files.append((e.stat().st_mtime, e.name, Path(e.path)))
        except OSError:
            continue
    return [p for _, _, p in sorted(files)]


def without_retouche(path):
    """« x_retouche.png » → « x.png » (l'original), sinon None."""
    path = Path(path)
    return path.with_name(path.stem[:-len("_retouche")] + ".png") if path.stem.endswith("_retouche") else None


def without_silent(path):
    """« x_sans_son.mp4 » → « x.mp4 » (la vidéo avec le son), sinon None."""
    path = Path(path)
    return path.with_name(path.stem[:-len("_sans_son")] + path.suffix) if path.stem.endswith("_sans_son") else None


class PreviewHistory:
    """« ← » et « → » sous le « 🗑 » de l'aperçu : parcourir les essais du dossier de sortie de l'onglet.
    ← : l'essai précédent (le plus récent si rien n'est affiché, puis de plus en plus ancien) ; → : l'inverse.
    Le fichier chargé devient celui de l'aperçu : ✕ et 🗑 agissent sur lui. Au clavier (install_preview_keys) :
    flèche gauche = ←, flèche droite = →, Suppr = 🗑 (trash), sur l'onglet affiché.
    files() : chemins du plus ancien au plus récent ; current() : chemin affiché ou None ; show(chemin) : l'affiche
    (renvoie False en cas d'échec) ; canon(chemin) : entrée de la liste qui correspond (ex. original d'une retouche)."""

    instances = []   # tous les aperçus avec ← → (touches du clavier : celui de l'onglet affiché)

    def __init__(self, area, tab, files, current, show, what="l'image", canon=None, trash=None):
        self.tab, self._files, self._current, self._show, self.what = tab, files, current, show, what
        self.area, self.trash = area, trash   # trash : commande du 🗑 (touche Suppr)
        PreviewHistory.instances.append(self)
        self.browsing, self.direction = None, -1   # fichier chargé par les flèches et sens du dernier clic
        self._canon = canon or (lambda p: None)
        self.noun = noun = what.split("'")[-1].split()[-1]   # « image » / « vidéo »
        self.prev_btn = ttk.Button(area, text="←", width=2, style="Arrow.TButton", command=lambda: self.go(-1))
        self.prev_btn.place(relx=1.0, x=-6, y=82, anchor="ne")
        self.next_btn = ttk.Button(area, text="→", width=2, style="Arrow.TButton", command=lambda: self.go(1))
        self.next_btn.place(relx=1.0, x=-6, y=120, anchor="ne")
        Tooltip(self.prev_btn, lambda: self._tip(-1, f"{noun.capitalize()} précédente (plus ancienne)"))
        Tooltip(self.next_btn, lambda: self._tip(1, f"{noun.capitalize()} suivante (plus récente)"))
        for widget in (area, self.prev_btn, self.next_btn):
            widget.bind("<Enter>", lambda e: self.refresh(), add="+")
        # clic sur l'aperçu (image, vidéo, boutons) : le curseur quitte le champ de texte, les touches vont à
        # l'aperçu ; étiquette de liaison à part, pour ne pas être remplacée par un bind() de l'onglet
        for widget in (area, *area.winfo_children()):
            tags = widget.bindtags()
            if "PreviewFocus" not in tags:
                widget.bindtags((tags[0], "PreviewFocus") + tuple(tags[1:]))
        area.bind_class("PreviewFocus", "<Button-1>", PreviewHistory._clicked, add="")
        area.after(1500, self.refresh)   # états de départ (l'aperçu rouvert au lancement est alors en place)

    @staticmethod
    def _clicked(event):
        for history in PreviewHistory.instances:
            try:
                if str(event.widget) == str(history.area) or str(event.widget).startswith(str(history.area) + "."):
                    focus = history.area.focus_get()
                    if focus is None or focus.winfo_class() in TYPING_CLASSES:   # sortir d'un champ de texte
                        history.area.focus_set()
                    return
            except (tk.TclError, KeyError):
                return

    def files(self):
        try:
            return list(self._files())
        except Exception:
            return []

    def index(self, files):
        """Position de l'essai affiché dans la liste ; len(files) s'il n'y est pas (rien d'affiché, fichier d'ailleurs
        ou supprimé) : ← donne alors le plus récent."""
        current = self._current()
        if current:
            keys = [_file_key(f) for f in files]
            for candidate in (current, self._canon(current)):
                if candidate and _file_key(candidate) in keys:
                    return keys.index(_file_key(candidate))
        return len(files)

    def target(self, step):
        files = self.files()
        i = self.index(files) + step
        return (files[i], i, len(files)) if 0 <= i < len(files) else (None, i, len(files))

    def _tip(self, step, label):
        path, i, total = self.target(step)
        noun = self.noun
        if not total:
            return f"{label}\n\nAucune {noun} générée dans le dossier de sortie pour l'instant."
        if path is None:
            return f"{label}\n\n" + (f"C'est déjà la plus ancienne ({total} au total)." if step < 0 else
                                     f"C'est déjà la plus récente ({total} au total)." if self._current() else
                                     f"Rien d'affiché : « ← » montre la plus récente ({total} au total).")
        return (f"{label} :\n{path.name}  ·  {i + 1} / {total}\n\n✕ et 🗑 agissent ensuite sur {self.what} chargée."
                f"\nAu clavier : flèche {'gauche' if step < 0 else 'droite'} (hors des champs de texte).")

    def refresh(self):
        busy = tab_busy(self.tab, quiet=True)
        for step, button in ((-1, self.prev_btn), (1, self.next_btn)):
            try:
                button.configure(state="disabled" if busy or self.target(step)[0] is None else "normal")
            except tk.TclError:
                pass

    def go(self, step, quiet=False):
        """quiet : appel du clavier (touche maintenue) — un bip au lieu des fenêtres quand rien ne peut se faire."""
        if tab_busy(self.tab, quiet=True):
            if quiet:
                self.tab.bell()
                return False
            messagebox.showinfo("Génération en cours", "Cet onglet génère : attendez la fin (ou arrêtez) pour "
                                                       "parcourir les essais.", parent=self.tab.winfo_toplevel())
            return False
        path = self.target(step)[0]
        if path is None:
            self.refresh()
            if quiet:
                self.tab.bell()   # déjà au bout de la liste
            return False
        shown = self._show(str(path)) is not False
        if shown:
            self.browsing, self.direction = _file_key(path), step
        self.refresh()
        return shown

    def following(self):
        """Avant un 🗑 : les essais à afficher ensuite, dans l'ordre essayé — d'abord le précédent par date (le plus
        récent des plus anciens), puis, s'il n'y en a pas, celui dont la date est la plus proche (le plus ancien des
        plus récents). Vaut pour tout fichier affiché (généré, chargé par ← →, ouvert d'ailleurs : placé d'après
        sa date)."""
        current = self._current()
        if not current:
            return []
        files = self.files()
        i = self.index(files)
        if i < len(files):   # essai de l'onglet : ses voisins dans la liste (triée par date)
            return files[:i][::-1] + files[i + 1:]
        try:
            stamp = os.path.getmtime(current)
        except OSError:
            stamp = float("inf")   # fichier déjà parti : le plus récent des essais d'abord
        dates = []
        for f in files:
            try:
                dates.append((os.path.getmtime(f), f))
            except OSError:
                continue
        older = [f for t, f in dates if t <= stamp][::-1]
        newer = [f for t, f in dates if t > stamp]
        return older + newer

    def show_after_delete(self, candidates):
        """Après le 🗑 : affiche le premier essai encore présent (et lisible) ; rien sinon."""
        for path in candidates:
            if Path(path).is_file() and self._show(str(path)) is not False:
                self.browsing = _file_key(path)
                break
        self.refresh()


# Widgets où les flèches et Suppr servent au texte ou à la liste : les touches de l'aperçu n'y agissent pas
TYPING_CLASSES = {"Entry", "TEntry", "Text", "Spinbox", "TSpinbox", "TCombobox", "Listbox", "Treeview", "Scale",
                  "TScale", "TNotebook"}


def preview_for_tab(app):
    """L'aperçu avec ← → de l'onglet affiché de la fenêtre principale, ou None."""
    try:
        page = str(app.notebook.select())
    except (tk.TclError, AttributeError):
        return None
    for history in PreviewHistory.instances:
        try:
            area = str(history.area)
            if (area == page or area.startswith(page + ".")) and history.area.winfo_exists():
                return history
        except tk.TclError:
            continue
    return None


def preview_key(app, event, action):
    """Flèche gauche / droite = ← / → de l'aperçu, Suppr = 🗑 — sur l'onglet affiché, quand le curseur n'est pas
    dans un champ de texte, une liste ou une autre fenêtre. Renvoie "break" si la touche a servi."""
    try:
        focus = app.focus_get()
    except (tk.TclError, KeyError):   # ex. liste déroulante ouverte
        return None
    if focus is None or focus.winfo_toplevel() is not app:
        return None
    if focus.winfo_class() in TYPING_CLASSES and focus is not app.notebook:
        return None
    history = preview_for_tab(app)
    if history is None:
        return None
    if action == "delete":
        if history.trash is None:
            return None
        history.trash()
    else:
        history.go(-1 if action == "prev" else 1, quiet=True)
    return "break"


def install_preview_keys(app):
    """Touches des aperçus ② à ⑥. Sur la barre des onglets (qui a le curseur après un clic sur un onglet), les
    flèches parcourent aussi les essais au lieu de changer d'onglet, sur les onglets qui ont un aperçu."""
    for key, action in (("<Left>", "prev"), ("<Right>", "next"), ("<Delete>", "delete")):
        app.bind_all(key, lambda e, a=action: preview_key(app, e, a), add="+")
        app.notebook.bind(key, lambda e, a=action: preview_key(app, e, a))


def trash_available() -> bool:
    """Corbeille utilisable : Windows (Shell), ou le module send2trash ailleurs."""
    if os.name == "nt":
        return True
    try:
        import send2trash  # noqa: F401
        return True
    except ImportError:
        return False


def send_to_trash(paths, permanent=False) -> list:
    """Met les fichiers à la Corbeille (Windows : SHFileOperationW, annulable ; sinon send2trash), ou les supprime
    définitivement si permanent. Renvoie les erreurs (liste de textes), vide si tout s'est bien passé."""
    paths = [str(Path(p).resolve()) for p in paths if Path(p).exists()]
    if not paths:
        return []
    if not permanent and os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class SHFILEOPSTRUCTW(ctypes.Structure):
                _fields_ = [("hwnd", wintypes.HWND), ("wFunc", ctypes.c_uint), ("pFrom", ctypes.c_void_p),
                            ("pTo", ctypes.c_void_p), ("fFlags", ctypes.c_ushort),
                            ("fAnyOperationsAborted", wintypes.BOOL), ("hNameMappings", ctypes.c_void_p),
                            ("lpszProgressTitle", ctypes.c_void_p)]

            buffer = ctypes.create_unicode_buffer("\0".join(paths) + "\0\0")   # liste terminée par deux zéros
            # FO_DELETE, avec FOF_ALLOWUNDO (Corbeille) | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
            op = SHFILEOPSTRUCTW(None, 3, ctypes.addressof(buffer), None, 0x40 | 0x10 | 0x4 | 0x400, False, None,
                                 None)
            code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
            if code == 0 and not op.fAnyOperationsAborted:
                return [f"{Path(p).name} : toujours là" for p in paths if Path(p).exists()]
            return [f"Corbeille de Windows : échec (code {code})"]
        except Exception as e:
            return [f"Corbeille de Windows : {e}"]
    if not permanent:
        try:
            import send2trash
            errors = []
            for p in paths:
                try:
                    send2trash.send2trash(p)
                except Exception as e:
                    errors.append(f"{Path(p).name} : {e}")
            return errors
        except ImportError:
            return ["Corbeille indisponible"]
    errors = []
    for p in paths:
        try:
            os.remove(p)
        except OSError as e:
            errors.append(f"{Path(p).name} : {e}")
    return errors


def _inside(path, folders) -> bool:
    try:
        path = Path(path).resolve()
    except OSError:
        return False
    for folder in folders:
        try:
            if folder and path.is_relative_to(Path(folder).resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def delete_generated(tab, files, what, clear, output_dirs=(), uses=()):
    """« 🗑 » sous l'aperçu : supprime du disque le fichier généré affiché (et ses fichiers liés), après
    confirmation ; l'aperçu montre ensuite l'essai précédent par date (sinon le plus proche ; vide s'il n'en reste aucun). files : chemins (le premier est celui affiché) ; what : « l'image » ou
    « la vidéo » ; clear : fonction qui vide l'aperçu (renvoie False si l'onglet génère) ; output_dirs : dossiers
    de sortie (un fichier ailleurs est peut-être une image à soi : avertissement) ; uses : [(chemin, où)] des autres
    onglets qui s'en servent. Renvoie True si le fichier a été supprimé."""
    parent = tab.winfo_toplevel()
    files = [Path(f) for f in files if f and Path(f).is_file()]
    title = f"Supprimer {what}"
    if not files:
        messagebox.showinfo(title, f"Pas de {what.split()[-1]} générée affichée : rien à supprimer.", parent=parent)
        return False
    if tab_busy(tab):
        return False
    trash = trash_available()
    names = "\n".join(f"• {f.name}" for f in files)
    lines = [f"Supprimer du disque {'ce fichier' if len(files) == 1 else 'ces fichiers'} ?\n\n{names}\n\n"
             f"Dossier : {files[0].parent}"]
    lines.append("Ils vont dans la Corbeille (récupérables)." if trash and len(files) > 1 else
                 "Il va dans la Corbeille (récupérable)." if trash else
                 "⚠ Pas de Corbeille ici : la suppression est définitive.")
    roots = [ROOT / "outputs", *output_dirs]
    if not _inside(files[0], roots):
        lines.append(f"⚠ Ce fichier n'est pas dans un dossier de sortie d'Emaki : c'est peut-être une de vos "
                     f"propres images (ouverte dans l'onglet), pas un essai.")
    used = [where for path, where in uses if path and any(_same_file(path, f) for f in files)]
    if used:
        lines.append("⚠ Il sert aussi " + ", ".join(used) + " : il y restera affiché, mais le fichier n'existera "
                                                             "plus.")
    if not messagebox.askyesno(title, "\n\n".join(lines), icon="warning", default="no", parent=parent):
        return False
    history = getattr(tab, "history", None)   # ensuite : l'essai précédent par date (sinon le plus proche)
    following = [f for f in history.following() if not any(_same_file(f, g) for g in files)] if history else []
    if not clear(quiet=True):
        return False
    errors = send_to_trash(files, permanent=not trash)   # sans Corbeille : définitif, comme annoncé
    if errors and trash and any(f.exists() for f in files):
        if messagebox.askyesno(title, "Impossible de mettre à la Corbeille :\n" + "\n".join(errors)
                               + "\n\nSupprimer définitivement ?", icon="warning", default="no", parent=parent):
            errors = send_to_trash([f for f in files if f.exists()], permanent=True)
        else:
            return False
    if errors:
        messagebox.showerror(title, "Suppression incomplète :\n" + "\n".join(errors), parent=parent)
        return False
    if following:
        history.show_after_delete(following)
    return True


def _same_file(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def reset_drop(label, text, ipady):
    """Zone « cliquez pour choisir » remise à vide."""
    label.configure(image="", text=text)
    label.image = None
    label.pack_configure(ipady=ipady)


def tab_busy(tab, quiet=False):
    """Vrai si l'onglet génère (on ne vide pas un onglet en pleine génération)."""
    worker = getattr(tab, "worker", None)
    busy = bool(worker and worker.is_alive())
    if busy and not quiet:
        messagebox.showinfo("Génération en cours", "Cet onglet génère : attendez la fin (ou arrêtez) pour le vider.")
    return busy


def scroll_column(parent, button_text, command):
    """Colonne de gauche défilante + bouton principal fixé en bas. Renvoie (conteneur, contenu, bouton, canvas)."""
    sidebar = ttk.Frame(parent)
    sidebar.rowconfigure(0, weight=1)
    sidebar.columnconfigure(0, weight=1)
    canvas = tk.Canvas(sidebar, width=SIDEBAR_WIDTH, bg=BG, highlightthickness=0)
    canvas.grid(row=0, column=0, sticky="nsew")
    scroll = ttk.Scrollbar(sidebar, orient="vertical", command=canvas.yview)
    scroll.grid(row=0, column=0, sticky="nse")
    canvas.configure(yscrollcommand=scroll.set)
    bottom = ttk.Frame(sidebar)
    bottom.grid(row=1, column=0, sticky="ew", padx=(0, 14), pady=(14, 0))
    bottom.columnconfigure(1, weight=1)
    sidebar.bottom = bottom   # la roue dentée des préférences s'y place (App._add_gears)
    button = ttk.Button(bottom, text=button_text, style="Accent.TButton", command=command)
    button.grid(row=0, column=1, sticky="ew")
    content = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=content, anchor="nw", width=SIDEBAR_WIDTH - 14)
    content.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    # Le contenu suit la largeur de la colonne quand on la redimensionne.
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=max(e.width - 14, 100)), add="+")
    return sidebar, content, button, canvas


SIDEBAR_MIN, SIDEBAR_MAX, PREVIEW_MIN = 320, 900, 480


def pane_width(paned):
    """Largeur actuelle de la colonne de gauche (ou celle qui attend d'être appliquée)."""
    width = paned.wanted_width or (paned.sashpos(0) if paned.winfo_ismapped() else 0) or paned.last_width
    return width or None


def split_panes(parent, button_text, command):
    """Colonne de gauche + zone de droite séparées par une poignée : la colonne s'élargit ou se rétrécit
    à la souris (entre SIDEBAR_MIN et SIDEBAR_MAX, en laissant au moins PREVIEW_MIN à droite).
    Renvoie (panneau, contenu de la colonne, bouton principal, canvas, zone de droite)."""
    paned = ttk.PanedWindow(parent, orient="horizontal")
    sidebar, content, button, canvas = scroll_column(paned, button_text, command)
    right = ttk.Frame(paned, padding=(14, 0, 0, 0))
    paned.add(sidebar, weight=0)
    paned.add(right, weight=1)
    paned.wanted_width = paned.last_width = None

    def clamp(_event=None):
        high = max(SIDEBAR_MIN, min(SIDEBAR_MAX, paned.winfo_width() - PREVIEW_MIN))
        position = paned.sashpos(0)
        if not SIDEBAR_MIN <= position <= high:
            position = paned.sashpos(0, min(max(position, SIDEBAR_MIN), high))
        paned.last_width = position

    def apply_wanted(_event=None):
        if paned.wanted_width:  # largeur mémorisée, appliquée quand l'onglet est affiché
            paned.sashpos(0, paned.wanted_width)
            paned.wanted_width = None
            clamp()

    paned.bind("<ButtonRelease-1>", clamp, add="+")
    paned.bind("<Map>", lambda e: paned.after(60, apply_wanted), add="+")
    return paned, content, button, canvas, right


def hidden_holder(owner):
    """Cadre jamais affiché : y vivent les champs passés dans la fenêtre des préférences (les variables et les
    widgets restent, l'onglet les utilise comme avant ; la fenêtre affiche ses propres champs)."""
    holder = getattr(owner, "_prefs_hidden", None)
    if holder is None:
        holder = owner._prefs_hidden = ttk.Frame(owner)
    return ttk.Frame(holder)   # un cadre par appel : pack et grid ne s'y mélangent pas


def prefs_summary(body, app, page, text_fn, watch=(), button="⚙ Préférences…"):
    """Ligne « résumé » d'un onglet (modèle utilisé…) avec un bouton qui ouvre sa page de préférences."""
    row = ttk.Frame(body, style="Inner.TFrame")
    row.pack(fill="x", pady=(0, 6))
    label = ttk.Label(row, text="", style="Muted.TLabel", justify="left", wraplength=SIDEBAR_WIDTH - 170)
    label.pack(side="left", fill="x", expand=True)
    ttk.Button(row, text=button, command=lambda: app.open_preferences(page)).pack(side="right", padx=(8, 0))

    def refresh(*_a):
        try:
            label.configure(text=text_fn())
        except tk.TclError:
            pass

    for var in watch:
        var.trace_add("write", refresh)
    row.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - 150, 120)), add="+")
    refresh()
    return label


def open_folder(folder):
    """Ouvre un dossier dans l'Explorateur (Windows) ; ailleurs, affiche son chemin."""
    if hasattr(os, "startfile"):
        os.startfile(folder)
    else:
        messagebox.showinfo("Dossier", str(folder))


def short_path(path, empty="non choisi"):
    path = str(path or "").strip()
    return Path(path).name if path else empty


def path_row(body, label, var, browse):
    ttk.Label(body, text=label, style="Muted.TLabel").pack(anchor="w", pady=(0, 3))
    row = ttk.Frame(body, style="Inner.TFrame")
    row.pack(fill="x", pady=(0, 10))
    ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
    ttk.Button(row, text="…", width=3, command=browse).pack(side="left", padx=(6, 0))


class Tooltip:
    """Infobulle au survol d'un widget ; `text_fn()` donne le texte au moment de l'affichage."""

    def __init__(self, widget, text_fn, delay=450):
        self.widget, self.text_fn, self.delay = widget, text_fn, delay
        self.tip = self.job = None
        widget._tooltip_fn = text_fn   # reprise par la fenêtre des préférences
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event=None):
        self._hide()
        self.job = self.widget.after(self.delay, self._show)

    def _show(self):
        self.job = None
        text = (self.text_fn() or "").strip()
        if not text or not self.widget.winfo_viewable():
            return
        self.tip = tk.Toplevel(self.widget)
        self.tip.overrideredirect(True)
        self.tip.attributes("-topmost", True)
        tk.Label(self.tip, text=text, justify="left", wraplength=460, bg=TOOLTIP_BG, fg=TOOLTIP_FG,
                 font=("Segoe UI", 9), padx=10, pady=6).pack()
        self.tip.update_idletasks()
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        x = min(x, self.widget.winfo_screenwidth() - self.tip.winfo_width() - 8)  # reste dans l'écran
        self.tip.geometry(f"+{x}+{y}")

    def _hide(self, _event=None):
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


_combo_styles = 0


def _widen_dropdown(combo):
    """Élargit la liste déroulante à la largeur du plus long choix (la liste reste alignée à gauche)."""
    global _combo_styles
    values = combo.cget("values")
    if not values:
        return
    widest = max(font.nametofont("TkDefaultFont").measure(str(v)) for v in values) + 36
    extra = max(0, widest - combo.winfo_width())
    style_name = getattr(combo, "_dropdown_style", None)
    if style_name is None:
        _combo_styles += 1
        style_name = combo._dropdown_style = f"Wide{_combo_styles}.TCombobox"
        combo.configure(style=style_name)
    ttk.Style(combo).configure(style_name, postoffset=(0, 0, extra, 0))


def add_combo_tooltips(root):
    """Sur toutes les listes déroulantes : infobulle avec la valeur complète (+ détail éventuel fourni par
    `combo.tooltip_detail()`), et liste déroulante assez large pour les choix longs."""
    stack = [root]
    while stack:
        widget = stack.pop()
        stack.extend(widget.winfo_children())
        if not isinstance(widget, ttk.Combobox) or getattr(widget, "_has_tooltip", False):
            continue
        widget._has_tooltip = True

        def text(c=widget):
            value = c.get()
            detail = getattr(c, "tooltip_detail", None)
            return value + (f"\n\n{detail()}" if detail and value else "")

        Tooltip(widget, text)
        previous = widget.cget("postcommand")

        def post(c=widget, previous=previous):
            if previous:
                c.tk.call(previous)
            _widen_dropdown(c)

        widget.configure(postcommand=post)


def sampler_combo(parent, var):
    combo = ttk.Combobox(parent, textvariable=var, values=samplers.SAMPLERS, state="readonly")
    combo.tooltip_detail = lambda: samplers.SAMPLER_NOTES.get(var.get(), "")
    return combo


def scheduler_combo(parent, var):
    combo = ttk.Combobox(parent, textvariable=var, values=samplers.SCHEDULERS, state="readonly")
    combo.tooltip_detail = lambda: samplers.SCHEDULER_NOTES.get(var.get(), "")
    return combo


class PromptLibraryBar(ttk.Frame):
    """Prompts enregistrés : choisir dans la liste pour charger, enregistrer sous un nom, supprimer. Le bouton ⇅
    trie la liste par nom ou par date (récents ou anciens d'abord, date affichée), choix gardé par onglet."""

    PLACEHOLDER = "Prompts enregistrés…"
    EMPTY = "(aucun prompt enregistré)"

    def __init__(self, master, kind):
        super().__init__(master, style="Inner.TFrame")
        self.library = PromptLibrary(kind)
        self.prompt = self.negative = None
        self._display = {}   # texte affiché dans la liste -> nom du prompt
        self.sort_var = tk.StringVar(value=self.library.get_sort())
        self.choice = tk.StringVar(value=self.PLACEHOLDER)
        self.combo = ttk.Combobox(self, textvariable=self.choice, state="readonly", postcommand=self.refresh,
                                  width=12)   # s'élargit avec la colonne ; la liste ouverte s'adapte aux noms
        self.combo.pack(side="left", fill="x", expand=True)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.load())
        self.sort_btn = ttk.Menubutton(self, text="⇅", width=2)
        menu = tk.Menu(self.sort_btn, tearoff=False)
        for key, (label, _short) in PromptLibrary.SORTS.items():
            menu.add_radiobutton(label=label, value=key, variable=self.sort_var, command=self.set_sort)
        self.sort_btn.configure(menu=menu)
        self.sort_btn.pack(side="left", padx=(4, 0))
        Tooltip(self.sort_btn, lambda: "Trier les prompts enregistrés — actuellement : "
                + PromptLibrary.SORTS[self.sort_var.get()][0].lower())
        self.save_btn = ttk.Button(self, text="💾", width=3, style="Icon.TButton", command=self.save)
        self.save_btn.pack(side="left", padx=(4, 0))
        Tooltip(self.save_btn, "Enregistrer le prompt (et le négatif) sous un nom")
        self.delete_btn = ttk.Button(self, text="🗑", width=3, style="Icon.TButton", command=self.delete)
        self.delete_btn.pack(side="left", padx=(4, 0))
        Tooltip(self.delete_btn, "Supprimer le prompt choisi dans la liste")
        self.refresh()

    def attach(self, prompt, negative):
        self.prompt, self.negative = prompt, negative

    def set_sort(self, sort=None):
        if sort:
            self.sort_var.set(sort)
        self.library.set_sort(self.sort_var.get())
        self.refresh()

    @staticmethod
    def _date(saved):
        """« 2026-12-19 14:32 » -> « 19/12/2026 14:32 »."""
        try:
            day, hour = saved.split(" ", 1)
            y, m, d = day.split("-")
            return f"{d}/{m}/{y} {hour}"
        except ValueError:
            return saved or "sans date"

    def refresh(self):
        sort = self.sort_var.get()
        self._display = {}
        values = []
        for name, saved in self.library.entries(sort):
            shown = name if sort == "name" else f"{name}   · {self._date(saved)}"
            self._display[shown] = name
            values.append(shown)
        self.combo.configure(values=values or [self.EMPTY])

    @staticmethod
    def _set_text(widget, text):
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    def load(self):
        name = self._display.get(self.choice.get(), self.choice.get())
        data = self.library.get(name)
        if not data:
            self.choice.set(self.PLACEHOLDER)
            return
        self.choice.set(name)   # le nom seul (la date affichée dans la liste n'en fait pas partie)
        self._set_text(self.prompt, data.get("prompt", ""))
        self._set_text(self.negative, data.get("negative", ""))

    def save(self):
        prompt = prompt_for_transfer(self.prompt)   # étiquetée : les catégories sont gardées
        if not prompt:
            messagebox.showinfo("Enregistrer le prompt", "Le prompt est vide.")
            return
        current = self.choice.get()
        default = current if self.library.exists(current) else suggest_name(prompt_parts.plain(prompt))
        name = simpledialog.askstring("Enregistrer le prompt", "Nom du prompt :", initialvalue=default, parent=self)
        name = (name or "").strip()
        if not name:
            return
        if self.library.exists(name) and not messagebox.askyesno(
                "Enregistrer le prompt", f"Un prompt « {name} » existe déjà. Le remplacer ?"):
            return
        self.library.save(name, prompt, self.negative.get("1.0", "end").strip())
        self.refresh()
        self.choice.set(name)

    def delete(self):
        name = self.choice.get()
        if not self.library.exists(name):
            messagebox.showinfo("Supprimer le prompt", "Choisissez d'abord un prompt dans la liste.")
            return
        if messagebox.askyesno("Supprimer le prompt", f"Supprimer le prompt « {name} » ?"):
            self.library.delete(name)
            self.refresh()
            self.choice.set(self.PLACEHOLDER)


PROMPT_FONT_MIN, PROMPT_FONT_MAX = 8, 24


_prompt_fonts = {}  # référence gardée : un objet Font libéré par Python supprime aussi la police dans Tk


def prompt_font():
    """Police partagée par toutes les zones de prompt : changer sa taille les met toutes à jour."""
    root = tk._default_root
    if root not in _prompt_fonts:
        try:
            _prompt_fonts[root] = font.Font(root=root, name="EmakiPrompt", family="Segoe UI", size=10)
        except tk.TclError:  # déjà créée dans cette fenêtre
            _prompt_fonts[root] = font.nametofont("EmakiPrompt", root=root)
    return _prompt_fonts[root]


def change_prompt_font(delta):
    f = prompt_font()
    f.configure(size=max(PROMPT_FONT_MIN, min(PROMPT_FONT_MAX, int(f.cget("size")) + delta)))


def prompt_font_buttons(head):
    """Boutons A− / A+ dans l'en-tête d'une carte (taille du texte des prompts, Ctrl+molette aussi)."""
    for text, delta in (("A+", 1), ("A−", -1)):
        button = ttk.Button(head, text=text, width=3, style="Icon.TButton", command=lambda d=delta: change_prompt_font(d))
        button.pack(side="right", padx=(4, 0))
        Tooltip(button, lambda: "Taille du texte des prompts (aussi Ctrl + molette au-dessus d'un prompt)")


MAX_TOKENS = 512  # longueur d'entraînement des encodeurs T5 (Chroma) et UMT5 (Wan) ; au-delà, lu mais moins fiable
_tokenizers = {}


def blend(c1, c2, a):
    """Couleur hexadécimale entre c1 et c2 (a = part de c2)."""
    x, y = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (c1, c2))
    return "#" + "".join(f"{round(p + (q - p) * a):02x}" for p, q in zip(x, y))


def load_tokenizer(folder):
    """Tokenizer du dossier (cache partagé avec TokenCounter), chargé ici si besoin. None s'il est introuvable."""
    folder = str(folder)
    tok = _tokenizers.get(folder)
    if tok:
        return tok
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(folder)
    except Exception:
        return None
    _tokenizers[folder] = tok
    return tok


class TokenCounter:
    """Nombre de tokens d'une zone de prompt, sous la zone : au-delà de 512, la fin pèse moins (avertissement).
    Le tokenizer (dossier de configs du modèle) est chargé en arrière-plan à la première frappe. `chunked` :
    fonction renvoyant vrai pour un encodeur CLIP (SDXL), qui lit un prompt long en morceaux de 75 tokens."""

    def __init__(self, text, parent, tokenizer_dir, chunked=lambda: False):
        self.text, self.tokenizer_dir, self.chunked, self._job = text, tokenizer_dir, chunked, None
        self.label = ttk.Label(parent, text="", style="Muted.TLabel", justify="left")
        self.label.pack(anchor="w", pady=(4, 0))
        parent.bind("<Configure>", lambda e: self.label.configure(wraplength=max(e.width - 10, 150)), add="+")
        text.bind("<<Modified>>", self._modified, add="+")
        text.after(500, self.refresh)  # après la construction de l'onglet (dossier du modèle défini)

    def _modified(self, _event=None):
        self.text.edit_modified(False)
        if self._job:
            self.text.after_cancel(self._job)
        self._job = self.text.after(400, self.refresh)

    def _tokenizer(self):
        try:
            folder = str(self.tokenizer_dir() if callable(self.tokenizer_dir) else self.tokenizer_dir)
        except (AttributeError, tk.TclError):
            return None
        if folder not in _tokenizers:
            _tokenizers[folder] = None  # chargement en cours

            def load():  # fil secondaire : ne touche pas à l'interface (refresh réessaie depuis le fil principal)
                try:
                    from transformers import AutoTokenizer

                    _tokenizers[folder] = AutoTokenizer.from_pretrained(folder)
                except Exception:
                    _tokenizers[folder] = False

            threading.Thread(target=load, daemon=True).start()
        return _tokenizers[folder]

    def refresh(self):
        self._job = None
        prompt = self.text.get("1.0", "end").strip()
        if not prompt:
            self.label.configure(text="")
            return
        tokenizer = self._tokenizer()
        if tokenizer is None:  # en cours de chargement : nouvel essai un peu plus tard
            self._job = self.text.after(300, self.refresh)
            return
        if not tokenizer:
            return
        if self.chunked():
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            chunks = len(sdxl_i2i.split_chunks(ids, tokenizer))
            if chunks == 1:
                self.label.configure(text=f"{len(ids)} / {sdxl_i2i.CHUNK} tokens", foreground=MUTED)
            else:
                self.label.configure(text=f"{len(ids)} tokens, lus en {chunks} morceaux de {sdxl_i2i.CHUNK} (comme "
                                          "ComfyUI). Plus le prompt est long, moins chaque détail pèse ; un prompt "
                                          "court en mots-clés reste le plus précis pour SDXL.", foreground=MUTED)
            return
        ids = tokenizer(prompt).input_ids
        if len(ids) <= MAX_TOKENS:
            self.label.configure(text=f"{len(ids)} / {MAX_TOKENS} tokens", foreground=MUTED)
            return
        # Plus de coupure (comme ComfyUI) : tout est lu, mais les modèles ont été entraînés jusqu'à 512 tokens.
        self.label.configure(text=f"{len(ids)} tokens : tout est lu, mais au-delà de {MAX_TOKENS} (longueur "
                                  "d'entraînement des modèles) les détails de la fin pèsent moins. L'essentiel "
                                  "(action, sujet) en premier.", foreground=WARNING)


def text_area(parent, height):
    text = tk.Text(parent, height=height, wrap="word", font=prompt_font(), undo=True, relief="flat",
                   bg=CARD, fg=TEXT, insertbackground=TEXT, padx=10, pady=8, highlightthickness=1,
                   highlightbackground=BORDER, highlightcolor=ACCENT, selectbackground=ACCENT_SOFT,
                   selectforeground=TEXT)
    text.bind("<Control-MouseWheel>", lambda e: (change_prompt_font(1 if e.delta > 0 else -1), "break")[1])
    return text


class PartsPreview(tk.Text):
    """Aperçu du prompt envoyé au modèle (cases mises bout à bout), sous les cases d'un PromptPartsEditor. On ne
    tape pas dedans (on modifie les cases) ; tout texte écrit par le programme (prompt chargé, reçu d'un autre
    onglet ou d'Ollama, restauré au démarrage) est aussitôt rangé dans les cases : étiqueté « [LIGHTING] … », il
    va dans ses cases ; sans étiquette, dans « Texte libre ». get() renvoie donc toujours le texte du modèle."""

    NAV_KEYS = {"Up", "Down", "Left", "Right", "Prior", "Next", "Home", "End", "Shift_L", "Shift_R",
                "Control_L", "Control_R", "Tab", "ISO_Left_Tab"}

    def __init__(self, master, editor, **kw):
        super().__init__(master, **kw)
        self.editor = editor
        self.bind("<Key>", self._key)
        self.bind("<<Paste>>", self._paste)
        self.bind("<<Cut>>", lambda e: None if self.editor.text_mode else "break")
        self.bind("<<Clear>>", lambda e: None if self.editor.text_mode else "break")

    def _key(self, event):
        if self.editor.text_mode:   # mode Texte : on écrit directement, comme avant
            return None
        if event.keysym in self.NAV_KEYS or (event.state & 0x4 and event.keysym.lower() in ("c", "a", "insert")):
            return None
        if event.state & 0x4 and event.keysym.lower() == "v":
            return self._paste()
        self.editor.flash_hint()
        return "break"

    def _paste(self, event=None):
        if self.editor.text_mode:
            return None
        try:
            text = self.clipboard_get()
        except tk.TclError:
            return "break"
        self.editor.paste(text)
        return "break"

    def configure(self, cnf=None, **kw):
        state = kw.get("state", cnf.get("state") if isinstance(cnf, dict) else None)
        if state is not None and getattr(self, "editor", None) is not None:   # aussi zone["state"] = …
            self.editor.set_state(state)
        return super().configure(cnf, **kw)

    config = configure

    def edit_undo(self):
        """Ctrl+Z sur la zone (code d'Emaki, boutons) : revient au prompt d'avant le dernier remplacement (en mode
        Texte : l'annulation normale de la zone)."""
        if self.editor.text_mode:
            return super().edit_undo()
        if not self.editor.undo():
            raise tk.TclError("nothing to undo")

    def get(self, index1, index2=None):
        if self.editor._job:   # une case vient de changer : l'aperçu est d'abord mis à jour
            self.editor.flush()
        return super().get(index1, index2)

    def insert(self, index, chars, *args):
        super().insert(index, chars, *args)
        if not self.editor.writing:
            self.editor.external_change()

    def delete(self, index1, index2=None):
        super().delete(index1, index2)
        if not self.editor.writing:
            self.editor.external_change()

    def replace(self, index1, index2, chars, *args):
        super().replace(index1, index2, chars, *args)
        if not self.editor.writing:
            self.editor.external_change()


class PromptPartsEditor(ttk.Frame):
    """Prompt par catégories (prompt_parts.py) : une case par catégorie, dans l'ordre où le modèle lit les
    phrases (scheme « chroma » ou « wan ») ; toutes les cases restent affichées ; ＋ Personne ajoute une case par
    personne (plusieurs personnes). Sous les cases, l'aperçu (self.text, PartsPreview) montre ce qui part au
    modèle : les cases remplies mises bout à bout. Le reste d'Emaki lit et écrit self.text comme avant ;
    labeled() donne la forme étiquetée (entre onglets, avec Ollama, dans les prompts enregistrés)."""

    MAX_LINES = 8
    MODES_FILE = user_data.PROMPTS_DIR / "mode_saisie.json"   # zone -> « texte » ou « categories »

    def __init__(self, master, scheme="chroma", preview_height=3, split=None, rows_height=None, name=None,
                 text_height=8):
        super().__init__(master, style="Inner.TFrame")
        self.scheme = scheme
        self.name = name                    # nom de la zone (mode Catégories / Texte gardé d'une session à l'autre)
        self.preview_height, self.text_height = preview_height, text_height
        self.text_mode = False
        self._switch_text = None            # texte au moment du passage en mode Texte (inchangé : cases gardées)
        self.writing = False
        self.boxes = {}            # étiquette -> Text
        self.person_rows = []      # [(label, Text, bouton ✕)]
        self._job = None
        self._last = ""            # dernier texte écrit dans l'aperçu (pour reconnaître un ajout extérieur)
        self._history = []         # prompts (étiquetés) d'avant chaque remplacement : Ctrl+Z y revient
        self.split_command = split  # ✂ Répartir (Ollama), fourni par l'onglet
        self.canvas = None
        top = ttk.Frame(self, style="Inner.TFrame")
        top.pack(fill="x", pady=(0, 4))
        self.mode_var = tk.StringVar(value="categories")
        for value, label in (("texte", "¶ Texte"), ("categories", "▦ Catégories")):
            ttk.Radiobutton(top, text=label, value=value, variable=self.mode_var, style="Toolbutton",
                            command=self._mode_changed).pack(side="right")
        self.mode_tip = ttk.Label(top, text="", style="Muted.TLabel")
        self.mode_tip.pack(side="left")
        Tooltip(top, "▦ Catégories : une case par catégorie, dans l'ordre où le modèle lit les phrases.\n"
                     "¶ Texte : une seule zone de texte, comme avant ; le modèle reçoit exactement ce texte.\n"
                     "Rien ne se perd en passant de l'un à l'autre ; le choix est gardé pour cette zone.")
        if rows_height:   # zone des cases à hauteur limitée, avec son défilement (panneau sans défilement)
            holder = ttk.Frame(self, style="Inner.TFrame")
            holder.pack(fill="both", expand=True)
            self.rows_container = holder
            self.canvas = tk.Canvas(holder, height=rows_height, highlightthickness=0, bd=0, bg=CARD)
            bar = ttk.Scrollbar(holder, orient="vertical", command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=bar.set)
            bar.pack(side="right", fill="y")
            self.canvas.pack(side="left", fill="both", expand=True)
            self.grid_frame = ttk.Frame(self.canvas, style="Inner.TFrame")
            window = self.canvas.create_window(0, 0, window=self.grid_frame, anchor="nw")
            self.grid_frame.bind("<Configure>", lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")))
            self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(window, width=e.width))
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.canvas.bind(seq, self._wheel)
                self.grid_frame.bind(seq, self._wheel)
        else:
            self.grid_frame = ttk.Frame(self, style="Inner.TFrame")
            self.grid_frame.pack(fill="x")
            self.rows_container = self.grid_frame
        self.grid_frame.columnconfigure(1, weight=1)
        self._build_rows()
        tools = self.tools = ttk.Frame(self, style="Inner.TFrame")
        tools.pack(fill="x", pady=(4, 0))
        self.add_person_btn = ttk.Button(tools, text="＋ Personne", style="Icon.TButton", command=self.add_person)
        self.add_person_btn.pack(side="left")
        Tooltip(self.add_person_btn, "Plusieurs personnes : une case par personne, avec tout ce qui la concerne "
                                     "(Chroma ne mélange pas leurs traits quand chacune a ses propres phrases).")
        self.split_btn = ttk.Button(tools, text="✂ Répartir", style="Icon.TButton", command=self._split)
        self.split_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.split_btn, "Range le texte libre (texte collé, ancien prompt) dans les bonnes cases, avec "
                                "Ollama, sans changer les mots.")
        self.clear_btn = ttk.Button(tools, text="✕ Vider", style="Icon.TButton", command=self.clear)
        self.clear_btn.pack(side="right")
        Tooltip(self.clear_btn, "Vide toutes les cases (Ctrl+Z dans une case pour revenir).")
        self.hint = ttk.Label(self, text="Envoyé au modèle (les cases mises bout à bout) :", style="Muted.TLabel")
        self.hint.pack(anchor="w", pady=(8, 2))
        self.text = PartsPreview(self, self, height=preview_height, wrap="word", font=prompt_font(), undo=False,
                                 relief="flat", bg=SOFT_BG, fg=MUTED, insertbackground=TEXT, padx=10, pady=6,
                                 highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
                                 selectbackground=ACCENT_SOFT, selectforeground=TEXT)
        self.text.bind("<Control-MouseWheel>", lambda e: (change_prompt_font(1 if e.delta > 0 else -1), "break")[1])
        self.text.pack(fill="x")
        if self._load_mode() == "texte":
            self.mode_var.set("texte")
            self._apply_mode()

    # ------------------------------------------------------------------ mode Catégories / Texte
    def _load_mode(self):
        if not self.name:
            return "categories"
        try:
            return json.loads(self.MODES_FILE.read_text(encoding="utf-8")).get(self.name, "categories")
        except (OSError, ValueError, AttributeError):
            return "categories"

    def _save_mode(self):
        if not self.name:
            return
        try:
            data = json.loads(self.MODES_FILE.read_text(encoding="utf-8"))
            data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            data = {}
        data[self.name] = self.mode_var.get()
        try:
            self.MODES_FILE.parent.mkdir(parents=True, exist_ok=True)
            self.MODES_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass

    def set_mode(self, mode):
        """« texte » (une zone de texte, comme avant) ou « categories » (une case par catégorie)."""
        self.mode_var.set(mode)
        self._mode_changed()

    def _mode_changed(self):
        want_text = self.mode_var.get() == "texte"
        if want_text == self.text_mode:
            return
        if want_text:
            self.flush()
            self._switch_text = tk.Text.get(self.text, "1.0", "end-1c")
        else:
            text = tk.Text.get(self.text, "1.0", "end-1c")
            self.text_mode = False
            if text != self._switch_text:   # modifié en mode Texte : rangé (étiquettes) ou en texte libre
                self.set_parts(prompt_parts.parse(text, self.scheme))
            self._switch_text = None
        self._apply_mode()
        self._save_mode()

    def _apply_mode(self):
        self.text_mode = self.mode_var.get() == "texte"
        if self.text_mode:
            self.rows_container.pack_forget()
            self.tools.pack_forget()
            self.hint.configure(text="Prompt (texte, comme avant) :")
            self.text.configure(height=self.text_height, fg=TEXT, bg=CARD, undo=True)
            self.text.edit_reset()
            self.mode_tip.configure(text="")
        else:
            self.tools.pack(fill="x", pady=(4, 0), before=self.hint)
            self.rows_container.pack(fill="both" if self.canvas is not None else "x",
                                     expand=self.canvas is not None, before=self.tools)
            self.hint.configure(text="Envoyé au modèle (les cases mises bout à bout) :")
            self.text.configure(height=self.preview_height, fg=MUTED, bg=SOFT_BG, undo=False)
            self.mode_tip.configure(text="")

    # ------------------------------------------------------------------ cases
    def _make_box(self):
        box = tk.Text(self.grid_frame, height=1, wrap="word", font=prompt_font(), undo=True, relief="flat", bg=CARD,
                      fg=TEXT, insertbackground=TEXT, padx=6, pady=3, highlightthickness=1,
                      highlightbackground=BORDER, highlightcolor=ACCENT, selectbackground=ACCENT_SOFT,
                      selectforeground=TEXT, width=10)
        box.bind("<<Modified>>", lambda e, b=box: self._box_modified(b))
        box.bind("<Configure>", lambda e, b=box: self._width_changed(b, e.width), add="+")
        if self.canvas is not None:   # molette sur une case : fait défiler la zone des cases
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                box.bind(seq, self._wheel)
        box.bind("<Tab>", lambda e, b=box: self._focus_next(b, 1))
        box.bind("<Shift-Tab>", lambda e, b=box: self._focus_next(b, -1))
        try:   # Maj+Tab sous Linux ; cette touche n'existe pas sous Windows (Maj+Tab y est <Shift-Tab>)
            box.bind("<ISO_Left_Tab>", lambda e, b=box: self._focus_next(b, -1))
        except tk.TclError:
            pass
        box.bind("<Control-MouseWheel>", lambda e: (change_prompt_font(1 if e.delta > 0 else -1), "break")[1])
        for key in ("<Control-z>", "<Control-Z>"):
            box.bind(key, lambda e, b=box: self._undo_key(b))
        return box

    def _undo_key(self, box):
        """Ctrl+Z dans une case : la frappe dans la case d'abord, puis le prompt d'avant le dernier remplacement."""
        try:
            box.edit_undo()
        except tk.TclError:
            self.undo()
        return "break"

    def undo(self) -> bool:
        if not self._history:
            return False
        labeled = self._history.pop()
        self.set_parts(prompt_parts.parse(labeled, self.scheme), record=False)
        return True

    def _label(self, text, tip):
        label = ttk.Label(self.grid_frame, text=text, style="Muted.TLabel", wraplength=118, justify="left")
        Tooltip(label, lambda: tip)
        if self.canvas is not None:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                label.bind(seq, self._wheel)
        return label

    def _wheel(self, event):
        if self.canvas is None:
            return None
        if getattr(event, "num", None) in (4, 5):
            step = -1 if event.num == 4 else 1
        else:
            step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step * 2, "units")
        return "break"

    def _width_changed(self, box, width):
        """Ne réajuste la hauteur d'une case que si sa largeur change (pas à chaque nouvelle disposition)."""
        if getattr(box, "_fit_width", None) != width:
            box._fit_width = width
            self._fit(box)

    def _build_rows(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.boxes, self.person_rows = {}, []
        for tag, label, tip in prompt_parts.SCHEMES[self.scheme]:
            if tag == prompt_parts.PERSON:
                self._person_anchor = len(self.boxes)
                continue
            box = self._make_box()
            self.boxes[tag] = box
            box.label = self._label(label, tip)
        self._regrid()

    def _ordered_widgets(self):
        """[(libellé, case, bouton ✕ ou None)] dans l'ordre de lecture."""
        out = []
        for tag, _, _ in prompt_parts.SCHEMES[self.scheme]:
            if tag == prompt_parts.PERSON:
                out += [(label, box, btn) for label, box, btn in self.person_rows]
            else:
                out.append((self.boxes[tag].label, self.boxes[tag], None))
        return out

    def _regrid(self):
        for row, (label, box, btn) in enumerate(self._ordered_widgets()):
            label.grid(row=row, column=0, sticky="nw", padx=(0, 6), pady=(2, 2))
            box.grid(row=row, column=1, sticky="ew", pady=(2, 2))
            if btn is not None:
                btn.grid(row=row, column=2, sticky="n", padx=(4, 0), pady=(2, 0))

    def add_person(self, text=""):
        n = len(self.person_rows) + 1
        label = self._label(prompt_parts.label_of(prompt_parts.PERSON, self.scheme, n),
                            prompt_parts.help_of(prompt_parts.PERSON, self.scheme))
        box = self._make_box()
        btn = ttk.Button(self.grid_frame, text="✕", width=2, style="Icon.TButton")
        self.person_rows.append((label, box, btn))
        btn.configure(command=lambda b=box: self.remove_person(b))
        Tooltip(btn, "Retirer cette personne")
        if text:
            self._set_box(box, text)
        self._regrid()
        if not text:
            box.focus_set()
        self._schedule()
        return box

    def remove_person(self, box):
        rows = [r for r in self.person_rows if r[1] is not box]
        for label, b, btn in self.person_rows:
            if b is box:
                label.destroy(), b.destroy(), btn.destroy()
        self.person_rows = rows
        for n, (label, _, _) in enumerate(self.person_rows, start=1):
            label.configure(text=prompt_parts.label_of(prompt_parts.PERSON, self.scheme, n))
        self._regrid()
        self._schedule()

    def _set_box(self, box, text):
        state = box.cget("state")
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state=state)
        box.edit_modified(False)
        box.edit_reset()
        self._fit(box)

    def _fit(self, box):
        try:
            lines = int(box.tk.call(box._w, "count", "-displaylines", "1.0", "end-1c") or 0) + 1
        except (tk.TclError, ValueError):
            lines = 1
        height = max(1, min(lines, self.MAX_LINES))
        if int(box.cget("height")) != height:   # inchangée : ne rien redemander (sinon nouvelle disposition)
            box.configure(height=height)

    def _focus_next(self, box, step):
        boxes = [b for _, b, _ in self._ordered_widgets()]
        if box in boxes:
            boxes[(boxes.index(box) + step) % len(boxes)].focus_set()
        return "break"

    def _box_modified(self, box):
        if not box.edit_modified():
            return
        box.edit_modified(False)
        self._fit(box)
        self._schedule()

    def _schedule(self):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(150, self._write)

    # ------------------------------------------------------------------ lecture / écriture
    def get_parts(self) -> "prompt_parts.PromptParts":
        if self.text_mode:   # mode Texte : le texte écrit (étiqueté ou non)
            return prompt_parts.parse(tk.Text.get(self.text, "1.0", "end-1c"), self.scheme)
        values = {tag: box.get("1.0", "end-1c").strip() for tag, box in self.boxes.items()}
        persons = [box.get("1.0", "end-1c").strip() for _, box, _ in self.person_rows]
        return prompt_parts.PromptParts(self.scheme, values, persons)

    def set_parts(self, parts, write=True, record=True):
        if record:   # remplacement (prompt chargé, corrigé, reçu…) : l'ancien reste accessible par Ctrl+Z
            before = self.labeled()
            if before and before != parts.labeled():
                self._history = (self._history + [before])[-30:]
        for label, box, btn in self.person_rows:
            label.destroy(), box.destroy(), btn.destroy()
        self.person_rows = []
        for tag, box in self.boxes.items():
            self._set_box(box, parts.values.get(tag, ""))
        for text in parts.persons:
            self.add_person(text)
        self._regrid()
        if write:   # mode Texte : la zone affiche le texte lu, donc on y écrit le prompt reçu (pas les cases)
            self._write(parts if self.text_mode else None)

    def labeled(self) -> str:
        return self.get_parts().labeled()

    def set_text(self, text):
        """Texte étiqueté (rangé dans les cases) ou non (dans « Texte libre »)."""
        self.set_parts(prompt_parts.parse(text, self.scheme))

    def clear(self):
        self.set_parts(prompt_parts.PromptParts(self.scheme))

    def set_state(self, state):
        """Grisé pendant une génération (comme l'ancienne zone de texte) : les cases aussi."""
        for _, box, btn in self._ordered_widgets():
            box.configure(state=state)
            if btn is not None:
                btn.configure(state=state)
        for btn in (self.add_person_btn, self.split_btn, self.clear_btn):
            btn.configure(state=state)

    def _write(self, parts=None):
        """Aperçu = les cases mises bout à bout (texte envoyé au modèle). parts : prompt reçu en mode Texte (écrit
        dans la zone, un seul pas d'annulation)."""
        self._job = None
        text = (parts if parts is not None else self.get_parts()).join()
        if text == self.text.get("1.0", "end-1c"):
            self._last = text
            return
        self.writing = True
        state = tk.Text.cget(self.text, "state")
        undoable = self.text_mode and parts is not None
        try:
            tk.Text.configure(self.text, state="normal")
            if undoable:   # Ctrl+Z dans la zone : l'ancien texte revient en une fois
                tk.Text.edit_separator(self.text)
                tk.Text.configure(self.text, autoseparators=False)
            self.text.delete("1.0", "end")
            self.text.insert("1.0", text)
        finally:
            if undoable:
                tk.Text.edit_separator(self.text)
                tk.Text.configure(self.text, autoseparators=True)
            tk.Text.configure(self.text, state=state)
            self.writing = False
        self._last = text
        if self.text_mode:   # prompt reçu en mode Texte : ses cases sont gardées pour le retour en Catégories
            self._switch_text = text
        self.text.edit_modified(True)   # compteur de tokens et autres suiveurs

    def flush(self):
        """Écrit tout de suite l'aperçu (avant une lecture par le reste d'Emaki)."""
        job, self._job = self._job, None
        if job:
            self.after_cancel(job)
            self._write()

    def external_change(self):
        """Le programme a écrit dans l'aperçu : on range ce texte dans les cases (mode Texte : un texte étiqueté
        reçu est affiché en clair ; un texte suivi reste tel quel)."""
        text = self.text.get("1.0", "end-1c")
        if self.text_mode:
            if prompt_parts.has_labels(text):
                self.set_parts(prompt_parts.parse(text, self.scheme))
            return
        if text == self._last:
            return
        if not text.strip():
            parts = prompt_parts.PromptParts(self.scheme)
        elif prompt_parts.has_labels(text):
            parts = prompt_parts.parse(text, self.scheme)
        else:
            parts = self.get_parts()
            added = self._inserted(self._last, text)
            if added is not None and self._last:
                parts.values[prompt_parts.FREE] = (parts.values[prompt_parts.FREE] + " " + added).strip()
            else:   # tout le texte a changé : ancien prompt, texte collé…
                parts = prompt_parts.parse(text, self.scheme)
        self.set_parts(parts)

    @staticmethod
    def _inserted(before, after):
        """Texte ajouté à before pour faire after (seulement des ajouts), sinon None."""
        matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
        added = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "delete"):
                return None
            if tag == "insert":
                added.append(after[j1:j2])
        return " ".join(" ".join(a.split()) for a in added if a.strip())

    def add_to(self, tag, text, front=False):
        """Ajoute une phrase à une case (une seule fois). Renvoie True si elle a été ajoutée."""
        parts = self.get_parts()
        if text in parts.join():
            return False
        old = parts.values.get(tag, "")
        parts.values[tag] = (f"{text} {old}" if front else f"{old} {text}").strip()
        self.set_parts(parts)
        return True

    def replace_words(self, mapping):
        """Remplace des passages dans les cases (sans toucher au rangement)."""
        text = self.labeled()
        for old, new in mapping.items():
            text = text.replace(old + " ", new + " " if new else "").replace(old, new)
        self.set_text(text)

    def paste(self, text):
        """Coller dans l'aperçu : étiqueté, remplace les cases ; sinon, s'ajoute au texte libre."""
        if prompt_parts.has_labels(text):
            self.set_text(text)
            return
        parts = self.get_parts()
        parts.values[prompt_parts.FREE] = (parts.values[prompt_parts.FREE] + " " + text.strip()).strip()
        self.set_parts(parts)

    def flash_hint(self):
        if self.text_mode:
            return
        self.hint.configure(text="Modifie le texte dans les cases ci-dessus (l'aperçu montre ce qui part au "
                                 "modèle) :")
        self.after(2500, lambda: self.hint.winfo_exists() and self.hint.configure(
            text="Envoyé au modèle (les cases mises bout à bout) :"))

    def _split(self):
        if self.split_command is None:
            messagebox.showinfo("Répartir", "Ollama n'est pas disponible ici.", parent=self)
            return
        if self.get_parts().is_empty():
            return
        self.split_command(self)


def prompt_for_transfer(widget) -> str:
    """Le prompt d'une zone, sous la forme qui garde les catégories (étiquetée) si c'est un aperçu de cases."""
    editor = getattr(widget, "editor", None)
    if editor is not None:
        editor.flush()
        return editor.labeled()
    return widget.get("1.0", "end").strip()


def prompt_for_model(widget) -> str:
    """Le texte envoyé au modèle (cases mises bout à bout, sans étiquette)."""
    editor = getattr(widget, "editor", None)
    if editor is not None:
        editor.flush()
        return editor.get_parts().join()
    return prompt_parts.plain(widget.get("1.0", "end"))


class VideoPlayer(ttk.Frame):
    """Lecteur de frames PIL : lecture/pause, curseur, boucle, ping-pong (aller puis retour), ralenti, boucle
    entre deux points A et B ; l'image s'adapte à la taille du cadre. Double-clic : plein écran, synchronisé
    avec le lecteur (même frame, mêmes modes)."""

    SPEEDS = {"×1": 1.0, "×0,5": 0.5, "×0,25": 0.25, "×0,1": 0.1}

    def __init__(self, master):
        super().__init__(master, style="Inner.TFrame")
        self.frames, self.photos = [], []
        self.fps, self.index = 16, 0
        self.mark_a = self.mark_b = None  # boucle A-B : indices des frames de début et de fin (None : bout)
        self.direction = 1  # 1 : vers l'avant, -1 : retour (ping-pong)
        self.playing = self.finished = False
        self._job = self._resize_job = None
        self._size = (0, 0)
        self._full = None  # plein écran ouvert : {"label", "size", "photo"}

        # Barres de commandes d'abord, collées en bas : prioritaires sur l'image, elles restent visibles même si
        # la fenêtre est basse ou la vidéo en portrait (avant, l'image prenait toute la place et coupait la
        # seconde barre : vitesse et boucle A-B).
        bar2 = ttk.Frame(self, style="Inner.TFrame")
        bar2.pack(side="bottom", fill="x", pady=(8, 0))
        bar = ttk.Frame(self, style="Inner.TFrame")
        bar.pack(side="bottom", fill="x", pady=(12, 0))

        # Cadre de taille libre : l'image s'adapte à la place restante sans jamais imposer sa propre taille
        # (sinon la vignette, calculée à la taille du cadre, l'empêchait de rétrécir).
        holder = ttk.Frame(self, style="Inner.TFrame")
        holder.pack(side="top", fill="both", expand=True)
        holder.pack_propagate(False)
        holder.configure(height=160)
        self.placeholder = ("La vidéo générée s'affichera ici\n\nou « Ouvrir une vidéo » pour revoir un résultat"
                            "\n\n(double-clic sur la vidéo : plein écran)")
        self.screen = ttk.Label(holder, style="Player.TLabel", anchor="center", text=self.placeholder)
        self.screen.pack(fill="both", expand=True)
        self.screen.bind("<Configure>", self._on_resize)
        self.screen.bind("<Double-Button-1>", lambda e: self.open_fullscreen())

        self.play_btn = ttk.Button(bar, text="▶  Lecture", width=11, command=self.toggle, state="disabled")
        self.play_btn.pack(side="left")
        self.loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Boucle", variable=self.loop).pack(side="left", padx=(12, 0))
        self.pingpong = tk.BooleanVar(value=False)
        pingpong = ttk.Checkbutton(bar, text="Ping-pong", variable=self.pingpong, command=self._on_pingpong)
        pingpong.pack(side="left", padx=12)
        Tooltip(pingpong, lambda: "Lecture à l'endroit puis à l'envers, sans saut à la fin de la vidéo\n"
                                  "(avec « Boucle » : aller-retour sans fin ; sans : un seul aller-retour)")
        self.position = tk.DoubleVar()
        self.slider = ttk.Scale(bar, from_=0, to=0, variable=self.position, command=self._on_seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=6)
        self.counter = ttk.Label(bar, text="0 / 0", width=10, anchor="e", style="Muted.TLabel")
        self.counter.pack(side="left")

        # Ralenti et boucle entre deux points (seconde barre, créée plus haut)
        ttk.Label(bar2, text="Vitesse", style="Muted.TLabel").pack(side="left")
        self.speed = tk.StringVar(value="×1")
        speed = ttk.Combobox(bar2, textvariable=self.speed, values=list(self.SPEEDS), state="readonly", width=6)
        speed.pack(side="left", padx=(6, 18))
        Tooltip(speed, lambda: "Ralenti de la lecture (la vidéo enregistrée ne change pas).")
        ttk.Label(bar2, text="Boucle A-B", style="Muted.TLabel").pack(side="left")
        for text, command, tip in (
                ("A", self.set_mark_a, "Début de la boucle : l'image affichée (curseur ou ← →)."),
                ("B", self.set_mark_b, "Fin de la boucle : l'image affichée."),
                ("✕", self.clear_marks, "Retirer A et B : lecture de toute la vidéo.")):
            button = ttk.Button(bar2, text=text, width=3, command=command)
            button.pack(side="left", padx=(6, 0))
            Tooltip(button, lambda tip=tip: tip)
        self.marks_label = ttk.Label(bar2, text="", style="Muted.TLabel")
        self.marks_label.pack(side="left", padx=(10, 0))

    # -- boucle A-B
    def _range(self):
        """(première, dernière) frame jouées : A et B s'ils sont posés, sinon le début et la fin."""
        last = max(0, len(self.photos) - 1)
        lo = self.mark_a if self.mark_a is not None else 0
        hi = self.mark_b if self.mark_b is not None else last
        return min(lo, last), min(hi, last)

    def set_mark_a(self):
        if self.photos:
            self.mark_a = self.index
            if self.mark_b is not None and self.mark_b <= self.mark_a:
                self.mark_b = None  # B avant A : retiré
            self._update_marks()

    def set_mark_b(self):
        if self.photos:
            self.mark_b = self.index
            if self.mark_a is not None and self.mark_a >= self.mark_b:
                self.mark_a = None
            self._update_marks()

    def clear_marks(self):
        self.mark_a = self.mark_b = None
        self._update_marks()

    def _update_marks(self):
        self.direction = 1
        if self.mark_a is None and self.mark_b is None:
            self.marks_label.configure(text="")
            return
        lo, hi = self._range()
        self.marks_label.configure(text=f"frames {lo + 1} → {hi + 1} ({(hi - lo + 1) / self.fps:.1f} s)")

    def load(self, frames, fps):
        self.stop()
        self.frames, self.fps, self.index = frames, max(1, int(round(fps))), 0
        self.mark_a = self.mark_b = None  # autre vidéo : autres repères
        self._update_marks()
        self.direction = 1
        self.slider.configure(to=max(0, len(frames) - 1))
        self.play_btn.configure(state="normal" if frames else "disabled")
        self._rebuild()
        self.play()

    def _rebuild(self):
        """Recalcule les vignettes à la taille actuelle du lecteur."""
        w, h = max(self.screen.winfo_width(), 64), max(self.screen.winfo_height(), 64)
        self._size = (w, h)
        self.photos = []
        for f in self.frames:
            f = f.copy()
            scale = min(w / f.width, h / f.height)
            f = f.resize((max(1, int(f.width * scale)), max(1, int(f.height * scale))), Image.Resampling.LANCZOS)
            self.photos.append(ImageTk.PhotoImage(f))
        if self.photos:
            self._show(min(self.index, len(self.photos) - 1))

    def _on_resize(self, event):
        if not self.frames or (abs(event.width - self._size[0]) < 8 and abs(event.height - self._size[1]) < 8):
            return
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(250, self._rebuild)

    def _show(self, i):
        self.index = i
        self.screen.configure(image=self.photos[i], text="")
        self.position.set(i)
        self.counter.configure(text=f"{i + 1} / {len(self.photos)}")
        if self._full:
            self._render_full(i)

    # -- plein écran : un thread agrandit les frames d'avance (à partir de la frame affichée) ; libéré à la fermeture
    def open_fullscreen(self):
        if not self.photos or self._full:
            return
        first = self.frames[0]
        win, label, size = fullscreen_window(self, f"{first.width}×{first.height} · {len(self.frames)} frames",
                                             self._close_fullscreen, keys="Espace : lecture/pause  ·  ← → : image "
                                                                           "par image  ·  A / B : boucle A-B")
        frames = self.frames
        full = self._full = {"label": label, "size": size, "photo": None, "frames": frames,
                             "cache": [None] * len(frames), "stop": threading.Event()}

        def prepare(start=self.index):
            for k in range(len(frames)):
                if full["stop"].is_set():
                    return
                i = (start + k) % len(frames)
                if full["cache"][i] is None:
                    full["cache"][i] = fit_image(frames[i], size, Image.Resampling.BICUBIC)

        threading.Thread(target=prepare, daemon=True).start()
        win.bind("<space>", lambda e: self.toggle())
        win.bind("<Left>", lambda e: self._step(-1))
        win.bind("<Right>", lambda e: self._step(1))
        for key, command in (("a", self.set_mark_a), ("b", self.set_mark_b)):
            win.bind(f"<KeyPress-{key}>", lambda e, c=command: c())
            win.bind(f"<KeyPress-{key.upper()}>", lambda e, c=command: c())
        self._render_full(self.index)
        if not self.playing:
            self.play()

    def _close_fullscreen(self):
        if self._full:
            self._full["stop"].set()
        self._full = None

    def clear(self):
        """Plus de vidéo : lecteur vide, comme au lancement."""
        self.stop()
        if self._full:
            try:
                self._full["label"].winfo_toplevel().destroy()
            except tk.TclError:
                pass
            self._close_fullscreen()
        self.frames, self.photos, self.index = [], [], 0
        self.mark_a = self.mark_b = None
        self._update_marks()
        self.position.set(0)
        self.slider.configure(to=0)
        self.counter.configure(text="0 / 0")
        self.play_btn.configure(state="disabled")
        self.screen.configure(image="", text=self.placeholder)

    def _render_full(self, i):
        full = self._full
        if not full["label"].winfo_exists():
            self._close_fullscreen()
            return
        if full["frames"] is not self.frames:  # une autre vidéo a été chargée entre-temps
            full["stop"].set()
            full.update(frames=self.frames, cache=[None] * len(self.frames))
        frame = full["cache"][i]
        if frame is None:  # pas encore prête : agrandie tout de suite
            frame = full["cache"][i] = fit_image(self.frames[i], full["size"], Image.Resampling.BICUBIC)
        full["photo"] = ImageTk.PhotoImage(frame)
        full["label"].configure(image=full["photo"])

    def _step(self, delta):
        """Image par image (met la lecture en pause)."""
        if self.photos:
            self.stop()
            self._show(max(0, min(len(self.photos) - 1, self.index + delta)))

    def _on_seek(self, value):
        if self.photos:
            self._show(int(float(value)))

    def _on_pingpong(self):
        if not self.pingpong.get():
            self.direction = 1

    def _next_index(self):
        """Frame suivante, ou None quand la lecture est terminée (boucle décochée). Entre A et B si posés."""
        lo, hi = self._range()
        if not lo <= self.index <= hi:  # curseur déplacé hors de la boucle A-B : retour au début de la boucle
            self.direction = 1
            return lo
        if self.pingpong.get() and hi > lo:
            nxt = self.index + self.direction
            if nxt > hi:  # bout : demi-tour (sans répéter la dernière frame)
                self.direction = -1
                return hi - 1
            if nxt < lo:  # retour au début : l'aller-retour est fini
                if not self.loop.get():
                    return None
                self.direction = 1
                return min(lo + 1, hi)
            return nxt
        nxt = self.index + 1
        if nxt > hi:
            return lo if self.loop.get() else None
        return nxt

    def _interval(self):
        """Durée d'affichage d'une frame (ms), ralenti compris."""
        return 1000 / (self.fps * self.SPEEDS.get(self.speed.get(), 1.0))

    def _tick(self):
        start = time.perf_counter()
        nxt = self._next_index()
        if nxt is None:
            self.stop()
            self.finished = True
            return
        self._show(nxt)
        # Cadence tenue : le temps d'affichage (plein écran surtout) est déduit de l'attente suivante.
        spent = int((time.perf_counter() - start) * 1000)
        self._job = self.after(max(1, int(self._interval()) - spent), self._tick)

    def play(self):
        if self.photos and not self.playing:
            if self.finished:  # relancer une lecture terminée : on repart du début (de la boucle A-B)
                self.index, self.direction = self._range()[0], 1
            self.finished = False
            self.playing = True
            self.play_btn.configure(text="⏸  Pause")
            self._job = self.after(int(self._interval()), self._tick)

    def stop(self):
        self.playing = False
        self.play_btn.configure(text="▶  Lecture")
        for job in (self._job, self._resize_job):
            if job:
                self.after_cancel(job)
        self._job = self._resize_job = None

    def toggle(self):
        self.stop() if self.playing else self.play()


def fmt_duration(seconds):
    if seconds is None:
        return "—"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")


def process_private_gb():
    """Mémoire privée du processus (Windows), en Go ; None si indisponible."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                                               "PrivateUsage")]

        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PrivateUsage / 2**30
    except Exception:
        pass
    return None


def gpu_used_gb():
    """(VRAM utilisée sur la carte, VRAM totale) en Go ; None si indisponible."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free, total = torch.cuda.mem_get_info()
            return (total - free) / 2**30, total / 2**30
    except Exception:
        pass
    return None


class ProgressPanel(ttk.Frame):
    """Suivi détaillé : étapes du pipeline, KSampler (step, sigma, blocs), temps, VRAM/RAM, journal."""


    def __init__(self, master, stages=STAGES):
        super().__init__(master, style="Inner.TFrame")
        self.stages = stages
        self.running = False
        self._blink = False
        self._build()
        self.reset()

    # ------------------------------------------------------------------ UI
    def _build(self):
        # Vue compacte (toujours visible) : titre, résumé, état, barre globale. Le détail (étapes, KSampler,
        # compteurs, journal) se déplie à la demande : replié, l'aperçu au-dessus gagne ~300 px de hauteur.
        top = ttk.Frame(self, style="Inner.TFrame")
        top.pack(fill="x")
        ttk.Label(top, text="Progression", style="CardTitle.TLabel").pack(side="left")
        self.summary = ttk.Label(top, text="", style="Muted.TLabel")
        self.summary.pack(side="left", padx=(14, 0))
        self.details_btn = ttk.Button(top, text="Détails ▾", style="Icon.TButton", command=self.toggle_details)
        self.details_btn.pack(side="right", padx=(12, 0))
        self.status = ttk.Label(top, text="Prêt", style="Muted.TLabel")
        self.status.pack(side="right")

        # Avancement global
        glob = ttk.Frame(self, style="Inner.TFrame")
        glob.pack(fill="x", pady=(10, 0))
        self.global_bar = ttk.Progressbar(glob, maximum=1.0, style="Horizontal.TProgressbar")
        self.global_bar.pack(side="left", fill="x", expand=True)
        self.percent = ttk.Label(glob, text="0 %", style="Muted.TLabel", width=6, anchor="e")
        self.percent.pack(side="left")

        self.details = details = ttk.Frame(self, style="Inner.TFrame")
        self.details_shown = False

        # Frise des étapes
        stepper = ttk.Frame(details, style="Inner.TFrame")
        stepper.pack(fill="x", pady=(12, 4))
        self.stage_widgets = {}
        for i, (key, label) in enumerate(self.stages):
            stepper.columnconfigure(i * 2, weight=1)
            cell = ttk.Frame(stepper, style="Inner.TFrame")
            cell.grid(row=0, column=i * 2, sticky="ew")
            icon = tk.Label(cell, text="○", bg=CARD, fg=PENDING, font=("Segoe UI Symbol", 15))
            icon.pack()
            name = ttk.Label(cell, text=label, style="TLabel", anchor="center")
            name.pack()
            dur = ttk.Label(cell, text="", style="Muted.TLabel", anchor="center")
            dur.pack()
            self.stage_widgets[key] = (icon, name, dur)
            if i < len(self.stages) - 1:
                line = tk.Frame(stepper, height=2, bg=BORDER)
                line.grid(row=0, column=i * 2 + 1, sticky="ew", padx=4, pady=(0, 30))
                stepper.columnconfigure(i * 2 + 1, weight=2)

        tk.Frame(details, height=1, bg=BORDER).pack(fill="x", pady=(8, 12))

        mid = ttk.Frame(details, style="Inner.TFrame")
        mid.pack(fill="x")
        mid.columnconfigure(0, weight=1, uniform="mid")
        mid.columnconfigure(1, weight=1, uniform="mid")

        # KSampler
        ks = ttk.Frame(mid, style="Inner.TFrame")
        ks.grid(row=0, column=0, sticky="nsew", padx=(0, 20))
        head = ttk.Frame(ks, style="Inner.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="KSampler", style="Muted.TLabel").pack(side="left")
        self.sampler_info = ttk.Label(head, text="", style="Muted.TLabel")
        self.sampler_info.pack(side="right")
        line = ttk.Frame(ks, style="Inner.TFrame")
        line.pack(fill="x", pady=(2, 6))
        self.step_label = ttk.Label(line, text="Step — / —", style="TLabel", font=("Segoe UI Semibold", 20))
        self.step_label.pack(side="left")
        self.sigma_label = ttk.Label(line, text="", style="Muted.TLabel", font=("Segoe UI", 10))
        self.sigma_label.pack(side="left", padx=(12, 0), pady=(8, 0))
        self.step_bar = ttk.Progressbar(ks, maximum=1.0, style="Horizontal.TProgressbar")
        self.step_bar.pack(fill="x")
        self.block_label = ttk.Label(ks, text="", style="Muted.TLabel")
        self.block_label.pack(anchor="w", pady=(4, 0))

        # Compteurs
        stats = ttk.Frame(mid, style="Inner.TFrame")
        stats.grid(row=0, column=1, sticky="nsew")
        self.stat_values = {}
        items = [("elapsed", "Écoulé"), ("eta", "Restant (estim.)"), ("last_step", "Dernier step"),
                 ("vram", "VRAM GPU"), ("ram", "RAM du programme"), ("job", "Sortie")]
        for i, (key, label) in enumerate(items):
            r, c = divmod(i, 3)
            stats.columnconfigure(c, weight=1, uniform="stats")
            cell = ttk.Frame(stats, style="Inner.TFrame")
            cell.grid(row=r, column=c, sticky="w", pady=(0, 8))
            ttk.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w")
            value = ttk.Label(cell, text="—", style="TLabel", font=("Segoe UI Semibold", 11))
            value.pack(anchor="w")
            self.stat_values[key] = value

        logbox = ttk.Frame(details, style="Inner.TFrame")
        logbox.pack(fill="x", pady=(4, 0))
        self.log = tk.Text(logbox, height=5, state="disabled", font=("Consolas", 9), wrap="word", relief="flat",
                           bg=SOFT_BG, fg=LOG_FG, padx=10, pady=8, highlightthickness=1,
                           highlightbackground=BORDER)
        scroll = ttk.Scrollbar(logbox, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")

    def toggle_details(self, show=None):
        self.details_shown = (not self.details_shown) if show is None else bool(show)
        if self.details_shown:
            self.details.pack(fill="x")
        else:
            self.details.pack_forget()
        self.details_btn.configure(text="Détails ▴" if self.details_shown else "Détails ▾")

    def _update_summary(self):
        """Résumé de la vue compacte : step en cours et temps restant."""
        if not self.running:
            return
        parts = [f"step {self.step} / {self.steps}"] if self.steps and self.step else []
        eta = self._eta()
        if eta is not None:
            parts.append(f"reste ≈ {fmt_duration(eta)}")
        parts.append(f"écoulé {fmt_duration(time.time() - self.t0)}")
        self.summary.configure(text="  ·  ".join(parts))

    # -------------------------------------------------------------- état
    def reset(self, settings=None):
        self.t0 = None
        self.stage_state = {key: "pending" for key, _ in self.stages}
        self.active_stage = None
        self.steps = settings.steps if settings else None
        self.step = 0
        self.step_t0 = None
        self.step_durations = []
        self.block_fraction = 0.0
        for key, (icon, name, dur) in self.stage_widgets.items():
            icon.configure(text="○", fg=PENDING)
            name.configure(foreground=MUTED)
            dur.configure(text="")
        self.step_label.configure(text=f"Step 0 / {self.steps}" if self.steps else "Step — / —")
        self.sigma_label.configure(text="")
        self.sampler_info.configure(
            text=f"{getattr(settings, 'sampler', 'euler')} · {getattr(settings, 'scheduler', 'beta')} · "
                 f"CFG {settings.guidance_scale:g} · shift {settings.shift:g}" if settings else "")
        self.step_bar["value"] = 0
        self.block_label.configure(text="")
        self.global_bar["value"] = 0
        self.percent.configure(text="0 %")
        self.summary.configure(text="")
        for key in self.stat_values:
            self.stat_values[key].configure(text="—")

    def start(self, settings):
        self.reset(settings)
        self.running = True
        self.t0 = time.time()
        self.status.configure(text="Démarrage…", foreground=MUTED)
        self._tick()

    def finish(self, ok, text):
        """ok : True (terminé), False (erreur) ou None (annulé par l'utilisateur)."""
        self.running = False
        if ok is False:  # erreur : le journal explique pourquoi
            self.toggle_details(True)
        color = SUCCESS if ok else (WARNING if ok is None else DANGER)
        if self.active_stage and ok is not True:
            icon, name, dur = self.stage_widgets[self.active_stage]
            icon.configure(text="⊘" if ok is None else "✕", fg=color)
            name.configure(foreground=color)
            dur.configure(text="annulé" if ok is None else "erreur")
        self.status.configure(text=text, foreground=color)
        if ok:
            self.stat_values["eta"].configure(text="0 s")
        if self.t0:
            self.summary.configure(text=f"{text.lower()} en {fmt_duration(time.time() - self.t0)}")
        self._update_resources()

    def show_cancelling(self):
        self.status.configure(text="Annulation demandée : arrêt au prochain bloc…", foreground=WARNING)

    def set_progress(self, fraction, text):
        self.global_bar["value"] = fraction
        self.percent.configure(text=f"{fraction * 100:.0f} %")
        self.status.configure(text=text, foreground=MUTED)

    def on_event(self, e):
        kind = e["type"]
        if kind == "job":
            self.steps = e["steps"]
            frames = f"{e['frames']} f" if e['frames'] > 1 else "image"
            self.stat_values["job"].configure(text=f"{e['width']}×{e['height']} · {frames}")
            self.step_label.configure(text=f"Step 0 / {self.steps}")
        elif kind == "stage":
            icon, name, dur = self.stage_widgets[e["stage"]]
            self.stage_state[e["stage"]] = e["state"]
            if e["state"] == "active":
                self.active_stage = e["stage"]
                icon.configure(text="●", fg=ACCENT)
                name.configure(foreground=TEXT)
                dur.configure(text="en cours")
            else:
                icon.configure(text="✓", fg=SUCCESS)
                name.configure(foreground=TEXT)
                dur.configure(text=fmt_duration(e["duration"]))
                if self.active_stage == e["stage"]:
                    self.active_stage = None
        elif kind == "step_start":
            self.step, self.steps, self.step_t0 = e["step"], e["steps"], time.time()
            self.step_label.configure(text=f"Step {self.step} / {self.steps}")
            self.sigma_label.configure(text=f"σ = {e['sigma']:.3f}")
            self.status.configure(text=f"Sampling : step {self.step}/{self.steps} en cours", foreground=MUTED)
            self.block_fraction = 0.0
        elif kind == "block":
            self.block_fraction = e["done"] / e["total"] if e["total"] else 0.0
            self.step_bar["value"] = self.block_fraction
            self.block_label.configure(text=f"Bloc {e['done']} / {e['total']} du transformer")
        elif kind == "step_end":
            self.step_durations.append(e["duration"])
            self.stat_values["last_step"].configure(text=fmt_duration(e["duration"]))
            self.step_bar["value"] = 1.0
            if e["step"] == e["steps"]:
                self.sigma_label.configure(text="σ = 0 · terminé")

    # ------------------------------------------------------------ minuterie
    def _eta(self):
        if not self.steps or self.stage_state.get("sample") == "pending":
            return None
        if self.stage_state.get("sample") == "done":
            return None if self.stage_state.get("save") != "done" else 0
        now = time.time()
        # Durée d'un step : le dernier step terminé (le 1er inclut la lecture du disque, il est plus lent),
        # sinon extrapolation du step en cours à partir des blocs déjà calculés.
        current_elapsed = now - self.step_t0 if self.step_t0 else 0.0
        if self.step_durations:
            per_step = self.step_durations[-1]
        elif self.block_fraction > 0.05:
            per_step = current_elapsed / self.block_fraction
        else:
            return None
        current_remaining = max(0.0, per_step - current_elapsed) if self.step_t0 else per_step
        remaining_steps = max(0, self.steps - self.step)
        decode = 0.25 * per_step  # décodage VAE + export, ordre de grandeur
        return current_remaining + remaining_steps * per_step + decode

    def _update_resources(self):
        gpu = gpu_used_gb()
        if gpu:
            self.stat_values["vram"].configure(text=f"{gpu[0]:.1f} / {gpu[1]:.0f} Go")
        ram = process_private_gb()
        if ram is not None:
            self.stat_values["ram"].configure(text=f"{ram:.1f} Go")

    def _tick(self):
        if not self.running:
            return
        self.stat_values["elapsed"].configure(text=fmt_duration(time.time() - self.t0))
        eta = self._eta()
        self.stat_values["eta"].configure(text=("≈ " + fmt_duration(eta)) if eta is not None else "calcul…")
        # L'étape en cours clignote doucement.
        self._blink = not self._blink
        if self.active_stage:
            icon = self.stage_widgets[self.active_stage][0]
            icon.configure(fg=ACCENT if self._blink else ACCENT_DISABLED)
        self._update_resources()
        self._update_summary()
        self.after(500, self._tick)

    def write(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")


PREVIEW_MODES = ["Aucun", "Rapide (approché, flou)", "Net (comme l'image finale, plus lent)"]

T2I_FORMATS = {
    "Carré 1024×1024": (1024, 1024),
    "Carré 1152×1152 (officiel)": (1152, 1152),
    "Portrait 3:4 · 896×1152": (896, 1152),
    "Paysage 4:3 · 1152×896": (1152, 896),
    "Paysage 16:9 · 1344×768": (1344, 768),
    "Portrait 9:16 · 768×1344": (768, 1344),
    "Rapide 512×512": (512, 512),
    "Personnalisé": None,
}

# Recherche automatique des modèles Chroma dans un dossier "models" (ComfyUI ou celui du projet), par préférence.
T2I_SEARCH = {
    # Q8 GGUF en premier : qualité quasi identique au bf16, moitié moins de données à transférer par step.
    "transformer": ["unet/Chroma1-HD-Q8_0.gguf", "diffusion_models/Chroma1-HD.safetensors",
                    "unet/Chroma1-HD-Flash-Q8_0.gguf",
                    "unet/Chroma1-HD-Flash-*.gguf", "unet/Chroma1-HD*.gguf", "diffusion_models/*[Cc]hroma*.safetensors",
                    "unet/*[Cc]hroma*.gguf"],
    "text_encoder": ["text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders/t5xxl*.safetensors",
                     "clip/t5xxl*.safetensors"],
    "vae": ["vae/ae.safetensors", "vae/flux_vae.safetensors", "vae/*flux*.safetensors"],
}


def find_models_dirs(hint):
    """Dossiers de modèles candidats : l'ancêtre du chemin `hint` (ex. checkpoint vidéo) organisé comme ComfyUI
    (nommé "models" ou contenant unet / text_encoders / vae, ex. C:\\ai_models) + le dossier models du projet."""
    dirs = []
    for parent in Path(hint).parents if hint else []:
        if parent.name.lower() == "models" or any((parent / d).is_dir() for d in ("unet", "text_encoders", "vae")):
            dirs.append(parent)
            break
    dirs.append(MODELS_DIR)
    return dirs


def auto_detect_t2i(hint):
    found = {}
    for key, patterns in T2I_SEARCH.items():
        for root in find_models_dirs(hint):
            matches = [m for p in patterns for m in sorted(root.glob(p))]
            if matches:
                found[key] = str(matches[0])
                break
    return found


def fit_image(image, size, resample):
    """Image redimensionnée pour tenir dans `size` (largeur, hauteur) sans déformation."""
    scale = min(size[0] / image.width, size[1] / image.height)
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), resample)


def fullscreen_window(owner, info, on_close, keys=""):
    """Fenêtre plein écran au fond sombre, sur l'écran de la fenêtre d'Emaki ; double-clic, Échap ou clic droit
    la ferment (puis `on_close()`). `info` et `keys` (raccourcis en plus) s'affichent brièvement en bas.
    Renvoie (fenêtre, étiquette qui accueille l'image, taille disponible)."""
    win = tk.Toplevel(owner)
    win.configure(bg=PLAYER_BG)
    top = owner.winfo_toplevel()
    win.geometry(f"+{top.winfo_rootx() + 20}+{top.winfo_rooty() + 20}")
    win.attributes("-fullscreen", True)
    win.update_idletasks()
    size = (win.winfo_width(), win.winfo_height())
    if min(size) < 200:
        size = (win.winfo_screenwidth(), win.winfo_screenheight())
    label = tk.Label(win, bg=PLAYER_BG, cursor="hand2")
    label.pack(fill="both", expand=True)
    hint = tk.Label(win, text=f"{info}  ·  {keys + '  ·  ' if keys else ''}double-clic, Échap ou clic droit pour "
                              "fermer", bg=PLAYER_BG, fg=PLAYER_FG, font=("Segoe UI", 10))
    hint.place(relx=0.5, rely=1.0, y=-14, anchor="s")
    win.after(3000, lambda: hint.winfo_exists() and hint.place_forget())

    def close(_event=None):
        win.destroy()
        on_close()

    for widget in (win, label):
        widget.bind("<Double-Button-1>", close)
        widget.bind("<Button-3>", close)
    win.bind("<Escape>", close)
    win.focus_force()
    return win, label, size


class ImageViewer(ttk.Frame):
    """Aperçu d'image qui s'adapte à la taille disponible ; double-clic : plein écran.
    `full_image` (facultatif) renvoie l'image à montrer en plein écran (pleine résolution, retouches comprises) ;
    par défaut, l'image affichée."""

    def __init__(self, master, placeholder):
        super().__init__(master, style="Inner.TFrame")
        self.image = None
        self.full_image = None
        self._photo = self._full_photo = None
        self._job = None
        self.placeholder = placeholder
        self.screen = ttk.Label(self, style="Player.TLabel", text=placeholder)
        self.screen.pack(fill="both", expand=True)
        self.screen.bind("<Configure>", lambda e: self._schedule())
        self.bind("<Destroy>", lambda e: self._job and self.after_cancel(self._job), add="+")
        self.screen.bind("<Double-Button-1>", lambda e: self.open_fullscreen())

    def open_fullscreen(self):
        image = (self.full_image() if self.full_image else None) or self.image
        if image is None:
            return

        def close():
            self._full_photo = None

        win, label, size = fullscreen_window(self, f"{image.width}×{image.height}", close)
        self._full_photo = ImageTk.PhotoImage(fit_image(image, size, Image.Resampling.LANCZOS))
        label.configure(image=self._full_photo)

    def show(self, image):
        self.image = image
        if self._job:   # rendu en attente (redimensionnement) : remplacé par celui-ci
            self.after_cancel(self._job)
        self._render()

    def image_xy(self, x, y):
        """Point de l'image (en pixels de l'image) sous le point (x, y) de l'aperçu, ou None hors de l'image."""
        if self.image is None or self._photo is None:
            return None
        w, h = self.screen.winfo_width(), self.screen.winfo_height()
        dw, dh = self._photo.width(), self._photo.height()
        left, top = (w - dw) / 2, (h - dh) / 2          # image centrée dans l'aperçu
        if not (left <= x < left + dw and top <= y < top + dh):
            return None
        return (x - left) * self.image.width / dw, (y - top) * self.image.height / dh

    def clear(self):
        """Plus d'image : aperçu vide, comme au lancement."""
        self.image = None
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        self._photo = None
        self.screen.configure(image="", text=self.placeholder)

    def _schedule(self):
        if self.image is None:
            return
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(150, self._render)

    def _render(self):
        self._job = None
        w, h = max(self.screen.winfo_width(), 64), max(self.screen.winfo_height(), 64)
        img = self.image
        if img is None:   # aperçu vidé entre-temps
            return
        scale = min(w / img.width, h / img.height)
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(img)
        self.screen.configure(image=self._photo, text="")


def modal(parent, title):
    """Fenêtre de dialogue aux couleurs du thème ; renvoie (fenêtre, contenu). Échap la ferme."""
    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=BORDER)
    win.transient(parent.winfo_toplevel())
    win.bind("<Escape>", lambda e: win.destroy())
    body = ttk.Frame(win, style="Card.TFrame", padding=18)
    body.pack(fill="both", expand=True, padx=1, pady=1)
    return win, body


def show_modal(win, parent, focus=None):
    """Centre la fenêtre sur l'écran et la rend modale."""
    center_window(win)
    win.grab_set()
    (focus or win).focus_set()


def _sort_key(name):
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c)).casefold()


class BuilderTab(ttk.Frame):
    """Onglet Constructeur de prompt (portage de chroma-prompt-builder.html) : la photo se compose par listes
    de choix, le prompt est construit et analysé en direct (risque anatomique, contraste, remarques), puis
    envoyé vers l'onglet ② Texte → Image. Profils et entrées personnalisées : prompts/builder.json."""

    NO_PROFILE = "— aucun profil —"
    FONT_MIN, FONT_MAX = 8, 20

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.store = pb.BuilderStore()
        self.builder = pb.Builder(self.store.options)
        self._merge_option_profiles()
        self.scene = self.builder.default_state()  # choix courants (clé de liste -> libellé, options -> bool)
        self.current_profile = None
        self.use_negative = tk.BooleanVar(value=bool(self.store.ui.get("negative")))
        self.font_size = int(self.store.ui.get("prompt_font", 11))
        self._status_job = None
        self.paned, left, _button, canvas, right = split_panes(self, "Envoyer vers ② Texte → Image  →",
                                                               self._send_to_t2i)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_right(right)
        self._fill_selects()
        self._refresh_profiles()
        self._show_options_status()
        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, left):
        wizard = ttk.Button(left, text="🪄  Assistant pas à pas…", style="Accent.TButton",
                            command=lambda: PromptWizard(self))
        wizard.pack(fill="x", pady=(0, 10))
        Tooltip(wizard, lambda: "Les choix principaux étape par étape (style, personnage, physique, tenue, action, "
                                "lieu), puis le prompt obtenu ; remplit les listes du constructeur.")
        tabs = ttk.Notebook(left, style="Sub.TNotebook")
        tabs.pack(fill="x")
        pages = []
        for name in pb.TABS:
            outer = ttk.Frame(tabs, style="Card.TFrame", padding=16)
            body = ttk.Frame(outer, style="Inner.TFrame")
            body.pack(fill="both", expand=True)
            body.columnconfigure(0, weight=1)
            tabs.add(outer, text=name)
            pages.append(body)

        self.vars, self.combos = {}, {}
        rows = [0] * len(pages)
        # Préréglages en un clic, en tête de leur sous-onglet : tenue (personnage + équipement) et rendu photo.
        self.preset_vars = {}
        for tab, title, presets, help_text in (
                ("Équipement", "Préréglage de tenue", pb.OUTFIT_PRESETS,
                 "Remplit le personnage et chaque pièce de la tenue ; on peut ensuite tout modifier pièce par "
                 "pièce. Le physique réglé à part est conservé."),
                ("Photographie", "Préréglage de rendu", pb.RENDER_PRESETS,
                 "Règle le type de photo, l'appareil, la lumière, la colorimétrie, le cadrage et la pose ; "
                 "le personnage, la tenue et le physique ne changent pas.")):
            if tab not in pb.TABS or not presets:
                continue
            page = pb.TABS.index(tab)
            body = pages[page]
            ttk.Label(body, text=title, style="CardTitle.TLabel").grid(row=0, column=0, columnspan=4, sticky="w",
                                                                        pady=(0, 6))
            line = ttk.Frame(body, style="Inner.TFrame")
            line.grid(row=1, column=0, columnspan=4, sticky="ew")
            var = self.preset_vars[tab] = tk.StringVar(value=next(iter(presets)))
            ttk.Combobox(line, textvariable=var, values=list(presets), state="readonly").pack(
                side="left", fill="x", expand=True)
            apply_btn = ttk.Button(line, text="Appliquer",
                                   command=lambda v=var, p=presets: self._apply_preset(v.get(), p))
            apply_btn.pack(side="left", padx=(6, 0))
            Tooltip(apply_btn, lambda v=var, p=presets, h=help_text: h + "\n\n" + "\n".join(
                f"{pb.FIELD_LABELS.get(k, dict(pb.BOOLS).get(k, k))} : "
                f"{('oui' if x else 'non') if isinstance(x, bool) else x}" for k, x in p.get(v.get(), {}).items()))
            ttk.Separator(body).grid(row=2, column=0, columnspan=4, sticky="ew", pady=12)
            rows[page] = 3
        for f in pb.FIELDS:
            key, body, r = f["key"], pages[f["tab"]], rows[f["tab"]]
            rows[f["tab"]] += 2
            ttk.Label(body, text=f["label"], style="Muted.TLabel").grid(row=r, column=0, columnspan=4, sticky="w",
                                                                       pady=(0, 3))
            var = tk.StringVar()
            combo = ttk.Combobox(body, textvariable=var, state="readonly")
            combo.grid(row=r + 1, column=0, sticky="ew", pady=(0, 10))
            combo.bind("<<ComboboxSelected>>", lambda e, k=key: self._on_select(k))
            combo.tooltip_detail = lambda k=key: self._entry_detail(k)
            self.vars[key], self.combos[key] = var, combo
            for i, (glyph, tip, command) in enumerate((
                    ("+", "Ajouter une entrée", lambda k=key: self._entry_dialog(k, False)),
                    ("✎", "Modifier l'entrée choisie", lambda k=key: self._entry_dialog(k, True)),
                    ("−", "Retirer l'entrée choisie", lambda k=key: self._remove_entry(k)))):
                button = ttk.Button(body, text=glyph, width=2, style="Icon.TButton", command=command)
                button.grid(row=r + 1, column=1 + i, padx=(6 if i == 0 else 3, 0), pady=(0, 10))
                Tooltip(button, lambda t=tip: t)

        self.bool_vars = {}
        index = pb.TABS.index("Scène")
        scene = pages[index]
        ttk.Label(scene, text="Sécurité anatomique", style="CardTitle.TLabel").grid(
            row=rows[index], column=0, columnspan=4, sticky="w", pady=(8, 6))
        for i, (key, text) in enumerate(pb.BOOLS):
            var = tk.BooleanVar()
            ttk.Checkbutton(scene, text=text, variable=var, command=lambda k=key: self._on_toggle(k)).grid(
                row=rows[index] + 1 + i, column=0, columnspan=4, sticky="w", pady=2)
            self.bool_vars[key] = var

        index = pb.TABS.index("Photographie")
        photo = pages[index]
        ttk.Label(photo, text="Prompt négatif", style="CardTitle.TLabel").grid(
            row=rows[index], column=0, columnspan=4, sticky="w", pady=(8, 6))
        ttk.Checkbutton(photo, text="Ajouter un prompt négatif minimal", variable=self.use_negative,
                        command=self._on_negative).grid(row=rows[index] + 1, column=0, columnspan=4, sticky="w")
        hint = ttk.Label(photo, style="Muted.TLabel", justify="left", wraplength=SIDEBAR_WIDTH - 60, text=(
            "Le modèle est distillé : sans CFG à deux passes, un prompt négatif n'a mathématiquement aucun effet. "
            "On ne retire rien, on remplit : décrire ce qui occupe l'espace plutôt que ce qui doit en être absent. "
            "Envoyé vers ②, il remplace le prompt négatif de l'onglet (utilisé seulement si CFG > 1)."))
        hint.grid(row=rows[index] + 2, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        photo.bind("<Configure>", lambda e: hint.configure(wraplength=max(e.width - 10, 150)), add="+")

    def _build_right(self, right):
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)
        right.rowconfigure(1, weight=3)
        right.rowconfigure(2, weight=1)
        guidance = f"{pb.DATA['guidance']:g}".replace(".", ",")
        self.risk = self._meter(right, f"risque anatomique  ·  CFG {guidance}  ·  8 pas · heun / beta",
                                pb.RISK_TICKS)
        self.risk["frame"].grid(row=0, column=0, sticky="ew", padx=(0, 10), pady=(0, 14))
        self.contrast = self._meter(right, "contraste estimé  ·  somme des poids de la photographie",
                                    pb.CONTRAST_TICKS)
        self.contrast["frame"].grid(row=0, column=1, sticky="ew", padx=(10, 0), pady=(0, 14))

        outer, body = card(right)
        outer.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 14))
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Prompt", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(head, text="Envoyer vers ② Texte → Image  →", style="Accent.TButton",
                   command=self._send_to_t2i).pack(side="right")
        ttk.Button(head, text="A+", width=3, style="Icon.TButton", command=lambda: self._set_font(1)).pack(
            side="right", padx=(0, 12))
        ttk.Button(head, text="A−", width=3, style="Icon.TButton", command=lambda: self._set_font(-1)).pack(
            side="right", padx=(0, 4))
        actions = ttk.Frame(body, style="Inner.TFrame")
        actions.pack(side="bottom", fill="x", pady=(10, 0))
        for text, command, tip in (
                ("Copier", self._copy, "Copie le prompt (et le prompt négatif s'il est activé)"),
                ("Simplifier", self._simplify, "Remplace les configurations les moins fiables pour ce modèle"),
                ("Aplatir", self._flatten, "Ramène lumière, tonalité et colorimétrie à une base neutre"),
                ("Aléatoire", self._randomize, "Tire une scène au hasard (l'équipement choisi est conservé)")):
            button = ttk.Button(actions, text=text, command=command)
            button.pack(side="left", padx=(0, 8))
            Tooltip(button, lambda t=tip: t)
        self.status = ttk.Label(actions, text="", style="Muted.TLabel", justify="left")
        self.status.pack(side="left", fill="x", expand=True, padx=(8, 0))
        actions.bind("<Configure>", lambda e: self.status.configure(wraplength=max(e.width - 480, 200)), add="+")
        self.prompt_text = self._readonly_text(body, self.font_size)
        self.prompt_text.pack(fill="both", expand=True)

        outer, body = card(right, "Remarques")
        outer.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(0, 14))
        self.notes_text = self._readonly_text(body, 10)
        self.notes_text.tag_configure("item", lmargin1=4, lmargin2=22, spacing3=6)
        self.notes_text.pack(fill="both", expand=True)

        outer, body = card(right, "Profils et options")
        outer.grid(row=3, column=0, columnspan=2, sticky="ew")
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x")
        self.profile_var = tk.StringVar(value=self.NO_PROFILE)
        self.profile_combo = ttk.Combobox(line, textvariable=self.profile_var, state="readonly", width=34)
        self.profile_combo.pack(side="left")
        self.profile_combo.bind("<<ComboboxSelected>>", lambda e: self._load_profile(self.profile_var.get()))
        self.dirty = ttk.Label(line, text="", style="Muted.TLabel")
        self.dirty.pack(side="left", padx=10)
        for text, command in (("Supprimer", self._delete_profile), ("Renommer", self._rename_profile),
                              ("Enregistrer sous…", self._save_profile_as), ("Enregistrer", self._save_profile)):
            ttk.Button(line, text=text, command=command).pack(side="right", padx=(8, 0))
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x", pady=(10, 0))
        ttk.Button(line, text="⚙ Listes d'options…", command=lambda: self.app.open_preferences("builder")).pack(
            side="left", padx=(0, 8))
        self.options_status = ttk.Label(line, text="", style="Muted.TLabel")
        self.options_status.pack(side="left", padx=(4, 0))
        Tooltip(self.options_status, lambda: "\n".join(self.builder.report.get("errors", [])))

    def _meter(self, parent, caption, ticks):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=(0, 0, 16, 0))
        bar = tk.Frame(frame, width=5, bg=BORDER)
        bar.pack(side="left", fill="y", padx=(0, 16))
        score = ttk.Label(frame, text="0", style="Score.TLabel", width=3, anchor="center")
        score.pack(side="left", pady=10)
        column = ttk.Frame(frame, style="Inner.TFrame")
        column.pack(side="left", fill="x", expand=True, padx=(12, 0), pady=14)
        head = ttk.Frame(column, style="Inner.TFrame")
        head.pack(fill="x")
        level = ttk.Label(head, text="", style="Level.TLabel")
        level.pack(side="left")
        ttk.Label(head, text="  " + caption, style="Muted.TLabel").pack(side="left")
        canvas = tk.Canvas(column, height=8, bg=CARD, highlightthickness=0)
        canvas.pack(fill="x", pady=(10, 0))
        meter = dict(frame=frame, bar=bar, score=score, level=level, canvas=canvas, ticks=ticks, filled=0,
                     color=BORDER)
        canvas.bind("<Configure>", lambda e: self._draw_ticks(meter))
        return meter

    @staticmethod
    def _draw_ticks(meter):
        canvas, n = meter["canvas"], meter["ticks"]
        canvas.delete("all")
        canvas.configure(bg=CARD)
        width, gap = canvas.winfo_width(), 4
        if width < n * 2:
            return
        step = (width - gap * (n - 1)) / n
        for i in range(n):
            x = i * (step + gap)
            canvas.create_rectangle(x, 0, x + step, 8, width=0,
                                    fill=meter["color"] if i < meter["filled"] else TROUGH)

    def _set_meter(self, meter, score_text, level, color, filled):
        meter.update(color=color, filled=filled)
        meter["bar"].configure(bg=color)
        meter["score"].configure(text=score_text, foreground=color)
        meter["level"].configure(text=level, foreground=color)
        self._draw_ticks(meter)

    @staticmethod
    def _readonly_text(parent, size):
        text = text_area(parent, 6)
        text.configure(font=("Segoe UI", size), state="disabled", cursor="arrow")
        return text

    @staticmethod
    def _write(widget, text, tag=None):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text, tag or ())
        widget.configure(state="disabled")

    # ------------------------------------------------------------- rendu
    def _fill_selects(self):
        for f in pb.FIELDS:
            key = f["key"]
            labels = self.builder.labels(key)
            if self.scene.get(key) not in labels:
                self.scene[key] = labels[0]
            self.combos[key].configure(values=labels)
            self.vars[key].set(self.scene[key])
        for key, var in self.bool_vars.items():
            var.set(bool(self.scene.get(key)))

    def refresh(self):
        pb.prune_overrides(self.scene)  # texte propre à l'image oublié si son choix a changé
        r = self.builder.build(self.scene)
        text = r["prompt"]
        if self.use_negative.get():
            text += "\n\n--- Prompt négatif ---\n" + self.builder.negative(self.scene)
        self._write(self.prompt_text, text)

        color = {"FAIBLE": SUCCESS, "MOYEN": WARNING}.get(r["level"], DANGER)
        self._set_meter(self.risk, str(r["score"]), r["level"], color, min(r["score"], pb.RISK_TICKS))
        color = {"PLAT": ACCENT, "ÉQUILIBRÉ": SUCCESS, "CONTRASTÉ": WARNING}.get(r["contrast_level"], DANGER)
        self._set_meter(self.contrast, f"{r['contrast']:+d}" if r["contrast"] else "0", r["contrast_level"], color,
                        max(0, min(pb.CONTRAST_TICKS, r["contrast"] + 4)))

        notes = list(r["notes"])
        if self.use_negative.get():
            notes.insert(0, "Prompt négatif actif : à CFG 1.0 le sampler ne fait qu'une évaluation par pas, le "
                            "conditionnement négatif n'est jamais calculé. Monter le CFG à 1,5 le réactive, au prix "
                            "du double de temps de calcul.")
        self._write(self.notes_text, "\n".join("•  " + n for n in notes), "item")
        self._mark_dirty()

    def _entry_detail(self, key):
        row = self.builder.lookup(key, self.vars[key].get())
        detail = row[1] or "(n'ajoute rien au prompt)"
        detail += f"\n\nRisque anatomique {row[2]}  ·  contraste {pb.cw(row):+d}"
        note = self.builder.note_for(key, row[0])
        return detail + (f"\nRemarque : {note}" if note else "")

    def _status(self, message, warning=False):
        self.status.configure(text=message, foreground=WARNING if warning else SUCCESS)
        if self._status_job:
            self.after_cancel(self._status_job)
        self._status_job = self.after(8000, lambda: self.status.configure(text=""))

    # ------------------------------------------------------------ actions
    def _on_select(self, key):
        self.scene[key] = self.vars[key].get()
        self.refresh()

    def _on_toggle(self, key):
        self.scene[key] = bool(self.bool_vars[key].get())
        self.refresh()

    def _on_negative(self):
        self.store.ui["negative"] = bool(self.use_negative.get())
        self._save_store()
        self.refresh()

    def _set_font(self, delta):
        self.font_size = max(self.FONT_MIN, min(self.FONT_MAX, self.font_size + delta))
        self.prompt_text.configure(font=("Segoe UI", self.font_size))
        self.store.ui["prompt_font"] = self.font_size
        self._save_store()

    def _apply_changes(self, scene, changes):
        self.scene = scene
        self._fill_selects()
        self.refresh()
        self._status(" · ".join(changes))

    def _simplify(self):
        self._apply_changes(*self.builder.simplify(self.scene))

    def _flatten(self):
        self._apply_changes(*self.builder.flatten(self.scene))

    def _apply_preset(self, name, presets):
        self.scene, missing, extra = self.builder.apply_preset(self.scene, name, presets)
        self._fill_selects()
        self.refresh()
        done = f"Préréglage « {name} » appliqué" + (f" ({', '.join(extra)})" if extra else "")
        if missing:
            self._status(done + " ; entrées absentes des listes laissées de côté : " + " · ".join(missing),
                         warning=True)
        else:
            self._status(done + " : chaque pièce reste modifiable.")

    def _randomize(self):
        self.scene = self.builder.randomize(self.scene)
        self._fill_selects()
        self.refresh()

    def _copy(self):
        self.clipboard_clear()
        self.clipboard_append(self.prompt_text.get("1.0", "end-1c"))
        self._status("Prompt copié.")

    def _send_to_t2i(self):
        """Place le prompt (et le négatif s'il est activé) dans ② ; renvoie True s'il a été placé."""
        prompt = self.builder.build(self.scene)["prompt"]
        negative = self.builder.negative(self.scene) if self.use_negative.get() else None
        if self.app.t2i.receive_prompt(prompt, negative):
            self.app.notebook.select(self.app.t2i)
            self._status("Prompt envoyé vers ② Texte → Image" + (" (avec le négatif)." if negative else "."))
            return True
        self._status("Prompt non envoyé : ② Texte → Image garde son prompt (remplacement refusé).", warning=True)
        return False

    # ------------------------------------------------------------ profils
    def _merge_option_profiles(self):
        for name, profile in self.builder.report.get("profiles", {}).items():
            self.store.profiles.setdefault(name, profile)

    def _save_store(self):
        try:
            self.store.save()
        except OSError as e:
            self._status(f"Enregistrement impossible : {e}", warning=True)

    def _refresh_profiles(self, select=None):
        names = sorted(self.store.profiles, key=_sort_key)
        self.profile_combo.configure(values=[self.NO_PROFILE] + names)
        if select in self.store.profiles:
            self.current_profile = select
        if self.current_profile not in self.store.profiles:
            self.current_profile = None
        self.profile_var.set(self.current_profile or self.NO_PROFILE)
        self._mark_dirty()

    def _is_modified(self):
        profile = self.store.profiles.get(self.current_profile)
        return self.builder.normalize(profile) != self.builder.normalize(self.scene)

    def _mark_dirty(self):
        if not self.current_profile:
            self.dirty.configure(text="aucun profil chargé", foreground=MUTED)
        elif self._is_modified():
            self.dirty.configure(text="modifié", foreground=WARNING)
        else:
            self.dirty.configure(text="à jour", foreground=SUCCESS)

    def _apply_profile_state(self, profile):
        self.scene, unknown = self.builder.state_from(profile)
        self._fill_selects()
        self.refresh()
        if unknown:
            self._status("Valeurs inconnues laissées de côté — " + " · ".join(unknown), warning=True)

    def _load_profile(self, name):
        if name not in self.store.profiles:
            self.current_profile = None
            self._mark_dirty()
            return
        if self.current_profile and self._is_modified() and not messagebox.askyesno(
                "Profil modifié", f"Le profil « {self.current_profile} » a été modifié.\nCharger un autre profil "
                                  "abandonnera ces changements.\n\nContinuer ?"):
            self.profile_var.set(self.current_profile)
            return
        self.current_profile = name
        self.profile_var.set(name)
        self._apply_profile_state(self.store.profiles[name])

    def _ask_name(self, title, prompt, initial=""):
        name = simpledialog.askstring(title, prompt, initialvalue=initial, parent=self)
        return (name or "").strip()

    def _save_profile(self):
        if not self.current_profile:
            self._save_profile_as()
            return
        self.store.profiles[self.current_profile] = copy.deepcopy(self.scene)
        self._save_store()
        self._mark_dirty()
        self._status(f"Profil « {self.current_profile} » enregistré.")

    def _save_profile_as(self):
        name = self._ask_name("Enregistrer sous", "Nom du nouveau profil :", self.current_profile or "")
        if not name:
            return
        if name in self.store.profiles and not messagebox.askyesno(
                "Enregistrer sous", f"Le profil « {name} » existe déjà. Le remplacer ?"):
            return
        self.store.profiles[name] = copy.deepcopy(self.scene)
        self._save_store()
        self._refresh_profiles(name)
        self._status(f"Profil « {name} » enregistré.")

    def _rename_profile(self):
        old = self.current_profile
        if not old:
            self._status("Aucun profil chargé.", warning=True)
            return
        name = self._ask_name("Renommer le profil", "Nouveau nom :", old)
        if not name or name == old:
            return
        if name in self.store.profiles and not messagebox.askyesno(
                "Renommer le profil", f"Le profil « {name} » existe déjà. Le remplacer ?"):
            return
        self.store.profiles[name] = self.store.profiles.pop(old)
        self._save_store()
        self._refresh_profiles(name)
        self._status(f"Profil renommé en « {name} ».")

    def _delete_profile(self):
        name = self.current_profile
        if not name:
            self._status("Aucun profil chargé.", warning=True)
            return
        if not messagebox.askyesno("Supprimer le profil", f"Supprimer définitivement « {name} » ?"):
            return
        del self.store.profiles[name]
        self.current_profile = None
        self._save_store()
        self._refresh_profiles()
        self._status(f"Profil « {name} » supprimé.")

    # ------------------------------------------------ entrées des listes
    def _reapply_options(self):
        self.builder.apply_options(self.store.options)
        self._merge_option_profiles()
        self._fill_selects()
        self._refresh_profiles()
        self._show_options_status()
        self.refresh()

    def _show_options_status(self):
        r = self.builder.report
        bits = [f"{r[k]} {word}" for k, word in (("added", "ajoutée(s)"), ("replaced", "remplacée(s)"),
                                                  ("removed", "masquée(s)")) if r.get(k)]
        if not bits:
            self.options_status.configure(text="Listes d'origine, aucune personnalisation.", foreground=MUTED)
            return
        errors = r.get("errors", [])
        text = "Entrées personnalisées : " + ", ".join(bits)
        if errors:
            text += f" — {len(errors)} avertissement(s) (survoler)"
        self.options_status.configure(text=text, foreground=WARNING if errors else SUCCESS)

    def _entry_dialog(self, key, editing):
        label_name = pb.FIELD_LABELS[key]
        current = self.builder.lookup(key, self.scene.get(key))

        def selection():
            return dict(label=current[0], en=current[1], risk=current[2], contrast=pb.cw(current),
                        note=self.builder.note_for(key, current[0]))

        init = selection() if editing else dict(label="", en="", risk=0, contrast=0, note="")
        win, body = modal(self, ("Modifier l'entrée — " if editing else "Nouvelle entrée — ") + label_name)
        body.columnconfigure(0, weight=1)

        def title(text):
            ttk.Label(body, text=text, style="Muted.TLabel").pack(anchor="w", pady=(0, 3))

        label_var, risk_var, contrast_var, note_var = tk.StringVar(), tk.StringVar(), tk.StringVar(), tk.StringVar()
        title("Libellé affiché dans la liste")
        label_entry = ttk.Entry(body, textvariable=label_var, width=60)
        label_entry.pack(fill="x", pady=(0, 10))
        title("Fragment anglais inséré tel quel dans le prompt")
        en_text = text_area(body, 5)
        en_text.pack(fill="both", expand=True, pady=(0, 10))
        numbers = ttk.Frame(body, style="Inner.TFrame")
        numbers.pack(fill="x", pady=(0, 10))
        ttk.Label(numbers, text="Poids de risque anatomique", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(numbers, from_=0, to=10, textvariable=risk_var, width=8).grid(row=1, column=0, sticky="w")
        ttk.Label(numbers, text="Poids de contraste (−5 à +5)", style="Muted.TLabel").grid(row=0, column=1,
                                                                                         sticky="w", padx=(24, 0))
        ttk.Spinbox(numbers, from_=-5, to=5, textvariable=contrast_var, width=8).grid(row=1, column=1, sticky="w",
                                                                                     padx=(24, 0))
        title("Remarque affichée quand l'entrée est choisie (facultatif)")
        ttk.Entry(body, textvariable=note_var).pack(fill="x", pady=(0, 10))
        if key in ("top", "bottom"):
            ttk.Label(body, text="Écrire {c} dans le fragment anglais pour que la couleur choisie y soit substituée.",
                      style="Muted.TLabel").pack(anchor="w", pady=(0, 10))

        def fill(d):
            label_var.set(d["label"])
            en_text.delete("1.0", "end")
            en_text.insert("1.0", d["en"])
            risk_var.set(d["risk"])
            contrast_var.set(d["contrast"] or 0)
            note_var.set(d["note"] or "")

        def number(var, low, high):
            try:
                return max(low, min(high, int(float(var.get()))))
            except ValueError:
                return 0

        def validate():
            data = dict(label=label_var.get().strip(), en=en_text.get("1.0", "end").strip(),
                        risk=number(risk_var, 0, 10 ** 6), contrast=number(contrast_var, -5, 5),
                        note=note_var.get().strip())
            if not data["label"]:
                messagebox.showwarning("Entrée", "Un libellé est nécessaire.", parent=win)
                return
            if (data["label"] in self.builder.labels(key) and data["label"] != (current[0] if editing else None)
                    and not messagebox.askyesno("Entrée", f"« {data['label']} » existe déjà dans « {label_name} ».\n\n"
                                                          "Remplacer cette entrée ?", parent=win)):
                return
            if editing and data["label"] != current[0]:
                pb.options_remove_entry(self.store.options, key, current[0])
            pb.options_add_entry(self.store.options, key, data["label"], data["en"], data["risk"],
                                 data["contrast"], data["note"])
            self._save_store()
            self.scene[key] = data["label"]
            self._reapply_options()
            self._status(f"Entrée « {data['label']} » enregistrée dans {label_name}.")
            win.destroy()

        fill(init)
        bar = ttk.Frame(body, style="Inner.TFrame")
        bar.pack(fill="x", pady=(6, 0))
        if not editing:
            ttk.Button(bar, text="Reprendre la sélection", command=lambda: fill(selection())).pack(side="left")
        ttk.Button(bar, text="Valider", style="Accent.TButton", command=validate).pack(side="right")
        ttk.Button(bar, text="Annuler", command=win.destroy).pack(side="right", padx=(0, 8))
        show_modal(win, self, label_entry)

    def _remove_entry(self, key):
        label_name, label = pb.FIELD_LABELS[key], self.scene.get(key)
        if len(self.builder.labels(key)) <= 1:
            self._status(f"« {label_name} » ne contient plus qu'une entrée.", warning=True)
            return
        if not messagebox.askyesno("Retirer l'entrée", f"Retirer « {label} » de la liste « {label_name} » ?\n\n"
                                                       "La suppression est enregistrée avec les options et reste "
                                                       "annulable (« Listes d'origine » ou « Modifier le JSON »)."):
            return
        masked = pb.options_remove_entry(self.store.options, key, label)
        self._save_store()
        self._reapply_options()
        self._status(f"« {label} » retiré" + (" (entrée d'origine masquée)." if masked else "."))

    def _edit_json(self):
        win, body = modal(self, "Options — JSON")
        ttk.Label(body, style="Muted.TLabel", justify="left", text=(
            "Structure : options → clé de liste → entries [ {label, en, risk, contrast, note} ] et remove "
            "[ libellés ].\nmode « replace » remplace la liste entière.")).pack(anchor="w", pady=(0, 8))
        editor = text_area(body, 24)
        editor.configure(width=90, font=("Consolas", 10), wrap="none")
        editor.pack(fill="both", expand=True)
        editor.insert("1.0", json.dumps(self.store.options, indent=2, ensure_ascii=False))

        def apply():
            try:
                parsed = json.loads(editor.get("1.0", "end"))
            except ValueError as e:
                messagebox.showerror("JSON invalide", str(e), parent=win)
                return
            if not isinstance(parsed, dict):
                messagebox.showerror("JSON invalide", "Un objet JSON { … } est attendu.", parent=win)
                return
            self.store.options = parsed
            self._save_store()
            self._reapply_options()
            errors = self.builder.report["errors"]
            self._status(f"Options appliquées avec {len(errors)} avertissement(s) : {errors[0]}" if errors
                         else "Options appliquées.", warning=bool(errors))
            win.destroy()

        bar = ttk.Frame(body, style="Inner.TFrame")
        bar.pack(fill="x", pady=(12, 0))
        ttk.Button(bar, text="Appliquer", style="Accent.TButton", command=apply).pack(side="right")
        ttk.Button(bar, text="Annuler", command=win.destroy).pack(side="right", padx=(0, 8))
        show_modal(win, self, editor)

    def _reset_options(self):
        if not messagebox.askyesno("Listes d'origine", "Rétablir toutes les listes d'origine ?\n\nLes entrées "
                                                       "ajoutées et les masquages seront perdus."):
            return
        self.store.options = {}
        self._save_store()
        self._reapply_options()
        self._status("Listes d'origine rétablies.")

    def _export(self):
        path = filedialog.asksaveasfilename(title="Exporter profils et options", defaultextension=".json",
                                            initialfile="prompt-builder-sauvegarde.json",
                                            filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.store.export(path)
        except OSError as e:
            self._status(f"Export impossible : {e}", warning=True)
            return
        self._status(f"Exporté : {Path(path).name}")

    def _import(self):
        path = filedialog.askopenfilename(title="Importer profils et options", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            count = self.store.import_file(path)
        except (OSError, ValueError) as e:
            self._status(f"Fichier illisible : {e}", warning=True)
            return
        self._reapply_options()
        self._status(f"{count} profil(s) importé(s).")

    # --------------------------------------------------------- persistance
    def get_state(self):
        return {"scene": copy.deepcopy(self.scene), "profile": self.current_profile}

    def set_state(self, state):
        if state.get("scene"):
            self.scene, _unknown = self.builder.state_from(state["scene"])
        if state.get("profile") in self.store.profiles:
            self.current_profile = state["profile"]
        self._fill_selects()
        self._refresh_profiles()
        self.refresh()

    def close(self):
        if self._status_job:
            self.after_cancel(self._status_job)


class PromptWizard:
    """Assistant pas à pas du constructeur : les choix principaux (style, personnage, physique, tenue, action, lieu)
    sur une copie de la scène, préréglages en point de départ, prompt relu au récapitulatif. Rien n'est appliqué
    avant « Appliquer » ; ce que l'assistant ne demande pas (équipement, détails du physique, réglages photo fins)
    garde les valeurs du constructeur. « … » : texte propre à cette image (pb.OVERRIDES), sans toucher aux listes
    ni aux préréglages ; gardé avec la scène, signalé « texte modifié », « ↺ » revient au texte initial."""

    KEEP = "— garder les réglages actuels —"
    STEPS = (
        ("Style de l'image", "Photo réaliste, anime ou 3D d'animation : un préréglage de rendu règle d'un coup le type "
         "d'image, l'appareil, la lumière, la colorimétrie et le cadrage. Le type d'image se change aussi seul.",
         "render", ("photo_type",)),
        ("Personnage", "Partez d'un préréglage de personnage / tenue (guerrier, militaire, douche…) ou décrivez-le "
         "directement. Chaque choix reste modifiable ensuite.", "outfit",
         ("age", "ethnicity", "morpho", "hair", "beard")),
        ("Physique (facultatif)", "Silhouette réglée à part. Pour que ces réglages décrivent le corps sans contredire "
         "la morphologie, choisir « Homme (physique réglé à part) » en morphologie.", None,
         ("height", "frame", "muscle", "fat", "belly", "body_hair")),
        ("Tenue", "Haut, bas et couleurs. Armes, casque et autres pièces d'équipement : sous-onglet « Équipement » "
         "du constructeur.", None, ("top", "top_color", "bottom", "bottom_color", "feet")),
        ("Action et pose", "Ce que fait le personnage, ses mains, son orientation face à l'objectif et son état.",
         None, ("pose", "hands", "orientation", "state")),
        ("Lieu et cadrage", "Où se passe la scène, ce que le cadre montre et la lumière.", None,
         ("location", "framing", "light", "secondary")),
        ("Récapitulatif", "Vérifiez les choix et le prompt obtenu, puis appliquez-les au constructeur (ou envoyez "
         "directement le prompt vers ② Texte → Image).", "summary", ()),
    )

    def __init__(self, tab, send=False):
        self.tab, self.builder, self.send_default = tab, tab.builder, send
        self.state = copy.deepcopy(tab.scene)  # textes propres compris : rien ne change avant « Appliquer »
        self.chosen = {}  # préréglage choisi par étape (affiché à nouveau en revenant sur l'étape)
        self.step = 0
        self.win, body = modal(tab, "Assistant de description")
        body.columnconfigure(0, weight=1)
        self.title = ttk.Label(body, text="", style="CardTitle.TLabel")
        self.title.pack(anchor="w")
        self.help = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=620)
        self.help.pack(anchor="w", fill="x", pady=(4, 12))
        self.page = ttk.Frame(body, style="Inner.TFrame")
        self.page.pack(fill="both", expand=True)
        self.page.columnconfigure(1, weight=1)
        self.status = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=620)
        self.status.pack(anchor="w", fill="x", pady=(12, 8))
        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(fill="x")
        self.prev_btn = ttk.Button(buttons, text="← Précédent", command=lambda: self.go(-1))
        self.prev_btn.pack(side="left")
        ttk.Button(buttons, text="Annuler", command=self.win.destroy).pack(side="left", padx=8)
        self.next_btn = ttk.Button(buttons, text="Suivant →", style="Accent.TButton", command=lambda: self.go(1))
        self.generate_btn = ttk.Button(buttons, text="Envoyer et générer l'image  ▶", style="Accent.TButton",
                                       command=lambda: self.apply(True, generate=True))
        Tooltip(self.generate_btn, lambda: "Place le prompt dans ② Texte → Image et lance la génération avec les "
                                           "réglages de ② (modèle, taille, steps).")
        self.send_btn = ttk.Button(buttons, text="Envoyer dans le prompt de ②", command=lambda: self.apply(True))
        self.apply_btn = ttk.Button(buttons, text="Appliquer au constructeur", command=lambda: self.apply(False))
        self.render()
        show_modal(self.win, tab)

    # ------------------------------------------------------------ pages
    def keys(self, step):
        return [k for k in self.STEPS[step][3] if k in self.builder.tables]

    def render(self):
        for widget in self.page.winfo_children():
            widget.destroy()
        title, help_text, special, _ = self.STEPS[self.step]
        self.title.configure(text=f"Étape {self.step + 1} / {len(self.STEPS)} — {title}")
        self.help.configure(text=help_text)
        row = 0
        if special in ("render", "outfit"):
            presets = pb.RENDER_PRESETS if special == "render" else pb.OUTFIT_PRESETS
            label = "Préréglage de rendu" if special == "render" else "Partir d'un préréglage de personnage / tenue"
            ttk.Label(self.page, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w", pady=4)
            var = tk.StringVar(value=self.chosen.get(special, self.KEEP))
            combo = ttk.Combobox(self.page, textvariable=var, values=[self.KEEP] + list(presets), state="readonly",
                                 width=52)
            combo.grid(row=row, column=1, sticky="ew", pady=4, padx=(12, 0))
            combo.bind("<<ComboboxSelected>>", lambda e, v=var, s=special, p=presets: self.pick_preset(s, v.get(), p))
            ttk.Separator(self.page).grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=10)
            row += 2
        modified = pb.active_overrides(self.state)
        for key in self.keys(self.step):
            name = pb.FIELD_LABELS.get(key, key)
            label = ttk.Label(self.page, text=name + ("\ntexte modifié" if key in modified else ""),
                              style="Muted.TLabel", justify="left")
            label.grid(row=row, column=0, sticky="w", pady=4)
            if key in modified:
                label.configure(foreground=ACCENT)
            var = tk.StringVar(value=self.state.get(key, ""))
            combo = ttk.Combobox(self.page, textvariable=var, values=self.builder.labels(key), state="readonly",
                                 width=52)
            combo.grid(row=row, column=1, sticky="ew", pady=4, padx=(12, 0))
            combo.bind("<<ComboboxSelected>>", lambda e, k=key, v=var: self.set(k, v.get()))
            combo.tooltip_detail = lambda k=key: self.text_for(k) or "(n'ajoute rien)"
            edit = ttk.Button(self.page, text="…", width=3, command=lambda k=key: self.edit_entry(k))
            edit.grid(row=row, column=2, padx=(6, 0), pady=4)
            Tooltip(edit, lambda k=key: "Changer le texte anglais de ce choix pour cette image seulement (les listes "
                                        "et les préréglages ne changent pas) :\n« " + (self.text_for(k) or "(rien)")
                                        + " »")
            reset = ttk.Button(self.page, text="↺", width=3, command=lambda k=key: self.reset(k),
                               state="normal" if key in modified else "disabled")
            reset.grid(row=row, column=3, padx=(4, 0), pady=4)
            Tooltip(reset, lambda k=key: "Revenir au texte initial :\n« " + (self.original(k) or "(rien)") + " »")
            row += 1
        if special == "summary":
            self.render_summary(row)
        last = self.step == len(self.STEPS) - 1
        self.prev_btn.configure(state="normal" if self.step else "disabled")
        for button in (self.next_btn, self.generate_btn, self.send_btn, self.apply_btn):
            button.pack_forget()
        if last:
            self.generate_btn.pack(side="right")
            self.send_btn.pack(side="right", padx=(0, 8))
            self.apply_btn.pack(side="right", padx=(0, 8))
        else:
            self.next_btn.pack(side="right")
        self.update_status()

    def render_summary(self, row):
        lines, modified = [], pb.active_overrides(self.state)
        for step in range(len(self.STEPS) - 1):
            for key in self.keys(step):
                lines.append(f"{pb.FIELD_LABELS.get(key, key)} : {self.state.get(key)}"
                             + ("   (texte modifié pour cette image)" if key in modified else ""))
        ttk.Label(self.page, text="\n".join(lines), style="Muted.TLabel", justify="left").grid(
            row=row, column=0, columnspan=4, sticky="w")
        if modified:
            ttk.Button(self.page, text=f"↺  Rétablir les textes initiaux ({len(modified)})",
                       command=self.reset_all).grid(row=row + 1, column=0, columnspan=4, sticky="w", pady=(8, 0))
        ttk.Label(self.page, text="Prompt obtenu", style="Muted.TLabel").grid(row=row + 2, column=0, sticky="w",
                                                                             pady=(12, 3))
        text = text_area(self.page, 9)
        text.configure(width=80)
        text.grid(row=row + 3, column=0, columnspan=4, sticky="nsew")
        text.insert("1.0", self.builder.build(self.state)["prompt"])
        text.configure(state="disabled")

    def update_status(self):
        r = self.builder.build(self.state)
        notes = len(r["notes"])
        self.status.configure(text=f"Risque anatomique : {r['level'].lower()} ({r['score']}) · {notes} remarque"
                                   f"{'s' if notes > 1 else ''} (à lire dans le constructeur après application)")

    # ------------------------------------------------------------ actions
    def set(self, key, value):
        had = key in pb.active_overrides(self.state)
        self.state[key] = value
        pb.prune_overrides(self.state)  # autre choix : il repart de son propre texte
        if had:
            self.render()
        self.update_status()

    def original(self, key):
        """Texte initial du choix (listes du constructeur)."""
        return self.builder.lookup(key, self.state.get(key))[1]

    def text_for(self, key):
        """Texte que le choix met dans le prompt de cette image."""
        return pb.active_overrides(self.state).get(key, self.original(key))

    def reset(self, key):
        self.state.get(pb.OVERRIDES, {}).pop(key, None)
        pb.prune_overrides(self.state)
        self.render()

    def reset_all(self):
        self.state.pop(pb.OVERRIDES, None)
        self.render()

    def pick_preset(self, special, name, presets):
        if name == self.KEEP:
            return
        self.state, missing, extra = self.builder.apply_preset(self.state, name, presets)
        pb.prune_overrides(self.state)  # choix changés par le préréglage : leurs textes propres sont oubliés
        self.chosen[special] = name
        self.render()
        done = f"Préréglage « {name} » appliqué" + (f" ({', '.join(extra)})" if extra else "")
        if missing:
            done += " ; absents des listes : " + " · ".join(missing)
        self.status.configure(text=done)

    def edit_entry(self, key):
        """Texte anglais du choix courant pour cette image seulement : les listes et les préréglages ne changent
        pas. Un texte vide ou identique à l'initial retire la modification."""
        label, original = self.state.get(key), self.original(key)
        win, body = modal(self.win, "Texte pour cette image — " + pb.FIELD_LABELS.get(key, key))
        ttk.Label(body, text=f"Choix : {label}", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Label(body, text="Texte initial (listes du constructeur, inchangé)", style="Muted.TLabel").pack(
            anchor="w", pady=(0, 3))
        initial = text_area(body, 3)
        initial.configure(width=80)
        initial.insert("1.0", original)
        initial.configure(state="disabled")
        initial.pack(fill="x", pady=(0, 10))
        ttk.Label(body, text="Texte utilisé dans le prompt de cette image", style="Muted.TLabel").pack(
            anchor="w", pady=(0, 3))
        edit = text_area(body, 5)
        edit.configure(width=80)
        edit.insert("1.0", self.text_for(key))
        edit.pack(fill="both", expand=True, pady=(0, 6))
        ttk.Label(body, style="Muted.TLabel", justify="left", wraplength=620, text=(
            "Pour cette image seulement : gardé avec la scène (en rouvrant l'assistant, le choix est signalé "
            "« texte modifié » et ↺ revient au texte initial). Choisir une autre entrée dans la liste repart de son "
            "propre texte.")).pack(anchor="w", pady=(0, 10))

        def restore():
            edit.delete("1.0", "end")
            edit.insert("1.0", original)

        def ok():
            text = edit.get("1.0", "end").strip()
            overrides = self.state.setdefault(pb.OVERRIDES, {})
            if text and text != original:
                overrides[key] = {"label": label, "text": text}
            else:
                overrides.pop(key, None)
            pb.prune_overrides(self.state)
            win.destroy()
            self.render()

        bar = ttk.Frame(body, style="Inner.TFrame")
        bar.pack(fill="x")
        ttk.Button(bar, text="Reprendre le texte initial", command=restore).pack(side="left")
        ttk.Button(bar, text="Valider", style="Accent.TButton", command=ok).pack(side="right")
        ttk.Button(bar, text="Annuler", command=win.destroy).pack(side="right", padx=(0, 8))
        win.bind("<Destroy>", lambda e: self.win.grab_set() if e.widget is win and self.win.winfo_exists() else None,
                 add="+")
        show_modal(win, self.win, edit)
        win._ok = ok  # pour les tests (fenêtre masquée)
        return win

    def go(self, delta):
        self.step = max(0, min(len(self.STEPS) - 1, self.step + delta))
        self.render()

    def apply(self, send, generate=False):
        tab = self.tab
        tab.scene = copy.deepcopy(self.state)
        tab._fill_selects()
        tab.refresh()
        self.win.destroy()
        tab._status("Assistant : scène appliquée, chaque choix reste modifiable.")
        if not send:
            tab.app.notebook.select(tab)
        elif tab._send_to_t2i() and generate:  # prompt placé (pas de refus au remplacement) : génération
            t2i = tab.app.t2i
            if t2i.worker and t2i.worker.is_alive():  # le bouton Générer de ② annulerait le rendu en cours
                messagebox.showinfo("Génération en cours", "Le prompt est placé dans ② Texte → Image ; une "
                                                           "génération est déjà en cours : relancez quand elle est "
                                                           "terminée.")
            else:
                t2i._generate()


def read_seed(path):
    """Seed enregistré dans les métadonnées d'une image Emaki (PNG), ou None."""
    try:
        with Image.open(path) as im:
            value = im.info.get("seed")
        return int(str(value).strip()) if value not in (None, "") else None
    except Exception:
        return None


class PromptAnalysisDialog(tk.Toplevel):
    """Comment l'encodeur lit le prompt : tokens dans l'ordre de lecture, éléments, avertissements.
    `before_generate` : boutons « Générer » / « Modifier le prompt » ; result = True pour générer."""

    def __init__(self, parent, analysis, encoder="T5 (Chroma)", before_generate=False, ask_var=None):
        super().__init__(parent)
        self.title("Lecture du prompt")
        self.configure(bg=CARD)
        self.transient(parent.winfo_toplevel())
        self.result = False
        a = analysis
        body = ttk.Frame(self, padding=18, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        ttk.Label(body, text=f"Comment l'encodeur {encoder} lit ce prompt", style="CardTitle.TLabel").pack(anchor="w")
        read = ("lu par morceaux de 75 tokens" if a["chunk"] else
                "lu d'un bloc, dans cet ordre : chaque mot est compris en fonction de tout le reste")
        ttk.Label(body, style="Muted.TLabel", justify="left", wraplength=820,
                  text=f"{a['total']} tokens · {len(a['words'])} mots · {len(a['segments'])} éléments — {read}."
                  ).pack(anchor="w", pady=(4, 10))
        colors = {"danger": DANGER, "warning": WARNING, "info": MUTED, "ok": SUCCESS}
        icons = {"danger": "✗", "warning": "⚠", "info": "ℹ", "ok": "✓"}
        for level, message in a["warnings"]:
            line = ttk.Frame(body, style="Inner.TFrame")
            line.pack(fill="x", pady=2)
            ttk.Label(line, text=icons[level], foreground=colors[level], style="Inner.TLabel", width=2).pack(
                side="left", anchor="n")
            ttk.Label(line, text=message, style="Inner.TLabel", justify="left", wraplength=780).pack(
                side="left", anchor="w")

        ttk.Label(body, text="Tokens, dans l'ordre de lecture (survolez pour le détail)", style="Muted.TLabel"
                  ).pack(anchor="w", pady=(14, 4))
        prompt = a.get("prompt", "")
        view = tk.Text(body, height=min(12, max(3, len(prompt) // 105 + 2)), width=96, wrap="word",
                       font=prompt_font(), relief="flat", bg=SOFT_BG, fg=TEXT, padx=10, pady=8,
                       highlightthickness=1, highlightbackground=BORDER, cursor="arrow")
        view.pack(fill="x")
        view.insert("1.0", prompt)
        # tokens voisins sur deux fonds différents : un mot découpé en plusieurs tokens se voit
        view.tag_configure("even", background=blend(SOFT_BG, ACCENT, 0.30))
        view.tag_configure("odd", background=blend(SOFT_BG, WARNING, 0.28))
        view.tag_configure("unknown", background=DANGER, foreground="white")
        view.tag_configure("beyond", foreground=DISABLED_FG)
        self.detail = ttk.Label(body, text=" ", style="Muted.TLabel")
        self.detail.pack(anchor="w", pady=(4, 0))
        for tok in a["tokens"]:
            if tok["end"] <= tok["start"]:
                continue
            start, end = f"1.0 + {tok['start']} chars", f"1.0 + {tok['end']} chars"
            tag = f"t{tok['index']}"
            view.tag_add(tag, start, end)
            view.tag_add("unknown" if tok["unknown"] else ("even" if tok["index"] % 2 == 0 else "odd"), start, end)
            if tok["beyond"]:
                view.tag_add("beyond", start, end)
            info = (f"token {tok['index'] + 1} : « {tok['piece']} »" + (" — caractère inconnu, ignoré"
                                                                         if tok["unknown"] else "")
                    + (" — au-delà de 512" if tok["beyond"] else ""))
            view.tag_bind(tag, "<Enter>", lambda e, t=info: self.detail.configure(text=t))
        view.tag_raise("unknown")
        view.configure(state="disabled")

        ttk.Label(body, text="Éléments, dans l'ordre (le début et les éléments clairs pèsent le plus)",
                  style="Muted.TLabel").pack(anchor="w", pady=(12, 4))
        box = ttk.Frame(body, style="Inner.TFrame")
        box.pack(fill="x")
        items = tk.Text(box, height=min(10, max(2, len(a["segments"]))), width=96, wrap="word", relief="flat",
                        bg=SOFT_BG, fg=TEXT, padx=10, pady=6, highlightthickness=1, highlightbackground=BORDER,
                        font=("Segoe UI", 10))
        items.pack(side="left", fill="x", expand=True)
        if len(a["segments"]) > 10:
            bar = ttk.Scrollbar(box, orient="vertical", command=items.yview)
            items.configure(yscrollcommand=bar.set)
            bar.pack(side="left", fill="y")
        for i, seg in enumerate(a["segments"]):
            toks = seg["tokens"]
            where = f"tokens {toks[0] + 1}–{toks[-1] + 1}" if toks else "—"
            items.insert("end", f"{i + 1}. {seg['text']}   ({len(toks)} tokens, {where})\n")
        items.configure(state="disabled")
        neg = a["negative_tokens"]
        if neg:
            bad = sorted({t["piece"] for t in neg if t["unknown"]})
            ttk.Label(body, style="Muted.TLabel", text=f"Prompt négatif : {len(neg) + 1} tokens"
                      + (" — caractères inconnus ignorés" if bad else "")).pack(anchor="w", pady=(10, 0))

        bottom = ttk.Frame(body, style="Inner.TFrame")
        bottom.pack(fill="x", pady=(16, 0))
        if ask_var is not None:
            ttk.Checkbutton(bottom, text="Afficher avant chaque génération", variable=ask_var).pack(side="left")
        if before_generate:
            go = ttk.Button(bottom, text="Générer", style="Accent.TButton", command=self._go)
            go.pack(side="right")
            ttk.Button(bottom, text="Modifier le prompt", command=self.destroy).pack(side="right", padx=(0, 8))
            self.bind("<Return>", lambda e: self._go())
            go.focus_set()
        else:
            ttk.Button(bottom, text="Fermer", style="Accent.TButton", command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        center_window(self)
        self.grab_set()
        self.wait_window()

    def _go(self):
        self.result = True
        self.destroy()


class InfluenceWindow(tk.Toplevel):
    """Carte d'influence des mots d'une image générée : part de l'attention portée à chaque mot ou élément du
    prompt, et zones de l'image concernées."""

    SIZE = 680

    def __init__(self, parent, image, image_path, analysis, maps):
        super().__init__(parent)
        self.title(f"Influence des mots — {Path(image_path).name}")
        self.configure(bg=CARD)
        self.image, self.image_path, self.analysis, self.maps = image, image_path, analysis, maps
        self.display = image.copy()
        self.display.thumbnail((self.SIZE, self.SIZE), Image.Resampling.LANCZOS)
        body = ttk.Frame(self, padding=16, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body, style="Inner.TFrame")
        left.pack(side="left", fill="y")
        self.picture = ttk.Label(left, style="Inner.TLabel")
        self.picture.pack()
        self.caption = ttk.Label(left, text="", style="Muted.TLabel", wraplength=self.SIZE, justify="left")
        self.caption.pack(anchor="w", pady=(8, 0))
        right = ttk.Frame(body, style="Inner.TFrame", padding=(16, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Influence sur l'image", style="CardTitle.TLabel").pack(anchor="w")
        modes = ttk.Frame(right, style="Inner.TFrame")
        modes.pack(fill="x", pady=(6, 6))
        self.mode = tk.StringVar(value="segments")
        self.sort_var = tk.BooleanVar(value=False)
        for value, label in (("segments", "Par élément"), ("words", "Par mot")):
            ttk.Radiobutton(modes, text=label, value=value, variable=self.mode, command=self._fill).pack(
                side="left", padx=(0, 12))
        ttk.Checkbutton(modes, text="Trier par influence", variable=self.sort_var, command=self._fill).pack(
            side="left")
        table = ttk.Frame(right, style="Inner.TFrame")
        table.pack(fill="both", expand=True)
        style = ttk.Style(self)
        style.configure("Influence.Treeview", background=SOFT_BG, fieldbackground=SOFT_BG, foreground=TEXT,
                        rowheight=26, borderwidth=0, font=("Segoe UI", 10))
        style.map("Influence.Treeview", background=[("selected", ACCENT_SOFT)], foreground=[("selected", TEXT)])
        style.configure("Influence.Treeview.Heading", background=CARD, foreground=MUTED, relief="flat",
                        font=("Segoe UI Semibold", 10))
        self.tree = ttk.Treeview(table, columns=("n", "text", "share", "bar"), show="headings", selectmode="browse",
                                 height=18, style="Influence.Treeview")
        for col, title, width, anchor in (("n", "#", 40, "e"), ("text", "Élément", 300, "w"),
                                          ("share", "Part", 64, "e"), ("bar", "", 150, "w")):
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor=anchor, stretch=col == "text")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="left", fill="y")
        self.tree.tag_configure("weak", foreground=MUTED)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show())
        ttk.Label(right, style="Muted.TLabel", wraplength=470, justify="left",
                  text="Part : attention que les zones de l'image ont portée à chaque mot quand elles consultaient "
                       "le texte (moyenne des steps et des blocs du modèle). En gris : moins d'un tiers de la part "
                       "moyenne, le mot a peu guidé l'image. C'est une indication, pas une preuve : un mot peu "
                       "regardé peut quand même agir sur le style.").pack(anchor="w", pady=(8, 0))
        line = ttk.Frame(right, style="Inner.TFrame")
        line.pack(fill="x", pady=(10, 0))
        self.save_btn = ttk.Button(line, text="💾 Enregistrer cette carte", command=self._save, state="disabled")
        self.save_btn.pack(side="left")
        ttk.Button(line, text="Fermer", command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda e: self.destroy())
        self.groups = self.group_maps = None
        self._fill()
        center_window(self)

    def _fill(self):
        groups = self.analysis[self.mode.get()]
        n = self.maps.shape[0]
        keep = [i for i, g in enumerate(groups) if any(t < n for t in g["tokens"])]
        self.groups = [groups[i] for i in keep]
        self.group_maps = prompt_analysis.group_maps(self.maps, self.groups)
        share = prompt_analysis.shares(self.group_maps)
        self.share = share
        self.tree.heading("text", text="Élément" if self.mode.get() == "segments" else "Mot")
        self.tree.delete(*self.tree.get_children())
        self.tree.insert("", "end", iid="all", values=("", "Image seule", "", ""))
        order = sorted(range(len(self.groups)), key=lambda i: -share[i]) if self.sort_var.get() else \
            range(len(self.groups))
        top = max(share) if len(share) else 1
        mean = (100 / len(share)) if len(share) else 0
        for i in order:
            bar = "█" * max(1, round(share[i] / top * 14)) if top else ""
            weak = share[i] < mean / 3
            self.tree.insert("", "end", iid=str(i), values=(i + 1, self.groups[i]["text"], f"{share[i]:.1f} %", bar),
                             tags=("weak",) if weak else ())
        self.tree.selection_set("all")
        self._show()

    def _current(self):
        sel = self.tree.selection()
        return None if not sel or sel[0] == "all" else int(sel[0])

    def _render(self, i, image):
        return image if i is None else prompt_analysis.overlay(image, self.group_maps[i])

    def _show(self):
        i = self._current()
        shown = self._render(i, self.display)
        self.photo = ImageTk.PhotoImage(shown)
        self.picture.configure(image=self.photo)
        self.save_btn.configure(state="disabled" if i is None else "normal")
        if i is None:
            self.caption.configure(text="Choisissez un élément ou un mot : les zones de l'image qui l'ont le plus "
                                        "consulté s'allument.")
        else:
            self.caption.configure(text=f"« {self.groups[i]['text']} » : {self.share[i]:.1f} % de l'attention "
                                        "portée au prompt. Clair = zone qui a beaucoup regardé ce texte.")

    def _save(self):
        i = self._current()
        if i is None:
            return
        name = re.sub(r"[^\w-]+", "_", self.groups[i]["text"])[:40].strip("_") or "element"
        out = Path(self.image_path).with_name(f"{Path(self.image_path).stem}_influence_{name}.png")
        try:
            self._render(i, self.image).save(out)
        except OSError as e:
            messagebox.showerror("Influence des mots", f"Enregistrement impossible :\n{e}", parent=self)
            return
        self.caption.configure(text=f"Carte enregistrée : {out.name}")


CORRECT_TIPS = {
    "chroma": "Le modèle d'Ollama (celui de l'onglet ✍ Prompt IA, avec sa case Réflexion) réécrit ce prompt pour Chroma "
              "sans en changer le sens : phrases au lieu de mots-clés, anglais, médium en premier, indices de réalisme, "
              "poids (mot:1.2) et « masterpiece » retirés. Original et correction côte à côte avant de remplacer "
              "(Ctrl+Z dans le champ pour revenir). Négatif proposé si le vôtre est vide. Consigne modifiable : "
              "correction.json (📁 Consignes… de l'onglet ✍). Grisé pendant une génération.",
    "i2v": "Le modèle d'Ollama (celui de l'onglet ✍ Prompt IA, avec sa case Réflexion) réécrit ce prompt pour Wan 2.2 "
           "sans en changer le sens : le mouvement plutôt que l'image (déjà donnée), action dans l'ordre, vitesse et "
           "direction, une caméra claire, anglais, longueur adaptée à la durée du clip. L'image de départ lui est "
           "envoyée (modèle avec vision) : un prompt qui la contredit est signalé (⚠), pas réécrit. Original et "
           "correction côte à côte avant de remplacer (Ctrl+Z pour revenir). Négatif proposé si le vôtre est vide. "
           "Consigne modifiable : correction_wan.json (📁 Consignes… de l'onglet ✍). Grisé pendant une génération.",
    "s2v": "Le modèle d'Ollama (celui de l'onglet ✍ Prompt IA, avec sa case Réflexion) réécrit ce prompt pour Wan 2.2 "
           "S2V sans en changer le sens : expression, gestes de la tête, du corps et des mains qui vont avec le chant "
           "ou la parole (les lèvres viennent du son), mouvements qui peuvent durer sur chaque segment de 5 s, "
           "caméra, anglais. L'image de départ lui est envoyée (modèle avec vision). Original et correction côte à "
           "côte avant de remplacer (Ctrl+Z pour revenir). Négatif proposé si le vôtre est vide. Consigne "
           "modifiable : correction_wan.json (📁 Consignes… de l'onglet ✍). Grisé pendant une génération.",
}


def release_gpu_models() -> list:
    """Libère ce qu'Emaki garde en mémoire entre deux générations (Chroma, SDXL, face swap, détourage ; Wan ne garde
    rien) avant d'appeler Ollama : avec 8 Go de VRAM, ils ne tiennent pas avec le modèle de langage. Rechargés à la
    prochaine utilisation. Renvoie les noms libérés ; jamais bloquant."""
    freed = []
    try:
        import chroma_t2i
        if chroma_t2i._cache:
            freed.append("Chroma")
        chroma_t2i.release_cache()
    except Exception as e:
        print(f"Libération de Chroma impossible : {e}")
    for name, module, cache, release in (("SDXL", sdxl_i2i, "_cache", "release"),
                                         ("face swap", face_swap_engine, "_models", "release"),
                                         ("détourage", detourage, "_session_cache", "release")):
        try:
            if getattr(module, cache, None):
                freed.append(name)
            getattr(module, release)()
        except Exception as e:
            print(f"Libération de {name} impossible : {e}")
    try:
        free_memory()
    except Exception:
        pass
    return freed


def release_ollama(log=None) -> list:
    """Décharge les modèles d'Ollama avant une génération (Chroma, Wan) : un modèle gardé chargé ou ouvert dans
    Ollama Desktop occupe presque toute la VRAM. À appeler dans le fil de travail ; jamais bloquant ni levant."""
    try:
        return prompt_ia.unload_all(log)
    except Exception:
        return []


class CorrectionMixin:
    """Bouton « ✨ Corriger pour Chroma / Wan… » sous le prompt d'un onglet (② et ④ : Chroma, ⑤ : Wan image →
    vidéo, ⑥ : Wan son → vidéo). L'onglet a `prompt`, `negative`, et `app` (sauf l'application elle-même, qui porte
    l'onglet ⑤). `_correction_context()` donne l'image de départ et la durée du clip."""

    CORRECT_TARGET = "chroma"

    def _correction_app(self):
        return getattr(self, "app", self)

    def _build_correct_button(self, body, pady=(6, 0)):
        target = self.CORRECT_TARGET
        text = "✨  Corriger pour Chroma…" if target == "chroma" else "✨  Corriger pour Wan…"
        self.correct_btn = ttk.Button(body, text=text, command=self._correct_prompt)
        self.correct_btn.pack(fill="x", pady=pady)
        Tooltip(self.correct_btn, lambda: CORRECT_TIPS[target])
        self._correct_busy = None
        self.improve_btn = None
        if target == "chroma":   # ② et ④ : améliorer le prompt d'après l'image produite
            self.improve_btn = ttk.Button(body, text="🔁  Améliorer d'après l'image…", command=self._open_improve,
                                          state="disabled")
            self.improve_btn.pack(fill="x", pady=(6, 0))
            Tooltip(self.improve_btn, lambda: "Image pas satisfaisante ? Une fenêtre montre la dernière image et le "
                                              "prompt qui l'a produite (lu dans le PNG) ; écrivez ce qui ne va pas "
                                              "(facultatif). Le modèle d'Ollama de l'onglet ✍ regarde l'image, liste "
                                              "les écarts avec le prompt, réécrit le prompt pour les corriger (sans "
                                              "changer votre intention) et ajuste le négatif. « Remplacer et "
                                              "générer » relance (même seed si coché) ; la nouvelle image s'affiche "
                                              "dans la fenêtre pour un nouvel essai. Consigne : amelioration.json.")

    def _open_improve(self):
        """Fenêtre « Améliorer d'après l'image » (une seule à la fois)."""
        app = self._correction_app()
        dialog = getattr(app, "improve_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return
        if not self.last_image or not Path(self.last_image).is_file():
            messagebox.showinfo("Améliorer d'après l'image", "Pas encore d'image : générez-en une d'abord.",
                                parent=self.winfo_toplevel())
            return
        app.improve_dialog = ImproveDialog(self)

    def _correction_context(self):
        """Image de départ et durée du clip (secondes) envoyées avec le prompt ; rien pour Chroma."""
        return dict(image=None, seconds=None, cfg=self._correction_cfg())

    def _correction_cfg(self):
        """CFG de l'onglet : à 1, le négatif n'est pas utilisé (Chroma Flash, Wan AIO) ; None si illisible."""
        try:
            return float(self.cfg_var.get())
        except (AttributeError, tk.TclError, ValueError):
            return None

    def _correct_prompt(self):
        """Fenêtre de comparaison (une seule à la fois, tous onglets confondus)."""
        app = self._correction_app()
        dialog = getattr(app, "correction_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return
        title = "Corriger pour Chroma" if self.CORRECT_TARGET == "chroma" else "Corriger pour Wan"
        if not self.prompt.get("1.0", "end").strip():
            messagebox.showinfo(title, "Le prompt est vide : rien à corriger.", parent=self.winfo_toplevel())
            return
        is_sdxl = getattr(self, "_is_sdxl", None)
        if self.CORRECT_TARGET == "chroma" and callable(is_sdxl) and is_sdxl() and not messagebox.askyesno(
                title, "Le modèle choisi ici est un SDXL, qui lit plutôt des mots-clés : la correction écrit des "
                       "phrases pour Chroma.\n\nCorriger quand même ?", parent=self.winfo_toplevel()):
            return
        if app.is_busy():   # le GPU est pris : message affiché par is_busy
            return
        try:
            context = self._correction_context()
        except Exception:   # réglage illisible (durée vide…) : correction sans
            context = dict(image=None, seconds=None, cfg=None)
        app.correction_dialog = PromptCorrectionDialog(self, self.CORRECT_TARGET, **context)

    def _update_correct_btn(self):
        """Bouton grisé pendant une génération (ou une écriture de prompt) : le GPU ne sert qu'à une chose."""
        button = getattr(self, "correct_btn", None)
        if button is None:
            return
        busy = self._correction_app().gpu_busy()
        has_image = bool(getattr(self, "last_image", None))
        if (busy, has_image) != self._correct_busy:
            self._correct_busy = (busy, has_image)
            button.configure(state="disabled" if busy else "normal")
            if getattr(self, "improve_btn", None) is not None:
                self.improve_btn.configure(state="disabled" if busy or not has_image else "normal")


class T2ITab(CorrectionMixin, ttk.Frame):
    """Onglet Texte → Image (Chroma)."""

    GENERATE_TEXT = "Générer l'image"
    LIBRARY_KIND = "t2i"
    PROMPT_HINT = "Décrivez l'image : sujet, style, lumière, cadrage…"
    PLACEHOLDER = ("L'image générée s'affichera ici\n\npuis « Envoyer vers Image → Vidéo » pour l'animer\n\n"
                   "(double-clic sur l'image : plein écran)")

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.events = queue.Queue()
        self.worker = None
        self.cancel_event = threading.Event()
        self.last_image = None
        self.paned, left, self.generate_btn, canvas, right = split_panes(self, self.GENERATE_TEXT, self._generate)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_preview(right)
        self._poll_job = self.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, left):
        gap = dict(fill="x", pady=(0, 14))

        outer, body = card(left, "Prompt")
        prompt_font_buttons(outer.winfo_children()[0])
        outer.pack(**gap)
        library = PromptLibraryBar(body, self.LIBRARY_KIND)
        library.pack(fill="x", pady=(0, 10))
        ttk.Label(body, text=self.PROMPT_HINT, style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60,
                  justify="left").pack(anchor="w", pady=(0, 6))
        self.prompt_parts = PromptPartsEditor(body, "chroma", split=lambda ed: self.app.split_prompt(ed),
                                              name=self.LIBRARY_KIND, text_height=8)
        self.prompt_parts.pack(fill="x")
        self.prompt = self.prompt_parts.text   # aperçu : texte envoyé à Chroma (cases mises bout à bout)
        self.token_counter = TokenCounter(self.prompt, body,
                                          lambda: Path(self.base_dir.get().strip() or CHROMA_BASE) / "tokenizer")
        read = ttk.Button(body, text="🔍  Comment le modèle lit ce prompt…", command=self._analyze_prompt)
        read.pack(fill="x", pady=(6, 0))
        Tooltip(read, lambda: "Tokens dans l'ordre de lecture, éléments, caractères ignorés, syntaxe de poids non "
                              "comprise, prompt en français… avant de générer.")
        self._build_correct_button(body)
        self._build_prompt_tools(body)
        ttk.Button(body, text="Envoyer ce prompt vers ⑤ Image → Vidéo  →",
                   command=self._send_prompt_only).pack(fill="x", pady=(8, 0))
        ttk.Label(body, text="Prompt négatif de cette image · utilisé seulement si CFG > 1", style="Muted.TLabel").pack(
            anchor="w", pady=(12, 6))
        self.negative = text_area(body, 3)
        self.negative.pack(fill="x")
        library.attach(self.prompt, self.negative)
        self._build_generic_negative(body)

        outer, body = card(left, "Paramètres")
        outer.pack(**gap)
        self.badge = ttk.Label(outer.winfo_children()[0], text="", style="Badge.TLabel")
        self.badge.pack(side="right")
        self.format_var = tk.StringVar(value="Carré 1024×1024")
        self.width_var, self.height_var = tk.IntVar(value=1024), tk.IntVar(value=1024)
        self.steps_var, self.cfg_var = tk.IntVar(value=12), tk.DoubleVar(value=1.0)
        self.shift_var, self.scheduler_var = tk.DoubleVar(value=1.0), tk.StringVar(value="beta")
        self.sampler_var = tk.StringVar(value="euler")
        self.sage_var = tk.BooleanVar(value=True)
        self.apg_var = tk.BooleanVar(value=False)
        self.seed_var, self.random_seed = tk.StringVar(value=""), tk.BooleanVar(value=True)
        body.columnconfigure(1, weight=1)
        body.columnconfigure(3, weight=1)

        def field(r, c, label, widget, span=2):
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=r, column=c, sticky="w", pady=(0, 3),
                                                                   padx=(0 if c == 0 else 12, 0))
            widget.grid(row=r + 1, column=c, columnspan=span, sticky="ew", pady=(0, 10),
                        padx=(0 if c == 0 else 12, 0))

        self._build_size_fields(body, field)  # lignes 0 à 3
        field(4, 0, "Steps", ttk.Spinbox(body, from_=1, to=80, textvariable=self.steps_var))
        field(4, 2, "CFG", ttk.Spinbox(body, from_=1.0, to=15.0, increment=0.1, textvariable=self.cfg_var))
        self.chroma_widgets = [sampler_combo(body, self.sampler_var), scheduler_combo(body, self.scheduler_var),
                               ttk.Spinbox(body, from_=0.5, to=10.0, increment=0.1, textvariable=self.shift_var)]
        field(6, 0, "Sampler", self.chroma_widgets[0])
        field(6, 2, "Scheduler", self.chroma_widgets[1])
        field(8, 0, "Shift", self.chroma_widgets[2])
        ttk.Label(body, text="Seed", style="Muted.TLabel").grid(row=10, column=0, sticky="w", pady=(0, 3))
        seed = ttk.Frame(body, style="Inner.TFrame")
        seed.grid(row=11, column=0, columnspan=4, sticky="ew")
        self.seed_entry = ttk.Entry(seed, textvariable=self.seed_var, state="disabled")
        self.seed_entry.pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(seed, text="Aléatoire", variable=self.random_seed, command=self._toggle_seed).pack(
            side="left", padx=(12, 0))
        take = ttk.Button(seed, text="↧ Seed de l'image", command=self._take_image_seed)
        take.pack(side="left", padx=(8, 0))
        Tooltip(take, lambda: "Reprend le seed de l'image affichée (générée ou ouverte : il est lu dans ses "
                              "métadonnées), décoche « Aléatoire » et le copie dans le presse-papiers. Avec le même "
                              "prompt et les mêmes réglages, on retrouve la même image.")
        sage_ok = sage_available()
        hidden = hidden_holder(self)   # réglages de la fenêtre des préférences
        speed = ttk.Frame(hidden, style="Inner.TFrame")
        speed.grid(row=12, column=0, columnspan=4, sticky="w", pady=(12, 0))
        sage = ttk.Checkbutton(speed, variable=self.sage_var, state="normal" if sage_ok else "disabled",
                               text="SageAttention : attention plus rapide" if sage_ok
                               else "SageAttention : paquet non installé")
        sage.pack(anchor="w")
        self.fp8_var = tk.BooleanVar(value=True)
        fp8 = ttk.Checkbutton(speed, variable=self.fp8_var, text="Calcul FP8 natif (RTX 40 et +, Chroma en fp8)")
        fp8.pack(anchor="w", pady=(6, 0))
        Tooltip(fp8, lambda: "Seulement avec un transformer Chroma déjà en FP8 (safetensors fp8) : ses grosses couches "
                             "calculent alors en FP8 sur les tensor cores au lieu de BF16. Avec un GGUF (Q8…) ou des "
                             "poids BF16, sans effet : convertir le poids en FP8 à chaque step coûte plus que le gain "
                             "(mesuré : plus lent en 512 comme en 1024). Le journal indique ce qui est utilisé. Écart "
                             "de calcul de 1 à 3 % par couche : l'image change un peu à seed égal.")
        apg = ttk.Checkbutton(body, variable=self.apg_var,
                              text="Anti-saturation (APG) : couleurs et contraste naturels avec CFG > 1")
        apg.grid(row=13, column=0, columnspan=4, sticky="w", pady=(12, 0))
        self.chroma_widgets += [apg, fp8] + ([sage] if sage_ok else [])
        ttk.Button(body, text="Réglages recommandés pour ce modèle", command=self._apply_recommended).grid(
            row=14, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Button(body, text="✨ Rendu naturel", command=self._apply_natural).grid(
            row=14, column=2, columnspan=2, sticky="ew", pady=(12, 0), padx=(12, 0))
        self.preview_var = tk.StringVar(value=PREVIEW_MODES[2])
        preview = ttk.Combobox(hidden, textvariable=self.preview_var, values=PREVIEW_MODES, state="readonly")
        preview.grid(row=16, column=0, columnspan=4, sticky="ew")
        self.chroma_widgets.append(preview)
        self.analyze_var = tk.BooleanVar(value=False)
        self.influence_var = tk.BooleanVar(value=False)
        analyze = ttk.Checkbutton(hidden, variable=self.analyze_var,
                                  text="Lecture du prompt : l'afficher avant chaque génération")
        analyze.grid(row=17, column=0, columnspan=4, sticky="w", pady=(12, 0))
        Tooltip(analyze, lambda: "Avant de générer, une fenêtre montre comment l'encodeur lit le prompt (tokens, "
                                 "ordre, mots ignorés) : « Générer » pour continuer, « Modifier le prompt » sinon.")
        influence = ttk.Checkbutton(hidden, variable=self.influence_var,
                                    text="Carte d'influence des mots (mesurée pendant la génération)")
        influence.grid(row=18, column=0, columnspan=4, sticky="w", pady=(6, 0))
        Tooltip(influence, lambda: "Mesure, pendant la génération, à quels mots du prompt chaque zone de l'image a "
                                   "porté attention. Ensuite : « 🔍 Influence des mots » sous l'image. Un peu plus "
                                   "lent et un peu plus de mémoire GPU.")
        self.chroma_widgets.append(influence)
        self.private_var = tk.BooleanVar(value=False)
        private = ttk.Checkbutton(hidden, variable=self.private_var,
                                  text="Images à partager : ne pas écrire le prompt dans le PNG")
        private.grid(row=19, column=0, columnspan=4, sticky="w", pady=(6, 0))
        Tooltip(private, lambda: "Par défaut, comme ComfyUI, le PNG garde le prompt, le prompt négatif et les "
                                 "réglages : quiconque reçoit le fichier peut les lire. Coché : le prompt, le "
                                 "prompt négatif et le nom de l'image de départ ne sont plus écrits (le seed et les "
                                 "réglages restent, pour « Reprendre le seed »). Pour une copie sans aucune "
                                 "métadonnée : « Copie sans métadonnées… » sous l'image.")
        preview.tooltip_detail = lambda: (
            "Rapide : image approchée, floue, sans coût notable.\nNet : chaque step décodé par le VAE comme "
            "l'image finale (en demi-taille au-delà de 900 px : ≈ 0,1 à 0,3 s de plus par step).")
        Tooltip(preview, preview.tooltip_detail)
        self.pref_widgets = dict(sage=sage, fp8=fp8, preview=preview, analyze=analyze, influence=influence,
                                 private=private)
        self._build_models(left, gap)

    def _build_generic_negative(self, body):
        """Négatif générique (corps, mains, visage déformés…) : gardé d'une image à l'autre, ajouté à la suite du
        négatif de l'image au moment de générer."""
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(10, 6))
        self.generic_var = tk.BooleanVar(value=True)
        self.generic_default_var = tk.StringVar(value=DEFAULT_GENERIC_NEGATIVE)   # bouton ↺ (préférences)
        use = ttk.Checkbutton(head, variable=self.generic_var, text="+ négatif générique (corps, mains, visage…)",
                              command=self._toggle_generic)
        use.pack(side="left")
        Tooltip(use, lambda: "Défauts à éviter sur toutes les images. À la génération, ces termes sont ajoutés à la "
                             "suite du négatif de l'image (ceux qu'il contient déjà ne sont pas répétés). Ce champ "
                             "n'est jamais remplacé : ni par Prompt IA, ni par « Corriger » ou « Améliorer », ni par "
                             "un prompt enregistré. Le PNG garde le négatif complet.")
        reset = ttk.Button(head, text="↺", width=3, command=self._reset_generic)
        reset.pack(side="right")
        Tooltip(reset, lambda: "Remettre la liste par défaut (modifiable dans les Préférences de l'onglet).")
        self.negative_generic = text_area(body, 3)
        self.negative_generic.pack(fill="x")

    def _toggle_generic(self):
        self.negative_generic.configure(state="normal" if self.generic_var.get() else "disabled",
                                        foreground=TEXT if self.generic_var.get() else MUTED)

    def _reset_generic(self):
        if self.negative_generic.cget("state") == "disabled":
            self.generic_var.set(True)
            self._toggle_generic()
        replace_text_undoable(self.negative_generic, self.generic_default_var.get().strip()
                              or DEFAULT_GENERIC_NEGATIVE)

    def generic_negative(self):
        """Négatif générique actif ("" si décoché)."""
        if not self.generic_var.get():
            return ""
        return self.negative_generic.get("1.0", "end").strip()

    def full_negative(self):
        """Négatif envoyé au modèle : celui de l'image, puis le générique."""
        return merge_negatives(self.negative.get("1.0", "end").strip(), self.generic_negative())

    def specific_negative(self, text):
        """Négatif venant d'ailleurs (Prompt IA, correction, PNG) sans les termes du générique, déjà ajoutés."""
        return strip_generic_terms(text, self.generic_negative())

    def _build_prompt_tools(self, body):
        """Boutons en plus sous le prompt : assistant de description (l'onglet Image → Image a les siens)."""
        wizard = ttk.Button(body, text="🪄  Décrire la scène avec l'assistant…",
                            command=lambda: PromptWizard(self.app.builder_tab, send=True))
        wizard.pack(fill="x", pady=(8, 0))
        Tooltip(wizard, lambda: "Style, personnage, physique, tenue, action, lieu : étape par étape. Le prompt est "
                                "construit par ① Constructeur de prompt puis placé ici.")

    def _build_size_fields(self, body, field):
        fmt = ttk.Combobox(body, textvariable=self.format_var, values=list(T2I_FORMATS), state="readonly")
        fmt.bind("<<ComboboxSelected>>", lambda e: self._apply_format())
        field(0, 0, "Format", fmt, span=4)
        field(2, 0, "Largeur", ttk.Spinbox(body, from_=256, to=2048, increment=16, textvariable=self.width_var))
        field(2, 2, "Hauteur", ttk.Spinbox(body, from_=256, to=2048, increment=16, textvariable=self.height_var))

    def _build_models(self, left, gap):
        outer, body = card(left, "Modèles")
        outer.pack(**gap)
        self.transformer = tk.StringVar()
        self.text_encoder = tk.StringVar()
        self.vae = tk.StringVar()
        self.base_dir = tk.StringVar(value=str(CHROMA_BASE))
        self.output_dir = tk.StringVar(value=str(IMAGES_DIR))
        prefs_summary(body, self.app, "t2i", lambda: f"Transformer : {short_path(self.transformer.get())}",
                      (self.transformer,), button="⚙ Chemins…")
        self.models_status = ttk.Label(body, text="", style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60,
                                       justify="left")
        self.models_status.pack(anchor="w")
        body.bind("<Configure>", lambda e: self.models_status.configure(wraplength=max(e.width - 10, 150)), add="+")
        self.download_bar = DownloadButton(body, self.app, "② Texte → Image", self._download_needs, self._check_models)
        for var in (self.transformer, self.text_encoder, self.vae, self.base_dir):
            var.trace_add("write", lambda *a: self._check_models())

    def _build_preview(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Aperçu", style="CardTitle.TLabel").pack(side="left")
        self.send_btn = ttk.Button(head, text="Envoyer vers Image → Vidéo  →", style="Accent.TButton",
                                   command=self._send_to_i2v, state="disabled")
        self.send_btn.pack(side="right")
        self.send_prompt_var = tk.BooleanVar(value=True)
        with_prompt = ttk.Checkbutton(head, text="avec le prompt", variable=self.send_prompt_var)
        with_prompt.pack(side="right", padx=(0, 10))
        Tooltip(with_prompt, lambda: "L'envoi vers la vidéo transmet aussi le prompt de l'image." if self.LIBRARY_KIND
                == "i2i" else "Les boutons d'envoi (vers la vidéo et vers ④ Image → Image) transmettent aussi le "
                              "prompt de l'image.")
        self.to_i2i_btn = ttk.Button(head, text="Vers ④ Image → Image", command=self._send_to_i2i, state="disabled")
        self.to_i2i_btn.pack(side="right", padx=(8, 4))
        Tooltip(self.to_i2i_btn, lambda: "Reprendre l'image (retouches comprises) comme image de départ de l'onglet "
                                         "④ : affinage par un autre modèle, retouche par zone… Avec « avec le "
                                         "prompt » coché, le prompt de l'image part aussi.")
        ttk.Button(head, text="Dossier des images", command=self._open_folder).pack(side="right", padx=8)
        ttk.Button(head, text="Ouvrir une image…", command=self._open_image).pack(side="right")
        self.image_name = ttk.Label(head, text="", style="Muted.TLabel")
        self.image_name.pack(side="right", padx=8)
        self._build_retouch(body)
        # Revoir les steps de la dernière génération (aperçus gardés en mémoire), visible après la génération.
        self.step_images = []
        self.steps_box = ttk.Frame(body, style="Inner.TFrame")
        ttk.Label(self.steps_box, text="Revoir les steps", style="Muted.TLabel").pack(side="left")
        self.step_pos = tk.IntVar(value=0)
        self.step_scale = ttk.Scale(self.steps_box, from_=0, to=1, variable=self.step_pos,
                                    command=lambda v: self._scrub_steps())
        self.step_scale.pack(side="left", fill="x", expand=True, padx=10)
        self.step_label = ttk.Label(self.steps_box, text="", style="Muted.TLabel", width=24)
        self.step_label.pack(side="left")
        # Influence des mots de la dernière génération (option « Carte d'influence »)
        self.influence = self.pending_influence = None
        self.influence_box = ttk.Frame(body, style="Inner.TFrame")
        ttk.Button(self.influence_box, text="🔍  Influence des mots sur cette image…", style="Accent.TButton",
                   command=self._open_influence).pack(side="left")
        ttk.Label(self.influence_box, text="quels mots du prompt ont guidé quelles zones", style="Muted.TLabel"
                  ).pack(side="left", padx=10)
        self.viewer = ImageViewer(body, self.PLACEHOLDER)
        self.viewer.full_image = self._full_resolution
        self.viewer.pack(fill="both", expand=True)
        preview_clear_button(self.viewer, self.clear_output)
        preview_trash_button(self.viewer, self.delete_output)
        self.history = PreviewHistory(self.viewer, self, self._history_files, lambda: self.last_image,
                                      self._history_show, canon=without_retouche, trash=self.delete_output)

        outer, body = card(right)
        outer.grid(row=1, column=0, sticky="ew", pady=(20, 0))
        self.panel = ProgressPanel(body, stages=STAGES_T2I)
        self.panel.pack(fill="x")

    def _build_retouch(self, body):
        """Retouche de l'image avant envoi vers la vidéo (aperçu en direct, original jamais modifié)."""
        self.base_image = self.preview_base = None
        self._retouch_job = None
        box = ttk.Frame(body, style="Inner.TFrame")
        box.pack(side="bottom", fill="x", pady=(12, 0))
        head = ttk.Frame(box, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 6))
        ttk.Label(head, text="Retouche avant envoi", style="CardTitle.TLabel").pack(side="left")
        self.retouch_info = ttk.Label(head, text="", style="Muted.TLabel")
        self.retouch_info.pack(side="left", padx=10)
        ttk.Button(head, text="Enregistrer la retouche", command=self._save_retouch).pack(side="right")
        ttk.Button(head, text="Réinitialiser", command=self._reset_retouch).pack(side="right", padx=8)
        auto = ttk.Button(head, text="Blancs neutres auto", command=self._auto_white_balance)
        auto.pack(side="right")
        Tooltip(auto, lambda: "Corrige une dominante de couleur (jaune, orangée, verte…) : mesure la couleur des zones "
                              "claires et peu saturées (murs, plafond, blancs) et règle Température et Teinte pour "
                              "les ramener au gris. Les deux curseurs restent ajustables ensuite.")
        clean = ttk.Button(head, text="Copie sans métadonnées…", command=self._export_clean)
        clean.pack(side="right", padx=(0, 8))
        Tooltip(clean, lambda: "Enregistre une copie à partager (PNG ou JPEG), retouches comprises, sans aucune "
                               "métadonnée : ni prompt, ni seed, ni réglages. L'original n'est pas modifié.")
        grid = ttk.Frame(box, style="Inner.TFrame")
        grid.pack(fill="x")
        self.retouch_vars, self.retouch_labels = {}, {}
        for i, (key, (label, low, high, _step)) in enumerate(image_adjust.CONTROLS.items()):
            row, col = divmod(i, 2)
            grid.columnconfigure(col * 3 + 1, weight=1)
            ttk.Label(grid, text=label, style="Muted.TLabel", width=12).grid(row=row, column=col * 3, sticky="w",
                                                                              padx=(0 if col == 0 else 24, 6))
            var = tk.DoubleVar(value=image_adjust.NEUTRAL[key])
            ttk.Scale(grid, from_=low, to=high, variable=var,
                      command=lambda _v, k=key: self._on_retouch(k)).grid(row=row, column=col * 3 + 1, sticky="ew",
                                                                          pady=3)
            value = ttk.Label(grid, text="", style="Muted.TLabel", width=6, anchor="e")
            value.grid(row=row, column=col * 3 + 2, sticky="e")
            self.retouch_vars[key], self.retouch_labels[key] = var, value
        self._refresh_retouch_labels()

    # ------------------------------------------------------------- actions
    def _toggle_seed(self):
        if not self.random_seed.get() and getattr(self, "shown_seed", None) is not None:
            self.seed_var.set(str(self.shown_seed))   # « Aléatoire » décoché : on garde le seed de l'image affichée
        self.seed_entry.configure(state="disabled" if self.random_seed.get() else "normal")

    def _take_image_seed(self):
        seed = getattr(self, "shown_seed", None)
        if seed is None:
            messagebox.showinfo("Seed", "L'image affichée n'a pas de seed enregistré (image extérieure ou "
                                        "aucune image).")
            return
        self.random_seed.set(False)
        self.seed_var.set(str(seed))
        self._toggle_seed()
        self.clipboard_clear()
        self.clipboard_append(str(seed))

    def _apply_format(self):
        size = T2I_FORMATS.get(self.format_var.get())
        if size:
            self.width_var.set(size[0])
            self.height_var.set(size[1])

    def _apply_recommended(self):
        rec = recommended(self.transformer.get())
        self.steps_var.set(rec["steps"])
        self.cfg_var.set(rec["guidance_scale"])
        self.shift_var.set(1.0)
        self.scheduler_var.set("beta")
        self.sampler_var.set("euler")

    def _apply_natural(self):
        """Préréglage « Rendu naturel » : CFG plus bas, négatif anti-sursaturation, APG."""
        if "flash" in Path(self.transformer.get()).name.lower():
            messagebox.showinfo("Rendu naturel", "Les modèles Flash fonctionnent sans CFG (CFG 1) : ils ne sont pas "
                                                 "concernés par la sursaturation due au CFG.")
            return
        self.cfg_var.set(NATURAL_PRESET["guidance_scale"])
        self.apg_var.set(True)
        self.negative.delete("1.0", "end")
        self.negative.insert("1.0", NATURAL_PRESET["negative_prompt"])

    def _update_badge(self):
        name = Path(self.transformer.get()).name.lower()
        kind = "Flash" if "flash" in name else ("Chroma HD" if name else "")
        fmt = "GGUF" if name.endswith(".gguf") else ("safetensors" if name else "")
        self.badge.configure(text=" · ".join(x for x in (kind, fmt) if x))

    def _settings_for_check(self):
        return T2ISettings(prompt="", transformer=self.transformer.get().strip(),
                           text_encoder=self.text_encoder.get().strip(), vae=self.vae.get().strip(),
                           base_dir=self.base_dir.get().strip() or None)

    def _check_models(self):
        self._update_badge()
        missing = self._missing_models()
        if missing:
            self.models_status.configure(text="✗ " + "\n".join(missing), foreground=DANGER)
        else:
            self.models_status.configure(text="✓ Tous les modèles sont présents", foreground=SUCCESS)
        if getattr(self, "download_bar", None):
            self.download_bar.refresh()

    def _download_needs(self):
        """Composants Chroma manquants que le téléchargeur sait récupérer."""
        needs = []
        for title, var, source in (("Transformer Chroma", self.transformer, downloads.CHROMA_Q8),
                                   ("Encodeur de texte T5-XXL", self.text_encoder, downloads.T5_FP8),
                                   ("VAE Flux", self.vae, downloads.FLUX_VAE)):
            if not file_ok(var):
                needs.append(downloads.Need(title, [source], apply=setter(var)))
        base = Path(self.base_dir.get().strip() or CHROMA_BASE)
        if any(not (base / f).is_file() for f in CHROMA_BASE_FILES):
            needs.append(downloads.Need("Configs Chroma", [downloads.CHROMA_CONFIGS], target=lambda s, r, b=base: b,
                                        apply=setter(self.base_dir)))
        return needs

    def _browse_file(self, var, title, types):
        current = Path(var.get())
        path = filedialog.askopenfilename(title=title, filetypes=types,
                                          initialdir=current.parent if current.parent.is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))
        return bool(path)

    def _browse_transformer(self):
        if self._browse_file(self.transformer, "Transformer Chroma",
                             [("Chroma", "*.gguf *.safetensors"), ("Tous les fichiers", "*.*")]):
            self._apply_recommended()

    def _browse_dir(self, var, title):
        path = filedialog.askdirectory(title=title, initialdir=var.get() if Path(var.get()).is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))

    def _open_folder(self):
        folder = Path(self.output_dir.get().strip() or IMAGES_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)

    def _open_image(self):
        path = filedialog.askopenfilename(title="Ouvrir une image", filetypes=IMAGE_TYPES,
                                          initialdir=self.output_dir.get() or IMAGES_DIR)
        if path:
            self.step_images = []  # les steps revus étaient ceux de la génération précédente
            self.steps_box.pack_forget()
            self._show_image(path)

    I2I_PREFIXES = ("chroma_i2i_", "sdxl_i2i_")

    def _history_files(self):
        """« ← → » : images générées par ② dans son dossier de sortie (sans celles de ④, ni les retouches dont
        l'original existe)."""
        return list_outputs(Path(self.output_dir.get().strip() or IMAGES_DIR), IMAGE_EXTS,
                            keep=lambda name: not name.startswith(self.I2I_PREFIXES), skip_variant=without_retouche)

    def _history_show(self, path):
        """« ← → » : affiche l'essai comme « Ouvrir une image » ; False si l'image n'a pas pu être lue."""
        self.step_images = []  # les steps revus étaient ceux de la génération précédente
        self.steps_box.pack_forget()
        self._show_image(path)
        return self.last_image == str(path)

    def delete_output(self):
        """« 🗑 » : supprime du disque l'image affichée (et sa version retouchée), après confirmation."""
        if not self.last_image:
            files = []
        else:
            shown = Path(self.last_image)
            stem = shown.stem[:-len("_retouche")] if shown.stem.endswith("_retouche") else shown.stem
            files = [shown] + [f for f in (shown.with_name(f"{stem}.png"), shown.with_name(f"{stem}_retouche.png"))
                               if f != shown and f.is_file()]
        app = self.app
        uses = [(getattr(app, "image_path", None), "d'image de départ dans ⑤"),
                (getattr(getattr(app, "i2i", None), "source_path", None), "d'image de départ dans ④"),
                (getattr(getattr(app, "s2v", None), "image_path", None), "d'image dans ⑥")]
        delete_generated(self, files, "l'image", self.clear_output, [self.output_dir.get().strip()],
                         [(p, w) for p, w in uses if getattr(app, "i2i", None) is not self or "④" not in w])

    def clear_output(self, quiet=False):
        """Vide l'aperçu (image générée ou ouverte). Rien n'est supprimé du disque. Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.last_image = self.base_image = self.preview_base = self.shown_seed = None
        self._reset_retouch(update=False)
        self.step_images = []
        self.steps_box.pack_forget()
        self.influence = self.pending_influence = None
        self.influence_box.pack_forget()
        self.image_name.configure(text="")
        for button in (self.send_btn, self.to_i2i_btn):
            button.configure(state="disabled")
        self.viewer.clear()
        return True

    def _show_image(self, path, quiet=False):
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{e}")
            return
        self.last_image = str(path)
        self.base_image = image
        self.shown_seed = read_seed(path)
        if self.shown_seed is not None and self.random_seed.get():
            self.seed_var.set(str(self.shown_seed))   # affiché (champ grisé) : décocher « Aléatoire » le garde
        self.preview_base = image.copy()
        self.preview_base.thumbnail((1280, 1280), Image.Resampling.LANCZOS)  # aperçu des retouches rapide
        self._reset_retouch(update=False)
        self.viewer.show(image)
        seed_text = f" · seed {self.shown_seed}" if self.shown_seed is not None else ""
        self.image_name.configure(text=f"{Path(path).name} · {image.width}×{image.height}{seed_text}")
        if self.influence and self.influence["path"] == str(path):
            self.influence_box.pack(side="bottom", fill="x", pady=(10, 0), before=self.viewer)
        else:
            self.influence_box.pack_forget()
        for button in (self.send_btn, self.to_i2i_btn):
            button.configure(state="normal")

    # --- retouche ---
    def _retouch_params(self):
        params = {k: float(v.get()) for k, v in self.retouch_vars.items()}
        params["gamma"] = round(params["gamma"], 2)
        for k in ("temperature", "tint", "brightness", "contrast", "saturation"):
            params[k] = round(params[k])
        return params

    def _refresh_retouch_labels(self):
        params = self._retouch_params()
        for key, label in self.retouch_labels.items():
            label.configure(text=f"{params[key]:.2f}" if key == "gamma" else f"{params[key]:+.0f}")
        neutral = image_adjust.is_neutral(params)
        self.retouch_info.configure(text="" if neutral else "retouchée : " + image_adjust.describe(params))

    def _on_retouch(self, _key):
        self._refresh_retouch_labels()
        if self._retouch_job:
            self.after_cancel(self._retouch_job)
        self._retouch_job = self.after(60, self._update_retouch_preview)

    def _update_retouch_preview(self):
        self._retouch_job = None
        if self.preview_base is not None:
            self.viewer.show(image_adjust.apply(self.preview_base, **self._retouch_params()))

    def _auto_white_balance(self):
        """Règle Température et Teinte pour neutraliser la dominante de couleur de l'image affichée."""
        if self.base_image is None:
            messagebox.showinfo("Blancs neutres", "Générez ou ouvrez d'abord une image.")
            return
        params = image_adjust.auto_white_balance(self.base_image)
        if params is None:
            messagebox.showinfo("Blancs neutres", "L'image ne contient pas assez de zones claires et neutres (murs, "
                                                  "blancs, gris) pour mesurer une dominante : réglez Température et "
                                                  "Teinte à la main.")
            return
        for key in ("temperature", "tint"):
            self.retouch_vars[key].set(params[key])
        self._on_retouch("temperature")
        if params["temperature"] == params["tint"] == 0:
            self.retouch_info.configure(text="blancs déjà neutres")

    def _full_resolution(self):
        """Image pour le plein écran : pleine résolution, retouches en cours appliquées."""
        if self.base_image is None:
            return None
        params = self._retouch_params()
        return self.base_image if image_adjust.is_neutral(params) else image_adjust.apply(self.base_image, **params)

    def _reset_retouch(self, update=True):
        for key, var in self.retouch_vars.items():
            var.set(image_adjust.NEUTRAL[key])
        self._refresh_retouch_labels()
        if update and self.base_image is not None:
            self.viewer.show(self.base_image)

    def _save_retouch(self, quiet=False):
        """Enregistre la version retouchée (pleine résolution, métadonnées conservées) ; renvoie son chemin,
        ou celui de l'original s'il n'y a aucune retouche."""
        if not self.last_image or not Path(self.last_image).is_file():
            return None
        params = self._retouch_params()
        if image_adjust.is_neutral(params):
            if not quiet:
                messagebox.showinfo("Retouche", "Aucune retouche à enregistrer.")
            return self.last_image
        source = Path(self.last_image)
        stem = source.stem[:-len("_retouche")] if source.stem.endswith("_retouche") else source.stem
        target = source.with_name(f"{stem}_retouche.png")
        path = image_adjust.save_adjusted(source, params, target)
        self.retouch_info.configure(text=f"enregistrée : {target.name}")
        return path

    def _export_clean(self):
        """Copie à partager de l'image affichée (retouches comprises), sans aucune métadonnée."""
        if not self.last_image or not Path(self.last_image).is_file():
            messagebox.showinfo("Copie sans métadonnées", "Aucune image affichée.")
            return
        source = Path(self.last_image)
        path = filedialog.asksaveasfilename(
            title="Copie sans métadonnées", initialdir=str(source.parent), initialfile=f"{source.stem}_partage.png",
            defaultextension=".png", filetypes=[("Image PNG", "*.png"), ("Image JPEG", "*.jpg *.jpeg")])
        if not path:
            return
        try:
            with Image.open(source) as im:
                image = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
            params = self._retouch_params()
            if not image_adjust.is_neutral(params):
                image = image_adjust.apply(image, **params)
            image_adjust.save_without_metadata(image, path)
        except OSError as e:
            messagebox.showerror("Copie sans métadonnées", f"Enregistrement impossible :\n{e}")
            return
        self.retouch_info.configure(text=f"copie sans métadonnées : {Path(path).name}")

    def _send_to_i2v(self):
        if not self.last_image or not Path(self.last_image).is_file():
            return
        path = self._save_retouch(quiet=True)  # la version retouchée si des curseurs ont bougé
        if self.send_prompt_var.get():
            self.app.receive_prompt(prompt_for_transfer(self.prompt))
        self.app.use_as_start_image(path)

    def _send_to_i2i(self):
        if not self.last_image or not Path(self.last_image).is_file():
            return
        i2i = self.app.i2i
        if i2i.load_source(self._save_retouch(quiet=True)):
            if self.send_prompt_var.get() and i2i is not self:  # dans ④ (« Reprendre comme départ ») : déjà là
                i2i.receive_t2i_prompt(prompt_for_transfer(self.prompt))
            self.app.notebook.select(i2i)

    def _send_prompt_only(self):
        prompt = prompt_for_transfer(self.prompt)
        if not prompt:
            messagebox.showinfo("Envoyer le prompt", "Le prompt est vide.")
            return
        if self.app.receive_prompt(prompt):
            self.app.notebook.select(self.app.i2v_tab)

    def receive_prompt(self, prompt, negative=None):
        """Place un prompt venant du constructeur (onglet ①) ; demande confirmation s'il remplace un prompt
        différent. `negative` remplace aussi le prompt négatif. Renvoie True si le prompt a été placé."""
        if not prompt:
            return False
        current = self.prompt.get("1.0", "end").strip()
        if current and not prompt_parts.same(current, prompt, "chroma") and not messagebox.askyesno(
                "Prompt de l'image", "Remplacer le prompt de l'onglet « ② Texte → Image » par celui du "
                                     "constructeur ?\n(Ctrl+Z dans la zone de texte pour annuler)",
                parent=self.winfo_toplevel()):  # au-dessus d'Emaki, pas derrière
            return False
        if negative:
            negative = self.specific_negative(negative)
        for widget, text in ((self.prompt, prompt), (self.negative, negative)):
            if text is not None:
                widget.edit_separator()
                widget.delete("1.0", "end")
                widget.insert("1.0", text)
                widget.edit_separator()
                widget.see("1.0")  # début du nouveau texte visible (l'ancien pouvait être défilé)
        return True

    def _missing_models(self):
        return check_t2i_models(self._settings_for_check())

    def _generator(self, settings):
        """Fonction de génération pour ces réglages (Chroma ici ; l'onglet ④ peut choisir SDXL)."""
        return generate_t2i

    def _collect(self, prompt=None):
        """Réglages de l'onglet ; prompt : un autre prompt que celui du champ (image de départ de ⑦)."""
        missing = self._missing_models()
        if missing:
            raise ValueError("Modèle indisponible :\n" + "\n".join(missing))
        prompt = prompt_parts.plain(self.prompt.get("1.0", "end") if prompt is None else prompt)
        if not prompt:
            raise ValueError("Écrivez un prompt.")
        seed = None
        if not self.random_seed.get():
            try:
                seed = int(self.seed_var.get())
            except ValueError:
                raise ValueError("Seed invalide : entrez un nombre entier ou cochez « Aléatoire ».")
        extra = self._extra_settings()  # image de départ, force et taille (onglet Image → Image)
        return T2ISettings(
            prompt=prompt,
            negative_prompt=self.full_negative(),
            transformer=self.transformer.get().strip(),
            text_encoder=self.text_encoder.get().strip(),
            vae=self.vae.get().strip(),
            base_dir=self.base_dir.get().strip() or None,
            output_dir=self.output_dir.get().strip() or None,
            width=extra.pop("width", int(self.width_var.get())),
            height=extra.pop("height", int(self.height_var.get())),
            **extra,
            steps=int(self.steps_var.get()),
            guidance_scale=float(self.cfg_var.get()),
            shift=float(self.shift_var.get()),
            scheduler=self.scheduler_var.get(),
            sampler=self.sampler_var.get(),
            sage_attention=bool(self.sage_var.get()),
            fp8_matmul=bool(self.fp8_var.get()),
            apg=bool(self.apg_var.get()),
            preview=self.preview_var.get() != PREVIEW_MODES[0],
            preview_full=self.preview_var.get() == PREVIEW_MODES[2],
            influence=bool(self.influence_var.get()) and self._influence_available(),
            private=bool(self.private_var.get()),
            seed=seed,
        )

    def _extra_settings(self):
        return {}

    def _generate(self):
        if self.worker and self.worker.is_alive():  # le bouton sert alors à annuler
            self._request_cancel()
            return
        if self.app.is_busy():
            return
        try:
            settings = self._collect()
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Paramètres", str(e))
            return
        if self.analyze_var.get() and not self._analyze_prompt(before_generate=True):
            return
        self.app._save_state()
        self.pending_influence = None
        self.cancel_event.clear()
        self.generate_btn.configure(state="normal", text="■  Annuler la génération", style="Danger.TButton")
        self.panel.start(settings)
        self.step_images = []
        self.steps_box.pack_forget()
        self.worker = threading.Thread(target=self._run, args=(settings,), daemon=True)
        self.worker.start()

    def _run(self, settings):
        face_swap_engine.release()  # VRAM des modèles de face swap rendue avant Chroma
        release_ollama(lambda msg: self.events.put(("log", msg)))   # et celle d'un modèle d'Ollama encore chargé
        try:
            image, output = self._generator(settings)(
                settings,
                log=lambda msg: self.events.put(("log", msg)),
                progress=lambda frac, text: self.events.put(("progress", (frac, text))),
                status=lambda **event: self.events.put(("status", event)),
                cancel=self.cancel_event,
            )
            self.events.put(("done", output))
        except Cancelled:
            self.events.put(("log", "Génération annulée."))
            self.events.put(("cancelled", None))
        except Exception as e:
            self.events.put(("log", traceback.format_exc()))
            self.events.put(("error", str(e)))
        finally:
            free_memory()

    def _poll(self):
        try:
            self._update_correct_btn()
        except Exception:   # jamais bloquant pour la boucle de l'onglet
            pass
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.panel.write(payload)
                elif kind == "progress":
                    self.panel.set_progress(*payload)
                elif kind == "status" and payload.get("type") == "preview":
                    self._show_step_preview(payload)
                elif kind == "status" and payload.get("type") == "influence":
                    self.pending_influence = payload
                elif kind == "status":
                    self.panel.on_event(payload)
                elif kind == "done":
                    if self.pending_influence is not None:
                        self.influence = dict(path=str(payload), prompt=self.pending_influence["prompt"],
                                              maps=self.pending_influence["maps"])
                        self.pending_influence = None
                    self._show_image(payload)
                    self._finish(True, "Terminé")
                    self._offer_step_review()
                elif kind == "cancelled":
                    self._finish(None, "Annulé")
                elif kind == "error":
                    self._finish(False, "Erreur")
                    messagebox.showerror("Erreur de génération", payload)
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll)

    def _request_cancel(self):
        if not self.cancel_event.is_set():
            self.cancel_event.set()
            self.generate_btn.configure(state="disabled", text="Annulation…")
            self.panel.show_cancelling()

    # --------------------------------------------------------- lecture du prompt et influence des mots
    def _encoder_info(self):
        """(dossier du tokenizer, nom de l'encodeur, taille des morceaux CLIP ou None)."""
        folder = self.token_counter.tokenizer_dir()
        if self.token_counter.chunked():
            return folder, "CLIP (SDXL)", sdxl_i2i.CHUNK
        return folder, "T5 (Chroma)", None

    def _influence_available(self):
        return True

    def _analyze_prompt(self, before_generate=False):
        """Fenêtre de lecture du prompt. Avant une génération, renvoie True pour générer."""
        prompt = self.prompt.get("1.0", "end").strip()
        if not prompt:
            if not before_generate:
                messagebox.showinfo("Lecture du prompt", "Le prompt est vide.")
            return False
        folder, encoder, chunk = self._encoder_info()
        tokenizer = load_tokenizer(folder)
        if tokenizer is None:
            if before_generate:
                return True   # sans tokenizer, on ne bloque pas la génération
            messagebox.showwarning("Lecture du prompt", f"Tokenizer introuvable :\n{folder}")
            return False
        try:
            cfg = float(self.cfg_var.get()) != 1.0
        except (ValueError, tk.TclError):
            cfg = True
        analysis = prompt_analysis.analyze(tokenizer, prompt, self.full_negative(), cfg=cfg, chunk=chunk)
        analysis["prompt"] = prompt
        dialog = PromptAnalysisDialog(self, analysis, encoder, before_generate=before_generate,
                                      ask_var=self.analyze_var)
        return dialog.result

    def _open_influence(self):
        data = self.influence
        if not data or not Path(data["path"]).is_file():
            return
        folder, _, _ = self._encoder_info()
        tokenizer = load_tokenizer(folder)
        if tokenizer is None:
            messagebox.showwarning("Influence des mots", f"Tokenizer introuvable :\n{folder}")
            return
        analysis = prompt_analysis.analyze(tokenizer, data["prompt"])
        image = ImageOps.exif_transpose(Image.open(data["path"])).convert("RGB")
        InfluenceWindow(self, image, data["path"], analysis, data["maps"])

    def _show_step_preview(self, event):
        """Image en cours de formation ; l'image finale la remplace à la fin. Gardée pour « Revoir les steps »."""
        self.step_images.append((event["step"], event["steps"], event["image"]))
        self.viewer.show(event["image"])
        self.image_name.configure(text=f"aperçu en cours · step {event['step']} / {event['steps']}")

    def _offer_step_review(self):
        """Après la génération : réglette pour comparer chaque step à l'image finale (dernière position)."""
        if not self.step_images:
            self.steps_box.pack_forget()
            return
        self.step_scale.configure(to=len(self.step_images))
        self.step_pos.set(len(self.step_images))
        self.steps_box.pack(side="bottom", fill="x", pady=(10, 0), before=self.viewer)
        self._scrub_steps()

    def _scrub_steps(self):
        if not self.step_images:
            return
        pos = int(round(self.step_pos.get()))
        if pos >= len(self.step_images):  # dernière position : l'image finale (retouche comprise)
            total = self.step_images[-1][1]
            self.step_label.configure(text=f"step {total} / {total} · image finale")
            if self.preview_base is not None:
                self._update_retouch_preview()
            return
        step, total, image = self.step_images[pos]
        self.step_label.configure(text=f"step {step} / {total}")
        self.viewer.show(image)

    def _finish(self, ok, status):
        self.panel.finish(ok, status)
        self.generate_btn.configure(state="normal", text=self.GENERATE_TEXT, style="Accent.TButton")
        if ok is not True and self.last_image and Path(self.last_image).is_file():
            self._show_image(self.last_image, quiet=True)  # annulé / erreur : l'aperçu inachevé disparaît

    # --------------------------------------------------------- persistance
    def _vars(self):
        return {"format": self.format_var, "width": self.width_var, "height": self.height_var,
                "steps": self.steps_var, "cfg": self.cfg_var, "shift": self.shift_var,
                "scheduler": self.scheduler_var, "sampler": self.sampler_var, "seed": self.seed_var,
                "random_seed": self.random_seed,
                "sage_attention": self.sage_var, "fp8_matmul": self.fp8_var, "apg": self.apg_var,
                "send_prompt": self.send_prompt_var,
                "preview": self.preview_var, "analyze_prompt": self.analyze_var, "influence": self.influence_var,
                "private_png": self.private_var,
                "transformer": self.transformer, "text_encoder": self.text_encoder, "vae": self.vae,
                "base_dir": self.base_dir, "output_dir": self.output_dir}

    def get_state(self):
        state = {}
        for key, var in self._vars().items():
            try:
                state[key] = var.get()
            except tk.TclError:
                pass
        state.update(prompt=prompt_for_transfer(self.prompt), negative_prompt=self.negative.get("1.0", "end-1c"),
                     negative_generic=self.negative_generic.get("1.0", "end-1c"),
                     use_generic_negative=bool(self.generic_var.get()),
                     negative_generic_default=self.generic_default_var.get(), last_image=self.last_image)
        return state

    def set_state(self, state, hint=None):
        state = dict(state)
        if isinstance(state.get("preview"), bool):  # ancienne case à cocher
            state["preview"] = PREVIEW_MODES[1] if state["preview"] else PREVIEW_MODES[0]
        if state.get("preview") not in PREVIEW_MODES:
            state.pop("preview", None)
        for key, var in self._vars().items():
            if key in state and state[key] not in (None, ""):
                try:
                    var.set(state[key])
                except tk.TclError:
                    pass
        # Premier lancement : modèles cherchés dans le dossier "models" de ComfyUI (déduit du checkpoint vidéo).
        detected = auto_detect_t2i(hint)
        for key, var in (("transformer", self.transformer), ("text_encoder", self.text_encoder), ("vae", self.vae)):
            if not var.get() and key in detected:
                var.set(detected[key])
        if "steps" not in state:
            self._apply_recommended()
        if not self.base_dir.get():
            self.base_dir.set(str(CHROMA_BASE))
        if not self.output_dir.get():
            self.output_dir.set(str(IMAGES_DIR))
        self.prompt.insert("1.0", state.get("prompt", ""))
        self.negative.insert("1.0", state.get("negative_prompt", DEFAULT_NEGATIVE))
        if state.get("negative_generic_default"):
            self.generic_default_var.set(state["negative_generic_default"])
        self.negative_generic.insert("1.0", state.get("negative_generic", self.generic_default_var.get()))
        self.negative_generic.edit_reset()
        self.generic_var.set(bool(state.get("use_generic_negative", True)))
        self._toggle_generic()
        self._toggle_seed()
        self._check_models()
        if state.get("last_image") and Path(state["last_image"]).is_file():
            self.after(400, lambda: self._show_image(state["last_image"], quiet=True))

    def close(self):
        self.after_cancel(self._poll_job)


# Prompt de départ pour transformer un dessin en photo : décrit le rendu photo, sans contredire le dessin.
# Prompt de départ pour transformer un dessin en photo : rendu photo seulement, sans « same person / same pose »
# (tournures de légendes avant/après : à forte force, Chroma en fait un diptyque, deux visages et une couture).
DRAWING_TO_PHOTO_PROMPT = (
    "A real photograph of a man, a single continuous image. Natural skin texture with visible pores, realistic "
    "hair and beard, realistic fabric, soft natural daylight, true-to-life colours and natural skin tones, shot on "
    "a 50 mm lens.")
# Prompt négatif « anti-dessin » : agit avec un modèle à CFG (Chroma HD), sans effet à CFG 1 (Flash).
DRAWING_NEGATIVE = ("drawing, sketch, pencil, graphite, charcoal, ink, line art, hatching, illustration, comic, "
                    "cartoon, monochrome, black and white, sepia, painting, split image, diptych, collage, "
                    "side by side, before and after, two faces, low quality, blurry")
I2I_SIZES = {"768 px (rapide)": 768, "1024 px (recommandé)": 1024, "1280 px": 1280}
I2I_MIN_STEPS = 6  # en dessous, même sur une petite part du débruitage, le détail se dégrade


class I2ITab(T2ITab):
    """Onglet Image → Image : transforme une image (dessin, croquis…) avec Chroma en gardant sa composition, ou
    l'affine avec un checkpoint SDXL photo (voir sdxl_i2i.py). Mêmes modèles Chroma que l'onglet ② par défaut ;
    le résultat se retouche et s'envoie vers la vidéo comme une image générée."""

    GENERATE_TEXT = "Transformer l'image"
    LIBRARY_KIND = "i2i"
    PROMPT_HINT = ("Décrivez le résultat voulu, en photo : sujet, tenue, peau, lumière. Le dessin donne la "
                   "composition ; le prompt donne le rendu.")
    PLACEHOLDER = ("Le résultat s'affichera ici\n\npuis « Envoyer vers Image → Vidéo » pour l'animer\n\n"
                   "(double-clic : plein écran)")

    def __init__(self, master, app):
        self.source_path = None
        self.source_image = None
        self.mask_image = None   # retouche par zone : PIL « L » à la taille de l'image de départ
        self.mask_path = None
        self.mask_feather = 16
        self.mask_is_background = False   # masque issu du détourage : il couvre le fond, le sujet est hors masque
        self.strength_zones = None   # collage : zones de la force variable (RGB réduit : cœur, bords, ombres)
        self.zones_path = None
        self.result_jobs = {}              # résultat -> départ, masque, fondu, force (export pleine résolution)
        self._pending_job = None
        self._view_before = None           # ce qui était affiché avant la génération (rétabli si annulée)
        self._tool_busy = False
        super().__init__(master, app)

    def _history_files(self):
        """« ← → » : images transformées par ④ (Chroma ou SDXL) dans son dossier de sortie."""
        return list_outputs(Path(self.output_dir.get().strip() or IMAGES_DIR), IMAGE_EXTS,
                            keep=lambda name: name.startswith(self.I2I_PREFIXES), skip_variant=without_retouche)

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, left):
        outer, body = card(left, "Image de départ")
        outer.pack(fill="x", pady=(0, 14))
        clear_button(outer, self.clear_inputs, "Retirer l'image de départ et son masque (le fichier reste sur le "
                                               "disque).")
        self.source_label = ttk.Label(body, style="Drop.TLabel", cursor="hand2",
                                      text="Cliquez pour choisir un dessin\n\nPNG, JPG, WEBP")
        self.source_label.pack(fill="x", ipady=50)
        self.source_label.bind("<Button-1>", lambda e: self._browse_source())
        self.source_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.source_info.pack(fill="x", pady=(8, 0))
        ttk.Button(body, text="↳  Utiliser la dernière image de ② Texte → Image",
                   command=self._use_last_t2i).pack(fill="x", pady=(8, 0))
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x", pady=(8, 0))
        mask_btn = ttk.Button(line, text="✎ Masque : retouche par zone…", command=self._edit_mask)
        mask_btn.pack(side="left", fill="x", expand=True)
        Tooltip(mask_btn, lambda: "Peindre la zone à changer (barbe, vêtement…) : seule cette zone est redessinée, "
                                  "le reste de l'image reste identique. Le prompt décrit le résultat voulu dans la "
                                  "zone. Force conseillée : 0,95 à 1,0.")
        self.clear_mask_btn = ttk.Button(line, text="✕", width=3, command=self._clear_mask, state="disabled")
        self.clear_mask_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.clear_mask_btn, lambda: "Retirer le masque (retour à la transformation de toute l'image)")
        self.mask_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.mask_info.pack(fill="x", pady=(4, 0))
        self._build_cutout_tools(body)
        again = ttk.Button(body, text="↳  Repartir du dernier résultat", command=self._use_result_as_source)
        again.pack(fill="x", pady=(6, 0))
        Tooltip(again, lambda: "Le dernier résultat (retouche de couleurs comprise) devient l'image de départ : "
                               "pour enchaîner les retouches par zone (ex. retirer la barbe, puis changer la "
                               "couleur du T-shirt).")
        self.colorize_var = tk.BooleanVar(value=False)
        colorize = ttk.Checkbutton(body, text="Coloriser le dessin noir et blanc avant transformation",
                                   variable=self.colorize_var)
        colorize.pack(anchor="w", pady=(10, 0))
        Tooltip(colorize, lambda: "Donne au dessin des teintes de peau et de fond avant de le transformer. Sans "
                                  "couleur de départ, un crayon ou une encre reste « dessin » sauf à forte force, "
                                  "qui fait perdre la ressemblance. Cochée automatiquement pour une image en noir "
                                  "et blanc.")
        super()._build_sidebar(left)
        # Checkpoint SDXL : tokenizer CLIP, prompt long compté en morceaux de 75 tokens
        self.token_counter.tokenizer_dir = lambda: (sdxl_i2i.SDXL_BASE / "tokenizer" if self._is_sdxl()
                                                    else Path(self.base_dir.get().strip() or CHROMA_BASE) / "tokenizer")
        self.token_counter.chunked = self._is_sdxl

    def _build_prompt_tools(self, body):
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x", pady=(8, 0))
        ttk.Button(line, text="✨ Prompt « dessin → photo »", command=self._photo_prompt).pack(
            side="left", fill="x", expand=True)
        ttk.Button(line, text="⇩ Prompt de ②", command=self._copy_t2i_prompt).pack(side="left", padx=(6, 0))

    def _build_size_fields(self, body, field):
        self.size_var = tk.StringVar(value="1024 px (recommandé)")
        self.denoise_var = tk.DoubleVar(value=0.9)
        size = ttk.Combobox(body, textvariable=self.size_var, values=list(I2I_SIZES), state="readonly")
        size.bind("<<ComboboxSelected>>", lambda e: self._update_source_info())
        field(0, 0, "Taille (côté le plus long, format du dessin conservé)", size, span=4)
        ttk.Label(body, text="Force de transformation", style="Muted.TLabel").grid(row=2, column=0, sticky="w",
                                                                                  pady=(0, 3))
        self.denoise_label = ttk.Label(body, text="", style="Muted.TLabel")
        self.denoise_label.grid(row=2, column=3, sticky="e", pady=(0, 3))
        force_box = ttk.Frame(body, style="Inner.TFrame")
        force_box.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        scale = self.denoise_scale = ttk.Scale(force_box, from_=0.3, to=1.0, variable=self.denoise_var,
                                               command=lambda v: self._on_denoise())
        scale.pack(fill="x")
        self._build_variable_force(force_box)
        Tooltip(scale, lambda: "Part de bruit ajoutée à l'image avant que Chroma la redessine.\n\n"
                               "0,35-0,45 : affinage d'une image de ② (ex. Flash → HD) : peau, lumière et grain "
                               "refaits, composition et pose gardées.\n"
                               "0,5-0,75 : retouche, l'image reste très proche.\n"
                               "0,88-0,91 : crayon / encre noir et blanc colorisé → photo, même personne "
                               "(mesuré avec Chroma HD).\n"
                               "0,94 : même chose sans colorisation (sinon la photo reste en noir et blanc).\n"
                               "0,97 et plus : le visage commence à changer.")
        self._update_denoise_label()

    def _build_variable_force(self, box):
        """Force variable après un collage (« ⧉ Portion d'une autre photo ») : cœur, bords, ombres. Caché sinon."""
        self.variable_var = tk.BooleanVar(value=True)
        self.core_var, self.edge_var, self.shadow_var = (tk.DoubleVar(value=v) for v in (
            paste_editor.DEFAULT_STRENGTHS["core"], paste_editor.DEFAULT_STRENGTHS["edge"],
            paste_editor.DEFAULT_STRENGTHS["shadow"]))
        self.variable_box = frame = ttk.Frame(box, style="Inner.TFrame")
        check = ttk.Checkbutton(frame, variable=self.variable_var, command=self._on_variable_force,
                                text="Force variable (collage)")
        check.pack(anchor="w", pady=(6, 4))
        Tooltip(check, lambda: "Au lieu d'une seule force pour toute la zone (effet « copier-coller ») :\n"
                               "• Cœur : intérieur de la partie collée, peu redessiné (forme et détails gardés).\n"
                               "• Bords : contour (des deux côtés) et reste de la portion remplacée, fortement "
                               "redessinés : raccord, lumière et couleurs de la photo.\n"
                               "• Ombres : anneau autour, modérément redessiné : ombres de contact, lumière "
                               "renvoyée. 0 : décor autour intact.\n"
                               "Le masque modifié au pinceau ensuite revient à une force unique.")
        row = ttk.Frame(frame, style="Inner.TFrame")
        row.pack(fill="x")
        self.variable_spins = []
        for label, var, low, high, tip in (
                ("Cœur", self.core_var, 0.15, 0.9, "0,3 : forme et détails gardés ; 0,45 : peau et lumière refaites"),
                ("Bords", self.edge_var, 0.4, 1.0, "0,7-0,85 : raccord naturel ; 1,0 : contour entièrement redessiné"),
                ("Ombres", self.shadow_var, 0.0, 0.9, "0,4-0,6 : ombres de contact ; 0 : décor autour intact")):
            ttk.Label(row, text=label, style="Muted.TLabel").pack(side="left", padx=(0, 4))
            spin = ttk.Spinbox(row, from_=low, to=high, increment=0.05, width=5, textvariable=var,
                               command=self._on_variable_force)
            spin.bind("<KeyRelease>", lambda e: self._on_variable_force(), add="+")
            spin.pack(side="left", padx=(0, 10))
            Tooltip(spin, lambda t=tip: t)
            self.variable_spins.append(spin)

    def _variable_values(self):
        """(cœur, bords, ombres) bornés ; None si un champ est illisible (saisie en cours)."""
        try:
            core, edge, shadow = (float(v.get()) for v in (self.core_var, self.edge_var, self.shadow_var))
        except (tk.TclError, ValueError):
            return None
        return (min(max(core, 0.05), 1.0), min(max(edge, 0.05), 1.0), min(max(shadow, 0.0), 1.0))

    def _variable_active(self):
        return self.strength_zones is not None and bool(self.variable_var.get())

    def _on_variable_force(self):
        """Force variable : le curseur montre la force la plus haute (départ du planning), grisé."""
        active = self._variable_active()
        self.denoise_scale.state(["disabled"] if active else ["!disabled"])
        values = self._variable_values()
        if active and values:
            self.denoise_var.set(round(max(values), 2))
            self._on_denoise()
        self._update_denoise_label()

    def _set_strength_zones(self, zones, save=True):
        """Zones du collage (None : force unique). Enregistrées à côté du masque, pour les retrouver."""
        self.strength_zones, self.zones_path = zones, None
        if zones is not None:
            if save and self.mask_path:
                self.zones_path = str(Path(self.mask_path).with_name(Path(self.mask_path).stem + "_zones.png"))
                zones.save(self.zones_path)
            self.variable_box.pack(fill="x")
        else:
            self.variable_box.pack_forget()
        self._on_variable_force()

    def _build_models(self, left, gap):
        """Transformer : celui de l'onglet ② par défaut, ou un autre choisi ici. Encodeur de texte, VAE, configs
        et dossier de sortie : ceux de l'onglet ② (identiques pour toutes les variantes de Chroma)."""
        t2i = self.app.t2i
        self.text_encoder, self.vae = t2i.text_encoder, t2i.vae
        self.base_dir, self.output_dir = t2i.base_dir, t2i.output_dir
        self.transformer = tk.StringVar(value=t2i.transformer.get())
        self.same_model = tk.BooleanVar(value=True)
        outer, body = card(left, "Modèle")
        outer.pack(**gap)
        hidden = hidden_holder(self)   # réglages de la fenêtre des préférences
        ttk.Checkbutton(hidden, text="Même transformer que « ② Texte → Image »", variable=self.same_model,
                        command=self._sync_model).pack(anchor="w", pady=(0, 8))
        row = ttk.Frame(hidden, style="Inner.TFrame")
        row.pack(fill="x", pady=(0, 8))
        self.model_entry = ttk.Entry(row, textvariable=self.transformer)
        self.model_entry.pack(side="left", fill="x", expand=True)
        self.model_btn = ttk.Button(row, text="…", width=3, command=self._browse_own_model)
        self.model_btn.pack(side="left", padx=(6, 0))
        prefs_summary(body, self.app, "i2i",
                      lambda: "Transformer : " + (f"celui de ② ({short_path(t2i.transformer.get())})"
                                                  if self.same_model.get() else short_path(self.transformer.get())),
                      (self.transformer, self.same_model, t2i.transformer), button="⚙ Modèle…")
        self.models_status = ttk.Label(body, text="", style="Muted.TLabel", justify="left",
                                       wraplength=SIDEBAR_WIDTH - 60)
        self.models_status.pack(anchor="w", pady=(6, 0))
        body.bind("<Configure>", lambda e: self.models_status.configure(wraplength=max(e.width - 10, 150)), add="+")
        self.download_bar = DownloadButton(body, self.app, "④ Image → Image", self._download_needs, self._check_models)
        t2i.transformer.trace_add("write", lambda *a: self._sync_model())
        for var in (self.transformer, self.text_encoder, self.vae, self.base_dir):
            var.trace_add("write", lambda *a: self._check_models())
        self._sync_model()
        # Modèle changé dans l'onglet ② (Flash ↔ HD) : réglages recommandés ici aussi, sinon on garderait par
        # exemple CFG 3,8 et 26 steps du modèle HD avec un modèle Flash (couleurs brûlées).
        self._model_kind = None
        self.transformer.trace_add("write", lambda *a: self._on_model_changed())

    def _is_sdxl(self):
        transformer = getattr(self, "transformer", None)  # absent pendant la construction de l'onglet
        return transformer is not None and sdxl_i2i.is_sdxl(transformer.get().strip())

    def _missing_models(self):
        if self._is_sdxl():  # checkpoint SDXL tout-en-un : ni T5 ni VAE Flux
            return sdxl_i2i.check_models(self.transformer.get().strip())
        return super()._missing_models()

    def _generator(self, settings):
        return sdxl_i2i.generate if sdxl_i2i.is_sdxl(settings.transformer) else generate_t2i

    def _download_needs(self):
        if self._is_sdxl():  # checkpoint SDXL choisi : seules ses configs se téléchargent (le checkpoint est le vôtre)
            if any(not (sdxl_i2i.SDXL_BASE / f).is_file() for f in sdxl_i2i.REQUIRED_BASE_FILES):
                return [downloads.Need("Configs SDXL", [downloads.SDXL_CONFIGS],
                                       target=lambda s, r: sdxl_i2i.SDXL_BASE)]
            return []
        needs = super()._download_needs()
        if self.same_model.get():  # « même transformer » : c'est le champ de l'onglet ② qui reçoit le fichier
            for need in needs:
                if need.title == "Transformer Chroma":
                    need.apply = setter(self.app.t2i.transformer)
        return needs

    def _collect(self):
        settings = super()._collect()
        if self._is_sdxl():  # affiché dans le panneau de progression ; réglages Chroma sans objet
            settings.sampler, settings.scheduler = sdxl_i2i.SAMPLER_LABEL, sdxl_i2i.SCHEDULER_LABEL
            settings.preview = settings.preview_full = settings.apg = False
            if settings.mask:
                raise ValueError("La retouche par zone n'est pas encore disponible avec SDXL : retirez le masque "
                                 "(✕), ou choisissez un modèle Chroma pour retoucher une zone.")
        return settings

    def _update_badge(self):
        if self._is_sdxl():
            self.badge.configure(text="SDXL · safetensors")
        else:
            super()._update_badge()

    def _apply_natural(self):
        if not self._is_sdxl():
            return super()._apply_natural()
        # SDXL : CFG plus bas (couleurs moins poussées) et négatif anti-rendu plastique / peint
        self.cfg_var.set(4.0)
        self.negative.edit_separator()
        self.negative.delete("1.0", "end")
        self.negative.insert("1.0", sdxl_i2i.DEFAULT_NEGATIVE)

    def _influence_available(self):
        return not self._is_sdxl()

    def _check_models(self):
        super()._check_models()
        sdxl = self._is_sdxl()
        for widget in self.chroma_widgets:  # sampler, scheduler, shift, APG, SageAttention, aperçu : Chroma seul
            if sdxl:
                widget.configure(state="disabled")
            else:
                widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
        if hasattr(self, "token_counter"):
            self.token_counter.refresh()
        self._update_denoise_label()  # indications de force propres à SDXL ou à Chroma
        if sdxl and self.models_status.cget("text").startswith("✓"):
            self.models_status.configure(
                text=f"✓ Checkpoint SDXL — image → image seulement, sampler {sdxl_i2i.SAMPLER_LABEL} "
                     f"{sdxl_i2i.SCHEDULER_LABEL}. Prompt long lu en morceaux de {sdxl_i2i.CHUNK} tokens (comme "
                     "ComfyUI) ; un prompt court en mots-clés reste le plus précis. Pas de retouche par zone ni "
                     "d'aperçu par step pour l'instant.",
                foreground=SUCCESS)
        elif "flash" in Path(self.transformer.get()).name.lower() and self.models_status.cget("text").startswith("✓"):
            self.models_status.configure(
                text="⚠ Modèle Flash : sans CFG, le prompt négatif « anti-dessin » est sans effet et un dessin au "
                     "crayon reste souvent crayonné. Pour dessin → photo, choisir Chroma1-HD (non Flash) : décocher "
                     "« Même transformer » puis « … ».", foreground=WARNING)

    def _sync_model(self):
        """Case « même transformer » cochée : suit l'onglet ② (champ grisé) ; décochée : choix libre."""
        same = self.same_model.get()
        if same and self.transformer.get() != self.app.t2i.transformer.get():
            self.transformer.set(self.app.t2i.transformer.get())
        state = "disabled" if same else "normal"
        self.model_entry.configure(state=state)
        self.model_btn.configure(state=state)

    def _browse_own_model(self):
        if self._browse_file(self.transformer, "Modèle pour Image → Image (Chroma ou checkpoint SDXL)",
                             [("Chroma ou SDXL", "*.gguf *.safetensors"), ("Tous les fichiers", "*.*")]):
            self._apply_recommended()

    def _apply_recommended(self):
        """Réglages du modèle (Flash / HD), steps réduits selon la force : le planning ne couvre que cette part du
        débruitage, donc à force 0,4 les 26 steps HD en font 10 avec la même finesse par step (et 2,5× moins de
        temps). Les steps suivent ensuite la force tant qu'on ne les modifie pas à la main.
        SDXL : le pipeline réduit lui-même les steps selon la force, on règle donc ceux d'un rendu complet."""
        if self._is_sdxl():
            rec = sdxl_i2i.recommended()
            self.steps_var.set(rec["steps"])
            self.cfg_var.set(rec["guidance_scale"])
            self.denoise_var.set(rec["denoise"])  # affinage : une force de dessin → photo effacerait l'image
            self._update_denoise_label()
            self._auto_steps = None
            return
        super()._apply_recommended()
        self._full_steps = int(self.steps_var.get())
        self._auto_steps = self._steps_for_denoise()
        self.steps_var.set(self._auto_steps)

    def _steps_for_denoise(self):
        return max(I2I_MIN_STEPS, round(self._full_steps * float(self.denoise_var.get())))

    def _on_denoise(self):
        self._update_denoise_label()
        auto = getattr(self, "_auto_steps", None)
        try:
            manual = int(self.steps_var.get()) != auto
        except tk.TclError:  # champ steps vide en cours de saisie
            return
        if auto is not None and not manual:
            self._auto_steps = self._steps_for_denoise()
            self.steps_var.set(self._auto_steps)

    def _on_model_changed(self):
        kind = "sdxl" if self._is_sdxl() else "flash" in Path(self.transformer.get()).name.lower()
        if self._model_kind is not None and kind != self._model_kind:
            self._apply_recommended()
        self._model_kind = kind

    def _build_preview(self, right):
        super()._build_preview(right)
        head = self.send_btn.master
        self.to_i2i_btn.configure(text="Reprendre comme départ")  # un passage de plus sur le résultat
        self.compare_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(head, text="Voir l'original", variable=self.compare_var,
                        command=self._toggle_compare).pack(side="right", padx=(0, 10))


    def _build_cutout_tools(self, body):
        """Détourage automatique, collage depuis une autre photo, exports en pleine résolution."""
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x", pady=(8, 0))
        cut = ttk.Button(line, text="✂ Détourer le sujet", command=self._detect_subject)
        cut.pack(side="left", fill="x", expand=True)
        Tooltip(cut, lambda: "Sélection automatique du sujet (BiRefNet ou ISNet, en local). Le fond devient la zone "
                             "masquée : à corriger au pinceau, puis prompt de fond (ex. « deep black seamless "
                             "studio backdrop ») et force 1,0 pour remplacer le fond. Ou « Exporter détouré » pour "
                             "un PNG transparent en pleine résolution.")
        paste = ttk.Button(line, text="⧉ Portion d'une autre photo…", command=self._paste_from_photo)
        paste.pack(side="left", fill="x", expand=True, padx=(6, 0))
        Tooltip(paste, lambda: "Remplacer une portion de la personne (torse, bras, jambe…) par la même portion prise "
                               "sur une autre photo : peindre la portion à remplacer ici, puis la portion à prendre "
                               "sur la photo source ; Emaki cale automatiquement la source sur la destination "
                               "(position, rotation, largeur et hauteur, contour), ajustable avant validation, "
                               "avec déformation (pousser les pixels) et gomme. "
                               "Lumière : complète pour la peau, relative pour un vêtement ; « Garder la forme » "
                               "pour un vêtement. Rien peint sur la destination : placement libre. Montage en "
                               "pleine résolution, jonction masquée, force 0,42 pour l'harmonisation.")
        line2 = ttk.Frame(body, style="Inner.TFrame")
        line2.pack(fill="x", pady=(6, 0))
        export = ttk.Button(line2, text="⤓ Exporter détouré…", command=self._export_cutout)
        export.pack(side="left", fill="x", expand=True)
        Tooltip(export, lambda: "Image de départ détourée selon le masque, à sa résolution d'origine : PNG "
                                "transparent, ou fond noir, blanc, gris ou couleur au choix.")
        full = ttk.Button(line2, text="⤢ Résultat pleine résolution…", command=self._export_full_res)
        full.pack(side="left", fill="x", expand=True, padx=(6, 0))
        Tooltip(full, lambda: "Recompose le dernier résultat à la taille de l'image de départ (ex. photo Fuji de "
                              "40 Mpx) : hors masque, pixels d'origine ; dans la zone, résultat agrandi avec le "
                              "détail fin de la photo quand la force est basse.")
        ref = ttk.Button(body, text="🧍 Partir d'une référence…", command=self._from_reference)
        ref.pack(fill="x", pady=(6, 0))
        Tooltip(ref, lambda: "Créer un nouveau personnage en gardant de la photo de référence ce que vous cochez : "
                             "la pose (toujours), la tenue (au pixel près ou réinterprétée), les cheveux, le "
                             "visage, le décor, la lumière. Image de départ, masque, force et prompt sont préparés "
                             "automatiquement ; il reste à décrire le nouveau personnage.")
        self.seg_model_var = tk.StringVar(value="")
        row = ttk.Frame(hidden_holder(self), style="Inner.TFrame")   # dans les préférences
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Modèle de détourage", style="Muted.TLabel").pack(side="left")
        ttk.Button(row, text="…", width=3, command=self._browse_seg_model).pack(side="right")
        self.seg_entry = ttk.Entry(row, textvariable=self.seg_model_var)
        self.seg_entry.pack(side="right", fill="x", expand=True, padx=(8, 6))
        self.tool_info = ttk.Label(body, text="", style="Muted.TLabel", justify="left",
                                   wraplength=SIDEBAR_WIDTH - 60)
        self.tool_info.pack(fill="x", pady=(4, 0))
        self.seg_model_var.trace_add("write", lambda *a: self._update_seg_status())
        self._update_seg_status()

    # --- détourage et collage ---
    def _seg_model(self, quiet=False):
        """Modèle de segmentation : celui indiqué, sinon le premier BiRefNet / ISNet trouvé dans les dossiers de
        modèles (ex. C:\\ai_models ou un sous-dossier segmentation / rembg)."""
        path = self.seg_model_var.get().strip()
        if path and Path(path).is_file():
            return path
        found = detourage.find_seg_model(find_models_dirs(self.app.t2i.transformer.get()))
        if found:
            self.seg_model_var.set(found)
            return found
        if not quiet:
            messagebox.showinfo(
                "Détourage", "Aucun modèle de détourage trouvé.\n\nTéléchargez l'un de ces fichiers (une seule fois) "
                "et placez-le dans votre dossier de modèles (ex. C:\\ai_models\\segmentation), ou indiquez-le avec "
                "« … » :\n\n• BiRefNet (meilleurs contours, ~900 Mo) :\n  BiRefNet-general-epoch_244.onnx\n"
                "• ISNet (plus léger, ~170 Mo) :\n  isnet-general-use.onnx\n\nTous deux sur "
                "github.com/danielgatis/rembg, page « Releases », version v0.0.0.")
        return None

    def _browse_seg_model(self):
        path = filedialog.askopenfilename(title="Modèle de détourage (.onnx)",
                                          filetypes=[("ONNX", "*.onnx"), ("Tous les fichiers", "*.*")])
        if path:
            self.seg_model_var.set(path)

    def _update_seg_status(self):
        if self._tool_busy:
            return
        path = self.seg_model_var.get().strip()
        if path and Path(path).is_file():
            self.tool_info.configure(text=f"Détourage : {Path(path).name} ({detourage.model_kind(path)})",
                                     foreground="")
        elif path:
            self.tool_info.configure(text="Détourage : fichier introuvable", foreground=DANGER)
        else:
            self.tool_info.configure(text="Détourage : modèle cherché au premier usage", foreground="")

    def _background(self, title, work, done):
        """Tâche longue (segmentation, montage, export) dans un fil séparé ; done(résultat) dans l'interface."""
        if self._tool_busy:
            messagebox.showinfo(title, "Une opération est déjà en cours.")
            return
        if self.app.is_busy():
            messagebox.showinfo(title, "Une génération est en cours : attendez qu'elle se termine.")
            return
        self._tool_busy = True
        jobs = queue.Queue()

        def run():
            try:
                jobs.put(("ok", work(lambda msg: jobs.put(("log", msg)))))
            except Exception as e:
                jobs.put(("log", traceback.format_exc()))
                jobs.put(("error", str(e)))

        self.tool_info.configure(text=f"{title}…", foreground=ACCENT)
        self.configure(cursor="watch")
        threading.Thread(target=run, daemon=True).start()

        def poll():
            try:
                while True:
                    kind, payload = jobs.get_nowait()
                    if kind == "log":
                        self.panel.write(payload)
                        self.tool_info.configure(text=payload.splitlines()[-1][:160] if payload else "")
                        continue
                    self._tool_busy = False
                    self.configure(cursor="")
                    if kind == "ok":
                        self.tool_info.configure(text=f"{title} : terminé", foreground="")
                        done(payload)
                    else:
                        self.tool_info.configure(text=f"{title} : erreur", foreground=DANGER)
                        messagebox.showerror(title, payload)
                    return
            except queue.Empty:
                pass
            self.after(100, poll)

        self.after(100, poll)

    def _open_mask_editor(self, initial, title=None, on_done=None):
        """Éditeur de masque sur une copie de travail (≤ 2048 px) : rapide même sur une photo de 40 Mpx ; le
        masque revient à la taille de l'image de départ."""
        work, factor = detourage.working_copy(self.source_image)
        start = initial.resize(work.size, Image.Resampling.BILINEAR) if initial is not None else None
        size = self.source_image.size

        def finished(mask, feather):
            if mask is not None and factor != 1.0:
                mask = mask.resize(size, Image.Resampling.BILINEAR)
            (on_done or self._set_mask)(mask, feather)

        editor = mask_editor.MaskEditor(self, work, start, self.mask_feather, on_done=finished,
                                        colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG))
        if title:
            editor.title(title)
        return editor

    def _detect_subject(self):
        if self.source_image is None:
            messagebox.showinfo("Détourage", "Choisissez d'abord une image de départ.")
            return
        model = self._seg_model()
        if not model:
            return
        path = self.source_path
        self._background("Détourage", lambda log: detourage.detect_subject(path, model, log), self._on_subject)

    def _on_subject(self, subject):
        def finished(mask, feather):
            if mask is None:
                return
            self._set_mask(mask, feather)
            self.mask_is_background = True
            self.denoise_var.set(1.0)   # nouveau fond : redessiné entièrement
            self._on_denoise()
            self._update_mask_info()

        self._open_mask_editor(ImageOps.invert(subject),
                               "Détourage — en rouge, le fond qui sera remplacé : corrigez au pinceau, puis Valider",
                               on_done=finished)

    def _export_cutout(self):
        if self.source_image is None:
            messagebox.showinfo("Exporter détouré", "Choisissez d'abord une image de départ.")
            return
        if self.mask_image is None:
            messagebox.showinfo("Exporter détouré", "Détourez d'abord le sujet (✂) ou peignez un masque.")
            return
        choice = CutoutDialog(self, keep_unmasked=self.mask_is_background).result
        if not choice:
            return
        subject = ImageOps.invert(self.mask_image) if choice["keep_unmasked"] else self.mask_image
        ext = ".png" if choice["background"] is None else ".jpg"
        out = filedialog.asksaveasfilename(
            title="Exporter détouré", defaultextension=ext,
            initialdir=Path(self.output_dir.get().strip() or IMAGES_DIR),
            initialfile=f"{Path(self.source_path).stem}_detoure{ext}",
            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif"), ("JPEG", "*.jpg")])
        if not out:
            return
        source = self.source_path
        self._background("Export détouré",
                         lambda log: detourage.export_cutout(source, subject, out, choice["background"]),
                         lambda path: messagebox.showinfo("Exporter détouré", f"Image enregistrée :\n{path}"))

    def _paste_from_photo(self):
        """1. portion à remplacer sur l'image de départ (destination) ; 2. photo source et portion à prendre ;
        3. calage automatique de la source sur la destination ; 4. réglage fin ; 5. montage pleine résolution."""
        if self.source_image is None:
            messagebox.showinfo("Portion d'une autre photo", "Choisissez d'abord la photo cible comme image de départ.")
            return
        target_work, _ = detourage.working_copy(self.source_image)
        initial = None
        if self.mask_image is not None and not self.mask_is_background:   # masque déjà peint : repris
            initial = self.mask_image.resize(target_work.size, Image.Resampling.BILINEAR)
        editor = mask_editor.MaskEditor(self, target_work, initial, 0,
                                        colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG),
                                        on_done=lambda mask, feather: self._choose_source_portion(target_work, mask))
        editor.title("1/3 Destination — peignez la portion de la personne à REMPLACER (torse, bras…), puis Valider. "
                     "Rien de peint : placement libre")

    def _choose_source_portion(self, target_work, destination):
        folder = Path(self.source_path).parent
        src = filedialog.askopenfilename(title="Photo source (la portion à prendre)", filetypes=IMAGE_TYPES,
                                         initialdir=folder)
        if not src:
            return
        try:
            work, _ = detourage.working_copy(detourage.open_rgb(src))
        except Exception as e:
            messagebox.showerror("Portion d'une autre photo", f"Impossible d'ouvrir la photo source :\n{e}")
            return

        def select(initial):
            editor = mask_editor.MaskEditor(
                self, work, initial, 0, colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG),
                on_done=lambda mask, feather: self._fit_portion(src, work, mask, target_work, destination)
                if mask is not None else None)
            editor.title("2/3 Source — peignez la portion à PRENDRE (la même partie du corps que sur la destination), "
                         "puis Valider")

        model = self._seg_model(quiet=True)
        if model and messagebox.askyesno("Portion d'une autre photo",
                                         "Partir du détourage automatique de la personne sur la photo source ?\n\n"
                                         "Vous gommerez ensuite ce qui ne fait pas partie de la portion (tête, "
                                         "jambes…)."):
            self._background("Détourage de la source", lambda log: detourage.segment_subject(work, model, log),
                             select)
        else:
            select(None)

    def _fit_portion(self, src, src_work, selection, target_work, destination):
        if destination is None:   # rien peint sur la destination : placement libre
            self._paste_place(src, src_work, selection)
            return

        def work(log):
            fit = portion_fit.fit_portions(selection, destination, soft=True, log=log)
            fitted = portion_fit.warp_portion(src_work, selection, 1.0, fit, destination, 1.0, target_work.size)
            # « Garder la forme » : même calage, sans déformation du contour ni découpe (vêtements)
            rigid = portion_fit.warp_portion(src_work, selection, 1.0, dict(fit, field=None), destination, 1.0,
                                             target_work.size, clip=False)
            return fit, fitted, rigid

        def done(result):
            fit, *variants = result
            options = {}
            for keep_shape, (part, (left, top)) in zip((False, True), variants):
                options[keep_shape] = (part, dict(cx=left + part.width / 2, cy=top + part.height / 2))
            part, start = options[False]
            paste_editor.PasteEditor(
                self, target_work, part, start=start, outline=destination, shape_options=options,
                colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG),
                title=f"3/3 Portion calée automatiquement (superposition {fit['iou_soft'] * 100:.0f} %) — en bleu, la "
                      "portion à recouvrir : ajustez si besoin, puis Valider",
                on_done=lambda p: self._fitted_build(src, selection, destination, fit, p) if p else None)

        self._background("Calage de la portion", work, done)

    def _fitted_build(self, src, selection, destination, fit, placement):
        target = self.source_path
        out_dir = Path(self.output_dir.get().strip() or IMAGES_DIR) / "montages"
        self._background("Montage pleine résolution",
                         lambda log: paste_editor.build_fitted_montage(target, src, selection, destination, fit,
                                                                       placement, out_dir,
                                                                       placement.get("harmonize", True), log=log,
                                                                       light=placement.get("light", "full"),
                                                                       keep_shape=placement.get("keep_shape", False)),
                         self._paste_done)

    def _paste_place(self, src, src_work, selection):
        try:
            part = paste_editor.cut_out(src_work, selection)
        except ValueError as e:
            messagebox.showinfo("Collage", str(e))
            return
        target_work, _ = detourage.working_copy(self.source_image)
        paste_editor.PasteEditor(self, target_work, part, colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG),
                                 on_done=lambda p: self._paste_build(src, selection, p) if p else None)

    def _paste_build(self, src, selection, placement):
        target = self.source_path
        out_dir = Path(self.output_dir.get().strip() or IMAGES_DIR) / "montages"
        self._background("Montage pleine résolution",
                         lambda log: paste_editor.build_montage(target, src, selection, placement, out_dir,
                                                                placement.get("harmonize", True),
                                                                light=placement.get("light", "relative")),
                         self._paste_done)

    def _paste_done(self, result):
        path, seam, zones = (tuple(result) + (None,))[:3]
        if not self.load_source(path):
            return
        self._set_mask(seam, 20)
        self.mask_is_background = False
        self.denoise_var.set(0.42)   # force unique (sans zones) : lumière, peau et couture refaites, forme gardée
        self._on_denoise()
        self._set_strength_zones(zones)
        self._update_mask_info()
        if zones is not None:
            text = ("Montage prêt : il est maintenant l'image de départ, la zone est masquée, avec une force "
                    "variable : cœur de la partie collée peu redessiné, bords et ombres autour raccordés.\n\n"
                    "Décrivez dans le prompt la scène telle qu'elle doit être (la partie collée dans la lumière "
                    "de la photo), puis « Transformer l'image ». Encore « collé » : montez Bords ou Cœur ; "
                    "partie trop changée : baissez Cœur.")
        else:
            text = ("Montage prêt : il est maintenant l'image de départ, la jonction est masquée et la force "
                    "réglée à 0,42.\n\nDécrivez la zone dans le prompt (peau, lumière de la photo), puis "
                    "« Transformer l'image ». Force 0,35 : forme gardée ; 0,5 : raccord plus naturel.")
        messagebox.showinfo("Collage", text)

    # --- partir d'une référence ---
    def _from_reference(self):
        path = filedialog.askopenfilename(title="Photo de référence (pose, tenue, décor…)", filetypes=IMAGE_TYPES,
                                          initialdir=Path(self.source_path).parent if self.source_path else None)
        if not path:
            return
        parsing = reference.find_parsing_model(find_models_dirs(self.app.t2i.transformer.get()))
        seg = self._seg_model(quiet=True)

        def work(log):
            work_img, _ = detourage.working_copy(detourage.open_rgb(path))
            if parsing:
                groups = reference.groups_from_labels(reference.parse_person(work_img, parsing, log))
                if seg:   # silhouette plus précise (cheveux, bords) que celle du découpage en zones
                    groups["person"] = detourage.segment_subject(work_img, seg, log).point(
                        lambda v: 255 if v > 127 else 0)
                note = "Zones détectées automatiquement : vérifiez-les (couleurs à gauche), corrigez si besoin."
            elif seg:
                groups = reference.groups_from_subject(detourage.segment_subject(work_img, seg, log))
                note = ("Modèle de vêtements absent : silhouette seule. Pour garder la tenue, les cheveux ou le "
                        "visage, peignez la zone avec « ✎ Peindre ».")
            else:
                groups = reference.groups_from_subject(Image.new("L", work_img.size, 0))
                note = ("Aucun modèle de découpage : peignez au moins « Personne entière » (et les zones à garder) "
                        "avec « ✎ Peindre ».")
            return work_img, groups, note

        def done(result):
            work_img, groups, note = result
            ok, vlm_note = reference.vlm_available()
            reference.ReferenceDialog(self, work_img, groups, f"{note}  ·  Description : {vlm_note}",
                                      on_done=lambda r: self._reference_prepare(path, r),
                                      open_editor=self._zone_editor,
                                      colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG))

        self._background("Analyse de la référence", work, done)

    def _zone_editor(self, parent, image, mask, title, done):
        editor = mask_editor.MaskEditor(parent, image, mask if mask.getbbox() else None, 0,
                                        on_done=lambda m, feather: done(m),
                                        colors=dict(BG=BG, ACCENT=ACCENT, PLAYER_BG=PLAYER_BG))
        editor.title(title)

    def _reference_prepare(self, path, choice):
        out_dir = Path(self.output_dir.get().strip() or IMAGES_DIR) / "references"
        keep = choice["keep"]

        def work(log):
            image = detourage.open_rgb(path)
            log(f"Préparation de l'image de départ ({image.width}×{image.height}) : {reference.summary(keep)}")
            prepared, mask, denoise = reference.prepare(image, choice["groups"], keep)
            desc, warn = None, None
            if choice["describe"]:
                try:
                    desc = reference.describe(image, keep, choice["vlm"], log)
                except Exception as e:   # Ollama absent, modèle sans vision… : le prompt reste à compléter
                    warn = str(e)
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"reference_{time.strftime('%Y%m%d-%H%M%S')}.png"
            prepared.save(out, compress_level=4)
            return str(out), mask, denoise, reference.compose_prompt(choice["character"], keep, desc), warn

        def done(result):
            out, mask, denoise, prompt, warn = result
            if not self.load_source(out):
                return
            self.colorize_var.set(False)   # mannequin gris : surtout pas de colorisation de dessin
            if mask is not None:
                self._set_mask(mask, 12)
            else:
                self._clear_mask()
            self.mask_is_background = False
            self.denoise_var.set(denoise)
            self._on_denoise()
            self._update_mask_info()
            self.prompt.delete("1.0", "end")
            self.prompt.insert("1.0", prompt)
            messagebox.showinfo(
                "Partir d'une référence",
                f"Image de départ préparée — gardé : {reference.summary(keep)}.\nForce {denoise:.2f}"
                + (", zone redessinée masquée." if mask is not None else ", sans masque.")
                + "\n\nVérifiez le prompt (nouveau personnage), puis « Transformer l'image »."
                + (f"\n\nDescription automatique indisponible : {warn}" if warn else ""))

        self._background("Préparation de la référence", work, done)

    def _update_mask_info(self):
        if self.mask_image is None:
            return
        covered = np.asarray(self.mask_image.resize((256, 256))).mean() / 255 * 100
        what = ("fond à remplacer" if self.mask_is_background else
                "collage, force variable" if self._variable_active() else "zone redessinée")
        self.mask_info.configure(text=f"Masque actif : {covered:.0f} % de l'image ({what}), fondu "
                                      f"{self.mask_feather} px", foreground=ACCENT)

    def _export_full_res(self):
        if not self.last_image or not Path(self.last_image).is_file():
            messagebox.showinfo("Pleine résolution", "Aucun résultat pour l'instant.")
            return
        job = self.result_jobs.get(str(self.last_image))
        if job is None:
            if not self.source_path or not messagebox.askyesno(
                    "Pleine résolution", "Ce résultat n'a pas été généré dans cette session : utiliser l'image de "
                                         "départ et le masque actuels pour la recomposition ?"):
                return
            job = dict(source=self.source_path, mask=self.mask_image,
                       feather=self.mask_feather, denoise=float(self.denoise_var.get()))
        if not Path(job["source"]).is_file():
            messagebox.showerror("Pleine résolution", f"Image de départ introuvable :\n{job['source']}")
            return
        result = self._save_retouch(quiet=True) or self.last_image   # avec la retouche de couleurs éventuelle
        detail = job["denoise"] <= 0.65
        out = filedialog.asksaveasfilename(
            title="Résultat en pleine résolution", defaultextension=".png",
            initialdir=Path(self.output_dir.get().strip() or IMAGES_DIR),
            initialfile=f"{Path(self.last_image).stem}_pleine_resolution.png",
            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif"), ("JPEG", "*.jpg")])
        if not out:
            return
        self._background(
            "Recomposition pleine résolution",
            lambda log: detourage.upscale_merge(job["source"], result, out, job["mask"], job["feather"], detail, log),
            lambda path: messagebox.showinfo(
                "Pleine résolution", f"Image enregistrée :\n{path}\n\n"
                + ("Détail fin de la photo conservé dans la zone (force basse)." if detail else
                   "Force haute : zone redessinée librement, agrandie sans transfert de détail.")))

    # ------------------------------------------------------------- actions
    def _update_denoise_label(self):
        value = float(self.denoise_var.get())
        values = self._variable_values() if self._variable_active() else None
        if values:
            self.denoise_label.configure(text="variable {:.2f} · {:.2f} · {:.2f}".format(*values).replace(".", ","))
            return
        if self._is_sdxl():
            hint = ("affinage (conseillé)" if value <= 0.4 else "visage et détails modifiés" if value < 0.7
                    else "image largement redessinée" if value < 0.95 else "image de départ IGNORÉE")
        elif self.mask_image is not None:
            hint = ("zone : changement léger" if value < 0.9 else "zone redessinée (conseillé)")
        else:
            hint = ("retouche" if value < 0.8 else "proche du dessin" if value < 0.87
                    else "dessin → photo" if value < 0.95 else "très libre, ressemblance réduite")
        self.denoise_label.configure(text=f"{value:.2f} · {hint}")

    def _output_size(self):
        if not self.source_path:
            return None
        return fit_init_size(self.source_path, I2I_SIZES.get(self.size_var.get(), 1024))

    def _update_source_info(self):
        if not self.source_image:
            return
        w, h = self.source_image.size
        out = self._output_size()
        self.source_info.configure(text=f"{Path(self.source_path).name} · {w}×{h} → {out[0]}×{out[1]}  ·  "
                                        "cliquez pour changer")

    def clear_inputs(self, quiet=False):
        """Retire l'image de départ (et son masque). Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        if self._tool_busy:   # détourage, collage ou référence en cours sur l'image de départ
            if not quiet:
                messagebox.showinfo("Image de départ", "Un outil travaille sur l'image de départ : attendez qu'il "
                                                       "ait fini.")
            return False
        showing_source = self.base_image is None or self.compare_var.get()
        self._clear_mask(update=False)
        self.source_path = self.source_image = None
        self._source_photo = None
        reset_drop(self.source_label, "Cliquez pour choisir un dessin\n\nPNG, JPG, WEBP", 50)
        self.source_info.configure(text="")
        self.compare_var.set(False)
        if self.base_image is None:
            self.viewer.clear()
        elif showing_source:   # l'original était affiché (« Voir l'original ») : retour au résultat
            self._update_retouch_preview()
        return True

    def clear_output(self, quiet=False):
        if not super().clear_output(quiet):
            return False
        self._view_before = None
        self.compare_var.set(False)
        if self.source_image is not None:   # l'image de départ revient à l'écran
            self.viewer.show(self.source_image)
        return True

    def _browse_source(self):
        folder = Path(self.source_path).parent if self.source_path else ROOT / "inputs"
        path = filedialog.askopenfilename(title="Image de départ", filetypes=IMAGE_TYPES, initialdir=folder)
        if path:
            self.load_source(path)

    def load_source(self, path, quiet=False):
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{e}")
            return False
        if str(path) != self.source_path:
            self._clear_mask(update=False)
        self.source_path, self.source_image = str(path), image
        if not quiet:  # dessin en noir et blanc : colorisation proposée d'office
            self.colorize_var.set(is_grayscale(image))
        self._update_source_thumb()
        self.source_label.pack_configure(ipady=0)
        self._update_source_info()
        if self.compare_var.get() or self.base_image is None:
            self.viewer.show(image)
        return True

    # --- retouche par zone ---
    def _update_source_thumb(self):
        thumb = self.source_image.copy()
        thumb.thumbnail((SIDEBAR_WIDTH - 50, 260), Image.Resampling.LANCZOS)  # avant le masque : photos de 40 Mpx
        if self.mask_image is not None:  # zone masquée en rouge sur la vignette
            red = Image.blend(thumb, Image.new("RGB", thumb.size, (255, 40, 60)), 0.5)
            thumb = Image.composite(red, thumb, self.mask_image.resize(thumb.size, Image.Resampling.BILINEAR))
        self._source_photo = ImageTk.PhotoImage(thumb)
        self.source_label.configure(image=self._source_photo, text="")

    def _edit_mask(self):
        if self.source_image is None:
            messagebox.showinfo("Masque", "Choisissez d'abord une image de départ.")
            return
        self._open_mask_editor(self.mask_image)

    def _set_mask(self, mask, feather, save=True):
        if mask is None:
            self._clear_mask()
            return
        first = self.mask_image is None
        if getattr(self, "strength_zones", None) is not None:   # masque changé : force unique
            self._set_strength_zones(None)
        self.mask_image, self.mask_feather = mask, int(feather)
        if save:  # enregistré à côté des images, pour la génération et pour le retrouver au prochain lancement
            folder = Path(self.output_dir.get().strip() or IMAGES_DIR) / "masques"
            folder.mkdir(parents=True, exist_ok=True)
            self.mask_path = str(folder / f"{Path(self.source_path).stem}_masque.png")
            mask.save(self.mask_path)
        if first and save and float(self.denoise_var.get()) < 0.95:
            self.denoise_var.set(0.95)  # dans la zone, la force doit être haute (couleurs et formes résistent)
        self.clear_mask_btn.configure(state="normal")
        self._update_mask_info()
        self._update_source_thumb()
        self._update_denoise_label()

    def _clear_mask(self, update=True):
        if getattr(self, "strength_zones", None) is not None:
            self._set_strength_zones(None)
        self.mask_image = self.mask_path = None
        self.mask_is_background = False
        if hasattr(self, "mask_info"):
            self.mask_info.configure(text="")
            self.clear_mask_btn.configure(state="disabled")
        if update and self.source_image is not None:
            self._update_source_thumb()
            self._update_denoise_label()

    def _use_result_as_source(self):
        if not self.last_image or not Path(self.last_image).is_file():
            messagebox.showinfo("Image → Image", "Aucun résultat pour l'instant.")
            return
        path = self._save_retouch(quiet=True) or self.last_image  # avec la retouche de couleurs éventuelle
        self.load_source(path)

    def _use_last_t2i(self):
        path = self.app.t2i.last_image
        if path and Path(path).is_file():
            self.load_source(path)
        else:
            messagebox.showinfo("Texte → Image", "Aucune image générée pour l'instant dans « ② Texte → Image ».")

    def _photo_prompt(self):
        current = self.prompt.get("1.0", "end").strip()
        if current and not messagebox.askyesno("Prompt", "Remplacer le prompt et le prompt négatif par ceux du "
                                                         "modèle « dessin → photo » ?\n(Ctrl+Z dans les zones de "
                                                         "texte pour annuler)\n\nAjoutez ensuite la description de "
                                                         "la personne (morphologie, origine, cheveux, barbe, tenue)."):
            return
        for widget, text in ((self.prompt, DRAWING_TO_PHOTO_PROMPT), (self.negative, DRAWING_NEGATIVE)):
            widget.edit_separator()
            widget.delete("1.0", "end")
            widget.insert("1.0", text)

    def receive_t2i_prompt(self, prompt):
        """Prompt envoyé avec l'image par « Vers ④ » de l'onglet ② ; confirmation s'il remplace un prompt écrit
        ici (pas pour le prompt « dessin → photo » de départ)."""
        current = self.prompt.get("1.0", "end").strip()
        if not prompt or prompt_parts.same(current, prompt, "chroma"):
            return
        if current and current != DRAWING_TO_PHOTO_PROMPT and not messagebox.askyesno(
                "Prompt de l'image", "Remplacer le prompt de l'onglet « ④ Image → Image » par celui de l'image "
                                     "(« ② Texte → Image ») ?\n(Ctrl+Z dans la zone de texte pour annuler)",
                parent=self.winfo_toplevel()):
            return
        self.prompt.edit_separator()
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", prompt)
        self.prompt.edit_separator()

    def _copy_t2i_prompt(self):
        source = prompt_for_transfer(self.app.t2i.prompt)
        if not source:
            messagebox.showinfo("Prompt", "Le prompt de l'onglet « ② Texte → Image » est vide.")
            return
        self.prompt.edit_separator()
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", source)

    def _toggle_compare(self):
        if self.compare_var.get() and self.source_image is not None:
            self.viewer.show(self.source_image)
        elif self.base_image is not None:
            self._update_retouch_preview()

    def _show_image(self, path, quiet=False):
        self.compare_var.set(False)
        if not quiet and self._pending_job and path:   # résultat de la génération qui vient de finir
            self.result_jobs[str(path)] = self._pending_job
            self._pending_job = None
            for key in list(self.result_jobs)[:-30]:   # 30 derniers résultats gardés
                del self.result_jobs[key]
        super()._show_image(path, quiet)

    def _finish(self, ok, status):
        self._pending_job = None
        before, self._view_before = self._view_before, None
        if ok is not True and before == "source" and self.source_image is not None:
            # annulée / erreur : retour à l'image de départ, comme avant la génération
            self.panel.finish(ok, status)
            self.generate_btn.configure(state="normal", text=self.GENERATE_TEXT, style="Accent.TButton")
            self.viewer.show(self.source_image)
            if self.base_image is not None:
                self.compare_var.set(True)   # « Voir l'original » : cohérent avec ce qui est affiché
            return
        super()._finish(ok, status)

    def _extra_settings(self):
        if not self.source_path or not Path(self.source_path).is_file():
            raise ValueError("Choisissez d'abord une image de départ.")
        width, height = self._output_size()
        mask = self.mask_path if self.mask_image is not None and self.mask_path else None
        detourage.release()   # VRAM du modèle de détourage rendue avant Chroma
        # vue avant la génération : l'image de départ (rien généré, ou « Voir l'original ») ou un résultat
        self._view_before = ("source" if self.base_image is None or self.compare_var.get() or not self.last_image
                             else "result")
        denoise = round(float(self.denoise_var.get()), 2)
        strength_map = None
        if mask and self._variable_active():   # collage : carte de force (cœur, bords, ombres)
            values = self._variable_values()
            if values is None:
                raise ValueError("Force variable : valeurs de Cœur, Bords et Ombres invalides.")
            denoise = round(max(values), 2)
            strength_map = str(Path(mask).with_name(Path(mask).stem + "_force.png"))
            paste_editor.strength_map(self.strength_zones, *values).save(strength_map)
        self._pending_job = dict(source=self.source_path, mask=self.mask_image if mask else None,
                                 feather=self.mask_feather, denoise=denoise)
        return dict(init_image=self.source_path, denoise=denoise,
                    width=width, height=height, colorize=bool(self.colorize_var.get()) and not mask,
                    mask=mask, feather=self.mask_feather, strength_map=strength_map)

    # --------------------------------------------------------- persistance
    def _vars(self):
        variables = super()._vars()
        for key in ("format", "width", "height", "text_encoder", "vae", "base_dir", "output_dir"):
            variables.pop(key)  # pas de format ici ; encodeur, VAE et dossiers enregistrés par l'onglet ②
        variables.update(size=self.size_var, denoise=self.denoise_var, same_model=self.same_model,
                         colorize=self.colorize_var, seg_model=self.seg_model_var, variable=self.variable_var,
                         force_core=self.core_var, force_edge=self.edge_var, force_shadow=self.shadow_var)
        return variables

    def get_state(self):
        state = super().get_state()
        state["source"] = self.source_path
        state["mask"] = self.mask_path if self.mask_image is not None else None
        state["mask_feather"] = self.mask_feather
        state["mask_is_background"] = self.mask_is_background
        state["zones"] = self.zones_path if self.strength_zones is not None else None
        state["strength"] = "bruit-exact"  # sens de « denoise » depuis la correction du calcul de la force
        return state

    def set_state(self, state, hint=None):
        state = dict(state)
        if state.get("strength") != "bruit-exact":  # force enregistrée avec l'ancien calcul : sens différent
            state.pop("denoise", None)
        state.setdefault("negative_prompt", DRAWING_NEGATIVE)
        state.setdefault("prompt", DRAWING_TO_PHOTO_PROMPT)
        super().set_state(state, hint)
        self._sync_model()
        self._update_denoise_label()
        self._update_seg_status()
        if state.get("source") and Path(state["source"]).is_file():
            self.load_source(state["source"], quiet=True)
            if state.get("mask") and Path(state["mask"]).is_file():
                try:
                    self._set_mask(Image.open(state["mask"]).convert("L"), state.get("mask_feather", 16), save=False)
                    self.mask_path = state["mask"]
                    self.mask_is_background = bool(state.get("mask_is_background"))
                    if state.get("zones") and Path(state["zones"]).is_file():   # collage : force variable
                        with Image.open(state["zones"]) as zones:
                            self._set_strength_zones(zones.convert("RGB"), save=False)
                        self.zones_path = state["zones"]
                    self._update_mask_info()
                except OSError:
                    pass


class CutoutDialog(tk.Toplevel):
    """Choix du fond et du sens du masque pour « Exporter détouré ». result : dict ou None (annulé)."""

    BACKGROUNDS = {"Transparent (PNG)": None, "Noir": (0, 0, 0), "Blanc": (255, 255, 255),
                   "Gris neutre (18 %)": (119, 119, 119)}

    def __init__(self, parent, keep_unmasked=True):
        super().__init__(parent)
        self.title("Exporter détouré")
        self.configure(bg=BG)
        self.transient(parent.winfo_toplevel())
        self.resizable(False, False)
        self.result = None
        self.colour = (40, 40, 40)
        body = ttk.Frame(self, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Fond de l'image exportée").pack(anchor="w", pady=(0, 6))
        self.choice = tk.StringVar(value="Transparent (PNG)")
        for label in list(self.BACKGROUNDS) + ["Couleur au choix…"]:
            ttk.Radiobutton(body, text=label, value=label, variable=self.choice).pack(anchor="w")
        self.keep = tk.BooleanVar(value=keep_unmasked)
        ttk.Checkbutton(body, text="Garder la zone NON masquée (le masque couvre le fond)",
                        variable=self.keep).pack(anchor="w", pady=(12, 0))
        ttk.Label(body, text="Décoché : la zone masquée (en rouge) est gardée.", style="Muted.TLabel").pack(
            anchor="w")
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(16, 0))
        ttk.Button(buttons, text="Exporter", style="Accent.TButton", command=self._ok).pack(side="right")
        ttk.Button(buttons, text="Annuler", command=self.destroy).pack(side="right", padx=(0, 8))
        self.bind("<Escape>", lambda e: self.destroy())
        center_window(self)
        self.grab_set()
        self.wait_window()

    def _ok(self):
        label = self.choice.get()
        if label == "Couleur au choix…":
            rgb, _ = colorchooser.askcolor(color="#282828", parent=self, title="Couleur du fond")
            if not rgb:
                return
            background = tuple(int(v) for v in rgb)
        else:
            background = self.BACKGROUNDS[label]
        self.result = dict(background=background, keep_unmasked=bool(self.keep.get()))
        self.destroy()


class RegionDialog(tk.Toplevel):
    """Sélection d'une zone rectangulaire d'une image (glisser pour tracer ; glisser dedans pour déplacer ; coins
    pour redimensionner). result : (x1, y1, x2, y2) en pixels de l'image d'origine, ou None (annulé)."""

    HANDLE = 6     # demi-taille des poignées de coin (px écran)
    MIN_SIZE = 32  # taille minimale de la zone (px image)

    def __init__(self, parent, image, box=None, title="Sélectionner une zone", hint=""):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=CARD)
        self.transient(parent.winfo_toplevel())
        self.result = None
        self.image = image
        max_w = int(self.winfo_screenwidth() * 0.85)
        max_h = int(self.winfo_screenheight() * 0.85) - 130
        self.scale = min(max_w / image.width, max_h / image.height, 1.0)
        dw, dh = max(1, round(image.width * self.scale)), max(1, round(image.height * self.scale))
        self.size = (dw, dh)

        body = ttk.Frame(self, padding=14, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        if hint:
            ttk.Label(body, text=hint, style="Muted.TLabel", justify="left").pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(body, width=dw, height=dh, highlightthickness=0, bg="black", cursor="crosshair")
        self.canvas.pack()
        self.photo = ImageTk.PhotoImage(image.resize((dw, dh), Image.Resampling.LANCZOS))
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.shades = [self.canvas.create_rectangle(0, 0, 0, 0, fill="black", stipple="gray50", width=0,
                                                    state="hidden") for _ in range(4)]
        self.frame = self.canvas.create_rectangle(0, 0, 0, 0, outline=ACCENT, width=2, state="hidden")
        self.handles = [self.canvas.create_rectangle(0, 0, 0, 0, fill=ACCENT, outline="white", state="hidden")
                        for _ in range(4)]
        self.rect = None   # zone en coordonnées écran [x1, y1, x2, y2]
        if box:
            x1, y1, x2, y2 = box
            self.rect = [x1 * self.scale, y1 * self.scale, x2 * self.scale, y2 * self.scale]

        bottom = ttk.Frame(body, style="Inner.TFrame")
        bottom.pack(fill="x", pady=(10, 0))
        self.info = ttk.Label(bottom, text="", style="Muted.TLabel")
        self.info.pack(side="left")
        self.ok_btn = ttk.Button(bottom, text="Utiliser cette zone", style="Accent.TButton", command=self._ok)
        self.ok_btn.pack(side="right")
        ttk.Button(bottom, text="Annuler", command=self.destroy).pack(side="right", padx=(0, 8))
        ttk.Button(bottom, text="Tout effacer", command=self._clear).pack(side="right", padx=(0, 8))

        self.drag = None
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Double-Button-1>", lambda e: self._ok())
        self.canvas.bind("<Motion>", self._hover)
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self._redraw()
        center_window(self)
        self.grab_set()
        self.focus_set()
        self.wait_window()

    # ----------------------------------------------------------- géométrie
    def _clamp(self, x, y):
        return min(max(x, 0), self.size[0]), min(max(y, 0), self.size[1])

    def _corners(self):
        x1, y1, x2, y2 = self.rect
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    def _hit(self, x, y):
        """« corner » (n°), « move » ou None selon l'endroit cliqué."""
        if not self.rect:
            return None
        for i, (cx, cy) in enumerate(self._corners()):
            if abs(x - cx) <= self.HANDLE + 3 and abs(y - cy) <= self.HANDLE + 3:
                return ("corner", i)
        x1, y1, x2, y2 = self._normalized()
        if x1 < x < x2 and y1 < y < y2:
            return ("move", None)
        return None

    def _normalized(self):
        x1, y1, x2, y2 = self.rect
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

    def _box(self):
        """Zone en pixels de l'image d'origine."""
        x1, y1, x2, y2 = self._normalized()
        s, (w, h) = self.scale, self.image.size
        return (max(0, round(x1 / s)), max(0, round(y1 / s)), min(w, round(x2 / s)), min(h, round(y2 / s)))

    # ---------------------------------------------------------- événements
    def _hover(self, event):
        hit = self._hit(event.x, event.y)
        cursor = "crosshair"
        if hit and hit[0] == "corner":
            cursor = "size_nw_se" if hit[1] in (0, 2) else "size_ne_sw"
        elif hit:
            cursor = "fleur"
        try:
            self.canvas.configure(cursor=cursor)
        except tk.TclError:   # curseurs propres à Windows absents ailleurs
            self.canvas.configure(cursor="crosshair" if not hit else "fleur")

    def _press(self, event):
        x, y = self._clamp(event.x, event.y)
        hit = self._hit(x, y)
        if hit and hit[0] == "corner":
            self.rect = list(self._normalized())
            self.drag = ("corner", hit[1])
        elif hit:
            self.rect = list(self._normalized())
            self.drag = ("move", (x, y, list(self.rect)))
        else:
            self.previous = self.rect          # rendue si ce n'était qu'un simple clic
            self.rect = [x, y, x, y]
            self.drag = ("corner", 2)
        self._redraw()

    def _motion(self, event):
        if not self.drag or not self.rect:
            return
        x, y = self._clamp(event.x, event.y)
        kind, data = self.drag
        if kind == "corner":
            xi, yi = ((0, 1), (2, 1), (2, 3), (0, 3))[data]
            self.rect[xi], self.rect[yi] = x, y
        else:
            x0, y0, start = data
            w, h = start[2] - start[0], start[3] - start[1]
            nx = min(max(start[0] + x - x0, 0), self.size[0] - w)
            ny = min(max(start[1] + y - y0, 0), self.size[1] - h)
            self.rect = [nx, ny, nx + w, ny + h]
        self._redraw()

    def _release(self, _event):
        self.drag = None
        if self.rect:
            self.rect = list(self._normalized())
            if self.rect[2] - self.rect[0] < 4 or self.rect[3] - self.rect[1] < 4:   # simple clic : zone gardée
                self.rect = getattr(self, "previous", None)
        self._redraw()

    def _clear(self):
        self.rect = None
        self._redraw()

    def _redraw(self):
        dw, dh = self.size
        items = self.shades + [self.frame] + self.handles
        if not self.rect:
            for item in items:
                self.canvas.itemconfigure(item, state="hidden")
            self.info.configure(text="Tracez la zone à la souris.")
            self.ok_btn.configure(state="disabled")
            return
        x1, y1, x2, y2 = self._normalized()
        for item, coords in zip(self.shades, ((0, 0, dw, y1), (0, y2, dw, dh), (0, y1, x1, y2), (x2, y1, dw, y2))):
            self.canvas.coords(item, *coords)
        self.canvas.coords(self.frame, x1, y1, x2, y2)
        h = self.HANDLE
        for item, (cx, cy) in zip(self.handles, ((x1, y1), (x2, y1), (x2, y2), (x1, y2))):
            self.canvas.coords(item, cx - h, cy - h, cx + h, cy + h)
        for item in items:
            self.canvas.itemconfigure(item, state="normal")
        bx1, by1, bx2, by2 = self._box()
        w, h = bx2 - bx1, by2 - by1
        small = w < self.MIN_SIZE or h < self.MIN_SIZE
        self.info.configure(text=f"Zone : {w}×{h} px" + ("  — trop petite" if small else "")
                                 + "   ·   Entrée ou double-clic : valider")
        self.ok_btn.configure(state="disabled" if small else "normal")

    def _ok(self):
        if not self.rect:
            return
        x1, y1, x2, y2 = self._box()
        if x2 - x1 < self.MIN_SIZE or y2 - y1 < self.MIN_SIZE:
            return
        self.result = (x1, y1, x2, y2)
        self.destroy()


class FaceSwapTab(ttk.Frame):
    """Onglet Face swap : remplace un visage d'une image (générée ou non) par celui d'une autre image.
    InsightFace (détection, empreinte) + inswapper_128 + GFPGAN, modèles du dossier face_swap ; voir
    face_swap_engine.py. Le résultat s'envoie vers la vidéo ou vers l'onglet Image → Image."""

    THUMB = (SIDEBAR_WIDTH - 50, 220)

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.events = queue.Queue()
        self.worker = None
        self.source_path = self.target_path = self.last_image = None
        # source : photo d'origine, zone choisie (x1, y1, x2, y2) ou None = image entière ; source_path est le
        # fichier réellement envoyé au moteur (la photo, ou la zone découpée dans un fichier temporaire)
        self.source_full = self.source_image = self.source_roi = None
        self.target_image = self.result_image = None
        self.faces = []
        # Plusieurs visages sur une image : chaque résultat devient l'image à modifier (si « Enchaîner »), on clique
        # le visage suivant dans l'aperçu. replaced : cadres des visages déjà remplacés ; history : retours arrière ;
        # origin : image de départ de la série (« Voir l'original »).
        self.replaced, self.history = [], []
        self.origin_path = self.origin_image = None
        self.paned, left, self.swap_btn, canvas, right = split_panes(self, "Remplacer le visage", self._swap)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_preview(right)
        self._poll_job = self.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _image_card(self, left, title, hint, browse, extra_buttons=(), clear=None):
        outer, body = card(left, title)
        outer.pack(fill="x", pady=(0, 14))
        if clear:
            clear_button(outer, clear, "Retirer cette image (le fichier reste sur le disque).")
        label = ttk.Label(body, style="Drop.TLabel", cursor="hand2", text=hint)
        label.pack(fill="x", ipady=40)
        label.bind("<Button-1>", lambda e: browse())
        info = ttk.Label(body, text="", style="Muted.TLabel")
        info.pack(fill="x", pady=(8, 0))
        for text, command in extra_buttons:
            ttk.Button(body, text=text, command=command).pack(fill="x", pady=(6, 0))
        return body, label, info

    def _build_sidebar(self, left):
        body, self.source_label, self.source_info = self._image_card(
            left, "Visage à mettre (source)", "Cliquez pour choisir la photo du visage\n\nun visage net, de face",
            self._browse_source, clear=self.clear_source)
        roi = ttk.Frame(body, style="Inner.TFrame")
        roi.pack(fill="x", pady=(6, 0))
        roi.columnconfigure((0, 1), weight=1, uniform="roi")
        self.roi_btn = ttk.Button(roi, text="⬚  Sélectionner une zone…", command=self._select_source_roi,
                                  state="disabled")
        self.roi_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        Tooltip(self.roi_btn, lambda: "Encadrer une partie de la photo, qui devient la source : par exemple une "
                                      "personne dans une photo de groupe (le visage le plus grand de la source est "
                                      "toujours celui utilisé). Encadrez toute la tête, avec un peu de marge.")
        self.full_btn = ttk.Button(roi, text="⤺  Image entière", command=lambda: self._set_source_roi(None),
                                   state="disabled")
        self.full_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        Tooltip(self.full_btn, lambda: "Revenir à la photo entière comme source (la zone choisie est oubliée).")
        body, self.target_label, self.target_info = self._image_card(
            left, "Image à modifier (cible)", "Cliquez pour choisir l'image\n\nou reprenez un résultat ci-dessous",
            self._browse_target,
            (("↳  Dernière image de ② Texte → Image", lambda: self._use_tab_image(self.app.t2i)),
             ("↳  Dernier résultat de ④ Image → Image", lambda: self._use_tab_image(self.app.i2i)),
             ("↳  Continuer sur le résultat affiché", self._continue_on_result)),
            clear=self.clear_target)
        ttk.Label(body, text="Visage à remplacer : cliquez-le dans l'aperçu, ou choisissez", style="Muted.TLabel",
                  wraplength=SIDEBAR_WIDTH - 60, justify="left").pack(anchor="w", pady=(10, 3))
        self.face_var = tk.StringVar(value="n° 1 (le plus grand)")
        self.face_combo = ttk.Combobox(body, textvariable=self.face_var, state="readonly",
                                       values=["n° 1 (le plus grand)"])
        self.face_combo.pack(fill="x")
        self.face_combo.bind("<<ComboboxSelected>>", lambda e: self._show_target())
        self.chain_var = tk.BooleanVar(value=True)
        chain = ttk.Checkbutton(body, variable=self.chain_var,
                                text="Enchaîner : le résultat devient l'image à modifier")
        chain.pack(anchor="w", pady=(10, 0))
        Tooltip(chain, lambda: "Pour remplacer plusieurs visages d'une même image : après chaque remplacement, "
                               "l'image modifiée revient à gauche, ses visages sont recherchés à nouveau, et vous "
                               "cliquez le suivant dans l'aperçu (changez la photo du visage ou sa zone si besoin). "
                               "Les visages déjà remplacés sont marqués ✓.")
        self.undo_btn = ttk.Button(body, text="↶  Annuler le dernier remplacement", command=self._undo,
                                   state="disabled")
        self.undo_btn.pack(fill="x", pady=(6, 0))
        Tooltip(self.undo_btn, lambda: "Revient à l'image d'avant le dernier remplacement de la série (le fichier "
                                       "produit reste sur le disque).")

        outer, body = card(left, "Réglages")
        outer.pack(fill="x", pady=(0, 14))
        body.columnconfigure(1, weight=1)
        self.restore_var = tk.DoubleVar(value=0.7)
        self.blend_var = tk.DoubleVar(value=1.0)
        self.color_var = tk.BooleanVar(value=True)
        self.det_var = tk.StringVar(value="640")
        self.value_labels = {}
        for row, (key, label, var, tip) in enumerate((
                ("restore", "Restauration (GFPGAN)", self.restore_var,
                 "Netteté du nouveau visage : inswapper produit un visage de 128 px, GFPGAN lui redonne du détail. "
                 "0 = aucun, 1 = plein (peut lisser la peau)."),
                ("blend", "Intensité du remplacement", self.blend_var,
                 "1 = nouveau visage plein ; plus bas, mêlé au visage d'origine (traits intermédiaires)."))):
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=row * 2, column=0, sticky="w", pady=(0, 2))
            value = ttk.Label(body, text="", style="Muted.TLabel")
            value.grid(row=row * 2, column=1, sticky="e")
            scale = ttk.Scale(body, from_=0, to=1, variable=var, command=lambda v: self._update_labels())
            scale.grid(row=row * 2 + 1, column=0, columnspan=2, sticky="ew", pady=(0, 10))
            Tooltip(scale, lambda t=tip: t)
            self.value_labels[key] = (value, var)
        ttk.Checkbutton(body, text="Accorder la couleur du visage à la lumière de la scène",
                        variable=self.color_var).grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="Taille de détection", style="Muted.TLabel").grid(row=5, column=0, sticky="w",
                                                                              pady=(10, 2))
        det = ttk.Combobox(body, textvariable=self.det_var, values=["640", "1024"], state="readonly", width=8)
        det.grid(row=5, column=1, sticky="e", pady=(10, 2))
        Tooltip(det, lambda: "1024 : trouve les petits visages (personnage lointain), un peu plus lent.")
        self._update_labels()

        outer, body = card(left, "Modèles (dossier face_swap)")
        outer.pack(fill="x", pady=(0, 14))
        self.detector_dir = tk.StringVar(value=str(face_swap_engine.DEFAULT_DETECTOR_DIR))
        self.swapper_path = tk.StringVar(value=str(face_swap_engine.DEFAULT_SWAPPER))
        self.gfpgan_path = tk.StringVar(value=str(face_swap_engine.DEFAULT_GFPGAN))
        prefs_summary(body, self.app, "faceswap",
                      lambda: f"{short_path(self.swapper_path.get())} · {short_path(self.gfpgan_path.get())}",
                      (self.swapper_path, self.gfpgan_path), button="⚙ Chemins…")
        self.models_status = ttk.Label(body, text="", style="Muted.TLabel", justify="left",
                                       wraplength=SIDEBAR_WIDTH - 60)
        self.models_status.pack(anchor="w")
        self.download_bar = DownloadButton(body, self.app, "③ Face swap", self._download_needs, self._check_models)
        for var in (self.detector_dir, self.swapper_path, self.gfpgan_path):
            var.trace_add("write", lambda *a: self._check_models())
        self._check_models()

    def _build_preview(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Aperçu", style="CardTitle.TLabel").pack(side="left")
        self.send_btn = ttk.Button(head, text="Envoyer vers ⑤ Image → Vidéo  →", style="Accent.TButton",
                                   command=self._send_to_i2v, state="disabled")
        self.send_btn.pack(side="right")
        self.to_i2i_btn = ttk.Button(head, text="Vers ④ Image → Image", command=self._send_to_i2i, state="disabled")
        self.to_i2i_btn.pack(side="right", padx=8)
        Tooltip(self.to_i2i_btn, lambda: "Retoucher le résultat (retouche par zone, dessin → photo…)")
        ttk.Button(head, text="Dossier", command=self._open_folder).pack(side="right")
        self.compare_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(head, text="Voir l'original", variable=self.compare_var,
                        command=self._refresh_view).pack(side="right", padx=10)
        self.viewer = ImageViewer(body, "Choisissez la photo du visage et l'image à modifier,\n"
                                        "cliquez le visage à remplacer, puis « Remplacer le visage »\n\n"
                                        "(double-clic : plein écran)")
        self.viewer.pack(fill="both", expand=True)
        preview_clear_button(self.viewer, self.clear_output)
        preview_trash_button(self.viewer, self.delete_output)
        self.history = PreviewHistory(self.viewer, self, self._history_files, lambda: self.last_image,
                                      self._history_show, trash=self.delete_output)
        self.viewer.screen.bind("<Button-1>", self._click_face)
        self.viewer.screen.bind("<Motion>", self._hover_face)
        self.status = ttk.Label(body, text="", style="Muted.TLabel")
        self.status.pack(anchor="w", pady=(10, 0))

    def _update_labels(self):
        for value, var in self.value_labels.values():
            value.configure(text=f"{float(var.get()):.2f}")

    # ----------------------------------------------------------- réglages
    def settings(self):
        index = max(0, self.face_combo.current())
        return face_swap_engine.SwapSettings(
            source=self.source_path, target=self.target_path, face_index=index,
            restore=round(float(self.restore_var.get()), 2), blend_mask=round(float(self.blend_var.get()), 2),
            color_match=bool(self.color_var.get()), detector_dir=self.detector_dir.get().strip() or None,
            swapper=self.swapper_path.get().strip() or None, gfpgan=self.gfpgan_path.get().strip() or None,
            det_size=int(self.det_var.get()))

    def _check_models(self):
        s = face_swap_engine.SwapSettings(source="", target="", detector_dir=self.detector_dir.get().strip() or None,
                                          swapper=self.swapper_path.get().strip() or None,
                                          gfpgan=self.gfpgan_path.get().strip() or None)
        missing = face_swap_engine.check_models(s)
        self.models_status.configure(text=("✗ " + "\n".join(missing)) if missing else "✓ Tous les modèles sont présents",
                                     foreground=DANGER if missing else SUCCESS)
        if getattr(self, "download_bar", None):
            self.download_bar.refresh()

    def _download_needs(self):
        needs = []
        det = Path(self.detector_dir.get().strip() or face_swap_engine.DEFAULT_DETECTOR_DIR)
        if any(not (det / f).is_file() for f in ("det_10g.onnx", "w600k_r50.onnx")):
            needs.append(downloads.Need("Détection + empreinte des visages", [downloads.BUFFALO_L],
                                        target=lambda s, r, d=det: d, apply=setter(self.detector_dir)))
        for title, var, default, source in (
                ("Remplacement du visage", self.swapper_path, face_swap_engine.DEFAULT_SWAPPER, downloads.INSWAPPER),
                ("Restauration du visage", self.gfpgan_path, face_swap_engine.DEFAULT_GFPGAN, downloads.GFPGAN)):
            path = Path(var.get().strip() or default)
            if not path.is_file():
                needs.append(downloads.Need(title, [source], target=lambda s, r, p=path: p, apply=setter(var)))
        return needs

    def _browse_file(self, var, types):
        current = Path(var.get())
        path = filedialog.askopenfilename(filetypes=types + [("Tous les fichiers", "*.*")],
                                          initialdir=current.parent if current.parent.is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))

    def _browse_dir(self, var):
        path = filedialog.askdirectory(initialdir=var.get() if Path(var.get()).is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))

    # -------------------------------------------------------------- images
    def _thumb(self, label, path):
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{e}")
            return None
        self._show_thumb(label, image)
        return image

    def _show_thumb(self, label, image):
        thumb = image.copy()
        thumb.thumbnail(self.THUMB, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(thumb)
        label.configure(image=photo, text="")
        label.image = photo
        label.pack_configure(ipady=0)

    SOURCE_HINT = "Cliquez pour choisir la photo du visage\n\nun visage net, de face"
    TARGET_HINT = "Cliquez pour choisir l'image\n\nou reprenez un résultat ci-dessous"

    def clear_source(self, quiet=False):
        """Retire la photo du visage (source). Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.source_full = self.source_image = self.source_roi = self.source_path = None
        reset_drop(self.source_label, self.SOURCE_HINT, 40)
        self.source_info.configure(text="")
        for button in (self.roi_btn, self.full_btn):
            button.configure(state="disabled")
        return True

    def clear_target(self, quiet=False):
        """Retire l'image à modifier (cible). Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.target_path = self.target_image = None
        self.faces = []
        self._reset_series()
        self.face_combo.configure(values=["n° 1 (le plus grand)"])
        self.face_var.set("n° 1 (le plus grand)")
        reset_drop(self.target_label, self.TARGET_HINT, 40)
        self.target_info.configure(text="")
        self.compare_var.set(False)
        if self.result_image is None:
            self.viewer.clear()
        return True

    def clear_inputs(self, quiet=False):
        return self.clear_source(quiet) and self.clear_target(quiet=True)

    def delete_output(self):
        """« 🗑 » : supprime du disque le résultat affiché, après confirmation."""
        app = self.app
        uses = [(getattr(app, "image_path", None), "d'image de départ dans ⑤"),
                (getattr(getattr(app, "i2i", None), "source_path", None), "d'image de départ dans ④")]
        delete_generated(self, [self.last_image], "l'image", self.clear_output, [], uses)

    def clear_output(self, quiet=False):
        """Vide le résultat affiché ; la cible revient à l'écran. Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.result_image = self.last_image = None
        self.compare_var.set(False)
        self.status.configure(text="")
        for button in (self.send_btn, self.to_i2i_btn):
            button.configure(state="disabled")
        if self.target_image is not None:
            self._show_target()
        else:
            self.viewer.clear()
        return True

    def _browse_source(self):
        path = filedialog.askopenfilename(title="Photo du visage", filetypes=IMAGE_TYPES,
                                          initialdir=Path(self.source_full).parent if self.source_full else ROOT)
        if path:
            self.load_source(path)

    def load_source(self, path, quiet=False, roi=None):
        image = self._thumb(self.source_label, path)
        if image is None:
            return
        self.source_full, self.source_image = str(path), image
        self.roi_btn.configure(state="normal")
        self._set_source_roi(roi)

    def _select_source_roi(self):
        if self.source_image is None:
            return
        dialog = RegionDialog(self, self.source_image, box=self.source_roi, title="Zone de la photo source",
                              hint="Encadrez la personne dont le visage sera utilisé : toute la tête, avec un peu "
                                   "de marge.\nGlisser : tracer · glisser dans la zone : déplacer · coins : "
                                   "redimensionner")
        if dialog.result:
            self._set_source_roi(dialog.result)

    def _set_source_roi(self, box):
        """Zone de la photo source utilisée comme source (None : image entière). La zone est découpée en pleine
        résolution dans un fichier temporaire, envoyé au moteur à la place de la photo."""
        image, name = self.source_image, Path(self.source_full).name
        if box:
            x1, y1, x2, y2 = (int(v) for v in box)
            x1, y1 = max(0, min(x1, image.width - 1)), max(0, min(y1, image.height - 1))
            x2, y2 = max(x1 + 1, min(x2, image.width)), max(y1 + 1, min(y2, image.height))
            box = (x1, y1, x2, y2)
        if not box or box == (0, 0, image.width, image.height):
            self.source_roi, self.source_path = None, self.source_full
            self._show_thumb(self.source_label, image)
            self.source_info.configure(text=f"{name} · {image.width}×{image.height}")
            self.full_btn.configure(state="disabled")
            return
        crop = image.crop(box)
        folder = Path(tempfile.gettempdir()) / "emaki_faceswap"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / f"source_zone_{Path(self.source_full).stem}_{x1}_{y1}_{x2}_{y2}.png"
            crop.save(out)
        except OSError as e:
            messagebox.showerror("Face swap", f"Impossible d'enregistrer la zone :\n{e}")
            return
        self.source_roi, self.source_path = box, str(out)
        self._show_thumb(self.source_label, crop)
        self.source_info.configure(text=f"Zone {crop.width}×{crop.height} de {name} "
                                        f"(entière : {image.width}×{image.height})")
        self.full_btn.configure(state="normal")

    def _browse_target(self):
        path = filedialog.askopenfilename(title="Image à modifier", filetypes=IMAGE_TYPES,
                                          initialdir=Path(self.target_path).parent if self.target_path else IMAGES_DIR)
        if path:
            self.load_target(path)

    def load_target(self, path, quiet=False, chained=False):
        """Image à modifier. chained : image produite par le remplacement précédent (la série continue) ;
        sinon, nouvelle image : nouvelle série."""
        image = self._thumb(self.target_label, path)
        if image is None:
            return
        if not chained:
            self._reset_series()
            self.origin_path, self.origin_image = str(path), image
        self.target_path, self.target_image = str(path), image
        self.faces = []
        self.result_image = None
        self.compare_var.set(False)
        self.target_info.configure(text=f"{Path(path).name} · {image.width}×{image.height} · recherche des visages…")
        self._show_target()
        self._detect_faces()

    # ---------------------------------------------------- plusieurs visages
    def _reset_series(self):
        self.replaced, self.history = [], []
        self.origin_path = self.origin_image = None
        if hasattr(self, "undo_btn"):
            self.undo_btn.configure(state="disabled")

    @staticmethod
    def _overlap(a, b):
        """Recouvrement (IoU) de deux cadres (x1, y1, x2, y2)."""
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def _is_replaced(self, face):
        box = [float(v) for v in face.bbox]
        return any(self._overlap(box, r) > 0.35 for r in self.replaced)

    def _face_names(self):
        return [f"n° {i + 1}" + (" (le plus grand)" if i == 0 else "") + (" ✓ remplacé" if self._is_replaced(f) else "")
                for i, f in enumerate(self.faces)]

    def _face_at(self, event):
        """Indice du visage sous la souris dans l'aperçu (le plus petit cadre qui contient le point), ou None."""
        if not self.faces or self.target_image is None or self.viewer.image is None:
            return None
        if self.result_image is not None and not self.compare_var.get():
            return None   # le résultat est affiché : pas de cadres
        point = self.viewer.image_xy(event.x, event.y)
        if point is None:
            return None
        x, y = point
        hits = [(float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])), i) for i, f in enumerate(self.faces)
                if f.bbox[0] <= x <= f.bbox[2] and f.bbox[1] <= y <= f.bbox[3]]
        return min(hits)[1] if hits else None

    def _hover_face(self, event):
        self.viewer.screen.configure(cursor="hand2" if self._face_at(event) is not None else "")

    def _click_face(self, event):
        index = self._face_at(event)
        if index is None:
            return
        self.face_combo.current(index)
        self._show_target()
        face = self.faces[index]
        self.status.configure(text=f"Visage n° {index + 1} choisi" + (" (déjà remplacé)" if self._is_replaced(face)
                                                                    else "") + " : « Remplacer le visage ».",
                              foreground=MUTED)

    def _continue_on_result(self):
        """Le résultat affiché devient l'image à modifier (même série) : on clique ensuite le visage suivant."""
        if not (self.last_image and Path(self.last_image).is_file()):
            messagebox.showinfo("Face swap", "Pas encore de résultat dans cet onglet.")
            return
        if self.last_image == self.target_path:
            return
        last = getattr(self, "_last_swap", None)   # (résultat, cadre du visage remplacé) du dernier remplacement
        self._chain_to(self.last_image, last[1] if last and last[0] == self.last_image else None)

    def _chain_to(self, path, bbox):
        """La série continue sur `path` (image produite) ; bbox : cadre du visage qui vient d'être remplacé."""
        self.history.append((self.target_path, list(self.replaced)))
        if self.origin_path is None:
            self.origin_path, self.origin_image = self.target_path, self.target_image
        if bbox is not None:
            self.replaced.append([float(v) for v in bbox])
        self.load_target(path, chained=True)
        self.undo_btn.configure(state="normal")

    def _undo(self):
        if not self.history or (self.worker and self.worker.is_alive()):
            return
        path, replaced = self.history.pop()
        if not (path and Path(path).is_file()):
            messagebox.showwarning("Face swap", "L'image d'avant ce remplacement n'existe plus sur le disque.")
            return
        self.replaced = replaced
        self.load_target(path, chained=True)
        self.last_image = path
        self.undo_btn.configure(state="normal" if self.history else "disabled")
        self.status.configure(text="Dernier remplacement annulé.", foreground=MUTED)

    def _use_tab_image(self, tab):
        path = tab.last_image
        if path and Path(path).is_file():
            self.load_target(path)
        else:
            messagebox.showinfo("Face swap", "Cet onglet n'a pas encore d'image.")

    def _detect_faces(self):
        """Visages de l'image cible, cherchés en arrière-plan (chargement des modèles la 1re fois)."""
        if self.worker and self.worker.is_alive():
            return
        settings, path = self.settings(), self.target_path

        def run():
            try:
                self.events.put(("faces", (path, face_swap_engine.detect_faces(path, settings))))
            except Exception as e:
                self.events.put(("faces_error", str(e)))

        threading.Thread(target=run, daemon=True).start()

    def _show_target(self):
        """Image cible avec les visages trouvés numérotés (le visage choisi en couleur d'accent)."""
        if self.target_image is None or (self.result_image is not None and not self.compare_var.get()):
            return
        if self.compare_var.get() and self.origin_image is not None and self.history:
            self.viewer.show(self.origin_image)   # « Voir l'original » : l'image de départ de la série
            return
        image = self.target_image.copy()
        if self.faces:
            draw = ImageDraw.Draw(image)
            chosen = max(0, self.face_combo.current())
            width = max(2, image.width // 300)
            size = max(16, min(image.width, image.height) // 40)
            font = None
            for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    font = ImageFont.truetype(name, size)
                    break
                except OSError:
                    pass
            font = font or ImageFont.load_default()
            for i, face in enumerate(self.faces):
                x1, y1, x2, y2 = [float(v) for v in face.bbox]
                done = self._is_replaced(face)
                color = ACCENT if i == chosen else (SUCCESS if done else "#9a9ca0")
                draw.rectangle((x1, y1, x2, y2), outline=color, width=width * (2 if i == chosen else 1))
                # étiquette lisible : numéro sur fond de couleur, coche dessinée si le visage est déjà remplacé
                tw = draw.textlength(str(i + 1), font=font)
                pad = size // 4
                lw = tw + 2 * pad + (size if done else 0)
                ly = y1 - size - 2 * pad if y1 - size - 2 * pad >= 0 else y1
                draw.rectangle((x1, ly, x1 + lw, ly + size + 2 * pad), fill=color)
                draw.text((x1 + pad, ly + pad // 2), str(i + 1), fill="white", font=font)
                if done:
                    cx = x1 + tw + 2 * pad
                    draw.line([(cx + size * 0.1, ly + pad + size * 0.55), (cx + size * 0.4, ly + pad + size * 0.85),
                               (cx + size * 0.85, ly + pad + size * 0.15)], fill="white", width=max(2, size // 7))
        self.viewer.show(image)

    def _refresh_view(self):
        if self.compare_var.get() or self.result_image is None:
            self._show_target()
        else:
            self.viewer.show(self.result_image)

    # ------------------------------------------------------------ actions
    def _swap(self):
        if self.worker and self.worker.is_alive():
            return
        if self.app.is_busy():
            return
        if not self.source_path or not self.target_path:
            messagebox.showwarning("Face swap", "Choisissez la photo du visage (source) et l'image à modifier.")
            return
        settings = self.settings()
        missing = face_swap_engine.check_models(settings)
        if missing:
            messagebox.showwarning("Face swap", "Modèle introuvable :\n" + "\n".join(missing))
            return
        self.swap_btn.configure(state="disabled", text="Remplacement en cours…")
        self.status.configure(text="Chargement des modèles et remplacement…", foreground=MUTED)
        self.app._save_state()

        def run():
            t0 = time.time()
            try:
                logs = []
                _, path, info = face_swap_engine.swap(settings, log=logs.append)
                self.events.put(("done", (path, info, time.time() - t0)))
            except Exception as e:
                traceback.print_exc()
                self.events.put(("error", str(e)))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "faces":
                    path, faces = payload
                    if path != self.target_path:
                        continue
                    self.faces = faces
                    names = self._face_names()
                    self.face_combo.configure(values=names or ["aucun visage trouvé"])
                    todo = [i for i, f in enumerate(faces) if not self._is_replaced(f)]
                    self.face_combo.current(todo[0] if todo else 0)
                    image = self.target_image
                    done = len(faces) - len(todo)
                    self.target_info.configure(text=f"{Path(path).name} · {image.width}×{image.height} · "
                                                    f"{len(faces)} visage(s)" + (f", {done} remplacé(s)" if done
                                                                                else ""))
                    self._show_target()
                    if self.history:
                        note, self._swap_note = getattr(self, "_swap_note", ""), ""
                        hint = ("tous les visages trouvés sont remplacés." if not todo else
                                "cliquez le visage suivant dans l'aperçu (changez la photo du visage ou sa zone si "
                                "besoin), puis « Remplacer le visage ».")
                        self.status.configure(text=(note + "\n→ " + hint) if note else hint[0].upper() + hint[1:],
                                              foreground=SUCCESS if note else MUTED)
                elif kind == "faces_error" and self.target_path:   # cible vidée entre-temps : rien à dire
                    self.target_info.configure(text=f"Recherche des visages impossible : {payload}")
                elif kind == "done":
                    path, info, duration = payload
                    self.swap_btn.configure(state="normal", text="Remplacer le visage")
                    self._show_result(path)
                    self._last_swap = (path, info.get("bbox"))
                    if self.chain_var.get():   # la série continue sur l'image modifiée
                        if self.worker:
                            self.worker.join(1)
                        self._chain_to(path, info.get("bbox"))
                    sim = info.get("similarity")
                    text = (f"Visage remplacé en {duration:.1f} s · {Path(path).name}" if self.chain_var.get()
                            else f"Terminé en {duration:.1f} s · {Path(path).name}")
                    if sim is not None:
                        text += f" · ressemblance avec la source {sim:.2f}" + (" (bonne)" if sim >= 0.5 else
                                                                               " (faible : visage peu reconnu)")
                    self.status.configure(text=text, foreground=SUCCESS)
                    self._swap_note = text if self.chain_var.get() else ""
                elif kind == "error":
                    self.swap_btn.configure(state="normal", text="Remplacer le visage")
                    self.status.configure(text=f"Erreur : {payload}", foreground=DANGER)
                    if self.source_roi and "source" in payload:
                        payload += ("\n\nLa source est une zone de la photo : agrandissez-la pour encadrer toute "
                                    "la tête avec un peu de marge, ou revenez à l'image entière.")
                    messagebox.showerror("Face swap", payload)
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll)

    def _show_result(self, path, quiet=False):
        try:
            self.result_image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception:
            return
        self.last_image = str(path)
        self.compare_var.set(False)
        self.viewer.show(self.result_image)
        for button in (self.send_btn, self.to_i2i_btn):
            button.configure(state="normal")

    def _history_files(self):
        """« ← → » : résultats du face swap (dossier outputs/faceswap)."""
        return list_outputs(face_swap_engine.OUTPUT_DIR, IMAGE_EXTS)

    def _history_show(self, path):
        """« ← → » : affiche le résultat chargé (la cible reste celle choisie) ; False si illisible."""
        self._show_result(path)
        if self.last_image != str(path):
            messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{Path(path).name}",
                                 parent=self.winfo_toplevel())
            return False
        self.status.configure(text=Path(path).name, foreground=MUTED)
        return True

    def _send_to_i2v(self):
        if self.last_image and Path(self.last_image).is_file():
            self.app.use_as_start_image(self.last_image)

    def _send_to_i2i(self):
        if self.last_image and Path(self.last_image).is_file():
            self.app.i2i.load_source(self.last_image)
            self.app.notebook.select(self.app.i2i)

    def _open_folder(self):
        folder = face_swap_engine.OUTPUT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)

    # --------------------------------------------------------- persistance
    def _vars(self):
        return {"restore": self.restore_var, "blend": self.blend_var, "color_match": self.color_var,
                "chain": self.chain_var,
                "det_size": self.det_var, "detector_dir": self.detector_dir, "swapper": self.swapper_path,
                "gfpgan": self.gfpgan_path}

    def get_state(self):
        state = {key: var.get() for key, var in self._vars().items()}
        state.update(source=self.source_full, source_roi=list(self.source_roi) if self.source_roi else None,
                     target=self.target_path, last_image=self.last_image)
        return state

    def set_state(self, state):
        for key, var in self._vars().items():
            if state.get(key) not in (None, ""):
                try:
                    var.set(state[key])
                except tk.TclError:
                    pass
        self._update_labels()
        if state.get("source") and Path(state["source"]).is_file():
            roi = state.get("source_roi")
            self.load_source(state["source"], roi=roi if isinstance(roi, list) and len(roi) == 4 else None)
        if state.get("target") and Path(state["target"]).is_file():
            self.load_target(state["target"])
        if state.get("last_image") and Path(state["last_image"]).is_file():
            self.after(400, lambda: self._show_result(state["last_image"]))

    def close(self):
        self.after_cancel(self._poll_job)


# ---------------------------------------------------------------------------
# Téléchargement des modèles manquants
# ---------------------------------------------------------------------------


def file_ok(var):
    path = var.get().strip()
    return bool(path) and Path(path).is_file()


def setter(var, then=None):
    """Fonction qui place le chemin téléchargé dans le champ `var` (puis appelle `then`)."""
    def apply(path):
        var.set(str(path))
        if then:
            then()
    return apply


def bundle_missing(source, folder):
    """True si un fichier du groupe (configs) manque dans `folder`."""
    return any(not (Path(folder) / rel).is_file() for _, rel in source.files)


class DownloadButton:
    """Bouton « Télécharger les modèles manquants » d'une carte de modèles : visible seulement quand un composant
    obligatoire manque et que le téléchargeur sait le récupérer. `needs()` renvoie la liste des downloads.Need."""

    def __init__(self, parent, app, title, needs, on_done):
        self.app, self.title, self.needs, self.on_done = app, title, needs, on_done
        self.frame = ttk.Frame(parent, style="Inner.TFrame")
        ttk.Button(self.frame, text="⬇  Télécharger les modèles manquants…", style="Accent.TButton",
                   command=self.open).pack(fill="x")
        self.info = ttk.Label(self.frame, text="", style="Muted.TLabel")
        self.info.pack(anchor="w", pady=(4, 0))
        self.shown = False

    def _current(self):
        try:
            return self.needs()
        except Exception:
            traceback.print_exc()
            return []

    def refresh(self):
        needs = [n for n in self._current() if not n.optional]
        if needs:
            size = sum(n.source.size for n in needs)
            self.info.configure(text=f"{len(needs)} élément(s) manquant(s) · environ {downloads.fmt_size(size)}")
            if not self.shown:
                self.frame.pack(fill="x", pady=(10, 0))
        elif self.shown:
            self.frame.pack_forget()
        self.shown = bool(needs)

    def open(self):
        needs = self._current()
        if needs:
            DownloadDialog(self.app, self.title, needs, self.on_done)


class DownloadDialog:
    """Liste des modèles à télécharger, avec leur taille, leur dossier de destination et l'espace disque ;
    puis téléchargement (un fichier à la fois, reprise possible) et mise à jour des chemins de l'onglet."""

    def __init__(self, app, title, needs, on_done):
        self.app, self.needs, self.on_done = app, needs, on_done
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self.win, body = modal(app, f"Télécharger les modèles — {title}")
        self.win.protocol("WM_DELETE_WINDOW", self._close)
        self.win.bind("<Escape>", lambda e: self._close())
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Modèles manquants", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(body, text="Rangés comme dans ComfyUI (diffusion_models, text_encoders, vae, loras…) dans le "
                             "dossier des modèles ; les configs vont dans le dossier d'Emaki. Un téléchargement "
                             "interrompu reprend là où il s'était arrêté.",
                  style="Muted.TLabel", wraplength=720, justify="left").grid(row=1, column=0, sticky="w", pady=(2, 10))

        self.root_var = tk.StringVar(value=str(app.models_root()))
        row = 2
        if any(n.uses_models_root() for n in needs):
            ttk.Label(body, text="Dossier des modèles", style="Muted.TLabel").grid(row=row, column=0, sticky="w")
            line = ttk.Frame(body, style="Inner.TFrame")
            line.grid(row=row + 1, column=0, sticky="ew", pady=(2, 10))
            ttk.Entry(line, textvariable=self.root_var).pack(side="left", fill="x", expand=True)
            ttk.Button(line, text="…", width=3, command=self._browse_root).pack(side="left", padx=(6, 0))
            self.root_var.trace_add("write", lambda *a: self._update())
            row += 2

        table = ttk.Frame(body, style="Inner.TFrame")
        table.grid(row=row, column=0, sticky="ew")
        table.columnconfigure(1, weight=1)
        self.rows = []
        for i, need in enumerate(needs):
            enabled = tk.BooleanVar(value=need.enabled)
            check = ttk.Checkbutton(table, variable=enabled, command=self._update)
            check.grid(row=i * 2, column=0, sticky="nw", padx=(0, 6), pady=(6, 0))
            head = ttk.Frame(table, style="Inner.TFrame")
            head.grid(row=i * 2, column=1, sticky="ew", pady=(6, 0))
            title_text = need.title + ("  (facultatif)" if need.optional else "")
            ttk.Label(head, text=title_text, style="TLabel").pack(side="left")
            choice = tk.StringVar(value=need.source.label)
            if len(need.choices) > 1:
                combo = ttk.Combobox(head, textvariable=choice, state="readonly", width=34,
                                     values=[s.label for s in need.choices])
                combo.pack(side="left", padx=(10, 0))
                combo.bind("<<ComboboxSelected>>", lambda e: self._update())
            else:
                ttk.Label(head, text="· " + need.source.label, style="Muted.TLabel").pack(side="left", padx=(6, 0))
            size = ttk.Label(head, text="", style="TLabel", font=("Segoe UI Semibold", 10))
            size.pack(side="right")
            detail = ttk.Label(table, text="", style="Muted.TLabel", wraplength=700, justify="left")
            detail.grid(row=i * 2 + 1, column=1, sticky="w")
            self.rows.append(dict(need=need, enabled=enabled, choice=choice, size=size, detail=detail, check=check))

        tk.Frame(body, height=1, bg=BORDER).grid(row=row + 1, column=0, sticky="ew", pady=12)
        self.disk_label = ttk.Label(body, text="", style="TLabel", justify="left", wraplength=720)
        self.disk_label.grid(row=row + 2, column=0, sticky="w")

        # Progression (affichée pendant le téléchargement)
        self.progress_box = ttk.Frame(body, style="Inner.TFrame")
        self.progress_box.grid(row=row + 3, column=0, sticky="ew", pady=(12, 0))
        self.progress_box.columnconfigure(0, weight=1)
        self.current_label = ttk.Label(self.progress_box, text="", style="Muted.TLabel")
        self.current_label.grid(row=0, column=0, sticky="w")
        self.current_bar = ttk.Progressbar(self.progress_box, maximum=1.0, style="Horizontal.TProgressbar")
        self.current_bar.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.total_label = ttk.Label(self.progress_box, text="", style="Muted.TLabel")
        self.total_label.grid(row=2, column=0, sticky="w")
        self.total_bar = ttk.Progressbar(self.progress_box, maximum=1.0, style="Horizontal.TProgressbar")
        self.total_bar.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.progress_box.grid_remove()

        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.grid(row=row + 4, column=0, sticky="ew", pady=(16, 0))
        self.go_btn = ttk.Button(buttons, text="Télécharger", style="Accent.TButton", command=self._start)
        self.go_btn.pack(side="right")
        self.close_btn = ttk.Button(buttons, text="Fermer", command=self._close)
        self.close_btn.pack(side="right", padx=8)

        self._update()
        show_modal(self.win, app)
        # Tailles exactes demandées au serveur en arrière-plan (celles du catalogue s'affichent d'abord).
        sources = [s for n in needs for s in n.choices]
        threading.Thread(target=self._refresh_sizes, args=(sources,), daemon=True).start()
        self._poll_job = self.win.after(100, self._poll)

    # -- affichage
    def _browse_root(self):
        path = filedialog.askdirectory(title="Dossier des modèles (organisé comme ComfyUI/models)",
                                       initialdir=self.root_var.get() if Path(self.root_var.get()).is_dir() else ROOT,
                                       parent=self.win)
        if path:
            self.root_var.set(str(Path(path)))

    def _selected(self):
        """[(need, destination)] des lignes cochées ; met à jour le choix de chaque besoin."""
        root = self.root_var.get().strip() or str(MODELS_DIR)
        items = []
        for r in self.rows:
            need = r["need"]
            labels = [s.label for s in need.choices]
            if r["choice"].get() in labels:
                need.choice = labels.index(r["choice"].get())
            need.enabled = bool(r["enabled"].get())
            r["dest"] = need.destination(root)
            if need.enabled:
                items.append((need, r["dest"]))
        return items

    def _update(self):
        items = self._selected()
        plan = downloads.Plan(items)
        for r in self.rows:
            need = r["need"]
            remaining = plan.remaining(need, r["dest"])
            size = downloads.fmt_size(need.source.size)
            if remaining < need.source.size:
                size += f"  (reste {downloads.fmt_size(remaining)})"
            r["size"].configure(text=size, foreground=TEXT if need.enabled else MUTED)
            detail = f"→ {r['dest']}"
            if need.source.note:
                detail += f"\n{need.source.note}"
            r["detail"].configure(text=detail)
        lines, blocked = [], False
        total = sum(plan.remaining(n, d) for n, d in items)
        for disk in plan.by_disk().values():
            text = (f"{disk['label']} : {downloads.fmt_size(disk['free'])} libres, {downloads.fmt_size(disk['needed'])} "
                    f"à télécharger")
            if disk["status"] == "insufficient":
                text = f"✗ {text} : il manque {downloads.fmt_size(-disk['after'])}. Libérez de la place ou choisissez " \
                       f"un autre dossier des modèles."
                blocked = True
            elif disk["status"] == "low":
                text = f"⚠ {text} : il ne restera que {downloads.fmt_size(disk['after'])}."
            else:
                text = f"✓ {text} : il restera {downloads.fmt_size(disk['after'])}."
            lines.append((text, disk["status"]))
        worst = "insufficient" if blocked else ("low" if any(s == "low" for _, s in lines) else "ok")
        self.disk_label.configure(text="\n".join(t for t, _ in lines) or "Rien à télécharger.",
                                  foreground={"insufficient": DANGER, "low": WARNING, "ok": SUCCESS}[worst])
        running = self.worker is not None and self.worker.is_alive()
        if not running:
            self.go_btn.configure(text=f"Télécharger ({downloads.fmt_size(total)})" if items else "Télécharger",
                                  state="normal" if items and not blocked else "disabled")

    # -- tailles
    def _refresh_sizes(self, sources):
        downloads.refresh_sizes(sources, stop=self.cancel.is_set)
        self.events.put(("sizes", None))

    # -- téléchargement
    def _start(self):
        items = self._selected()
        if not items:
            return
        for r in self.rows:
            r["check"].configure(state="disabled")
        if any(n.uses_models_root() for n, _ in items):  # dossier retenu pour les prochains téléchargements
            self.app.models_root_var.set(self.root_var.get().strip())
        self.cancel.clear()
        self.go_btn.configure(state="disabled", text="Téléchargement…")
        self.close_btn.configure(text="Arrêter")
        self.progress_box.grid()
        self.total_size = sum(downloads.Plan().remaining(n, d) or 1 for n, d in items)
        self.done_before, self.t0, self.received = 0, time.time(), 0
        self.worker = threading.Thread(target=self._run, args=(items,), daemon=True)
        self.worker.start()

    def _run(self, items):
        base = 0
        for k, (need, dest) in enumerate(items, 1):
            start = downloads.Plan().remaining(need, dest)
            already = need.source.size - start

            def progress(done, total, k=k, need=need, base=base, already=already):
                self.events.put(("progress", (k, len(items), need.source.label, done, total, base + done - already)))

            try:
                path = downloads.fetch(need, dest, progress=progress, cancel=self.cancel,
                                       log=lambda m: self.events.put(("log", m)))
            except downloads.Cancelled:
                self.events.put(("cancelled", None))
                return
            except Exception as e:
                traceback.print_exc()
                self.events.put(("error", f"{need.source.label} : {e}"))
                return
            self.events.put(("item_done", (need, path)))
            base += start
        self.events.put(("done", None))

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "sizes":
                    if not (self.worker and self.worker.is_alive()):
                        self._update()
                elif kind == "progress":
                    k, n, label, done, total, overall = payload
                    self.current_bar["value"] = done / total if total else 0
                    self.current_label.configure(text=f"{k}/{n} · {label} : {downloads.fmt_size(done)} / "
                                                      f"{downloads.fmt_size(total or 0)}")
                    elapsed = max(time.time() - self.t0, 1e-3)
                    speed = max(overall, 0) / elapsed
                    left = (self.total_size - overall) / speed if speed > 0 else None
                    self.total_bar["value"] = min(1.0, overall / self.total_size)
                    self.total_label.configure(
                        text=f"Total : {downloads.fmt_size(max(overall, 0))} / {downloads.fmt_size(self.total_size)}"
                             f" · {downloads.fmt_size(speed)}/s" + (f" · reste ≈ {fmt_duration(left)}" if left else ""))
                elif kind == "item_done":
                    need, path = payload
                    if need.apply:
                        need.apply(path)
                elif kind == "done":
                    self._finish("✓ Téléchargement terminé : les chemins de l'onglet ont été mis à jour.", SUCCESS)
                elif kind == "cancelled":
                    self._finish("Téléchargement arrêté. Il reprendra là où il s'est arrêté au prochain essai.",
                                 WARNING)
                elif kind == "error":
                    self._finish(f"✗ {payload}\nVérifiez la connexion (ou le proxy), puis relancez : le "
                                 f"téléchargement reprendra là où il s'est arrêté.", DANGER)
        except queue.Empty:
            pass
        if self.win.winfo_exists():
            self._poll_job = self.win.after(150, self._poll)

    def _finish(self, text, color):
        self.current_label.configure(text=text, foreground=color)
        self.close_btn.configure(text="Fermer")
        self.go_btn.configure(state="disabled", text="Télécharger")
        if self.on_done:
            self.on_done()

    def _close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Téléchargement en cours", "Arrêter le téléchargement ?\n\nIl reprendra là "
                                       "où il s'est arrêté au prochain essai.", parent=self.win):
                return
            self.cancel.set()
            return  # la fenêtre reste ouverte jusqu'à l'arrêt effectif (message « arrêté »)
        self.cancel.set()
        self.win.destroy()


# ---------------------------------------------------------------------------
# Onglet ⑥ : son -> vidéo (Wan 2.2 S2V)
# ---------------------------------------------------------------------------

S2V_RESOLUTIONS = {
    "480p (~832×480)": 832 * 480,
    "Rapide (~512×512)": 512 * 512,
    "640×640 (workflow ComfyUI)": 640 * 640,
    "720p (~1280×720, lent)": 1280 * 720,
}
# Recherche automatique dans un dossier « models » organisé comme ComfyUI (ou celui du projet).
S2V_SEARCH = {
    "checkpoint": ["diffusion_models/*s2v*fp8*.safetensors", "diffusion_models/*s2v*.safetensors",
                   "unet/*s2v*.safetensors", "*s2v*.safetensors"],
    "audio_encoder": ["audio_encoders/wav2vec2*large*.safetensors", "audio_encoders/wav2vec2*.safetensors",
                      "wav2vec2*.safetensors"],
    "lora": ["loras/*lightx2v*4step*.safetensors", "loras/*lightx2v*.safetensors", "loras/*[Ll]ightning*.safetensors"],
}
AUDIO_FILE_TYPES = [("Sons et vidéos", S2V_AUDIO_TYPES), ("Tous les fichiers", "*.*")]
# Le lecteur garde chaque frame en image Tk à la taille de l'écran (~2,5 Mo) : aperçu limité aux 10 premières
# secondes ; la vidéo enregistrée est complète (« Lire avec le son »).
S2V_PREVIEW_FRAMES = 160


def auto_detect_s2v(hint):
    found = {}
    for key, patterns in S2V_SEARCH.items():
        for root in find_models_dirs(hint):
            matches = [m for p in patterns for m in sorted(root.glob(p))]
            if matches:
                found[key] = str(matches[0])
                break
    return found


class S2VTab(CorrectionMixin, ttk.Frame):
    """Onglet ⑥ Son → Vidéo : le personnage de l'image chante ou parle sur un son (Wan 2.2 S2V, voir s2v.py)."""

    GENERATE_TEXT = "Générer la vidéo chantée"
    CORRECT_TARGET = "s2v"

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.events = queue.Queue()
        self.worker = None
        self.cancel_event = threading.Event()
        self.image_path = self.image_size = None
        self.audio_length = None
        self.last_video = None
        self.paned, left, self.generate_btn, canvas, right = split_panes(self, self.GENERATE_TEXT, self._generate)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_preview(right)
        self._poll_job = self.after(100, self._poll)

    # ------------------------------------------------------------------ UI
    def _note(self, body, text):
        label = ttk.Label(body, text=text, style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60, justify="left")
        label.pack(anchor="w", fill="x", pady=(8, 0))
        body.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - 10, 150)), add="+")
        return label

    def _build_sidebar(self, left):
        gap = dict(fill="x", pady=(0, 14))

        # Personnage
        outer, body = card(left, "Personnage (image de référence)")
        outer.pack(**gap)
        clear_button(outer, self.clear_image, "Retirer l'image du personnage (le fichier reste sur le disque).")
        self.image_label = ttk.Label(body, style="Drop.TLabel", text="Cliquez pour choisir une image\n\nPNG, JPG, WEBP",
                                     cursor="hand2")
        self.image_label.pack(fill="x", ipady=50)
        self.image_label.bind("<Button-1>", lambda e: self._browse_image())
        self.image_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.image_info.pack(fill="x", pady=(8, 0))
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="↳  Dernière image de ②", command=self._use_last_t2i).pack(side="left", fill="x",
                                                                                      expand=True)
        ttk.Button(row, text="↳  Image de ⑤", command=self._use_i2v_image).pack(side="left", fill="x", expand=True,
                                                                              padx=(6, 0))
        self._note(body, "Visage net et bouche visible, de face ou de trois-quarts : la synchronisation des lèvres "
                         "en dépend. Un personnage seul donne les meilleurs résultats.")

        # Son
        outer, body = card(left, "Son")
        outer.pack(**gap)
        clear_button(outer, self.clear_audio, "Retirer le son (le fichier reste sur le disque).")
        self.audio_var = tk.StringVar()
        path_row(body, "Chanson ou voix (MP3, WAV, FLAC, M4A… ou une vidéo)", self.audio_var, self._browse_audio)
        self.audio_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.audio_info.pack(anchor="w")
        times = ttk.Frame(body, style="Inner.TFrame")
        times.pack(fill="x", pady=(8, 0))
        times.columnconfigure(0, weight=1)
        times.columnconfigure(1, weight=1)
        self.start_var, self.duration_var = tk.DoubleVar(value=0.0), tk.DoubleVar(value=10.0)
        self.to_end_var = tk.BooleanVar(value=False)
        ttk.Label(times, text="Début (s)", style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 3))
        ttk.Label(times, text="Durée (s)", style="Muted.TLabel").grid(row=0, column=1, sticky="w", pady=(0, 3),
                                                                     padx=(12, 0))
        ttk.Spinbox(times, from_=0, to=36000, increment=0.5, textvariable=self.start_var).grid(row=1, column=0,
                                                                                            sticky="ew")
        self.duration_spin = ttk.Spinbox(times, from_=0.5, to=36000, increment=0.5, textvariable=self.duration_var)
        self.duration_spin.grid(row=1, column=1, sticky="ew", padx=(12, 0))
        ttk.Checkbutton(body, text="Jusqu'à la fin du son", variable=self.to_end_var,
                        command=self._update_plan).pack(anchor="w", pady=(8, 0))
        self.plan_label = self._note(body, "")
        self.audio_var.trace_add("write", lambda *a: self._on_audio_changed())
        for var in (self.start_var, self.duration_var):
            var.trace_add("write", lambda *a: self._update_plan())

        # Prompt
        outer, body = card(left, "Prompt")
        prompt_font_buttons(outer.winfo_children()[0])
        outer.pack(**gap)
        library = PromptLibraryBar(body, "s2v")
        library.pack(fill="x", pady=(0, 10))
        ttk.Label(body, text="Décrivez l'action et la scène (chante, danse, gestes, décor, caméra). Le mouvement des "
                             "lèvres vient du son, pas du texte.", style="Muted.TLabel",
                  wraplength=SIDEBAR_WIDTH - 60, justify="left").pack(anchor="w", pady=(0, 6))
        self.prompt_parts = PromptPartsEditor(body, "wan", split=lambda ed: self.app.split_prompt(ed),
                                              name="s2v", text_height=6)
        self.prompt_parts.pack(fill="x")
        self.prompt = self.prompt_parts.text   # aperçu : texte envoyé à Wan (cases mises bout à bout)
        self.token_counter = TokenCounter(self.prompt, body,
                                          lambda: Path(self.base_dir.get().strip() or BASE_DIR) / "tokenizer")
        self._build_correct_button(body)
        ttk.Label(body, text="Prompt négatif · utilisé seulement si CFG > 1", style="Muted.TLabel").pack(
            anchor="w", pady=(12, 6))
        self.negative = text_area(body, 3)
        self.negative.pack(fill="x")
        library.attach(self.prompt, self.negative)

        # Paramètres
        outer, body = card(left, "Paramètres")
        outer.pack(**gap)
        self.badge = ttk.Label(outer.winfo_children()[0], text="", style="Badge.TLabel")
        self.badge.pack(side="right")
        self.resolution = tk.StringVar(value=next(iter(S2V_RESOLUTIONS)))
        self.width_var, self.height_var = tk.IntVar(value=832), tk.IntVar(value=448)
        self.steps_var, self.cfg_var = tk.IntVar(value=4), tk.DoubleVar(value=1.0)
        self.shift_var, self.sampler_var = tk.DoubleVar(value=8.0), tk.StringVar(value="uni_pc")
        self.scheduler_var = tk.StringVar(value="simple")
        self.quality_var = tk.StringVar(value=VIDEO_QUALITY["balanced"][0])
        self.sage_var = tk.BooleanVar(value=True)
        self.seed_var, self.random_seed = tk.StringVar(value=""), tk.BooleanVar(value=True)
        body.columnconfigure(1, weight=1)
        body.columnconfigure(3, weight=1)

        def field(r, c, label, widget, span=2):
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=r, column=c, sticky="w", pady=(0, 3),
                                                                   padx=(0 if c == 0 else 12, 0))
            widget.grid(row=r + 1, column=c, columnspan=span, sticky="ew", pady=(0, 10),
                        padx=(0 if c == 0 else 12, 0))

        res = ttk.Combobox(body, textvariable=self.resolution, values=list(S2V_RESOLUTIONS), state="readonly")
        res.bind("<<ComboboxSelected>>", lambda e: self._update_size())
        field(0, 0, "Résolution (au format de l'image, multiples de 64)", res, span=4)
        field(2, 0, "Largeur", ttk.Spinbox(body, from_=256, to=1920, increment=64, textvariable=self.width_var))
        field(2, 2, "Hauteur", ttk.Spinbox(body, from_=256, to=1920, increment=64, textvariable=self.height_var))
        field(4, 0, "Steps", ttk.Spinbox(body, from_=1, to=60, textvariable=self.steps_var))
        field(4, 2, "CFG", ttk.Spinbox(body, from_=1.0, to=10.0, increment=0.5, textvariable=self.cfg_var))
        field(6, 0, "Sampler", sampler_combo(body, self.sampler_var))
        field(6, 2, "Scheduler", scheduler_combo(body, self.scheduler_var))
        field(8, 0, "Shift", ttk.Spinbox(body, from_=1.0, to=20.0, increment=0.5, textvariable=self.shift_var))
        hidden = hidden_holder(self)   # réglages de la fenêtre des préférences
        ttk.Combobox(hidden, textvariable=self.quality_var, state="readonly",
                     values=[label for label, _, _ in VIDEO_QUALITY.values()])
        ttk.Label(body, text="Seed", style="Muted.TLabel").grid(row=10, column=0, sticky="w", pady=(0, 3))
        seed = ttk.Frame(body, style="Inner.TFrame")
        seed.grid(row=11, column=0, columnspan=4, sticky="ew")
        self.seed_entry = ttk.Entry(seed, textvariable=self.seed_var, state="disabled")
        self.seed_entry.pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(seed, text="Aléatoire", variable=self.random_seed, command=self._toggle_seed).pack(
            side="left", padx=(12, 0))
        sage_ok = sage_available()
        self.sage_check = ttk.Checkbutton(hidden, variable=self.sage_var, state="normal" if sage_ok else "disabled",
                                          text="SageAttention : attention plus rapide" if sage_ok
                                          else "SageAttention : paquet non installé")
        recommended = ttk.Button(body, text="Réglages du workflow ComfyUI", command=self._apply_recommended)
        recommended.grid(row=13, column=0, columnspan=4, sticky="ew", pady=(12, 0))
        Tooltip(recommended, lambda: "uni_pc / simple, shift 8 ; avec un LoRA : 4 steps, CFG 1 ; sans LoRA : "
                                     "20 steps, CFG 6.")

        # LoRA
        outer, body = card(left, "LoRA d'accélération (facultatif)")
        outer.pack(**gap)
        self.lora_var, self.lora_strength = tk.StringVar(), tk.DoubleVar(value=1.0)
        prefs_summary(body, self.app, "s2v",
                      lambda: (f"LoRA : {short_path(self.lora_var.get(), 'aucun')} · force "
                               f"{self.lora_strength.get():g}" if self.lora_var.get().strip() else "LoRA : aucun"),
                      (self.lora_var, self.lora_strength), button="⚙ LoRA…")
        self._note(body, "Avec le LoRA (ex. wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise) : 4 steps, CFG 1. "
                         "Sans LoRA : 20 steps, CFG 6, environ 10 fois plus long.")
        self.lora_var.trace_add("write", lambda *a: self._update_badge())
        for var in (self.steps_var, self.cfg_var):
            var.trace_add("write", lambda *a: self._update_badge())

        # Chemins des modèles
        outer, body = card(left, "Modèles")
        outer.pack(**gap)
        self.checkpoint, self.audio_encoder = tk.StringVar(), tk.StringVar()
        self.text_encoder, self.vae = tk.StringVar(), tk.StringVar()
        self.base_dir, self.output_dir = tk.StringVar(value=str(BASE_DIR)), tk.StringVar(value=str(OUTPUTS_DIR))
        prefs_summary(body, self.app, "s2v", lambda: f"Transformer : {short_path(self.checkpoint.get())}",
                      (self.checkpoint,), button="⚙ Chemins…")
        self.models_status = ttk.Label(body, text="", style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60,
                                       justify="left")
        self.models_status.pack(anchor="w")
        body.bind("<Configure>", lambda e: self.models_status.configure(wraplength=max(e.width - 10, 150)), add="+")
        self.download_bar = DownloadButton(body, self.app, "⑥ Son → Vidéo", self._download_needs, self._check_models)
        for var in (self.checkpoint, self.audio_encoder, self.text_encoder, self.vae, self.base_dir, self.lora_var):
            var.trace_add("write", lambda *a: self._check_models())

    def _build_preview(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Prévisualisation", style="CardTitle.TLabel").pack(side="left")
        self.listen_btn = ttk.Button(head, text="🔊  Lire avec le son", style="Accent.TButton", state="disabled",
                                     command=self._play_with_sound)
        self.listen_btn.pack(side="right")
        Tooltip(self.listen_btn, lambda: "Ouvre la vidéo dans le lecteur de Windows (l'aperçu ci-dessous est muet).")
        ttk.Button(head, text="Dossier des vidéos", command=self._open_outputs).pack(side="right", padx=8)
        ttk.Button(head, text="Ouvrir une vidéo…", command=self._open_video).pack(side="right")
        self.video_name = ttk.Label(head, text="", style="Muted.TLabel")
        self.video_name.pack(side="right", padx=8)
        self.player = VideoPlayer(body)
        self.player.pack(fill="both", expand=True)
        preview_clear_button(self.player.screen.master, self.clear_output, "la vidéo")
        preview_trash_button(self.player.screen.master, self.delete_output, "la vidéo")
        self.history = PreviewHistory(self.player.screen.master, self, self._history_files,
                                      lambda: self.last_video, self._history_show, "la vidéo", canon=without_silent,
                                      trash=self.delete_output)

        outer, body = card(right)
        outer.grid(row=1, column=0, sticky="ew", pady=(20, 0))
        self.panel = ProgressPanel(body, stages=STAGES_S2V)
        self.panel.pack(fill="x")

    # ------------------------------------------------------------ image
    def _browse_image(self):
        current = Path(self.image_path).parent if self.image_path else ROOT / "inputs"
        path = filedialog.askopenfilename(title="Image du personnage", filetypes=IMAGE_TYPES, initialdir=current)
        if path:
            self._load_image(path)

    def _load_image(self, path, quiet=False):
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{e}")
            return
        self.image_path, self.image_size = str(path), image.size
        thumb = image.copy()
        thumb.thumbnail((SIDEBAR_WIDTH - 50, 260), Image.Resampling.LANCZOS)
        self._image_photo = ImageTk.PhotoImage(thumb)
        self.image_label.configure(image=self._image_photo, text="")
        self.image_label.pack_configure(ipady=0)
        self.image_info.configure(text=f"{Path(path).name}  ·  {image.size[0]}×{image.size[1]}  ·  cliquez pour "
                                       f"changer")
        if not quiet:
            self._update_size()

    def _use_last_t2i(self):
        path = self.app.t2i.last_image
        if path and Path(path).is_file():
            self._load_image(path)
        else:
            messagebox.showinfo("Texte → Image", "Aucune image générée pour l'instant dans « ② Texte → Image ».")

    def clear_image(self, quiet=False):
        """Retire l'image du personnage. Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.image_path = self.image_size = None
        self._image_photo = None
        reset_drop(self.image_label, "Cliquez pour choisir une image\n\nPNG, JPG, WEBP", 50)
        self.image_info.configure(text="")
        return True

    def clear_audio(self, quiet=False):
        if tab_busy(self, quiet):
            return False
        self.audio_var.set("")
        return True

    def clear_inputs(self, quiet=False):
        return self.clear_image(quiet) and self.clear_audio(quiet=True)

    def delete_output(self):
        """« 🗑 » : supprime du disque la vidéo affichée (et sa version sans son), après confirmation."""
        files = []
        if self.last_video:
            video = Path(self.last_video)
            files = [video] + [f for f in (video.with_name(video.stem + "_sans_son.mp4"),) if f.is_file()]
        delete_generated(self, files, "la vidéo", self.clear_output, [self.output_dir.get().strip()])

    def clear_output(self, quiet=False):
        """Vide la vidéo affichée. Renvoie False si l'onglet génère."""
        if tab_busy(self, quiet):
            return False
        self.last_video = None
        self.video_name.configure(text="")
        self.listen_btn.configure(state="disabled")
        self.player.clear()
        return True

    def _use_i2v_image(self):
        if self.app.image_path and Path(self.app.image_path).is_file():
            self._load_image(self.app.image_path)
        else:
            messagebox.showinfo("Image → Vidéo", "Aucune image de départ dans « ⑤ Image → Vidéo ».")

    def use_image(self, path):
        """Reçoit une image d'un autre onglet et affiche cet onglet."""
        self._load_image(path)
        self.app.notebook.select(self)

    def _update_size(self):
        if self.image_size:
            w, h = s2v_fit_size(*self.image_size, S2V_RESOLUTIONS.get(self.resolution.get(), 832 * 480))
            self.width_var.set(w)
            self.height_var.set(h)

    # ------------------------------------------------------------- son
    def _browse_audio(self):
        current = Path(self.audio_var.get())
        path = filedialog.askopenfilename(title="Son", filetypes=AUDIO_FILE_TYPES,
                                          initialdir=current.parent if current.parent.is_dir() else ROOT)
        if path:
            self.audio_var.set(str(Path(path)))

    def _on_audio_changed(self):
        path = self.audio_var.get().strip()
        self.audio_length = None
        if path and Path(path).is_file():
            try:
                self.audio_length = audio_duration(path)
            except Exception:
                self.audio_info.configure(text="⚠ Son illisible", foreground=WARNING)
            else:
                self.audio_info.configure(text=f"Durée du son : {fmt_duration(self.audio_length)}  "
                                               f"({self.audio_length:.1f} s)", foreground=MUTED)
        else:
            self.audio_info.configure(text="", foreground=MUTED)
        self._update_plan()

    def _excerpt(self):
        """(début, durée) de l'extrait, durée None : jusqu'à la fin ; lève ValueError si invalide."""
        try:
            start = max(0.0, float(self.start_var.get()))
            duration = None if self.to_end_var.get() else float(self.duration_var.get())
        except (tk.TclError, ValueError):
            raise ValueError("Début et durée : des nombres de secondes (ex. 12.5).")
        if duration is not None and duration <= 0:
            raise ValueError("La durée doit être positive.")
        return start, duration

    def _update_plan(self):
        self.duration_spin.configure(state="disabled" if self.to_end_var.get() else "normal")
        try:
            start, duration = self._excerpt()
        except ValueError as e:
            self.plan_label.configure(text=f"⚠ {e}", foreground=WARNING)
            return
        if self.audio_length is not None:
            if start >= self.audio_length:
                self.plan_label.configure(text=f"⚠ Le son ne dure que {self.audio_length:.1f} s.", foreground=WARNING)
                return
            duration = self.audio_length - start if duration is None else min(duration, self.audio_length - start)
        if duration is None:
            self.plan_label.configure(text="Extrait : jusqu'à la fin du son.", foreground=MUTED)
            return
        frames = math.ceil(duration * 16)
        chunks = math.ceil(frames / S2V_CHUNK_FRAMES)
        self.plan_label.configure(
            text=f"Extrait {start:.1f} → {start + duration:.1f} s : {frames} frames, {chunks} segment(s) de 5 s "
                 f"générés l'un après l'autre.", foreground=MUTED)

    # ---------------------------------------------------------- réglages
    def _toggle_seed(self):
        self.seed_entry.configure(state="disabled" if self.random_seed.get() else "normal")

    def _apply_recommended(self):
        has_lora = bool(self.lora_var.get().strip())
        self.sampler_var.set("uni_pc")
        self.scheduler_var.set("simple")
        self.shift_var.set(8.0)
        self.steps_var.set(4 if has_lora else 20)
        self.cfg_var.set(1.0 if has_lora else 6.0)

    def _update_badge(self):
        try:
            text = f"{int(self.steps_var.get())} steps · CFG {float(self.cfg_var.get()):g}"
        except (tk.TclError, ValueError):
            text = ""
        if self.lora_var.get().strip():
            text += " · LoRA"
        self.badge.configure(text=text)

    def _browse_file(self, var, title, types):
        current = Path(var.get())
        path = filedialog.askopenfilename(title=title, filetypes=types,
                                          initialdir=current.parent if current.parent.is_dir() else MODELS_DIR)
        if path:
            var.set(str(Path(path)))

    def _browse_lora(self):
        self._browse_file(self.lora_var, "LoRA (facultatif)", [("safetensors", "*.safetensors")])

    def _browse_dir(self, var, title):
        path = filedialog.askdirectory(title=title, initialdir=var.get() if Path(var.get()).is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))

    def _settings_for_check(self):
        lora = self.lora_var.get().strip()
        return S2VSettings(image="", audio="", prompt="", checkpoint=self.checkpoint.get().strip(),
                           audio_encoder=self.audio_encoder.get().strip(), text_encoder=self.text_encoder.get().strip(),
                           vae=self.vae.get().strip(), base_dir=self.base_dir.get().strip() or None,
                           loras=[(lora, 1.0)] if lora else [])

    def _check_models(self):
        problems = check_s2v_models(self._settings_for_check())
        if problems:
            self.models_status.configure(text="✗ " + "\n✗ ".join(problems), foreground=DANGER)
        else:
            self.models_status.configure(text="✓ Tous les fichiers sont présents", foreground=SUCCESS)
        if getattr(self, "download_bar", None):
            self.download_bar.refresh()

    def _download_needs(self):
        needs = []
        for title, var, source in (("Transformer S2V", self.checkpoint, downloads.S2V_FP8),
                                   ("Encodeur audio", self.audio_encoder, downloads.WAV2VEC2)):
            if not file_ok(var):
                needs.append(downloads.Need(title, [source], apply=setter(var)))
        # Encodeur de texte et VAE : le checkpoint AIO de ⑤ les contient ; sinon, les fichiers séparés de ComfyUI.
        aio = self.app.checkpoint.get().strip()
        for title, var, source in (("Encodeur de texte UMT5", self.text_encoder, downloads.UMT5_FP8),
                                   ("VAE Wan 2.1", self.vae, downloads.WAN_VAE)):
            if not file_ok(var):
                if aio and Path(aio).is_file() and not var.get().strip():
                    continue  # champ vide : rempli avec l'AIO (set_state)
                needs.append(downloads.Need(title, [source], apply=setter(var)))
        base = Path(self.base_dir.get().strip() or BASE_DIR)
        if any(not (base / f).is_file() for f in S2V_BASE_FILES):
            needs.append(downloads.Need("Configs Wan 2.1", [downloads.WAN_CONFIGS], target=lambda s, r, b=base: b,
                                        apply=setter(self.base_dir)))
        if not file_ok(self.lora_var):
            needs.append(downloads.Need("LoRA d'accélération", [downloads.LIGHTX2V], optional=True,
                                        apply=setter(self.lora_var, self._apply_recommended)))
        return needs

    # ------------------------------------------------------------ vidéos
    def _outputs(self):
        return Path(self.output_dir.get().strip() or OUTPUTS_DIR)

    def _open_outputs(self):
        self._outputs().mkdir(parents=True, exist_ok=True)
        os.startfile(self._outputs())

    def _open_video(self):
        path = filedialog.askopenfilename(title="Ouvrir une vidéo", filetypes=VIDEO_TYPES, initialdir=self._outputs())
        if path:
            self._load_video(path)

    def _load_video(self, path, quiet=False):
        try:
            reader = imageio.get_reader(path)
            fps = reader.get_meta_data().get("fps", 16)
            frames = []
            for f in reader:
                frames.append(Image.fromarray(f))
                if len(frames) >= S2V_PREVIEW_FRAMES:
                    break
            reader.close()
        except Exception as e:
            if not quiet:
                messagebox.showerror("Vidéo", f"Impossible de lire la vidéo :\n{e}")
            return
        self._show_video(path, frames, fps)

    def _show_video(self, path, frames, fps):
        self.last_video = str(path)
        cut = len(frames) >= S2V_PREVIEW_FRAMES
        self.video_name.configure(text=Path(path).name + ("  ·  aperçu : 10 premières secondes" if cut else ""))
        self.player.load(frames[:S2V_PREVIEW_FRAMES], fps)
        self.listen_btn.configure(state="normal")

    def _history_files(self):
        """« ← → » : vidéos générées par ⑥ (« _s2v_ » dans le nom) ; la version sans son est cachée si la vidéo
        avec le son existe."""
        return list_outputs(self._outputs(), (".mp4",), keep=lambda name: "_s2v_" in name, skip_variant=without_silent)

    def _history_show(self, path):
        self._load_video(path)
        return self.last_video == str(path)

    def _play_with_sound(self):
        if self.last_video and Path(self.last_video).is_file():
            os.startfile(self.last_video)

    # -------------------------------------------------------- génération
    def _collect(self):
        if not self.image_path:
            raise ValueError("Choisissez l'image du personnage.")
        audio = self.audio_var.get().strip()
        if not audio or not Path(audio).is_file():
            raise ValueError("Choisissez le son (chanson ou voix).")
        start, duration = self._excerpt()
        settings = self._settings_for_check()
        problems = check_s2v_models(settings)
        if problems:
            raise ValueError("Modèle indisponible :\n" + "\n".join(problems))
        seed = None
        if not self.random_seed.get():
            try:
                seed = int(self.seed_var.get())
            except ValueError:
                raise ValueError("Seed invalide : entrez un nombre entier ou cochez « Aléatoire ».")
        lora = self.lora_var.get().strip()
        settings.loras = [(lora, float(self.lora_strength.get()))] if lora else []
        settings.image, settings.audio = self.image_path, audio
        settings.prompt = self.prompt.get("1.0", "end").strip()
        settings.negative_prompt = self.negative.get("1.0", "end").strip()
        settings.start, settings.duration = start, duration
        settings.width, settings.height = int(self.width_var.get()), int(self.height_var.get())
        settings.steps, settings.guidance_scale = int(self.steps_var.get()), float(self.cfg_var.get())
        settings.shift, settings.sampler = float(self.shift_var.get()), self.sampler_var.get()
        settings.scheduler, settings.seed = self.scheduler_var.get(), seed
        settings.sage_attention = bool(self.sage_var.get())
        settings.output_dir = self.output_dir.get().strip() or None
        settings.video_quality = next((k for k, (label, _, _) in VIDEO_QUALITY.items()
                                       if label == self.quality_var.get()), "balanced")
        if settings.width % 64 or settings.height % 64:
            raise ValueError("Largeur et hauteur : des multiples de 64 (ex. 832 × 448).")
        if settings.sampler.startswith("uni_pc") and settings.steps < 2:
            raise ValueError("UniPC demande au moins 2 steps.")
        return settings

    def _generate(self):
        if self.worker and self.worker.is_alive():  # le bouton sert alors à annuler
            self._request_cancel()
            return
        if self.app.is_busy():
            return
        try:
            settings = self._collect()
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Paramètres", str(e))
            return
        self.app._save_state()
        self.cancel_event.clear()
        self.generate_btn.configure(state="normal", text="■  Annuler la génération", style="Danger.TButton")
        self.panel.start(settings)
        self.worker = threading.Thread(target=self._run, args=(settings,), daemon=True)
        self.worker.start()

    def _run(self, settings):
        face_swap_engine.release()  # VRAM des modèles de face swap rendue avant Wan
        release_ollama(lambda msg: self.events.put(("log", msg)))   # et celle d'un modèle d'Ollama encore chargé
        try:
            import chroma_t2i
            import s2v

            chroma_t2i.release_cache()  # le S2V a besoin de toute la mémoire
            sdxl_i2i.release()
            frames, output = s2v.generate(
                settings,
                log=lambda msg: self.events.put(("log", msg)),
                progress=lambda frac, text: self.events.put(("progress", (frac, text))),
                status=lambda **event: self.events.put(("status", event)),
                cancel=self.cancel_event,
            )
            self.events.put(("done", (frames, output)))
        except Cancelled:
            self.events.put(("log", "Génération annulée."))
            self.events.put(("cancelled", None))
        except Exception as e:
            self.events.put(("log", traceback.format_exc()))
            self.events.put(("error", str(e)))
        finally:
            free_memory()

    def _correction_context(self):
        """Image du personnage et durée de l'extrait (rien si « jusqu'à la fin du son »)."""
        seconds = None if self.to_end_var.get() else float(self.duration_var.get())
        return dict(image=self.image_path, seconds=seconds, cfg=self._correction_cfg())

    def _poll(self):
        try:
            self._update_correct_btn()
        except Exception:   # jamais bloquant pour la boucle de l'onglet
            pass
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.panel.write(payload)
                elif kind == "progress":
                    self.panel.set_progress(*payload)
                elif kind == "status":
                    self.panel.on_event(payload)
                elif kind == "done":
                    frames, output = payload
                    self._show_video(output, frames, 16)
                    self._finish(True, "Terminé")
                elif kind == "cancelled":
                    self._finish(None, "Annulé")
                elif kind == "error":
                    self._finish(False, "Erreur")
                    messagebox.showerror("Erreur de génération", payload)
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll)

    def _request_cancel(self):
        if not self.cancel_event.is_set():
            self.cancel_event.set()
            self.generate_btn.configure(state="disabled", text="Annulation…")
            self.panel.show_cancelling()

    def _finish(self, ok, status):
        self.panel.finish(ok, status)
        self.generate_btn.configure(state="normal", text=self.GENERATE_TEXT, style="Accent.TButton")

    # --------------------------------------------------------- persistance
    def _vars(self):
        return {"audio": self.audio_var, "start": self.start_var, "duration": self.duration_var,
                "to_end": self.to_end_var, "resolution": self.resolution, "width": self.width_var,
                "height": self.height_var, "steps": self.steps_var, "cfg": self.cfg_var, "shift": self.shift_var,
                "sampler": self.sampler_var, "scheduler": self.scheduler_var, "video_quality": self.quality_var,
                "sage_attention": self.sage_var, "seed": self.seed_var, "random_seed": self.random_seed,
                "lora": self.lora_var, "lora_strength": self.lora_strength, "checkpoint": self.checkpoint,
                "audio_encoder": self.audio_encoder, "text_encoder": self.text_encoder, "vae": self.vae,
                "base_dir": self.base_dir, "output_dir": self.output_dir}

    def get_state(self):
        state = {}
        for key, var in self._vars().items():
            try:
                state[key] = var.get()
            except tk.TclError:
                pass
        state.update(prompt=prompt_for_transfer(self.prompt), negative_prompt=self.negative.get("1.0", "end-1c"),
                     image=self.image_path, last_video=self.last_video)
        return state

    def set_state(self, state, hint=None):
        for key, var in self._vars().items():
            if key in state and state[key] not in (None, ""):
                try:
                    var.set(state[key])
                except tk.TclError:
                    pass
        self.sampler_var.set(samplers.canonical(self.sampler_var.get()))
        # Premier lancement : modèles cherchés dans le dossier « models » de ComfyUI (déduit du checkpoint vidéo),
        # encodeur de texte et VAE pris dans le checkpoint AIO de l'onglet ⑤.
        detected = auto_detect_s2v(hint)
        for key, var in (("checkpoint", self.checkpoint), ("audio_encoder", self.audio_encoder)):
            if not var.get() and key in detected:
                var.set(detected[key])
        if "lora" not in state and "lora" in detected:  # premier lancement seulement : le LoRA reste facultatif
            self.lora_var.set(detected["lora"])
        for var in (self.text_encoder, self.vae):
            if not var.get() and hint:
                var.set(hint)
        if "steps" not in state:  # premier lancement : réglages du workflow, selon la présence du LoRA
            self._apply_recommended()
        if not self.base_dir.get():
            self.base_dir.set(str(BASE_DIR))
        if not self.output_dir.get():
            self.output_dir.set(str(OUTPUTS_DIR))
        self.prompt.insert("1.0", state.get("prompt", ""))
        self.negative.insert("1.0", state.get("negative_prompt", S2V_NEGATIVE))
        self._toggle_seed()
        self._update_badge()
        self._check_models()
        if state.get("image") and Path(state["image"]).is_file():
            self._load_image(state["image"], quiet=True)
        self._on_audio_changed()
        if state.get("last_video") and Path(state["last_video"]).is_file():
            self.after(400, lambda: self._load_video(state["last_video"], quiet=True))

    def close(self):
        self.cancel_event.set()
        self.player.stop()
        self.after_cancel(self._poll_job)



class SequenceOllamaDialog(tk.Toplevel):
    """⑦ Séquence, avec le modèle d'Ollama de l'onglet ✍ :
    - mode « create » (« ✨ Créer avec Ollama… ») : 1 · ce qui se passe, 2 · règle de caméra (facultative, vérifiée et
      corrigée pour Wan, « garder ma version » possible), 3 · proposition par plans (durée modifiable, ↻ réécrit un
      seul plan) ou en texte brut, « Affiner » par une instruction, versions parcourues avec ← → ; decoupage.json ;
    - mode « adapt » (« 🔁 Adapter les plans à l'image de départ… ») : les plans actuels relus d'après la vraie image
      de départ ; adaptation.json.
    « Remplacer les plans » charge la proposition dans l'onglet ; « Remplacer et créer l'image » enchaîne avec
    l'image de départ par Chroma. Réflexion du modèle repliable. Sans Ollama : message, rien ne plante."""

    TITLES = {"create": "Créer la séquence avec Ollama", "adapt": "Adapter les plans à l'image de départ"}
    FILES = {"create": "decoupage.json", "adapt": "adaptation.json"}
    LENGTHS = ["Auto", "10 s", "15 s", "20 s", "25 s", "30 s", "45 s", "60 s"]
    COUNTS = ["Auto"] + [str(n) for n in range(2, 11)]
    DURATIONS = ["2 s", "3 s", "4 s", "5 s"]
    PLACEHOLDER = ("Exemple : un homme marche lentement vers la mer au lever du soleil, s'arrête au bord de l'eau, "
                   "regarde l'horizon, puis s'assoit sur le sable.\n\nDécrivez les actions dans l'ordre et comment "
                   "chaque moment se termine.")
    # menu « Exemples » : (titre, description, durée totale, règle de caméra)
    EXAMPLES = [
        ("Plage au lever du soleil",
         "Un homme marche lentement vers la mer au lever du soleil, s'arrête au bord de l'eau, regarde l'horizon, "
         "puis s'assoit sur le sable.", "15 s",
         "plan moyen ; la caméra suit l'homme de dos à distance constante, il reste au centre de l'image"),
        ("Café sous la pluie",
         "Une femme est assise à la terrasse d'un café, sous un auvent, pendant qu'il pleut. Elle tient une tasse à "
         "deux mains, lève les yeux vers la rue, sourit légèrement, puis boit une gorgée.", "15 s",
         "plan rapproché, caméra fixe ; lent rapprochement vers son visage pendant le dernier plan"),
        ("Danse dans un studio",
         "Un danseur se tient au centre d'un studio vide baigné de lumière latérale. Il lève lentement les bras, "
         "tourne sur lui-même, puis s'immobilise face à la caméra.", "15 s",
         "plan large, caméra fixe ; le danseur reste au centre de l'image"),
        ("Forêt dans la brume",
         "Un randonneur avance sur un sentier dans une forêt brumeuse, s'arrête, pose la main sur un tronc couvert "
         "de mousse, puis lève la tête vers les branches.", "20 s",
         "plan moyen ; la caméra le suit de côté à distance constante, il reste au centre de l'image"),
    ]
    EMPTY_CREATE = ("Pour commencer :\n"
                    "1.  À gauche, décrivez ce qui se passe, dans l'ordre — ou choisissez un modèle dans « Exemples ».\n"
                    "2.  Facultatif : une règle de caméra (cadrage, mouvement).\n"
                    "3.  Cliquez sur « ✨ Proposer » (ou Ctrl+Entrée).\n\n"
                    "La proposition s'affichera ici, plan par plan : vous la relisez, la retouchez (↻ sur un plan, "
                    "« Affiner »), puis vous la chargez dans l'onglet.")
    EMPTY_ADAPT = ("Ollama relit les plans d'après l'image de départ…\n\nSa proposition s'affichera ici, plan par plan : "
                   "relisez-la, puis « Remplacer les plans ».")

    def __init__(self, tab, mode="create"):
        super().__init__(tab)
        self.tab, self.app = tab, tab.app
        self.mode = mode if mode in self.TITLES else "create"
        self.events = queue.Queue()
        self.worker = None   # vu par App.gpu_busy() : pas de génération pendant la demande
        self.job = None
        self.answer = ""
        self.pending = None   # demande en cours : ("propose" | "refine" | "rewrite", numéro du plan)
        self.versions, self.index = [], -1   # propositions successives (← →)
        self.view = "rows"
        self.rows = []
        self.sent_camera = ""   # règle de caméra envoyée avec la dernière demande
        self.image = tab.seq.start_image
        self.title(self.TITLES[self.mode])
        self.configure(bg=CARD)
        # Fenêtre indépendante (pas « transient ») : sous Windows, elle garde ses boutons Réduire et Agrandir.
        self.zoomed = False
        self.minsize(900, 600)
        self._thumb = None
        self._build()
        center_window(self, 1240, 820)
        if getattr(tab, "dialog_zoomed", False):   # plein écran choisi la dernière fois
            self.after(50, lambda: self._set_zoomed(True))
        self.lift()
        self.focus_force()
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(force=True))
        self.bind("<Escape>", lambda e: self._close(force=True))
        self.bind("<F11>", lambda e: self.toggle_zoom())
        self.bind("<Configure>", self._on_resize, add="+")
        self._poll_job = self.after(100, self._poll)
        self._refresh_buttons()
        if self.mode == "adapt":
            self.start()

    # ------------------------------------------------------------------ UI
    def _build(self):
        body = ttk.Frame(self, padding=18, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x")
        if self.image:   # ce que le modèle regarde
            try:
                with Image.open(self.image) as im:
                    thumb = im.convert("RGB")
                thumb.thumbnail((140, 90), Image.Resampling.LANCZOS)
                self._thumb = ImageTk.PhotoImage(thumb)
                ttk.Label(head, image=self._thumb, style="Inner.TLabel").pack(side="right", padx=(12, 0))
            except Exception:
                self._thumb = None
        self.zoom_btn = ttk.Button(head, text="⛶  Plein écran", command=self.toggle_zoom)
        self.zoom_btn.pack(side="right", anchor="n", padx=(12, 0))
        Tooltip(self.zoom_btn, lambda: "Agrandit la fenêtre à tout l'écran, ou la remet à sa taille (F11). Emaki "
                                       "retient le choix pour la prochaine ouverture.")
        icon = "✨" if self.mode == "create" else "🔁"
        ttk.Label(head, text=f"{icon}  " + self.TITLES[self.mode], style="CardTitle.TLabel").pack(anchor="w")
        self.info = ttk.Label(head, text="", style="Muted.TLabel", justify="left", wraplength=980)
        self.info.pack(anchor="w", pady=(4, 10))

        # bas de la fenêtre (rangé depuis le bas) : boutons, état, réflexion
        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(side="bottom", fill="x", pady=(12, 0))
        self.start_btn = ttk.Button(buttons, text="✨  Proposer" if self.mode == "create" else "↻  Recommencer",
                                    command=self.start)
        self.start_btn.pack(side="left")
        think = ttk.Checkbutton(buttons, variable=self.app.prompt_ia.think_var, command=self._show_think_box,
                                text="Réflexion (thinking) : plus lent, meilleur")
        think.pack(side="left", padx=(14, 0))
        Tooltip(think, lambda: "Le modèle raisonne avant d'écrire (affiché en bas, repliable) : plus lent, souvent "
                               "mieux découpé. Même réglage que la case de l'onglet ✍ Prompt IA.")
        self.apply_image_btn = ttk.Button(buttons, text="Remplacer et créer l'image", style="Accent.TButton",
                                          command=lambda: self._apply(create_image=True))
        Tooltip(self.apply_image_btn, lambda: "Charge les plans dans l'onglet, puis Chroma crée tout de suite l'image "
                                              "de départ d'après la ligne « Départ » (réglages de ②).")
        self.apply_btn = ttk.Button(buttons, text="Remplacer les plans", command=self._apply)
        self.cancel_btn = ttk.Button(buttons, text="Fermer", command=self._close)
        self.apply_btn.pack(side="right")   # « Remplacer et créer l'image » : ajouté à droite s'il y a un Départ
        self.cancel_btn.pack(side="right", padx=(0, 8))
        self.status = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=1160)
        self.status.pack(side="bottom", anchor="w", pady=(8, 0))
        self._build_think(body)

        cols = ttk.Frame(body, style="Inner.TFrame")
        cols.pack(fill="both", expand=True)
        cols.columnconfigure(0, weight=2, uniform="col")
        cols.columnconfigure(1, weight=3, uniform="col")
        cols.rowconfigure(0, weight=1)
        left = ttk.Frame(cols, style="Inner.TFrame")
        left.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(cols, style="Inner.TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(16, 0))
        if self.mode == "create":
            self._build_create_left(left)
        else:
            ttk.Label(left, text="Plans actuels (modifiables ; Ctrl+Entrée : recommencer)",
                      style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
            self.source = text_area(left, 14)
            self.source.pack(fill="both", expand=True)
            self.source.insert("1.0", sequence.plans_to_text(self.tab.seq))
            self.source.edit_reset()
            self.source.bind("<Control-Return>", lambda e: (self.start(), "break")[1])
        self._build_proposal(right)

    def _update_placeholder(self):
        if not hasattr(self, "placeholder"):
            return
        if self.source.get("1.0", "end").strip():
            self.placeholder.place_forget()
        else:
            self.placeholder.place(x=12, y=9)

    def use_example(self, n):
        """Menu « Exemples » : description type (remplace le texte, Ctrl+Z pour revenir), durée, règle de caméra
        si le champ est vide."""
        title, description, length, camera = self.EXAMPLES[n]
        self.source.edit_separator()
        self.source.delete("1.0", "end")
        self.source.insert("1.0", description)
        self.source.edit_separator()
        self.length_var.set(length)
        if not self.camera.get("1.0", "end").strip():
            self.camera.insert("1.0", camera)
        self._update_placeholder()
        self.source.focus_set()
        self._status(f"Exemple « {title} » chargé : adaptez-le, puis « ✨ Proposer ». Ctrl+Z dans la description "
                     "pour revenir à votre texte.")

    # ------------------------------------------------------------------ plein écran
    def _is_zoomed(self):
        try:
            if str(self.state()) == "zoomed":
                return True
        except tk.TclError:
            pass
        try:
            if str(self.attributes("-zoomed")) in ("1", "true", "True"):
                return True
        except tk.TclError:
            pass
        return getattr(self, "_manual_zoom", False)

    def _set_zoomed(self, on):
        """Agrandie à tout l'écran (barre des tâches visible) ou remise à sa taille. Windows : état « zoomed » ;
        Linux : attribut « -zoomed », ou à défaut la taille de l'écran."""
        if not on:
            self._manual_zoom = False
            try:
                self.attributes("-zoomed", False)
            except tk.TclError:
                pass
        try:
            self.state("zoomed" if on else "normal")
            if on:
                self._native_zoom = True
        except tk.TclError:
            self._native_zoom = False
            try:
                self.attributes("-zoomed", bool(on))
                self.update_idletasks()
                applied = str(self.attributes("-zoomed")) in ("1", "true", "True")
            except tk.TclError:
                applied = False
            self._manual_zoom = bool(on) and not applied
            if self._manual_zoom:   # pas de gestionnaire de fenêtres qui sache agrandir : taille de l'écran
                self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")
        self.zoomed = bool(on)
        self.tab.dialog_zoomed = bool(on)
        self.zoom_btn.configure(text="🗗  Réduire" if on else "⛶  Plein écran")
        if not on:
            center_window(self, 1240, 820)

    def toggle_zoom(self):
        self._set_zoomed(not getattr(self, "zoomed", False))

    def _on_resize(self, event):
        """Textes à la largeur de la fenêtre (plein écran ou bord tiré à la souris) ; bouton suivant l'état réel
        (Agrandir de Windows, double-clic sur la barre de titre)."""
        if event.widget is not self:
            return
        width = max(event.width, 600)
        self.info.configure(wraplength=width - 220)
        self.status.configure(wraplength=width - 60)
        self.notes.configure(wraplength=max(int(width * 0.55), 400))
        if not getattr(self, "_native_zoom", True):
            return
        real = self._is_zoomed()
        if real != getattr(self, "zoomed", False) and str(self.state()) in ("zoomed", "normal"):
            self.zoomed = real
            self.tab.dialog_zoomed = real
            self.zoom_btn.configure(text="🗗  Réduire" if real else "⛶  Plein écran")

    def _section(self, parent, text):
        label = ttk.Label(parent, text=text, style="Muted.TLabel")
        label.pack(anchor="w", pady=(0, 4))
        return label

    def _build_create_left(self, left):
        # 2 · règle de caméra et options en bas : la description rétrécit, pas eux
        camera_box = ttk.Frame(left, style="Inner.TFrame")
        camera_box.pack(side="bottom", fill="x", pady=(14, 0))
        self._section(camera_box, "2 · Règle de caméra (facultative : cadrage, mouvement de la caméra)")
        self.camera = text_area(camera_box, 2)
        self.camera.pack(fill="x")
        story, camera = sequence.split_camera(self.tab.seq.thread)
        self.thread_story = story
        self.camera.insert("1.0", camera)
        self.camera.edit_reset()
        Tooltip(self.camera, lambda: "Exemples : « plan moyen, la caméra suit le personnage de dos » ; « caméra fixe, "
                                     "plan large ». Ollama la garde dans son intention mais la corrige si Wan ne peut "
                                     "pas la suivre telle quelle (correction expliquée dessous). Vide : Ollama en "
                                     "choisit une. Reprise du fil conducteur (« Caméra : … »).")
        self.camera_note = ttk.Label(camera_box, text="", style="Muted.TLabel", justify="left", wraplength=440)
        self.camera_note.pack(anchor="w", fill="x", pady=(6, 0))
        camera_box.bind("<Configure>", lambda e: self.camera_note.configure(wraplength=max(e.width - 10, 200)), add="+")
        self.keep_btn = ttk.Button(camera_box, text="Garder ma version", command=self._keep_camera)
        Tooltip(self.keep_btn, lambda: "Remet votre règle telle que vous l'avez écrite dans la proposition (fil "
                                       "conducteur), sans la correction d'Ollama.")

        opts_box = ttk.Frame(left, style="Inner.TFrame")
        opts_box.pack(side="bottom", fill="x", pady=(8, 0))
        opts = ttk.Frame(opts_box, style="Inner.TFrame")
        opts.pack(fill="x")
        ttk.Label(opts, text="Durée totale", style="Muted.TLabel").pack(side="left")
        self.length_var = tk.StringVar(value="Auto")
        ttk.Combobox(opts, textvariable=self.length_var, values=self.LENGTHS, state="readonly",
                     width=7).pack(side="left", padx=(6, 14))
        ttk.Label(opts, text="Plans", style="Muted.TLabel").pack(side="left")
        self.count_var = tk.StringVar(value="Auto")
        ttk.Combobox(opts, textvariable=self.count_var, values=self.COUNTS, state="readonly",
                     width=6).pack(side="left", padx=(6, 0))
        self.use_image_var = tk.BooleanVar(value=bool(self.image))
        use = ttk.Checkbutton(opts_box, variable=self.use_image_var,
                              text="Partir de l'image de départ actuelle")
        use.pack(anchor="w", pady=(8, 0))
        if not self.image:
            use.configure(state="disabled")
        Tooltip(use, lambda: "Cochée : l'image de départ est envoyée à Ollama, qui écrit le plan 1 à partir d'elle. "
                             "Décochée (ou pas d'image) : Ollama écrit aussi une ligne « Départ : », le prompt de "
                             "l'image de départ ; Chroma la créera (réglages de ②).")

        row = ttk.Frame(left, style="Inner.TFrame")
        row.pack(fill="x", pady=(0, 4))
        ttk.Label(row, text="1 · Ce qui se passe, dans l'ordre (Ctrl+Entrée : proposer)",
                  style="Muted.TLabel").pack(side="left")
        examples = ttk.Menubutton(row, text="Exemples")
        menu = tk.Menu(examples, tearoff=False, bg=CARD, fg=TEXT, activebackground=ACCENT_SOFT,
                       activeforeground=TEXT, relief="flat", borderwidth=1)
        for n, (title, *_rest) in enumerate(self.EXAMPLES):
            menu.add_command(label=title, command=lambda n=n: self.use_example(n))
        examples.configure(menu=menu)
        examples.pack(side="right")
        self.examples_menu = menu
        Tooltip(examples, lambda: "Remplit la description (et la règle de caméra si elle est vide) avec un modèle à "
                                  "adapter. Ctrl+Z dans la description pour revenir à votre texte.")
        self.source = text_area(left, 8)
        self.source.pack(fill="both", expand=True)
        self.source.insert("1.0", getattr(self.tab, "last_description", ""))
        self.source.edit_reset()
        self.source.bind("<Control-Return>", lambda e: (self.start(), "break")[1])
        # texte d'exemple grisé tant que la description est vide (posé par-dessus, jamais dans le texte)
        self.placeholder = tk.Label(self.source, text=self.PLACEHOLDER, bg=self.source.cget("bg"), fg=MUTED,
                                    justify="left", anchor="nw", font=self.source.cget("font"), wraplength=380)
        self.placeholder.bind("<Button-1>", lambda e: self.source.focus_set())
        self.source.bind("<KeyRelease>", lambda e: self._update_placeholder(), add="+")
        self.source.bind("<Configure>", lambda e: self.placeholder.configure(wraplength=max(e.width - 30, 150)),
                         add="+")
        self._update_placeholder()
        self.source.focus_set()

    def _build_proposal(self, right):
        head = ttk.Frame(right, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 4))
        self.prop_title = ttk.Label(head, text="3 · Proposition", style="Muted.TLabel")
        self.prop_title.pack(side="left")
        self.next_btn = ttk.Button(head, text="→", width=3, command=lambda: self._go(1))
        self.next_btn.pack(side="right")
        self.version_label = ttk.Label(head, text="", style="Muted.TLabel")
        self.version_label.pack(side="right", padx=6)
        self.prev_btn = ttk.Button(head, text="←", width=3, command=lambda: self._go(-1))
        self.prev_btn.pack(side="right")
        Tooltip(self.prev_btn, lambda: "Version précédente de la proposition (chaque demande en crée une)")
        Tooltip(self.next_btn, lambda: "Version suivante de la proposition")
        self.view_btn = ttk.Button(head, text="Texte brut", command=self._toggle_view)
        self.view_btn.pack(side="right", padx=(0, 12))
        Tooltip(self.view_btn, lambda: "Bascule entre la vue par plans et le texte « 1 (5 s) : … » (à copier, ou à "
                                       "modifier librement)")

        # retouche par instruction, notes : en bas de la colonne
        refine = ttk.Frame(right, style="Inner.TFrame")
        refine.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Label(refine, text="Affiner :", style="Muted.TLabel").pack(side="left", padx=(0, 6))
        self.refine_var = tk.StringVar()
        self.refine_entry = ttk.Entry(refine, textvariable=self.refine_var)
        self.refine_entry.pack(side="left", fill="x", expand=True)
        self.refine_entry.bind("<Return>", lambda e: self.refine())
        self.refine_btn = ttk.Button(refine, text="Retoucher", command=self.refine)
        self.refine_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.refine_entry, lambda: "Une retouche, en quelques mots : « plan 2 plus lent », « ajoute un regard "
                                           "vers la caméra à la fin », « un plan de plus au début ». Le reste est gardé ; "
                                           "la proposition d'avant reste accessible avec ←.")
        self.notes = ttk.Label(right, text="", style="Inner.TLabel", justify="left", wraplength=700)
        self.notes.pack(side="bottom", anchor="w", fill="x", pady=(8, 0))

        self.prop_box = ttk.Frame(right, style="Inner.TFrame")
        self.prop_box.pack(fill="both", expand=True)
        # vue par plans : liste qui défile
        self.rows_frame = ttk.Frame(self.prop_box, style="Inner.TFrame")
        self.canvas = tk.Canvas(self.rows_frame, highlightthickness=1, highlightbackground=BORDER, bg=CARD)
        scroll = ttk.Scrollbar(self.rows_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, style="Inner.TFrame", padding=(10, 8))
        self._inner_id = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._inner_id, width=e.width))
        self.app._scroll_canvases.append(self.canvas)
        self._show_empty()
        # vue texte brut
        self.result = text_area(self.prop_box, 14)
        self.result.bind("<KeyRelease>", lambda e: self._summary(), add="+")
        self.rows_frame.pack(fill="both", expand=True)

    def _build_think(self, body):
        """Réflexion du modèle, repliable (▾ / ▸) ; n'entre pas dans la séquence."""
        self.think_box = ttk.Frame(body, style="Inner.TFrame")
        head = ttk.Frame(self.think_box, style="Inner.TFrame")
        head.pack(fill="x", pady=(10, 4))
        self.think_title = ttk.Button(head, text="▾  Réflexion du modèle", command=self._toggle_think)
        self.think_title.pack(side="left")
        self.think_toggle = ttk.Button(head, text="Agrandir", command=self._toggle_think_size)
        self.think_toggle.pack(side="right")
        self.think_body = ttk.Frame(self.think_box, style="Inner.TFrame")
        self.think_body.pack(fill="both", expand=True)
        self.thinking = tk.Text(self.think_body, height=6, wrap="word", relief="flat", bg=SOFT_BG, fg=MUTED,
                                font=("Segoe UI", 9), padx=10, pady=6, highlightthickness=1,
                                highlightbackground=BORDER)
        scroll = ttk.Scrollbar(self.think_body, orient="vertical", command=self.thinking.yview)
        self.thinking.configure(yscrollcommand=scroll.set, state="disabled")
        scroll.pack(side="right", fill="y")
        self.thinking.pack(fill="both", expand=True)
        self.think_open = True
        self.think_chars = 0
        self._show_think_box()

    # ------------------------------------------------------------------ réflexion
    def _show_think_box(self):
        """Zone de réflexion : pendant une demande avec Réflexion cochée, ou s'il y a une réflexion à relire."""
        running = bool(self.worker and self.worker.is_alive())
        if (running and self.app.prompt_ia.think_var.get()) or self.thinking.get("1.0", "end").strip():
            if not self.think_box.winfo_manager():
                self.think_box.pack(side="bottom", fill="x", before=self.status)
        else:
            self.think_box.pack_forget()

    def _think_label(self):
        words = len(self.thinking.get("1.0", "end").split())
        count = f" ({words} mots)" if words and not (self.worker and self.worker.is_alive()) else ""
        return ("▾  " if self.think_open else "▸  ") + "Réflexion du modèle" + count

    def _toggle_think(self):
        self.think_open = not self.think_open
        if self.think_open:
            self.think_body.pack(fill="both", expand=True)
        else:
            self.think_body.pack_forget()
        self.think_title.configure(text=self._think_label())

    def _toggle_think_size(self):
        big = int(self.thinking.cget("height")) <= 6
        self.thinking.configure(height=16 if big else 6)
        self.think_toggle.configure(text="Réduire" if big else "Agrandir")
        if big and not self.think_open:
            self._toggle_think()

    # ------------------------------------------------------------------ proposition
    def _current(self):
        return self.versions[self.index] if 0 <= self.index < len(self.versions) else None

    def _fps(self):
        return self.tab._fps()

    def _seconds_label(self, frames):
        return f"{max(1, round((frames or 81) / self._fps()))} s"

    def _store_view(self):
        """Modifications faites dans la vue (lignes ou texte brut) → version affichée."""
        version = self._current()
        if version is None:
            return
        if self.view == "text":
            content = sequence.read_plans_text(self.result.get("1.0", "end"), self._fps())
            version["start"], version["thread"] = content["start"], content["thread"]
            version["plans"] = [(p, n or 81) for p, n in content["plans"] if p]
            return
        if getattr(self, "row_start", None) is not None:
            version["start"] = " ".join(prompt_parts.labeled(self.row_start.get("1.0", "end"), "chroma").split())
        if getattr(self, "row_thread", None) is not None:
            version["thread"] = " ".join(self.row_thread.get("1.0", "end").split())
        plans = []
        for row, (_, frames) in zip(self.rows, version["plans"]):
            plans.append((" ".join(prompt_parts.labeled(row["text"].get("1.0", "end"), "wan").split()),
                          row.get("frames", frames)))
        version["plans"] = plans

    def _show_version(self, index):
        self.index = index
        version = self._current()
        for child in self.inner.winfo_children():
            child.destroy()
        self.rows, self.row_start, self.row_thread = [], None, None
        if version is None:
            self._show_empty()
        else:
            if version["start"]:
                ttk.Label(self.inner, text="Départ (image de départ créée par Chroma)", style="Muted.TLabel").pack(
                    anchor="w")
                start = prompt_parts.display(version["start"], "chroma")   # une ligne par catégorie
                self.row_start = text_area(self.inner, max(3, start.count("\n") + 1))
                self.row_start.insert("1.0", start)
                style_prompt_labels(self.row_start)
                self.row_start.pack(fill="x", pady=(2, 10))
                self.row_start.bind("<KeyRelease>", lambda e: (self._summary(), style_prompt_labels(self.row_start)),
                                    add="+")
            ttk.Label(self.inner, text="Fil conducteur (avec la règle « Caméra : »)", style="Muted.TLabel").pack(
                anchor="w")
            self.row_thread = text_area(self.inner, 2)
            self.row_thread.insert("1.0", version["thread"])
            self.row_thread.pack(fill="x", pady=(2, 10))
            for k, (prompt, frames) in enumerate(version["plans"]):
                self._add_row(k, prompt, frames)
            self.canvas.yview_moveto(0)
            text = sequence.proposal_text(version["start"], version["thread"], version["plans"], self._fps())
            self.result.delete("1.0", "end")
            self.result.insert("1.0", text)
            self.result.edit_reset()
            self.notes.configure(text="\n".join("• " + n for n in version["notes"]),
                                 foreground=WARNING if any(n.startswith("⚠") for n in version["notes"]) else TEXT)
        self._show_camera_note()
        self._summary()
        self._refresh_buttons()

    def _show_empty(self):
        """Proposition vide : ce qu'il faut faire pour commencer."""
        text = self.EMPTY_CREATE if self.mode == "create" else self.EMPTY_ADAPT
        self.empty = ttk.Label(self.inner, text=text, style="Inner.TLabel", justify="left", wraplength=620)
        self.empty.pack(anchor="w", fill="x", pady=(6, 0))
        self.inner.bind("<Configure>", lambda e: self.empty.winfo_exists() and self.empty.configure(
            wraplength=max(e.width - 30, 200)), add="+")

    def _add_row(self, k, prompt, frames):
        row = ttk.Frame(self.inner, style="Inner.TFrame")
        row.pack(fill="x", pady=(0, 8))
        side = ttk.Frame(row, style="Inner.TFrame")
        side.pack(side="left", anchor="n", padx=(0, 8))
        ttk.Label(side, text=str(k + 1), style="CardTitle.TLabel").pack(anchor="w")
        var = tk.StringVar(value=self._seconds_label(frames))
        values = list(self.DURATIONS)
        if var.get() not in values:
            values.append(var.get())
        combo = ttk.Combobox(side, textvariable=var, values=values, state="readonly", width=5)
        combo.pack(anchor="w", pady=(4, 0))
        redo = ttk.Button(row, text="↻", width=3, command=lambda k=k: self.rewrite(k))
        redo.pack(side="right", anchor="n", padx=(8, 0))
        Tooltip(redo, lambda k=k: f"Ollama réécrit seulement le plan {k + 1} (même action, même durée), en raccord "
                                  "avec le plan d'avant et celui d'après ; les autres plans ne bougent pas.")
        shown = prompt_parts.display(prompt, "wan")   # une ligne par catégorie, libellés en couleur
        text = text_area(row, max(3, shown.count("\n") + 1))
        text.insert("1.0", shown)
        style_prompt_labels(text)
        text.pack(side="left", fill="x", expand=True)
        text.bind("<KeyRelease>", lambda e, t=text: (self._summary(), style_prompt_labels(t)), add="+")
        entry = dict(frame=row, combo=combo, var=var, text=text, btn=redo, frames=frames)
        combo.bind("<<ComboboxSelected>>", lambda e, entry=entry: self._on_duration(entry))
        self.rows.append(entry)

    def _on_duration(self, entry):
        seconds = float(entry["var"].get().split()[0])
        entry["frames"] = sequence.frames_for(seconds, "s", self._fps())
        self._store_view()
        self._summary()

    def _toggle_view(self):
        if self._current() is None:
            return
        self._store_view()
        if self.view == "rows":
            self.view = "text"
            self._show_version(self.index)   # texte à jour
            self.rows_frame.pack_forget()
            self.result.pack(fill="both", expand=True)
            self.view_btn.configure(text="Vue par plans")
        else:
            self.view = "rows"
            self.result.pack_forget()
            self.rows_frame.pack(fill="both", expand=True)
            self._show_version(self.index)
            self.view_btn.configure(text="Texte brut")

    def _go(self, step):
        target = self.index + step
        if not 0 <= target < len(self.versions) or (self.worker and self.worker.is_alive()):
            return
        self._store_view()
        self._show_version(target)

    def _summary(self):
        """Titre de la proposition : nombre de plans, durée ; état des boutons."""
        version = self._current()
        if version is None:
            self.prop_title.configure(text="3 · Proposition")
            self.version_label.configure(text="")
            return
        if self.view == "text":
            content = sequence.read_plans_text(self.result.get("1.0", "end"), self._fps())
            plans = [(p, n or 81) for p, n in content["plans"] if p]
            has_start = bool(content["start"])
        else:
            plans = [(r["text"].get("1.0", "end").strip(), r["frames"]) for r in self.rows]
            has_start = self.row_start is not None and bool(self.row_start.get("1.0", "end").strip())
        frames = sum(n for _, n in plans) - max(len(plans) - 1, 0)
        title = (f"3 · Proposition · {len(plans)} plan{'s' if len(plans) > 1 else ''} · "
                 f"{frames / self._fps():.0f} s" if plans else "3 · Proposition · aucun plan lisible")
        self.prop_title.configure(text=title)
        self.version_label.configure(text=f"version {self.index + 1}/{len(self.versions)}")
        self._has_plans, self._has_start = bool(plans), has_start
        self._refresh_buttons()

    def _refresh_buttons(self):
        busy = bool(self.worker and self.worker.is_alive())
        version = self._current()
        ready = version is not None and getattr(self, "_has_plans", False) and not busy
        self.apply_btn.configure(state="normal" if ready else "disabled")
        show_image = (self.mode == "create" and version is not None and getattr(self, "_has_start", False))
        if show_image and not self.apply_image_btn.winfo_manager():
            self.apply_btn.pack_configure(padx=(0, 8))
            self.apply_image_btn.pack(side="right", before=self.apply_btn)
        elif not show_image and self.apply_image_btn.winfo_manager():
            self.apply_image_btn.pack_forget()
            self.apply_btn.pack_configure(padx=0)
        self.apply_image_btn.configure(state="normal" if ready else "disabled")
        self.start_btn.configure(state="disabled" if busy else "normal")
        self.refine_btn.configure(state="normal" if version is not None and not busy else "disabled")
        self.prev_btn.configure(state="normal" if self.index > 0 and not busy else "disabled")
        self.next_btn.configure(state="normal" if self.index < len(self.versions) - 1 and not busy else "disabled")
        self.view_btn.configure(state="normal" if version is not None else "disabled")
        for row in self.rows:
            row["btn"].configure(state="disabled" if busy else "normal")

    # ------------------------------------------------------------------ règle de caméra
    def _show_camera_note(self):
        if self.mode != "create":
            return
        version = self._current()
        self.keep_btn.pack_forget()
        if version is None:
            self.camera_note.configure(text="")
            return
        proposed = sequence.split_camera(version["thread"])[1]
        mine = version.get("camera_sent", "")   # règle écrite par l'utilisateur pour cette proposition
        same = " ".join(proposed.lower().split()).rstrip(".") == " ".join(mine.lower().split()).rstrip(".")
        if version.get("camera_kept"):
            self.camera_note.configure(text="Votre règle est gardée telle que vous l'avez écrite.", foreground=MUTED)
        elif not proposed:
            self.camera_note.configure(text="Pas de règle de caméra dans la proposition.", foreground=WARNING)
        elif not mine:
            self.camera_note.configure(text=f"Règle proposée par Ollama : « {proposed} »", foreground=MUTED)
        elif same:
            self.camera_note.configure(text="Votre règle convient à Wan : gardée telle quelle.", foreground=MUTED)
        else:
            self.camera_note.configure(text=f"⚠ Corrigée pour Wan : « {proposed} »", foreground=WARNING)
            self.keep_btn.pack(anchor="w", pady=(6, 0))

    def _keep_camera(self):
        version = self._current()
        if version is None:
            return
        self._store_view()
        story = sequence.split_camera(version["thread"])[0]
        version["thread"] = sequence.join_camera(story, version.get("camera_sent", self.sent_camera))
        version["camera_kept"] = True
        self._show_version(self.index)

    # ------------------------------------------------------------------ demandes à Ollama
    def _status(self, text, warning=False):
        self.status.configure(text=text, foreground=WARNING if warning else MUTED)

    def start(self):
        """✨ Proposer (create) ou ↻ Recommencer (adapt)."""
        request = self.source.get("1.0", "end").strip()
        if not request:
            self._status("Écrivez d'abord ce qui se passe dans la séquence (à gauche)." if self.mode == "create"
                         else "Aucun plan à adapter.", warning=True)
            return
        self._ask("propose", request)

    def refine(self):
        version = self._current()
        instruction = self.refine_var.get().strip()
        if version is None:
            return
        if not instruction:
            self._status("Écrivez la retouche voulue dans le champ « Affiner » (ex. : « plan 2 plus lent »).",
                         warning=True)
            self.refine_entry.focus_set()
            return
        self._store_view()
        self._ask("refine", instruction)

    def rewrite(self, k):
        if self._current() is None:
            return
        self._store_view()
        self._ask("rewrite", None, plan=k)

    def _ask(self, kind, text, plan=None):
        if self.worker and self.worker.is_alive():
            return
        if self.app.is_busy():
            return
        ia = self.app.prompt_ia
        free = bool(ia.free_chroma_var.get())
        freed = release_gpu_models() if free else []
        data = ia._data()
        think = bool(ia.think_var.get())
        vision = getattr(ia, "ollama_vision", None)
        use_image = self.mode == "adapt" or bool(getattr(self, "use_image_var", None) and self.use_image_var.get())
        send_image = bool(self.image) and vision is not False and use_image
        description = self.source.get("1.0", "end").strip() if self.mode == "create" else ""
        context, request = None, text
        if self.mode == "create":
            self.tab.last_description = description
            length, count = self.length_var.get(), self.count_var.get()
            self.sent_camera = " ".join(self.camera.get("1.0", "end").split())
            story = self.thread_story if kind == "propose" else ""
            context = dict(seconds=int(length.split()[0]) if length[0].isdigit() else None,
                           plans=int(count) if count.isdigit() else None, fps=self._fps(), thread=story,
                           camera=self.sent_camera if kind == "propose" else "")
        if kind in ("refine", "rewrite"):
            version = self._current()
            context = dict(context or {}, fps=self._fps(), thread="", camera="",
                           current=sequence.proposal_text("" if send_image else version["start"], version["thread"],
                                                          version["plans"], self._fps()))
            if kind == "refine":
                context["refine"] = text
            else:
                context["rewrite"] = plan + 1
            request = description
        target = "decoupage" if (self.mode == "create" or kind != "propose") else "adaptation"
        if target == "adaptation":
            request = text
        self.job = prompt_ia.Job(ia.model_var.get(), request or "-", image_path=str(self.image) if send_image else None,
                                 keep_loaded=ia.keep_loaded_var.get(),
                                 data=data if f"{target}_system" in data else None, think=think, correct=True,
                                 target=target, free_others=free, sequence=context)
        name = self.FILES["create" if target == "decoupage" else "adapt"]
        warning = next((w for w in data.get("warnings", []) if w.startswith(name)), "")
        used = name in data.get("used", [])
        image_text = ("envoyée" if send_image else "non lue (modèle sans vision)" if self.image and vision is False
                      else "non envoyée : Ollama écrit le prompt Chroma" if self.mode == "create" else "aucune")
        extra = ""
        if self.mode == "create" and kind == "propose":
            extra = (" · Fil conducteur actuel : envoyé, à compléter" if story else "") + \
                    (" · Règle de caméra : envoyée, vérifiée pour Wan" if self.sent_camera else
                     " · Règle de caméra : choisie par Ollama")
        vram = (" · VRAM libérée avant : " + (", ".join(freed) if freed else "rien à libérer")) if free else ""
        self.info.configure(text=f"Modèle : {self.job.model} · Réflexion : {'oui' if think else 'non'} (réglages de "
                                 f"l'onglet ✍) · Consigne : {warning or (name if used else 'par défaut')} · Image de "
                                 f"départ : {image_text}{extra}{vram}.", foreground=WARNING if warning else MUTED)
        self.pending = (kind, plan)
        job, events = self.job, self.events

        def run():
            try:
                answer = job.run(on_text=lambda chunk: events.put(("chunk", chunk)),
                                 log=lambda msg: events.put(("log", msg)),
                                 on_thinking=lambda chunk: events.put(("think", chunk)))
                events.put(("done", answer))
            except prompt_ia.Cancelled:
                events.put(("cancelled", None))
            except prompt_ia.PromptIAError as e:
                events.put(("error", str(e)))
            except Exception as e:   # erreur imprévue : affichée, jamais fatale
                events.put(("error", f"Erreur inattendue : {e}\n\n{traceback.format_exc(limit=3)}"))

        self.answer = ""
        self.think_chars = 0
        self.thinking.configure(state="normal")
        self.thinking.delete("1.0", "end")
        self.thinking.configure(state="disabled")
        self._show_think_box()
        if think and not self.think_open:   # réflexion en direct : dépliée pendant la demande
            self._toggle_think()
        self.cancel_btn.configure(text="■  Arrêter")
        what = {"propose": "Ollama écrit la séquence…" if self.mode == "create" else "Ollama adapte les plans…",
                "refine": "Ollama retouche la proposition…",
                "rewrite": f"Ollama réécrit le plan {(plan or 0) + 1}…"}[kind]
        self._status(what)
        if kind == "rewrite" and plan is not None and plan < len(self.rows):
            self.rows[plan]["text"].configure(bg=blend(SOFT_BG, ACCENT, 0.18))
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()
        self._show_think_box()
        self.think_title.configure(text=self._think_label())
        self._refresh_buttons()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "chunk":
                    self.answer += payload
                    self._status(f"Réponse en cours… ({len(self.answer.split())} mots)")
                elif kind == "think":
                    self.thinking.configure(state="normal")
                    self.thinking.insert("end", payload)
                    self.thinking.see("end")
                    self.thinking.configure(state="disabled")
                    self.think_chars += len(payload)
                    self._show_think_box()
                    self._status("Le modèle réfléchit…")
                elif kind == "log":
                    self._status(payload)
                else:
                    self.worker = None
                    self.cancel_btn.configure(text="Fermer")
                    if getattr(self.job, "ollama_started", False):
                        self.app.prompt_ia.check_ollama()
                    if kind == "done":
                        self._finish(payload)
                        if self.think_open and self.think_chars:   # repliée : place aux plans (▸ pour relire)
                            self._toggle_think()
                    else:
                        self._show_version(self.index)   # couleur de la ligne en cours de réécriture
                        if kind == "cancelled":
                            self._status("Arrêté.", warning=True)
                        else:
                            self._status("Échec — voir le message.", warning=True)
                            messagebox.showerror(self.TITLES[self.mode], payload, parent=self)
                    self.think_title.configure(text=self._think_label())
                    self._refresh_buttons()
        except queue.Empty:
            pass
        try:
            self._poll_job = self.after(100, self._poll)
        except tk.TclError:
            pass

    def _finish(self, text):
        kind, plan = self.pending or ("propose", None)
        plans_text, notes = sequence.split_ollama_answer(text or self.answer)
        content = sequence.read_plans_text(plans_text, self._fps())
        parsed = [(p, n) for p, n in content["plans"] if p]
        if kind == "rewrite":
            version = dict(self._current())
            plans = list(version["plans"])
            if not parsed or plan is None or plan >= len(plans):
                self._show_version(self.index)
                self._status("Ollama n'a pas renvoyé de plan lisible : rien n'a changé.", warning=True)
                return
            new = parsed[plan] if len(parsed) == len(plans) else parsed[0]
            plans[plan] = (new[0], plans[plan][1])   # même durée
            version.update(plans=plans, notes=notes, kind="rewrite")
            self.versions = self.versions[:self.index + 1] + [version]
            self._show_version(len(self.versions) - 1)
            self._status(f"Plan {plan + 1} réécrit. ← : version d'avant.")
            return
        if not parsed:
            self._show_version(self.index)
            self.notes.configure(text="\n".join("• " + n for n in notes))
            self._status("Aucun plan lisible dans la réponse d'Ollama : réessayez (ou Réflexion décochée).",
                         warning=True)
            return
        previous = self._current()
        start = content["start"] or (previous["start"] if kind == "refine" and previous else "")   # Départ gardé
        version = dict(start=start, thread=content["thread"] or (previous or {}).get("thread", ""),
                       plans=[(p, n or 81) for p, n in parsed], notes=notes, kind=kind,
                       camera_sent=self.sent_camera if kind == "propose" else (previous or {}).get("camera_sent", ""))
        self.versions = self.versions[:self.index + 1] + [version]
        if kind == "refine":
            self.refine_var.set("")
        self._show_version(len(self.versions) - 1)
        done = {"propose": "Proposition prête", "refine": "Proposition retouchée"}[kind]
        tip = " Modifiable ici ; ↻ réécrit un plan ; « Affiner » + « Retoucher » ; ← → : versions." if self.mode == "create" \
            else " Modifiable ici."
        self._status(done + "." + tip)

    # ------------------------------------------------------------------ fin
    def _apply(self, create_image=False):
        version = self._current()
        if version is None:
            return
        self._store_view()
        text = sequence.proposal_text(version["start"], version["thread"], version["plans"], self._fps()) \
            if self.view == "rows" else self.result.get("1.0", "end")
        mode = "prompt" if self.mode == "create" and version["start"] else None
        if not self.tab.apply_plans_text(text, source="la proposition d'Ollama", title=self.TITLES[self.mode],
                                         parent=self, start_mode=mode):
            return
        image_used = self.mode == "adapt" or (self.image and self.use_image_var.get() and not version["start"])
        if image_used:   # plans écrits d'après l'image de départ actuelle : étape « Adapter » faite
            self.tab.seq.mark_adapted()
            self.tab._schedule_save()
            self.tab._update_buttons()
        if self.app.prompt_ia.keep_loaded_var.get() and self.job is not None:   # déchargé avant Wan ou Chroma
            threading.Thread(target=prompt_ia.unload, args=(self.job.model,), daemon=True).start()
        tab = self.tab
        self._close()
        if create_image:
            tab.after(150, tab.create_start_image)

    def _close(self, force=False):
        if self.worker and self.worker.is_alive() and self.job:
            self.job.cancel()
            if not force and self.cancel_btn.cget("text").startswith("■"):
                self.cancel_btn.configure(text="Fermer")
                self._status("Arrêt demandé…", warning=True)
                return
        try:
            self.after_cancel(self._poll_job)
        except (tk.TclError, ValueError):
            pass
        if self.canvas in self.app._scroll_canvases:
            self.app._scroll_canvases.remove(self.canvas)
        if getattr(self.app, "sequence_dialog", None) is self:
            self.app.sequence_dialog = None
        self.destroy()


class SequenceTab(ttk.Frame):
    """Onglet ⑦ Séquence : plusieurs clips Wan 2.2 (image → vidéo) enchaînés, chaque plan partant de la dernière
    image du précédent, puis assemblés en une vidéo (raccord net). Un prompt et une durée par plan ; Ollama est
    facultatif : « ✨ Améliorer avec Ollama… » à la demande (fenêtre de comparaison), ou case « améliorer juste
    avant de générer » (au fil de l'eau, d'après la vraie dernière image du plan précédent). Modèle, steps, CFG,
    sampler, résolution, FPS et qualité : ceux de l'onglet ⑤. Tout est enregistré dans le dossier de la séquence
    (sequences/<nom>_<date>/, voir sequence.py) : on peut fermer Emaki et reprendre plus tard."""

    FORMAT_OF_T2I = "Format de ② (Texte → Image)"
    COLOR_FIX_LABELS = {1.0: "Recalées sur le départ", 0.5: "Recalées (léger)", 0.0: "Telles quelles"}
    STEP_TIPS = {
        "describe": "Écrire les plans : « ✨ Créer avec Ollama… » à partir d'une description, ou un prompt par plan.",
        "image": "L'image de départ du plan 1 : choisie, ou créée par Chroma d'après le prompt de départ.",
        "adapt": "« 🔁 Adapter les plans à l'image de départ… » : Ollama corrige les plans d'après la vraie image. "
                 "Facultative.",
        "generate": "« Générer la séquence » : les plans à faire, puis l'assemblage.",
        "review": "Regarder la séquence assemblée et les raccords (bande sous l'aperçu) ; refaire un plan raté.",
    }
    GENERATE_TEXT = "Générer la séquence"
    PREVIEW_MAX = 480   # images gardées pour l'aperçu de la séquence entière (30 s à 16 FPS)
    STATUS_TEXT = {"todo": "à faire", "done": "✓ fait", "error": "✕ erreur", "running": "● en cours"}

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.events = queue.Queue()
        self.worker = None
        self.cancel_event = threading.Event()
        self.ollama_job = None   # amélioration automatique en cours (arrêtée par « Annuler »)
        self.seq = sequence.Sequence(name="séquence")
        self.current = 0          # plan affiché dans la carte « Plan »
        self.running_plan = None
        self._loading = False     # remplissage des champs par le code : pas de « modifié »
        self._save_job = None
        self._photos = {}
        self.root_var = tk.StringVar(value=str(sequence.SEQUENCES_DIR))
        self._build_steps()
        self.paned, left, self.generate_btn, canvas, right = split_panes(self, self.GENERATE_TEXT, self._generate)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self.sidebar_canvas, self.sidebar = canvas, left
        self._build_sidebar(left)
        self._build_preview(right)
        self._refresh_all()
        self._poll_job = self.after(100, self._poll)

    # ------------------------------------------------------------------ barre d'étapes
    def _build_steps(self):
        """« 1 Décrire → 2 Image de départ → 3 Adapter → 4 Générer → 5 Vérifier » + « Étape suivante » : guide
        sans rien imposer (un clic sur une étape montre son bouton ; tout reste faisable à la main)."""
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 14))
        self.step_buttons = {}
        for n, (key, label) in enumerate(sequence.STEPS):
            if n:
                ttk.Label(bar, text="›", style="StepSep.TLabel").pack(side="left", padx=2)
            button = ttk.Button(bar, text=f"{n + 1}  {label}", style="Step.TButton",
                                command=lambda k=key: self.show_step(k))
            button.pack(side="left")
            Tooltip(button, lambda k=key: self.STEP_TIPS[k] + self._step_state_text(k))
            self.step_buttons[key] = button
        self.next_btn = ttk.Button(bar, text="Étape suivante", style="Accent.TButton", command=self.next_step)
        self.next_btn.pack(side="right")
        Tooltip(self.next_btn, lambda: "Lance l'action logique pour avancer, d'après l'état de la séquence. Chaque "
                                       "étape reste faisable à la main, dans l'ordre que vous voulez.")
        self._steps_key = None

    def _step_state_text(self, key):
        state = self.seq.step_states().get(key)
        return {"done": "\n\n✓ Faite.", "current": "\n\n● Étape en cours.", "skipped": "\n\nPassée (des plans sont "
                "déjà générés sans adaptation).", "todo": "\n\nÀ venir."}.get(state, "")

    def _next_action(self):
        """(libellé, action) de « Étape suivante », d'après l'étape en cours."""
        seq = self.seq
        step = seq.current_step()
        if step == "describe":
            empty = next((i for i, p in enumerate(seq.plans) if not p.prompt.strip()), None)
            if not any(p.prompt.strip() for p in seq.plans):
                return "Créer avec Ollama", lambda: self.open_ollama("create")
            return f"Écrire le plan {empty + 1}", lambda: (self.select_plan(empty), self.show_step("describe"))
        if step == "image":
            if seq.start_mode != "prompt":
                return "Choisir l'image de départ", self._browse_image
            if not seq.start_prompt.strip():
                return "Écrire le prompt de départ", lambda: self.show_step("image")
            return ("Recréer l'image de départ" if seq.start_image else "Créer l'image de départ",
                    self.create_start_image)
        if step == "adapt":
            return "Adapter les plans à l'image", lambda: self.open_ollama("adapt")
        if step == "generate":
            todo = seq.first_todo()
            if todo is None:
                return "Assembler la séquence", self._generate
            return (f"Reprendre au plan {todo + 1}" if seq.done_count() else "Générer la séquence"), self._generate
        if step == "review":
            return "Voir la séquence", lambda: self.show_sequence(user=True)
        return "✓ Séquence terminée : la revoir", lambda: self.show_sequence(user=True)

    def _refresh_steps(self, busy=False):
        states = self.seq.step_states()
        label, _ = self._next_action()
        key = (tuple(states.items()), label, busy)
        if key == self._steps_key:
            return
        self._steps_key = key
        for n, (step, title) in enumerate(sequence.STEPS):
            state = states[step]
            text = {"done": f"✓  {title}", "skipped": f"{n + 1}  {title} (passée)"}.get(state, f"{n + 1}  {title}")
            style = {"done": "StepDone.TButton", "current": "StepCurrent.TButton"}.get(state, "Step.TButton")
            self.step_buttons[step].configure(text=text, style=style)
        self.next_btn.configure(text=("Étape suivante : " if not label.startswith("✓") else "") + label + "  →",
                                state="disabled" if busy else "normal")

    def next_step(self):
        if self.worker and self.worker.is_alive():
            return
        _, action = self._next_action()
        action()

    def _step_target(self, step):
        """Widget à montrer pour une étape (bouton ou champ de la colonne de gauche, ou de l'aperçu)."""
        seq = self.seq
        if step == "describe":
            return self.create_ollama_btn if not any(p.prompt.strip() for p in seq.plans) else self.prompt
        if step == "image":
            if seq.start_mode == "prompt":
                return self.start_prompt if not seq.start_prompt.strip() else self.create_start_btn
            return self.image_label
        if step == "adapt":
            return self.adapt_btn
        if step == "generate":
            return self.generate_btn
        return self.play_all_btn

    def show_step(self, step):
        """Un clic sur une étape : la colonne défile jusqu'à son bouton, qui s'allume un instant."""
        widget = self._step_target(step)
        try:
            if str(widget).startswith(str(self.sidebar)):
                self.update_idletasks()
                height = max(self.sidebar.winfo_height(), 1)
                y = widget.winfo_rooty() - self.sidebar.winfo_rooty()
                self.sidebar_canvas.yview_moveto(max(0.0, (y - 60) / height))
            if isinstance(widget, tk.Text):
                widget.focus_set()
            self._flash(widget)
        except tk.TclError:
            pass

    def _flash(self, widget, times=3):
        """Fait clignoter un bouton (style) ou un champ (bordure) pour le repérer."""
        if isinstance(widget, ttk.Button):
            original = widget.cget("style") or "TButton"
            if original == "Flash.TButton":
                return

            def toggle(n):
                try:
                    widget.configure(style="Flash.TButton" if n % 2 == 0 else original)
                    if n < times * 2 - 1:
                        self.after(260, lambda: toggle(n + 1))
                except tk.TclError:
                    pass
            toggle(0)
        elif isinstance(widget, tk.Text):
            try:
                widget.configure(highlightthickness=2, highlightbackground=ACCENT)
                self.after(1500, lambda: widget.configure(highlightthickness=1, highlightbackground=BORDER))
            except tk.TclError:
                pass

    # ------------------------------------------------------------------ UI
    def _note(self, body, text):
        label = ttk.Label(body, text=text, style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60, justify="left")
        label.pack(anchor="w", fill="x", pady=(8, 0))
        body.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - 10, 150)), add="+")
        return label

    def _build_sidebar(self, left):
        gap = dict(fill="x", pady=(0, 14))
        self.lockable = []   # champs grisés pendant la génération
        self.last_description = ""   # dernière description donnée à « ✨ Créer avec Ollama… » (rouvre la fenêtre)

        # Séquence
        outer, body = card(left, "Séquence")
        outer.pack(**gap)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Nom", style="Muted.TLabel").pack(side="left")
        self.name_var = tk.StringVar(value=self.seq.name)
        name = ttk.Entry(row, textvariable=self.name_var)
        name.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.name_var.trace_add("write", lambda *a: self._on_name())
        self.lockable.append(name)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        self.new_btn = ttk.Button(row, text="＋  Nouvelle", command=self.new_sequence)
        self.new_btn.pack(side="left", fill="x", expand=True)
        self.open_btn = ttk.Button(row, text="📂  Ouvrir…", command=self.open_sequence)
        self.open_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Button(row, text="📁  Dossier", command=self._open_folder).pack(side="left", fill="x", expand=True,
                                                                          padx=(6, 0))
        self.lockable += [self.new_btn, self.open_btn]
        Tooltip(self.open_btn, lambda: "Rouvrir une séquence (son fichier sequence.json) pour la reprendre ou la "
                                       "modifier : les plans déjà faits sont gardés.")
        self.create_ollama_btn = ttk.Button(body, text="✨  Créer avec Ollama…", command=lambda: self.open_ollama("create"))
        self.create_ollama_btn.pack(fill="x", pady=(8, 0))
        Tooltip(self.create_ollama_btn, lambda: "Décrivez la séquence en quelques phrases (ce qui se passe, dans l'ordre, "
                                                "la durée voulue) : Ollama (modèle de l'onglet ✍) propose le prompt de "
                                                "l'image de départ, le fil conducteur et les plans avec leur durée. Vous "
                                                "relisez, modifiez, puis « Remplacer les plans ». Consigne : "
                                                "decoupage.json.")
        self.lockable.append(self.create_ollama_btn)
        self.storyboard_btn = ttk.Button(body, text="🎞  Storyboard → film…", command=self.open_storyboard)
        self.storyboard_btn.pack(fill="x", pady=(8, 0))
        Tooltip(self.storyboard_btn, lambda: "Une planche de storyboard (ou une image par plan) devient un film : "
                                             "chaque case est un plan, avec ses coupes. Ollama propose les prompts, "
                                             "Chroma redessine les cases, Wan anime. Fenêtre à part (aussi : "
                                             "Storyboard.bat).")
        self.folder_label = self._note(body, "")

        # Départ : une image, ou un prompt dont Chroma crée l'image
        outer, body = card(left, "Départ (plan 1)")
        outer.pack(**gap)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(0, 8))
        self.start_mode_var = tk.StringVar(value="image")
        for value, text in (("image", "Une image"), ("prompt", "Un prompt → image Chroma")):
            radio = ttk.Radiobutton(row, text=text, value=value, variable=self.start_mode_var,
                                    command=self._on_start_mode)
            radio.pack(side="left", padx=(0, 14))
            self.lockable.append(radio)
        self.image_label = ttk.Label(body, style="Drop.TLabel", text="Cliquez pour choisir une image\n\nPNG, JPG, WEBP",
                                     cursor="hand2")
        self.image_label.pack(fill="x", ipady=40)
        self.image_label.bind("<Button-1>", lambda e: self._browse_image())
        self.image_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.image_info.pack(fill="x", pady=(8, 0))
        self.start_image_box = ttk.Frame(body, style="Inner.TFrame")
        row = ttk.Frame(self.start_image_box, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        b1 = ttk.Button(row, text="↳  Dernière image de ②", command=self._use_last_t2i)
        b1.pack(side="left", fill="x", expand=True)
        b2 = ttk.Button(row, text="↳  Image de ⑤", command=self._use_i2v_image)
        b2.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.lockable += [b1, b2]
        self.start_prompt_box = ttk.Frame(body, style="Inner.TFrame")
        ttk.Label(self.start_prompt_box, text="Prompt de l'image de départ (Chroma : décrivez la scène, la personne, "
                                              "la lumière)", style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60,
                  justify="left").pack(anchor="w", pady=(8, 4))
        self.start_prompt_parts = PromptPartsEditor(self.start_prompt_box, "chroma", preview_height=2,
                                                    split=lambda ed: self.app.split_prompt(ed),
                                                    name="seq_start", text_height=4)
        self.start_prompt_parts.pack(fill="x")
        self.start_prompt = self.start_prompt_parts.text   # aperçu : texte envoyé à Chroma
        self.start_prompt.bind("<<Modified>>", self._on_start_prompt_modified, add="+")
        self.lockable.append(self.start_prompt)
        row = ttk.Frame(self.start_prompt_box, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="Format", style="Muted.TLabel").pack(side="left")
        self.start_format_var = tk.StringVar(value=self.FORMAT_OF_T2I)
        formats = [self.FORMAT_OF_T2I] + [k for k, v in T2I_FORMATS.items() if v]
        self.start_format_combo = ttk.Combobox(row, textvariable=self.start_format_var, values=formats,
                                               state="readonly", width=28)
        self.start_format_combo.pack(side="left", padx=(8, 0), fill="x", expand=True)
        self.start_format_combo.bind("<<ComboboxSelected>>", lambda e: self._on_start_format())
        self.lockable.append(self.start_format_combo)
        self.create_start_btn = ttk.Button(self.start_prompt_box, text="🎨  Créer l'image de départ",
                                           command=self.create_start_image)
        self.create_start_btn.pack(fill="x", pady=(8, 0))
        Tooltip(self.create_start_btn, lambda: "Chroma crée l'image maintenant, avec les réglages de l'onglet ② "
                                               "(modèle, steps, CFG, sampler, seed, négatif générique) et le format "
                                               "choisi ici. Recommencez pour une autre image (seed aléatoire dans ②). "
                                               "Sans cela, « Générer la séquence » la crée d'abord.")
        self.lockable.append(self.create_start_btn)
        self.start_state = self._note(self.start_prompt_box, "")
        self.start_note = self._note(body, "Chaque plan suivant part de la dernière image du plan précédent.")

        # Fil conducteur
        outer, body = card(left, "Fil conducteur (facultatif)")
        outer.pack(**gap)
        self.thread = text_area(body, 3)
        self.thread.pack(fill="x")
        self.thread.bind("<<Modified>>", self._on_thread_modified, add="+")
        self.lockable.append(self.thread)
        self._note(body, "L'histoire ou l'ambiance de toute la séquence. Envoyé seulement à Ollama, quand il "
                         "améliore un plan : Wan, lui, ne lit que le prompt de chaque plan.")

        # Plans
        outer, body = card(left, "Plans")
        outer.pack(**gap)
        self.tree = ttk.Treeview(body, columns=("n", "dur", "state", "prompt"), show="headings", height=6,
                                 selectmode="browse", style="Plans.Treeview")
        for col, text, width, stretch in (("n", "#", 30, False), ("dur", "Durée", 60, False),
                                          ("state", "État", 80, False), ("prompt", "Prompt", 200, True)):
            self.tree.heading(col, text=text, anchor="w")
            self.tree.column(col, width=width, minwidth=width if not stretch else 80, stretch=stretch, anchor="w")
        self.tree.pack(fill="x")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._on_select())
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        for text, command, tip in (("＋", self.add_plan, "Ajouter un plan à la fin"),
                                   ("⧉", self.duplicate_plan, "Dupliquer le plan choisi (juste après)"),
                                   ("↑", lambda: self.move_plan(-1), "Monter le plan"),
                                   ("↓", lambda: self.move_plan(1), "Descendre le plan"),
                                   ("✕", self.delete_plan, "Supprimer le plan choisi")):
            button = ttk.Button(row, text=text, width=4, command=command)
            button.pack(side="left", padx=(0, 6))
            Tooltip(button, lambda t=tip: t + ". Les plans qui suivent un changement sont à refaire.")
            self.lockable.append(button)
        self.total_label = ttk.Label(body, text="", style="Muted.TLabel")
        self.total_label.pack(anchor="w", pady=(6, 0))
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        save_txt = ttk.Button(row, text="📄  Enregistrer en texte…", command=self.export_text)
        save_txt.pack(side="left", fill="x", expand=True)
        load_txt = ttk.Button(row, text="📄  Charger un texte…", command=self.import_text)
        load_txt.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.lockable.append(load_txt)
        self.adapt_btn = ttk.Button(body, text="🔁  Adapter les plans à l'image de départ…",
                                    command=lambda: self.open_ollama("adapt"))
        self.adapt_btn.pack(fill="x", pady=(8, 0))
        Tooltip(self.adapt_btn, lambda: "Ollama regarde la vraie image de départ (choisie, ou créée par Chroma) et "
                                        "corrige dans les plans ce qui ne colle pas : sujet, vêtements, directions, "
                                        "lieu. Nombre de plans, durées et actions gardés. Consigne : adaptation.json.")
        self.lockable.append(self.adapt_btn)
        Tooltip(save_txt, lambda: "Enregistre les prompts dans un fichier texte simple : « 1 (5,1 s) : … », « 2 (3,1 s) : "
                                  "… » (durée de chaque plan entre parenthèses ; et "
                                  "« Fil conducteur : … » s'il y en a un), à garder, modifier dans le Bloc-notes ou "
                                  "réutiliser. Une copie, plans.txt, est aussi tenue à jour dans le dossier de la "
                                  "séquence.")
        Tooltip(load_txt, lambda: "Remplace les plans par ceux d'un fichier texte : une ligne « 1 : phrase », "
                                  "« 2 (3 s) : phrase »… (durée facultative, en secondes ou « 81 images » ; aussi « 1. », "
                                  "« 1) », « Plan 1 : ») ; une ligne sans numéro "
                                  "continue le plan d'avant ; sans aucun numéro, un plan par paragraphe. Les plans "
                                  "dont le prompt et la durée n'ont pas changé (depuis le début) restent faits ; sans "
                                  "durée dans le fichier, celle du plan est gardée.")

        # Plan choisi
        outer, body = card(left, "Plan")
        outer.pack(**gap)
        self.plan_title = outer.winfo_children()[0].winfo_children()[0]
        self.prompt_parts = PromptPartsEditor(body, "wan", split=lambda ed: self.app.split_prompt(ed),
                                              name="seq_plan", text_height=6)
        self.prompt_parts.pack(fill="x")
        self.prompt = self.prompt_parts.text   # aperçu : texte envoyé à Wan pour ce plan
        self.prompt.bind("<<Modified>>", self._on_prompt_modified, add="+")
        self.negative = tk.Text(hidden_holder(self), height=1)   # Wan AIO, CFG 1 : sans négatif (fenêtre ✨)
        self.lockable.append(self.prompt)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="Durée", style="Muted.TLabel").pack(side="left")
        self.frames_var = tk.StringVar()
        self.frames_combo = ttk.Combobox(row, textvariable=self.frames_var, state="readonly", width=22)
        self.frames_combo.pack(side="left", padx=(8, 0))
        self.frames_combo.bind("<<ComboboxSelected>>", lambda e: self._on_frames())
        self.lockable.append(self.frames_combo)
        self.auto_var = tk.BooleanVar(value=False)
        self.auto_check = ttk.Checkbutton(body, variable=self.auto_var, command=self._on_auto,
                                          text="Améliorer avec Ollama avant de le générer")
        self.auto_check.pack(anchor="w", pady=(8, 0))
        Tooltip(self.auto_check, lambda: "Au fil de l'eau : au moment de générer ce plan, Ollama regarde sa vraie "
                                         "image de départ (la fin du plan précédent), lit le fil conducteur et les "
                                         "plans d'avant, et réécrit le prompt pour Wan. Votre texte reste tel quel "
                                         "ici ; le prompt envoyé s'affiche en dessous. Ollama absent : votre prompt "
                                         "sert tel quel, rien ne plante.")
        self.lockable.append(self.auto_check)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        self.improve_btn = ttk.Button(row, text="✨  Améliorer avec Ollama…", command=self.improve_now)
        self.improve_btn.pack(side="left", fill="x", expand=True)
        Tooltip(self.improve_btn, lambda: "À la demande : Ollama (modèle de l'onglet ✍) réécrit ce prompt pour Wan "
                                          "en gardant son sens, avec l'image de départ du plan si elle existe déjà "
                                          "(plan 1, ou plan précédent fait). Original et proposition côte à côte : "
                                          "vous gardez ou non. Consigne modifiable : sequence.json.")
        self.plan_btn = ttk.Button(row, text="▶  Générer ce plan", command=self.generate_plan)
        self.plan_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))
        Tooltip(self.plan_btn, lambda: "Génère seulement ce plan (le précédent doit être fait) : pour essayer, ou "
                                       "refaire un plan raté. Les plans suivants sont alors à refaire.")
        self.used_label = self._note(body, "")

        # Seed et réglages
        outer, body = card(left, "Seed et réglages vidéo")
        outer.pack(**gap)
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x")
        self.seed_mode_var = tk.StringVar(value=sequence.SEED_MODES["incremented"])
        mode = ttk.Combobox(row, textvariable=self.seed_mode_var, values=list(sequence.SEED_MODES.values()),
                            state="readonly", width=24)
        mode.pack(side="left")
        mode.bind("<<ComboboxSelected>>", lambda e: self._on_seed())
        self.seed_var = tk.StringVar(value="")
        self.seed_entry = ttk.Entry(row, textvariable=self.seed_var, width=12)
        self.seed_entry.pack(side="left", padx=(8, 0), fill="x", expand=True)
        self.seed_entry.bind("<FocusOut>", lambda e: self._on_seed())
        self.lockable += [mode, self.seed_entry]
        Tooltip(self.seed_entry, lambda: "Seed du plan 1 (vide : tiré au hasard). Incrémenté : +1 à chaque plan. "
                                         "Le seed de chaque plan fait est enregistré dans sequence.json.")
        self.settings_label = self._note(body, "")
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="Couleurs aux raccords", style="Muted.TLabel").pack(side="left")
        self.color_fix_var = tk.StringVar(value=self.COLOR_FIX_LABELS[1.0])
        color = ttk.Combobox(row, textvariable=self.color_fix_var, values=list(self.COLOR_FIX_LABELS.values()),
                             state="readonly", width=24)
        color.pack(side="left", padx=(8, 0), fill="x", expand=True)
        color.bind("<<ComboboxSelected>>", lambda e: self._on_color_fix())
        Tooltip(color, lambda: "Chaque plan part d'une image déjà passée par Wan : sur plusieurs plans, saturation, "
                               "contraste et teinte dérivent. Recalées : la dernière image de chaque plan reprend les "
                               "couleurs de l'image de départ (écarts bornés) avant de servir de départ au plan "
                               "suivant. Léger : à moitié. Telles quelles : si la lumière doit changer au cours de la "
                               "séquence (coucher de soleil, passage à l'intérieur). S'applique aux plans générés "
                               "ensuite.")
        self.lockable.append(color)
        self.keep_wan_var = tk.BooleanVar(value=True)
        keep = ttk.Checkbutton(body, variable=self.keep_wan_var, text="Garder Wan en mémoire entre les plans")
        keep.pack(anchor="w", pady=(8, 0))
        Tooltip(keep, lambda: "Plus rapide : l'encodeur de texte, le VAE et le transformer sont chargés une fois, au "
                              "plan 1, puis rangés dans la RAM entre deux plans (le GPU reste libre pour Ollama). "
                              "Coût : quelques Go de RAM pendant la génération, rendus à la fin. Décochez si la RAM "
                              "manque (chaque plan recharge alors tout, comme dans ⑤).")
        self.lockable.append(keep)
        ttk.Button(body, text="Voir les réglages de ⑤", command=lambda: self.app.notebook.select(self.app.i2v_tab)
                   ).pack(anchor="w", pady=(8, 0))

    def _build_preview(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Prévisualisation", style="CardTitle.TLabel").pack(side="left")
        self.play_all_btn = ttk.Button(head, text="▶  Séquence entière", style="Accent.TButton",
                                       command=self.show_sequence, state="disabled")
        self.play_all_btn.pack(side="right")
        self.external_btn = ttk.Button(head, text="Ouvrir dans le lecteur", command=self._open_external,
                                       state="disabled")
        self.external_btn.pack(side="right", padx=8)
        self.video_name = ttk.Label(head, text="", style="Muted.TLabel")
        self.video_name.pack(side="right", padx=8)
        self.player = VideoPlayer(body)
        self.player.pack(fill="both", expand=True)
        self.shown_video = None

        # raccords : image de départ puis dernière image de chaque plan
        strip_outer, strip = card(right, "Raccords")
        strip_outer.grid(row=1, column=0, sticky="ew", pady=(20, 0))
        self.strip_canvas = tk.Canvas(strip, height=124, highlightthickness=0, bg=CARD)
        self.strip_canvas.pack(fill="x")
        self.strip_scroll = ttk.Scrollbar(strip, orient="horizontal", command=self.strip_canvas.xview)
        self.strip_canvas.configure(xscrollcommand=self._strip_scrolled)
        self.strip = ttk.Frame(self.strip_canvas, style="Inner.TFrame")
        self.strip_canvas.create_window(0, 0, window=self.strip, anchor="nw")
        self.strip.bind("<Configure>", lambda e: self.strip_canvas.configure(
            scrollregion=self.strip_canvas.bbox("all")))
        self.strip_canvas.bind("<Shift-MouseWheel>", lambda e: self.strip_canvas.xview_scroll(
            -1 if e.delta > 0 else 1, "units"))

        outer, body = card(right)
        outer.grid(row=2, column=0, sticky="ew", pady=(20, 0))
        self.panel = ProgressPanel(body)
        self.panel.pack(fill="x")

    def _strip_scrolled(self, first, last):
        """Barre de défilement des raccords : affichée seulement s'ils dépassent la largeur."""
        self.strip_scroll.set(first, last)
        needed = float(first) > 0 or float(last) < 1
        if needed and not self.strip_scroll.winfo_ismapped():
            self.strip_scroll.pack(fill="x", pady=(6, 0))
        elif not needed and self.strip_scroll.winfo_ismapped():
            self.strip_scroll.pack_forget()

    # ------------------------------------------------------------------ affichage
    def _frames_label(self, frames):
        try:
            fps = max(int(self.app.fps_var.get()), 1)
        except (tk.TclError, ValueError, AttributeError):
            fps = 16
        return f"{frames} images · {frames / fps:.1f} s".replace(".", ",")

    def _frames_from_label(self, label):
        try:
            return int(str(label).split()[0])
        except (ValueError, IndexError):
            return 81

    def _refresh_all(self):
        self._loading = True
        try:
            self.name_var.set(self.seq.name)
            self.thread.delete("1.0", "end")
            self.thread.insert("1.0", self.seq.thread)
            self.thread.edit_modified(False)
            self.seed_mode_var.set(sequence.SEED_MODES.get(self.seq.seed_mode, sequence.SEED_MODES["incremented"]))
            self.seed_var.set("" if self.seq.seed is None else str(self.seq.seed))
            self.start_mode_var.set(self.seq.start_mode)
            if not prompt_parts.same(self.start_prompt.get("1.0", "end-1c"), self.seq.start_prompt, "chroma"):
                state = self.start_prompt.cget("state")
                self.start_prompt.configure(state="normal")
                self.start_prompt.delete("1.0", "end")
                self.start_prompt.insert("1.0", self.seq.start_prompt)
                self.start_prompt.edit_reset()
                self.start_prompt.configure(state=state)
            self.start_prompt.edit_modified(False)
            self.start_format_var.set(self.seq.start_format or self.FORMAT_OF_T2I)
            fix = min(self.COLOR_FIX_LABELS, key=lambda v: abs(v - float(self.seq.color_fix)))
            self.color_fix_var.set(self.COLOR_FIX_LABELS[fix])
        finally:
            self._loading = False
        self._show_start_mode()
        self.current = min(self.current, len(self.seq.plans) - 1)
        self._refresh_folder()
        self._refresh_image()
        self._refresh_tree()
        self._show_plan(self.current)
        self._refresh_strip()
        self._refresh_settings()

    def _refresh_folder(self):
        if self.seq.folder:
            text = f"Dossier : {self.seq.path}  ·  enregistrée automatiquement"
        else:
            text = (f"Pas encore de dossier : il est créé dans {self.root_var.get()} dès que la séquence a une "
                    "image ou un prompt.")
        self.folder_label.configure(text=text)

    def _refresh_image(self):
        path = self.seq.start_image
        if not path:
            self._photos.pop("start", None)
            self.image_label.configure(image="", text="L'image de départ sera créée par Chroma\nà partir du prompt "
                                       "ci-dessous" if self.seq.start_mode == "prompt"
                                       else "Cliquez pour choisir une image\n\nPNG, JPG, WEBP")
            self.image_label.pack_configure(ipady=40)
            self.image_info.configure(text="")
            return
        try:
            with Image.open(path) as im:
                thumb = im.convert("RGB")
                size = thumb.size
                thumb.thumbnail((SIDEBAR_WIDTH - 50, 200), Image.Resampling.LANCZOS)
        except Exception:
            return
        self._photos["start"] = ImageTk.PhotoImage(thumb)
        self.image_label.configure(image=self._photos["start"], text="")
        self.image_label.pack_configure(ipady=0)
        wan = f"  ·  vidéo {self.seq.width}×{self.seq.height}" if self.seq.width else ""
        how = "créée par Chroma" if self.seq.start_image_prompt else "cliquez pour changer"
        self.image_info.configure(text=f"{size[0]}×{size[1]}{wan}  ·  {how}")

    def _refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        for i, plan in enumerate(self.seq.plans):
            state = "running" if i == self.running_plan else plan.status
            text = prompt_parts.plain(plan.prompt, "wan") or "(prompt vide)"
            mark = " ✨" if plan.auto_improve else ""
            self.tree.insert("", "end", iid=str(i), values=(i + 1, f"{plan.frames / self._fps():.1f} s".replace(
                ".", ","), self.STATUS_TEXT.get(state, state), text[:90] + mark))
        if self.seq.plans:
            self.tree.selection_set(str(self.current))
            self.tree.see(str(self.current))
        done = self.seq.done_count()
        self.total_label.configure(text=f"{done} plan{'s' if done > 1 else ''} fait{'s' if done > 1 else ''} sur "
                                        f"{len(self.seq.plans)} · séquence de "
                                        f"{self.seq.total_seconds():.1f} s".replace(".", ","))
        self._update_buttons()

    def _fps(self):
        try:
            return max(int(self.app.fps_var.get()), 1)
        except (tk.TclError, ValueError, AttributeError):
            return 16

    def _show_plan(self, index):
        self.current = max(0, min(index, len(self.seq.plans) - 1))
        plan = self.seq.plans[self.current]
        self._loading = True
        try:
            self.plan_title.configure(text=f"Plan {self.current + 1} / {len(self.seq.plans)}")
            if not prompt_parts.same(self.prompt.get("1.0", "end-1c"), plan.prompt, "wan"):
                state = self.prompt.cget("state")
                self.prompt.configure(state="normal")   # grisé pendant la génération : rempli quand même
                self.prompt.delete("1.0", "end")
                self.prompt.insert("1.0", plan.prompt)
                self.prompt.edit_reset()
                self.prompt.configure(state=state)
            self.prompt.edit_modified(False)
            values = [self._frames_label(n) for n in sequence.FRAME_CHOICES]
            if plan.frames not in sequence.FRAME_CHOICES:
                values.append(self._frames_label(plan.frames))
            self.frames_combo.configure(values=values)
            self.frames_var.set(self._frames_label(plan.frames))
            self.auto_var.set(plan.auto_improve)
        finally:
            self._loading = False
        self._refresh_used()
        self._update_buttons()

    def _refresh_used(self):
        plan = self.seq.plans[self.current]
        parts = []
        if plan.done:
            parts.append(f"Fait (seed {plan.seed}).")
            if plan.used_prompt and " ".join(plan.used_prompt.split()) != " ".join(plan.prompt.split()):
                parts.append("Prompt envoyé à Wan (amélioré par Ollama) : " + plan.used_prompt)
        elif plan.status == "error":
            parts.append("Erreur : " + plan.error)
        elif self.current and not self.seq.plans[self.current - 1].done:
            parts.append(f"Part de la fin du plan {self.current} (pas encore généré).")
        self.used_label.configure(text="  ".join(parts), foreground=DANGER if plan.status == "error" else MUTED)

    def _refresh_settings(self):
        a = self.app
        try:
            text = (f"Réglages de l'onglet ⑤ : {short_path(a.checkpoint.get())} · {a.resolution.get()} · "
                    f"{a.steps_var.get()} steps · CFG {a.cfg_var.get():g} · {a.sampler_var.get()} · "
                    f"{a.fps_var.get()} FPS · {a.quality_var.get()}.")
        except (tk.TclError, AttributeError, ValueError):
            text = "Réglages de l'onglet ⑤ Image → Vidéo."
        self.settings_label.configure(text=text + " Sans prompt négatif (Wan AIO, CFG 1).")

    def _refresh_strip(self):
        for child in self.strip.winfo_children():
            child.destroy()
        items = [("Départ", self.seq.start_image, None)]
        for i, plan in enumerate(self.seq.plans):
            path = self.seq.start_for(i + 1) if plan.done and i + 1 <= len(self.seq.plans) else None
            items.append((f"fin {i + 1}", path, i))
        for n, (text, path, index) in enumerate(items):
            box = ttk.Frame(self.strip, style="Inner.TFrame")
            box.pack(side="left", padx=(0, 8))
            label = ttk.Label(box, text="—", style="Drop.TLabel", anchor="center", cursor="hand2")
            photo = None
            if path is not None and Path(path).is_file():
                try:
                    with Image.open(path) as im:
                        thumb = im.convert("RGB")
                        thumb.thumbnail((104, 64), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(thumb)
                except Exception:
                    photo = None
            if photo is not None:
                self._photos[f"strip{n}"] = photo
                label.configure(image=photo, text="")
            else:
                label.configure(width=12)
            label.pack()
            ttk.Label(box, text=text, style="Muted.TLabel").pack()
            target = 0 if index is None else index
            label.bind("<Button-1>", lambda e, t=target: self.select_plan(t))
            running = bool(self.worker and self.worker.is_alive())
            if index is not None and self.seq.plans[index].done:   # raccord raté : refaire le plan qui y finit
                redo = ttk.Button(box, text="↻ Refaire", style="Mini.TButton",
                                  command=lambda i=index: self.redo_from(i),
                                  state="disabled" if running else "normal")
                redo.pack(pady=(4, 0))
                Tooltip(redo, lambda i=index: f"Refait le plan {i + 1} (celui qui finit sur ce raccord) et les plans "
                                              "suivants, avec d'autres seeds. Les plans d'avant sont gardés.")
            elif index is None and self.seq.start_mode == "prompt" and self.seq.start_image:
                redo = ttk.Button(box, text="↻ Recréer", style="Mini.TButton", command=self.create_start_image,
                                  state="disabled" if running else "normal")
                redo.pack(pady=(4, 0))
                Tooltip(redo, lambda: "Chroma recrée l'image de départ (tous les plans seront à refaire).")

    def redo_from(self, index):
        """« ↻ Refaire » sous le raccord « fin N » : plans N et suivants refaits (autres seeds), puis assemblage ;
        les plans 1 à N−1 ne sont pas recalculés."""
        if self.worker and self.worker.is_alive():
            return
        if self.app.is_busy():
            return
        count = len(self.seq.plans) - index
        kept = (f"Les plans 1 à {index} sont gardés." if index > 1 else
                "Le plan 1 est gardé." if index == 1 else "Aucun plan n'est gardé.")
        what = f"le plan {index + 1}" + (f" et les {count - 1} suivants" if count > 2 else
                                         " et le suivant" if count == 2 else "")
        if not messagebox.askyesno("Refaire depuis ce raccord",
                                   f"Refaire {what}, avec d'autres seeds ?\n\n{kept} Les anciens clips sont "
                                   "remplacés.", parent=self.winfo_toplevel()):
            return
        self.seq.redo_from(index)
        self.panel.write(f"Reprise depuis le raccord du plan {index + 1} : {what} à refaire.")
        self.select_plan(index)
        self._refresh_tree()
        self._refresh_strip()
        self._refresh_used()
        self._schedule_save()
        self._generate()

    def _update_buttons(self):
        running = bool(self.worker and self.worker.is_alive())
        busy = running or (self.app.gpu_busy() if hasattr(self.app, "gpu_busy") else False)
        plan_ok = self.current == 0 or self.seq.plans[self.current - 1].done
        has_output = bool(self.seq.output and self.seq.file(self.seq.output).is_file())
        todo = self.seq.first_todo()
        self._refresh_steps(busy)
        key = (running, busy, plan_ok, has_output, bool(self.shown_video), todo, self.seq.done_count())
        if key == getattr(self, "_buttons_key", None):   # appelé souvent (boucle de l'onglet) : rien à refaire
            return
        self._buttons_key = key
        for widget in self.lockable:
            try:
                if isinstance(widget, tk.Text):
                    widget.configure(state="disabled" if running else "normal")
                elif isinstance(widget, ttk.Combobox):
                    widget.configure(state="disabled" if running else "readonly")
                else:
                    widget.configure(state="disabled" if running else "normal")
            except tk.TclError:
                pass
        self.improve_btn.configure(state="disabled" if busy else "normal")
        self.plan_btn.configure(state="disabled" if busy or not plan_ok else "normal")
        self.play_all_btn.configure(state="normal" if has_output else "disabled")
        self.external_btn.configure(state="normal" if self.shown_video else "disabled")
        if not running:
            text = self.GENERATE_TEXT if todo in (None, 0) and not self.seq.done_count() else (
                f"Reprendre au plan {todo + 1}" if todo is not None else "Assembler à nouveau")
            self.generate_btn.configure(text=text)

    # ------------------------------------------------------------------ modifications
    def _ensure_folder(self):
        """Dossier de la séquence, créé au premier besoin (pas de dossier vide pour un onglet juste ouvert)."""
        if not self.seq.folder:
            folder = sequence.new_folder(self.seq.name, self.root_var.get().strip() or None)
            folder.mkdir(parents=True, exist_ok=True)
            self.seq.folder = str(folder)
            self.seq.created = time.strftime("%Y-%m-%d %H:%M")
            self._refresh_folder()
        return self.seq.path

    def _meaningful(self):
        return bool(self.seq.start_image or self.seq.thread.strip() or any(p.prompt.strip() for p in self.seq.plans))

    def _schedule_save(self):
        if self._save_job:
            self.after_cancel(self._save_job)
        self._save_job = self.after(600, self.save)

    def save(self):
        self._save_job = None
        if not self.seq.folder and not self._meaningful():
            return
        try:
            self._ensure_folder()
            self.seq.save()
        except OSError as e:
            self.panel.write(f"Enregistrement de la séquence impossible : {e}")

    def _invalidate(self, index, why):
        changed = self.seq.invalidate_from(index)
        if changed:
            first, last = changed[0] + 1, changed[-1] + 1
            which = f"plan {first}" if first == last else f"plans {first} à {last}"
            self.panel.write(f"{why} : {which} à refaire.")
        return changed

    def _on_name(self):
        if self._loading:
            return
        self.seq.name = self.name_var.get().strip() or "séquence"
        self._schedule_save()

    def _on_thread_modified(self, event=None):
        if not self.thread.edit_modified():
            return
        self.thread.edit_modified(False)
        if self._loading:
            return
        self.seq.thread = self.thread.get("1.0", "end-1c")
        self._schedule_save()

    def _on_prompt_modified(self, event=None):
        if not self.prompt.edit_modified():
            return
        self.prompt.edit_modified(False)
        if self._loading:
            return
        self._prompt_changed()

    def _prompt_changed(self):
        plan = self.seq.plans[self.current]
        text = " ".join(prompt_for_transfer(self.prompt).splitlines())   # étiqueté, sur une ligne (plans.txt)
        if text == plan.prompt:
            return
        if prompt_parts.same(text, plan.prompt, "wan"):   # seulement le rangement dans les cases
            plan.prompt = text
            self._schedule_save()
            return
        plan.prompt = text
        if plan.status != "todo":
            self._invalidate(self.current, f"Prompt du plan {self.current + 1} modifié")
            self._refresh_strip()
            self._refresh_used()
        self._refresh_tree()
        self._schedule_save()

    def on_prompt_replaced(self):
        """Appelé par la fenêtre ✨ après « Remplacer le prompt »."""
        self._prompt_changed()

    def _on_frames(self):
        if self._loading:
            return
        plan = self.seq.plans[self.current]
        frames = self._frames_from_label(self.frames_var.get())
        if frames == plan.frames:
            return
        plan.frames = frames
        self._invalidate(self.current, f"Durée du plan {self.current + 1} modifiée")
        self._refresh_tree()
        self._refresh_strip()
        self._refresh_used()
        self._schedule_save()

    def _on_auto(self):
        self.seq.plans[self.current].auto_improve = bool(self.auto_var.get())
        self._refresh_tree()
        self._schedule_save()

    def _on_seed(self):
        if self._loading:
            return
        self.seq.seed_mode = next((k for k, v in sequence.SEED_MODES.items() if v == self.seed_mode_var.get()),
                                  "incremented")
        text = self.seed_var.get().strip()
        try:
            self.seq.seed = int(text) if text else None
        except ValueError:
            self.seed_var.set("" if self.seq.seed is None else str(self.seq.seed))
            messagebox.showwarning("Seed", "Seed invalide : entrez un nombre entier, ou laissez vide (aléatoire).",
                                   parent=self.winfo_toplevel())
            return
        self._schedule_save()

    def select_plan(self, index):
        if 0 <= index < len(self.seq.plans):
            self.tree.selection_set(str(index))   # l'événement de sélection, en différé, verra le même plan
            self.tree.see(str(index))
            if index != self.current:
                self._show_plan(index)
                self._show_plan_video(index)

    def _on_select(self):
        """Clic dans la liste. Les sélections faites par le code (rafraîchissement de la liste) arrivent ici en
        différé : même plan, rien à faire (sinon un texte tapé entre-temps serait remplacé)."""
        selection = self.tree.selection()
        if not selection:
            return
        index = int(selection[0])
        if index == self.current or not 0 <= index < len(self.seq.plans):
            return
        self._show_plan(index)
        self._show_plan_video(index)

    def _show_plan_video(self, index):
        plan = self.seq.plans[index]
        if plan.done and self.seq.file(plan.video).is_file():
            self._load_video(self.seq.file(plan.video), f"Plan {index + 1}")

    def add_plan(self):
        last = self.seq.plans[-1] if self.seq.plans else sequence.Plan()
        self.seq.plans.append(sequence.Plan(frames=last.frames, auto_improve=last.auto_improve))
        self.seq.output = ""
        self.current = len(self.seq.plans) - 1
        self._refresh_tree()
        self._show_plan(self.current)
        self._refresh_strip()
        self._schedule_save()
        self.prompt.focus_set()

    def duplicate_plan(self):
        plan = self.seq.plans[self.current]
        copy = sequence.Plan(prompt=plan.prompt, frames=plan.frames, auto_improve=plan.auto_improve)
        self.seq.plans.insert(self.current + 1, copy)
        self._invalidate(self.current + 1, "Plan dupliqué")
        self.current += 1
        self._refresh_tree()
        self._show_plan(self.current)
        self._refresh_strip()
        self._schedule_save()

    def move_plan(self, delta):
        i, j = self.current, self.current + delta
        if not 0 <= j < len(self.seq.plans):
            return
        plans = self.seq.plans
        plans[i], plans[j] = plans[j], plans[i]
        self._invalidate(min(i, j), "Ordre des plans changé")
        self.current = j
        self._refresh_tree()
        self._show_plan(j)
        self._refresh_strip()
        self._schedule_save()

    def delete_plan(self):
        if len(self.seq.plans) <= 1:
            messagebox.showinfo("Plans", "Une séquence garde au moins un plan.", parent=self.winfo_toplevel())
            return
        i = self.current
        plan = self.seq.plans[i]
        if plan.prompt.strip() and not messagebox.askyesno(
                "Supprimer le plan", f"Supprimer le plan {i + 1} ?\n\nLes plans suivants partaient de sa fin : "
                                     "ils seront à refaire (les fichiers restent dans le dossier).",
                parent=self.winfo_toplevel()):
            return
        del self.seq.plans[i]
        self._invalidate(i, f"Plan {i + 1} supprimé")
        self.seq.output = ""
        self.current = min(i, len(self.seq.plans) - 1)
        self._refresh_tree()
        self._show_plan(self.current)
        self._refresh_strip()
        self._schedule_save()

    # ------------------------------------------------------------------ Ollama : créer, adapter
    def open_ollama(self, mode):
        """« ✨ Créer avec Ollama… » ou « 🔁 Adapter les plans à l'image de départ… » (SequenceOllamaDialog)."""
        dialog = getattr(self.app, "sequence_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return None
        if self.worker and self.worker.is_alive():
            return None
        self._prompt_changed()
        if mode == "adapt":
            if not self.seq.start_image:
                messagebox.showinfo("Adapter les plans", "Pas encore d'image de départ : choisissez-la, ou créez-la "
                                                         "(« 🎨 Créer l'image de départ »), puis adaptez les plans.",
                                    parent=self.winfo_toplevel())
                return None
            if not any(p.prompt.strip() for p in self.seq.plans):
                messagebox.showinfo("Adapter les plans", "Aucun plan à adapter : écrivez d'abord les plans.",
                                    parent=self.winfo_toplevel())
                return None
        if self.app.is_busy():
            return None
        self.app.sequence_dialog = SequenceOllamaDialog(self, mode)
        return self.app.sequence_dialog

    # ------------------------------------------------------------------ texte simple
    def export_text(self, path=None):
        """Les prompts et durées dans un fichier texte « 1 (5,1 s) : … » (voir sequence.plans_to_text)."""
        self._prompt_changed()
        self.seq.fps = self._fps()
        if path is None:
            folder = self.seq.path if self.seq.folder else Path(self.root_var.get().strip() or sequence.SEQUENCES_DIR)
            path = filedialog.asksaveasfilename(
                title="Enregistrer les plans en texte", defaultextension=".txt",
                initialfile=f"{sequence.slug(self.seq.name)}_plans.txt",
                initialdir=folder if folder.is_dir() else None, filetypes=[("Texte", "*.txt"), ("Tous", "*.*")])
            if not path:
                return None
        try:
            Path(path).write_text(sequence.plans_to_text(self.seq), encoding="utf-8")
        except OSError as e:
            messagebox.showerror("Enregistrer en texte", f"Écriture impossible :\n{e}", parent=self.winfo_toplevel())
            return None
        self.panel.write(f"Plans enregistrés en texte (avec leur durée) : {path}")
        return path

    def import_text(self, path=None):
        """Remplace les plans par ceux d'un fichier texte. Les plans du début dont le prompt est le même restent
        faits ; la durée et la case Ollama de chaque plan sont gardées par numéro."""
        if self.worker and self.worker.is_alive():
            return False
        if path is None:
            folder = self.seq.path if self.seq.folder else Path(self.root_var.get().strip() or sequence.SEQUENCES_DIR)
            path = filedialog.askopenfilename(title="Charger des plans (texte)",
                                              initialdir=folder if folder.is_dir() else None,
                                              filetypes=[("Texte", "*.txt"), ("Tous", "*.*")])
            if not path:
                return False
        try:
            data = Path(path).read_bytes()
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:   # fichier enregistré en ANSI par un ancien Bloc-notes
                text = data.decode("cp1252", errors="replace")
        except OSError as e:
            messagebox.showerror("Charger un texte", f"Lecture impossible :\n{e}", parent=self.winfo_toplevel())
            return False
        return self.apply_plans_text(text, source=Path(path).name)

    def apply_plans_text(self, text, source="", title="Charger un texte", parent=None, start_mode=None):
        """Remplace les plans par ceux d'un texte « 1 (5 s) : … » (fichier, ou proposition d'Ollama). Les plans du
        début dont le prompt et la durée sont les mêmes restent faits ; la case Ollama est gardée par numéro.
        start_mode : « prompt » pour passer au départ par prompt si le texte a une ligne « Départ : »."""
        if self.worker and self.worker.is_alive():
            return False
        parent = parent or self.winfo_toplevel()
        self.seq.fps = self._fps()
        content = sequence.read_plans_text(text, self.seq.fps)
        thread, parsed = content["thread"], content["plans"]
        parsed = [(p, n) for p, n in parsed if p]
        prompts = [p for p, _ in parsed]
        if not prompts:
            messagebox.showwarning(title, "Aucun plan trouvé.\n\nFormat attendu : une ligne par plan, « 1 (5 s) : "
                                          "phrase », « 2 (3 s) : phrase »…", parent=parent)
            return False
        self._prompt_changed()
        old = self.seq.plans
        kept = 0   # plans du début inchangés : restent faits
        while kept < min(len(old), len(prompts)) and prompt_parts.same(old[kept].prompt,
                                                                                     prompts[kept], "wan") and parsed[kept][1] in (None, old[kept].frames):
            kept += 1
        redo = [i for i in range(kept, len(old)) if old[i].status != "todo"]
        has_text = any(p.prompt.strip() for p in old)
        if has_text and not messagebox.askyesno(
                title, f"Remplacer les {len(old)} plan(s) actuels par ces {len(prompts)} plan(s) ?"
                       + (f"\n\nLes plans {kept + 1} et suivants seront à refaire." if redo else ""), parent=parent):
            return False
        plans = []
        for i, (prompt, frames) in enumerate(parsed):
            if i < kept:
                plans.append(old[i])
                continue
            model = old[i] if i < len(old) else (old[-1] if old else sequence.Plan())
            plans.append(sequence.Plan(prompt=prompt, frames=frames or model.frames,
                                       auto_improve=old[i].auto_improve if i < len(old) else False))
        self.seq.plans = plans
        if len(plans) != len(old) or redo:
            self.seq.output = ""
        if thread and thread != self.seq.thread:
            self.seq.thread = thread
            self.panel.write("Fil conducteur mis à jour : " + thread)
        if content["start"]:   # ligne « Départ : » : prompt de l'image de départ
            self.seq.start_prompt = content["start"]
            if start_mode == "prompt" or not self.seq.start_image or self.seq.start_image_prompt:
                self.seq.start_mode = "prompt"
        self.current = min(self.current, len(plans) - 1)
        self._refresh_all()
        self._schedule_save()
        self.panel.write(f"{len(plans)} plan(s) chargé(s)" + (f" depuis {source}" if source else "")
                         + (f" ; {kept} plan(s) inchangé(s) gardé(s)" if kept else "") + ".")
        return True

    # ------------------------------------------------------------------ séquences
    def new_sequence(self):
        if self._meaningful() and not messagebox.askyesno(
                "Nouvelle séquence", "Commencer une nouvelle séquence ?\n\nL'actuelle reste enregistrée dans son "
                                     "dossier : « Ouvrir… » la rouvre.", parent=self.winfo_toplevel()):
            return
        self.save()
        self.seq = sequence.Sequence(name="séquence")
        self.current = 0
        self._clear_video()
        self._refresh_all()

    def open_sequence(self, path=None):
        if path is None:
            root = Path(self.root_var.get().strip() or sequence.SEQUENCES_DIR)
            path = filedialog.askopenfilename(title="Ouvrir une séquence", initialdir=root if root.is_dir() else None,
                                              filetypes=[("Séquence Emaki", sequence.FILE), ("JSON", "*.json")])
            if not path:
                return
        try:
            seq = sequence.Sequence.load(path)
        except Exception as e:
            messagebox.showerror("Ouvrir une séquence", f"Séquence illisible :\n{e}", parent=self.winfo_toplevel())
            return False
        self.save()
        self.seq = seq
        self.current = 0
        self._clear_video()
        self._refresh_all()
        if seq.output and seq.file(seq.output).is_file():
            self.after(300, lambda: self.show_sequence(user=False))
        return True

    def _open_folder(self):
        folder = self.seq.path if self.seq.folder else Path(self.root_var.get().strip() or sequence.SEQUENCES_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        open_folder(folder)

    # ------------------------------------------------------------------ départ : image ou prompt
    def _on_start_mode(self):
        mode = self.start_mode_var.get()
        if mode != self.seq.start_mode:
            self.seq.start_mode = mode
            self._schedule_save()
        self._show_start_mode()

    def _show_start_mode(self):
        prompt = self.seq.start_mode == "prompt"
        show, hide = (self.start_prompt_box, self.start_image_box) if prompt else \
            (self.start_image_box, self.start_prompt_box)
        hide.pack_forget()
        show.pack(fill="x", before=self.start_note)
        self.image_label.configure(cursor="arrow" if prompt else "hand2")
        self._refresh_image()
        self._refresh_start_state()

    def _on_start_prompt_modified(self, event=None):
        if not self.start_prompt.edit_modified():
            return
        self.start_prompt.edit_modified(False)
        if self._loading:
            return
        self.seq.start_prompt = prompt_for_transfer(self.start_prompt)   # étiqueté : les cases sont gardées
        self._refresh_start_state()
        self._schedule_save()

    def _on_color_fix(self):
        label = self.color_fix_var.get()
        value = next((v for v, text in self.COLOR_FIX_LABELS.items() if text == label), 1.0)
        if value != self.seq.color_fix:
            self.seq.color_fix = value
            self.panel.write("Couleurs aux raccords : " + label.lower() + " (pour les plans générés ensuite).")
            self._schedule_save()

    def _on_start_format(self):
        value = self.start_format_var.get()
        self.seq.start_format = "" if value == self.FORMAT_OF_T2I else value
        self._schedule_save()

    def _refresh_start_state(self):
        if self.seq.start_mode != "prompt":
            return
        if not self.seq.start_prompt.strip():
            text = "Écrivez le prompt : l'image sera créée par Chroma avant le plan 1."
        elif not self.seq.start_image:
            text = "Image pas encore créée : « 🎨 Créer l'image de départ », ou « Générer la séquence » la crée d'abord."
        elif self.seq.start_prompt_changed():
            text = ("Prompt modifié depuis la création de l'image affichée : recréez-la pour l'appliquer"
                    + (" (tous les plans seront à refaire)." if self.seq.done_count() else "."))
        else:
            text = "Image créée à partir de ce prompt."
        self.start_state.configure(text=text)

    def _start_maker(self):
        """Fonction qui crée l'image de départ (Chroma) dans le fil de génération ; réglages de ② lus ici, dans le
        fil de l'interface. ValueError si un modèle de ② manque."""
        t2i = self.app.t2i
        base = t2i._collect(prompt="-")
        size = T2I_FORMATS.get(self.seq.start_format or "")
        extra = dict(width=size[0], height=size[1]) if size else {}
        base = dataclasses.replace(base, negative_prompt=t2i.generic_negative(), preview=False, preview_full=False,
                                   influence=False, **extra)
        events, cancel = self.events, self.cancel_event

        def make(prompt):
            import chroma_t2i

            settings = dataclasses.replace(base, prompt=prompt)
            try:
                _, output = generate_t2i(settings, log=lambda msg: events.put(("log", msg)),
                                         progress=lambda frac, text: events.put(("progress", (frac * 0.1, text))),
                                         status=lambda **event: None, cancel=cancel)
            finally:
                chroma_t2i.release_cache()   # Wan a besoin de toute la mémoire ensuite
                free_memory()
            return output

        return make

    def open_storyboard(self):
        """« 🎞 Storyboard → film… » : la fenêtre du storyboard (storyboard_app.py)."""
        import storyboard_app

        return storyboard_app.open_window(self.app)

    def create_start_image(self):
        """« 🎨 Créer l'image de départ » : Chroma seul, sans générer de plan."""
        if self.worker and self.worker.is_alive():
            return
        prompt = prompt_for_transfer(self.start_prompt)
        if not prompt:
            messagebox.showinfo("Image de départ", "Écrivez d'abord le prompt de l'image de départ.",
                                parent=self.winfo_toplevel())
            return
        if self.seq.done_count() and not messagebox.askyesno(
                "Image de départ", "Créer une nouvelle image de départ ?\n\nTous les plans seront à refaire.",
                parent=self.winfo_toplevel()):
            return
        if self.app.is_busy():
            return
        try:
            make = self._start_maker()
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Réglages de ②", str(e), parent=self.winfo_toplevel())
            return
        self.seq.start_prompt = prompt
        self._ensure_folder()
        self.cancel_event.clear()
        self.generate_btn.configure(state="normal", text="■  Annuler", style="Danger.TButton")
        self.panel.start(self.app.t2i._collect(prompt=prompt))

        def run():
            release_ollama(lambda msg: self.events.put(("log", msg)))   # VRAM rendue avant Chroma
            try:
                self.events.put(("start_created", (make(prompt), prompt)))
            except (Cancelled, sequence.Cancelled):
                self.events.put(("cancelled", None))
            except Exception as e:
                self.events.put(("log", traceback.format_exc()))
                self.events.put(("error", str(e)))

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()
        self._update_buttons()

    def _start_created(self, path, prompt):
        try:
            self.seq.set_start_image(path, prompt=prompt)
            self.seq.save()
        except Exception as e:
            messagebox.showerror("Image de départ", f"Image illisible :\n{e}", parent=self.winfo_toplevel())
            return
        self.panel.write(f"Image de départ créée par Chroma : {path}")
        if any(p.prompt.strip() for p in self.seq.plans):
            self.panel.write("Astuce : « 🔁 Adapter les plans à l'image de départ… » fait relire les plans par Ollama "
                             "d'après cette image.")

    # ------------------------------------------------------------------ image de départ
    def _browse_image(self):
        if self.worker and self.worker.is_alive():
            return
        if self.seq.start_mode == "prompt":   # l'image vient du prompt : « Une image » pour en choisir une
            return
        path = filedialog.askopenfilename(title="Image de départ de la séquence", filetypes=IMAGE_TYPES,
                                          initialdir=ROOT / "inputs")
        if path:
            self.set_start_image(path)

    def _use_last_t2i(self):
        path = self.app.t2i.last_image
        if path and Path(path).is_file():
            self.set_start_image(path)
        else:
            messagebox.showinfo("Texte → Image", "Aucune image générée pour l'instant dans « ② Texte → Image ».",
                                parent=self.winfo_toplevel())

    def _use_i2v_image(self):
        path = self.app.image_path
        if path and Path(path).is_file():
            self.set_start_image(path)
        else:
            messagebox.showinfo("Image → Vidéo", "Pas d'image de départ dans « ⑤ Image → Vidéo ».",
                                parent=self.winfo_toplevel())

    def set_start_image(self, path):
        done = self.seq.done_count()
        if done and not messagebox.askyesno(
                "Image de départ", "Changer l'image de départ ?\n\nTous les plans seront à refaire (les fichiers "
                                   "restent dans le dossier jusqu'à ce qu'ils soient régénérés).",
                parent=self.winfo_toplevel()):
            return
        try:
            self._ensure_folder()
            self.seq.set_start_image(path)
            self.seq.start_mode = "image"
            self.start_mode_var.set("image")
            self.seq.save()
        except Exception as e:
            messagebox.showerror("Image de départ", f"Image illisible :\n{e}", parent=self.winfo_toplevel())
            return
        if done:
            self.panel.write("Image de départ changée : tous les plans sont à refaire.")
        self._show_start_mode()
        self._refresh_tree()
        self._refresh_strip()
        self._refresh_used()
        self._refresh_folder()

    # ------------------------------------------------------------------ vidéo
    def _clear_video(self):
        self.player.stop()
        self.player.load([], 16)
        self.shown_video = None
        self.video_name.configure(text="")

    def _load_video(self, path, title, limit=None):
        try:
            reader = imageio.get_reader(str(path))
            fps = reader.get_meta_data().get("fps", 16)
            frames = []
            for f in reader:
                frames.append(Image.fromarray(f))
                if limit and len(frames) >= limit:
                    break
            reader.close()
        except Exception as e:
            self.panel.write(f"Lecture de {Path(path).name} impossible : {e}")
            return
        cut = bool(limit and len(frames) >= limit)
        self._show_frames(path, frames, fps, title + (f"  ·  aperçu : {limit // max(int(fps), 1)} premières secondes"
                                                      if cut else ""))

    def _show_frames(self, path, frames, fps, title):
        self.shown_video = str(path)
        self.video_name.configure(text=f"{title}  ·  {Path(path).name}")
        self.player.load(frames, fps)
        self._update_buttons()

    def show_sequence(self, user=True):
        """Séquence assemblée dans l'aperçu ; user=True (bouton, étape) : étape « Vérifier » faite."""
        if self.seq.output and self.seq.file(self.seq.output).is_file():
            self._load_video(self.seq.file(self.seq.output), "Séquence", limit=self.PREVIEW_MAX)
            if user:
                self.seq.mark_reviewed()
                self._schedule_save()
                self._update_buttons()

    def _open_external(self):
        if self.shown_video and Path(self.shown_video).is_file():
            open_folder(self.shown_video)   # Windows : ouvre la vidéo dans le lecteur par défaut
            if self.seq.output and Path(self.shown_video) == self.seq.file(self.seq.output):
                self.seq.mark_reviewed()
                self._schedule_save()

    # ------------------------------------------------------------------ Ollama
    def sequence_context(self, index):
        return dict(thread=self.seq.thread, index=index, total=len(self.seq.plans),
                    previous=[(p.used_prompt or p.prompt) for p in self.seq.plans[:index]])

    def improve_now(self):
        """Fenêtre de comparaison (comme ✨ Corriger), avec le contexte de la séquence."""
        dialog = getattr(self.app, "correction_dialog", None)
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return
        if not self.prompt.get("1.0", "end").strip():
            messagebox.showinfo("Améliorer avec Ollama", "Le prompt du plan est vide : écrivez d'abord ce qui s'y "
                                                         "passe.", parent=self.winfo_toplevel())
            return
        if self.app.is_busy():
            return
        image = self.seq.start_for(self.current)
        self.app.correction_dialog = PromptCorrectionDialog(
            self, "sequence", image=str(image) if image else None,
            seconds=self.seq.plans[self.current].frames / self._fps(), cfg=1.0,
            sequence=self.sequence_context(self.current))

    def _make_improver(self):
        """Fonction d'amélioration pour le fil de génération : réglages lus ici (fil de l'interface)."""
        ia = self.app.prompt_ia
        model, think, free = ia.model_var.get(), bool(ia.think_var.get()), bool(ia.free_chroma_var.get())
        vision = getattr(ia, "ollama_vision", None)
        data = ia._data()
        contexts = {i: self.sequence_context(i) for i in range(len(self.seq.plans))}
        fps = self._fps()

        def improve(index, image, prompt):
            context = dict(contexts.get(index) or {})
            # plans précédents : prompt réellement envoyé (amélioré pendant cette génération)
            context["previous"] = [(p.used_prompt or p.prompt) for p in self.seq.plans[:index]]
            job = prompt_ia.Job(model, prompt, image_path=image if vision is not False else None, keep_loaded=False,
                                data=data if "sequence_system" in data else None, think=think, correct=True,
                                target="sequence", seconds=self.seq.plans[index].frames / fps, free_others=free,
                                sequence=context)
            self.ollama_job = job
            try:
                text = job.run(log=lambda msg: self.events.put(("log", msg)))
            except prompt_ia.Cancelled:
                raise sequence.Cancelled()
            finally:
                self.ollama_job = None
                prompt_ia.unload(model)   # VRAM rendue avant Wan
            result = prompt_ia.parse_correction(text)
            for note in result.get("notes") or []:
                self.events.put(("log", f"Ollama, plan {index + 1} : {note.lstrip('- ')}"))
            return result.get("prompt") or prompt

        return improve

    # ------------------------------------------------------------------ génération
    def _base_settings(self):
        a = self.app
        checkpoint = a.checkpoint.get().strip()
        _, missing = check_models(checkpoint, a.base_dir.get().strip())
        if missing:
            raise ValueError("Modèle indisponible (réglages de ⑤) :\n" + "\n".join(missing))
        return Settings(
            image="", prompt="", checkpoint=checkpoint, base_dir=a.base_dir.get().strip() or None,
            width=None, height=None, area=RESOLUTIONS.get(a.resolution.get(), 832 * 480),
            steps=int(a.steps_var.get()), guidance_scale=float(a.cfg_var.get()), shift=float(a.shift_var.get()),
            sampler=a.sampler_var.get(), scheduler=a.scheduler_var.get(),
            vace_strength=float(a.vace_strength_var.get()), sage_attention=bool(a.sage_var.get()),
            fp8_matmul=bool(a.fp8_var.get()), fps=int(a.fps_var.get()),
            video_quality=next((k for k, (label, _, _) in VIDEO_QUALITY.items() if label == a.quality_var.get()),
                               "balanced"))

    def generate_plan(self):
        self._generate(only=self.current)

    def _generate(self, only=None):
        if self.worker and self.worker.is_alive():   # le bouton sert alors à annuler
            self._request_cancel()
            return
        self._prompt_changed()
        self._on_seed()
        if self.app.is_busy():
            return
        prompt_start = self.seq.start_mode == "prompt"
        if prompt_start:
            self.seq.start_prompt = prompt_for_transfer(self.start_prompt)
            if not self.seq.start_prompt.strip() and not self.seq.start_image:
                messagebox.showwarning("Séquence", "Écrivez le prompt de l'image de départ (ou choisissez « Une "
                                                   "image »).", parent=self.winfo_toplevel())
                return
        elif not self.seq.start_image:
            messagebox.showwarning("Séquence", "Choisissez d'abord l'image de départ (plan 1).",
                                   parent=self.winfo_toplevel())
            return
        if prompt_start and self.seq.start_prompt.strip() and self.seq.start_prompt_changed() and \
                self.seq.start_image and self.seq.done_count() and only is None:
            if messagebox.askyesno("Image de départ", "Le prompt de départ a changé depuis la création de l'image.\n\n"
                                                      "Recréer l'image de départ ? Tous les plans seront à refaire.\n"
                                                      "(Non : garder l'image actuelle.)", parent=self.winfo_toplevel()):
                self._invalidate(0, "Image de départ à recréer")
        todo = self.seq.first_todo()
        indexes = [only] if only is not None else ([] if todo is None else list(range(todo, len(self.seq.plans))))
        empty = [i + 1 for i in indexes if not self.seq.plans[i].prompt.strip()]
        if empty:
            messagebox.showwarning("Séquence", "Prompt vide : plan " + ", ".join(map(str, empty)) + ".",
                                   parent=self.winfo_toplevel())
            self.select_plan(empty[0] - 1)
            return
        if only is not None and self.seq.plans[only].done and not messagebox.askyesno(
                "Refaire le plan", f"Le plan {only + 1} est déjà fait. Le refaire ?\n\nLes plans suivants seront "
                                   "à refaire.", parent=self.winfo_toplevel()):
            return
        try:
            base = self._base_settings()
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Paramètres", str(e), parent=self.winfo_toplevel())
            return
        if only is not None:
            self.seq.plans[only].status = "todo"
        needs_ollama = any(self.seq.plans[i].auto_improve for i in indexes)
        improver = self._make_improver() if needs_ollama else None
        maker = None
        if prompt_start and self.seq.start_prompt.strip() and self.seq.start_prompt_changed() and (
                not self.seq.start_image or not self.seq.done_count()):
            try:
                maker = self._start_maker()
            except (ValueError, tk.TclError) as e:
                messagebox.showwarning("Réglages de ② (image de départ)", str(e), parent=self.winfo_toplevel())
                return
            self._ensure_folder()
        self.save()
        self.app._save_state()
        self.cancel_event.clear()
        self.generate_btn.configure(state="normal", text="■  Annuler la génération", style="Danger.TButton")
        self.panel.start(base)
        session = None
        if self.keep_wan_var.get() and len(indexes) > 1:   # un seul plan : rien à garder
            from i2v import WanSession

            session = WanSession()   # modèles Wan gardés d'un plan à l'autre, rendus à la fin (voir _run)
        self.worker = threading.Thread(target=self._run, args=(base, improver, only, maker, session), daemon=True)
        self.worker.start()
        self._refresh_strip()   # boutons « ↻ Refaire » grisés pendant la génération
        self._update_buttons()

    def _run(self, base, improver, only, maker=None, session=None):
        face_swap_engine.release()
        release_ollama(lambda msg: self.events.put(("log", msg)))   # modèle d'Ollama encore chargé : VRAM rendue
        try:
            from i2v import generate
            import chroma_t2i

            chroma_t2i.release_cache()
            sdxl_i2i.release()
            output = sequence.run(
                self.seq, base, generate, improve=improver, only=only, cancel=self.cancel_event, make_start=maker,
                session=session,
                log=lambda msg: self.events.put(("log", msg)),
                progress=lambda frac, text: self.events.put(("progress", (frac, text))),
                status=lambda **event: self.events.put(("status", event)),
                on_plan=lambda index, event, **info: self.events.put(("plan", (index, event, info))))
            self.events.put(("done", output))
        except (Cancelled, sequence.Cancelled):
            self.events.put(("log", "Génération annulée : les plans déjà faits sont gardés."))
            self.events.put(("cancelled", None))
        except Exception as e:
            self.events.put(("log", traceback.format_exc()))
            self.events.put(("error", str(e)))
        finally:
            if session is not None:   # fin, erreur ou annulation : la RAM et la VRAM des modèles sont rendues
                try:
                    session.clear()
                except Exception:
                    pass
            free_memory()

    def _poll(self):
        try:
            self._update_buttons()
        except Exception:   # jamais bloquant pour la boucle de l'onglet
            pass
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.panel.write(payload)
                elif kind == "progress":
                    self.panel.set_progress(*payload)
                elif kind == "status":
                    try:
                        self.panel.on_event(payload)
                    except (KeyError, tk.TclError):
                        pass
                elif kind == "plan":
                    self._on_plan_event(*payload)
                elif kind == "start_created":
                    self._start_created(*payload)
                    self._finish(True, "Image de départ créée")
                elif kind == "done":
                    self.panel.set_progress(1.0, "Terminé")
                    self._finish(True, "Terminé" if payload else "Plan terminé")
                    if payload:
                        self.show_sequence(user=False)
                elif kind == "cancelled":
                    self._finish(None, "Annulé")
                elif kind == "error":
                    self._finish(False, "Erreur")
                    messagebox.showerror("Erreur de génération", payload, parent=self.winfo_toplevel())
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll)

    def _on_plan_event(self, index, event, info):
        if event == "start_image":   # image de départ créée par Chroma avant le plan 1
            self._show_start_mode()
            self._refresh_strip()
            self._refresh_tree()
            return
        if event == "start":
            self.running_plan = index
            settings = info.get("settings")
            if settings is not None:   # étapes et steps du plan (la barre globale reste celle de la séquence)
                frac, t0 = self.panel.global_bar["value"], self.panel.t0
                self.panel.reset(settings)
                self.panel.global_bar["value"], self.panel.t0 = frac, t0
            self.select_plan(index)
        elif event == "done":
            self.running_plan = None
            plan = self.seq.plans[index]
            frames = info.get("frames")
            if frames:
                self._show_frames(info.get("video") or self.seq.file(plan.video), frames, self._fps(),
                                  f"Plan {index + 1}")
            self._refresh_strip()
        elif event == "error":
            self.running_plan = None
        self._refresh_tree()
        if index == self.current:
            self._refresh_used()

    def _request_cancel(self):
        if not self.cancel_event.is_set():
            self.cancel_event.set()
            job = self.ollama_job
            if job is not None:
                job.cancel()
            self.generate_btn.configure(state="disabled", text="Annulation…")
            self.panel.show_cancelling()

    def _finish(self, ok, status):
        self.running_plan = None
        self.panel.finish(ok, status)
        self.generate_btn.configure(state="normal", style="Accent.TButton")
        self.worker = None
        self._buttons_key = None
        self._refresh_tree()
        self._refresh_strip()
        self._show_start_mode()
        self._refresh_used()
        self._update_buttons()

    # ------------------------------------------------------------------ persistance
    def get_state(self):
        if self.seq.folder:
            self.save()
        return dict(folder=self.seq.folder, root=self.root_var.get(), current=self.current,
                    keep_wan=bool(self.keep_wan_var.get()), description=self.last_description,
                    dialog_zoomed=bool(getattr(self, "dialog_zoomed", False)))

    def set_state(self, state):
        if state.get("root"):
            self.root_var.set(state["root"])
        self.keep_wan_var.set(bool(state.get("keep_wan", True)))
        self.last_description = str(state.get("description") or "")
        self.dialog_zoomed = bool(state.get("dialog_zoomed", False))   # fenêtre « Créer avec Ollama » en plein écran
        folder = state.get("folder")
        if folder and (Path(folder) / sequence.FILE).is_file():
            try:
                self.seq = sequence.Sequence.load(folder)
                self.current = int(state.get("current") or 0)
            except Exception:
                self.seq = sequence.Sequence(name="séquence")
        self._refresh_all()

    def close(self):
        self.cancel_event.set()
        job = self.ollama_job
        if job is not None:
            job.cancel()
        if self._save_job:
            self.after_cancel(self._save_job)
            self.save()
        self.player.stop()
        self.after_cancel(self._poll_job)


# Formats proposés par le modèle (prompt_ia.FORMAT_KEYS) -> formats de l'onglet ② Texte → Image
PROMPT_IA_FORMATS = {
    "square": "Carré 1024×1024",
    "portrait": "Portrait 3:4 · 896×1152",
    "landscape": "Paysage 4:3 · 1152×896",
    "tall": "Portrait 9:16 · 768×1344",
    "wide": "Paysage 16:9 · 1344×768",
}


class ConsignesMergeDialog(tk.Toplevel):
    """« Mettre à jour mes consignes » : fusion des consignes personnalisées (emaki.data\\prompt_ia) avec les
    nouvelles consignes livrées, façon WinMerge (moteur : fusion.py). À gauche ta version, modifiable ; à droite
    la consigne d'Emaki, en lecture seule ; au milieu, « ← » prend un bloc. Les réglages (températures,
    cases…) sont dans une liste à part. Enregistrer copie d'abord ta version en <nom>.<date>.bak."""

    FILLER = "\u200b"   # ligne vide d'alignement (invisible) à gauche : retirée à la lecture de ta version
    SETTINGS = "⚙ Réglages"

    def __init__(self, parent, folder=None, merges=None):
        super().__init__(parent)
        import fusion
        self.fusion = fusion
        self.title("Mettre à jour mes consignes")
        self.configure(bg=CARD)
        self.folder = Path(folder or prompt_ia.DATA_DIR)
        merges = fusion.pending(self.folder) if merges is None else merges
        self.files = [m for m in merges if not isinstance(m, dict)]
        self.errors = [m for m in merges if isinstance(m, dict)]
        self.backups = {}          # fichier -> dernière sauvegarde (.bak) de cette fenêtre
        self.current = None        # FileMerge affiché
        self.section = None        # chemin de la section de texte, ou SETTINGS
        self.block = None          # indice du bloc courant
        self._rows, self._blocks = [], []
        self._rendering = False
        self._reparse_job = None
        self._section_paths = []
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Control-s>", lambda e: self.save())
        self.bind("<F7>", lambda e: self.move(1))
        self.bind("<Shift-F7>", lambda e: self.move(-1))
        self.bind("<Alt-Left>", lambda e: self.take_current())
        if self.files:
            self.show_file(0)
        center_window(self, 1320, 800)

    # ------------------------------------------------------------------ construction
    def _build(self):
        f = self.fusion
        body = ttk.Frame(self, padding=(14, 12), style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="🔀 Mettre à jour mes consignes", style="CardTitle.TLabel").pack(side="left")
        self.file_var = tk.StringVar()
        self.file_combo = ttk.Combobox(head, textvariable=self.file_var, state="readonly", width=58)
        self.file_combo.pack(side="left", padx=(16, 0))
        self.file_combo.bind("<<ComboboxSelected>>", lambda e: self.show_file(self.file_combo.current()))
        self.section_var = tk.StringVar()
        self.section_combo = ttk.Combobox(head, textvariable=self.section_var, state="readonly", width=46)
        self.section_combo.pack(side="left", padx=(8, 0))
        self.section_combo.bind("<<ComboboxSelected>>",
                                lambda e: self.show_section(self._section_paths[self.section_combo.current()]))
        intro = ("À gauche ta version (modifiable), à droite la nouvelle consigne d'Emaki. « ← » prend un bloc ; "
                 "tes propres lignes restent tant que tu ne les remplaces pas. F7 / Maj+F7 : différence suivante / "
                 "précédente ; Alt+← : prendre le bloc ; Ctrl+S : enregistrer.")
        if self.errors:
            intro += "\nIllisible (non proposé) : " + " ; ".join(f"{e['name']} ({e['error']})" for e in self.errors)
        ttk.Label(body, text=intro, style="Muted.TLabel", wraplength=1250, justify="left").pack(anchor="w",
                                                                                                pady=(6, 6))
        bar = self.bar = ttk.Frame(body, style="Inner.TFrame")
        bar.pack(fill="x", pady=(0, 6))
        self.prev_btn = ttk.Button(bar, text="↑ Précédente", command=lambda: self.move(-1))
        self.prev_btn.pack(side="left")
        self.next_btn = ttk.Button(bar, text="↓ Suivante", command=lambda: self.move(1))
        self.next_btn.pack(side="left", padx=(6, 0))
        self.take_btn = ttk.Button(bar, text="← Prendre ce bloc", command=self.take_current)
        self.take_btn.pack(side="left", padx=(12, 0))
        self.take_all_btn = ttk.Button(bar, text="Tout prendre sauf conflits", command=self.take_all)
        self.take_all_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.take_all_btn, "Prend tous les changements d'Emaki de ce fichier qui ne touchent pas tes "
                                   "propres lignes. Les conflits et « à voir » restent à choisir.")
        self.reset_btn = ttk.Button(bar, text="Rétablir ce fichier", command=self.reset_file)
        self.reset_btn.pack(side="left", padx=(6, 0))
        Tooltip(self.reset_btn, "Oublie ce que tu as pris ou modifié ici depuis le dernier enregistrement.")
        self.summary = ttk.Label(bar, text="", style="Muted.TLabel")
        self.summary.pack(side="right")

        # zone texte : gauche | milieu | droite, défilement commun
        self.text_frame = ttk.Frame(body, style="Inner.TFrame")
        self.text_frame.pack(fill="both", expand=True)
        tf = self.text_frame
        tf.columnconfigure(0, weight=1)
        tf.columnconfigure(2, weight=1)
        tf.rowconfigure(1, weight=1)
        self.left_title = ttk.Label(tf, text="Ta version", style="Muted.TLabel")
        self.left_title.grid(row=0, column=0, sticky="w")
        self.right_title = ttk.Label(tf, text="Nouvelle consigne d'Emaki (lecture seule)", style="Muted.TLabel")
        self.right_title.grid(row=0, column=2, sticky="w")
        mono = ("Consolas", 10)
        common = dict(wrap="none", font=mono, relief="flat", bg=SOFT_BG, fg=TEXT, highlightthickness=1,
                      highlightbackground=BORDER, undo=False, height=20, padx=6, pady=4)
        self.left = tk.Text(tf, insertbackground=TEXT, **common)
        self.mid = tk.Text(tf, width=3, cursor="hand2", **{k: v for k, v in common.items() if k != "padx"})
        self.right = tk.Text(tf, **common)
        self.left.grid(row=1, column=0, sticky="nsew")
        self.mid.grid(row=1, column=1, sticky="ns")
        self.right.grid(row=1, column=2, sticky="nsew")
        self.vbar = ttk.Scrollbar(tf, orient="vertical", command=self._yview)
        self.vbar.grid(row=1, column=3, sticky="ns")
        self.lbar = ttk.Scrollbar(tf, orient="horizontal", command=self.left.xview)
        self.lbar.grid(row=2, column=0, sticky="ew")
        self.rbar = ttk.Scrollbar(tf, orient="horizontal", command=self.right.xview)
        self.rbar.grid(row=2, column=2, sticky="ew")
        self.left.configure(xscrollcommand=self.lbar.set, yscrollcommand=self._on_scroll(self.left))
        self.right.configure(xscrollcommand=self.rbar.set, yscrollcommand=self._on_scroll(self.right))
        self.mid.configure(yscrollcommand=self._on_scroll(self.mid))
        colors = {f.THEIRS: SUCCESS, f.ADDED: SUCCESS, f.MINE: ACCENT, f.CONFLICT: DANGER, f.UNKNOWN: WARNING}
        for t in (self.left, self.right):
            for kind, color in colors.items():
                t.tag_configure(f"k_{kind}", background=blend(SOFT_BG, color, 0.22))
            t.tag_configure("fill", background=blend(SOFT_BG, MUTED, 0.12))
            t.tag_configure("cur", relief="solid", borderwidth=1)
            t.tag_raise("cur")
            t.tag_raise("sel")
        for kind, color in colors.items():
            self.mid.tag_configure(f"a_{kind}", foreground=color, font=("Segoe UI Semibold", 11), justify="center")
        self.mid.tag_configure("a_cur", background=blend(SOFT_BG, ACCENT, 0.35))
        for t in (self.left, self.mid, self.right):
            t.bind("<MouseWheel>", self._wheel)
            t.bind("<Button-4>", self._wheel)
            t.bind("<Button-5>", self._wheel)
            t.bind("<ButtonRelease-1>", lambda e, w=t: self._clicked(w, e), add="+")
        self.left.bind("<KeyRelease>", lambda e: self._show_detail(), add="+")
        self.left.bind("<<Modified>>", self._on_modified)

        # détail de la ligne : les deux versions en entier, mots différents surlignés
        detail = ttk.Frame(tf, style="Inner.TFrame")
        detail.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        detail.columnconfigure(0, weight=1)
        detail.columnconfigure(1, weight=1)
        ttk.Label(detail, text="Ta ligne", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(detail, text="Ligne d'Emaki", style="Muted.TLabel").grid(row=0, column=1, sticky="w", padx=(8, 0))
        self.detail_left = tk.Text(detail, height=4, wrap="word", font=prompt_font(), relief="flat", bg=SOFT_BG,
                                   fg=TEXT, highlightthickness=1, highlightbackground=BORDER, padx=6, pady=4)
        self.detail_right = tk.Text(detail, height=4, wrap="word", font=prompt_font(), relief="flat", bg=SOFT_BG,
                                    fg=TEXT, highlightthickness=1, highlightbackground=BORDER, padx=6, pady=4)
        self.detail_left.grid(row=1, column=0, sticky="ew")
        self.detail_right.grid(row=1, column=1, sticky="ew", padx=(8, 0))
        for t in (self.detail_left, self.detail_right):
            t.tag_configure("diff", background=blend(SOFT_BG, WARNING, 0.35))
            t.configure(state="disabled")

        # réglages : liste à part
        self.settings_frame = ttk.Frame(body, style="Inner.TFrame")
        cols = ("reglage", "toi", "emaki", "etat")
        self.tree = ttk.Treeview(self.settings_frame, columns=cols, show="headings", height=14)
        for col, text, width in (("reglage", "Réglage", 260), ("toi", "Ta valeur", 300),
                                 ("emaki", "Valeur d'Emaki", 300), ("etat", "État", 180)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor="w")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", lambda e: self.edit_setting())
        row = ttk.Frame(self.settings_frame, style="Inner.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="← Prendre la valeur d'Emaki", command=self.take_setting).pack(side="left")
        ttk.Button(row, text="✎ Modifier ma valeur…", command=self.edit_setting).pack(side="left", padx=(6, 0))

        legend = ttk.Frame(body, style="Inner.TFrame")
        legend.pack(fill="x", pady=(8, 0))
        for kind, color in ((f.THEIRS, SUCCESS), (f.MINE, ACCENT), (f.CONFLICT, DANGER), (f.UNKNOWN, WARNING)):
            tk.Label(legend, text=f"  {f.KIND_TEXT[kind]}  ", bg=blend(SOFT_BG, color, 0.22), fg=TEXT,
                     font=("Segoe UI", 9)).pack(side="left", padx=(0, 6))
        ttk.Label(legend, text="conflit : la même ligne a changé chez toi et chez Emaki ; à voir : impossible de "
                               "savoir qui l'a changée (ancienne copie)", style="Muted.TLabel").pack(side="left")

        foot = ttk.Frame(body, style="Inner.TFrame")
        foot.pack(fill="x", pady=(10, 0))
        self.status = ttk.Label(foot, text="", style="Muted.TLabel")
        self.status.pack(side="left", fill="x", expand=True)
        self.save_btn = ttk.Button(foot, text="Enregistrer", style="Accent.TButton", command=self.save)
        self.save_btn.pack(side="right")
        ttk.Button(foot, text="Fermer", command=self.close).pack(side="right", padx=(0, 8))
        self.restore_btn = ttk.Button(foot, text="↶ Revenir à ma version d'avant", command=self.restore)
        Tooltip(self.restore_btn, "Remet le fichier tel qu'il était avant le dernier enregistrement (copie .bak).")
        if not self.files:
            for w in (self.text_frame, self.prev_btn, self.next_btn, self.take_btn, self.take_all_btn,
                      self.reset_btn, self.save_btn, self.file_combo, self.section_combo):
                w.pack_forget()
            ttk.Label(body, text="Tes consignes personnalisées sont à jour : rien à fusionner.",
                      style="CardTitle.TLabel").pack(pady=40)

    # ------------------------------------------------------------------ fichiers et sections
    def _file_labels(self):
        return [f"{m.name} — {m.summary()}{' • modifié' if m.changed() else ''}" for m in self.files]

    def _refresh_files(self):
        labels = self._file_labels()
        index = self.files.index(self.current) if self.current in self.files else 0
        self.file_combo.configure(values=labels)
        self.file_var.set(labels[index] if labels else "")

    def show_file(self, index):
        if not (0 <= index < len(self.files)):
            return
        self._flush_edit()
        self.current = self.files[index]
        self._refresh_files()
        self._refresh_sections()
        first = next((p for p in self._section_paths if self._section_diff_count(p)), self._section_paths[0]
                     if self._section_paths else None)
        self.show_section(first)
        self._update_restore()

    def _section_diff_count(self, path):
        if path == self.SETTINGS:
            return len(self.current.settings())
        return sum(1 for b in self.current.blocks(path) if b["kind"] != "same")

    def _refresh_sections(self):
        m = self.current
        self._section_paths = list(m.text_paths())
        if m.setting_paths():
            self._section_paths.append(self.SETTINGS)
        labels = []
        for p in self._section_paths:
            n = self._section_diff_count(p)
            name = p if p == self.SETTINGS else self.fusion.path_label(p)
            labels.append(f"{name} — {n} différence{'s' if n > 1 else ''}" if n else f"{name} — ✓ identique")
        self.section_combo.configure(values=labels)
        if self.section in self._section_paths:
            self.section_var.set(labels[self._section_paths.index(self.section)])

    def show_section(self, path):
        self._flush_edit()
        self.section = path
        self.block = None
        if path in self._section_paths:
            self.section_combo.current(self._section_paths.index(path))
        if path == self.SETTINGS:
            self.text_frame.pack_forget()
            if not self.settings_frame.winfo_manager():
                self.settings_frame.pack(fill="both", expand=True, after=self.bar)
            self._render_settings()
        else:
            self.settings_frame.pack_forget()
            if not self.text_frame.winfo_manager():
                self.text_frame.pack(fill="both", expand=True, after=self.bar)
            self._render()
            diffs = self._diff_blocks()
            if diffs:
                self.goto(diffs[0])
        self._update_summary()

    # ------------------------------------------------------------------ affichage du texte
    def _diff_blocks(self):
        return [i for i, b in enumerate(self._blocks) if b["kind"] != "same"]

    def _render(self, cursor_real=None, cursor_col=0):
        if self.current is None or self.section in (None, self.SETTINGS):
            return
        m, path = self.current, self.section
        mine, theirs = m.lines(path), m.lines(path, "theirs")
        self._blocks = m.blocks(path)
        self._rows = self.fusion.rows(mine, theirs, self._blocks)
        top = self.left.yview()[0]
        self._rendering = True
        try:
            for t in (self.left, self.mid, self.right):
                t.configure(state="normal")
                t.delete("1.0", "end")
            seen = set()
            for n, (l, r, bi, li) in enumerate(self._rows):
                kind = self._blocks[bi]["kind"]
                end = "" if n == len(self._rows) - 1 else "\n"
                tag = () if kind == "same" else (f"k_{kind}",)
                self.left.insert("end", (l if l is not None else self.FILLER) + end,
                                 tag if l is not None else ("fill",))
                self.right.insert("end", (r if r is not None else "") + end, tag if r is not None else ("fill",))
                if kind != "same" and bi not in seen:
                    seen.add(bi)
                    self.mid.insert("end", "←", (f"a_{kind}", f"b{bi}"))
                    self.mid.tag_bind(f"b{bi}", "<Button-1>", lambda e, b=bi: self._arrow(b))
                self.mid.insert("end", end)
            self.mid.configure(state="disabled")
            self.right.configure(state="disabled")
            self.left.edit_modified(False)
        finally:
            self._rendering = False
        self._yview("moveto", top)
        if cursor_real is not None:
            row = next((n for n, r in enumerate(self._rows) if r[3] == cursor_real), None)
            if row is not None:
                self.left.mark_set("insert", f"{row + 1}.{cursor_col}")
        if self.block is not None and self.block < len(self._blocks) and self._blocks[self.block]["kind"] != "same":
            self._mark_current()
        else:
            self.block = None
        self._update_summary()

    def _block_rows(self, bi):
        rows = [n for n, r in enumerate(self._rows) if r[2] == bi]
        return (rows[0], rows[-1]) if rows else (0, 0)

    def _mark_current(self):
        for t in (self.left, self.right):
            t.tag_remove("cur", "1.0", "end")
        self.mid.tag_remove("a_cur", "1.0", "end")
        if self.block is None:
            return
        a, b = self._block_rows(self.block)
        for t in (self.left, self.right):
            t.tag_add("cur", f"{a + 1}.0", f"{b + 1}.end")
        self.mid.tag_add("a_cur", f"{a + 1}.0", f"{b + 1}.end")

    def goto(self, bi):
        self.block = bi
        self._mark_current()
        a, _ = self._block_rows(bi)
        total = max(len(self._rows), 1)
        self._yview("moveto", max(0.0, (a - 4) / total))
        self.left.mark_set("insert", f"{a + 1}.0")
        self._show_detail(a)

    def move(self, step):
        if self.section == self.SETTINGS:
            return
        diffs = self._diff_blocks()
        if not diffs:
            self.status.configure(text="Plus de différence dans cette section.")
            return
        if self.block is None:
            target = diffs[0] if step > 0 else diffs[-1]
        else:
            later = [d for d in diffs if (d > self.block if step > 0 else d < self.block)]
            target = (later[0] if step > 0 else later[-1]) if later else None
        if target is None:   # section suivante ou précédente qui a des différences
            paths = [p for p in self._section_paths if self._section_diff_count(p)]
            if self.section in paths and len(paths) > 1:
                nxt = paths[(paths.index(self.section) + (1 if step > 0 else -1)) % len(paths)]
                self.show_section(nxt)
                if nxt != self.SETTINGS and step < 0 and self._diff_blocks():
                    self.goto(self._diff_blocks()[-1])
            return
        self.goto(target)

    def _yview(self, *args):
        for t in (self.left, self.mid, self.right):
            t.yview(*args)

    def _on_scroll(self, widget):
        def update(first, last):
            self.vbar.set(first, last)
            for t in (self.left, self.mid, self.right):
                if t is not widget and abs(t.yview()[0] - float(first)) > 1e-6:
                    t.yview("moveto", first)
        return update

    def _wheel(self, event):
        delta = -1 if getattr(event, "num", None) == 4 else 1 if getattr(event, "num", None) == 5 else \
            (-1 if event.delta > 0 else 1)
        self._yview("scroll", delta * 3, "units")
        return "break"

    def _row_at(self, widget):
        try:
            return int(widget.index("insert").split(".")[0]) - 1
        except (tk.TclError, ValueError):
            return None

    def _clicked(self, widget, event=None):
        try:
            row = int(widget.index(f"@{event.x},{event.y}").split(".")[0]) - 1 if event else self._row_at(widget)
        except (tk.TclError, ValueError):
            row = None
        if row is None or not (0 <= row < len(self._rows)):
            return
        bi = self._rows[row][2]
        if self._blocks[bi]["kind"] != "same":
            self.block = bi
            self._mark_current()
        self._show_detail(row)

    def _show_detail(self, row=None):
        row = self._row_at(self.left) if row is None else row
        if row is None or not (0 <= row < len(self._rows)):
            return
        l, r = self._rows[row][0] or "", self._rows[row][1] or ""
        lw, rw = l.split(" "), r.split(" ")
        matcher = difflib.SequenceMatcher(None, lw, rw, autojunk=False)
        for t, words, side in ((self.detail_left, lw, 0), (self.detail_right, rw, 1)):
            t.configure(state="normal")
            t.delete("1.0", "end")
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                a, b = (i1, i2) if side == 0 else (j1, j2)
                if a == b:
                    continue
                t.insert("end", " ".join(words[a:b]) + " ", () if tag == "equal" else ("diff",))
            t.configure(state="disabled")

    # ------------------------------------------------------------------ actions
    def _arrow(self, bi):
        self.block = bi
        self.take_current()
        return "break"

    def take_current(self):
        if self.section == self.SETTINGS:
            self.take_setting()
            return
        self._flush_edit()
        if self.block is None or self.block >= len(self._blocks) or self._blocks[self.block]["kind"] == "same":
            self.status.configure(text="Choisis d'abord un bloc (clic, ou ↑ / ↓).")
            return
        bi = self.block
        self.current.take(self.section, self._blocks[bi])
        self.status.configure(text="Bloc pris de la consigne d'Emaki.")
        self.block = None
        self._render()
        self._refresh_files()
        self._refresh_sections()
        nxt = [d for d in self._diff_blocks() if d >= bi]
        if nxt:
            self.goto(nxt[0])

    def take_all(self):
        self._flush_edit()
        n = self.current.take_all()
        self.status.configure(text=f"{n} changement{'s' if n > 1 else ''} d'Emaki pris" if n else
                              "Rien à prendre automatiquement : il reste des conflits ou des blocs « à voir ».")
        self._after_change()

    def reset_file(self):
        self._flush_edit()
        m = self.current
        m.mine = copy.deepcopy(m.original)
        if self.fusion.HELP_KEY in m.theirs:
            m.mine[self.fusion.HELP_KEY] = copy.deepcopy(m.theirs[self.fusion.HELP_KEY])
        self.status.configure(text=f"{m.name} : revenu à ta version enregistrée.")
        self._after_change()

    def _after_change(self):
        self.block = None
        self._refresh_files()
        self._refresh_sections()
        if self.section == self.SETTINGS:
            self._render_settings()
        else:
            self._render()
        self._update_summary()

    def _update_summary(self):
        if self.current is None:
            return
        origin = "" if self.current.base is not None else " · origine de ta copie inconnue : blocs « à voir »"
        self.summary.configure(text=f"{self.current.name} : {self.current.summary()}{origin}")

    # ------------------------------------------------------------------ édition de la colonne de gauche
    def _on_modified(self, event=None):
        if self._rendering or not self.left.edit_modified():
            return
        self.left.edit_modified(False)
        if self._reparse_job:
            self.after_cancel(self._reparse_job)
        self._reparse_job = self.after(600, self._reparse)

    def _flush_edit(self):
        if self._reparse_job:
            self.after_cancel(self._reparse_job)
            self._reparse_job = None
            self._reparse()

    def _reparse(self):
        """Relit ta version dans la colonne de gauche (lignes d'alignement retirées) et refait la comparaison."""
        self._reparse_job = None
        if self.current is None or self.section in (None, self.SETTINGS):
            return
        text = self.left.get("1.0", "end-1c")
        try:
            row, col = (int(x) for x in self.left.index("insert").split("."))
        except (tk.TclError, ValueError):
            row, col = 1, 0
        lines, cursor_real = [], None
        for n, line in enumerate(text.split("\n")):
            if line == self.FILLER:
                continue
            if n == row - 1:
                cursor_real = len(lines)
            lines.append(line.replace(self.FILLER, ""))
        if lines == self.current.lines(self.section):
            return
        self.current.set_lines(self.section, lines)
        self._render(cursor_real=cursor_real, cursor_col=col)
        self._refresh_files()
        self._refresh_sections()

    # ------------------------------------------------------------------ réglages
    def _render_settings(self):
        self.tree.delete(*self.tree.get_children())
        self._settings = self.current.settings()
        for n, s in enumerate(self._settings):
            missing = self.fusion._MISSING
            self.tree.insert("", "end", iid=str(n), values=(
                self.fusion.path_label(s["path"]),
                "(absent)" if s["mine"] is missing else json.dumps(s["mine"], ensure_ascii=False),
                "(absent)" if s["theirs"] is missing else json.dumps(s["theirs"], ensure_ascii=False),
                self.fusion.KIND_TEXT[s["kind"]]))
        if self._settings:
            self.tree.selection_set("0")

    def _selected_setting(self):
        sel = self.tree.selection()
        if not sel:
            self.status.configure(text="Choisis d'abord un réglage dans la liste.")
            return None
        return self._settings[int(sel[0])]

    def take_setting(self):
        s = self._selected_setting()
        if s is None:
            return
        self.current.take_setting(s["path"])
        self.status.configure(text=f"{self.fusion.path_label(s['path'])} : valeur d'Emaki prise.")
        self._after_change()

    def edit_setting(self):
        s = self._selected_setting()
        if s is None:
            return
        missing = self.fusion._MISSING
        initial = json.dumps(s["mine"] if s["mine"] is not missing else s["theirs"], ensure_ascii=False)
        text = simpledialog.askstring("Modifier le réglage", f"{self.fusion.path_label(s['path'])} :",
                                      initialvalue=initial, parent=self)
        if text is None:
            return
        try:
            value = json.loads(text)
        except ValueError:
            value = text   # texte libre
        self.current.set_setting(s["path"], value)
        self._after_change()

    # ------------------------------------------------------------------ enregistrement
    def save(self):
        self._flush_edit()
        changed = [m for m in self.files if m.changed()]
        if not changed:
            self.status.configure(text="Rien à enregistrer.")
            return
        saved, errors = [], []
        for m in changed:
            try:
                backup = self.fusion.save(self.folder, m)
                if backup:
                    self.backups[m.name] = backup
                saved.append(m.name)
            except OSError as e:
                errors.append(f"{m.name} : {e}")
        text = ("Enregistré : " + ", ".join(saved) + " (ancienne version copiée en .bak à côté)") if saved else ""
        if errors:
            messagebox.showerror("Mettre à jour mes consignes", "\n".join(errors), parent=self)
        self.status.configure(text=text)
        self._after_change()
        self._update_restore()

    def _update_restore(self):
        if self.current is not None and self.current.name in self.backups:
            if not self.restore_btn.winfo_manager():
                self.restore_btn.pack(side="right", padx=(0, 8))
        else:
            self.restore_btn.pack_forget()

    def restore(self):
        m = self.current
        backup = self.backups.get(m.name) if m else None
        if not backup:
            return
        if not messagebox.askyesno("Revenir à ma version d'avant",
                                   f"Remettre {m.name} tel qu'il était avant l'enregistrement ?", parent=self):
            return
        if not self.fusion.restore(self.folder, m.name, backup):
            messagebox.showerror("Revenir à ma version d'avant", "Impossible de remettre la sauvegarde.", parent=self)
            return
        mine = json.loads((self.folder / m.name).read_text(encoding="utf-8-sig"))
        index = self.files.index(m)
        self.files[index] = self.fusion.FileMerge(m.name, mine, m.theirs,
                                                  self.fusion.find_base(m.name, mine, self.folder))
        del self.backups[m.name]
        self.status.configure(text=f"{m.name} : ta version d'avant est remise.")
        self.show_file(index)

    def close(self):
        self._flush_edit()
        if any(m.changed() for m in self.files):
            answer = messagebox.askyesnocancel("Mettre à jour mes consignes",
                                               "Enregistrer les changements avant de fermer ?", parent=self)
            if answer is None:
                return
            if answer:
                self.save()
        self.destroy()


class PromptIATab(ttk.Frame):
    """Onglet Prompt IA : un modèle local d'Ollama (Gemma 4 débridé par défaut) écrit le prompt Chroma à partir
    d'une demande et, si on veut, d'une photo de référence ; styles de photographes du nu. Logique et consignes :
    prompt_ia.py. Sans Ollama ou sans le modèle, l'onglet s'affiche et explique quoi faire : rien ne plante."""

    HISTORY_MAX = 40

    def __init__(self, master, app):
        super().__init__(master, padding=20)
        self.app = app
        self.events = queue.Queue()
        self.worker = None          # vu par App.is_busy() : pas de génération Chroma pendant que le modèle écrit
        self.job = None
        self.image_path = None
        self.history = []
        self.last_stats = {}
        self._status_job = None
        self._check_running = False
        self.paned, left, self.run_btn, canvas, right = split_panes(self, "✍  Écrire le prompt", self._toggle_run)
        self.paned.pack(fill="both", expand=True)
        app._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_result(right)
        self._poll_job = self.after(100, self._poll)
        self.after(1500, self.check_ollama)  # en arrière-plan, après l'ouverture de la fenêtre

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, left):
        gap = dict(fill="x", pady=(0, 14))

        outer, body = card(left, "Demande")
        outer.pack(**gap)
        ttk.Label(body, text="Style", style="Muted.TLabel").pack(anchor="w", pady=(0, 3))
        self.style_var = tk.StringVar(value=next(iter(prompt_ia.STYLES)))
        # styles : valeurs du code, ou styles.json du dossier des consignes (relu à chaque ouverture de la liste)
        self.style_combo = ttk.Combobox(body, textvariable=self.style_var, state="readonly",
                                        postcommand=self._refresh_styles)
        self.style_combo.pack(fill="x", pady=(0, 10))
        ttk.Label(body, text="Décrivez la photo voulue (français ou anglais) : sujet, âge, pose, ce qui est montré "
                             "ou caché, lieu… Avec une photo de référence : écrivez seulement ce qu'il faut changer "
                             "(« chemise rouge », « sur une plage »), le reste est repris de la photo.",
                  style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60, justify="left").pack(anchor="w", pady=(0, 6))
        self.request = text_area(body, 6)
        self.request.pack(fill="x")
        self.studio_var = tk.BooleanVar(value=False)
        studio = self.studio_check = ttk.Checkbutton(body, variable=self.studio_var,
                                                     text="Pose et lumière faciles à refaire en studio")
        studio.pack(anchor="w", pady=(10, 0))
        Tooltip(studio, lambda: "Le prompt insiste sur la pose exacte et l'éclairage, pour reproduire la photo "
                                "avec un vrai modèle (calendrier).")

        outer, body = card(left, "Photo de référence (facultatif)")
        outer.pack(**gap)
        self.image_label = ttk.Label(body, style="Drop.TLabel", cursor="hand2", justify="center",
                                     text="Cliquez pour choisir une photo\n\nla pose sera reprise")
        self.image_label.pack(fill="x", ipady=30)
        self.image_label.bind("<Button-1>", lambda e: self._browse_image())
        row = ttk.Frame(body, style="Inner.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="↳ Dernière image de ②", command=self._use_t2i_image).pack(side="left", fill="x",
                                                                                        expand=True)
        ttk.Button(row, text="✕ Retirer", command=self._clear_image).pack(side="left", padx=(6, 0))

        outer, body = card(left, "Modèle Ollama")
        outer.pack(**gap)
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x")
        self.model_var = tk.StringVar(value=prompt_ia.DEFAULT_MODEL)
        hidden = hidden_holder(self)   # réglages de la fenêtre des préférences (Général)
        self.model_combo = ttk.Combobox(hidden, textvariable=self.model_var, values=list(prompt_ia.SUGGESTED_MODELS))
        self.model_label = ttk.Label(line, text="", style="Muted.TLabel")
        self.model_label.pack(side="left", fill="x", expand=True)
        self.model_var.trace_add("write", lambda *a: self.model_label.configure(text=self.model_var.get()))
        self.model_label.configure(text=self.model_var.get())
        refresh = ttk.Button(line, text="↻", width=3, command=self.check_ollama)
        refresh.pack(side="left", padx=(6, 0))
        model_btn = ttk.Button(line, text="⚙", width=3, command=lambda: self.app.open_preferences("general"))
        model_btn.pack(side="left", padx=(6, 0))
        Tooltip(model_btn, lambda: "Changer de modèle Ollama : Préférences → Général (commun à Prompt IA, "
                                   "✨ Corriger et 🔁 Améliorer).")
        Tooltip(refresh, lambda: "Vérifier qu'Ollama répond et que le modèle est installé.")
        self.ollama_status = ttk.Label(body, text="Vérification d'Ollama…", style="Muted.TLabel",
                                       wraplength=SIDEBAR_WIDTH - 60, justify="left")
        self.ollama_status.pack(anchor="w", pady=(6, 0))
        body.bind("<Configure>", lambda e: self.ollama_status.configure(wraplength=max(e.width - 10, 150)),
                  add="+")
        temp = ttk.Frame(body, style="Inner.TFrame")
        temp.pack(fill="x", pady=(10, 0))
        ttk.Label(temp, text="Créativité (température)", style="Muted.TLabel").pack(side="left")
        self.temperature_var = tk.DoubleVar(value=self._data()["options"].get("temperature", 0.8))
        self.temperature_spin = ttk.Spinbox(temp, from_=0.1, to=1.5, increment=0.05, width=6,
                                            textvariable=self.temperature_var)
        self.temperature_spin.pack(side="right")
        self.raw_var = tk.BooleanVar(value=False)
        raw = ttk.Checkbutton(body, variable=self.raw_var, text="Mode brut : comme Ollama + consigne Chroma",
                              command=self._update_raw_mode)
        raw.pack(anchor="w", pady=(10, 0))
        Tooltip(raw, lambda: "La demande part telle quelle avec l'image, comme dans Ollama, avec seulement la "
                             "consigne Chroma (phrases et non mots-clés, médium en premier, indices de réalisme, "
                             "longueur, sujets adultes). Ni system.json, ni styles, ni anatomie détaillée, ni "
                             "cadrage, ni phrase studio, ni réglages d'Emaki (température, options.json) : le modèle "
                             "garde les siens. Seul brut.json (dossier des consignes) est lu : consigne, réglages et "
                             "demande par défaut de ce mode. Écrivez la demande comme dans Ollama (« décris cette "
                             "image »). La réponse va dans le champ Prompt ; le format suit la photo. La case "
                             "Réflexion s'applique.")
        self.think_var = tk.BooleanVar(value=True)
        think = ttk.Checkbutton(body, variable=self.think_var, text="Réflexion (thinking) : plus lent, meilleur")
        think.pack(anchor="w", pady=(6, 0))
        Tooltip(think, lambda: "Le modèle raisonne sur l'image et la demande avant d'écrire, comme dans Ollama : "
                               "descriptions nettement meilleures, mais réponse plus longue à venir. La réflexion "
                               "s'affiche en direct (en gris) au-dessus de la réponse ; elle n'entre pas dans le "
                               "prompt. Décochez pour aller vite.")
        self.free_chroma_var = tk.BooleanVar(value=True)
        free = self.free_check = ttk.Checkbutton(hidden, variable=self.free_chroma_var,
                                                 text="Libérer la VRAM avant (Chroma, SDXL, face swap…)")
        free.pack(anchor="w", pady=(6, 0))
        Tooltip(free, lambda: "Avant chaque appel à Ollama (prompt écrit ici, ou ✨ Corriger de ② ④ ⑤ ⑥) : décharge "
                              "les modèles qu'Emaki garde en mémoire (Chroma, SDXL, face swap, détourage ; Wan ne "
                              "garde rien) et les autres modèles chargés dans Ollama (Ollama Desktop…), sauf celui "
                              "choisi ici. Avec 8 Go de VRAM, ils ne tiennent pas avec le modèle de langage. Ils "
                              "seront rechargés à la prochaine image.")
        self.keep_loaded_var = tk.BooleanVar(value=False)
        keep = self.keep_check = ttk.Checkbutton(hidden, variable=self.keep_loaded_var,
                                                 text="Garder le modèle chargé (prompts en série)")
        keep.pack(anchor="w", pady=(6, 0))
        Tooltip(keep, lambda: "Décoché (conseillé) : Ollama décharge le modèle dès le prompt écrit, la VRAM revient "
                              "à Chroma. Coché : il reste chargé 10 min (prompts suivants plus rapides), et il "
                              "est déchargé avant d'envoyer une image à générer.")
        data_row = ttk.Frame(body, style="Inner.TFrame")
        data_row.pack(fill="x", pady=(12, 0))
        data_btn = ttk.Button(data_row, text="📁  Consignes…", command=self._open_data_dir)
        data_btn.pack(side="left")
        Tooltip(data_btn, lambda: "Consignes du modèle modifiables (consigne principale, styles, réglages, mesure du "
                                  f"cadrage) : fichiers JSON dans {prompt_ia.DATA_DIR}.\nDossier vide : valeurs "
                                  "par défaut d'Emaki. Un fichier présent remplace les valeurs correspondantes ; "
                                  "supprimez-le pour revenir aux valeurs par défaut. Relu à chaque prompt.")
        self.data_status = ttk.Label(data_row, text="", style="Muted.TLabel", justify="left",
                                     wraplength=SIDEBAR_WIDTH - 180)
        self.data_status.pack(side="left", padx=(8, 0))
        self._refresh_styles()

    def _build_result(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Prompt pour Chroma", style="CardTitle.TLabel").pack(side="left")
        self.send_btn = ttk.Button(head, text="Envoyer vers ② Texte → Image  →", style="Accent.TButton",
                                   command=lambda: self._send(False))
        self.send_btn.pack(side="right")
        gen = ttk.Button(head, text="Envoyer et générer  ▶", command=lambda: self._send(True))
        gen.pack(side="right", padx=(0, 8))
        Tooltip(gen, lambda: "Place le prompt, le négatif et le format dans ② Texte → Image puis lance l'image.")
        ttk.Button(head, text="Copier", command=self._copy).pack(side="right", padx=(0, 8))

        hist = ttk.Frame(body, style="Inner.TFrame")
        hist.pack(fill="x", pady=(0, 10))
        ttk.Label(hist, text="Historique", style="Muted.TLabel").pack(side="left")
        self.history_var = tk.StringVar()
        self.history_combo = ttk.Combobox(hist, textvariable=self.history_var, state="readonly")
        self.history_combo.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.history_combo.bind("<<ComboboxSelected>>", lambda e: self._load_history())

        # deux colonnes : le prompt (cases) à gauche, la réponse du modèle en direct (réflexion) à droite
        columns = ttk.Frame(body, style="Inner.TFrame")
        columns.pack(fill="both", expand=True)
        columns.columnconfigure(0, weight=3, uniform="ia")
        columns.columnconfigure(1, weight=2, uniform="ia")
        columns.rowconfigure(0, weight=1)
        body = ttk.Frame(columns, style="Inner.TFrame")
        body.grid(row=0, column=0, sticky="nsew")
        live = ttk.Frame(columns, style="Inner.TFrame")
        live.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        ttk.Label(body, text="Prompt (modifiable)", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        self.prompt_parts = PromptPartsEditor(body, "chroma", preview_height=3, rows_height=240,
                                              split=lambda ed: self._split(), name="prompt_ia", text_height=10)
        self.prompt_parts.pack(fill="both", expand=True)
        self.prompt = self.prompt_parts.text   # prompt proposé, rangé par catégories
        self.token_counter = TokenCounter(self.prompt, body, lambda: Path(
            self.app.t2i.base_dir.get().strip() or CHROMA_BASE) / "tokenizer")
        ttk.Label(body, text="Prompt négatif", style="Muted.TLabel").pack(anchor="w", pady=(10, 4))
        self.negative = text_area(body, 3)
        self.negative.pack(fill="x")

        opts = ttk.Frame(body, style="Inner.TFrame")
        opts.pack(fill="x", pady=(10, 0))
        ttk.Label(opts, text="Format", style="Muted.TLabel").pack(side="left")
        self.format_var = tk.StringVar(value=PROMPT_IA_FORMATS["portrait"])
        ttk.Combobox(opts, textvariable=self.format_var, values=list(PROMPT_IA_FORMATS.values()),
                     state="readonly", width=26).pack(side="left", padx=(8, 0))
        self.recommended_var = tk.BooleanVar(value=True)
        rec = self.recommended_check = ttk.Checkbutton(hidden_holder(self), variable=self.recommended_var,
                                                       text="Steps et CFG recommandés du modèle")
        Tooltip(rec, lambda: "À l'envoi, ② Texte → Image prend les réglages recommandés pour son modèle Chroma "
                             "(HD : 26 steps, CFG 3,8 ; Flash : 12 steps, CFG 1).")

        self.status = ttk.Label(body, text="", style="Muted.TLabel", wraplength=520, justify="left")
        self.status.pack(anchor="w", pady=(10, 0))
        ttk.Label(live, text="Réponse du modèle (en direct)", style="Muted.TLabel").pack(anchor="w", pady=(0, 4))
        self.raw = text_area(live, 6)
        self.raw.pack(fill="both", expand=True)
        self.raw.configure(state="disabled")

    # ------------------------------------------------------------------ consignes (prompt_ia_data)
    def _data(self):
        """Consignes en vigueur (code + fichiers de emaki.data\\prompt_ia) ; ne lève jamais."""
        try:
            return prompt_ia.load_data()
        except Exception as e:   # par sécurité : load_data ne doit pas lever
            return dict(styles={k: (v, "") for k, v in prompt_ia.STYLES.items()}, options=dict(prompt_ia.OPTIONS),
                        used=[], warnings=[f"consignes illisibles : {e}"])

    def _refresh_styles(self):
        data = self._data()
        labels = list(data["styles"])
        self.style_combo.configure(values=labels)
        if self.style_var.get() not in labels:
            self.style_var.set(labels[0])
        self._show_data_status(data)
        return data

    def _update_raw_mode(self):
        """Mode brut : style, phrase studio et température ne servent pas ; on les grise."""
        raw = self.raw_var.get()
        self.style_combo.configure(state="disabled" if raw else "readonly")
        for widget in (self.studio_check, self.temperature_spin):
            widget.configure(state="disabled" if raw else "normal")
        self._refresh_styles()

    def _show_data_status(self, data):
        raw_file = getattr(prompt_ia, "RAW_FILE", "brut.json")
        raw = getattr(self, "raw_var", None) is not None and self.raw_var.get()
        # seuls les fichiers du mode en cours : brut.json en mode brut, les autres sinon
        mine = lambda name: (name == raw_file) == raw   # noqa: E731
        warnings = [w for w in data.get("warnings", []) if mine(w.split(" ", 1)[0])]
        used = [name for name in data.get("used", []) if mine(name)]
        if warnings:
            text, color = ("Mode brut : " if raw else "Consignes : ") + " ; ".join(warnings), WARNING
        elif raw:
            text, color = ("Mode brut : consigne Chroma " + ("personnalisée (brut.json)" if used else "par défaut")
                           + ", autres fichiers ignorés"), (SUCCESS if used else WARNING)
        elif used:
            text, color = "Consignes personnalisées : " + ", ".join(used), SUCCESS
        else:
            text, color = "Consignes par défaut", MUTED
        self.data_status.configure(text=text, foreground=color)

    def _open_data_dir(self):
        folder = prompt_ia.DATA_DIR
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not any(folder.glob("*.json")) and messagebox.askyesno(
                    "Consignes de Prompt IA",
                    f"Le dossier des consignes est vide :\n{folder}\n\nEmaki utilise donc les valeurs par défaut.\n\n"
                    "Créer les fichiers avec ces valeurs, pour les modifier ?\n(system.json, styles.json, "
                    "options.json, cadrage.json, brut.json pour le mode brut, correction.json pour « Corriger "
                    "pour Chroma » ; supprimez un fichier pour revenir aux valeurs par défaut)",
                    parent=self.winfo_toplevel()):
                if not prompt_ia.templates_up_to_date():   # copie des modèles livrés (templates\\prompt_ia)
                    for src in prompt_ia.TEMPLATES_DIR.glob("*.json"):
                        if not (folder / src.name).exists():
                            shutil.copy2(src, folder / src.name)
                else:   # modèles absents ou anciens : écrits depuis les valeurs du code
                    prompt_ia.export_defaults(folder)
        except OSError as e:
            messagebox.showerror("Consignes de Prompt IA", f"Dossier inaccessible :\n{folder}\n\n{e}")
            return
        self._refresh_styles()
        if hasattr(os, "startfile"):
            os.startfile(folder)
        else:
            messagebox.showinfo("Consignes de Prompt IA", str(folder))

    # ------------------------------------------------------------------ Ollama
    def check_ollama(self):
        """Vérifie Ollama et le modèle en arrière-plan (ne bloque pas l'interface, ne lève jamais)."""
        if self._check_running:
            return
        self._check_running = True
        model = self.model_var.get().strip()

        def run():
            try:
                result = prompt_ia.check(model)
            except Exception as e:   # par sécurité : check() ne doit pas lever
                result = dict(ok=False, level="danger", text=str(e), models=[], vision=None)
            self.events.put(("check", (model, result)))

        threading.Thread(target=run, daemon=True).start()

    def _show_check(self, model, result):
        self._check_running = False
        self.ollama_ok = result["ok"]
        self.ollama_vision = result.get("vision")
        color = {"ok": SUCCESS, "warning": WARNING}.get(result["level"], DANGER)
        self.ollama_status.configure(text=result["text"], foreground=color)
        installed = result.get("models") or []
        values = list(dict.fromkeys([m for m in installed if not m.startswith("nomic")]
                                    + list(prompt_ia.SUGGESTED_MODELS)))
        self.model_combo.configure(values=values)
        if model != self.model_var.get().strip():   # le modèle a changé pendant la vérification
            self.check_ollama()

    # ------------------------------------------------------------------ image
    def _browse_image(self):
        current = Path(self.image_path).parent if self.image_path else ROOT / "inputs"
        path = filedialog.askopenfilename(title="Photo de référence", filetypes=IMAGE_TYPES, initialdir=current)
        if path:
            self._load_image(path)

    def _use_t2i_image(self):
        path = self.app.t2i.last_image
        if path and Path(path).is_file():
            self._load_image(path)
        else:
            messagebox.showinfo("Prompt IA", "Aucune image générée pour l'instant dans « ② Texte → Image ».")

    def _load_image(self, path, quiet=False):
        try:
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Photo de référence", f"Impossible d'ouvrir l'image :\n{e}")
            return
        self.image_path = str(path)
        image.thumbnail((SIDEBAR_WIDTH - 60, 240), Image.Resampling.LANCZOS)
        self._thumb = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self._thumb, text="")
        if getattr(self, "ollama_vision", None) is False and not quiet:
            self._status("Ce modèle ne lit pas les images : choisissez un modèle avec vision (Gemma 4).", True)

    def _clear_image(self):
        self.image_path = None
        self._thumb = None
        self.image_label.configure(image="", text="Cliquez pour choisir une photo\n\nla pose sera reprise")

    # ------------------------------------------------------------------ écriture
    def _toggle_run(self):
        if self.worker and self.worker.is_alive():
            if self.job:
                self.job.cancel()
            self._status("Arrêt demandé…", True)
            return
        self._start()

    def _start(self):
        request = self.request.get("1.0", "end").strip()
        if not request and not self.image_path:
            messagebox.showinfo("Prompt IA", "Écrivez une demande ou choisissez une photo de référence.")
            return
        if self.app.is_busy():   # une génération utilise le GPU : on attend (message affiché par is_busy)
            return
        freed = release_gpu_models() if self.free_chroma_var.get() else []
        data = self._refresh_styles()   # consignes relues : un fichier modifié s'applique tout de suite
        try:
            temperature = float(self.temperature_var.get())
        except (tk.TclError, ValueError):
            temperature = data["options"].get("temperature", 0.8)
        style_label = self.style_var.get()
        style_key = data["styles"].get(style_label, (None, ""))[0]
        self.job = prompt_ia.Job(self.model_var.get(), request, style_key, self.image_path, self.studio_var.get(),
                                 temperature, self.keep_loaded_var.get(), data=data if "system_full" in data
                                 else None, think=self.think_var.get(), raw=self.raw_var.get(),
                                 free_others=self.free_chroma_var.get())
        job, events = self.job, self.events
        meta = dict(style="Brut" if job.raw else style_label, request=request, image=self.image_path,
                    model=job.model)

        def run():
            try:
                text = job.run(on_text=lambda chunk: events.put(("chunk", chunk)),
                               log=lambda msg: events.put(("log", msg)),
                               on_thinking=lambda chunk: events.put(("think", chunk)))
                meta["photo_format"] = job.photo_format
                events.put(("done", (text, job.stats, meta)))
            except prompt_ia.Cancelled:
                events.put(("cancelled", None))
            except prompt_ia.PromptIAError as e:
                events.put(("error", str(e)))
            except Exception as e:   # erreur imprévue : affichée, jamais fatale
                events.put(("error", f"Erreur inattendue : {e}\n\n{traceback.format_exc(limit=3)}"))

        self._set_raw("")
        self._raw_phase = None   # None, "think" (réflexion en cours), "answer"
        self.run_btn.configure(text="■  Arrêter")
        self._status("Écriture du prompt…")
        if freed:   # gardé en tête de la réponse (le statut est remplacé par les messages suivants)
            self._append_raw(f"[VRAM libérée : {', '.join(freed)}]\n\n")
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "think":
                    if getattr(self, "_raw_phase", None) != "think":
                        self._raw_phase = "think"
                        self._append_raw("Réflexion du modèle :\n", "thinking_head")
                    self._append_raw(payload, "thinking")
                elif kind == "chunk":
                    if getattr(self, "_raw_phase", None) == "think":
                        self._append_raw("\n\n── Réponse ──\n\n", "thinking_head")
                    self._raw_phase = "answer"
                    self._append_raw(payload)
                elif kind == "log":
                    self._status(payload, sticky=True)
                    if payload.startswith(("Cadrage", "Autres modèles")):   # gardés en tête de la réponse
                        self._append_raw(f"[{payload}]\n\n")
                elif kind == "check":
                    self._show_check(*payload)
                else:
                    self.run_btn.configure(text="✍  Écrire le prompt")
                    if getattr(self.job, "ollama_started", False):   # Ollama lancé pour cette demande : état à jour
                        self.check_ollama()
                    if kind == "done":
                        self._finish(*payload)
                    elif kind == "cancelled":
                        self._status("Arrêté.", True)
                    else:
                        self._status("Échec — voir le message.", True)
                        messagebox.showerror("Prompt IA", payload, parent=self.winfo_toplevel())
                        self.check_ollama()
        except queue.Empty:
            pass
        except Exception:   # l'onglet ne doit jamais casser la boucle de l'interface
            traceback.print_exc()
        self._poll_job = self.after(100, self._poll)

    def _auto_split(self):
        """Réponse sans catégories (le modèle n'a pas suivi la mise en page) : rangée dans les cases par Ollama."""
        self._split(auto=True)

    def _split(self, auto=False):
        """✂ Répartir depuis ✍ : réflexion (si cochée) et réponse affichées dans « Réponse du modèle »."""
        if self.prompt_parts.get_parts().is_empty() or self.is_busy_quiet() or (auto and self.prompt_parts.text_mode):
            return   # mode Texte : la réponse reste en texte, comme avant
        note = self.status.cget("text") if auto else ""
        think = bool(self.think_var.get())
        self._append_raw("\n\n── Rangement dans les cases (✂ Répartir"
                         + (", automatique" if auto else "") + ") ──\n\n", "thinking_head")
        state = {"phase": None}

        def thinking(chunk):
            if state["phase"] != "think":
                state["phase"] = "think"
                self._append_raw("Réflexion du modèle :\n", "thinking_head")
            self._append_raw(chunk, "thinking")

        def answer(chunk):
            if state["phase"] == "think":
                self._append_raw("\n\n── Réponse ──\n\n", "thinking_head")
            state["phase"] = "answer"
            self._append_raw(chunk)

        self._status((note + " · " if note else "") + "Rangement dans les cases (✂ Répartir)…", sticky=True)
        self.app.split_prompt(self.prompt_parts, think=think, on_thinking=thinking, on_text=answer,
                              notify=lambda text, error: self._status((note + " · " if note else "") + text, error))

    def is_busy_quiet(self):
        return bool(self.worker is not None and self.worker.is_alive())

    def _finish(self, text, stats, meta):
        result = prompt_ia.parse(text)
        if not result["prompt"]:
            self._status("Réponse reçue, mais sans prompt lisible : voir la réponse brute.", True)
            return
        if meta.get("photo_format"):   # avec une photo, le format suit ses proportions (pas l'avis du modèle)
            result["format"] = meta["photo_format"]
        self._show_result(result["prompt"], result["negative"], result["format"])
        if not meta.get("style") == "Brut" and not prompt_parts.has_labels(result["prompt"]):
            self.after(200, self._auto_split)   # le modèle n'a pas rangé sa réponse : ✂ Répartir tout seul
        speed = stats.get("speed")
        note = f"Prompt écrit en {stats.get('seconds', 0):.0f} s" + (f" · {speed:.1f} tokens/s" if speed else "")
        if stats.get("reason") == "length":
            note += " · réponse coupée (limite de longueur)"
        if not result["negative"]:
            note += " · pas de négatif proposé"
        self._status(note, warning=stats.get("reason") == "length")
        entry = dict(meta, time=time.strftime("%d/%m %H:%M"), prompt=result["prompt"],
                     negative=result["negative"], format=result["format"])
        self.history.insert(0, entry)
        del self.history[self.HISTORY_MAX:]
        self._refresh_history()

    def _show_result(self, prompt, negative, fmt):
        for widget, text in ((self.prompt, prompt), (self.negative, negative or "")):
            widget.edit_separator()
            widget.delete("1.0", "end")
            widget.insert("1.0", text)
            widget.edit_separator()
        if fmt in PROMPT_IA_FORMATS:
            self.format_var.set(PROMPT_IA_FORMATS[fmt])

    def _refresh_history(self):
        labels = [f"{h.get('time', '')} · {h.get('style', '').split(':')[0].strip()} · "
                  f"{(h.get('request') or Path(h.get('image') or '').name or '')[:50]}" for h in self.history]
        self.history_combo.configure(values=labels)
        if labels:
            self.history_combo.current(0)

    def _load_history(self):
        i = self.history_combo.current()
        if 0 <= i < len(self.history):
            h = self.history[i]
            self._show_result(h.get("prompt", ""), h.get("negative", ""), h.get("format"))
            self._status("Prompt repris de l'historique.")

    # ------------------------------------------------------------------ envoi
    def _send(self, generate):
        prompt = prompt_for_transfer(self.prompt)   # étiquetée : ② garde les catégories
        if not prompt:
            messagebox.showinfo("Prompt IA", "Pas encore de prompt : « ✍ Écrire le prompt » d'abord.")
            return
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Prompt IA", "Le modèle écrit encore : attendez la fin ou arrêtez-le.")
            return
        t2i = self.app.t2i
        # Réponse sans négatif (mode brut, ou le modèle n'en a pas écrit) : le négatif de ② est gardé.
        negative = self.negative.get("1.0", "end").strip() or None
        if not t2i.receive_prompt(prompt, negative):
            return
        self._status("Prompt envoyé vers ② Texte → Image" + (" avec le négatif." if negative else
                                                             " ; son négatif est gardé (pas de négatif ici)."))
        fmt = self.format_var.get()
        if fmt in T2I_FORMATS:
            t2i.format_var.set(fmt)
            t2i._apply_format()
        if self.recommended_var.get():
            t2i._apply_recommended()
        if self.keep_loaded_var.get():   # le modèle gardé chargé occupe la VRAM : on le décharge avant Chroma
            model = self.model_var.get().strip()
            threading.Thread(target=prompt_ia.unload, args=(model,), daemon=True).start()
        self.app.notebook.select(t2i)
        if generate:
            if t2i.worker and t2i.worker.is_alive():
                messagebox.showinfo("Génération en cours", "Le prompt est placé dans ② Texte → Image ; une "
                                                           "génération est déjà en cours : relancez quand elle est "
                                                           "terminée.")
            else:
                t2i._generate()

    def _copy(self):
        text = self.prompt.get("1.0", "end").strip()
        negative = self.negative.get("1.0", "end").strip()
        if negative:
            text += "\n\nNEGATIVE:\n" + negative
        self.clipboard_clear()
        self.clipboard_append(text)
        self._status("Prompt copié.")

    # ------------------------------------------------------------------ divers
    def _set_raw(self, text):
        self.raw.configure(state="normal")
        self.raw.delete("1.0", "end")
        self.raw.insert("1.0", text)
        self.raw.configure(state="disabled")

    def _append_raw(self, text, tag=None):
        self.raw.configure(state="normal")
        if tag:   # réflexion en gris (couleurs du thème en cours)
            self.raw.tag_configure("thinking", foreground=MUTED)
            self.raw.tag_configure("thinking_head", foreground=MUTED, font=("Segoe UI", 9, "bold"))
            self.raw.insert("end", text, tag)
        else:
            self.raw.insert("end", text)
        self.raw.see("end")
        self.raw.configure(state="disabled")

    def _status(self, message, warning=False, sticky=False):
        self.status.configure(text=message, foreground=WARNING if warning else (MUTED if sticky else SUCCESS))
        if self._status_job:
            self.after_cancel(self._status_job)
            self._status_job = None
        if not sticky:
            self._status_job = self.after(12000, lambda: self.status.configure(text=""))

    def get_state(self):
        try:
            temperature = float(self.temperature_var.get())
        except (tk.TclError, ValueError):
            temperature = 0.8
        return dict(model=self.model_var.get(), style=self.style_var.get(), studio=self.studio_var.get(),
                    temperature=temperature, free_chroma=self.free_chroma_var.get(), think=self.think_var.get(),
                    raw=self.raw_var.get(),
                    keep_loaded=self.keep_loaded_var.get(), recommended=self.recommended_var.get(),
                    request=self.request.get("1.0", "end-1c"), image=self.image_path,
                    prompt=prompt_for_transfer(self.prompt), negative=self.negative.get("1.0", "end-1c"),
                    format=self.format_var.get(), history=self.history[:self.HISTORY_MAX])

    def set_state(self, state):
        if not isinstance(state, dict):
            return
        try:
            for var, key in ((self.model_var, "model"), (self.style_var, "style"), (self.format_var, "format")):
                if state.get(key):
                    var.set(state[key])
            self._refresh_styles()   # style enregistré absent des consignes actuelles : premier de la liste
            for var, key in ((self.studio_var, "studio"), (self.free_chroma_var, "free_chroma"),
                             (self.think_var, "think"), (self.raw_var, "raw"),
                             (self.keep_loaded_var, "keep_loaded"), (self.recommended_var, "recommended")):
                if key in state:
                    var.set(bool(state[key]))
            self._update_raw_mode()   # après la case « Mode brut » : grise style, studio et température
            if isinstance(state.get("temperature"), (int, float)):
                self.temperature_var.set(state["temperature"])
            for widget, key in ((self.request, "request"), (self.prompt, "prompt"), (self.negative, "negative")):
                widget.delete("1.0", "end")
                widget.insert("1.0", state.get(key) or "")
            if state.get("image") and Path(state["image"]).is_file():
                self._load_image(state["image"], quiet=True)
            self.history = [h for h in state.get("history") or [] if isinstance(h, dict)]
            self._refresh_history()
        except Exception:   # réglages abîmés : on garde les valeurs par défaut
            traceback.print_exc()

    def close(self):
        if self.job:
            self.job.cancel()
        try:
            self.after_cancel(self._poll_job)
        except Exception:
            pass


def replace_text_undoable(widget, text):
    """Remplace le contenu d'un champ en un seul pas d'annulation (un Ctrl+Z rend l'ancien texte)."""
    widget.edit_separator()
    widget.configure(autoseparators=False)
    try:
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
    finally:
        widget.configure(autoseparators=True)
    widget.edit_separator()
    widget.see("1.0")


def style_prompt_labels(widget):
    """Colore les libellés de catégorie (« [Lumière] ») d'une zone de prompt affichée ligne par ligne."""
    try:
        widget.tag_configure("plabel", foreground=ACCENT)
        widget.tag_remove("plabel", "1.0", "end")
        text = widget.get("1.0", "end-1c")
    except tk.TclError:
        return
    for m in prompt_parts.LABEL_RE.finditer(text):
        if prompt_parts._known(m.group(1)):
            widget.tag_add("plabel", f"1.0 + {m.start()} chars", f"1.0 + {m.end()} chars")
    widget.tag_raise("plabel")


def without_label_ranges(text, ranges):
    """Plages de différences hors des libellés de catégorie (un libellé ajouté n'est pas un changement)."""
    labels = [(m.start(), m.end()) for m in prompt_parts.LABEL_RE.finditer(text or "")
              if prompt_parts._known(m.group(1))]
    return [(a, b) for a, b in ranges if not any(la <= a and b <= lb for la, lb in labels)]


def set_prompt_widget(widget, text):
    """Place un prompt (étiqueté ou lisible « [Lumière] … ») dans une zone : rangé dans les cases si c'est un
    aperçu de cases, sinon en texte suivi. Un seul pas d'annulation."""
    if getattr(widget, "editor", None) is not None:
        widget.editor.set_text(text)
    else:
        replace_text_undoable(widget, prompt_parts.plain(text))


def read_png_fields(path):
    """Champs texte d'un PNG d'Emaki (prompt, negative_prompt, seed, cfg…) ; {} si illisible."""
    try:
        with Image.open(path) as im:
            return {k: str(v) for k, v in im.info.items() if isinstance(v, str)}
    except Exception:
        return {}


class ImproveDialog(tk.Toplevel):
    """« 🔁 Améliorer d'après l'image » (② et ④) : la dernière image et le prompt qui l'a produite (lu dans le PNG),
    une remarque facultative de l'utilisateur ; le modèle d'Ollama de l'onglet ✍ (avec vision) compare l'image au
    prompt, liste les écarts et réécrit le prompt (et le négatif si CFG > 1) pour les corriger sans changer
    l'intention ; consigne d'amelioration.json. « Remplacer et générer » relance (même seed si coché) ; la nouvelle
    image s'affiche dans la fenêtre pour un nouvel essai. Sans Ollama : message, rien ne plante."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab, self.app = tab, tab.app
        self.events = queue.Queue()
        self.worker = None   # vu par App.gpu_busy()
        self.job = None
        self.image_path = None
        self.meta = {}
        self.cfg = None
        self.waiting = False   # « Remplacer et générer » : attend la nouvelle image de l'onglet
        self.source_prompt = ""
        self.from_png = False
        self._idle_since = None
        self.title("Améliorer le prompt d'après l'image")
        self.configure(bg=CARD)
        self.transient(tab.winfo_toplevel())
        self.minsize(980, 640)
        self.keep_seed = tk.BooleanVar(value=True)
        self._diff_job = None
        self._info_text = ""
        self._build()
        center_window(self, 1320, 860)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda e: self._close())
        self._poll_job = self.after(100, self._poll)
        self._load_image(tab.last_image)

    # ------------------------------------------------------------------ UI
    def _build(self):
        body = ttk.Frame(self, padding=16, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="🔁  Améliorer le prompt d'après l'image", style="CardTitle.TLabel").pack(anchor="w")
        self.info = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=1260)
        self.info.pack(anchor="w", pady=(4, 8))

        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        seed = ttk.Checkbutton(buttons, variable=self.keep_seed, text="Garder le seed de cette image")
        seed.pack(side="left")
        Tooltip(seed, lambda: "Relancer avec le même seed : la composition de départ reste proche, on juge l'effet "
                              "du prompt amélioré. Décoché : seed de l'onglet (aléatoire s'il est coché).")
        self.generate_btn = ttk.Button(buttons, text="Remplacer et générer", style="Accent.TButton",
                                       command=lambda: self._replace(generate=True), state="disabled")
        self.generate_btn.pack(side="right")
        self.replace_btn = ttk.Button(buttons, text="Remplacer", command=self._replace, state="disabled")
        self.replace_btn.pack(side="right", padx=(0, 8))
        ttk.Button(buttons, text="Fermer", command=self._close).pack(side="right", padx=(0, 8))
        self.status = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=1260)
        self.status.pack(side="bottom", anchor="w", pady=(8, 0))

        main = ttk.Frame(body, style="Inner.TFrame")
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=5, uniform="c")
        main.columnconfigure(1, weight=6, uniform="c")
        main.rowconfigure(0, weight=1)

        left = ttk.Frame(main, style="Inner.TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        # rangés depuis le bas : les commandes gardent leur place, l'image prend le reste
        row = ttk.Frame(left, style="Inner.TFrame")
        row.pack(side="bottom", fill="x", pady=(8, 0))
        self.analyze_btn = ttk.Button(row, text="🔍  Analyser et améliorer", style="Accent.TButton",
                                      command=self.start)
        self.analyze_btn.pack(side="left")
        ttk.Checkbutton(row, variable=self.app.prompt_ia.think_var,
                        text="Réflexion (thinking)").pack(side="left", padx=(14, 0))
        self.remark = text_area(left, 3)
        self.remark.pack(side="bottom", fill="x")
        ttk.Label(left, text="Ce qui ne va pas (facultatif, en français) : « les mains sont ratées », « je voulais "
                             "un plan plus large »…", style="Muted.TLabel", wraplength=560,
                  justify="left").pack(side="bottom", anchor="w", pady=(10, 4))
        self.caption = ttk.Label(left, text="", style="Muted.TLabel")
        self.caption.pack(side="bottom", anchor="w", pady=(6, 0))
        self.viewer = ImageViewer(left, "Dernière image de l'onglet")
        self.viewer.pack(fill="both", expand=True)

        right = ttk.Frame(main, style="Inner.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        self.source_label = ttk.Label(right, text="Prompt de l'image · barré : retiré ou changé",
                                      style="Muted.TLabel")
        self.source_label.pack(anchor="w", pady=(0, 4))
        self.before = tk.Text(right, height=7, wrap="word", font=prompt_font(), relief="flat", bg=SOFT_BG, fg=TEXT,
                              padx=10, pady=8, highlightthickness=1, highlightbackground=BORDER)
        self.before.pack(fill="x")
        self.before.tag_configure("removed", overstrike=True, foreground=DANGER)
        self.before.configure(state="disabled")
        ttk.Label(right, text="Prompt amélioré (modifiable) · surligné : ajouté ou changé",
                  style="Muted.TLabel").pack(anchor="w", pady=(10, 4))
        self.after_text = text_area(right, 9)
        self.after_text.pack(fill="both", expand=True)
        self.after_text.tag_configure("added", background=blend(CARD, SUCCESS, 0.30))
        self.after_text.bind("<KeyRelease>", lambda e: self._schedule_diff(), add="+")
        self.negative_box = ttk.Frame(right, style="Inner.TFrame")   # CFG > 1 seulement
        self.negative_label = ttk.Label(self.negative_box, text="Négatif amélioré (modifiable)",
                                        style="Muted.TLabel")
        self.negative_label.pack(anchor="w", pady=(10, 4))
        self.negative = text_area(self.negative_box, 2)
        self.negative.pack(fill="x")
        self.issues = ttk.Label(right, text="", style="Inner.TLabel", justify="left", wraplength=640,
                                foreground=WARNING)
        self.issues.pack(anchor="w", pady=(10, 0))
        self.advice = ttk.Label(right, text="", style="Inner.TLabel", justify="left", wraplength=640)
        self.advice.pack(anchor="w", pady=(6, 0))
        self.think_box = ttk.Frame(right, style="Inner.TFrame")
        ttk.Label(self.think_box, text="Réflexion du modèle (en direct)", style="Muted.TLabel").pack(
            anchor="w", pady=(8, 4))
        self.thinking = tk.Text(self.think_box, height=4, wrap="word", relief="flat", bg=SOFT_BG, fg=MUTED,
                                font=("Segoe UI", 9), padx=10, pady=6, highlightthickness=1,
                                highlightbackground=BORDER)
        self.thinking.pack(fill="x")
        self.thinking.configure(state="disabled")

    # ------------------------------------------------------------------ image
    def _load_image(self, path):
        """Image à améliorer et son prompt (lu dans le PNG ; à défaut, celui du champ de l'onglet)."""
        self.image_path = str(path) if path else None
        self.waiting = False
        if not self.image_path or not Path(self.image_path).is_file():
            self._status("Pas d'image à analyser.", warning=True)
            return
        try:
            with Image.open(self.image_path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as e:
            self._status(f"Impossible d'ouvrir l'image : {e}", warning=True)
            return
        self.viewer.show(image)
        self.meta = read_png_fields(self.image_path)
        prompt = self.meta.get("prompt", "").strip()
        self.from_png = bool(prompt)
        if not prompt:   # image « privée » (sans prompt dans le PNG) ou d'un autre programme
            prompt = self.tab.prompt.get("1.0", "end").strip()
            self.meta.setdefault("negative_prompt", self.tab.full_negative() if hasattr(self.tab, "full_negative")
                                 else self.tab.negative.get("1.0", "end").strip())
        try:
            self.cfg = float(self.meta.get("cfg", "") or self.tab.cfg_var.get())
        except (ValueError, tk.TclError):
            self.cfg = None
        self.source_prompt = prompt
        seed = self.meta.get("seed", "")
        self.caption.configure(text=f"{Path(self.image_path).name} · {image.width}×{image.height}"
                                    + (f" · seed {seed}" if seed else "")
                                    + (f" · CFG {self.cfg:g}".replace(".", ",") if self.cfg is not None else ""))
        self.source_label.configure(text=("Prompt de l'image (lu dans le PNG)" if self.from_png else
                                          "Prompt du champ de l'onglet (le PNG ne contient pas de prompt)")
                                    + " · barré : retiré ou changé")
        self.before.configure(state="normal")
        self.before.delete("1.0", "end")
        self.before.insert("1.0", prompt)
        self.before.configure(state="disabled")
        PromptCorrectionDialog._set_text(self.after_text, "")
        PromptCorrectionDialog._set_text(self.negative, "")
        self.negative_box.pack_forget()
        self.issues.configure(text="")
        self.advice.configure(text="")
        self._set_diff([], [])
        for button in (self.replace_btn, self.generate_btn):
            button.configure(state="disabled")
        self.analyze_btn.configure(state="normal" if prompt else "disabled")
        self.info.configure(text="Décrivez ce qui ne va pas (ou laissez vide), puis « Analyser et améliorer ». "
                                 "Le modèle de l'onglet ✍ regarde l'image et la compare au prompt.",
                            foreground=MUTED)
        if not prompt:
            self._status("Pas de prompt pour cette image (ni dans le PNG, ni dans le champ).", warning=True)

    # ------------------------------------------------------------------ analyse
    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if not self.image_path or not self.source_prompt:
            return
        ia = self.app.prompt_ia
        if getattr(ia, "ollama_vision", None) is False:
            messagebox.showinfo("Améliorer d'après l'image", "Le modèle choisi dans l'onglet ✍ Prompt IA ne lit "
                                                             "pas les images : choisissez un modèle avec vision "
                                                             "(Gemma 4, par exemple).", parent=self)
            return
        if self.app.is_busy():
            return
        free = bool(ia.free_chroma_var.get())
        freed = release_gpu_models() if free else []
        data = ia._data()
        no_negative = self.cfg is not None and abs(self.cfg - 1.0) < 1e-6
        want_negative = bool(data.get("improve_negative", True)) and not no_negative
        think = bool(ia.think_var.get())
        self.job = prompt_ia.Job(ia.model_var.get(), self.source_prompt, image_path=self.image_path,
                                 keep_loaded=ia.keep_loaded_var.get(),
                                 data=data if "improve_system" in data else None, think=think, correct=True,
                                 target="improve", free_others=free, no_negative=no_negative,
                                 want_negative=want_negative, negative=self.meta.get("negative_prompt", ""),
                                 remark=self.remark.get("1.0", "end").strip())
        used = "amelioration.json" in data.get("used", [])
        warning = next((w for w in data.get("warnings", []) if w.startswith("amelioration.json")), "")
        vram = (" · VRAM libérée avant : " + (", ".join(freed) if freed else "rien à libérer côté Emaki")) if free \
            else " · VRAM non libérée (case décochée dans l'onglet ✍)"
        self._info_text = (f"Modèle : {self.job.model} · Réflexion : {'oui' if think else 'non'} · Consigne : "
                           + (warning or ("amelioration.json" if used else "par défaut"))
                           + (" · CFG 1 : sans négatif, négations réécrites en positif" if no_negative else "")
                           + vram + ". L'intention du prompt est gardée : rien n'est ajouté ni retiré.")
        self.info.configure(text=self._info_text, foreground=WARNING if warning else MUTED)
        job, events = self.job, self.events

        def run():
            try:
                text = job.run(on_text=lambda chunk: events.put(("chunk", chunk)),
                               log=lambda msg: events.put(("log", msg)),
                               on_thinking=lambda chunk: events.put(("think", chunk)))
                events.put(("done", (text, job.stats)))
            except prompt_ia.Cancelled:
                events.put(("cancelled", None))
            except prompt_ia.PromptIAError as e:
                events.put(("error", str(e)))
            except Exception as e:   # erreur imprévue : affichée, jamais fatale
                events.put(("error", f"Erreur inattendue : {e}\n\n{traceback.format_exc(limit=3)}"))

        PromptCorrectionDialog._set_text(self.after_text, "")
        PromptCorrectionDialog._set_text(self.thinking, "", readonly=True)
        self.negative_box.pack_forget()
        self.issues.configure(text="")
        self.advice.configure(text="")
        if think:
            self.think_box.pack(fill="x")
        else:
            self.think_box.pack_forget()
        self._set_diff([], [])
        for button in (self.replace_btn, self.generate_btn):
            button.configure(state="disabled")
        self.analyze_btn.configure(text="■  Arrêter", command=self._stop)
        self._status("Analyse de l'image…", sticky=True)
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _stop(self):
        if self.job:
            self.job.cancel()
        self._status("Arrêt demandé…", warning=True)

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "think":
                    self.thinking.configure(state="normal")
                    self.thinking.insert("end", payload)
                    self.thinking.see("end")
                    self.thinking.configure(state="disabled")
                elif kind == "chunk":
                    self.after_text.insert("end", payload)
                    self.after_text.see("end")
                elif kind == "log":
                    self._status(payload, sticky=True)
                    if payload.startswith("Autres modèles"):
                        self._info_text = self._info_text.rstrip(".") + " · " + payload + "."
                        self.info.configure(text=self._info_text)
                else:
                    self.analyze_btn.configure(text="🔍  Analyser et améliorer", command=self.start)
                    if getattr(self.job, "ollama_started", False):   # Ollama lancé : état de l'onglet ✍ à jour
                        self.tab.app.prompt_ia.check_ollama()
                    if kind == "done":
                        self._finish(*payload)
                    elif kind == "cancelled":
                        self._status("Arrêté.", warning=True)
                    else:
                        self._status("Échec — voir le message.", warning=True)
                        messagebox.showerror("Améliorer d'après l'image", payload, parent=self)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        except Exception:
            traceback.print_exc()
        try:
            self._check_new_image()
        except tk.TclError:
            return
        except Exception:
            traceback.print_exc()
        try:
            self._poll_job = self.after(150, self._poll)
        except tk.TclError:
            pass

    def _check_new_image(self):
        """« Remplacer et générer » : la nouvelle image de l'onglet arrive dans la fenêtre."""
        tab_busy = self.tab.worker is not None and self.tab.worker.is_alive()
        if self.waiting and tab_busy:
            self._idle_since = None
        elif self.waiting and self.tab.last_image and self.tab.last_image != self.image_path:
            self._load_image(self.tab.last_image)
            self._status("Nouvelle image : dites ce qui ne va pas encore (ou laissez vide), puis « Analyser et "
                         "améliorer ».")
        elif self.waiting:   # génération finie sans nouvelle image : on laisse à l'onglet le temps de l'afficher
            self._idle_since = self._idle_since or time.monotonic()
            if time.monotonic() - self._idle_since > 2.0:
                self.waiting = False   # génération annulée ou en erreur
                self._status("Pas de nouvelle image (génération annulée ou en erreur).", warning=True)

    def _finish(self, text, stats):
        result = prompt_ia.parse_improve(text)
        if not result["prompt"]:
            self._status("Réponse reçue, mais sans prompt lisible : la réponse brute est à droite (modifiable).",
                         warning=True)
            for button in (self.replace_btn, self.generate_btn):
                button.configure(state="normal")
            return
        PromptCorrectionDialog._set_text(self.after_text, prompt_parts.display(result["prompt"], "chroma"))
        self._refresh_diff()
        if result["negative"] and self.job.want_negative:
            current = self.meta.get("negative_prompt", "").strip()
            self.negative_label.configure(text="Négatif amélioré (modifiable)" + (
                " · actuel : " + (current[:90] + "…" if len(current) > 90 else current) if current else ""))
            PromptCorrectionDialog._set_text(self.negative, result["negative"])
            self.negative_box.pack(fill="x", after=self.after_text)
        self.issues.configure(text=("Écarts constatés :\n" + "\n".join("• " + i for i in result["issues"]))
                              if result["issues"] else "")
        self.advice.configure(text=("Conseils :\n" + "\n".join("• " + a for a in result["advice"]))
                              if result["advice"] else "")
        for button in (self.replace_btn, self.generate_btn):
            button.configure(state="normal")
        speed = stats.get("speed")
        note = f"Prompt amélioré en {stats.get('seconds', 0):.0f} s" + (f" · {speed:.1f} tokens/s" if speed else "")
        if stats.get("reason") == "length":
            note += " · réponse coupée (limite de longueur) : relisez la fin"
        self._status(note, warning=stats.get("reason") == "length")

    # ------------------------------------------------------------------ différences
    def _schedule_diff(self):
        if self._diff_job:
            self.after_cancel(self._diff_job)
        self._diff_job = self.after(300, self._refresh_diff)

    def _refresh_diff(self):
        self._diff_job = None
        if self.worker and self.worker.is_alive():
            return
        after = self.after_text.get("1.0", "end-1c")
        removed, added = prompt_ia.word_diff(self.source_prompt, after)
        self._set_diff(removed, without_label_ranges(after, added))

    def _set_diff(self, removed, added):
        PromptCorrectionDialog._set_diff(self, removed, added)

    # ------------------------------------------------------------------ remplacer
    def _replace(self, generate=False):
        prompt = prompt_parts.labeled(self.after_text.get("1.0", "end"), "chroma")
        if not prompt:
            return
        tab = self.tab
        if generate and self.app.is_busy():
            return
        set_prompt_widget(tab.prompt, prompt)   # rangé dans les cases de l'onglet
        negative = " ".join(self.negative.get("1.0", "end").split())
        if hasattr(tab, "specific_negative"):   # termes du négatif générique : déjà ajoutés à la génération
            negative = tab.specific_negative(negative)
        if self.negative_box.winfo_ismapped() and negative:
            replace_text_undoable(tab.negative, negative)
        seed = self.meta.get("seed", "").strip()
        if self.keep_seed.get() and seed.isdigit():
            tab.random_seed.set(False)
            tab.seed_var.set(seed)
            tab._toggle_seed()
        ia = self.app.prompt_ia
        if ia.keep_loaded_var.get() and self.job:   # le modèle gardé chargé libère la VRAM pour Chroma
            threading.Thread(target=prompt_ia.unload, args=(self.job.model,), daemon=True).start()
        if not generate:
            self._status("Prompt remplacé dans l'onglet (Ctrl+Z dans le champ pour revenir).")
            return
        tab._generate()
        if tab.worker is not None and tab.worker.is_alive():
            self.waiting = True
            self._idle_since = None
            for button in (self.replace_btn, self.generate_btn):
                button.configure(state="disabled")
            self._status("Génération en cours dans l'onglet… la nouvelle image s'affichera ici.", sticky=True)

    # ------------------------------------------------------------------ fin
    def _close(self):
        if self.worker and self.worker.is_alive() and self.job:
            self.job.cancel()
        try:
            self.after_cancel(self._poll_job)
        except (tk.TclError, ValueError):
            pass
        if getattr(self.app, "improve_dialog", None) is self:
            self.app.improve_dialog = None
        self.destroy()

    def _status(self, message, warning=False, sticky=False):
        self.status.configure(text=message, foreground=WARNING if warning else (MUTED if sticky else SUCCESS))


class PromptCorrectionDialog(tk.Toplevel):
    """« ✨ Corriger pour Chroma / Wan » : le modèle d'Ollama de l'onglet ✍ Prompt IA réécrit le prompt tapé sans en
    changer le sens. target « chroma » (② et ④ : phrases, anglais, médium en premier, indices de réalisme ;
    correction.json) ; « i2v » (⑤) ou « s2v » (⑥) : prompt vidéo Wan 2.2 (le mouvement, la caméra), avec l'image de
    départ si le modèle lit les images et la durée du clip ; correction_wan.json. Original et correction côte à côte,
    différences surlignées ; « Remplacer » place la correction dans le champ (Ctrl+Z dans le champ revient à
    l'ancien prompt). Sans Ollama : message, rien ne plante."""

    TITLES = {"chroma": "Corriger le prompt pour Chroma", "i2v": "Corriger le prompt pour Wan (image → vidéo)",
              "s2v": "Corriger le prompt pour Wan (son → vidéo)",
              "sequence": "Améliorer le prompt du plan (séquence)"}
    FILES = {"chroma": "correction.json", "i2v": "correction_wan.json", "s2v": "correction_wan.json",
             "sequence": "sequence.json"}

    def __init__(self, tab, target="chroma", image=None, seconds=None, cfg=None, sequence=None):
        super().__init__(tab)
        self.tab, self.app = tab, getattr(tab, "app", tab)
        self.target = target if target in self.TITLES else "chroma"
        self.image = image if image and Path(image).is_file() else None
        self.seconds = seconds
        self.cfg = cfg   # 1 : le négatif est ignoré par le modèle (Chroma Flash, Wan AIO)
        self.sequence = sequence   # ⑦ : fil conducteur, plans précédents, rang du plan
        self.events = queue.Queue()
        self.worker = None   # vu par App.gpu_busy() : pas de génération Chroma pendant la correction
        self.job = None
        self.answer = ""
        self.result = None
        self.scheme = "chroma" if self.target == "chroma" else "wan"
        self.original = prompt_for_transfer(tab.prompt)   # prompt corrigé (texte de gauche, modifiable), étiqueté
        self.opened = prompt_parts.canonical(self.original, self.scheme)   # prompt à l'ouverture (confirmation)
        self.original_negative = tab.negative.get("1.0", "end").strip()
        self.title(self.TITLES[self.target])
        self.configure(bg=CARD)
        self.transient(tab.winfo_toplevel())
        self.minsize(800, 520)
        self._diff_job = None
        self._build()
        center_window(self, 1150, 720)
        self.protocol("WM_DELETE_WINDOW", lambda: self._close(force=True))   # ✕ ou Échap : arrêter et fermer
        self.bind("<Escape>", lambda e: self._close(force=True))
        self._poll_job = self.after(100, self._poll)
        self.start()

    # ------------------------------------------------------------------ UI
    def _build(self):
        body = ttk.Frame(self, padding=18, style="Inner.TFrame")
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x")
        self._thumb = None
        if self.image:   # image de départ (Wan) : vignette, pour voir ce que le modèle regarde
            try:
                with Image.open(self.image) as im:
                    thumb = ImageOps.exif_transpose(im).convert("RGB")
                thumb.thumbnail((140, 90), Image.Resampling.LANCZOS)
                self._thumb = ImageTk.PhotoImage(thumb)
                ttk.Label(head, image=self._thumb, style="Inner.TLabel").pack(side="right", padx=(12, 0))
            except Exception:
                self._thumb = None
        ttk.Label(head, text="✨  " + self.TITLES[self.target], style="CardTitle.TLabel").pack(anchor="w")
        self.info = ttk.Label(head, text="", style="Muted.TLabel", justify="left", wraplength=920)
        self.info.pack(anchor="w", pady=(4, 10))

        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(side="bottom", fill="x", pady=(12, 0))
        self.again_btn = ttk.Button(buttons, text="↻  Recommencer", command=self.start)
        self.again_btn.pack(side="left")
        # même variable que la case de l'onglet ✍ : un seul réglage, appliqué à la prochaine correction
        self.think_check = ttk.Checkbutton(buttons, variable=self.app.prompt_ia.think_var,
                                           text="Réflexion (thinking) : plus lent, meilleur")
        self.think_check.pack(side="left", padx=(14, 0))
        Tooltip(self.think_check, lambda: "Le modèle raisonne avant de corriger (affiché en gris en bas) : plus "
                                          "lent, souvent plus juste. Même réglage que la case de l'onglet ✍ Prompt "
                                          "IA. Changé pendant une correction : appliqué avec « Recommencer ».")
        self.replace_btn = ttk.Button(buttons, text="Remplacer le prompt", style="Accent.TButton",
                                      command=self._replace, state="disabled")
        self.replace_btn.pack(side="right")
        self.cancel_btn = ttk.Button(buttons, text="Annuler", command=self._close)
        self.cancel_btn.pack(side="right", padx=(0, 8))
        self.status = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=1080)
        self.status.pack(side="bottom", anchor="w", pady=(8, 0))

        # bas de la fenêtre (rangés depuis le bas) : réflexion, changements, négatif proposé
        self.think_box = ttk.Frame(body, style="Inner.TFrame")   # affiché si la réflexion est active
        ttk.Label(self.think_box, text="Réflexion du modèle (en direct, n'entre pas dans le prompt)",
                  style="Muted.TLabel").pack(anchor="w", pady=(10, 4))
        self.thinking = tk.Text(self.think_box, height=5, wrap="word", relief="flat", bg=SOFT_BG, fg=MUTED,
                                font=("Segoe UI", 9), padx=10, pady=6, highlightthickness=1,
                                highlightbackground=BORDER)
        self.thinking.pack(fill="x")
        self.thinking.configure(state="disabled")
        self.notes = ttk.Label(body, text="", style="Inner.TLabel", justify="left", wraplength=1080)
        self.notes.pack(side="bottom", anchor="w", pady=(10, 0))
        self.negative_box = ttk.Frame(body, style="Inner.TFrame")   # affiché si un négatif est proposé
        self.negative_title = ttk.Label(self.negative_box, text="Négatif proposé (le vôtre est vide)",
                                        style="Muted.TLabel", wraplength=1080, justify="left")
        self.negative_title.pack(anchor="w", pady=(10, 4))
        self.negative = text_area(self.negative_box, 2)
        self.negative.pack(fill="x")
        self.negative_var = tk.BooleanVar(value=True)
        self.negative_check = ttk.Checkbutton(self.negative_box, variable=self.negative_var,
                                              text="Mettre aussi ce négatif dans le champ « Prompt négatif »")
        self.negative_check.pack(anchor="w", pady=(4, 0))
        self.specific_mode = False   # négatif propre à l'image écrit à chaque correction (negatif_specifique.json)

        cols = ttk.Frame(body, style="Inner.TFrame")
        cols.pack(fill="both", expand=True)
        self.cols = cols
        cols.columnconfigure(0, weight=1, uniform="col")
        cols.columnconfigure(1, weight=1, uniform="col")
        cols.rowconfigure(1, weight=1)
        left_label = ttk.Label(cols, text="Votre prompt (modifiable : ↻ Recommencer ou Ctrl+Entrée le corrige) · "
                                          "barré : retiré ou changé", style="Muted.TLabel")
        left_label.grid(row=0, column=0, sticky="w", pady=(0, 4))
        Tooltip(left_label, lambda: "Changez le prompt ici (ajout, retrait, précision), puis « ↻ Recommencer » ou "
                                    "Ctrl+Entrée : c'est ce texte qui est corrigé. Ctrl+Z annule vos modifications. "
                                    "« Remplacer le prompt » met toujours dans l'onglet le prompt corrigé (à droite).")
        ttk.Label(cols, text="Prompt corrigé (modifiable) · surligné : ajouté ou changé",
                  style="Muted.TLabel").grid(row=0, column=1, sticky="w", padx=(12, 0), pady=(0, 4))
        self.before = tk.Text(cols, height=12, wrap="word", font=prompt_font(), relief="flat", bg=SOFT_BG, fg=TEXT,
                              insertbackground=TEXT, padx=10, pady=8, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=ACCENT, undo=True)
        self.before.grid(row=1, column=0, sticky="nsew")
        self.before.insert("1.0", prompt_parts.display(self.original, self.scheme))   # une ligne par catégorie
        style_prompt_labels(self.before)
        self.before.edit_reset()
        self.before.tag_configure("removed", overstrike=True, foreground=DANGER)
        self.before.bind("<KeyRelease>", lambda e: self._schedule_diff(), add="+")
        self.before.bind("<<Paste>>", lambda e: self.after_idle(self._schedule_diff), add="+")
        self.before.bind("<Control-Return>", lambda e: (self.start(), "break")[1])
        self.after_text = text_area(cols, 12)
        self.after_text.grid(row=1, column=1, sticky="nsew", padx=(12, 0))
        self.after_text.tag_configure("added", background=blend(CARD, SUCCESS, 0.30))
        self.after_text.bind("<KeyRelease>", lambda e: self._schedule_diff(), add="+")

    # ------------------------------------------------------------------ correction
    def start(self):
        if self.worker and self.worker.is_alive():
            return
        source = self.before.get("1.0", "end").strip()
        if not source:
            self._status("Le prompt à corriger (à gauche) est vide.", warning=True)
            return
        self.original = prompt_parts.labeled(source, self.scheme)   # texte de gauche (étiquettes pour Ollama)
        if self.app.is_busy():   # une génération a commencé entre-temps
            return
        ia = self.app.prompt_ia
        free = bool(ia.free_chroma_var.get())
        freed = release_gpu_models() if free else []
        data = ia._data()   # consignes relues : un fichier modifié s'applique tout de suite
        wan = self.target != "chroma"
        key = "wan_correction_negative" if wan else "correction_negative"
        no_negative = self.cfg is not None and abs(self.cfg - 1.0) < 1e-6   # même test que la génération
        want_negative = bool(data.get(key, True)) and not self.original_negative and not no_negative
        if self.target == "sequence":   # Wan AIO, CFG 1 : jamais de négatif
            want_negative, no_negative = False, True
        # ② et ④ : le négatif propre à l'image est réécrit à chaque correction, en tenant compte de celui en
        # place et du négatif générique de l'onglet (qu'il ne doit pas répéter)
        specific = None
        if not wan and not no_negative and data.get("specific_negative_enabled", True) \
                and hasattr(self.tab, "generic_negative"):
            specific = dict(current=self.original_negative, generic=self.tab.generic_negative(),
                            max_terms=data.get("specific_negative_max", prompt_ia.SPECIFIC_NEGATIVE_MAX))
        self.specific_mode = specific is not None
        think = bool(ia.think_var.get())
        # image de départ : seulement si le modèle lit les images (sinon Job réessaie sans, au besoin)
        vision = getattr(ia, "ollama_vision", None)
        image = self.image if wan and vision is not False else None
        self.job = prompt_ia.Job(ia.model_var.get(), self.original, image_path=image,
                                 keep_loaded=ia.keep_loaded_var.get(),
                                 data=data if "wan_correction_system" in data else None, think=think, correct=True,
                                 want_negative=want_negative, target=self.target, seconds=self.seconds,
                                 free_others=free, no_negative=no_negative, specific_negative=specific,
                                 sequence=self.sequence)
        name = self.FILES[self.target]
        used = name in data.get("used", [])
        if self.specific_mode and "negatif_specifique.json" in data.get("used", []):
            name_used = "negatif_specifique.json"
        else:
            name_used = None
        warning = next((w for w in data.get("warnings", []) if w.startswith(name)), "")
        details = ""
        if wan:
            details = (" · Image de départ : " + ("envoyée" if image else "non lue (modèle sans vision)" if self.image
                                                   else "aucune")
                       + (f" · Clip : {self.seconds:.1f} s".replace(".", ",") if self.seconds else ""))
        meaning = ("rien n'est ajouté ni retiré à l'action" if wan
                   else "rien n'est ajouté ni retiré à la scène")
        if no_negative:
            details += " · CFG 1 : sans négatif, négations réécrites en positif"
        elif self.specific_mode:
            spec_warn = next((w for w in data.get("warnings", []) if w.startswith("negatif_specifique.json")), "")
            details += (" · Négatif de l'image : " + (spec_warn or name_used or "consigne par défaut")
                        + (", sans répéter le négatif générique" if specific["generic"] else ""))
        vram = (" · VRAM libérée avant : " + (", ".join(freed) if freed else "rien à libérer côté Emaki")) if free \
            else " · VRAM non libérée (case décochée dans l'onglet ✍)"
        self._info_text = (f"Modèle : {self.job.model} · Réflexion : {'oui' if think else 'non'} "
                           "(réglages de l'onglet ✍ Prompt IA) · Consigne : "
                           + (warning or (name if used else "par défaut")) + details + vram
                           + f". Le sens est gardé : {meaning}.")
        self.info.configure(text=self._info_text, foreground=WARNING if warning else MUTED)
        job, events = self.job, self.events

        def run():
            try:
                text = job.run(on_text=lambda chunk: events.put(("chunk", chunk)),
                               log=lambda msg: events.put(("log", msg)),
                               on_thinking=lambda chunk: events.put(("think", chunk)))
                events.put(("done", (text, job.stats)))
            except prompt_ia.Cancelled:
                events.put(("cancelled", None))
            except prompt_ia.PromptIAError as e:
                events.put(("error", str(e)))
            except Exception as e:   # erreur imprévue : affichée, jamais fatale
                events.put(("error", f"Erreur inattendue : {e}\n\n{traceback.format_exc(limit=3)}"))

        self.answer, self.result = "", None
        self._set_text(self.after_text, "")
        self._set_text(self.thinking, "", readonly=True)
        self.negative_box.pack_forget()
        self.notes.configure(text="")
        if think:
            self.think_box.pack(side="bottom", fill="x", before=self.notes)
        else:
            self.think_box.pack_forget()
        self._set_diff([], [])
        self.replace_btn.configure(state="disabled")
        self.again_btn.configure(state="disabled")
        self.cancel_btn.configure(text="■  Arrêter")
        self._status("Correction en cours…", sticky=True)
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "think":
                    self.thinking.configure(state="normal")
                    self.thinking.insert("end", payload)
                    self.thinking.see("end")
                    self.thinking.configure(state="disabled")
                elif kind == "chunk":   # réponse brute en direct, remplacée par le prompt lu à la fin
                    self.answer += payload
                    self.after_text.insert("end", payload)
                    self.after_text.see("end")
                elif kind == "log":
                    self._status(payload, sticky=True)
                    if payload.startswith("Autres modèles"):   # gardé dans la ligne d'infos
                        self._info_text = self._info_text.rstrip(".") + " · " + payload + "."
                        self.info.configure(text=self._info_text)
                else:
                    self.again_btn.configure(state="normal")
                    self.cancel_btn.configure(text="Annuler")
                    if getattr(self.job, "ollama_started", False):   # Ollama lancé : état de l'onglet ✍ à jour
                        self.tab.app.prompt_ia.check_ollama()
                    if kind == "done":
                        self._finish(*payload)
                    elif kind == "cancelled":
                        self._status("Arrêté.", warning=True)
                    else:
                        self._status("Échec — voir le message.", warning=True)
                        messagebox.showerror(self.TITLES[self.target], payload, parent=self)
        except queue.Empty:
            pass
        except tk.TclError:   # fenêtre fermée pendant la boucle
            return
        except Exception:   # la fenêtre ne doit jamais casser la boucle de l'interface
            traceback.print_exc()
        try:
            self._poll_job = self.after(100, self._poll)
        except tk.TclError:
            pass

    def _finish(self, text, stats):
        result = prompt_ia.parse_correction(text)
        if not result["prompt"]:
            self._status("Réponse reçue, mais sans prompt lisible : la réponse brute est à droite (modifiable).",
                         warning=True)
            self.replace_btn.configure(state="normal")
            return
        self.result = result
        self._set_text(self.after_text, prompt_parts.display(result["prompt"], self.scheme))
        self._refresh_diff()
        if result["negative"] and self.job.want_negative:
            negative = result["negative"]
            if self.specific_mode and hasattr(self.tab, "specific_negative"):
                negative = self.tab.specific_negative(negative) or negative   # sans les termes du générique
            self._set_text(self.negative, negative)
            if self.specific_mode:
                self.negative_title.configure(
                    text="Négatif de cette image proposé" + (f" · actuel : {self.original_negative}"
                                                             if self.original_negative else " (le vôtre est vide)"))
                self.negative_check.configure(text="Remplacer aussi le « Prompt négatif de cette image » "
                                                   "(le négatif générique ne change pas)")
            self.negative_box.pack(side="bottom", fill="x", before=self.notes)
        notes = result["notes"]
        warnings = [n for n in notes if n.startswith("⚠")]   # le prompt contredit l'image de départ
        self.notes.configure(text=("Changements : " + " · ".join(notes)) if notes else "",
                             foreground=WARNING if warnings else TEXT)
        self.replace_btn.configure(state="normal")
        same = prompt_parts.same(result["prompt"], self.original, self.scheme)
        speed = stats.get("speed")
        model = "Chroma" if self.target == "chroma" else "Wan"
        note = ((f"Rien à corriger : le prompt est déjà bon pour {model}" if same else "Prompt corrigé")
                + f" en {stats.get('seconds', 0):.0f} s" + (f" · {speed:.1f} tokens/s" if speed else ""))
        if stats.get("reason") == "length":
            note += " · réponse coupée (limite de longueur) : relisez la fin"
        self._status(note, warning=stats.get("reason") == "length")

    # ------------------------------------------------------------------ différences
    def _schedule_diff(self):
        if self._diff_job:
            self.after_cancel(self._diff_job)
        self._diff_job = self.after(300, self._refresh_diff)

    def _refresh_diff(self):
        self._diff_job = None
        if self.worker and self.worker.is_alive():
            return
        before, after = self.before.get("1.0", "end-1c"), self.after_text.get("1.0", "end-1c")
        removed, added = prompt_ia.word_diff(before, after)
        self._set_diff(without_label_ranges(before, removed), without_label_ranges(after, added))

    def _set_diff(self, removed, added):
        self.before.tag_remove("removed", "1.0", "end")
        for start, end in removed:
            self.before.tag_add("removed", f"1.0 + {start} chars", f"1.0 + {end} chars")
        self.after_text.tag_remove("added", "1.0", "end")
        for start, end in added:
            self.after_text.tag_add("added", f"1.0 + {start} chars", f"1.0 + {end} chars")
        style_prompt_labels(self.before)
        style_prompt_labels(self.after_text)

    # ------------------------------------------------------------------ fin
    def _replace(self):
        prompt = prompt_parts.labeled(self.after_text.get("1.0", "end"), self.scheme)
        if not prompt:
            return
        tab = self.tab
        current = prompt_parts.canonical(tab.prompt.get("1.0", "end"), self.scheme)
        if current != self.opened and not messagebox.askyesno(
                self.TITLES[self.target], "Le prompt a été modifié dans l'onglet depuis l'ouverture de cette "
                                        "fenêtre.\n\nLe remplacer quand même par la correction ?", parent=self):
            return
        set_prompt_widget(tab.prompt, prompt)   # rangé dans les cases de l'onglet
        targets = []
        negative = " ".join(self.negative.get("1.0", "end").split())
        if hasattr(tab, "specific_negative"):   # termes du négatif générique : déjà ajoutés à la génération
            negative = tab.specific_negative(negative)
        if self.negative_box.winfo_ismapped() and self.negative_var.get() and negative \
                and (self.specific_mode or not tab.negative.get("1.0", "end").strip()):
            targets.append((tab.negative, negative))
        for widget, text in targets:   # un seul pas d'annulation : un Ctrl+Z dans le champ rend l'ancien texte
            widget.edit_separator()
            widget.configure(autoseparators=False)
            try:
                widget.delete("1.0", "end")
                widget.insert("1.0", text)
            finally:
                widget.configure(autoseparators=True)
            widget.edit_separator()
            widget.see("1.0")
        callback = getattr(tab, "on_prompt_replaced", None)   # ⑦ : le plan garde le nouveau prompt
        if callable(callback):
            callback()
        if self.app.prompt_ia.keep_loaded_var.get():   # modèle gardé chargé : déchargé avant que Chroma reprenne
            threading.Thread(target=prompt_ia.unload, args=(self.job.model,), daemon=True).start()
        self.replaced = True
        self._close()

    def _close(self, force=False):
        """Bouton « ■ Arrêter » pendant la correction : arrête seulement (la fenêtre reste) ; « Annuler », ✕ ou
        Échap : arrête si besoin et ferme. L'arrêt est immédiat, même pendant le chargement du modèle."""
        if self.worker and self.worker.is_alive() and self.job:
            self.job.cancel()   # coupe la connexion : Ollama abandonne la demande
            if not force and self.cancel_btn.cget("text").startswith("■"):
                self.cancel_btn.configure(text="Annuler")
                self._status("Arrêt demandé…", warning=True)
                return
        try:
            self.after_cancel(self._poll_job)
        except (tk.TclError, ValueError):
            pass
        if getattr(self.app, "correction_dialog", None) is self:
            self.app.correction_dialog = None
        self.destroy()

    # ------------------------------------------------------------------ divers
    @staticmethod
    def _set_text(widget, text, readonly=False):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        if readonly:
            widget.configure(state="disabled")
        else:
            widget.edit_reset()

    def _status(self, message, warning=False, sticky=False):
        self.status.configure(text=message, foreground=WARNING if warning else (MUTED if sticky else SUCCESS))


class App(CorrectionMixin, tk.Tk):
    CORRECT_TARGET = "i2v"   # onglet ⑤ Image → Vidéo (porté par l'application)

    def __init__(self):
        super().__init__()
        self.title(f"Emaki 絵巻 {version.label()} — Texte → Image → Vidéo, 100 % local")
        self.minsize(1200, 760)
        try:
            self.state("zoomed")  # plein écran fenêtré (Windows)
        except tk.TclError:
            self.attributes("-fullscreen", True)
        self.bind("<F11>", lambda e: self.attributes("-fullscreen", not self.attributes("-fullscreen")))
        self.bind("<Escape>", lambda e: self.attributes("-fullscreen", False))
        set_palette(read_saved_theme(CONFIG_FILE))  # sombre par défaut
        setup_style(self)

        self.events = queue.Queue()
        self.worker = None
        self.cancel_event = threading.Event()
        self.image_path = None
        self.image_size = None
        self.last_video = None
        self.models_root_var = tk.StringVar()

        self._build()
        # Préférences : pages décrites une fois, valeurs par défaut relevées avant de relire les réglages.
        self._theme_pref = tk.StringVar(value="Sombre" if DEFAULT_THEME == "dark" else "Clair")
        self._font_pref = tk.IntVar(value=int(prompt_font().cget("size")))
        self._prefs = self._pref_pages()
        self._pref_defaults = preferences_window.collect_defaults(self._prefs)
        self._add_gears()
        self.bind_all("<Control-comma>", lambda e: self.open_preferences())
        install_preview_keys(self)   # flèches ← → et Suppr sur l'aperçu de l'onglet affiché
        self._restore_state()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        add_combo_tooltips(self)  # valeur complète au survol des listes déroulantes
        self._poll_job = self.after(100, self._poll_events)

    # ------------------------------------------------------------------ UI
    def _build(self):
        # En-tête
        header = ttk.Frame(self, style="Header.TFrame", padding=(24, 14, 24, 4))
        header.pack(fill="x")
        ttk.Label(header, text="Emaki  絵巻", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="   Texte → Image → Vidéo · Chroma & Wan 2.2 · 100 % local", style="Subtitle.TLabel").pack(
            side="left", pady=(6, 0))
        prefs_btn = ttk.Button(header, text="⚙  Préférences", command=lambda: self.open_preferences("general"))
        prefs_btn.pack(side="right")
        Tooltip(prefs_btn, lambda: "Réglages qu'on change rarement : thème, modèle Ollama, chemins des modèles, "
                                   "options de vitesse… Une page par onglet (Ctrl+, : celle de l'onglet affiché).")
        clear_all = ttk.Button(header, text="✕ Vider les onglets…", command=self._clear_tabs_dialog)
        clear_all.pack(side="right", padx=(0, 10))
        Tooltip(clear_all, lambda: "Vider d'un coup les images et vidéos d'entrée et/ou de sortie des onglets ② à "
                                   "⑥. Aucun fichier n'est supprimé du disque.")

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self._scroll_canvases = []
        self.bind_all("<MouseWheel>", self._on_wheel)

        # Onglet 1 : constructeur de prompt ; le prompt obtenu est envoyé vers l'onglet 2.
        self.builder_tab = BuilderTab(self.notebook, self)
        self.notebook.add(self.builder_tab, text="①  Constructeur de prompt")

        # Onglet Prompt IA : un modèle local d'Ollama écrit le prompt (demande, photo de référence, styles).
        # Sans Ollama ou sans le modèle, l'onglet s'affiche quand même et explique quoi faire.
        self.prompt_ia = PromptIATab(self.notebook, self)
        self.notebook.add(self.prompt_ia, text="✍  Prompt IA")

        # Onglet 2 : texte -> image (Chroma) ; l'image obtenue peut ensuite être animée dans l'onglet 3.
        self.t2i = T2ITab(self.notebook, self)
        self.notebook.add(self.t2i, text="②  Texte → Image")

        # Onglet 4 : image -> image (Chroma) ; transforme un dessin en photo, mêmes modèles que l'onglet 2.
        self.i2i = I2ITab(self.notebook, self)
        self.notebook.add(self.i2i, text="④  Image → Image")

        # Onglet 5 : image -> vidéo (Wan)
        main = ttk.Frame(self.notebook, padding=20)
        self.notebook.add(main, text="⑤  Image → Vidéo")
        self.i2v_tab = main
        self.paned, left, self.generate_btn, canvas, right = split_panes(main, "Générer la vidéo", self._generate)
        self.paned.pack(fill="both", expand=True)
        self._scroll_canvases.append(canvas)
        self._build_sidebar(left)
        self._build_preview(right)

        # Onglet 6 : son -> vidéo (Wan 2.2 S2V) : le personnage d'une image chante ou parle sur un son.
        self.s2v = S2VTab(self.notebook, self)
        self.notebook.add(self.s2v, text="⑥  Son → Vidéo")

        # Onglet 7 : séquence de clips image -> vidéo enchaînés (chaque plan part de la fin du précédent).
        self.sequence_tab = SequenceTab(self.notebook, self)
        self.notebook.add(self.sequence_tab, text="⑦  Séquence")

        # Onglet 3 : remplacement de visage (InsightFace + GFPGAN), résultat envoyé vers la vidéo ou l'onglet 4.
        self.faceswap = FaceSwapTab(self.notebook, self)
        self.notebook.insert(self.notebook.index(self.t2i) + 1, self.faceswap,
                             text="③  Face swap")  # juste après Texte → Image

    def _build_sidebar(self, left):
        gap = dict(fill="x", pady=(0, 14))

        # Image
        outer, body = card(left, "Image de départ")
        outer.pack(**gap)
        clear_button(outer, self.clear_i2v_input, "Retirer l'image de départ (le fichier reste sur le disque).")
        self.image_label = ttk.Label(body, style="Drop.TLabel", text="Cliquez pour choisir une image\n\nPNG, JPG, WEBP",
                                     cursor="hand2")
        self.image_label.pack(fill="x", ipady=50)
        self.image_label.bind("<Button-1>", lambda e: self._browse_image())
        self.image_info = ttk.Label(body, text="", style="Muted.TLabel")
        self.image_info.pack(fill="x", pady=(8, 0))
        ttk.Button(body, text="↳  Utiliser la dernière image générée (Texte → Image)",
                   command=self._use_last_t2i_image).pack(fill="x", pady=(8, 0))

        # Prompt
        outer, body = card(left, "Prompt")
        prompt_font_buttons(outer.winfo_children()[0])
        outer.pack(**gap)
        library = PromptLibraryBar(body, "i2v")
        library.pack(fill="x", pady=(0, 10))
        ttk.Label(body, text="Décrivez le mouvement, l'action, la caméra…", style="Muted.TLabel").pack(anchor="w",
                                                                                                     pady=(0, 6))
        self.prompt_parts = PromptPartsEditor(body, "wan", split=self.split_prompt, name="i2v", text_height=7)
        self.prompt_parts.pack(fill="x")
        self.prompt = self.prompt_parts.text   # aperçu : texte envoyé à Wan (cases mises bout à bout)
        self.token_counter = TokenCounter(self.prompt, body,
                                          lambda: Path(self.base_dir.get().strip() or BASE_DIR) / "tokenizer")
        self._build_correct_button(body)
        ttk.Button(body, text="⇩  Reprendre le prompt de ② Texte → Image",
                   command=self._copy_t2i_prompt).pack(fill="x", pady=(8, 0))

        # Action du personnage : scénario prêt à l'emploi (texte anglais) ajouté au prompt
        action = ttk.Frame(body, style="Inner.TFrame")
        action.pack(fill="x", pady=(12, 0))
        action.columnconfigure(0, weight=1)
        ttk.Label(action, text="Action du personnage", style="Muted.TLabel").grid(row=0, column=0, columnspan=3,
                                                                              sticky="w", pady=(0, 3))
        self.action_var = tk.StringVar(value=next(iter(ACTION_PRESETS)))
        self.subject_var = tk.StringVar(value="Le personnage")
        action_combo = ttk.Combobox(action, textvariable=self.action_var, values=list(ACTION_PRESETS),
                                    state="readonly")
        action_combo.grid(row=1, column=0, sticky="ew")
        action_combo.tooltip_detail = lambda: "Texte ajouté : " + action_phrase(self.action_var.get(),
                                                                                  self.subject_var.get())[0]
        ttk.Combobox(action, textvariable=self.subject_var, values=list(SUBJECTS), state="readonly",
                     width=12).grid(row=1, column=1, padx=6)
        ttk.Button(action, text="＋ Ajouter", command=self._add_action).grid(row=1, column=2)
        edit = ttk.Button(action, text="✎", width=3, command=self._edit_actions)
        edit.grid(row=1, column=3, padx=(6, 0))
        Tooltip(edit, lambda: "Modifier les actions : texte, durée conseillée ; en créer ou en supprimer.")
        self.action_combo = action_combo

        # Mouvement de caméra : phrase ajoutée à la fin du prompt
        camera = ttk.Frame(body, style="Inner.TFrame")
        camera.pack(fill="x", pady=(12, 0))
        camera.columnconfigure(0, weight=1)
        ttk.Label(camera, text="Mouvement de caméra", style="Muted.TLabel").grid(row=0, column=0, columnspan=3,
                                                                             sticky="w", pady=(0, 3))
        self.camera_var = tk.StringVar(value="Zoom avant (travelling avant)")
        self.camera_speed_var = tk.StringVar(value="Lente")
        camera_combo = ttk.Combobox(camera, textvariable=self.camera_var, values=list(CAMERA_MOVES),
                                    state="readonly")
        camera_combo.grid(row=1, column=0, sticky="ew")
        camera_combo.tooltip_detail = lambda: "Texte ajouté : " + camera_phrase(self.camera_var.get(),
                                                                                 self.camera_speed_var.get())
        ttk.Combobox(camera, textvariable=self.camera_speed_var, values=list(CAMERA_SPEEDS), state="readonly",
                     width=8).grid(row=1, column=1, padx=6)
        ttk.Button(camera, text="＋ Ajouter", command=self._add_camera_move).grid(row=1, column=2)

        ttk.Label(body, text="Prompt négatif · utilisé seulement si CFG > 1", style="Muted.TLabel").pack(
            anchor="w", pady=(12, 6))
        self.negative = text_area(body, 2)
        self.negative.pack(fill="x")
        library.attach(self.prompt, self.negative)

        # Paramètres
        outer, body = card(left, "Paramètres", badge="4 steps · CFG 1")
        outer.pack(**gap)
        self.resolution = tk.StringVar(value="480p (832×480)")
        self.width_var, self.height_var = tk.IntVar(value=832), tk.IntVar(value=480)
        self.frames_var, self.fps_var = tk.IntVar(value=81), tk.IntVar(value=16)
        self.steps_var, self.cfg_var = tk.IntVar(value=4), tk.DoubleVar(value=1.0)
        self.shift_var, self.sampler_var = tk.DoubleVar(value=8.0), tk.StringVar(value="euler_ancestral")
        self.scheduler_var = tk.StringVar(value="beta")
        self.vace_strength_var = tk.DoubleVar(value=1.0)
        self.quality_var = tk.StringVar(value=VIDEO_QUALITY["balanced"][0])
        self.sage_var = tk.BooleanVar(value=True)
        self.seed_var, self.random_seed = tk.StringVar(value=""), tk.BooleanVar(value=True)

        body.columnconfigure(1, weight=1)
        body.columnconfigure(3, weight=1)

        def field(r, c, label, widget, span=2):
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=r, column=c, sticky="w", pady=(0, 3),
                                                                   padx=(0 if c == 0 else 12, 0))
            widget.grid(row=r + 1, column=c, columnspan=span, sticky="ew", pady=(0, 10),
                        padx=(0 if c == 0 else 12, 0))

        res = ttk.Combobox(body, textvariable=self.resolution, values=list(RESOLUTIONS), state="readonly")
        res.bind("<<ComboboxSelected>>", lambda e: self._update_size())
        field(0, 0, "Résolution (au format de l'image)", res)
        body.grid_slaves(row=1, column=0)[0].grid_configure(columnspan=4)
        field(2, 0, "Largeur", ttk.Spinbox(body, from_=256, to=1920, increment=16, textvariable=self.width_var))
        field(2, 2, "Hauteur", ttk.Spinbox(body, from_=256, to=1920, increment=16, textvariable=self.height_var))
        field(4, 0, "Frames (4k+1, 81 ≈ 5 s)",
              ttk.Spinbox(body, from_=5, to=161, increment=4, textvariable=self.frames_var))
        field(4, 2, "FPS", ttk.Spinbox(body, from_=8, to=30, textvariable=self.fps_var))
        field(6, 0, "Steps", ttk.Spinbox(body, from_=1, to=30, textvariable=self.steps_var))
        field(6, 2, "CFG", ttk.Spinbox(body, from_=1.0, to=10.0, increment=0.5, textvariable=self.cfg_var))
        field(8, 0, "Sampler", sampler_combo(body, self.sampler_var))
        field(8, 2, "Scheduler", scheduler_combo(body, self.scheduler_var))
        field(10, 0, "Shift", ttk.Spinbox(body, from_=1.0, to=20.0, increment=0.5, textvariable=self.shift_var))
        field(10, 2, "Force VACE (MEGA)",
              ttk.Spinbox(body, from_=0.0, to=2.0, increment=0.05, textvariable=self.vace_strength_var))
        hidden = hidden_holder(self)   # réglages de la fenêtre des préférences
        ttk.Combobox(hidden, textvariable=self.quality_var, state="readonly",
                     values=[label for label, _, _ in VIDEO_QUALITY.values()])
        ttk.Label(body, text="Seed", style="Muted.TLabel").grid(row=14, column=0, sticky="w", pady=(0, 3))
        seed = ttk.Frame(body, style="Inner.TFrame")
        seed.grid(row=15, column=0, columnspan=4, sticky="ew")
        self.seed_entry = ttk.Entry(seed, textvariable=self.seed_var, state="disabled")
        self.seed_entry.pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(seed, text="Aléatoire", variable=self.random_seed, command=self._toggle_seed).pack(
            side="left", padx=(12, 0))
        sage_ok = sage_available()
        self.sage_check = ttk.Checkbutton(hidden, variable=self.sage_var, state="normal" if sage_ok else "disabled",
                                          text="SageAttention : attention ≈ 3,5× plus rapide" if sage_ok
                                          else "SageAttention : paquet non installé")
        self.fp8_var = tk.BooleanVar(value=True)
        fp8 = self.fp8_check = ttk.Checkbutton(hidden, variable=self.fp8_var,
                                               text="Calcul FP8 natif (RTX 40 et +) : steps plus rapides")
        Tooltip(fp8, lambda: "Les grosses couches des blocs Wan calculent directement en FP8 sur les tensor cores "
                             "(environ deux fois plus de débit) au lieu de convertir les poids en BF16 : steps "
                             "nettement plus courts, écart de calcul de l'ordre de 1 à 3 % par couche. Essai "
                             "automatique au début de chaque génération : sur une carte qui ne le permet pas (RTX "
                             "30 et avant), ou en cas d'écart trop grand, retour au BF16 (indiqué dans le journal). "
                             "Pour comparer : même seed, case cochée puis décochée. Mesure sur votre carte : "
                             "python wan_aio.py --bench-fp8")

        # Modèles (chemins : fenêtre des préférences)
        outer, body = card(left, "Modèles")
        outer.pack(**gap)
        self.checkpoint = tk.StringVar()
        self.base_dir = tk.StringVar(value=str(BASE_DIR))
        self.output_dir = tk.StringVar(value=str(OUTPUTS_DIR))
        prefs_summary(body, self, "i2v", lambda: f"Checkpoint : {short_path(self.checkpoint.get())}",
                      (self.checkpoint,), button="⚙ Chemins…")
        self.models_status = ttk.Label(body, text="", style="Muted.TLabel", wraplength=SIDEBAR_WIDTH - 60,
                                       justify="left")
        self.models_status.pack(anchor="w")
        body.bind("<Configure>", lambda e: self.models_status.configure(wraplength=max(e.width - 10, 150)), add="+")
        self.download_bar = DownloadButton(body, self, "⑤ Image → Vidéo", self._download_needs, self._check_models)
        for var in (self.checkpoint, self.base_dir):
            var.trace_add("write", lambda *a: self._check_models())


    def _build_preview(self, right):
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        outer, body = card(right)
        outer.grid(row=0, column=0, sticky="nsew")
        head = ttk.Frame(body, style="Inner.TFrame")
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text="Prévisualisation", style="CardTitle.TLabel").pack(side="left")
        ttk.Button(head, text="Dossier des vidéos", command=self._open_outputs).pack(side="right")
        ttk.Button(head, text="Ouvrir une vidéo…", command=self._open_video).pack(side="right", padx=8)
        self.video_name = ttk.Label(head, text="", style="Muted.TLabel")
        self.video_name.pack(side="right", padx=8)
        self.player = VideoPlayer(body)
        self.player.pack(fill="both", expand=True)
        preview_clear_button(self.player.screen.master, self.clear_i2v_output, "la vidéo")
        preview_trash_button(self.player.screen.master, self.delete_i2v_output, "la vidéo")
        self.history = PreviewHistory(self.player.screen.master, self, self._history_files,
                                      lambda: self.last_video, self._history_show, "la vidéo",
                                      trash=self.delete_i2v_output)

        outer, body = card(right)
        outer.grid(row=1, column=0, sticky="ew", pady=(20, 0))
        self.panel = ProgressPanel(body)
        self.panel.pack(fill="x")

    def _on_wheel(self, event):
        # Molette : fait défiler la colonne de gauche survolée, sauf au-dessus des zones de texte.
        if isinstance(event.widget, tk.Text):
            return
        x, y = self.winfo_pointerxy()
        try:
            widget = self.winfo_containing(x, y)
        except KeyError:  # liste déroulante ouverte (fenêtre interne de Tk, sans objet Python) : rien à faire
            return
        while widget is not None and widget not in self._scroll_canvases:
            widget = widget.master
        if widget is not None:
            widget.yview_scroll(int(-event.delta / 120), "units")

    def gpu_busy(self):
        """Vrai si une génération (ou un appel à Ollama) occupe le GPU ; sans message."""
        tabs = [getattr(self, name, None) for name in ("t2i", "i2i", "faceswap", "s2v", "prompt_ia", "sequence_tab")]
        dialogs = [getattr(self, name, None) for name in ("correction_dialog", "improve_dialog", "sequence_dialog",
                                                           "storyboard_window")]
        workers = [getattr(self, "worker", None)] + [getattr(t, "worker", None) for t in tabs if t is not None]
        workers += [getattr(d, "worker", None) for d in dialogs if d is not None]
        return any(w is not None and w.is_alive() for w in workers)

    def is_busy(self):
        """Une seule génération à la fois (le GPU est partagé entre les onglets)."""
        busy = self.gpu_busy()
        if busy:
            messagebox.showinfo("Génération en cours", "Une génération est déjà en cours, attendez qu'elle se termine.")
        return busy

    # ------------------------------------------------------------------ préférences
    PREF_TABS = (("builder_tab", "builder"), ("prompt_ia", "prompt_ia"), ("t2i", "t2i"), ("faceswap", "faceswap"),
                 ("i2i", "i2i"), ("i2v_tab", "i2v"), ("s2v", "s2v"), ("sequence_tab", "sequence"))

    def _add_gears(self):
        """Roue dentée en bas de la colonne de chaque onglet, à gauche du bouton principal."""
        for attr, key in self.PREF_TABS:
            tab = getattr(self, attr)
            paned = self.paned if attr == "i2v_tab" else tab.paned
            sidebar = self.nametowidget(paned.panes()[0])
            gear = ttk.Button(sidebar.bottom, text="⚙", width=3, command=lambda k=key: self.open_preferences(k))
            gear.grid(row=0, column=0, sticky="ns", padx=(0, 8))
            Tooltip(gear, lambda: "Préférences de cet onglet (Ctrl+,)")

    def _current_pref_page(self):
        selected = self.notebook.select()
        for attr, key in self.PREF_TABS:
            if str(getattr(self, attr)) == selected:
                return key
        return "general"

    def _pref_pages(self):
        """Pages de la fenêtre des préférences : réglages rarement changés, liés aux variables des onglets."""
        t2i, i2i, fs, s2v, ia, b = self.t2i, self.i2i, self.faceswap, self.s2v, self.prompt_ia, self.builder_tab
        st = [("safetensors", "*.safetensors")]
        chroma = [("Chroma", "*.gguf *.safetensors"), ("Tous", "*.*")]

        def check(label, var, source=None, tip=None):
            return dict(kind="check", label=label, var=var, source=source, tip=tip)

        def file(label, var, filetypes=st, tip=None):
            return dict(kind="file", label=label, var=var, filetypes=filetypes, tip=tip)

        def folder(label, var, tip=None):
            return dict(kind="dir", label=label, var=var, tip=tip)

        def image_options(tab):
            w = tab.pref_widgets
            return [
                dict(title="Vitesse", items=[check(w["sage"].cget("text"), tab.sage_var, w["sage"]),
                                             check(w["fp8"].cget("text"), tab.fp8_var, w["fp8"])]),
                dict(title="Génération", items=[
                    dict(kind="combo", label="Aperçu à chaque step", var=tab.preview_var, values=PREVIEW_MODES,
                         source=w["preview"]),
                    check(w["analyze"].cget("text"), tab.analyze_var, w["analyze"]),
                    check(w["influence"].cget("text"), tab.influence_var, w["influence"]),
                    check(w["private"].cget("text"), tab.private_var, w["private"])]),
                dict(title="Négatif générique", items=[
                    dict(kind="text", label="Liste par défaut (bouton ↺ sous le négatif générique)",
                         var=tab.generic_default_var, height=4,
                         tip="Le bouton ↺ de l'onglet remet le négatif générique à cette liste. Le négatif générique "
                             "en cours, lui, se modifie dans l'onglet.")]),
            ]

        quality = [label for label, _, _ in VIDEO_QUALITY.values()]
        return [
            dict(key="general", title="Général",
                 on_open=lambda: (self._theme_pref.set("Sombre" if THEME == "dark" else "Clair"),
                                  self._font_pref.set(int(prompt_font().cget("size")))),
                 sections=[
                     dict(title="Apparence", items=[
                         dict(kind="combo", label="Thème", var=self._theme_pref, values=["Sombre", "Clair"]),
                         dict(kind="spin", label="Taille du texte des prompts", var=self._font_pref,
                              **{"from": PROMPT_FONT_MIN, "to": PROMPT_FONT_MAX, "inc": 1},
                              tip="Aussi : boutons A− / A+ des zones de prompt, ou Ctrl + molette.")]),
                     dict(title="Ollama : Prompt IA, ✨ Corriger, 🔁 Améliorer", items=[
                         dict(kind="combo", label="Modèle", var=ia.model_var, readonly=False,
                              values=lambda: list(ia.model_combo.cget("values")) or list(prompt_ia.SUGGESTED_MODELS),
                              tip="Modèle Ollama (avec vision pour les photos de référence et « Améliorer »). "
                                  "Liste : modèles conseillés et modèles installés."),
                         check(ia.free_check.cget("text"), ia.free_chroma_var, ia.free_check),
                         check(ia.keep_check.cget("text"), ia.keep_loaded_var, ia.keep_check)]),
                     dict(title="Données", items=[
                         dict(kind="info", label="Dossier des données d'Emaki (réglages, consignes, prompts)",
                              text=lambda: str(CONFIG_FILE.parent),
                              buttons=[("📁 Ouvrir le dossier", lambda: open_folder(CONFIG_FILE.parent))])]),
                 ]),
            dict(key="builder", title="①  Constructeur de prompt", sections=[
                dict(title="Listes d'options", note="Listes des menus du constructeur (styles, physiques, tenues…).",
                     items=[dict(kind="action", label="", buttons=[
                         ("Exporter…", b._export), ("Importer…", b._import),
                         ("Modifier le JSON", b._edit_json), ("Listes d'origine", b._reset_options)])]),
            ]),
            dict(key="prompt_ia", title="✍  Prompt IA",
                 note="Modèle Ollama et mémoire vidéo : page Général (communs à Corriger et Améliorer).",
                 sections=[dict(title="Envoi vers ②", items=[
                     check(ia.recommended_check.cget("text"), ia.recommended_var, ia.recommended_check)]),
                     dict(title="Consignes d'Ollama personnalisées", items=[
                         dict(kind="info", label="Mises à jour des consignes (fusion façon WinMerge, avec sauvegarde)",
                              text=self._consignes_status,
                              buttons=[("🔀 Mettre à jour mes consignes…", self.open_consignes_merge),
                                       ("📁 Ouvrir le dossier des consignes",
                                        lambda: open_folder(prompt_ia.DATA_DIR))])])]),
            dict(key="t2i", title="②  Texte → Image", sections=[
                dict(title="Modèles", items=[
                    file("Transformer Chroma (.gguf ou .safetensors)", t2i.transformer, chroma),
                    file("Encodeur de texte T5-XXL (.safetensors)", t2i.text_encoder),
                    file("VAE Flux (ae.safetensors)", t2i.vae),
                    folder("Configs + tokenizer Chroma (dossier)", t2i.base_dir),
                    folder("Dossier de sortie des images", t2i.output_dir)]),
            ] + image_options(t2i)),
            dict(key="faceswap", title="③  Face swap", sections=[
                dict(title="Modèles (dossier face_swap)", items=[
                    folder("Détection + empreinte InsightFace (dossier buffalo_l)", fs.detector_dir),
                    file("Remplacement (inswapper_128.onnx)", fs.swapper_path, [("ONNX", "*.onnx")]),
                    file("Restauration (GFPGANv1.4.pth)", fs.gfpgan_path, [("PyTorch", "*.pth")])]),
            ]),
            dict(key="i2i", title="④  Image → Image",
                 note="Encodeur de texte, VAE et dossier de sortie : ceux de ② Texte → Image.", sections=[
                     dict(title="Modèle", items=[
                         check("Même transformer que « ② Texte → Image »", i2i.same_model),
                         file("Transformer propre à ④ (Chroma .gguf / .safetensors, ou checkpoint SDXL)",
                              i2i.transformer, chroma, tip="Utilisé si « Même transformer que ② » est décoché."),
                         file("Modèle de détourage (BiRefNet, ISNet… ; vide : recherche automatique)",
                              i2i.seg_model_var, [("Modèles", "*.onnx *.pth *.safetensors"), ("Tous", "*.*")])]),
                 ] + image_options(i2i)),
            dict(key="i2v", title="⑤  Image → Vidéo", sections=[
                dict(title="Modèles", items=[
                    file("Checkpoint AIO (.safetensors)", self.checkpoint),
                    folder("Composants : configs, tokenizer, CLIP vision (dossier)", self.base_dir),
                    folder("Dossier de sortie des vidéos", self.output_dir)]),
                dict(title="Vitesse et qualité", items=[
                    check(self.sage_check.cget("text"), self.sage_var, self.sage_check),
                    check(self.fp8_check.cget("text"), self.fp8_var, self.fp8_check),
                    dict(kind="combo", label="Qualité H.264 (NVENC)", var=self.quality_var, values=quality)]),
            ]),
            dict(key="s2v", title="⑥  Son → Vidéo", sections=[
                dict(title="Modèles", items=[
                    file("Transformer S2V (wan2.2_s2v_14B_fp8_scaled.safetensors)", s2v.checkpoint),
                    file("Encodeur audio (wav2vec2_large_english_fp16.safetensors)", s2v.audio_encoder),
                    file("Encodeur de texte UMT5 : checkpoint AIO de ⑤, ou umt5_xxl_fp8…", s2v.text_encoder),
                    file("VAE Wan 2.1 : checkpoint AIO de ⑤, ou wan_2.1_vae.safetensors", s2v.vae),
                    folder("Composants : configs, tokenizer (dossier, comme ⑤)", s2v.base_dir),
                    folder("Dossier de sortie des vidéos", s2v.output_dir)]),
                dict(title="LoRA d'accélération (facultatif)", items=[
                    file("LoRA lightx2v 4 steps (.safetensors ; vide : sans LoRA)", s2v.lora_var),
                    dict(kind="spin", label="Force du LoRA", var=s2v.lora_strength,
                         **{"from": 0.0, "to": 2.0, "inc": 0.05})]),
                dict(title="Vitesse et qualité", items=[
                    check(s2v.sage_check.cget("text"), s2v.sage_var, s2v.sage_check),
                    dict(kind="combo", label="Qualité H.264", var=s2v.quality_var, values=quality)]),
            ]),
            dict(key="sequence", title="⑦  Séquence",
                 note="Modèle, steps, CFG, sampler, résolution, FPS et qualité : ceux de ⑤ Image → Vidéo. Ollama : "
                      "modèle et Réflexion de l'onglet ✍ (page Général).",
                 sections=[dict(title="Dossiers", items=[
                     folder("Dossier des séquences (un sous-dossier par séquence)", self.sequence_tab.root_var,
                            tip="Chaque nouvelle séquence y crée son dossier <nom>_<date> : sequence.json, image de "
                                "départ, clips des plans, dernières images, vidéo assemblée.")]),
                           dict(title="Mémoire", items=[
                               check("Garder Wan en mémoire entre les plans", self.sequence_tab.keep_wan_var,
                                     tip="Modèles chargés une fois au plan 1 et rangés dans la RAM entre deux plans "
                                         "(GPU libre pour Ollama) ; quelques Go de RAM pendant la génération.")])]),
        ]

    def split_prompt(self, editor, notify=None, think=False, on_thinking=None, on_text=None):
        """✂ Répartir : Ollama range le prompt d'une zone à cases dans ses catégories (fil secondaire ; le
        résultat revient à l'interface par une file d'attente). notify(texte, erreur) : message dans l'onglet au
        lieu d'une fenêtre d'erreur ; think : avec réflexion, envoyée à on_thinking (réponse à on_text)."""
        if getattr(editor, "_splitting", False):
            return
        text = editor.labeled()
        if not text.strip():
            return
        model = self.prompt_ia.model_var.get().strip() if hasattr(self, "prompt_ia") else prompt_ia.DEFAULT_MODEL
        editor._splitting = True
        editor.split_btn.configure(text="✂ Rangement…")
        events = queue.Queue()

        def done(result=None, error=None):
            editor._splitting = False
            if not editor.winfo_exists():
                return
            editor.split_btn.configure(text="✂ Répartir")
            if result:
                editor.set_text(result)
            if notify is not None:
                notify("Prompt rangé dans les cases (✂ Répartir)." if result and not error else
                       f"Rangement impossible : {error} Le prompt reste dans « Texte libre » (✂ Répartir pour "
                       "réessayer).", bool(error))
            elif error:
                messagebox.showerror("Répartir le prompt", error, parent=editor.winfo_toplevel())

        def poll():
            try:
                while True:
                    kind, payload = events.get_nowait()
                    if kind == "think" and on_thinking:
                        on_thinking(payload)
                    elif kind == "text" and on_text:
                        on_text(payload)
                    elif kind == "done":
                        done(*payload)
                        return
            except queue.Empty:
                pass
            except Exception:   # jamais fatal pour l'interface
                traceback.print_exc()
            self.after(100, poll)

        def run():
            try:
                prompt_ia.ensure_running()
                result = prompt_ia.split_into_parts(
                    text, editor.scheme, model, think=think,
                    on_thinking=(lambda c: events.put(("think", c))) if on_thinking else None,
                    on_text=(lambda c: events.put(("text", c))) if on_text else None)
                events.put(("done", (result, None)))
            except Exception as e:   # Ollama absent, modèle manquant… : jamais bloquant
                events.put(("done", (None, str(e) or e.__class__.__name__)))

        threading.Thread(target=run, daemon=True).start()
        self.after(100, poll)

    def _consignes_status(self) -> str:
        """Texte de la page ✍ des préférences : consignes personnalisées à mettre à jour ou non."""
        try:
            import fusion
            merges = fusion.pending()
        except Exception as e:   # jamais bloquant
            return f"Vérification impossible : {e}"
        personal = [n for n in prompt_ia.DATA_FILES if (prompt_ia.DATA_DIR / n).is_file()]
        if not personal:
            return "Aucune consigne personnalisée : Emaki utilise ses consignes livrées, toujours à jour."
        n = fusion.needs_update(merges)
        if not n:
            return f"{len(personal)} consigne(s) personnalisée(s), à jour."
        return (f"{n} fichier(s) personnalisé(s) avec des changements d'Emaki à voir : "
                + ", ".join(m.name if not isinstance(m, dict) else m["name"] for m in merges) + ".")

    def open_consignes_merge(self):
        """Fenêtre « Mettre à jour mes consignes » (une seule à la fois)."""
        window = getattr(self, "merge_window", None)
        if window is not None and window.winfo_exists():
            window.lift()
            window.focus_force()
            return
        parent = getattr(self, "prefs_window", None)
        parent = parent if parent is not None and parent.winfo_exists() else self
        self.merge_window = ConsignesMergeDialog(parent)

    def open_preferences(self, page=None):
        """Fenêtre des préférences, ouverte sur `page` (clé d'onglet ; défaut : l'onglet affiché)."""
        page = page or self._current_pref_page()
        window = getattr(self, "prefs_window", None)
        if window is not None and window.winfo_exists():
            window.show(page)
            window.deiconify()
            window.lift()
            window.focus_force()
            return window
        self.prefs_window = preferences_window.PreferencesWindow(
            self, self._prefs, self._pref_defaults, start=page, on_apply=self._prefs_applied,
            colors=lambda: THEMES[THEME], tooltip=Tooltip, scroll_canvases=self._scroll_canvases)
        return self.prefs_window

    def _prefs_applied(self, changed):
        """Après « Appliquer » / « OK » : ce qui ne suit pas tout seul une variable, puis sauvegarde."""
        if "general" in changed:
            theme = "dark" if self._theme_pref.get() == "Sombre" else "light"
            if theme != THEME:
                apply_theme(self, theme)
                self.builder_tab.refresh()
            try:
                size = int(self._font_pref.get())
                prompt_font().configure(size=max(PROMPT_FONT_MIN, min(PROMPT_FONT_MAX, size)))
            except (tk.TclError, ValueError):
                pass
        if "general" in changed:
            self.prompt_ia.check_ollama()
        if "i2i" in changed:
            self.i2i._sync_model()
        self._save_state()

    def _update_theme_button(self):
        if not hasattr(self, "theme_btn"):   # thème : page Général des préférences
            return
        # Le bouton indique le thème vers lequel on bascule.
        self.theme_btn.configure(text="☀  Clair" if THEME == "dark" else "☾  Sombre")

    def _toggle_theme(self):
        apply_theme(self, "light" if THEME == "dark" else "dark")
        self._update_theme_button()
        self.builder_tab.refresh()  # jauges redessinées avec les couleurs du thème

    def _copy_t2i_prompt(self):
        """Recopie le prompt de l'onglet ② (on peut ensuite l'adapter au mouvement)."""
        source = prompt_for_transfer(self.t2i.prompt)
        if not source:
            messagebox.showinfo("Reprendre le prompt", "Le prompt de l'onglet « ② Texte → Image » est vide.")
            return
        self.receive_prompt(source)

    def receive_prompt(self, source):
        """Place un prompt venant de l'onglet ② dans le prompt vidéo ; demande confirmation s'il remplace un
        prompt différent. Renvoie True si le prompt a été placé."""
        if not source:
            return False
        current = self.prompt.get("1.0", "end").strip()
        if current and not prompt_parts.same(current, source, "wan") and not messagebox.askyesno(
                "Prompt vidéo", "Remplacer le prompt vidéo actuel par le prompt de l'image ?\n"
                                "(Ctrl+Z dans la zone de texte pour annuler)", parent=self):
            return False
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", source)
        return True

    def _append_to_prompt(self, text, tag="ACTION"):
        """Ajoute une consigne de mouvement dans sa case (Action, ou Caméra), en tête de la case, une seule fois.
        Renvoie True si elle a été ajoutée."""
        return self.prompt_parts.add_to(tag, text, front=True)

    def _add_action(self):
        """Ajoute le scénario d'action choisi ; propose d'allonger la vidéo si l'action en a besoin."""
        if self.action_var.get() not in ACTION_PRESETS:  # supprimée entre-temps
            self.action_var.set(next(iter(ACTION_PRESETS)))
            return
        text, frames = action_phrase(self.action_var.get(), self.subject_var.get())
        self._append_to_prompt(text)
        if is_turn_away(self.action_var.get()):
            self._offer_front_view_fixes()
        try:
            current = int(self.frames_var.get())
        except (tk.TclError, ValueError):
            return
        if frames and current < frames and messagebox.askyesno(
                "Durée de la vidéo",
                f"Cette action enchaîne plusieurs mouvements : {current} frames (≈ {current / 16:.1f} s) risquent "
                f"d'être trop courtes.\nPasser à {frames} frames (≈ {frames / 16:.1f} s) ?"):
            self.frames_var.set(frames)

    def _edit_actions(self):
        """Éditeur des actions du personnage : modifier une action livrée (« Rétablir l'original » la remet),
        en créer, supprimer les siennes. Enregistré dans prompts/actions.json."""
        win, body = modal(self, "Actions du personnage")
        body.columnconfigure(0, weight=1)

        def title(text):
            ttk.Label(body, text=text, style="Muted.TLabel").pack(anchor="w", pady=(0, 3))

        pick_var, name_var, frames_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        title("Action")
        line = ttk.Frame(body, style="Inner.TFrame")
        line.pack(fill="x", pady=(0, 10))
        pick = ttk.Combobox(line, textvariable=pick_var, values=list(ACTION_PRESETS), state="readonly", width=56)
        pick.pack(side="left", fill="x", expand=True)
        state_label = ttk.Label(line, text="", style="Muted.TLabel", width=18)
        state_label.pack(side="left", padx=(10, 0))
        title("Nom (un nouveau nom crée une nouvelle action)")
        ttk.Entry(body, textvariable=name_var, width=70).pack(fill="x", pady=(0, 10))
        title("Texte anglais ajouté au prompt — {S} : sujet en début de phrase (The man), {s} : en milieu de phrase "
              "(the man), {P} : possessif (his)")
        text = text_area(body, 6)
        text.configure(width=80)
        text.pack(fill="both", expand=True, pady=(0, 10))
        numbers = ttk.Frame(body, style="Inner.TFrame")
        numbers.pack(fill="x", pady=(0, 10))
        ttk.Label(numbers, text="Frames conseillées (vide : aucune)", style="Muted.TLabel").pack(side="left")
        ttk.Spinbox(numbers, from_=17, to=161, increment=16, textvariable=frames_var, width=8).pack(side="left",
                                                                                                 padx=(10, 0))
        preview = ttk.Label(body, text="", style="Muted.TLabel", justify="left", wraplength=640)
        preview.pack(anchor="w", fill="x", pady=(0, 12))
        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(fill="x")
        STATES = {"builtin": "livrée", "modified": "livrée, modifiée", "user": "ajoutée par vous"}

        def load(name):
            template, frames = ACTION_PRESETS[name]
            pick_var.set(name)
            name_var.set(name)
            text.delete("1.0", "end")
            text.insert("1.0", template)
            frames_var.set(str(frames) if frames else "")
            refresh()

        def refresh(*_):
            name, template = name_var.get().strip(), text.get("1.0", "end").strip()
            error = check_template(template)
            if error:
                preview.configure(text="⚠ " + error, foreground=WARNING)
            else:
                start, middle, possessive = SUBJECTS.get(self.subject_var.get(), SUBJECTS["Le personnage"])
                preview.configure(text="Aperçu (" + self.subject_var.get() + ") : "
                                       + template.format(S=start, s=middle, P=possessive), foreground=MUTED)
            exists = name in ACTION_PRESETS
            state = action_state(name) if exists else None
            state_label.configure(text=STATES.get(state, "nouvelle"))
            remove_btn.configure(text="Rétablir l'original" if state == "modified" else "Supprimer",
                                 state="normal" if state in ("modified", "user") else "disabled")

        def frames_value():
            raw = frames_var.get().strip()
            if not raw:
                return None
            try:
                value = int(raw)
            except ValueError:
                raise ValueError("Frames conseillées : un nombre entier, ou vide.")
            return value if 17 <= value <= 241 else None

        def save():
            name = name_var.get().strip()
            if not name:
                messagebox.showwarning("Actions", "Donnez un nom à l'action.", parent=win)
                return
            try:
                save_action(name, text.get("1.0", "end"), frames_value())
            except ValueError as e:
                messagebox.showwarning("Actions", str(e), parent=win)
                return
            after_change(name)

        def remove():
            name = name_var.get().strip()
            state = action_state(name) if name in ACTION_PRESETS else None
            question = ("Rétablir le texte d'origine de cette action ?" if state == "modified"
                        else f"Supprimer l'action « {name} » ?")
            if state in ("modified", "user") and messagebox.askyesno("Actions", question, parent=win):
                delete_action(name)
                after_change(name if name in ACTION_PRESETS else next(iter(ACTION_PRESETS)))

        def after_change(name):
            values = list(ACTION_PRESETS)
            pick.configure(values=values)
            self.action_combo.configure(values=values)
            if self.action_var.get() not in ACTION_PRESETS:
                self.action_var.set(values[0])
            load(name)

        remove_btn = ttk.Button(buttons, text="Supprimer", command=remove)
        ttk.Button(buttons, text="Enregistrer", style="Accent.TButton", command=save).pack(side="right")
        ttk.Button(buttons, text="Fermer", command=win.destroy).pack(side="right", padx=8)
        remove_btn.pack(side="left")
        pick.bind("<<ComboboxSelected>>", lambda e: load(pick_var.get()))
        name_var.trace_add("write", refresh)
        text.bind("<KeyRelease>", refresh)
        load(self.action_var.get() if self.action_var.get() in ACTION_PRESETS else next(iter(ACTION_PRESETS)))
        show_modal(win, self, focus=text)
        win._load, win._save, win._remove = load, save, remove  # pour les tests (fenêtre masquée)
        return win

    @staticmethod
    def _front_view_fixes():
        """Phrases du constructeur qui décrivent le personnage de face -> remplacement (ou "" : retirée). Avec un
        demi-tour, le modèle essaie de les respecter aussi quand le corps est de dos : membres et anatomie se
        déforment, migrent ou disparaissent."""
        builder = pb.Builder({})
        fixes = {row[1]: "" for row in builder.tables["orientation"] if row[0] in ("Face caméra", "Trois-quarts")}
        for row in builder.tables["bottom"]:
            if pb.in_set("NUDE_BOTTOMS", row[0]) and ", with " in row[1]:
                fixes[row[1]] = row[1].split(", with ")[0] + "."  # nu, sans l'anatomie vue de face
        return fixes

    def _offer_front_view_fixes(self):
        prompt = self.prompt.get("1.0", "end")
        found = {old: new for old, new in self._front_view_fixes().items() if old in prompt}
        if not found:
            return
        listing = "\n".join(f"• « {old[:70]}{'…' if len(old) > 70 else ''} »"
                            + (f"\n   → « {new} »" if new else " → retirée") for old, new in found.items())
        if not messagebox.askyesno(
                "Personnage qui se retourne",
                "Le prompt décrit aussi le personnage de face :\n\n" + listing + "\n\nPendant le demi-tour, le "
                "modèle essaie de respecter ces phrases quand le corps est de dos : membres et anatomie se "
                "déforment ou disparaissent. Les adapter ?\n(Ctrl+Z dans la zone de texte pour annuler)"):
            return
        self.prompt_parts.replace_words(found)

    def _add_camera_move(self):
        """Ajoute la phrase du mouvement de caméra choisi à la fin du prompt (une seule fois)."""
        self._append_to_prompt(camera_phrase(self.camera_var.get(), self.camera_speed_var.get()), tag="CAMERA")

    def _use_last_t2i_image(self):
        path = self.t2i.last_image
        if path and Path(path).is_file():
            self._load_image(path)
        else:
            messagebox.showinfo("Texte → Image", "Aucune image générée pour l'instant.\n"
                                                 "Créez-en une dans l'onglet « ② Texte → Image ».")

    def use_as_start_image(self, path):
        """Reçoit une image de l'onglet Texte → Image et bascule sur l'onglet vidéo."""
        self._load_image(path)
        self.notebook.select(self.i2v_tab)

    # ------------------------------------------------------------ actions
    def _default_checkpoint(self):
        if not self.checkpoint.get():
            files = sorted(MODELS_DIR.glob("*.safetensors"))
            if files:
                self.checkpoint.set(str(files[0]))
        self._check_models()

    def _check_models(self):
        kind, missing = check_models(self.checkpoint.get().strip(), self.base_dir.get().strip())
        if missing:
            self.models_status.configure(text="✗ " + "\n".join(missing), foreground=DANGER)
        else:
            self.models_status.configure(text=f"✓ {KIND_LABELS[kind]}\n✓ Tous les fichiers sont présents",
                                         foreground=SUCCESS)
        if getattr(self, "download_bar", None):
            self.download_bar.refresh()

    def _download_needs(self):
        needs = []
        kind = None
        if file_ok(self.checkpoint):
            kind, _ = check_models(self.checkpoint.get().strip(), BASE_DIR)
        else:
            needs.append(downloads.Need("Checkpoint Wan 2.2 Rapid AIO", [downloads.AIO_I2V, downloads.AIO_MEGA],
                                        apply=setter(self.checkpoint)))
        base = Path(self.base_dir.get().strip() or BASE_DIR)
        required = WAN_BASE_FILES + (WAN_CLIP_FILES if kind != "vace" else [])
        if any(not (base / f).is_file() for f in required):
            choices = [downloads.WAN_CONFIGS] if kind == "vace" else [downloads.WAN_CONFIGS_CLIP, downloads.WAN_CONFIGS]
            needs.append(downloads.Need("Configs Wan 2.1", choices, target=lambda s, r, b=base: b,
                                        apply=setter(self.base_dir)))
        return needs

    def models_root(self):
        """Dossier où ranger les modèles téléchargés : celui choisi la dernière fois, sinon le dossier « models »
        de ComfyUI déduit des chemins déjà connus, sinon le dossier models d'Emaki."""
        saved = self.models_root_var.get().strip()
        if saved and Path(saved).is_dir():
            return Path(saved)
        for hint in (self.checkpoint.get(), self.t2i.transformer.get(), self.s2v.checkpoint.get()):
            dirs = find_models_dirs(hint.strip())
            if len(dirs) > 1:
                return dirs[0]
        return MODELS_DIR

    def _browse_checkpoint(self):
        current = Path(self.checkpoint.get())
        path = filedialog.askopenfilename(title="Checkpoint AIO",
                                          initialdir=current.parent if current.parent.is_dir() else MODELS_DIR,
                                          filetypes=[("safetensors", "*.safetensors")])
        if path:
            self.checkpoint.set(str(Path(path)))

    def _browse_dir(self, var, title):
        path = filedialog.askdirectory(title=title, initialdir=var.get() if Path(var.get()).is_dir() else ROOT)
        if path:
            var.set(str(Path(path)))

    def _browse_image(self):
        current = Path(self.image_path).parent if self.image_path else ROOT / "inputs"
        path = filedialog.askopenfilename(title="Image de départ", filetypes=IMAGE_TYPES, initialdir=current)
        if path:
            self._load_image(path)

    # ------------------------------------------------------------ vider
    def clear_i2v_input(self, quiet=False):
        """⑤ : retire l'image de départ. Renvoie False si une vidéo est en cours de génération."""
        if tab_busy(self, quiet):
            return False
        self.image_path = self.image_size = None
        self._image_photo = None
        reset_drop(self.image_label, "Cliquez pour choisir une image\n\nPNG, JPG, WEBP", 50)
        self.image_info.configure(text="")
        return True

    def delete_i2v_output(self):
        """⑤ « 🗑 » : supprime du disque la vidéo affichée, après confirmation."""
        delete_generated(self, [self.last_video], "la vidéo", self.clear_i2v_output, [self.output_dir.get().strip()])

    def clear_i2v_output(self, quiet=False):
        """⑤ : vide la vidéo affichée. Renvoie False si une vidéo est en cours de génération."""
        if tab_busy(self, quiet):
            return False
        self.last_video = None
        self.video_name.configure(text="")
        self.player.clear()
        return True

    def _clear_tabs_dialog(self):
        """Fenêtre « Vider les onglets » : entrées et/ou sorties de ② à ⑥ en une fois."""
        win, body = modal(self, "Vider les onglets")
        ttk.Label(body, text="Vider les onglets ② à ⑥", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(body, text="Les fichiers ne sont pas supprimés du disque : ils ne sont simplement plus affichés\n"
                             "ni rouverts au prochain lancement. Prompts et réglages ne changent pas.",
                  style="Muted.TLabel", justify="left").pack(anchor="w", pady=(6, 12))
        inputs, outputs = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        ttk.Checkbutton(body, variable=inputs, text="Entrées : images de départ (④, ⑤), visage et cible (③), "
                                                    "personnage et son (⑥)").pack(anchor="w")
        ttk.Checkbutton(body, variable=outputs, text="Sorties : images et vidéos affichées (② à ⑥)").pack(
            anchor="w", pady=(6, 0))
        buttons = ttk.Frame(body, style="Inner.TFrame")
        buttons.pack(fill="x", pady=(16, 0))

        def apply():
            skipped = []
            jobs = []
            if outputs.get():
                jobs += [("② Texte → Image", self.t2i, self.t2i.clear_output),
                         ("③ Face swap", self.faceswap, self.faceswap.clear_output),
                         ("④ Image → Image", self.i2i, self.i2i.clear_output),
                         ("⑤ Image → Vidéo", self, self.clear_i2v_output),
                         ("⑥ Son → Vidéo", self.s2v, self.s2v.clear_output)]
            if inputs.get():
                jobs += [("③ Face swap", self.faceswap, self.faceswap.clear_inputs),
                         ("④ Image → Image", self.i2i, self.i2i.clear_inputs),
                         ("⑤ Image → Vidéo", self, self.clear_i2v_input),
                         ("⑥ Son → Vidéo", self.s2v, self.s2v.clear_inputs)]
            for name, tab, clear in jobs:
                try:
                    if not clear(quiet=True) and name not in skipped:
                        skipped.append(name)
                except Exception:
                    traceback.print_exc()
            win.destroy()
            if skipped:
                messagebox.showinfo("Vider les onglets", "Onglets en pleine génération, laissés tels quels :\n"
                                    + "\n".join(skipped))

        ttk.Button(buttons, text="Vider", style="Accent.TButton", command=apply).pack(side="right")
        ttk.Button(buttons, text="Annuler", command=win.destroy).pack(side="right", padx=(0, 8))
        show_modal(win, self)

    def _load_image(self, path, quiet=False):
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as e:
            if not quiet:
                messagebox.showerror("Image", f"Impossible d'ouvrir l'image :\n{e}")
            return
        self.image_path, self.image_size = path, image.size
        thumb = image.copy()
        thumb.thumbnail((SIDEBAR_WIDTH - 50, 260), Image.Resampling.LANCZOS)
        self._image_photo = ImageTk.PhotoImage(thumb)
        self.image_label.configure(image=self._image_photo, text="")
        self.image_label.pack_configure(ipady=0)
        self.image_info.configure(text=f"{Path(path).name}  ·  {image.size[0]}×{image.size[1]}  ·  cliquez pour changer")
        if not quiet:
            self._update_size()

    def _update_size(self):
        if self.image_size:
            w, h = fit_size(*self.image_size, RESOLUTIONS[self.resolution.get()])
            self.width_var.set(w)
            self.height_var.set(h)

    def _toggle_seed(self):
        self.seed_entry.configure(state="disabled" if self.random_seed.get() else "normal")

    def _outputs(self):
        return Path(self.output_dir.get().strip() or OUTPUTS_DIR)

    def _open_outputs(self):
        self._outputs().mkdir(parents=True, exist_ok=True)
        os.startfile(self._outputs())

    def _open_video(self):
        path = filedialog.askopenfilename(title="Ouvrir une vidéo", filetypes=VIDEO_TYPES, initialdir=self._outputs())
        if path:
            self._load_video(path)

    def _history_files(self):
        """« ← → » de ⑤ : vidéos du dossier de sortie, sans celles de ⑥ (« _s2v_ » dans le nom)."""
        return list_outputs(self._outputs(), (".mp4",), keep=lambda name: "_s2v_" not in name)

    def _history_show(self, path):
        self._load_video(path)
        return self.last_video == str(path)

    def _load_video(self, path, quiet=False):
        try:
            reader = imageio.get_reader(path)
            fps = reader.get_meta_data().get("fps", 16)
            frames = [Image.fromarray(f) for f in reader]
            reader.close()
        except Exception as e:
            if not quiet:
                messagebox.showerror("Vidéo", f"Impossible de lire la vidéo :\n{e}")
            return
        self.last_video = str(path)
        self.video_name.configure(text=Path(path).name)
        self.player.load(frames, fps)

    # --------------------------------------------------------- persistance
    def _persisted_vars(self):
        return {
            "checkpoint": self.checkpoint, "base_dir": self.base_dir, "output_dir": self.output_dir,
            "resolution": self.resolution, "width": self.width_var, "height": self.height_var,
            "frames": self.frames_var, "fps": self.fps_var, "steps": self.steps_var, "cfg": self.cfg_var,
            "shift": self.shift_var, "sampler": self.sampler_var, "scheduler": self.scheduler_var,
            "vace_strength": self.vace_strength_var,
            "video_quality": self.quality_var, "sage_attention": self.sage_var, "fp8_matmul": self.fp8_var,
            "camera": self.camera_var, "camera_speed": self.camera_speed_var,
            "action": self.action_var, "subject": self.subject_var,
            "seed": self.seed_var,
            "random_seed": self.random_seed, "loop": self.player.loop, "pingpong": self.player.pingpong,
        }

    def _save_state(self):
        state = {}
        for key, var in self._persisted_vars().items():
            try:
                state[key] = var.get()
            except tk.TclError:  # champ numérique vide ou invalide : on ne le sauvegarde pas
                pass
        state.update(
            prompt=prompt_for_transfer(self.prompt),
            negative_prompt=self.negative.get("1.0", "end-1c"),
            image=self.image_path,
            last_video=self.last_video,
            tab={str(self.i2v_tab): "i2v", str(self.builder_tab): "builder", str(self.i2i): "i2i",
                 str(self.faceswap): "faceswap", str(self.s2v): "s2v", str(self.prompt_ia): "prompt_ia",
                 str(self.sequence_tab): "sequence"}.get(
                self.notebook.select(), "t2i"),
            theme=THEME,
            prompt_font=int(prompt_font().cget("size")),
            sidebar={"builder": pane_width(self.builder_tab.paned), "t2i": pane_width(self.t2i.paned),
                     "i2i": pane_width(self.i2i.paned), "faceswap": pane_width(self.faceswap.paned),
                     "i2v": pane_width(self.paned), "s2v": pane_width(self.s2v.paned),
                     "prompt_ia": pane_width(self.prompt_ia.paned),
                     "sequence": pane_width(self.sequence_tab.paned)},
            t2i=self.t2i.get_state(),
            i2i=self.i2i.get_state(),
            faceswap=self.faceswap.get_state(),
            builder=self.builder_tab.get_state(),
            s2v=self.s2v.get_state(),
            prompt_ia=self.prompt_ia.get_state(),
            sequence=self.sequence_tab.get_state(),
            models_root=self.models_root_var.get(),
        )
        try:
            CONFIG_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"Sauvegarde des réglages impossible : {e}")

    def _restore_state(self):
        try:
            state = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        if isinstance(state.get("prompt_font"), int):
            prompt_font().configure(size=max(PROMPT_FONT_MIN, min(PROMPT_FONT_MAX, state["prompt_font"])))
        for key, var in self._persisted_vars().items():
            if key in state and state[key] not in (None, ""):
                try:
                    var.set(state[key])
                except tk.TclError:
                    pass
        self.sampler_var.set(samplers.canonical(self.sampler_var.get()))
        if not self.base_dir.get():
            self.base_dir.set(str(BASE_DIR))
        if not self.output_dir.get():
            self.output_dir.set(str(OUTPUTS_DIR))
        self.prompt.insert("1.0", state.get("prompt", ""))
        self.negative.insert("1.0", state.get("negative_prompt", ""))
        self._toggle_seed()
        self._default_checkpoint()
        if state.get("image") and Path(state["image"]).is_file():
            self._load_image(state["image"], quiet=True)
        if state.get("last_video") and Path(state["last_video"]).is_file():
            # Attendre que la fenêtre ait sa taille finale avant de calculer les vignettes.
            self.after(400, lambda: self._load_video(state["last_video"], quiet=True))
        self.t2i.set_state(state.get("t2i", {}), hint=self.checkpoint.get())
        self.i2i.set_state(state.get("i2i", {}), hint=self.checkpoint.get())
        self.faceswap.set_state(state.get("faceswap", {}))
        self.builder_tab.set_state(state.get("builder", {}))
        self.models_root_var.set(state.get("models_root", ""))
        self.s2v.set_state(state.get("s2v", {}), hint=self.checkpoint.get())
        self.prompt_ia.set_state(state.get("prompt_ia", {}))
        self.sequence_tab.set_state(state.get("sequence") or {})
        self.notebook.select({"i2v": self.i2v_tab, "builder": self.builder_tab, "i2i": self.i2i,
                             "faceswap": self.faceswap, "s2v": self.s2v, "prompt_ia": self.prompt_ia,
                             "sequence": self.sequence_tab}.get(state.get("tab"), self.t2i))
        widths = state.get("sidebar") or {}
        self.builder_tab.paned.wanted_width = widths.get("builder") or 460
        self.t2i.paned.wanted_width = widths.get("t2i")
        self.i2i.paned.wanted_width = widths.get("i2i")
        self.faceswap.paned.wanted_width = widths.get("faceswap")
        self.paned.wanted_width = widths.get("i2v")
        self.s2v.paned.wanted_width = widths.get("s2v")
        self.prompt_ia.paned.wanted_width = widths.get("prompt_ia")
        self.sequence_tab.paned.wanted_width = widths.get("sequence")

    def _on_close(self):
        self.cancel_event.set()  # arrête proprement une génération en cours
        self.t2i.cancel_event.set()
        self.i2i.cancel_event.set()
        self.s2v.cancel_event.set()
        self.sequence_tab.cancel_event.set()
        self._save_state()
        self.player.stop()
        self.t2i.close()
        self.i2i.close()
        self.faceswap.close()
        self.s2v.close()
        self.sequence_tab.close()
        self.prompt_ia.close()
        self.builder_tab.close()
        self.after_cancel(self._poll_job)
        self.destroy()

    def _collect_settings(self):
        if not self.image_path:
            raise ValueError("Chargez d'abord une image.")
        _, missing = check_models(self.checkpoint.get().strip(), self.base_dir.get().strip())
        if missing:
            raise ValueError("Modèle indisponible :\n" + "\n".join(missing))
        frames = int(self.frames_var.get())
        if (frames - 1) % 4:
            raise ValueError("Le nombre de frames doit être de la forme 4k+1 (33, 49, 65, 81…).")
        seed = None
        if not self.random_seed.get():
            try:
                seed = int(self.seed_var.get())
            except ValueError:
                raise ValueError("Seed invalide : entrez un nombre entier ou cochez « Aléatoire ».")
        return Settings(
            image=self.image_path,
            prompt=self.prompt.get("1.0", "end").strip(),
            negative_prompt=self.negative.get("1.0", "end").strip(),
            checkpoint=self.checkpoint.get().strip(),
            base_dir=self.base_dir.get().strip() or None,
            output_dir=self.output_dir.get().strip() or None,
            width=int(self.width_var.get()),
            height=int(self.height_var.get()),
            num_frames=frames,
            steps=int(self.steps_var.get()),
            guidance_scale=float(self.cfg_var.get()),
            shift=float(self.shift_var.get()),
            sampler=self.sampler_var.get(),
            scheduler=self.scheduler_var.get(),
            vace_strength=float(self.vace_strength_var.get()),
            sage_attention=bool(self.sage_var.get()),
            fp8_matmul=bool(self.fp8_var.get()),
            video_quality=next((k for k, (label, _, _) in VIDEO_QUALITY.items() if label == self.quality_var.get()),
                               "balanced"),
            seed=seed,
            fps=int(self.fps_var.get()),
        )

    def _generate(self):
        if self.worker and self.worker.is_alive():  # le bouton sert alors à annuler
            self._request_cancel()
            return
        if self.is_busy():
            return
        try:
            settings = self._collect_settings()
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Paramètres", str(e))
            return
        self._save_state()
        self.cancel_event.clear()
        self.generate_btn.configure(state="normal", text="■  Annuler la génération", style="Danger.TButton")
        self.panel.start(settings)
        self.worker = threading.Thread(target=self._run, args=(settings,), daemon=True)
        self.worker.start()

    def _run(self, settings):
        # Thread de travail : communique avec l'UI uniquement via la file d'événements.
        face_swap_engine.release()  # VRAM des modèles de face swap rendue avant Wan
        release_ollama(lambda msg: self.events.put(("log", msg)))   # et celle d'un modèle d'Ollama encore chargé
        try:
            from i2v import generate  # import tardif : torch/diffusers ne ralentissent pas l'ouverture
            import chroma_t2i

            chroma_t2i.release_cache()  # la vidéo Wan a besoin de toute la mémoire : on libère les modèles Chroma
            sdxl_i2i.release()  # et le checkpoint SDXL gardé en RAM

            frames, output = generate(
                settings,
                log=lambda msg: self.events.put(("log", msg)),
                progress=lambda frac, text: self.events.put(("progress", (frac, text))),
                status=lambda **event: self.events.put(("status", event)),
                cancel=self.cancel_event,
            )
            self.events.put(("done", (frames, output, settings.fps)))
        except Cancelled:
            self.events.put(("log", "Génération annulée."))
            self.events.put(("cancelled", None))
        except Exception as e:
            self.events.put(("log", traceback.format_exc()))
            self.events.put(("error", str(e)))
        finally:
            free_memory()

    def _correction_context(self):
        """Image de départ de ⑤ et durée du clip (frames / FPS)."""
        try:
            seconds = int(self.frames_var.get()) / max(int(self.fps_var.get()), 1)
        except (tk.TclError, ValueError):
            seconds = None
        return dict(image=self.image_path, seconds=seconds, cfg=self._correction_cfg())

    def _poll_events(self):
        try:
            self._update_correct_btn()
        except Exception:   # jamais bloquant pour la boucle de l'onglet
            pass
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "progress":
                    self.panel.set_progress(*payload)
                elif kind == "status":
                    self.panel.on_event(payload)
                elif kind == "done":
                    frames, output, fps = payload
                    self.last_video = output
                    self.video_name.configure(text=Path(output).name)
                    self.player.load(frames, fps)
                    self._finish(True, "Terminé")
                elif kind == "cancelled":
                    self._finish(None, "Annulé")
                elif kind == "error":
                    self._finish(False, "Erreur")
                    messagebox.showerror("Erreur de génération", payload)
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll_events)

    def _request_cancel(self):
        if not self.cancel_event.is_set():
            self.cancel_event.set()
            self.generate_btn.configure(state="disabled", text="Annulation…")
            self.panel.show_cancelling()

    def _finish(self, ok, status):
        self.panel.finish(ok, status)
        self.generate_btn.configure(state="normal", text="Générer la vidéo", style="Accent.TButton")

    def _log(self, msg):
        self.panel.write(msg)


if __name__ == "__main__":
    # Normalement lancé via gui.py (splash screen) ; ce point d'entrée direct reste utilisable.
    if sys.stdout is None or sys.stderr is None:
        sys.stdout = sys.stderr = open(ROOT / "gui.log", "a", encoding="utf-8", buffering=1)
    App().mainloop()
