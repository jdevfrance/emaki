"""Emaki Storyboard 絵巻 — fenêtre « storyboard → film » (moteur : storyboard.py).

S'ouvre depuis l'onglet ⑦ (« 🎞 Storyboard → film… ») ou seule avec Storyboard.bat (gui.py --storyboard) : Emaki est
alors chargé sans sa fenêtre, pour ses modèles et ses réglages (② Chroma pour redessiner les cases, ⑤ Wan pour les
plans, ✍ Ollama pour l'analyse). Une seule génération à la fois, avec le reste d'Emaki.

Gauche : les plans (vignette, titre, coupe ou suite, départ, durée, état), réglages communs, boutons. Droite : le
plan choisi (case, image de départ, prompts), l'avancement global (plan N / total, étape, temps restant) avec le
détail de Wan, et l'aperçu des clips et du film.
"""
from __future__ import annotations

import dataclasses
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import gui_app as g
import prompt_ia
import prompt_parts
import sequence
import storyboard as sbm

DURATIONS = {f"{sequence.seconds_text(f, 16)}": f for f in sbm.FRAME_CHOICES}   # « 2,1 s » → 33 images
RESOLUTION_DEFAULT = "Rapide (~512×512)"
THUMB = 46


def _seconds(frames: int, fps: int = 16) -> str:
    return sequence.seconds_text(frames, fps)


def _duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


class StoryboardWindow(tk.Toplevel):
    """Fenêtre du storyboard. app : l'App d'Emaki (visible ou non)."""

    def __init__(self, app, standalone=False, folder=None):
        super().__init__(app)
        self.app, self.standalone = app, standalone
        self.app.storyboard_window = self
        self.title("Emaki Storyboard 絵巻 — storyboard → film")
        self.configure(bg=g.BG)
        self.minsize(1100, 720)
        self.events = queue.Queue()
        self.worker = None                  # vu par App.gpu_busy()
        self.cancel_event = threading.Event()
        self.cutter = sbm.Cutter()           # demande en cours à Ollama (coupée par « Annuler »)
        self.sb = None
        self.current = None                 # plan affiché à droite
        self._thumbs, self._previews = {}, []
        self._loading = False
        self._save_job = None
        self.task = None                    # « analyse » ou « génération »
        self.t0, self.frac = None, 0.0
        self.running_shot = None
        self.shot_state = {}                # plan -> « redessin », « en cours », « erreur »
        self._build()
        self._load_initial(folder)
        width = min(1500, self.winfo_screenwidth() - 60)
        height = min(940, self.winfo_screenheight() - 80)
        g.center_window(self, width, height)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_job = self.after(100, self._poll)

    # ------------------------------------------------------------------ construction
    def _build(self):
        style = ttk.Style(self)
        style.configure("Storyboard.Treeview", background=g.SOFT_BG, fieldbackground=g.SOFT_BG, foreground=g.TEXT,
                        rowheight=THUMB + 8, borderwidth=0)
        style.map("Storyboard.Treeview", background=[("selected", g.ACCENT_SOFT)], foreground=[("selected", g.TEXT)])
        top = ttk.Frame(self, style="Inner.TFrame", padding=(16, 10))
        top.pack(fill="x")
        ttk.Label(top, text="Storyboard 絵巻", style="CardTitle.TLabel").pack(side="left")
        ttk.Label(top, text="Nom", style="Muted.TLabel").pack(side="left", padx=(18, 6))
        self.name_var = tk.StringVar()
        self.name_entry = ttk.Entry(top, textvariable=self.name_var, width=28)
        self.name_entry.pack(side="left")
        self.name_var.trace_add("write", lambda *a: self._on_name())
        self.lockable = [self.name_entry]
        for text, cmd, tip in (
                ("＋  Nouveau", self.new_storyboard, "Nouveau storyboard (vide) dans son propre dossier."),
                ("📂  Ouvrir…", self.open_storyboard, "Rouvrir un storyboard (son fichier storyboard.json) : les "
                                                     "plans déjà faits sont gardés."),
                ("🖼  Charger une planche…", self.load_board, "Une planche de storyboard (cases sur fond uni, "
                                                              "légende sous chaque case) : découpée en plans, un par "
                                                              "case, dans l'ordre de lecture."),
                ("＋  Images…", self.add_images, "Une image par plan (dans l'ordre des noms de fichiers) ; le titre "
                                                "vient du nom (« 05_contrechamp.png » → Contrechamp)."),
                ("📄  Intentions…", self.load_intents, "Charger l'intention de chaque plan depuis un texte « 1 : … », "
                                                      "« 2 : … » (une ligne par plan) : Ollama s'y tient à l'analyse."),
                ("⚙  Réglages…", self.open_settings, "Réglages de Wan (steps, CFG, shift, sampler, scheduler, qualité, "
                                                    "seed) et de Chroma pour ce storyboard. Au départ ceux de ⑤ et ②."),
                ("📁  Dossier", self.open_folder, "Ouvrir le dossier du storyboard (cases, départs, clips, film).")):
            b = ttk.Button(top, text=text, command=cmd)
            b.pack(side="left", padx=(8, 0))
            g.Tooltip(b, lambda t=tip: t)
            if cmd != self.open_folder:
                self.lockable.append(b)
        self.folder_label = ttk.Label(top, text="", style="Muted.TLabel")
        self.folder_label.pack(side="right")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        left = ttk.Frame(paned, style="Inner.TFrame", padding=10, width=560)
        right = ttk.Frame(paned, style="Inner.TFrame", padding=10)
        paned.add(left, weight=0)
        paned.add(right, weight=1)
        self._build_left(left)
        self._build_right(right)

    def _build_left(self, left):
        head = ttk.Frame(left, style="Inner.TFrame")
        head.pack(fill="x")
        ttk.Label(head, text="Plans", style="CardTitle.TLabel").pack(side="left")
        self.summary = ttk.Label(head, text="", style="Muted.TLabel")
        self.summary.pack(side="left", padx=(12, 0))
        actions = ttk.Frame(left, style="Inner.TFrame")   # bas de la colonne d'abord : toujours visibles
        actions.pack(side="bottom", fill="x", pady=(12, 0))
        box = ttk.Frame(left, style="Inner.TFrame")
        box.pack(side="bottom", fill="x", pady=(12, 0))
        row = ttk.Frame(left, style="Inner.TFrame")
        row.pack(side="bottom", fill="x", pady=(6, 0))
        frame = ttk.Frame(left, style="Inner.TFrame")
        frame.pack(fill="both", expand=True, pady=(6, 0))
        self.tree = ttk.Treeview(frame, columns=("raccord", "depart", "duree", "etat"), style="Storyboard.Treeview",
                                 selectmode="browse", height=8)
        self.tree.heading("#0", text="Plan")
        for col, text, width in (("raccord", "Raccord", 84), ("depart", "Départ", 112), ("duree", "Durée", 56),
                                 ("etat", "État", 78)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, stretch=False, anchor="w")
        self.tree.column("#0", width=200, stretch=True)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._on_select())
        for text, cmd, tip in (("▲", lambda: self.move(-1), "Monter le plan"), ("▼", lambda: self.move(1), "Descendre"),
                               ("✕  Retirer", self.remove, "Retirer le plan du storyboard")):
            b = ttk.Button(row, text=text, command=cmd, width=3 if len(text) == 1 else None)
            b.pack(side="left", padx=(0, 6))
            g.Tooltip(b, lambda t=tip: t)
            self.lockable.append(b)

        ttk.Label(box, text="Style commun", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(box, text="Ajouté à chaque plan (ambiance de Wan, rendu de Chroma) : noir et blanc, grain…",
                  style="Muted.TLabel").pack(anchor="w")
        self.style_text = g.text_area(box, 2)
        self.style_text.pack(fill="x", pady=(4, 0))
        self.style_text.bind("<<Modified>>", self._style_modified)
        ttk.Label(box, text="Personnages et objets récurrents", style="CardTitle.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Label(box, text="Description fixe (en anglais) qu'Ollama recopie dans chaque plan où ils apparaissent : "
                            "sans elle, Wan invente.", style="Muted.TLabel", wraplength=520,
                  justify="left").pack(anchor="w")
        self.cast_text = g.text_area(box, 3)
        self.cast_text.pack(fill="x", pady=(4, 0))
        self.cast_text.bind("<<Modified>>", self._cast_modified)
        g.Tooltip(self.cast_text, lambda: "Ex. : three astronauts in bulky dark padded spacesuits with thick trousers, "
                                          "heavy boots and round helmets with dark visors; three spaceships: a boxy "
                                          "transport ship, an arrow-shaped fighter, an egg-shaped rocket. Relancer "
                                          "« ✨ Analyser » après l'avoir changée.")
        self.lockable += [self.style_text, self.cast_text]
        grid = ttk.Frame(box, style="Inner.TFrame")
        grid.pack(fill="x", pady=(8, 0))
        ttk.Label(grid, text="Taille du film", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self.resolution = tk.StringVar(value=RESOLUTION_DEFAULT)
        res = ttk.Combobox(grid, textvariable=self.resolution, values=list(g.RESOLUTIONS), state="readonly", width=22)
        res.grid(row=0, column=1, sticky="w", padx=(8, 0))
        res.bind("<<ComboboxSelected>>", lambda e: self._on_settings())
        g.Tooltip(res, lambda: "Surface de chaque image du film (format de l'image du plan 1). Steps, CFG, sampler… : "
                               "« ⚙ Réglages » en haut (au départ ceux de ⑤).")
        ttk.Label(grid, text="Force du redessin", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.strength = tk.DoubleVar(value=sbm.DEFAULT_STRENGTH)
        scale = ttk.Scale(grid, from_=0.3, to=0.85, variable=self.strength, command=lambda v: self._on_strength())
        scale.grid(row=1, column=1, sticky="we", padx=(8, 0), pady=(6, 0))
        self.strength_label = ttk.Label(grid, text="", style="Muted.TLabel", width=5)
        self.strength_label.grid(row=1, column=2, sticky="w", padx=(6, 0), pady=(6, 0))
        g.Tooltip(scale, lambda: "Chroma redessine chaque case de coupe (réglages de ②). Faible : la case est "
                                 "seulement nettoyée ; fort : plus de détails, la composition peut bouger.")
        self.color_fix = tk.BooleanVar(value=True)
        cf = ttk.Checkbutton(grid, text="Recaler les couleurs aux raccords", variable=self.color_fix,
                             command=self._on_settings)
        cf.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        g.Tooltip(cf, lambda: "Dans une suite de plans, la fin d'un plan est recalée sur les couleurs de l'image "
                              "de sa coupe avant de servir de départ. À décocher si la lumière change beaucoup.")
        self.think_var = tk.BooleanVar(value=bool(getattr(getattr(self.app, "prompt_ia", None), "think_var",
                                                          tk.BooleanVar(value=False)).get()))
        th = ttk.Checkbutton(grid, text="Ollama réfléchit avant de répondre (plus lent)", variable=self.think_var)
        th.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        grid.columnconfigure(1, weight=1)
        self.lockable += [res, scale, cf, th]

        self.analyze_btn = ttk.Button(actions, text="✨  Analyser tous les plans", command=lambda: self.analyze(None))
        self.analyze_btn.pack(fill="x")
        g.Tooltip(self.analyze_btn, lambda: "Ollama (modèle avec vision de l'onglet ✍) regarde chaque case avec ses "
                                            "voisines et propose : titre, coupe ou suite, durée, prompt de redessin "
                                            "(Chroma) et prompt du mouvement (Wan). Tout reste modifiable.")
        self.generate_btn = ttk.Button(actions, text="▶  Générer le film", style="Accent.TButton",
                                       command=self.generate)
        self.generate_btn.pack(fill="x", pady=(8, 0))
        g.Tooltip(self.generate_btn, lambda: "Cases de coupe redessinées (Chroma), puis chaque plan (Wan), puis "
                                             "assemblage. Les plans déjà faits et inchangés sont gardés.")
        self.film_btn = ttk.Button(actions, text="🎞  Voir le film", command=self.show_film)
        self.film_btn.pack(fill="x", pady=(8, 0))

    def _build_right(self, right):
        paned = ttk.PanedWindow(right, orient="vertical")
        paned.pack(fill="both", expand=True)
        detail = ttk.Frame(paned, style="Inner.TFrame")
        bottom = ttk.Frame(paned, style="Inner.TFrame")
        paned.add(detail, weight=3)
        paned.add(bottom, weight=2)
        self._vpaned = paned
        self.after(300, self._place_sash)

        head = ttk.Frame(detail, style="Inner.TFrame")
        head.pack(fill="x")
        self.shot_label = ttk.Label(head, text="Aucun plan", style="CardTitle.TLabel")
        self.shot_label.pack(side="left")
        self.note_label = ttk.Label(head, text="", style="Muted.TLabel")
        self.note_label.pack(side="left", padx=(12, 0))

        body = ttk.Frame(detail, style="Inner.TFrame")
        body.pack(fill="both", expand=True, pady=(6, 0))
        images = ttk.Frame(body, style="Inner.TFrame")
        images.pack(side="left", fill="y")
        self.panel_img = ttk.Label(images, style="Drop.TLabel", text="Case", width=24)
        self.panel_img.pack(ipadx=4, ipady=4)
        self.panel_caption = ttk.Label(images, text="Case du storyboard", style="Muted.TLabel")
        self.panel_caption.pack(anchor="w")
        self.start_img = ttk.Label(images, style="Drop.TLabel", text="Départ", width=24)
        self.start_img.pack(ipadx=4, ipady=4, pady=(8, 0))
        self.start_caption = ttk.Label(images, text="", style="Muted.TLabel", wraplength=200, justify="left")
        self.start_caption.pack(anchor="w")
        buttons = ttk.Frame(images, style="Inner.TFrame")
        buttons.pack(fill="x", pady=(6, 0))
        self.photo_btn = ttk.Button(buttons, text="📷  Photo à la place…", command=self.choose_photo)
        self.photo_btn.pack(fill="x")
        g.Tooltip(self.photo_btn, lambda: "Une photo remplace la case. Plan en ✂ coupe : Wan part d'elle telle quelle "
                                          "(sans redessin) — ex. ta photo de la porte pour le plan 1. Plan en → suite "
                                          ": Wan part de la fin du plan précédent, la photo montre à Ollama à quoi le "
                                          "plan doit ressembler.")
        self.clear_photo_btn = ttk.Button(buttons, text="✕  Retirer la photo", command=self.clear_photo)
        self.clear_photo_btn.pack(fill="x", pady=(4, 0))
        self.shot_btn = ttk.Button(buttons, text="▶  Générer ce plan", command=self.generate_shot)
        self.shot_btn.pack(fill="x", pady=(4, 0))
        g.Tooltip(self.shot_btn, lambda: "Ce plan seul (et son image de départ si c'est une coupe). Une suite part "
                                         "de la fin du plan précédent : il doit être fait.")
        self.analyze_one_btn = ttk.Button(buttons, text="✨  Analyser ce plan", command=lambda: self.analyze(self.current))
        self.analyze_one_btn.pack(fill="x", pady=(4, 0))
        self.lockable += [self.photo_btn, self.clear_photo_btn, self.shot_btn, self.analyze_one_btn]

        form = ttk.Frame(body, style="Inner.TFrame")
        form.pack(side="left", fill="both", expand=True, padx=(14, 0))
        row = ttk.Frame(form, style="Inner.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Titre", style="Muted.TLabel").pack(side="left")
        self.title_var = tk.StringVar()
        title = ttk.Entry(row, textvariable=self.title_var)
        title.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.title_var.trace_add("write", lambda *a: self._on_field())
        row = ttk.Frame(form, style="Inner.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Raccord", style="Muted.TLabel").pack(side="left", padx=(0, 6))
        self.cut_var = tk.StringVar(value="cut")
        self.cut_btns = []
        for value, text, tip in (("cut", "✂ Coupe", "Le plan repart de sa propre image : la case redessinée par "
                                                     "Chroma (ou la photo choisie). Nouveau lieu, nouvel angle…"),
                                 ("follow", "→ Suite", "Le plan repart de la fin du plan précédent : même lieu, même "
                                                       "caméra, le mouvement continue.")):
            b = ttk.Radiobutton(row, text=text, value=value, variable=self.cut_var, style="Toolbutton",
                                command=self._on_field)
            b.pack(side="left", padx=(0, 4))
            g.Tooltip(b, lambda t=tip: t)
            self.cut_btns.append(b)
        ttk.Label(row, text="Durée", style="Muted.TLabel").pack(side="left", padx=(12, 6))
        self.duration_var = tk.StringVar()
        duration = ttk.Combobox(row, textvariable=self.duration_var, values=list(DURATIONS), state="readonly", width=7)
        duration.pack(side="left")
        duration.bind("<<ComboboxSelected>>", lambda e: self._on_field())
        self.lockable += [title, duration] + self.cut_btns
        head = ttk.Frame(form, style="Inner.TFrame")
        head.pack(fill="x", pady=(10, 0))
        ttk.Label(head, text="Intention", style="CardTitle.TLabel").pack(side="left")
        ttk.Label(head, text="ce que tu veux voir dans ce plan, en une ou deux phrases (français possible) : "
                             "Ollama s'y tient", style="Muted.TLabel").pack(side="left", padx=(8, 0))
        self.intent_text = g.text_area(form, 2)
        self.intent_text.pack(fill="x", pady=(4, 0))
        self.intent_text.bind("<<Modified>>", self._intent_modified)
        g.Tooltip(self.intent_text, lambda: "Ex. : « Vus de dos, les astronautes montent chacun la rampe de leur "
                                            "vaisseau et entrent dedans. Caméra fixe. » Sans intention, Ollama devine "
                                            "à partir de la case et du titre (caméra fixe par défaut). Relancer "
                                            "« ✨ Analyser ce plan » après l'avoir changée.")
        self.lockable.append(self.intent_text)

        self.prompt_tabs = ttk.Notebook(form, style="Sub.TNotebook")
        self.prompt_tabs.pack(fill="both", expand=True, pady=(10, 0))
        wan_tab = ttk.Frame(self.prompt_tabs, style="Inner.TFrame", padding=(0, 6, 0, 0))
        chroma_tab = ttk.Frame(self.prompt_tabs, style="Inner.TFrame", padding=(0, 6, 0, 0))
        self.prompt_tabs.add(wan_tab, text="🎬  Mouvement du plan (Wan)")
        self.prompt_tabs.add(chroma_tab, text="🎨  Case redessinée (Chroma)")
        self.prompt_editor = g.PromptPartsEditor(wan_tab, "wan", preview_height=2, name="storyboard_plan",
                                                 text_height=6, rows_height=170)
        self.prompt_editor.pack(fill="both", expand=True)
        self.prompt = self.prompt_editor.text
        self.prompt.bind("<<Modified>>", self._prompt_modified, add="+")
        self.redraw_hint = ttk.Label(chroma_tab, text="", style="Muted.TLabel", wraplength=520, justify="left")
        self.redraw_hint.pack(anchor="w")
        self.redraw_editor = g.PromptPartsEditor(chroma_tab, "chroma", preview_height=2, name="storyboard_redraw",
                                                 text_height=6, rows_height=150)
        self.redraw_editor.pack(fill="both", expand=True)
        self.redraw = self.redraw_editor.text
        self.redraw.bind("<<Modified>>", self._redraw_modified, add="+")

        # avancement global + détail de Wan + aperçu
        progress = ttk.Frame(bottom, style="Inner.TFrame")
        progress.pack(fill="x", pady=(8, 0))
        line = ttk.Frame(progress, style="Inner.TFrame")
        line.pack(fill="x")
        ttk.Label(line, text="Avancement", style="CardTitle.TLabel").pack(side="left")
        self.progress_text = ttk.Label(line, text="", style="Muted.TLabel")
        self.progress_text.pack(side="left", padx=(12, 0))
        self.eta_label = ttk.Label(line, text="", style="Muted.TLabel")
        self.eta_label.pack(side="right")
        self.global_bar = ttk.Progressbar(progress, mode="determinate", maximum=1.0)
        self.global_bar.pack(fill="x", pady=(4, 0))
        self.steps_label = ttk.Label(progress, text="", style="Muted.TLabel")
        self.steps_label.pack(anchor="w", pady=(2, 0))
        lower = ttk.PanedWindow(bottom, orient="horizontal")
        lower.pack(fill="both", expand=True, pady=(8, 0))
        player_box = ttk.Frame(lower, style="Inner.TFrame")
        panel_box = ttk.Frame(lower, style="Inner.TFrame")
        lower.add(player_box, weight=1)
        lower.add(panel_box, weight=1)
        self.video_name = ttk.Label(player_box, text="", style="Muted.TLabel")
        self.video_name.pack(anchor="w")
        self.player = g.VideoPlayer(player_box)
        self.player.pack(fill="both", expand=True)
        self.panel = g.ProgressPanel(panel_box)
        self.panel.pack(fill="both", expand=True)

    def _place_sash(self):
        """Le plan en haut (~58 %), l'avancement et l'aperçu en bas."""
        try:
            height = self._vpaned.winfo_height()
            if height > 200:
                self._vpaned.sashpos(0, int(height * 0.58))
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ storyboard
    def _load_initial(self, folder):
        sb = None
        last = folder or self._last_folder()
        if last:
            try:
                sb = sbm.Storyboard.load(last)
            except Exception:
                sb = None
        if sb is None:
            sb = sbm.Storyboard(name="storyboard")
        self.set_storyboard(sb)

    def _last_folder(self):
        path = sbm.STORYBOARDS_DIR / "dernier.txt"
        try:
            text = path.read_text(encoding="utf-8").strip()
            return text if text and (Path(text) / sbm.FILE).is_file() else None
        except OSError:
            return None

    def _remember(self):
        if self.sb is not None and self.sb.folder:
            try:
                sbm.STORYBOARDS_DIR.mkdir(parents=True, exist_ok=True)
                (sbm.STORYBOARDS_DIR / "dernier.txt").write_text(str(self.sb.path), encoding="utf-8")
            except OSError:
                pass

    def _ensure_folder(self):
        """Le storyboard a son dossier (créé au premier contenu)."""
        if not self.sb.folder:
            name = self.sb.name
            fresh = sbm.new_storyboard(name)   # réglages déjà choisis (style, personnages, ⚙…) gardés
            data = {**self.sb.to_dict(), "created": fresh.created, "shots": []}
            self.sb = sbm.Storyboard.from_dict(data, fresh.folder)
            self.sb.save()
            self._remember()
            self._refresh_header()

    def set_storyboard(self, sb):
        self.sb = sb
        self._loading = True
        try:
            self.name_var.set(sb.name)
            self.style_text.delete("1.0", "end")
            self.style_text.insert("1.0", sb.style)
            self.style_text.edit_modified(False)
            self.cast_text.delete("1.0", "end")
            self.cast_text.insert("1.0", sb.cast)
            self.cast_text.edit_modified(False)
            self.strength.set(sb.strength)
            self.color_fix.set(sb.color_fix > 0)
            self.resolution.set(sb.resolution if sb.resolution in g.RESOLUTIONS else RESOLUTION_DEFAULT)
        finally:
            self._loading = False
        self._on_strength(save=False)
        self.shot_state.clear()
        self._thumbs.clear()
        self.current = None
        self._refresh_tree()
        if sb.shots:
            self.select(0)
        else:
            self._show_shot(None)
        self._refresh_header()
        self._remember()
        self._update_buttons()

    def new_storyboard(self):
        if self.busy():
            return
        self._flush_fields()
        self.set_storyboard(sbm.Storyboard(name="storyboard"))

    def open_storyboard(self):
        if self.busy():
            return
        path = filedialog.askopenfilename(parent=self, title="Ouvrir un storyboard",
                                          initialdir=sbm.STORYBOARDS_DIR if sbm.STORYBOARDS_DIR.is_dir() else None,
                                          filetypes=[("Storyboard", sbm.FILE), ("JSON", "*.json")])
        if not path:
            return
        try:
            sb = sbm.Storyboard.load(path)
        except Exception as e:
            messagebox.showerror("Ouvrir un storyboard", f"Lecture impossible :\n{e}", parent=self)
            return
        self._flush_fields()
        self.set_storyboard(sb)

    def load_board(self, path=None):
        if self.busy():
            return None
        path = path or filedialog.askopenfilename(parent=self, title="Charger une planche de storyboard",
                                                  filetypes=g.IMAGE_TYPES)
        if not path:
            return None
        self._flush_fields()
        self._ensure_folder()
        try:
            added = sbm.import_board(self.sb, path)
        except Exception as e:
            messagebox.showerror("Planche", str(e), parent=self)
            return None
        self._refresh_tree()
        self.select(added[0])
        self.log(f"Planche découpée : {len(added)} cases → plans {added[0] + 1} à {added[-1] + 1}.")
        return added

    def add_images(self, paths=None):
        if self.busy():
            return None
        paths = paths or filedialog.askopenfilenames(parent=self, title="Une image par plan", filetypes=g.IMAGE_TYPES)
        if not paths:
            return None
        self._flush_fields()
        self._ensure_folder()
        try:
            added = sbm.add_images(self.sb, paths)
        except Exception as e:
            messagebox.showerror("Images", f"Lecture impossible :\n{e}", parent=self)
            return None
        self._refresh_tree()
        self.select(added[0])
        return added

    def open_folder(self):
        if self.sb is None or not self.sb.folder:
            return
        try:
            os.startfile(self.sb.path)   # Windows
        except (AttributeError, OSError):
            pass

    def choose_photo(self, path=None):
        if self.current is None or self.busy():
            return None
        path = path or filedialog.askopenfilename(parent=self, title=f"Photo du plan {self.current + 1}",
                                                  filetypes=g.IMAGE_TYPES)
        if not path:
            return None
        try:
            target = sbm.set_photo(self.sb, self.current, path)
        except Exception as e:
            messagebox.showerror("Photo", f"Lecture impossible :\n{e}", parent=self)
            return None
        self._refresh_row(self.current)
        self._show_shot(self.current)
        return target

    def clear_photo(self):
        if self.current is None or self.busy():
            return
        sbm.clear_photo(self.sb, self.current)
        self._refresh_row(self.current)
        self._show_shot(self.current)

    def move(self, step):
        if self.current is None or self.busy():
            return
        self._flush_fields()
        index = sbm.move_shot(self.sb, self.current, step)
        self._refresh_tree()
        self.select(index)

    def remove(self):
        if self.current is None or self.busy():
            return
        shot = self.sb.shots[self.current]
        if not messagebox.askyesno("Retirer le plan", f"Retirer le plan {self.current + 1} "
                                                      f"« {shot.title or 'sans titre'} » du storyboard ?", parent=self):
            return
        sbm.remove_shot(self.sb, self.current)
        self.current = None
        self._refresh_tree()
        if self.sb.shots:
            self.select(0)
        else:
            self._show_shot(None)

    # ------------------------------------------------------------------ liste des plans
    def _thumb(self, index):
        path = self.sb.image_of(index)
        key = (index, str(path), sbm.sequence.file_signature(path) if path else "")
        if key not in self._thumbs:
            if path is None:
                return ""
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    im.thumbnail((THUMB, THUMB))
                    self._thumbs[key] = ImageTk.PhotoImage(im, master=self)
            except Exception:
                return ""
        return self._thumbs[key]

    def _row_values(self, i):
        sb, shot = self.sb, self.sb.shots[i]
        cut = sb.is_cut(i)
        raccord = "début" if i == 0 else ("✂ coupe" if cut else "→ suite")
        if not cut:
            depart = f"fin du {i}" + (" · 📷" if shot.photo else "")
        elif shot.photo:
            depart = "📷 photo"
        elif sb.start_for(i) is not None:
            depart = "✓ redessinée"
        else:
            depart = "à redessiner"
        state = self.shot_state.get(i) or self._done_state(i)
        return raccord, depart, _seconds(shot.frames, sb.fps), state

    def _done_state(self, i):
        film = self._film_plans()
        if film is not None and i < len(film) and film[i].done and prompt_parts.same(
                film[i].prompt, self.sb.wan_prompt(i), "wan") and film[i].frames == self.sb.shots[i].frames:
            return "✓ fait"
        if not prompt_parts.plain(self.sb.shots[i].prompt, "wan").strip():
            return "à analyser"
        return "à faire"

    def _film_plans(self):
        try:
            path = self.sb.film_path / sequence.FILE
            if not self.sb.folder or not path.is_file():
                return None
            sig = sequence.file_signature(path)
            if getattr(self, "_film_cache", (None,))[0] != sig:
                self._film_cache = (sig, sequence.Sequence.load(self.sb.film_path).plans)
            return self._film_cache[1]
        except Exception:
            return None

    def _refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        for i, shot in enumerate(self.sb.shots):
            self.tree.insert("", "end", iid=str(i), text=f"  {i + 1:02d}  {shot.title or 'sans titre'}",
                             image=self._thumb(i), values=self._row_values(i))
        self._refresh_header()

    def _refresh_row(self, i):
        if self.tree.exists(str(i)):
            shot = self.sb.shots[i]
            self.tree.item(str(i), text=f"  {i + 1:02d}  {shot.title or 'sans titre'}", image=self._thumb(i),
                           values=self._row_values(i))
        if i + 1 < len(self.sb.shots) and self.tree.exists(str(i + 1)):   # « fin du N » du plan suivant
            self.tree.item(str(i + 1), values=self._row_values(i + 1))
        self._refresh_header()

    def _refresh_header(self):
        sb = self.sb
        if sb is None:
            return
        blocks = len(sb.blocks()) if sb.shots else 0
        self.summary.configure(text=f"{len(sb.shots)} plans · {blocks} coupe{'s' if blocks > 1 else ''} · "
                                    f"≈ {sb.total_seconds():.1f} s".replace(".", ",") if sb.shots else
                               "Chargez une planche ou des images")
        self.folder_label.configure(text=str(sb.path) if sb.folder else "pas encore enregistré")

    def select(self, index):
        if 0 <= index < len(self.sb.shots):
            self.tree.selection_set(str(index))
            self.tree.see(str(index))
            self._on_select()

    def _on_select(self):
        sel = self.tree.selection()
        if not sel:
            return
        index = int(sel[0])
        if index == self.current:
            return
        self._flush_fields()
        self._show_shot(index)

    # ------------------------------------------------------------------ plan affiché
    def _image_label(self, label, path, empty):
        if path is None or not Path(path).is_file():
            label.configure(image="", text=empty)
            return
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((220, 220))
                photo = ImageTk.PhotoImage(im, master=self)
        except Exception:
            label.configure(image="", text=empty)
            return
        self._previews.append(photo)
        self._previews = self._previews[-4:]
        label.configure(image=photo, text="")

    def _show_shot(self, index):
        self.current = index
        self._loading = True
        try:
            if index is None:
                self.shot_label.configure(text="Aucun plan")
                self.note_label.configure(text="")
                self.title_var.set("")
                self.intent_text.delete("1.0", "end")
                self.prompt_editor.set_text("")
                self.redraw_editor.set_text("")
                self._image_label(self.panel_img, None, "Case")
                self._image_label(self.start_img, None, "Départ")
                self.start_caption.configure(text="")
                return
            sb, shot = self.sb, self.sb.shots[index]
            self.shot_label.configure(text=f"Plan {index + 1} / {len(sb.shots)}")
            self.note_label.configure(text=("Ollama : " + shot.note) if shot.note else
                                      ("Proposé par Ollama : à vérifier" if shot.analyzed else ""))
            self.title_var.set(shot.title)
            self.intent_text.delete("1.0", "end")
            self.intent_text.insert("1.0", shot.intent)
            self.intent_text.edit_modified(False)
            self.cut_var.set("cut" if sb.is_cut(index) else "follow")
            self.duration_var.set(_seconds(shot.frames, sb.fps))
            self.prompt_editor.set_text(shot.prompt)
            self.prompt_editor._history = []
            self.redraw_editor.set_text(shot.redraw)
            self.redraw_editor._history = []
            self.prompt.edit_modified(False)
            self.redraw.edit_modified(False)
        finally:
            self._loading = False
        self._show_images()
        self._update_buttons()

    def _show_images(self):
        i = self.current
        if i is None:
            return
        sb, shot = self.sb, self.sb.shots[i]
        if shot.photo and sb.is_cut(i):
            hint = "Ce plan part de ta photo telle quelle : pas de redessin."
        elif not sb.is_cut(i):
            hint = "Ce plan est la suite du précédent : sa case n'est pas redessinée (Wan part de la fin du plan d'avant)."
        else:
            hint = ("Chroma (réglages de ②) redessine la case avec ce prompt (force du redessin à gauche) : la "
                    "composition reste, les détails viennent.")
        self.redraw_hint.configure(text=hint)
        if shot.photo:   # la photo prend la place de la case
            self._image_label(self.panel_img, sb.file(shot.photo), "Photo")
            self.panel_caption.configure(text="Ta photo (à la place de la case)")
        else:
            self._image_label(self.panel_img, sb.file(shot.panel) if shot.panel else None, "Pas de case")
            self.panel_caption.configure(text="Case du storyboard" if shot.panel else "")
        if shot.photo and sb.is_cut(i):
            self._image_label(self.start_img, sb.file(shot.photo), "Photo")
            self.start_caption.configure(text="Départ : ta photo, telle quelle")
        elif not sb.is_cut(i):
            film = self._film_plans()
            last = None
            if film is not None and i - 1 < len(film) and film[i - 1].done:
                last = sb.film_path / (film[i - 1].link_frame or film[i - 1].last_frame)
            self._image_label(self.start_img, last, f"Fin du plan {i}")
            self.start_caption.configure(text=f"Départ : la fin du plan {i}" + (
                " (ta photo sert de référence à Ollama)" if shot.photo else ""))
        else:
            start = sb.start_for(i)
            self._image_label(self.start_img, start, "Case à redessiner")
            self.start_caption.configure(text="Départ : la case redessinée par Chroma" if start else
                                         "Départ : la case, redessinée par Chroma à la génération")

    def _flush_fields(self):
        """Écrit dans le storyboard ce qui est dans les champs du plan affiché."""
        if self.current is None or self.sb is None or self.current >= len(self.sb.shots):
            return
        shot = self.sb.shots[self.current]
        changed = False
        for attr, value in (("prompt", prompt_parts.labeled(g.prompt_for_transfer(self.prompt), "wan")
                             if self.prompt.get("1.0", "end").strip() else ""),
                            ("redraw", prompt_parts.labeled(g.prompt_for_transfer(self.redraw), "chroma")
                             if self.redraw.get("1.0", "end").strip() else "")):
            if not prompt_parts.same(getattr(shot, attr), value, "wan" if attr == "prompt" else "chroma"):
                setattr(shot, attr, value)
                changed = True
        if changed:
            self._save()

    def _on_field(self):
        if self._loading or self.current is None:
            return
        i, shot = self.current, self.sb.shots[self.current]
        shot.title = self.title_var.get().strip()
        if i > 0:
            shot.cut = self.cut_var.get() == "cut"
        else:
            self.cut_var.set("cut")
        shot.frames = DURATIONS.get(self.duration_var.get(), shot.frames)
        self._schedule_save()
        self._refresh_row(i)
        self._show_images()

    def _prompt_modified(self, _event=None):
        self.prompt.edit_modified(False)
        if not self._loading:
            self._schedule_save(flush=True)

    def _redraw_modified(self, _event=None):
        self.redraw.edit_modified(False)
        if not self._loading:
            self._schedule_save(flush=True)

    def _style_modified(self, _event=None):
        self.style_text.edit_modified(False)
        if not self._loading and self.sb is not None:
            self.sb.style = " ".join(self.style_text.get("1.0", "end").split())
            self._schedule_save()

    def _intent_modified(self, _event=None):
        self.intent_text.edit_modified(False)
        if not self._loading and self.current is not None and self.sb is not None:
            self.sb.shots[self.current].intent = " ".join(self.intent_text.get("1.0", "end").split())
            self._schedule_save()

    def load_intents(self, path=None):
        """« 📄 Intentions… » : un texte « 1 : … », « 2 : … » → l'intention de chaque plan."""
        if not self.sb or not self.sb.shots or self.busy():
            return None
        path = path or filedialog.askopenfilename(parent=self, title="Intentions des plans (texte « 1 : … »)",
                                                  filetypes=[("Texte", "*.txt"), ("Tous", "*.*")])
        if not path:
            return None
        try:
            data = Path(path).read_bytes()
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:   # Bloc-notes en ANSI
                text = data.decode("cp1252", errors="replace")
        except OSError as e:
            messagebox.showerror("Intentions", f"Lecture impossible :\n{e}", parent=self)
            return None
        intents = sbm.read_intents(text)
        if not intents:
            messagebox.showinfo("Intentions", "Aucune ligne « 1 : … » dans ce fichier.", parent=self)
            return None
        changed = sbm.apply_intents(self.sb, intents)
        ignored = sorted(n for n in intents if not 1 <= n <= len(self.sb.shots))
        self.log(f"Intentions chargées : {len(changed)} plan(s)" + (f" ; numéros ignorés : {ignored}" if ignored else "")
                 + ". Relance « ✨ Analyser tous les plans ».")
        if self.current is not None:
            self._show_shot(self.current)
        return changed

    def _cast_modified(self, _event=None):
        self.cast_text.edit_modified(False)
        if not self._loading and self.sb is not None:
            self.sb.cast = " ".join(self.cast_text.get("1.0", "end").split())
            self._schedule_save()

    def _on_name(self):
        if self._loading or self.sb is None:
            return
        self.sb.name = self.name_var.get().strip() or "storyboard"
        self._schedule_save()

    def _on_strength(self, save=True):
        value = round(float(self.strength.get()), 2)
        self.strength_label.configure(text=f"{value:.2f}".replace(".", ","))
        if save and not self._loading and self.sb is not None:
            self.sb.strength = value
            self._schedule_save()
            if self.current is not None:
                self._show_images()

    def _on_settings(self):
        if not self._loading and self.sb is not None:
            self.sb.color_fix = 1.0 if self.color_fix.get() else 0.0
            self.sb.resolution = self.resolution.get()
            self._schedule_save()

    # ------------------------------------------------------------------ réglages de Wan et Chroma
    def emaki_wan(self) -> dict:
        """Réglages de Wan de l'onglet ⑤ (valeurs actuelles d'Emaki)."""
        a = self.app
        quality = next((k for k, (label, _, _) in g.VIDEO_QUALITY.items() if label == a.quality_var.get()), "balanced")
        return {"steps": int(a.steps_var.get()), "guidance_scale": float(a.cfg_var.get()),
                "shift": float(a.shift_var.get()), "sampler": a.sampler_var.get(), "scheduler": a.scheduler_var.get(),
                "video_quality": quality}

    def emaki_chroma(self) -> dict:
        """Réglages de Chroma de l'onglet ② (valeurs actuelles d'Emaki)."""
        t = self.app.t2i
        return {"steps": int(t.steps_var.get()), "guidance_scale": float(t.cfg_var.get()),
                "shift": float(t.shift_var.get()), "sampler": t.sampler_var.get(), "scheduler": t.scheduler_var.get()}

    def wan_settings(self) -> dict:
        return {**self.emaki_wan(), **self.sb.wan}

    def chroma_settings(self) -> dict:
        return {**self.emaki_chroma(), **self.sb.chroma}

    def open_settings(self):
        if self.sb is None or (self.worker and self.worker.is_alive()):
            return None
        return SettingsDialog(self)

    def apply_settings(self, wan, chroma, seed, keep_wan):
        """Réglages validés : seuls ceux qui diffèrent d'Emaki sont gardés. Wan ou seed changés alors que des
        plans sont faits : proposer de les refaire ; Chroma changé : les cases redessinées le seront à nouveau."""
        before_wan, before_chroma, before_seed = self.wan_settings(), self.chroma_settings(), self.sb.seed
        base_wan, base_chroma = self.emaki_wan(), self.emaki_chroma()
        self.sb.wan = {k: v for k, v in sbm.clean_settings(wan, sbm.WAN_KEYS).items() if base_wan.get(k) != v}
        self.sb.chroma = {k: v for k, v in sbm.clean_settings(chroma, sbm.CHROMA_KEYS).items()
                          if base_chroma.get(k) != v}
        self.sb.seed, self.sb.keep_wan = seed, bool(keep_wan)
        if self.sb.shots:
            self._ensure_folder()
        if self.sb.folder:
            self.sb.save()
        changed_wan = self.wan_settings() != before_wan or self.sb.seed != before_seed
        film = self._film_plans()
        done = [i for i, p in enumerate(film or []) if p.done]
        if changed_wan and done and messagebox.askyesno(
                "Réglages de Wan", f"{len(done)} plan(s) sont déjà faits avec les anciens réglages.\n\nLes refaire "
                                   "tous avec les nouveaux à la prochaine génération ?\n(Non : ils sont gardés ; "
                                   "seuls les plans à faire utiliseront les nouveaux réglages.)", parent=self):
            sbm.redo_all(self.sb)
            self.log(f"Réglages de Wan changés : {len(done)} plan(s) à refaire.")
        if self.chroma_settings() != before_chroma:
            self.log("Réglages de Chroma changés : les cases de coupe seront redessinées à la prochaine génération.")
        self._film_cache = (None,)
        self._refresh_tree()
        if self.current is not None:
            self.tree.selection_set(str(self.current))
            self._show_images()

    def _schedule_save(self, flush=False):
        if self._save_job:
            self.after_cancel(self._save_job)
        self._save_job = self.after(400, lambda: self._save(flush))

    def _save(self, flush=False):
        self._save_job = None
        if self.sb is None:
            return
        if flush:
            self._flush_fields()
            return   # _flush_fields enregistre s'il y a du changement
        if self.sb.folder:
            try:
                self.sb.save()
            except OSError as e:
                self.log(f"Enregistrement impossible : {e}")
        if self.current is not None:
            self._refresh_row(self.current)

    # ------------------------------------------------------------------ état
    def busy(self, quiet=False):
        if self.worker and self.worker.is_alive():
            return True
        if self.app.gpu_busy():
            if not quiet:
                messagebox.showinfo("Génération en cours", "Une génération est déjà en cours dans Emaki, attendez "
                                                           "qu'elle se termine.", parent=self)
            return True
        return False

    def _update_buttons(self):
        running = bool(self.worker and self.worker.is_alive())
        has = bool(self.sb and self.sb.shots)
        for w in self.lockable:
            try:
                w.configure(state="disabled" if running else "normal")
            except tk.TclError:
                pass
        if running:
            target = self.analyze_btn if self.task == "analyse" else self.generate_btn
            if self.cancel_event.is_set():
                target.configure(state="disabled", text="⏳  Arrêt en cours…", style="Danger.TButton")
            else:
                target.configure(state="normal", text="■  Annuler", style="Danger.TButton")
            other = self.generate_btn if target is self.analyze_btn else self.analyze_btn
            other.configure(state="disabled")
        else:
            self.analyze_btn.configure(text="✨  Analyser tous les plans", style="TButton",
                                       state="normal" if has else "disabled")
            self.generate_btn.configure(text="▶  Générer le film", style="Accent.TButton",
                                        state="normal" if has else "disabled")
            if self.current is None:
                for w in (self.photo_btn, self.clear_photo_btn, self.shot_btn, self.analyze_one_btn):
                    w.configure(state="disabled")
            else:
                shot = self.sb.shots[self.current]
                self.clear_photo_btn.configure(state="normal" if shot.photo else "disabled")
                for b in self.cut_btns:
                    b.configure(state="disabled" if self.current == 0 else "normal")
        self.film_btn.configure(state="normal" if self.sb and self.sb.output and self.sb.exists(self.sb.output)
                                else "disabled")

    def log(self, msg):
        try:
            self.panel.write(msg)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------ analyse (Ollama)
    def analyze(self, index=None):
        if self.worker and self.worker.is_alive():
            if self.task == "analyse":   # arrêt immédiat, même avant le premier mot d'Ollama
                self.cancel_event.set()
                self.cutter.cancel()
                self._cancelling(self.analyze_btn, "Arrêt de l'analyse…")
            return
        if not self.sb or not self.sb.shots or self.busy():
            return
        self._flush_fields()
        indexes = list(range(len(self.sb.shots))) if index is None else [index]
        done = [i for i in indexes if self.sb.shots[i].prompt.strip()]
        if index is None and done and not messagebox.askyesno(
                "Analyser avec Ollama", f"{len(done)} plan(s) ont déjà un prompt. Ollama va proposer une nouvelle "
                                        "version pour tous les plans (les titres écrits sont gardés).\n\nContinuer ?",
                parent=self):
            return
        model = getattr(getattr(self.app, "prompt_ia", None), "model_var", None)
        model = model.get().strip() if model is not None else prompt_ia.DEFAULT_MODEL
        self.task = "analyse"
        self.cancel_event.clear()
        self.cutter = sbm.Cutter()
        self._start_progress()
        self.worker = threading.Thread(target=self._run_analysis, args=(indexes, model, self.think_var.get()),
                                       daemon=True)
        self.worker.start()
        self._update_buttons()

    def _run_analysis(self, indexes, model, think):
        put = self.events.put
        final = ("error", "Arrêt inattendu.")   # envoyé seulement après le déchargement du modèle
        try:
            prompt_ia.ensure_running(lambda msg: put(("log", msg)), cancelled=self.cancel_event.is_set)
            for n, i in enumerate(indexes):
                if self.cancel_event.is_set():
                    raise sbm.Cancelled()
                put(("progress", (n / len(indexes), f"Ollama : plan {i + 1} ({n + 1}/{len(indexes)})", i)))
                put(("shot_state", (i, "analyse…")))
                put(("log", f"— Analyse du plan {i + 1} —"))
                result = sbm.analyze_shot(self.sb, i, model=model, think=think, keep_loaded=True,
                                          on_thinking=lambda t: put(("thinking", t)),
                                          cancelled=self.cancel_event.is_set, cutter=self.cutter)
                put(("analysis", (i, result)))
            put(("progress", (1.0, "Analyse terminée", None)))
            final = ("analysis_done", len(indexes))
        except sbm.Cancelled:
            final = ("cancelled", None)
        except prompt_ia.PromptIAError as e:
            final = ("error", str(e))
        except Exception as e:
            put(("log", traceback.format_exc()))
            final = ("error", str(e))
        finally:
            put(("cleanup", "Déchargement du modèle d'Ollama…"))
            try:
                prompt_ia.unload(model)   # la VRAM est rendue pour Chroma et Wan
            except Exception:
                pass
            put(final)

    # ------------------------------------------------------------------ génération
    def generate(self, only=None):
        if self.worker and self.worker.is_alive():
            if self.task == "génération":
                self.cancel_event.set()
                self.panel.show_cancelling()
                self._cancelling(self.generate_btn, "Arrêt demandé : Wan s'arrête au prochain bloc de calcul "
                                                    "(quelques secondes ; plus si un modèle est en train de se "
                                                    "charger ou si la vidéo est en cours de décodage)…")
            return
        if not self.sb or not self.sb.shots or self.busy():
            return
        self._flush_fields()
        empty = [i + 1 for i, s in enumerate(self.sb.shots) if not prompt_parts.plain(s.prompt, "wan").strip()]
        if empty:
            messagebox.showwarning("Générer", "Pas encore de prompt pour le plan " + ", ".join(map(str, empty))
                                   + ".\n\nLancez « ✨ Analyser tous les plans » (ou écrivez-les).", parent=self)
            self.select(empty[0] - 1)
            return
        if only is not None and only > 0 and not self.sb.is_cut(only):
            film = self._film_plans()
            if film is None or only - 1 >= len(film) or not film[only - 1].done:
                messagebox.showinfo("Générer ce plan", f"Le plan {only + 1} est la suite du plan {only} : générez "
                                                       f"d'abord le plan {only}.", parent=self)
                return
        try:
            base = self.app.sequence_tab._base_settings()
            base = dataclasses.replace(base, area=g.RESOLUTIONS.get(self.resolution.get(), 512 * 512))
            base = sbm.apply_settings(base, self.sb.wan, sbm.WAN_KEYS)   # « ⚙ Réglages » du storyboard
            redraw = self._redraw_maker() if any(self.sb.needs_redraw(i) for i in range(len(self.sb.shots))) \
                else None
        except (ValueError, tk.TclError) as e:
            messagebox.showwarning("Réglages d'Emaki", str(e), parent=self)
            return
        self._ensure_folder()
        self.sb.save()
        self.task = "génération"
        self.cancel_event.clear()
        self._start_progress()
        self.panel.start(base)
        units = sbm.plan_units(self.sb)
        session = None
        if len(units["plans"]) > 1 and only is None and self.sb.keep_wan:
            try:
                from i2v import WanSession

                session = WanSession()   # modèles Wan gardés d'un plan à l'autre
            except Exception:
                session = None
        self.worker = threading.Thread(target=self._run_generation, args=(base, redraw, session, only), daemon=True)
        self.worker.start()
        self._update_buttons()

    def _cancelling(self, button, text):
        """Annulation demandée : le bouton le montre tout de suite (il ne répond plus aux clics)."""
        try:
            button.configure(text="⏳  Arrêt en cours…", state="disabled")
            self.progress_text.configure(text=text)
            self.update_idletasks()
        except tk.TclError:
            pass

    def generate_shot(self):
        if self.current is not None:
            self.generate(only=self.current)

    def _redraw_maker(self):
        """Redessin d'une case (Chroma image → image, réglages de ②), lu ici dans le fil de l'interface."""
        t2i = self.app.t2i
        base = t2i._collect(prompt="-")
        base = dataclasses.replace(base, negative_prompt=t2i.generic_negative(), preview=False, preview_full=False,
                                   influence=False, mask=None, strength_map=None)
        base = sbm.apply_settings(base, self.sb.chroma, sbm.CHROMA_KEYS)   # « ⚙ Réglages » du storyboard
        events, cancel = self.events, self.cancel_event

        def redraw(source, prompt, strength, size):
            settings = dataclasses.replace(base, prompt=prompt, init_image=source, denoise=float(strength),
                                           width=int(size), height=int(size))
            _, output = g.generate_t2i(settings, log=lambda msg: events.put(("log", msg)),
                                       progress=lambda frac, text: None, status=lambda **event: None, cancel=cancel)
            return output

        return redraw

    def _run_generation(self, base, redraw, session, only):
        put = self.events.put
        final = ("error", "Arrêt inattendu.")   # envoyé seulement après le nettoyage (boutons rendus ensuite)
        g.face_swap_engine.release()
        g.release_ollama(lambda msg: put(("log", msg)))   # VRAM rendue avant Chroma et Wan
        try:
            from i2v import generate
            import chroma_t2i

            g.sdxl_i2i.release()

            def before_film():
                chroma_t2i.release_cache()   # Wan a besoin de toute la mémoire
                g.free_memory()

            output = sbm.run(self.sb, base, generate, redraw, only=only, cancel=self.cancel_event, session=session,
                             before_film=before_film,
                             log=lambda msg: put(("log", msg)),
                             progress=lambda frac, text: put(("progress", (frac, text, self.running_shot))),
                             status=lambda **event: put(("status", event)),
                             on_shot=lambda index, event, **info: put(("shot", (index, event, info))))
            final = ("done", str(output) if output else None)
        except (sbm.Cancelled, sequence.Cancelled, g.Cancelled):
            final = ("cancelled", None)
        except Exception as e:
            put(("log", traceback.format_exc()))
            final = ("error", str(e))
        finally:
            put(("cleanup", "Libération de la mémoire (modèles de Wan et Chroma)…"))
            if session is not None:
                try:
                    session.clear()
                except Exception:
                    pass
            try:
                import chroma_t2i

                chroma_t2i.release_cache()
            except Exception:
                pass
            g.free_memory()
            put(final)

    # ------------------------------------------------------------------ avancement
    def _start_progress(self):
        self.t0, self.frac = time.time(), 0.0
        self.global_bar["value"] = 0
        self.eta_label.configure(text="")
        self.steps_label.configure(text="")
        self.progress_text.configure(text="Démarrage…")

    def _set_progress(self, frac, text):
        self.frac = max(0.0, min(1.0, float(frac)))
        self.global_bar["value"] = self.frac
        self.progress_text.configure(text=f"{text}  ·  {self.frac * 100:.0f} %")
        self._update_eta()

    def _update_eta(self):
        if self.t0 is None:
            return
        elapsed = time.time() - self.t0
        if self.frac >= 0.03 and self.frac < 1.0:
            left = elapsed / self.frac * (1 - self.frac)
            self.eta_label.configure(text=f"écoulé {_duration(elapsed)} · reste ≈ {_duration(left)}")
        elif self.frac < 1.0:
            self.eta_label.configure(text=f"écoulé {_duration(elapsed)} · estimation en cours…")
        else:
            self.eta_label.configure(text=f"durée {_duration(elapsed)}")

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        except tk.TclError:
            return
        alive = bool(self.worker and self.worker.is_alive())
        if alive:
            self._update_eta()
        elif getattr(self, "_was_alive", False):   # le travail vient de finir : boutons rendus, quoi qu'il arrive
            self._update_buttons()
        self._was_alive = alive
        self._poll_job = self.after(100, self._poll)

    def _handle(self, kind, payload):
        if kind == "log":
            self.log(payload)
        elif kind == "cleanup":
            self.progress_text.configure(text=payload)
        elif kind == "thinking":
            pass
        elif kind == "progress":
            frac, text, _ = payload
            self._set_progress(frac, text)
        elif kind == "status":
            try:
                self.panel.on_event(payload)
                if payload.get("type") == "step":
                    self.steps_label.configure(text=f"Wan : step {payload.get('step')}/{payload.get('total')}")
            except (KeyError, tk.TclError, AttributeError):
                pass
        elif kind == "shot_state":
            index, state = payload
            self.shot_state[index] = state
            self._refresh_row(index)
        elif kind == "analysis":
            index, result = payload
            changed = sbm.apply_analysis(self.sb, index, result)
            self.shot_state.pop(index, None)
            self.log(f"Plan {index + 1} : " + (", ".join(changed) if changed else "rien de changé")
                     + (f" — {result['note']}" if result.get("note") else ""))
            self._refresh_row(index)
            if index == self.current:
                self._show_shot(index)
        elif kind == "analysis_done":
            self._finish(True, f"Analyse terminée : {payload} plan(s). Vérifie les propositions, puis "
                               "« ▶ Générer le film ».")
        elif kind == "shot":
            self._on_shot_event(*payload)
        elif kind == "done":
            self.global_bar["value"] = 1.0
            self._finish(True, "Film terminé" if payload else "Plan terminé")
            if payload:
                self.show_film()
        elif kind == "cancelled":
            self._finish(None, "Arrêté : ce qui est fait est gardé.")
        elif kind == "error":
            self._finish(False, "Erreur")
            messagebox.showerror("Storyboard", payload, parent=self)

    def _on_shot_event(self, index, event, info):
        if event == "redraw_start":
            self.running_shot = index
            self.shot_state[index] = "redessin…"
        elif event == "redraw_done":
            self.shot_state.pop(index, None)
            if index == self.current:
                self._show_images()
        elif event == "start":
            self.running_shot = index
            self.shot_state[index] = "en cours…"
            settings = info.get("settings")
            if settings is not None:   # étapes et steps du plan ; temps et barre du panneau : ceux du film
                try:
                    frac, t0 = self.panel.global_bar["value"], self.panel.t0
                    self.panel.reset(settings)
                    self.panel.global_bar["value"], self.panel.t0 = frac, t0
                    self.panel.running = True
                except (tk.TclError, AttributeError):
                    pass
        elif event == "done":
            self.shot_state.pop(index, None)
            frames = info.get("frames")
            if frames:
                self.video_name.configure(text=f"Plan {index + 1}  ·  {Path(info.get('video', '')).name}")
                self.player.load(frames, self.sb.fps)
        elif event == "error":
            self.shot_state[index] = "✗ erreur"
        self._film_cache = (None,)
        if 0 <= index < len(self.sb.shots):
            self._refresh_row(index)

    def _finish(self, ok, text):
        self.running_shot = None
        try:
            self.panel.finish(ok, text)
        except tk.TclError:
            pass
        self.progress_text.configure(text=text)
        self._update_eta()
        for k in [k for k, v in self.shot_state.items() if v.endswith("…")]:
            self.shot_state.pop(k, None)
        self._film_cache = (None,)
        self._refresh_tree()
        if self.current is not None and self.current < len(self.sb.shots):
            self.tree.selection_set(str(self.current))
            self._show_images()
        self.after(50, self._update_buttons)

    def show_film(self):
        if not self.sb or not self.sb.output or not self.sb.exists(self.sb.output):
            return
        path = self.sb.file(self.sb.output)
        try:
            import imageio

            reader = imageio.get_reader(str(path))
            fps = reader.get_meta_data().get("fps", self.sb.fps)
            frames = [Image.fromarray(f) for f in reader]
            reader.close()
        except Exception as e:
            messagebox.showerror("Film", f"Lecture impossible :\n{e}", parent=self)
            return
        self.video_name.configure(text=f"Film  ·  {path.name}  ·  {len(frames) / max(fps, 1):.1f} s".replace(".", ","))
        self.player.load(frames, fps)

    # ------------------------------------------------------------------ fermeture
    def close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Fermer", "Une génération est en cours. L'arrêter et fermer ?", parent=self):
                return
            self.cancel_event.set()
            self.cutter.cancel()
        self._flush_fields()
        if self.sb is not None and self.sb.folder:
            try:
                self.sb.save()
            except OSError:
                pass
        try:
            self.after_cancel(self._poll_job)
            self.player.stop()
        except tk.TclError:
            pass
        if getattr(self.app, "storyboard_window", None) is self:
            self.app.storyboard_window = None
        self.destroy()
        if self.standalone:   # Emaki chargé seulement pour le storyboard : fermé sans réécrire ses réglages
            close_app_quietly(self.app)


class SettingsDialog(tk.Toplevel):
    """« ⚙ Réglages » du storyboard : Wan (plans) et Chroma (redessin des cases). Les valeurs affichées sont
    celles du storyboard, ou d'Emaki (⑤, ②) quand il n'en a pas de propres ; « Reprendre ceux d'Emaki » efface
    les siennes."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.title("Réglages du storyboard")
        self.configure(bg=g.BG)
        self.transient(win)
        self.resizable(False, False)
        body = ttk.Frame(self, style="Inner.TFrame", padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Réglages du storyboard", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=4,
                                                                                    sticky="w")
        ttk.Label(body, text="Au départ ceux d'Emaki (⑤ pour Wan, ② pour Chroma). Un réglage changé ici ne vaut que "
                             "pour ce storyboard ; les autres suivent Emaki.", style="Muted.TLabel",
                  wraplength=560, justify="left").grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 12))
        self.vars = {}
        wan, chroma = win.wan_settings(), win.chroma_settings()
        quality_labels = {k: label for k, (label, _, _) in g.VIDEO_QUALITY.items()}
        row = self._section(body, 2, "🎬  Wan — animation des plans")
        row = self._fields(body, row, "wan", wan, win.emaki_wan(), quality_labels)
        ttk.Label(body, text="Seed", style="Muted.TLabel").grid(row=row, column=0, sticky="w", pady=3)
        self.seed_var = tk.StringVar(value="" if win.sb.seed is None else str(win.sb.seed))
        self.random_var = tk.BooleanVar(value=win.sb.seed is None)
        seed = ttk.Entry(body, textvariable=self.seed_var, width=14)
        seed.grid(row=row, column=1, sticky="w", pady=3)
        rnd = ttk.Checkbutton(body, text="Aléatoire", variable=self.random_var, command=self._seed_state)
        rnd.grid(row=row, column=2, sticky="w", padx=(8, 0))
        self.seed_entry = seed
        g.Tooltip(seed, lambda: "Seed du plan 1 ; +1 à chaque plan suivant. Aléatoire : tiré une fois à la création "
                                "du film, puis gardé (reprise identique).")
        row += 1
        self.keep_var = tk.BooleanVar(value=win.sb.keep_wan)
        keep = ttk.Checkbutton(body, text="Garder Wan chargé entre les plans (plus rapide, quelques Go de RAM)",
                               variable=self.keep_var)
        keep.grid(row=row, column=0, columnspan=4, sticky="w", pady=(4, 0))
        row += 1
        row = self._section(body, row, "🎨  Chroma — redessin des cases de coupe")
        row = self._fields(body, row, "chroma", chroma, win.emaki_chroma(), {})
        ttk.Label(body, text="La force du redessin et la taille du film se règlent dans la colonne de gauche.",
                  style="Muted.TLabel").grid(row=row, column=0, columnspan=4, sticky="w", pady=(6, 0))
        row += 1
        bar = ttk.Frame(body, style="Inner.TFrame")
        bar.grid(row=row, column=0, columnspan=4, sticky="we", pady=(16, 0))
        reset = ttk.Button(bar, text="↺  Reprendre ceux d'Emaki", command=self.reset)
        reset.pack(side="left")
        g.Tooltip(reset, lambda: "Remet ici les réglages actuels de ⑤ (Wan) et de ② (Chroma) ; le storyboard les "
                                 "suivra ensuite.")
        ttk.Button(bar, text="OK", style="Accent.TButton", command=self.ok).pack(side="right")
        ttk.Button(bar, text="Annuler", command=self.destroy).pack(side="right", padx=(0, 8))
        self.error = ttk.Label(body, text="", foreground=g.DANGER, background=g.CARD)
        self.error.grid(row=row + 1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self._seed_state()
        self.bind("<Escape>", lambda e: self.destroy())
        g.center_window(self)
        self.grab_set()

    def _section(self, body, row, title):
        ttk.Label(body, text=title, style="CardTitle.TLabel").grid(row=row, column=0, columnspan=4, sticky="w",
                                                                   pady=(10, 4))
        return row + 1

    def _fields(self, body, row, group, values, emaki, quality_labels):
        specs = [("steps", "Steps", lambda p, v: ttk.Spinbox(p, from_=1, to=60, increment=1, textvariable=v,
                                                             width=8)),
                 ("guidance_scale", "CFG", lambda p, v: ttk.Spinbox(p, from_=1.0, to=12.0, increment=0.1,
                                                                    textvariable=v, width=8)),
                 ("shift", "Shift", lambda p, v: ttk.Spinbox(p, from_=0.0, to=20.0, increment=0.5, textvariable=v,
                                                             width=8)),
                 ("sampler", "Sampler", lambda p, v: ttk.Combobox(p, textvariable=v, values=g.samplers.SAMPLERS,
                                                                  state="readonly", width=16)),
                 ("scheduler", "Scheduler", lambda p, v: ttk.Combobox(p, textvariable=v,
                                                                      values=g.samplers.SCHEDULERS,
                                                                      state="readonly", width=16))]
        if group == "wan":
            specs.append(("video_quality", "Qualité vidéo",
                          lambda p, v: ttk.Combobox(p, textvariable=v, values=list(quality_labels.values()),
                                                    state="readonly", width=20)))
        for key, label, make in specs:
            value = values.get(key)
            shown = quality_labels.get(value, value) if key == "video_quality" else value
            var = tk.StringVar(value=self._fmt(shown))
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=row, column=0, sticky="w", pady=3)
            make(body, var).grid(row=row, column=1, sticky="w", pady=3)
            base = emaki.get(key)
            base = quality_labels.get(base, base) if key == "video_quality" else base
            hint = ttk.Label(body, text="", style="Muted.TLabel")
            hint.grid(row=row, column=2, columnspan=2, sticky="w", padx=(8, 0))
            var.trace_add("write", lambda *a, k=key, v=var, h=hint, b=base: self._hint(v, h, b))
            self._hint(var, hint, base)
            self.vars[(group, key)] = (var, base, quality_labels)
            row += 1
        return row

    @staticmethod
    def _fmt(value):
        if isinstance(value, float):
            return f"{value:g}"
        return "" if value is None else str(value)

    def _hint(self, var, hint, base):
        same = var.get().strip() == self._fmt(base)
        hint.configure(text="comme Emaki" if same else f"Emaki : {self._fmt(base)}")

    def _seed_state(self):
        self.seed_entry.configure(state="disabled" if self.random_var.get() else "normal")

    def reset(self):
        for (group, key), (var, base, _) in self.vars.items():
            var.set(self._fmt(base))

    def values(self):
        """(wan, chroma, seed) lus ; ValueError avec un message clair si un champ est invalide."""
        out = {"wan": {}, "chroma": {}}
        names = {"steps": "Steps", "guidance_scale": "CFG", "shift": "Shift"}
        for (group, key), (var, base, labels) in self.vars.items():
            text = var.get().strip().replace(",", ".")
            if key == "video_quality":
                value = next((k for k, label in labels.items() if label == text), None)
                if value is None:
                    raise ValueError("Qualité vidéo inconnue.")
            elif key in ("sampler", "scheduler"):
                value = text
            else:
                try:
                    value = int(float(text)) if key == "steps" else float(text)
                except ValueError:
                    raise ValueError(f"{names[key]} ({'Wan' if group == 'wan' else 'Chroma'}) : nombre attendu.") \
                        from None
                if key == "steps" and not 1 <= value <= 100 or key == "guidance_scale" and not 0 < value <= 30 \
                        or key == "shift" and not 0 <= value <= 50:
                    raise ValueError(f"{names[key]} ({'Wan' if group == 'wan' else 'Chroma'}) : valeur hors limites.")
            out[group][key] = value
        seed = None
        if not self.random_var.get():
            try:
                seed = int(self.seed_var.get().strip()) % (2 ** 32)
            except ValueError:
                raise ValueError("Seed : nombre entier attendu (ou cochez « Aléatoire »).") from None
        return out["wan"], out["chroma"], seed

    def ok(self):
        try:
            wan, chroma, seed = self.values()
        except ValueError as e:
            self.error.configure(text=str(e))
            return
        self.grab_release()
        self.destroy()
        self.win.apply_settings(wan, chroma, seed, self.keep_var.get())


def close_app_quietly(app):
    """Ferme l'App d'Emaki invisible sans enregistrer ses réglages (Emaki peut être ouvert à côté)."""
    for name in ("t2i", "i2i", "s2v", "sequence_tab"):
        tab = getattr(app, name, None)
        if tab is not None:
            tab.cancel_event.set()
    try:
        app.cancel_event.set()
        app.player.stop()
        app.after_cancel(app._poll_job)
    except Exception:
        pass
    try:
        app.destroy()
    except tk.TclError:
        pass


def open_window(app):
    """Depuis Emaki (onglet ⑦) : la fenêtre déjà ouverte revient devant, sinon elle s'ouvre."""
    win = getattr(app, "storyboard_window", None)
    if win is not None and win.winfo_exists():
        win.deiconify()
        win.lift()
        win.focus_force()
        return win
    return StoryboardWindow(app)


def run_standalone(app):
    """Storyboard.bat : Emaki chargé sans sa fenêtre, seule la fenêtre du storyboard est montrée."""
    app.withdraw()
    win = StoryboardWindow(app, standalone=True)
    win.focus_force()
    return win
