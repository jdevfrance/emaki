"""Éditeur de masque pour la retouche par zone (onglet Image → Image) : zoom, pinceau, gomme, polygone,
baguette magique, annuler, inverser, agrandir / réduire. Le masque est une image PIL « L » à la taille de l'image
(255 = zone à redessiner).

Commandes : molette = zoom (centré sur la souris) · clic droit / clic molette glissé ou Espace + glisser =
déplacer la vue · B pinceau · E gomme · P polygone · W baguette · [ ] taille du pinceau · Ctrl+Z annuler ·
F ajuster à la fenêtre · 1 = 100 %. Polygone : clic = point, double-clic / Entrée / clic sur le 1er point =
fermer, Retour arrière = retirer le dernier point, Échap = abandonner. Maj + clic = ajouter, Ctrl + clic =
retirer (polygone et baguette).
"""

import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageTk
from scipy import ndimage

from centering import center_window

TOOLS = {"brush": "Pinceau", "eraser": "Gomme", "polygon": "Polygone", "wand": "Baguette magique"}
OVERLAY_RGB = (255, 40, 60)
OVERLAY_ALPHA = 0.5
UNDO_LIMIT = 40


def magic_wand(image_array, x, y, tolerance):
    """Zone contiguë au pixel (x, y) dont la couleur est à moins de `tolerance` (0-100) de celle du voisinage
    cliqué. `image_array` : image légèrement adoucie (le grain et les plis du tissu ne coupent pas la zone) ;
    les petits trous de la zone sont bouchés."""
    seed = image_array[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3).mean(axis=0)
    distance = np.abs(image_array.astype(np.float32) - seed).max(axis=2)
    similar = distance <= tolerance * 2.55
    labels, _ = ndimage.label(similar)
    region = labels == labels[y, x]
    region = ndimage.binary_closing(region, iterations=2)
    return ndimage.binary_fill_holes(region)


class MaskEditor(tk.Toplevel):
    def __init__(self, parent, image, mask=None, feather=16, on_done=None, colors=None):
        super().__init__(parent)
        colors = colors or {}
        self.bg = colors.get("PLAYER_BG", "#141517")
        self.accent = colors.get("ACCENT", "#3b82f6")
        self.title("Masque — retouche par zone")
        self.configure(bg=colors.get("BG", "#1e1f22"))
        self.transient(parent.winfo_toplevel())
        try:
            self.state("zoomed")
        except tk.TclError:   # sans plein écran fenêtré (hors Windows) : centrée sur l'écran
            center_window(self, 1400, 900)
        self.image = image.convert("RGB")
        self.array = np.asarray(self.image.filter(ImageFilter.GaussianBlur(2)))  # pour la baguette magique
        self.mask = mask.convert("L").resize(self.image.size) if mask is not None else Image.new("L", self.image.size, 0)
        self.red = Image.blend(self.image, Image.new("RGB", self.image.size, OVERLAY_RGB), OVERLAY_ALPHA)
        self.on_done = on_done
        self.undo_stack = []
        self.zoom, self.ox, self.oy = 1.0, 0.0, 0.0   # ox, oy : coordonnées image du coin haut-gauche de la vue
        self.polygon = []
        self.last_point = None
        self._render_job = None
        self._pan = None
        self._space = False
        self.tool = tk.StringVar(value="brush")
        self.mode = tk.StringVar(value="add")
        self.size = tk.IntVar(value=max(8, min(self.image.size) // 20))
        self.tolerance = tk.IntVar(value=18)
        self.feather = tk.IntVar(value=feather)
        self.show_mask = tk.BooleanVar(value=True)
        self._build()
        self._bind_events()
        self.after(80, self.fit)
        self.grab_set()
        self.focus_force()

    # ------------------------------------------------------------------ UI
    def _build(self):
        bar = ttk.Frame(self, style="Card.TFrame", padding=(12, 8))
        bar.pack(fill="x")
        ttk.Label(bar, text="Outil", style="Muted.TLabel").pack(side="left")
        for key, label in TOOLS.items():
            ttk.Radiobutton(bar, text=label, value=key, variable=self.tool, command=self._tool_changed,
                            style="Toolbutton").pack(side="left", padx=(6, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(bar, text="Mode", style="Muted.TLabel").pack(side="left")
        for key, label in (("add", "Ajouter"), ("remove", "Retirer")):
            ttk.Radiobutton(bar, text=label, value=key, variable=self.mode, style="Toolbutton").pack(
                side="left", padx=(6, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(bar, text="Taille", style="Muted.TLabel").pack(side="left")
        ttk.Scale(bar, from_=2, to=max(40, min(self.image.size) // 4), variable=self.size, length=130,
                  command=lambda v: self._update_labels()).pack(side="left", padx=6)
        self.size_label = ttk.Label(bar, text="", style="Muted.TLabel", width=6)
        self.size_label.pack(side="left")
        ttk.Label(bar, text="Tolérance", style="Muted.TLabel").pack(side="left", padx=(10, 0))
        ttk.Scale(bar, from_=1, to=60, variable=self.tolerance, length=110,
                  command=lambda v: self._update_labels()).pack(side="left", padx=6)
        self.tol_label = ttk.Label(bar, text="", style="Muted.TLabel", width=4)
        self.tol_label.pack(side="left")

        bar2 = ttk.Frame(self, style="Card.TFrame", padding=(12, 0, 12, 8))
        bar2.pack(fill="x")
        for text, command in (("Annuler (Ctrl+Z)", self.undo), ("Inverser", self.invert), ("Agrandir +", lambda: self.grow(8)),
                              ("Réduire −", lambda: self.grow(-8)), ("Boucher les trous", self.fill_holes),
                              ("Tout effacer", self.clear),
                              ("Ajuster à la fenêtre", self.fit), ("100 %", lambda: self.set_zoom(1.0))):
            ttk.Button(bar2, text=text, command=command).pack(side="left", padx=(0, 6))
        ttk.Checkbutton(bar2, text="Voir le masque", variable=self.show_mask, command=self.render).pack(
            side="left", padx=(10, 0))
        self.zoom_label = ttk.Label(bar2, text="", style="Muted.TLabel")
        self.zoom_label.pack(side="right")

        self.canvas = tk.Canvas(self, bg=self.bg, highlightthickness=0, cursor="none")
        self.canvas.pack(fill="both", expand=True)
        self.photo_item = self.canvas.create_image(0, 0, anchor="nw")
        self.cursor_item = self.canvas.create_oval(0, 0, 0, 0, outline="white", width=1)
        self.cursor_item2 = self.canvas.create_oval(0, 0, 0, 0, outline="black", width=1, dash=(3, 3))
        self.poly_item = self.canvas.create_line(0, 0, 0, 0, fill=self.accent, width=2)
        self.canvas.itemconfigure(self.poly_item, state="hidden")

        foot = ttk.Frame(self, style="Card.TFrame", padding=(12, 8))
        foot.pack(fill="x")
        ttk.Label(foot, text="Fondu des bords", style="Muted.TLabel").pack(side="left")
        ttk.Scale(foot, from_=0, to=64, variable=self.feather, length=160,
                  command=lambda v: self._update_labels()).pack(side="left", padx=6)
        self.feather_label = ttk.Label(foot, text="", style="Muted.TLabel", width=6)
        self.feather_label.pack(side="left")
        self.coverage = ttk.Label(foot, text="", style="Muted.TLabel")
        self.coverage.pack(side="left", padx=(16, 0))
        self.hint = ttk.Label(foot, text="", style="Muted.TLabel")
        self.hint.pack(side="left", padx=(16, 0))
        ttk.Button(foot, text="Valider le masque", style="Accent.TButton", command=self.validate).pack(side="right")
        ttk.Button(foot, text="Annuler", command=self.destroy).pack(side="right", padx=8)
        self._tool_changed()

    def _bind_events(self):
        c = self.canvas
        c.bind("<Configure>", lambda e: self.render())
        c.bind("<MouseWheel>", self._on_wheel)
        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<Double-Button-1>", lambda e: self._close_polygon() if self.tool.get() == "polygon" else None)
        for button in (2, 3):
            c.bind(f"<ButtonPress-{button}>", self._pan_start)
            c.bind(f"<B{button}-Motion>", self._pan_move)
        c.bind("<Motion>", self._on_motion)
        c.bind("<Leave>", lambda e: self._hide_cursor())
        self.bind("<KeyPress-space>", lambda e: setattr(self, "_space", True))
        self.bind("<KeyRelease-space>", lambda e: setattr(self, "_space", False))
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Return>", lambda e: self._close_polygon())
        self.bind("<BackSpace>", lambda e: self._polygon_back())
        self.bind("<Escape>", lambda e: self._cancel_polygon())
        for key, tool in (("b", "brush"), ("e", "eraser"), ("p", "polygon"), ("w", "wand")):
            self.bind(f"<KeyPress-{key}>", lambda e, t=tool: (self.tool.set(t), self._tool_changed()))
        self.bind("<bracketleft>", lambda e: self._resize_brush(0.8))
        self.bind("<bracketright>", lambda e: self._resize_brush(1.25))
        self.bind("<KeyPress-f>", lambda e: self.fit())
        self.bind("<KeyPress-1>", lambda e: self.set_zoom(1.0))

    def _tool_changed(self):
        hints = {"brush": "Peindre la zone à redessiner · [ ] taille · clic droit glissé : déplacer la vue",
                 "eraser": "Effacer du masque · [ ] taille",
                 "polygon": "Clic : point · double-clic / Entrée : fermer · Retour arrière : dernier point · "
                            "Échap : abandonner",
                 "wand": "Clic : zone de couleur proche (tolérance) · Maj+clic ajouter · Ctrl+clic retirer"}
        self.hint.configure(text=hints[self.tool.get()])
        self._cancel_polygon()
        self._update_labels()

    def _update_labels(self):
        self.size_label.configure(text=f"{int(self.size.get())} px")
        self.tol_label.configure(text=f"{int(self.tolerance.get())}")
        self.feather_label.configure(text=f"{int(self.feather.get())} px")
        self.zoom_label.configure(text=f"zoom {self.zoom * 100:.0f} %  ·  {self.image.width}×{self.image.height}")
        covered = np.asarray(self.mask).mean() / 255 * 100
        self.coverage.configure(text=f"masque : {covered:.1f} % de l'image")

    # ---------------------------------------------------------- affichage
    def to_image(self, cx, cy):
        return self.ox + cx / self.zoom, self.oy + cy / self.zoom

    def to_canvas(self, ix, iy):
        return (ix - self.ox) * self.zoom, (iy - self.oy) * self.zoom

    def fit(self):
        w, h = max(self.canvas.winfo_width(), 100), max(self.canvas.winfo_height(), 100)
        self.zoom = min(w / self.image.width, h / self.image.height) * 0.97
        self.ox = (self.image.width - w / self.zoom) / 2
        self.oy = (self.image.height - h / self.zoom) / 2
        self.render()

    def set_zoom(self, zoom, cx=None, cy=None):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        cx = w / 2 if cx is None else cx
        cy = h / 2 if cy is None else cy
        ix, iy = self.to_image(cx, cy)
        self.zoom = max(0.1, min(16.0, zoom))
        self.ox, self.oy = ix - cx / self.zoom, iy - cy / self.zoom
        self.render()

    def schedule_render(self):
        if self._render_job is None:
            self._render_job = self.after(16, self.render)

    def render(self):
        self._render_job = None
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 2 or h < 2:
            return
        # Partie visible de l'image (bornée), agrandie à la taille de la vue : rapide même très zoomé.
        x0, y0 = max(0, int(self.ox)), max(0, int(self.oy))
        x1 = min(self.image.width, int(np.ceil(self.ox + w / self.zoom)) + 1)
        y1 = min(self.image.height, int(np.ceil(self.oy + h / self.zoom)) + 1)
        if x1 <= x0 or y1 <= y0:
            self.canvas.itemconfigure(self.photo_item, image="")
            return
        box = (x0, y0, x1, y1)
        crop = self.image.crop(box)
        if self.show_mask.get():
            crop = Image.composite(self.red.crop(box), crop, self.mask.crop(box))
        size = (max(1, round((x1 - x0) * self.zoom)), max(1, round((y1 - y0) * self.zoom)))
        resample = Image.Resampling.NEAREST if self.zoom >= 2 else Image.Resampling.BILINEAR
        self._photo = ImageTk.PhotoImage(crop.resize(size, resample))
        cx, cy = self.to_canvas(x0, y0)
        self.canvas.coords(self.photo_item, round(cx), round(cy))
        self.canvas.itemconfigure(self.photo_item, image=self._photo)
        self._draw_polygon()
        self._update_labels()

    # ------------------------------------------------------------- souris
    def _on_wheel(self, event):
        self.set_zoom(self.zoom * (1.25 if event.delta > 0 else 0.8), event.x, event.y)

    def _pan_start(self, event):
        self._pan = (event.x, event.y, self.ox, self.oy)

    def _pan_move(self, event):
        if self._pan:
            x, y, ox, oy = self._pan
            self.ox, self.oy = ox - (event.x - x) / self.zoom, oy - (event.y - y) / self.zoom
            self.schedule_render()

    def _modifier_mode(self, event):
        if event.state & 0x0001:  # Maj
            return "add"
        if event.state & 0x0004:  # Ctrl
            return "remove"
        return self.mode.get()

    def _on_press(self, event):
        if self._space:
            self._pan_start(event)
            return
        tool = self.tool.get()
        ix, iy = self.to_image(event.x, event.y)
        if tool in ("brush", "eraser"):
            self._push_undo()
            self.last_point = (ix, iy)
            self._paint(ix, iy, ix, iy)
        elif tool == "polygon":
            if len(self.polygon) >= 3:
                fx, fy = self.to_canvas(*self.polygon[0])
                if abs(fx - event.x) < 10 and abs(fy - event.y) < 10:
                    self._close_polygon(self._modifier_mode(event))
                    return
            self.polygon_mode = self._modifier_mode(event)
            self.polygon.append((ix, iy))
            self._draw_polygon()
        elif tool == "wand":
            x, y = int(ix), int(iy)
            if 0 <= x < self.image.width and 0 <= y < self.image.height:
                self._push_undo()
                region = Image.fromarray((magic_wand(self.array, x, y, self.tolerance.get()) * 255).astype(np.uint8))
                self._apply_region(region, self._modifier_mode(event))

    def _on_drag(self, event):
        if self._space or (self._pan and self.tool.get() not in ("brush", "eraser")):
            self._pan_move(event)
            return
        self._on_motion(event)
        if self.tool.get() in ("brush", "eraser") and self.last_point:
            ix, iy = self.to_image(event.x, event.y)
            self._paint(*self.last_point, ix, iy)
            self.last_point = (ix, iy)

    def _on_release(self, event):
        self.last_point = None
        self._pan = None

    def _on_motion(self, event):
        if self.tool.get() in ("brush", "eraser"):
            r = self.size.get() * self.zoom / 2
            for item in (self.cursor_item, self.cursor_item2):
                self.canvas.coords(item, event.x - r, event.y - r, event.x + r, event.y + r)
                self.canvas.itemconfigure(item, state="normal")
            self.canvas.configure(cursor="none")
        else:
            self._hide_cursor()
            self.canvas.configure(cursor="crosshair")
        if self.tool.get() == "polygon" and self.polygon:
            self._draw_polygon(event.x, event.y)

    def _hide_cursor(self):
        for item in (self.cursor_item, self.cursor_item2):
            self.canvas.itemconfigure(item, state="hidden")

    def _resize_brush(self, factor):
        self.size.set(max(2, min(600, round(self.size.get() * factor))))
        self._update_labels()

    # ------------------------------------------------------------- édition
    def _push_undo(self):
        self.undo_stack.append(self.mask.copy())
        del self.undo_stack[:-UNDO_LIMIT]

    def undo(self):
        if self.undo_stack:
            self.mask = self.undo_stack.pop()
            self.render()

    def _paint(self, x0, y0, x1, y1):
        value = 0 if self.tool.get() == "eraser" else 255
        d = ImageDraw.Draw(self.mask)
        r = self.size.get() / 2
        d.line((x0, y0, x1, y1), fill=value, width=max(1, int(self.size.get())))
        for x, y in ((x0, y0), (x1, y1)):
            d.ellipse((x - r, y - r, x + r, y + r), fill=value)
        self.schedule_render()

    def _apply_region(self, region, mode):
        self.mask = (ImageChops.lighter(self.mask, region) if mode == "add"
                     else ImageChops.subtract(self.mask, region))
        self.render()

    def _draw_polygon(self, mx=None, my=None):
        if not self.polygon:
            self.canvas.itemconfigure(self.poly_item, state="hidden")
            return
        points = [c for p in self.polygon for c in self.to_canvas(*p)]
        if mx is not None:
            points += [mx, my]
        if len(points) < 4:
            points += points[:2]
        self.canvas.coords(self.poly_item, *points)
        self.canvas.itemconfigure(self.poly_item, state="normal")
        self.canvas.tag_raise(self.poly_item)

    def _close_polygon(self, mode=None):
        if len(self.polygon) >= 3:
            self._push_undo()
            region = Image.new("L", self.image.size, 0)
            ImageDraw.Draw(region).polygon(self.polygon, fill=255)
            self._apply_region(region, mode or getattr(self, "polygon_mode", self.mode.get()))
        self._cancel_polygon()

    def _polygon_back(self):
        if self.polygon:
            self.polygon.pop()
            self._draw_polygon()

    def _cancel_polygon(self):
        self.polygon = []
        self._draw_polygon()

    def invert(self):
        self._push_undo()
        self.mask = ImageChops.invert(self.mask)
        self.render()

    def grow(self, pixels):
        self._push_undo()
        size = abs(pixels) * 2 + 1
        self.mask = self.mask.filter(ImageFilter.MaxFilter(size) if pixels > 0 else ImageFilter.MinFilter(size))
        self.render()

    def fill_holes(self):
        """Comble les trous entourés par le masque (oubliés au pinceau ou par la baguette)."""
        self._push_undo()
        filled = ndimage.binary_fill_holes(np.asarray(self.mask) > 127)
        self.mask = ImageChops.lighter(self.mask, Image.fromarray((filled * 255).astype(np.uint8)))
        self.render()

    def clear(self):
        self._push_undo()
        self.mask = Image.new("L", self.image.size, 0)
        self.render()

    def validate(self):
        if self.on_done:
            self.on_done(self.mask if self.mask.getbbox() else None, int(self.feather.get()))
        self.destroy()
