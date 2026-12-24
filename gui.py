"""Emaki 絵巻 — lanceur : affiche tout de suite un splash screen animé pendant le chargement de PyTorch / diffusers,
puis ouvre l'interface (gui_app.py).

Lancement : Emaki.lnk ou Emaki.bat  (ou .venv\\Scripts\\pythonw.exe gui.py)
Storyboard seul : Storyboard.bat  (gui.py --storyboard)
"""

import importlib
import os
import math
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent

SPLASH_THEMES = {  # mêmes teintes que les palettes de gui_app.py
    "dark": dict(BG="#2b2d31", BORDER="#3c3f45", TEXT="#e8e8e8", MUTED="#9a9ca0", ACCENT="#3b82f6",
                 TRACK="#2a3a55"),
    "light": dict(BG="#ffffff", BORDER="#e3e7ee", TEXT="#1f2937", MUTED="#6b7280", ACCENT="#2563eb",
                  TRACK="#e8effd"),
}


def _saved_theme():
    """Thème enregistré par l'interface (sombre par défaut), lu sans charger les modules lourds."""
    try:
        import json

        from user_data import SETTINGS_FILE  # léger : chemins seulement
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8")).get("theme", "dark")
    except (OSError, ValueError, AttributeError):
        return "dark"


globals().update(SPLASH_THEMES.get(_saved_theme(), SPLASH_THEMES["dark"]))

# (module à importer, message affiché) : les modules lourds sont chargés ici, en arrière-plan.
LOADING_STEPS = [
    ("PIL.ImageTk", "Chargement des bibliothèques d'images…"),
    ("torch", "Chargement de PyTorch et CUDA…"),
    ("transformers", "Chargement de transformers…"),
    ("diffusers", "Chargement de diffusers…"),
    ("wan_aio", "Préparation du moteur Wan…"),
    ("chroma_t2i", "Préparation du moteur Chroma…"),
    ("s2v", "Préparation du moteur son → vidéo…"),
    ("gui_app", "Construction de l'interface…"),
]


class Splash(tk.Tk):
    WIDTH, HEIGHT = 480, 300

    def __init__(self):
        super().__init__()
        self.overrideredirect(True)
        self.configure(bg=BORDER)
        x = (self.winfo_screenwidth() - self.WIDTH) // 2
        y = (self.winfo_screenheight() - self.HEIGHT) // 2
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")
        self.attributes("-topmost", True)

        card = tk.Frame(self, bg=BG)
        card.place(x=1, y=1, width=self.WIDTH - 2, height=self.HEIGHT - 2)

        self.canvas = tk.Canvas(card, width=72, height=72, bg=BG, highlightthickness=0)
        self.canvas.pack(pady=(34, 14))
        self.canvas.create_oval(8, 8, 64, 64, outline=TRACK, width=6)
        self.arc = self.canvas.create_arc(8, 8, 64, 64, start=90, extent=100, style="arc", outline=ACCENT,
                                          width=6)

        tk.Label(card, text="Emaki  絵巻", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 20)).pack()
        tk.Label(card, text="Texte → Image → Vidéo · 100 % local", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack()
        try:
            import version  # léger : aucune dépendance

            tk.Label(card, text=f"version {version.label()}", bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(pady=(2, 0))
        except Exception:
            pass
        self.status = tk.Label(card, text="Démarrage…", bg=BG, fg=MUTED, font=("Segoe UI", 9))
        self.status.pack(pady=(22, 8))

        self.bar = tk.Canvas(card, width=300, height=4, bg=TRACK, highlightthickness=0)
        self.bar.pack()
        self.fill = self.bar.create_rectangle(0, 0, 0, 4, fill=ACCENT, width=0)

        self.message = "Démarrage…"
        self.fraction = 0.0
        self.shown_fraction = 0.0
        self.done = False
        self.error = None
        self._t0 = time.perf_counter()
        self._animate()

    def _animate(self):
        t = time.perf_counter() - self._t0
        # Arc qui tourne en changeant de longueur (style "spinner" web).
        start = (90 - t * 300) % 360
        extent = 60 + 200 * (0.5 + 0.5 * math.sin(t * 3.2))
        self.canvas.itemconfigure(self.arc, start=start, extent=extent)
        # Barre de progression lissée vers l'étape en cours.
        self.shown_fraction += (self.fraction - self.shown_fraction) * 0.12
        self.bar.coords(self.fill, 0, 0, 300 * self.shown_fraction, 4)
        self.status.configure(text=self.message)
        if self.error:
            self._fail()
            return
        if self.done and self.shown_fraction > 0.97:
            self.quit()
            return
        self.after(16, self._animate)

    def _fail(self):
        self.withdraw()
        messagebox.showerror("Démarrage impossible", self.error)
        self.quit()

    def load(self):
        """Thread de chargement : importe les modules lourds étape par étape."""
        try:
            sys.path.insert(0, str(ROOT))
            for i, (module, message) in enumerate(LOADING_STEPS):
                self.message = message
                self.fraction = (i + 0.5) / len(LOADING_STEPS)
                importlib.import_module(module)
            self.message = "Prêt"
            self.fraction = 1.0
            self.done = True
        except Exception:
            traceback.print_exc()
            self.error = "Le chargement a échoué :\n\n" + traceback.format_exc(limit=3)


def quiet_child_errors():
    """Pas de fenêtre d'erreur système bloquante pour les programmes lancés par Emaki (ex. ptxas.exe de Triton
    quand la mémoire manque) : l'échec remonte comme une erreur Python, gérée par le logiciel (repli sur la
    version non compilée). Le mode d'erreur est hérité par les processus enfants."""
    if os.name == "nt":
        try:
            import ctypes

            SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX = 0x0001, 0x0002
            ctypes.windll.kernel32.SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX)
        except Exception:
            pass


def hide_child_consoles():
    """Sans console (pythonw.exe), chaque programme en ligne de commande lancé par Triton / torch.compile
    (ptxas.exe, compilateur C, processus de compilation) ouvrirait sa propre fenêtre Windows Terminal : on les
    fait tous démarrer sans fenêtre. Leurs propres sous-programmes héritent de cette console invisible."""
    if os.name != "nt":
        return
    import subprocess

    original_init = subprocess.Popen.__init__
    if getattr(original_init, "_emaki_no_window", False):
        return

    def init(self, *args, **kwargs):
        flags = kwargs.get("creationflags", 0)
        if not flags & (subprocess.CREATE_NEW_CONSOLE | subprocess.DETACHED_PROCESS):
            kwargs["creationflags"] = flags | subprocess.CREATE_NO_WINDOW
        original_init(self, *args, **kwargs)

    init._emaki_no_window = True
    subprocess.Popen.__init__ = init


def prepare_windowless_process():
    """Réglages pour un lancement sans console : sous-programmes invisibles, pas de fenêtre d'erreur système."""
    hide_child_consoles()
    quiet_child_errors()


def offer_export():
    """Avant le chargement de l'interface : proposer d'exporter vers %USERPROFILE%\\emaki.data les données
    personnelles encore rangées dans le dossier du programme (voir user_data.py)."""
    try:
        import user_data

        items = user_data.pending()
        if items:
            user_data.run_export_dialog(items, colors=dict(BG=BG, TEXT=TEXT, MUTED=MUTED, ACCENT=ACCENT,
                                                           BORDER=BORDER))
    except Exception:
        traceback.print_exc()   # jamais bloquant : Emaki démarre avec les données à leur place actuelle


def main():
    # Sous pythonw.exe il n'y a pas de console : les sorties des bibliothèques vont dans un fichier.
    if sys.stdout is None or sys.stderr is None:
        sys.stdout = sys.stderr = open(ROOT / "gui.log", "a", encoding="utf-8", buffering=1)
    prepare_windowless_process()
    offer_export()

    splash = Splash()
    threading.Thread(target=splash.load, daemon=True).start()
    splash.mainloop()
    ok = splash.done and not splash.error
    splash.destroy()
    if not ok:
        sys.exit(1)

    import gui_app  # déjà importé par le thread : instantané

    app = gui_app.App()
    if "--storyboard" in sys.argv:   # Storyboard.bat : seulement la fenêtre du storyboard
        import storyboard_app

        storyboard_app.run_standalone(app)
    app.mainloop()


if __name__ == "__main__":
    main()
