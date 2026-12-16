"""Place les fenêtres d'Emaki (préférences, dialogues, éditeurs…) au centre de l'écran.

Écran retenu : celui de la fenêtre principale quand elle est agrandie (plein écran fenêtré ou plein écran : son
cadre est l'écran où elle se trouve, même sur un second moniteur), sinon l'écran principal. Une fenêtre plus
grande que l'écran est réduite pour y tenir. Pas de saut visible : une fenêtre pas encore affichée est placée
avant sa première apparition.
"""
import tkinter as tk

MARGIN = 40   # place laissée autour d'une fenêtre trop grande (barre des tâches, bords)


def screen_area(win):
    """(x, y, largeur, hauteur) de l'écran où centrer `win`."""
    try:
        main = win.nametowidget(".")   # fenêtre principale
        zoomed = str(main.state()) == "zoomed" or str(main.attributes("-fullscreen")) in ("1", "true", "True")
    except (tk.TclError, KeyError):
        main, zoomed = None, False
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    if main is not None and main is not win and zoomed and main.winfo_ismapped() and main.winfo_width() > 200:
        # cadre de la fenêtre agrandie (écran où elle est), jamais plus grand qu'un écran
        return main.winfo_rootx(), main.winfo_rooty(), min(main.winfo_width(), sw), min(main.winfo_height(), sh)
    return 0, 0, sw, sh


def center_window(win, width=None, height=None):
    """Centre `win` sur l'écran (taille donnée, ou celle que demande son contenu). Renvoie (x, y, l, h)."""
    hidden = not win.winfo_ismapped()
    if hidden:
        try:
            win.withdraw()   # calcul de la taille sans l'afficher à sa place par défaut
        except tk.TclError:
            hidden = False
    win.update_idletasks()
    w = int(width or max(win.winfo_reqwidth(), win.winfo_width() if not hidden else 0))
    h = int(height or max(win.winfo_reqheight(), win.winfo_height() if not hidden else 0))
    ax, ay, aw, ah = screen_area(win)
    w, h = min(w, max(aw - MARGIN, 200)), min(h, max(ah - MARGIN, 150))
    x = ax + max(0, (aw - w) // 2)
    y = ay + max(0, (ah - h) // 2)
    if width or height:
        win.geometry(f"{w}x{h}+{x}+{y}")
    else:
        win.geometry(f"+{x}+{y}")
    if hidden:
        win.deiconify()
    return x, y, w, h
