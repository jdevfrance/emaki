"""Fenêtres d'Emaki centrées sur l'écran : préférences, dialogues, éditeurs."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.askyesno = lambda *a, **k: True
gui_app.messagebox.showinfo = lambda *a, **k: None
from PIL import Image
import centering, paste_editor, mask_editor
R = []
def ok(n, c): R.append((n, bool(c)))
app = gui_app.App()
SW, SH = app.winfo_screenwidth(), app.winfo_screenheight()
def centred(win, name, tol=3):
    win.update()
    x, y, w, h = win.winfo_rootx(), win.winfo_rooty(), win.winfo_width(), win.winfo_height()
    ax, ay, aw, ah = centering.screen_area(win)
    cx, cy = x + w / 2, y + h / 2
    ok(f"{name} : centre ({cx:.0f}, {cy:.0f}) ≈ écran ({ax + aw / 2:.0f}, {ay + ah / 2:.0f}), taille {w}×{h}",
       abs(cx - (ax + aw / 2)) <= tol and abs(cy - (ay + ah / 2)) <= tol and x >= 0 and y >= 0 and x + w <= SW and y + h <= SH)
def s1():
    app.update()
    win = app.open_preferences("t2i"); centred(win, "Préférences")
    win.close()
    # dialogue modal (show_modal) : fenêtre Vider les onglets
    import tkinter as tk
    d, body = gui_app.modal(app, "Test")
    tk.Label(body, text="x" * 60).pack(); gui_app.show_modal(d, app); centred(d, "Dialogue modal (show_modal)")
    d.grab_release(); d.destroy()
    # éditeur de collage (hors Windows : pas de « zoomed » -> 1400×900 centré, réduit à l'écran)
    ed = paste_editor.PasteEditor(app, Image.new("RGB", (800, 600)), Image.new("RGBA", (200, 300), (255, 0, 0, 255)))
    centred(ed, "Éditeur de collage")
    ed.grab_release(); ed.destroy()
    me = mask_editor.MaskEditor(app, Image.new("RGB", (800, 600)))
    centred(me, "Éditeur de masque")
    me.grab_release(); me.destroy()
    # fenêtre plus grande que l'écran : réduite pour tenir
    t = tk.Toplevel(app); x, y, w, h = centering.center_window(t, 5000, 3000); t.update()
    ok(f"fenêtre trop grande réduite à l'écran ({w}×{h})", w <= SW - 40 + 1 and h <= SH - 40 + 1)
    centred(t, "Fenêtre trop grande")
    t.destroy()
    # fenêtre principale non agrandie : écran principal
    ok("écran retenu : celui de la fenêtre principale agrandie", centering.screen_area(tk.Toplevel(app))[2:] == (min(app.winfo_width(), SW), min(app.winfo_height(), SH)))
    # fenêtre principale ni agrandie ni plein écran : écran entier
    real_attr, real_state = app.attributes, app.state
    app.attributes = lambda *a: 0 if a == ("-fullscreen",) else real_attr(*a)
    app.state = lambda *a: "normal" if not a else real_state(*a)
    ok("fenêtre principale normale : centre de l'écran", centering.screen_area(tk.Toplevel(app)) == (0, 0, SW, SH))
    app.attributes, app.state = real_attr, real_state
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s1); app.mainloop()
