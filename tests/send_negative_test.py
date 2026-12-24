import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
gui_app.messagebox.askyesno = lambda *a, **k: True
gui_app.messagebox.showinfo = lambda *a, **k: None
app = gui_app.App(); R = []; ia = app.prompt_ia; t2i = app.t2i
def ok(n, c): R.append((n, bool(c)))
def setw(w, text):
    w.delete("1.0", "end"); w.insert("1.0", text)
def s1():
    ia.recommended_var.set(False)
    setw(t2i.prompt, "ancien prompt"); setw(t2i.negative, "blurry, watermark")
    ia.raw_var.set(True); ia._update_raw_mode()
    setw(ia.prompt, "A black and white photograph of a man."); setw(ia.negative, "")
    ia._send(False)
    ok("mode brut (pas de négatif) : prompt envoyé", t2i.prompt.get("1.0", "end").strip() == "A black and white photograph of a man.")
    ok("mode brut : négatif de ② gardé", t2i.negative.get("1.0", "end").strip() == "blurry, watermark")
    ok("statut : négatif gardé", "négatif est gardé" in ia.status.cget("text"))
    t2i.negative.edit_undo() if False else None
    ia.raw_var.set(False); ia._update_raw_mode()
    setw(ia.prompt, "A photograph of two men."); setw(ia.negative, "illustration, extra people")
    ia._send(False)
    ok("négatif écrit par le modèle : il remplace celui de ②", t2i.negative.get("1.0", "end").strip() == "illustration, extra people")
    ok("statut : avec le négatif", "avec le négatif" in ia.status.cget("text"))
    setw(ia.prompt, "A photograph of a woman."); setw(ia.negative, "   \n ")
    ia._send(False)
    ok("négatif vide (espaces) : celui de ② gardé", t2i.negative.get("1.0", "end").strip() == "illustration, extra people")
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1200, s1); app.mainloop()
