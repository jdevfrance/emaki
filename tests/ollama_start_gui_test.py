"""Corriger avec Ollama arrêté : Emaki le lance, la fenêtre l'annonce, l'onglet ✍ passe à « Prêt »."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys as _sys
_sys_exe, _fake = _sys.executable, _os.path.join(_TESTS, "fake_ollama.py")
import os, sys, socket, stat, tempfile, subprocess
from pathlib import Path
s = socket.socket(); s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]; s.close()
bindir = Path(tempfile.mkdtemp()); exe = bindir / "ollama"
exe.write_text(f"#!/bin/sh\nsleep 1\nFAKE_PORT={PORT} exec {_sys_exe} {_fake}\n"); exe.chmod(0o755)
os.environ["PATH"] = f"{bindir}:{os.environ['PATH']}"
sys.argv = ["x", f"127.0.0.1:{PORT}"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{PORT}"
gui_app.messagebox.showerror = lambda *a, **k: None
gui_app.messagebox.showinfo = lambda *a, **k: None
app = gui_app.App(); t2i = app.t2i; R = []; STATUS = []
def ok(n, c): R.append((n, bool(c)))
def s1():
    ok("au départ : « Ollama arrêté : il sera lancé à la première demande » (onglet ✍)", "sera lancé" in app.prompt_ia.ollama_status.cget("text"))
    t2i.prompt.delete("1.0", "end"); t2i.prompt.insert("1.0", "homme nu, plage")
    t2i._correct_prompt()
    d = app.correction_dialog
    orig = d._status
    d._status = lambda text, *a, **k: (STATUS.append(text), orig(text, *a, **k))[1]
    app.after(6000, s2)
def s2():
    d = app.correction_dialog
    ok("fenêtre : lancement d'Ollama annoncé", any("lancement d'Ollama" in t for t in STATUS))
    ok("fenêtre : Ollama lancé, correction faite", any(t.startswith("Ollama lancé") for t in STATUS) and d.after_text.get("1.0", "end").strip().startswith("A color photograph"))
    app.after(1500, s3)
def s3():
    ok("onglet ✍ : état remis à jour (Prêt)", "Prêt" in app.prompt_ia.ollama_status.cget("text"))
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app.correction_dialog._close(); app._on_close()
app.after(1500, s1); app.mainloop()
