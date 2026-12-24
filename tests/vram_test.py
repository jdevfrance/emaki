import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import chroma_t2i, sdxl_i2i, face_swap_engine, detourage, prompt_ia
ERR = []
gui_app.messagebox.showerror = lambda *a, **k: ERR.append(a[1])
open("/tmp/fake_loaded.txt", "w").write("nouvelle-12b:latest\n")
app = gui_app.App(); R = []
def ok(n, c): R.append((n, bool(c)))
def fill():
    chroma_t2i._cache["pipe"] = ("k", object()); sdxl_i2i._cache["pipe"] = object()
    face_swap_engine._models["swapper"] = object(); detourage._session_cache["k"] = object()
def unloaded():
    try: return open("/tmp/fake_unloaded.txt").read().split()
    except OSError: return []
def s1():
    ia = app.prompt_ia
    ok("rien à libérer → liste vide", gui_app.release_gpu_models() == [])
    fill()
    ok("tout libéré, noms renvoyés", gui_app.release_gpu_models() == ["Chroma", "SDXL", "face swap", "détourage"]
       and not chroma_t2i._cache and not sdxl_i2i._cache and not face_swap_engine._models and not detourage._session_cache)
    # correction ⑤ avec case cochée
    fill(); open("/tmp/fake_unloaded.txt", "w").close()
    app.prompt.delete("1.0", "end"); app.prompt.insert("1.0", "il sourit")
    app._correct_prompt()
    d = app.correction_dialog
    ok("correction : caches vidés avant", not chroma_t2i._cache and not face_swap_engine._models and not sdxl_i2i._cache and not detourage._session_cache)
    ok("correction : affiché dans la fenêtre", "VRAM libérée avant : Chroma, SDXL, face swap, détourage" in d.info.cget("text"))
    app.after(2000, s2)
def s2():
    d = app.correction_dialog
    ok("correction : autre modèle d'Ollama déchargé, pas le sien", unloaded() == ["nouvelle-12b:latest"])
    ok("correction : affiché dans la fenêtre", "Autres modèles d'Ollama déchargés (VRAM) : nouvelle-12b:latest" in d.info.cget("text"))
    d._close()
    # case décochée : rien libéré
    app.prompt_ia.free_chroma_var.set(False); fill(); open("/tmp/fake_unloaded.txt", "w").close()
    app.t2i.prompt.delete("1.0", "end"); app.t2i.prompt.insert("1.0", "un chat")
    app.t2i._correct_prompt()
    d = app.correction_dialog
    ok("case décochée : rien libéré, signalé", chroma_t2i._cache and face_swap_engine._models and "VRAM non libérée" in d.info.cget("text"))
    app.after(2000, s3)
def s3():
    ok("case décochée : Ollama non touché", unloaded() == [])
    app.correction_dialog._close()
    # onglet ✍
    app.prompt_ia.free_chroma_var.set(True); fill(); open("/tmp/fake_unloaded.txt", "w").close()
    tab = app.prompt_ia
    tab.request.delete("1.0", "end"); tab.request.insert("1.0", "homme assis"); tab._start()
    ok("✍ : caches vidés avant", not chroma_t2i._cache and not detourage._session_cache)
    app.after(2500, s4)
def s4():
    raw = app.prompt_ia.raw.get("1.0", "end")
    ok("✍ : VRAM libérée affichée en tête", raw.startswith("[VRAM libérée : Chroma, SDXL, face swap, détourage]"))
    ok("✍ : autre modèle d'Ollama déchargé et affiché", unloaded()[:1] == ["nouvelle-12b:latest"] and "[Autres modèles d'Ollama déchargés" in raw)
    ok("aucune erreur", not ERR)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    os.remove("/tmp/fake_loaded.txt"); app._on_close()
app.after(1500, s1); app.mainloop()
