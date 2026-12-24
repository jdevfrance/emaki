"""Lance Emaki avec les modules lourds (torch, diffusers…) simulés, ouvre l'onglet Prompt IA et le teste."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import importlib.abc, importlib.machinery, json, os, sys, threading, time, types
from unittest import mock

EMAKI = _EMAKI
sys.path.insert(0, EMAKI)
HEAVY = ("torch", "diffusers", "transformers", "safetensors", "accelerate", "gguf", "onnxruntime", "cv2",
         "sageattention", "triton", "torchsde", "scipy", "insightface", "torchvision", "ftfy", "sentencepiece")

class Fake(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        m = mock.MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, m)
        return m

class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in HEAVY:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        mod = Fake(spec.name); mod.__path__ = []; return mod
    def exec_module(self, module): pass

sys.meta_path.insert(0, Finder())
os.environ["USERPROFILE"] = "/tmp/emaki_home"; os.makedirs("/tmp/emaki_home", exist_ok=True)
os.environ["OLLAMA_HOST"] = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:59999"

import gui_app
app = gui_app.App()
tab = app.prompt_ia
tabs = [app.notebook.tab(t, "text") for t in app.notebook.tabs()]
print("onglets:", tabs)
app.notebook.select(tab)

def step(fn, delay):
    app.after(delay, fn)

results = {}
def t1():
    results["status_initial"] = tab.ollama_status.cget("text")
def t2():
    tab.request.insert("1.0", "homme assis de profil sur un cube")
    tab.style_var.set(list(gui_app.prompt_ia.STYLES)[1])
    tab._start()
def t3():
    results["status_after"] = tab.status.cget("text")
    results["prompt"] = tab.prompt.get("1.0", "end").strip()[:80]
    results["format"] = tab.format_var.get()
    results["history"] = len(tab.history)
    results["raw_len"] = len(tab.raw.get("1.0", "end"))
    # envoi vers ②
    tab.app.t2i.prompt.delete("1.0", "end")
    tab._send(False)
    results["t2i_prompt"] = app.t2i.prompt.get("1.0", "end").strip()[:60]
    results["t2i_size"] = (app.t2i.width_var.get(), app.t2i.height_var.get(), app.t2i.cfg_var.get(), app.t2i.steps_var.get())
    results["selected"] = app.notebook.tab(app.notebook.select(), "text")
    app._save_state()
    state = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    results["saved_keys"] = sorted(state.get("prompt_ia", {}).keys())
    app._on_close()

# Remplace les boîtes de dialogue (pas d'utilisateur)
gui_app.messagebox.showerror = lambda *a, **k: results.setdefault("errors", []).append(a[1][:120])
gui_app.messagebox.showinfo = lambda *a, **k: results.setdefault("infos", []).append(a[1][:120])
gui_app.messagebox.askyesno = lambda *a, **k: True

step(t1, 2500); step(t2, 2700); step(t3, 6000)
app.mainloop()
for k, v in results.items():
    print(f"{k}: {v}")
