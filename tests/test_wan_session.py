"""i2v.WanSession : modèles Wan chargés une fois et réutilisés d'un plan à l'autre (séquences ⑦), rangés hors du
GPU entre deux générations, rendus par clear(). Sans session : comportement d'avant (tout rechargé). Wan simulé."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, tempfile
from pathlib import Path
sys.path.insert(0, _EMAKI)
import torch
import i2v, wan_aio
from PIL import Image

R = []
def ok(n, c): R.append((n, bool(c)))
EV = []

class Mod:
    def __init__(self, name): self.name, self.device = name, "cpu"
    def to(self, d): EV.append((self.name, "to", str(d))); self.device = str(d); return self
class TE:
    def __init__(self): self.encoder = Mod("te")
class VAE(Mod):
    def __init__(self, dtype): super().__init__("vae"); self.p = torch.zeros(1, dtype=dtype)
    def parameters(self): yield self.p
class Streamer:
    def __init__(self): self.blocks, self.resident_count, self.resident_bytes, self.misses = [1, 2], 1, 2**30, 0; self.state = "open"
    def close(self): self.state = "closed"; EV.append(("streamer", "close"))
    def release(self): self.state = "released"; EV.append(("streamer", "release"))
class Transformer(Mod):
    def __init__(self):
        super().__init__("transformer"); self.blocks = [torch.nn.Linear(2, 2)]; self._fast_ops_compiled = True
        self.config = type("C", (), {"vace_layers": []})()
    def set_attention_backend(self, *a): pass

def fake_attach(model, device, reserve=4.0):
    EV.append(("attach", device)); model._streamer = Streamer(); return model._streamer
def fake_load_transformer(aio, base, device, kind, vram_reserve_gib=4.0):
    EV.append(("load", "transformer")); t = Transformer(); t._streamer = Streamer(); t.device = device; return t
def fake_load_te(aio, base, device):
    EV.append(("load", "te")); return "tok", TE(), "emb"
def fake_load_vae(aio, base, dtype):
    EV.append(("load", "vae")); return VAE(dtype)
class FakeAIO:
    def __init__(self, path): EV.append(("load", "aio")); self.path = path
    def warm(self, prefix, stop=None): return 0

i2v.torch.cuda.is_available = lambda: True
i2v.check_models = lambda c, b: ("i2v", [])
i2v.encode_video = lambda frames, path, fps, quality, log=print: Path(path).write_bytes(b"x")
wan_aio.AIOCheckpoint = FakeAIO
wan_aio.load_text_encoder = fake_load_te
wan_aio.encode_prompt = lambda tok, te, emb, prompt, device: torch.zeros(1, 2)
wan_aio.load_vae = fake_load_vae
wan_aio.configure_vae_tiling = lambda vae, w, h: False
wan_aio.encode_image_clip = lambda image, base, device: torch.zeros(1)
wan_aio.encode_condition = lambda vae, image, n, device: torch.zeros(1)
wan_aio.load_transformer = fake_load_transformer
wan_aio.attach_streamer = fake_attach
wan_aio.enable_sage_attention = lambda m: False
wan_aio.set_fp8_matmul = lambda m, e, d: None
wan_aio.activation_reserve_gib = lambda n: 3.0
wan_aio.free_memory = lambda: None
def fake_sample(transformer, shape, *a, callback=None, on_step_start=None, **k):
    EV.append(("sample", transformer.device, transformer._streamer.state)); return torch.zeros(1)
wan_aio.sample = fake_sample
def fake_decode(vae, latents, device):
    EV.append(("decode", vae.device)); return [Image.new("RGB", (32, 32))] * 5
wan_aio.decode_latents = fake_decode

tmp = Path(tempfile.mkdtemp())
img = tmp / "a.png"; Image.new("RGB", (64, 48)).save(img)
N = [0]
def settings(prompt, out, **k):
    N[0] += 1
    im = tmp / f"img{N[0]}.png"; Image.new("RGB", (64, 48), (N[0], 0, 0)).save(im)   # pas de cache d'image
    return i2v.Settings(image=str(im), prompt=prompt, checkpoint=str(tmp / "ck.safetensors"), base_dir=str(tmp),
                        width=32, height=32, num_frames=5, steps=1, output=str(tmp / out), sage_attention=False, **k)
loads = lambda: [e[1] for e in EV if e[0] == "load"]

# sans session : tout rechargé à chaque fois
for i in range(2):
    i2v.generate(settings(f"no session {i}", f"n{i}.mp4"), log=lambda m: None)
ok("sans session : tout rechargé", loads() == ["aio", "te", "vae", "transformer"] * 2)
ok("sans session : streamer fermé", ("streamer", "close") in EV and ("streamer", "release") not in EV)

# avec session : chargé une fois
EV.clear(); logs = []
session = i2v.WanSession()
for i in range(3):
    img = tmp / f"plan{i}.png"; Image.new("RGB", (64, 48), (i, 0, 0)).save(img)
    i2v.generate(settings(f"plan {i}", f"p{i}.mp4"), log=logs.append, session=session)
ok("session : un seul chargement", loads() == ["aio", "te", "vae", "transformer"])
ok("session : transformer remis sur le GPU avec un nouveau streamer", [e for e in EV if e[0] == "attach"] == [("attach", "cuda")] * 2)
ok("session : calcul sur le GPU", all(e[1] == "cuda" and e[2] == "open" for e in EV if e[0] == "sample") and len([e for e in EV if e[0] == "sample"]) == 3)
ok("session : rangé hors du GPU après le sampling", [e for e in EV if e[0] == "streamer"] == [("streamer", "release")] * 3
   and session.transformer.device == "cpu")
ok("session : texte et VAE rangés dans la RAM", session.text[1].encoder.device == "cpu" and session.vae.device == "cpu")
ok("session : décodage sur le GPU", all(e[1] == "cuda" for e in EV if e[0] == "decode"))
ok("session : compteur", session.uses == 3 and session.loaded)
ok("journal : réutilisation annoncée", sum("gardés en mémoire depuis le plan précédent" in m for m in logs) == 2)
# autre checkpoint : session vidée puis rechargée
EV.clear()
s2 = settings("autre", "o.mp4"); s2.checkpoint = str(tmp / "autre.safetensors")
i2v.generate(s2, log=lambda m: None, session=session)
ok("autre checkpoint : rechargé", loads() == ["aio", "te", "vae", "transformer"] and session.uses == 1)
# VAE fp32 demandé : VAE rechargé seul
EV.clear()
s3 = settings("fp32", "f.mp4", vae_fp32=True); s3.checkpoint = s2.checkpoint
i2v.generate(s3, log=lambda m: None, session=session)
ok("VAE d'une autre précision : rechargé seul", loads() == ["vae"] and session.vae.p.dtype == torch.float32)
# clear
EV.clear()
session.clear()
ok("clear : tout rendu", not session.loaded and session.text is None and session.vae is None and session.key is None and session.uses == 0)
# erreur pendant le sampling : transformer rangé quand même
def bad_sample(*a, **k): raise RuntimeError("OOM")
wan_aio.sample = bad_sample
session = i2v.WanSession()
try:
    i2v.generate(settings("err", "e.mp4"), log=lambda m: None, session=session); ok("erreur avalée", False)
except RuntimeError:
    ok("erreur : transformer rangé hors du GPU", session.transformer.device == "cpu" and session.transformer._streamer.state == "released")
# BlockStreamer.release : poids d'origine remis sur les blocs résidents comme sur les autres
from concurrent.futures import ThreadPoolExecutor
import importlib; importlib.reload(wan_aio)   # vraies fonctions
lin = [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)]
orig = [l.weight for l in lin]
st = object.__new__(wan_aio.BlockStreamer)
st.blocks = lin
st.layout = [[(lin[0], "weight", orig[0], 0, 16)], [(lin[1], "weight", orig[1], 0, 16)]]
st.resident = [True, False]
st.pending, st.executor, st.hooks, st.pinned, st.gpu = {}, ThreadPoolExecutor(1), [], [], []
wan_aio.BlockStreamer._attach(lin[0], "weight", orig[0], orig[0].clone() + 1)   # « copie GPU » du bloc résident
st.release()
ok("release : poids d'origine remis", lin[0].weight is orig[0] and lin[1].weight is orig[1] and st.resident == [False, False]
   and st.resident_count == 0)

bad = [n for n, c in R if not c]
for n, c in R: print("OK  " if c else "ÉCHEC", n)
print(f"{len(R)-len(bad)}/{len(R)}"); sys.exit(1 if bad else 0)
