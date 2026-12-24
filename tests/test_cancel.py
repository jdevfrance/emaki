"""Annulation des appels à Ollama : immédiate à chaque phase."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import os, sys, threading, time, subprocess
sys.path.insert(0, _EMAKI); os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
import prompt_ia as p
from PIL import Image
R = []
def ok(n, c): R.append((n, bool(c)))
IMG = "/tmp/cancel_img.png"; Image.new("RGB", (600, 800), "gray").save(IMG)
FILES = ("/tmp/fake_delay.txt", "/tmp/fake_slow.txt", "/tmp/fake_framing_delay.txt", "/tmp/fake_unloaded.txt")
def reset():
    for f in FILES:
        if os.path.exists(f): os.remove(f)
def measure(wait, **kw):
    job = p.Job(p.DEFAULT_MODEL, kw.pop("request", "homme nu, plage"), **kw)
    out, logs = {}, []
    def run():
        try: job.run(log=logs.append); out["r"] = "fini"
        except p.Cancelled: out["r"] = "annulé"
        except p.PromptIAError as e: out["r"] = f"erreur : {e}"
        out["t"] = time.time()
    th = threading.Thread(target=run, daemon=True); th.start()
    time.sleep(wait); t0 = time.time(); job.cancel(); th.join(30)
    return out.get("r"), (out["t"] - t0) if "t" in out else 99, job, logs
srv = subprocess.Popen([sys.executable, _os.path.join(_TESTS, "fake_ollama.py")]); time.sleep(1)
try:
    reset(); open("/tmp/fake_delay.txt", "w").write("20")
    r, dt, job, _ = measure(1.0, correct=True)
    ok(f"correction, chargement du modèle : arrêt en {dt:.2f} s", r == "annulé" and dt < 1)
    time.sleep(0.5)
    ok("après l'arrêt : modèle déchargé (keep_alive 0)", "huihui_ai/gemma-4-abliterated:12b-qat" in open("/tmp/fake_unloaded.txt").read())
    reset(); open("/tmp/fake_delay.txt", "w").write("20")
    r, dt, *_ = measure(1.0, think=True)
    ok(f"onglet ✍, chargement : arrêt en {dt:.2f} s", r == "annulé" and dt < 1)
    reset(); open("/tmp/fake_delay.txt", "w").write("20")
    r, dt, job, _ = measure(1.0, correct=True, target="i2v", image_path=IMG)
    ok(f"correction Wan avec image, chargement : arrêt en {dt:.2f} s", r == "annulé" and dt < 1)
    time.sleep(1.0); reset(); open("/tmp/fake_delay.txt", "w").write("20")
    r, dt, job, _ = measure(1.0, correct=True, keep_loaded=True)
    time.sleep(0.5)
    ok("garder chargé : pas de déchargement après l'arrêt", r == "annulé" and not os.path.exists("/tmp/fake_unloaded.txt"))
    reset(); open("/tmp/fake_framing_delay.txt", "w").write("20")
    r, dt, job, logs = measure(1.0, image_path=IMG)
    ok(f"mesure du cadrage : arrêt en {dt:.2f} s, sans écrire le prompt", r == "annulé" and dt < 1 and not any("Demande envoyée" in l for l in logs))
    reset(); open("/tmp/fake_slow.txt", "w").write("1")
    r, dt, job, _ = measure(1.2, think=True)
    ok(f"pendant l'écriture (flux lent) : arrêt en {dt:.2f} s", r == "annulé" and dt < 1)
    reset()
    r, dt, job, _ = measure(0.0, correct=True)  # annulé avant même la connexion
    ok("arrêt avant la connexion : annulé", r == "annulé")
    reset()
    job = p.Job(p.DEFAULT_MODEL, "x", correct=True)
    ok("sans arrêt : réponse complète", p.parse_correction(job.run())["prompt"].startswith("A color photograph") and job._conn is None)
    job = p.Job("absent:latest", "x", correct=True)
    try: job.run(); ok("modèle absent : erreur claire", False)
    except p.PromptIAError as e: ok("modèle absent : erreur claire", "pas installé" in str(e))
finally:
    srv.terminate(); reset()
os.environ["OLLAMA_HOST"] = "127.0.0.1:59999"
try: p.Job("m", "x", correct=True).run(); ok("Ollama absent : message clair", False)
except p.PromptIAError as e: ok("Ollama absent : message clair", "ne répond pas" in str(e))
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
