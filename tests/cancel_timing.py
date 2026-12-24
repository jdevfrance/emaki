import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import os, sys, threading, time
sys.path.insert(0, _EMAKI); os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
import prompt_ia as p
def measure(label, **kw):
    job = p.Job(p.DEFAULT_MODEL, "homme nu, plage", **kw)
    out = {}
    def run():
        t = time.time()
        try: job.run(); out["r"] = "fini"
        except p.Cancelled: out["r"] = "annulé"
        except p.PromptIAError as e: out["r"] = f"erreur : {e}"
        out["t"] = time.time()
    th = threading.Thread(target=run, daemon=True); th.start()
    time.sleep(1.5); t0 = time.time(); job.cancel(); th.join(30)
    print(f"{label}: {out.get('r', 'toujours bloqué après 30 s')} — {(out['t'] - t0) if 't' in out else 30:.2f} s après l'annulation")
measure("correction pendant le chargement", correct=True)
measure("prompt ✍ pendant le chargement", think=True)
