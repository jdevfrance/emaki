"""Lancement d'Ollama : arrêté -> lancé par Emaki avant la demande ; introuvable / autre PC -> message clair."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys as _sys
_sys_exe, _fake = _sys.executable, _os.path.join(_TESTS, "fake_ollama.py")
import os, sys, time, stat, tempfile, threading, subprocess, socket
from pathlib import Path
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))
def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); return port
port = free_port()
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{port}"
bindir = Path(tempfile.mkdtemp())
log_file = bindir / "calls.txt"
exe = bindir / "ollama"
exe.write_text(f"""#!/bin/sh
echo "$@" >> {log_file}
sleep 1.5
FAKE_PORT={port} exec {_sys_exe} {_fake}
""")
exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
old_path = os.environ["PATH"]
os.environ["PATH"] = f"{bindir}:{old_path}"
ok("Ollama arrêté : ne répond pas", not p.is_running())
ok("adresse locale", p.local_host())
ok("commande trouvée : ollama serve", p.find_ollama() == [str(exe), "serve"])
logs = []
job = p.Job("huihui_ai/gemma-4-abliterated:12b-qat", "homme nu, plage", correct=True, target="chroma")
t0 = time.time()
text = job.run(log=logs.append)
ok(f"Corriger : Ollama lancé puis correction faite ({time.time() - t0:.1f} s)", job.ollama_started and "PROMPT:" in text)
ok("journal : lancement annoncé puis réussi", any("lancement d'Ollama" in m for m in logs) and any(m.startswith("Ollama lancé") for m in logs))
ok("lancé une seule fois, avec « serve »", log_file.read_text().split() == ["serve"])
job2 = p.Job("huihui_ai/gemma-4-abliterated:12b-qat", "un chat", correct=True, target="chroma")
job2.run(log=lambda m: None)
ok("déjà lancé : pas de nouveau lancement", not job2.ollama_started and log_file.read_text().split() == ["serve"])
ok("ensure_running : running", p.ensure_running() == "running")
# introuvable
port2 = free_port(); os.environ["OLLAMA_HOST"] = f"127.0.0.1:{port2}"
os.environ["PATH"] = "/nonexistent"
for k in ("LOCALAPPDATA", "PROGRAMFILES"): os.environ.pop(k, None)
real_isfile = Path.is_file
Path.is_file = lambda self: False if "ollama" in str(self).lower() else real_isfile(self)
ok("introuvable : état missing", p.ensure_running() == "missing")
try:
    p.Job("m", "x", correct=True, target="chroma").run(); err = ""
except p.PromptIAError as e:
    err = str(e)
ok("introuvable : message clair (installer ou lancer)", "n'a pas été trouvé" in err and "ollama.com" in err)
Path.is_file = real_isfile
# autre PC
os.environ["OLLAMA_HOST"] = "192.0.2.10:11434"
ok("autre PC : rien lancé", p.ensure_running() == "remote" and "autre PC" in str(p.start_failure("remote")))
# lancé mais sans réponse : délai dépassé, arrêt possible
os.environ["OLLAMA_HOST"] = f"127.0.0.1:{free_port()}"
mute = bindir / "mute"; mute.mkdir()
(mute / "ollama").write_text("#!/bin/sh\nsleep 30\n"); (mute / "ollama").chmod(0o755)
os.environ["PATH"] = str(mute)
ok("lancé sans réponse : timeout", p.ensure_running(timeout=1.5) == "timeout")
stop = threading.Event(); threading.Timer(0.8, stop.set).start()
try:
    p.ensure_running(cancelled=stop, timeout=10); cancelled = False
except p.Cancelled:
    cancelled = True
ok("Arrêter pendant l'attente : arrêt immédiat", cancelled)
os.environ["PATH"] = old_path
subprocess.run(["pkill", "-f", f"FAKE_PORT={port}"], check=False)
subprocess.run(["pkill", "-f", "sleep 30"], check=False)
for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
