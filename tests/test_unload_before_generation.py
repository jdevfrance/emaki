"""Ollama déchargé avant les générations (2026.12.19-5) et règles de composition de la consigne Chroma."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import os, subprocess, sys, tempfile, time
sys.path.insert(0, _EMAKI)
import prompt_ia as p
R = []
def ok(n, c): R.append((n, bool(c)))

# --- unload_all, sans Ollama : ne lève pas, ne bloque pas
os.environ["OLLAMA_HOST"] = "127.0.0.1:51299"   # port sans serveur
t0 = time.time()
ok("sans Ollama : liste vide, pas d'erreur", p.unload_all(lambda m: None) == [])
ok("sans Ollama : rapide", time.time() - t0 < 5)

# --- Ollama distant : jamais déchargé
os.environ["OLLAMA_HOST"] = "192.0.2.10:11434"
ok("Ollama sur une autre machine : rien déchargé", p.unload_all() == [])

# --- faux Ollama local : tous les modèles chargés sont déchargés, avec un message
os.environ["OLLAMA_HOST"] = "127.0.0.1:51234"
srv = None
try:
    p.loaded_models() or None
    if not p.loaded_models():   # pas de faux Ollama lancé : on le démarre
        srv = subprocess.Popen([sys.executable, _os.path.join(_TESTS, "fake_ollama.py")])
        time.sleep(1.5)
    open("/tmp/fake_loaded.txt", "w").write("igorls/autre:Q4_0")
    if os.path.exists("/tmp/fake_unloaded.txt"):
        os.remove("/tmp/fake_unloaded.txt")
    logs = []
    names = p.unload_all(logs.append)
    unloaded = open("/tmp/fake_unloaded.txt").read().split() if os.path.exists("/tmp/fake_unloaded.txt") else []
    ok("deux modèles chargés : les deux déchargés", set(names) == {"huihui_ai/gemma-4-abliterated:12b-qat", "igorls/autre:Q4_0"}
       and set(unloaded) == set(names))
    ok("message dans le journal", logs and logs[0].startswith("Ollama : ") and "déchargés" in logs[0] and "VRAM" in logs[0])
finally:
    if os.path.exists("/tmp/fake_loaded.txt"):
        os.remove("/tmp/fake_loaded.txt")
    if srv:
        srv.terminate()

# --- appels dans l'interface : chaque génération Chroma / Wan décharge Ollama dans son fil de travail
src = open(_os.path.join(_EMAKI, "gui_app.py"), encoding="utf-8").read()
ok("fonction release_ollama", "def release_ollama(" in src and "prompt_ia.unload_all(log)" in src)
ok("5 appels (② ⑤ ⑥ ⑦ et image de départ)", src.count("release_ollama(lambda msg: self.events.put((\"log\", msg)))") == 5)

# --- consigne Chroma : règles de composition, négatifs, plusieurs personnes, correction
d = p.load_data(tempfile.mkdtemp())
sysf, corr = d["system_full"], d["correction_system"]
ok("section composition", "COMPOSITION AS CHROMA UNDERSTANDS IT" in sysf and "off-center composition" in sysf)
ok("jamais de « zone grise » décrite", "Never describe the empty part as a grey area" in sysf)
ok("bras décrits par leur action", "each arm and each leg by its own action" in sysf)
ok("ce qui sort du cadre", "what is outside the frame" in sysf)
ok("orientation vue de l'appareil", "how each body is seen from the camera" in sysf)
ok("négatif : bords noirs, fond coupé", "black borders, frame, letterbox" in sysf and "split background, two-tone backdrop" in sysf)
ok("plusieurs personnes : tailles, dos à dos, groupe en pied",
   "a very tall man and a much shorter man" in sysf and "the backs of their heads almost touch" in sysf
   and "wide shot showing the whole group from head to feet" in sysf)
ok("correction : mêmes formulations", "off-center composition" in corr and "each one by its own action" in corr)
ok("modèles livrés à jour", not p.templates_up_to_date())

for n, c in R:
    print(("OK    " if c else "ÉCHEC ") + n)
print(f"{sum(c for _, c in R)}/{len(R)}")
sys.exit(0 if all(c for _, c in R) else 1)
