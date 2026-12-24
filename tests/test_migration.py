"""migrer_emaki.ps1 (Migrer_Emaki.bat) : migration en un clic vers une installation existante (PowerShell 7 Linux)."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, subprocess, tempfile, shutil, json
from pathlib import Path
PWSH = shutil.which("pwsh") or "/opt/pwsh/pwsh"   # PowerShell 7 (Linux ou Windows)
SRC = Path(_EMAKI)
ok = fail = 0
def check(c, m):
    global ok, fail
    if c: ok += 1
    else: fail += 1; print("ÉCHEC :", m)
if not os.path.exists(PWSH):
    print("pwsh absent : test sauté"); sys.exit(0)
work = Path(tempfile.mkdtemp())
proj = work / "src"
files = subprocess.run(["git", "-C", str(SRC), "ls-files"], capture_output=True, text=True).stdout.split()
if not files:   # copie hors Git (zip, archive) : tous les fichiers du dossier, sans venv, sorties ni tests
    files = [str(f.relative_to(SRC)) for f in SRC.rglob("*") if f.is_file()
             and f.relative_to(SRC).parts[0] not in (".git", ".venv", "outputs", "models", "dist", "tests", "storyboards")
             and "__pycache__" not in f.parts]
files += ["construire_exe.py", "lanceur/lanceur_w64.exe", "Migrer_Emaki.bat", "migrer_emaki.ps1"]
for f in sorted(set(files)):
    if (SRC / f).is_file():
        (proj / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(SRC / f, proj / f)
subprocess.run([sys.executable, "construire_exe.py", "--dist"], cwd=proj, check=True, capture_output=True)
dist = proj / "dist" / "Emaki"
old = work / "ami" / "emaki"
(old / ".venv" / "Scripts").mkdir(parents=True); (old / "models").mkdir(); (old / "outputs").mkdir()
os.symlink(sys.executable, old / ".venv" / "Scripts" / "python.exe")
(old / "gui.py").write_text("ancien"); (old / "README.md").write_text("vieux"); (old / "models" / "wan.safetensors").write_text("m")
def run(*args, script=dist / "migrer_emaki.ps1"):
    r = subprocess.run([PWSH, "-NoProfile", "-File", str(script), *args], capture_output=True, text=True, cwd=work)
    return r.returncode, r.stdout + r.stderr
rc, out = run("-Cible", str(old), "-Oui", "-SansPip", "-SansModeles", "-SansRaccourci")
check(rc == 0 and "Migration terminée" in out, out[-1500:])
check((old / "Emaki.exe").read_bytes() == (dist / "Emaki.exe").read_bytes(), "Emaki.exe installé")
check((old / "templates" / "prompt_ia").is_dir() and (old / "profils").is_dir() and (old / "prompt_builder_data.json").is_file(),
      "données installées")
check((old / "models" / "wan.safetensors").read_text() == "m" and (old / "gui.py").read_text() == "ancien",
      "modèles et anciens fichiers gardés")
backups = list(old.glob("sauvegarde_avant_migration_*"))
check(len(backups) == 1 and (backups[0] / "README.md").read_text() == "vieux", "fichier remplacé sauvegardé")
check((old / "migration.log").is_file(), "journal")
# relancée depuis un dossier rangé DANS l'installation : trouvée seule
inner = old / "nouvelle_version"; shutil.copytree(dist, inner)
rc, out = run("-Oui", "-SansPip", "-SansModeles", "-SansRaccourci", script=inner / "migrer_emaki.ps1")
check(rc == 0 and f"Installation : {old}" in out, ("installation trouvée seule", out[-800:]))
# venv d'une autre version de Python : arrêt clair, rien copié
other = work / "autre"; shutil.copytree(dist, other)
info = json.loads((other / "construction.json").read_text(encoding="utf-8")); info["python"] = [3, 9]
(other / "construction.json").write_text(json.dumps(info), encoding="utf-8")
(old / "Emaki.exe").unlink()
rc, out = run("-Cible", str(old), "-Oui", "-SansPip", "-SansModeles", "-SansRaccourci", script=other / "migrer_emaki.ps1")
check(rc == 1 and "construit pour Python 3.9" in out and not (old / "Emaki.exe").exists(), ("version de Python", out[-600:]))
# mauvais dossier / script hors du dossier livré
rc, out = run("-Cible", str(work / "rien"), "-Oui")
check(rc == 1 and "ne contient pas" in out, out[-300:])
alone = work / "seul"; alone.mkdir(); shutil.copy2(dist / "migrer_emaki.ps1", alone)
rc, out = run("-Oui", script=alone / "migrer_emaki.ps1")
check(rc == 1 and "Emaki.exe est introuvable" in out, out[-300:])
bat = (dist / "Migrer_Emaki.bat").read_bytes()
check(b"-ExecutionPolicy Bypass" in bat and b"migrer_emaki.ps1" in bat and b"\r\n" in bat and bat.isascii(), "Migrer_Emaki.bat")
print(f"{ok} ok, {fail} échec(s)")
sys.exit(1 if fail else 0)
