"""construire_exe.py : Emaki.exe = lanceur + archive des modules compilés ; dossier dist sans sources."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, subprocess, tempfile, zipfile, json, shutil
from pathlib import Path
SRC = Path(_EMAKI)
ok = fail = 0
def check(c, m):
    global ok, fail
    if c: ok += 1
    else: fail += 1; print("ÉCHEC :", m)
work = Path(tempfile.mkdtemp())
proj = work / "emaki"
files = subprocess.run(["git", "-C", str(SRC), "ls-files"], capture_output=True, text=True).stdout.split()
if not files:   # copie hors Git (zip, archive) : tous les fichiers du dossier, sans venv, sorties ni tests
    files = [str(f.relative_to(SRC)) for f in SRC.rglob("*") if f.is_file()
             and f.relative_to(SRC).parts[0] not in (".git", ".venv", "outputs", "models", "dist", "tests", "storyboards")
             and "__pycache__" not in f.parts]
files += ["construire_exe.py", "lanceur/lanceur_w64.exe", "lanceur/lanceur.c", "lanceur/lanceur.rc", "lanceur/emaki.ico",
          "Migrer_Emaki.bat", "migrer_emaki.ps1", "Construire_exe.bat"]
for f in sorted(set(files)):
    if (SRC / f).is_file():
        (proj / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(SRC / f, proj / f)
r = subprocess.run([sys.executable, "construire_exe.py"], cwd=proj, capture_output=True, text=True)
check(r.returncode == 0 and "Terminé" in r.stdout, r.stdout + r.stderr)
exe, dist = proj / "Emaki.exe", proj / "dist" / "Emaki"
stub = (proj / "lanceur" / "lanceur_w64.exe").read_bytes()
check(exe.is_file() and exe.read_bytes().startswith(stub) and stub[:2] == b"MZ", "exe = lanceur Windows + archive")
z = zipfile.ZipFile(exe)
names = z.namelist()
mods = sorted(p.stem for p in proj.glob("*.py") if p.name != "construire_exe.py")
check(sorted(n[:-4] for n in names if n.endswith(".pyc")) == mods, "tous les modules du projet compilés")
check([n for n in names if n.endswith(".py")] == ["__main__.py"], "aucun source dans l'exe (sauf le démarrage)")
check(not any("site-packages" in n or n.startswith(("torch", "diffusers")) for n in names), "rien du venv")
build = json.loads(z.read("construction.json"))
check(build["python"] == list(sys.version_info[:2]) and build["version"], build)
check(z.read("gui_app.pyc")[:4] == __import__("importlib.util").util.MAGIC_NUMBER, "pyc de la version du Python qui construit")
check(not list(dist.glob("*.py")) and (dist / "Emaki.exe").is_file() and (dist / "templates" / "prompt_ia").is_dir()
      and (dist / "prompt_builder_data.json").is_file() and (dist / "profils").is_dir() and (dist / "LISEZMOI.txt").is_file(),
      "dist : exe + données, aucun .py")
check((dist / "Migrer_Emaki.bat").is_file() and (dist / "migrer_emaki.ps1").read_bytes()[:3] == b"\xef\xbb\xbf",
      "dist : migration en un clic (ps1 en UTF-8 avec BOM pour PowerShell 5)")
check(json.loads((dist / "construction.json").read_text(encoding="utf-8"))["python"] == list(sys.version_info[:2]),
      "dist : construction.json (version de Python, lue par la migration)")
code = ("import sys; sys.path.insert(0, 'Emaki.exe'); import gui_app, prompt_ia, storyboard, prompt_builder, version;"
        "print(gui_app.ROOT); print(prompt_ia.TEMPLATES_DIR.is_dir()); print(gui_app.__file__)")
r = subprocess.run([sys.executable, "-c", code], cwd=dist, capture_output=True, text=True)
out = r.stdout.split("\n")
check(r.returncode == 0 and Path(out[0]) == dist.resolve() and out[1] == "True" and "Emaki.exe" in out[2],
      ("modules chargés depuis l'exe, données à côté", r.stdout, r.stderr[-800:]))
# Python d'une autre version : message clair, pas de plantage
main = z.read("__main__.py").decode("utf-8")
check("Reconstruisez l'exe" in main and "emaki_exe_erreur.log" in main, "démarrage : version vérifiée, erreur journalisée")
# reconstruction : dist remis à jour, ce qui n'est pas au builder reste
(dist / "models").mkdir(); (dist / "models" / "x.safetensors").write_text("m")
r = subprocess.run([sys.executable, "construire_exe.py", "--dist"], cwd=proj, capture_output=True, text=True)
check(r.returncode == 0 and (dist / "models" / "x.safetensors").is_file(), "reconstruction : modèles gardés")
r = subprocess.run([sys.executable, "construire_exe.py", "--projet", "--sortie", str(work / "autre")], cwd=proj,
                   capture_output=True, text=True)
check(r.returncode == 0 and not (work / "autre").exists(), "--projet seul : pas de dist")
# lancement normal (.py) inchangé : ROOT = dossier du module
r = subprocess.run([sys.executable, "-c", "import gui_app, prompt_ia; print(gui_app.ROOT); print(prompt_ia.TEMPLATES_DIR)"],
                   cwd=proj, capture_output=True, text=True)
check(r.stdout.split("\n")[0] == str(proj.resolve()), ("lancement par les .py inchangé", r.stdout, r.stderr[-500:]))
bat = (SRC / "Construire_exe.bat").read_bytes()
check(b".venv\\Scripts\\python.exe" in bat and b"construire_exe.py" in bat and b"\r\n" in bat, "Construire_exe.bat")
print(f"{ok} ok, {fail} échec(s)")
sys.exit(1 if fail else 0)
