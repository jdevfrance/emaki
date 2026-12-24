"""Construit Emaki.exe : un petit lanceur Windows (lanceur/lanceur_w64.exe) suivi d'une archive zip avec tous les
modules du projet compilés en .pyc (pas ceux du venv) et un __main__.py qui démarre gui.py.

Au lancement, l'exe trouve le Python du projet (.venv\\Scripts\\pythonw.exe dans son dossier ou un dossier parent,
ou la variable EMAKI_PYTHON) et lui fait exécuter l'archive : torch, diffusers… viennent toujours du venv.
Les arguments passent : « Emaki.exe --storyboard » ouvre seulement le Storyboard.

À lancer avec le Python du venv (les .pyc doivent être de sa version) : Construire_exe.bat, ou
    .venv\\Scripts\\python.exe construire_exe.py [--projet] [--dist] [--sortie DOSSIER]

  --projet  Emaki.exe à la racine du projet (à côté des .py, des modèles et du venv) ;
  --dist    dossier dist\\Emaki\\ sans aucun .py : Emaki.exe + données (templates, profils, listes…) ; le venv et
            les modèles se trouvent dans un dossier parent, ou s'installent à côté (voir LISEZMOI.txt) ;
  sans option : les deux.
"""
from __future__ import annotations

import argparse
import io
import json
import py_compile
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "lanceur" / "lanceur_w64.exe"
EXE_NAME = "Emaki.exe"
SKIP = {"construire_exe.py"}                      # le builder lui-même n'est pas dans l'exe
DATA = ["templates", "profils", "prompt_builder_data.json", "telecharger_modeles.ps1", "requirements.txt",
        "README.md", "HISTORIQUE.md",             # données lues par Emaki, copiées dans dist\Emaki\
        "Migrer_Emaki.bat", "migrer_emaki.ps1"]   # migration en un clic vers une installation existante

MAIN = '''"""Démarrage d'Emaki depuis Emaki.exe (archive des modules compilés)."""
import os
import sys
import traceback
from pathlib import Path

BUILD = {build!r}
EXE = Path(sys.argv[0]).resolve()


def _message(text):
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, text, "Emaki", 0x10)
    except Exception:
        print(text, file=sys.stderr)


if tuple(sys.version_info[:2]) != tuple(BUILD["python"]):
    _message("Emaki.exe a été construit pour Python %d.%d, mais le venv utilise Python %d.%d.\\n\\n"
             "Reconstruisez l'exe avec Construire_exe.bat." % (tuple(BUILD["python"]) + tuple(sys.version_info[:2])))
    sys.exit(1)
os.chdir(EXE.parent)
try:
    import runpy

    runpy.run_module("gui", run_name="__main__", alter_sys=True)
except SystemExit:
    raise
except BaseException:
    log = EXE.parent / "emaki_exe_erreur.log"
    try:
        log.write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass
    _message("Emaki n'a pas pu démarrer :\\n\\n%s\\n\\nDétail : %s" % (sys.exc_info()[1], log))
    sys.exit(1)
'''


def modules(root: Path = ROOT) -> list[Path]:
    """Modules du projet : les .py de la racine (pas de sous-dossier : le venv, les modèles… n'y sont pas)."""
    return sorted(p for p in root.glob("*.py") if p.name not in SKIP)


def build_info(archive: bytes) -> dict:
    """construction.json de l'archive (version de Python, d'Emaki, date, modules)."""
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        return json.loads(zf.read("construction.json"))


def build_archive(root: Path = ROOT, log=print) -> bytes:
    """Zip en mémoire : chaque module compilé (.pyc, version du Python qui construit) + __main__.py."""
    import version

    build = {"python": list(sys.version_info[:2]), "version": version.VERSION,
             "date": time.strftime("%Y-%m-%d %H:%M"), "modules": []}
    data = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as zf:
        for src in modules(root):
            target = Path(tmp) / (src.stem + ".pyc")
            # dfile : nom affiché dans les erreurs ; doraise : une erreur de syntaxe arrête la construction
            py_compile.compile(str(src), cfile=str(target), dfile=src.name, doraise=True,
                               invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
            zf.write(target, src.stem + ".pyc")
            build["modules"].append(src.stem)
        zf.writestr("__main__.py", MAIN.format(build=build))
        zf.writestr("construction.json", json.dumps(build, ensure_ascii=False, indent=2))
    log(f"  {len(build['modules'])} modules compilés (Python {sys.version_info[0]}.{sys.version_info[1]}, "
        f"Emaki {build['version']})")
    return data.getvalue()


def write_exe(target: Path, archive: bytes, launcher: Path = LAUNCHER):
    """Lanceur + archive → target (écrit à côté puis remplacé : un exe ouvert n'est pas abîmé)."""
    if not launcher.is_file():
        raise FileNotFoundError(f"Lanceur introuvable : {launcher}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(launcher.read_bytes() + archive)
    try:
        tmp.replace(target)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"{target.name} est ouvert (Emaki tourne ?) : fermez-le puis relancez la "
                              "construction.") from None
    return target


def build_dist(target_dir: Path, archive: bytes, root: Path = ROOT, log=print) -> Path:
    """dist\\Emaki\\ : Emaki.exe + données, aucun .py."""
    if target_dir.exists():
        for name in [EXE_NAME, "construction.json"] + DATA:   # seulement ce que le builder y met : le reste reste
            path = target_dir / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
    target_dir.mkdir(parents=True, exist_ok=True)
    write_exe(target_dir / EXE_NAME, archive)
    for name in DATA:
        src = root / name
        if src.is_dir():
            shutil.copytree(src, target_dir / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif src.is_file():
            shutil.copy2(src, target_dir / name)
    (target_dir / "construction.json").write_text(json.dumps(build_info(archive), ensure_ascii=False, indent=2),
                                                  encoding="utf-8")   # lu par la migration (version de Python)
    (target_dir / "LISEZMOI.txt").write_text(
        "Emaki sans les sources\r\n"
        "======================\r\n\r\n"
        "Déjà une installation d'Emaki (même ancienne) ? Double-cliquer Migrer_Emaki.bat : il installe cette "
        "version dans le dossier existant (son .venv et ses modèles sont gardés), sauvegarde ce qu'il remplace, met "
        "le venv à jour et crée le raccourci Emaki sur le Bureau.\r\n\r\n"
        "Emaki.exe contient tous les modules d'Emaki compilés ; les données (templates, profils, listes) sont à "
        "côté.\r\n\r\n"
        "Il lui faut le Python d'Emaki : un dossier .venv (avec torch, diffusers… : voir requirements.txt et le "
        "README), cherché dans ce dossier puis dans les dossiers parents. On peut aussi indiquer un autre Python "
        "dans la variable d'environnement EMAKI_PYTHON (chemin de pythonw.exe).\r\n\r\n"
        "Les modèles vont dans le dossier models\\ à côté d'Emaki.exe (telecharger_modeles.ps1 les télécharge), "
        "les images et vidéos dans outputs\\.\r\n\r\n"
        "Emaki.exe --storyboard ouvre seulement la fenêtre Storyboard.\r\n", encoding="utf-8")
    log(f"  dossier sans sources : {target_dir}")
    return target_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="Construit Emaki.exe (modules du projet compilés).")
    parser.add_argument("--projet", action="store_true", help="Emaki.exe à la racine du projet")
    parser.add_argument("--dist", action="store_true", help="dossier dist\\Emaki\\ sans sources")
    parser.add_argument("--sortie", default=str(ROOT / "dist" / "Emaki"), help="dossier du mode --dist")
    args = parser.parse_args(argv)
    if not args.projet and not args.dist:
        args.projet = args.dist = True
    venv = ROOT / ".venv"
    if sys.prefix != sys.base_prefix and venv.exists() and Path(sys.prefix).resolve() != venv.resolve():
        print(f"Attention : ce Python ({sys.prefix}) n'est pas celui du projet ({venv}) : l'exe ne marchera "
              "qu'avec un Python de la même version.")
    print(f"Construction d'{EXE_NAME} …")
    try:
        archive = build_archive()
        if args.projet:
            print(f"  exe du projet : {write_exe(ROOT / EXE_NAME, archive)}")
        if args.dist:
            build_dist(Path(args.sortie), archive)
    except (OSError, py_compile.PyCompileError) as e:
        print(f"Échec : {e}")
        return 1
    print("Terminé.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
