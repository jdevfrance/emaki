"""Version d'Emaki, affichée dans la barre de titre et sur l'écran de démarrage.

À chaque nouvelle version : mettre à jour VERSION (date de la version, suivie de -2, -3… s'il y en a plusieurs le
même jour). Dans un dossier cloné avec git, le commit est ajouté automatiquement (ex. « 2026.12.07 · c907c59 »).
"""

from pathlib import Path

VERSION = "2026.12.24-6"


def _git_commit():
    """Commit court du dossier s'il a été cloné avec git (lecture directe de .git, sans lancer git)."""
    here = Path(__file__).resolve().parent
    git = (here if here.is_dir() else here.parent) / ".git"   # Emaki.exe : à côté de l'exe
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            ref_file = git / ref
            if ref_file.is_file():
                head = ref_file.read_text(encoding="utf-8").strip()
            else:
                packed = (git / "packed-refs").read_text(encoding="utf-8")
                head = next(line.split()[0] for line in packed.splitlines()
                            if line.endswith(" " + ref) and not line.startswith("#"))
        return head[:7] if len(head) >= 7 and all(c in "0123456789abcdef" for c in head[:7]) else None
    except (OSError, StopIteration, ValueError):
        return None


def label():
    """Texte affiché : « 2026.12.07 » ou « 2026.12.07 · c907c59 »."""
    commit = _git_commit()
    return f"{VERSION} · {commit}" if commit else VERSION
