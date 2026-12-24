"""Données personnelles d'Emaki, rangées hors du dossier du programme : %USERPROFILE%\\emaki.data

    emaki.data\\gui_settings.json          réglages de tous les onglets (rémanence entre deux sessions)
    emaki.data\\prompts\\builder.json       constructeur de prompt : profils, entrées ajoutées / modifiées / masquées
    emaki.data\\prompts\\t2i.json, i2i.json, i2v.json, s2v.json    prompts enregistrés sous un nom
    emaki.data\\prompts\\actions.json       actions personnalisées (vidéo)
    emaki.data\\prompt_builder_extra.json   listes complémentaires du constructeur

Le programme peut ainsi être remplacé, renommé ou recloné sans rien perdre. Autre emplacement possible avec la
variable d'environnement EMAKI_DATA. Les images et vidéos produites restent dans outputs\\ (ou le dossier de
sortie choisi dans chaque onglet).

Export des données déjà présentes : au démarrage (gui.py), une fenêtre propose de copier ou de déplacer vers
emaki.data les données encore rangées dans le dossier du programme. Tant qu'un élément n'est pas exporté, il est
lu à son ancien emplacement : rien n'est perdu si l'on répond « Plus tard ». Outil relançable à la main :
    .venv\\Scripts\\python.exe user_data.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
DATA_DIR = Path(os.environ.get("EMAKI_DATA") or (Path.home() / "emaki.data")).expanduser()
IGNORE_FILE = DATA_DIR / ".export_ignore.json"   # éléments pour lesquels on a répondu « Ne plus demander »

LABELS = {
    "gui_settings.json": "Réglages de tous les onglets (rémanence)",
    "prompt_builder_extra.json": "Listes complémentaires du constructeur",
    "prompts": "Constructeur ① (profils, entrées ajoutées) et prompts enregistrés",
}
PROMPT_NAMES = {"builder.json": "constructeur", "t2i.json": "prompts ②", "i2i.json": "prompts ④",
                "i2v.json": "prompts ⑤", "s2v.json": "prompts ⑥", "actions.json": "actions vidéo"}


def _candidates():
    """(élément, [(ancien fichier, nouveau fichier)]) des données personnelles possibles. Le dossier prompts est
    un seul élément : exporté d'un bloc, il n'est jamais lu à moitié à l'ancien emplacement."""
    items = [(rel, [(ROOT / rel, DATA_DIR / rel)]) for rel in ("gui_settings.json", "prompt_builder_extra.json")]
    old_prompts = ROOT / "prompts"
    if old_prompts.is_dir():
        items.append(("prompts", [(p, DATA_DIR / "prompts" / p.name) for p in sorted(old_prompts.glob("*.json"))]))
    return items


def _same(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    return digest(a) == digest(b)


def _ignored():
    try:
        return json.loads(IGNORE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _stamp(files):
    return max(src.stat().st_mtime for src, _ in files)


def pending(include_ignored=False):
    """Données encore dans le dossier du programme et pas (ou pas à l'identique) dans emaki.data.
    Chaque élément : dict(rel, label, files=[(src, dst)], conflict). conflict = une autre version d'un de ces
    fichiers existe déjà dans emaki.data."""
    if DATA_DIR.resolve() == ROOT.resolve():
        return []
    ignored = {} if include_ignored else _ignored()
    items = []
    for rel, files in _candidates():
        files = [(src, dst) for src, dst in files if src.is_file() and not (dst.is_file() and _same(src, dst))]
        if not files or ignored.get(rel) == _stamp(files):   # « Ne plus demander », et rien n'a changé
            continue
        label = LABELS[rel]
        if rel == "prompts":
            label += " : " + ", ".join(PROMPT_NAMES.get(src.name, src.stem) for src, _ in files)
        items.append(dict(rel=rel, label=label, files=files, conflict=any(dst.is_file() for _, dst in files)))
    return items


def ignore(items):
    data = _ignored()
    for it in items:
        data[it["rel"]] = _stamp(it["files"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IGNORE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def export(items, move=False):
    """Copie (ou déplace) les éléments vers emaki.data. Une version déjà présente est d'abord sauvegardée en
    <nom>.bak-<date>. Le déplacement ne supprime l'original qu'après vérification de la copie. Renvoie la liste des
    lignes du compte rendu."""
    report = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for it in items:
        for src, dst in it["files"]:
            name = os.path.relpath(src, ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file():
                backup = dst.with_name(f"{dst.name}.bak-{stamp}")
                shutil.copy2(dst, backup)
                report.append(f"{name} : ancienne version de emaki.data sauvegardée ({backup.name})")
            shutil.copy2(src, dst)
            if not _same(src, dst):
                raise OSError(f"Copie incomplète : {dst}")
            if move:
                src.unlink()
            report.append(f"{name} : {'déplacé' if move else 'copié'}")
    if move:
        try:
            (ROOT / "prompts").rmdir()      # seulement s'il est vide
        except OSError:
            pass
    refresh()
    return report


def _resolve():
    """Emplacements utilisés : emaki.data, sauf pour un élément pas encore exporté (lu à son ancienne place)."""
    def pick(rel):
        new, old = DATA_DIR / rel, ROOT / rel
        return old if old.is_file() and not new.is_file() else new

    new_prompts, old_prompts = DATA_DIR / "prompts", ROOT / "prompts"
    has_json = lambda d: d.is_dir() and any(d.glob("*.json"))  # noqa: E731
    prompts = old_prompts if has_json(old_prompts) and not has_json(new_prompts) else new_prompts
    return pick("gui_settings.json"), prompts, pick("prompt_builder_extra.json")


def refresh():
    """Recalcule les emplacements (après un export) : à appeler avant d'importer gui_app."""
    global SETTINGS_FILE, PROMPTS_DIR, BUILDER_EXTRA_FILE
    SETTINGS_FILE, PROMPTS_DIR, BUILDER_EXTRA_FILE = _resolve()


try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
refresh()


# ---------------------------------------------------------------------------------------------------------------
# Fenêtre d'export (lancée par gui.py au démarrage, ou à la main : python user_data.py)
# ---------------------------------------------------------------------------------------------------------------

def run_export_dialog(items, colors=None, master=None):
    """Fenêtre d'export. Renvoie « exported », « later » ou « ignored »."""
    import tkinter as tk
    from tkinter import messagebox

    from centering import center_window

    c = dict(BG="#2b2d31", TEXT="#e8e8e8", MUTED="#9a9ca0", ACCENT="#3b82f6", BORDER="#3c3f45")
    c.update(colors or {})
    own_root = master is None
    win = tk.Tk() if own_root else tk.Toplevel(master)
    win.title("Emaki — données personnelles")
    win.configure(bg=c["BG"])
    win.resizable(False, False)
    result = {"value": "later"}
    font, bold, small = ("Segoe UI", 10), ("Segoe UI Semibold", 11), ("Segoe UI", 9)

    frame = tk.Frame(win, bg=c["BG"], padx=20, pady=16)
    frame.pack(fill="both", expand=True)
    tk.Label(frame, text="Exporter vos données vers votre profil", bg=c["BG"], fg=c["TEXT"], font=bold).pack(
        anchor="w")
    tk.Label(frame, justify="left", bg=c["BG"], fg=c["MUTED"], font=font, wraplength=560,
             text=f"Emaki range désormais vos données personnelles dans :\n{DATA_DIR}\n\nCes données se trouvent "
                  "encore dans le dossier du programme. Une fois exportées, vous pourrez remplacer ou recloner "
                  "le programme sans les perdre.").pack(anchor="w", pady=(6, 10))
    checks = []
    for it in items:
        var = tk.BooleanVar(value=not it["conflict"])
        text = f"{it['label']}   ({it['rel']}{os.sep if it['rel'] == 'prompts' else ''})"
        if it["conflict"]:
            text += "\n      une autre version existe déjà dans emaki.data : cochez pour la remplacer (elle sera " \
                    "sauvegardée)"
        tk.Checkbutton(frame, text=text, variable=var, justify="left", anchor="w", bg=c["BG"], fg=c["TEXT"],
                       selectcolor=c["BG"], activebackground=c["BG"], activeforeground=c["TEXT"],
                       font=font).pack(anchor="w", fill="x")
        checks.append((var, it))
    mode = tk.StringVar(value="copy")
    box = tk.Frame(frame, bg=c["BG"])
    box.pack(anchor="w", pady=(12, 0))
    for value, label in (("copy", "Copier (les originaux restent dans le dossier du programme)"),
                         ("move", "Déplacer (les originaux sont supprimés après vérification de la copie)")):
        tk.Radiobutton(box, text=label, value=value, variable=mode, bg=c["BG"], fg=c["TEXT"], selectcolor=c["BG"],
                       activebackground=c["BG"], activeforeground=c["TEXT"], font=font).pack(anchor="w")
    tk.Label(frame, text="« Plus tard » : Emaki continue d'utiliser les données à leur emplacement actuel et "
                         "reposera la question au prochain lancement.", bg=c["BG"], fg=c["MUTED"], font=small,
             wraplength=560, justify="left").pack(anchor="w", pady=(10, 0))

    def chosen():
        return [it for var, it in checks if var.get()]

    def do_export():
        selected = chosen()
        if not selected:
            messagebox.showinfo("Emaki", "Cochez au moins un élément, ou choisissez « Plus tard ».", parent=win)
            return
        try:
            report = export(selected, move=mode.get() == "move")
        except OSError as e:
            messagebox.showerror("Emaki", f"L'export a échoué : {e}\n\nAucune donnée n'a été supprimée.", parent=win)
            return
        rest = [it for var, it in checks if not var.get()]
        messagebox.showinfo("Emaki", "Export terminé vers\n" + str(DATA_DIR) + "\n\n" + "\n".join(report)
                            + ("\n\nNon exporté (utilisé à son emplacement actuel) :\n"
                               + "\n".join(it["rel"] for it in rest) if rest else ""), parent=win)
        result["value"] = "exported"
        close()

    def do_ignore():
        if messagebox.askyesno("Emaki", "Ne plus proposer l'export de ces données ?\n\nEmaki continuera de les "
                                        "lire dans le dossier du programme. L'outil reste disponible :\n"
                                        "python user_data.py", parent=win):
            ignore(items)
            result["value"] = "ignored"
            close()

    def close():
        if own_root:
            win.quit()
        win.destroy()

    buttons = tk.Frame(frame, bg=c["BG"])
    buttons.pack(fill="x", pady=(16, 0))
    tk.Button(buttons, text="Exporter", command=do_export, bg=c["ACCENT"], fg="white", relief="flat", padx=16,
              pady=4, font=font, activebackground=c["ACCENT"], activeforeground="white").pack(side="right")
    tk.Button(buttons, text="Plus tard", command=close, relief="flat", padx=12, pady=4, font=font).pack(
        side="right", padx=(0, 8))
    tk.Button(buttons, text="Ne plus demander", command=do_ignore, relief="flat", padx=12, pady=4, font=font).pack(
        side="left")
    win.protocol("WM_DELETE_WINDOW", close)
    center_window(win)
    win.attributes("-topmost", True)
    win.focus_force()
    if own_root:
        win.mainloop()
    else:
        win.grab_set()
        win.wait_window()
    return result["value"]


if __name__ == "__main__":   # outil manuel : propose aussi les éléments mis de côté par « Ne plus demander »
    todo = pending(include_ignored=True)
    if todo:
        run_export_dialog(todo)
    else:
        print(f"Rien à exporter : les données personnelles sont déjà dans {DATA_DIR}")
