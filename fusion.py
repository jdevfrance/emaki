"""Fusion des consignes personnalisées d'Ollama avec les nouvelles consignes livrées par Emaki, façon WinMerge.

Les consignes personnalisées sont les fichiers JSON du dossier des données (emaki.data\\prompt_ia) ; elles
remplacent celles du code. Quand une nouvelle version d'Emaki change une consigne, ce module compare trois
versions de chaque fichier :
- « base » : la consigne livrée dont la copie personnelle est partie (copie gardée dans .base\\ au moment où
  Emaki écrit le fichier, sinon retrouvée dans l'historique des consignes livrées, historique.json.gz) ;
- « mine » : la copie personnelle (modifiable dans la fenêtre de fusion) ;
- « theirs » : la consigne livrée actuelle.
Chaque différence entre mine et theirs est classée : changement d'Emaki (la ligne personnelle est celle de la
base : on peut la prendre sans rien perdre), changement personnel (à garder), conflit (les deux ont changé).

Le texte des consignes (listes de lignes, longs textes) est comparé ligne par ligne ; les réglages (nombres,
cases, mots courts) sont listés à part. « _aide » suit toujours la consigne livrée. Rien n'est écrit sans
sauvegarde : l'ancienne version est copiée en <nom>.<date>.bak avant l'enregistrement.

Pas de Tk ici (testable seul) ; l'interface est dans gui_app.ConsignesMergeDialog.
"""
from __future__ import annotations

import copy
import datetime
import difflib
import gzip
import json
from pathlib import Path

import prompt_ia

HISTORY_FILE = prompt_ia.TEMPLATES_DIR / "historique.json.gz"
BASE_DIR = ".base"          # sous-dossier des copies de base, dans le dossier des consignes
HELP_KEY = "_aide"
TEXT_MIN = 60               # chaîne plus longue (ou sur plusieurs lignes) : du texte de consigne, pas un réglage

# Nature d'un bloc de différences
THEIRS = "emaki"            # changé par Emaki seulement : à prendre sans rien perdre
MINE = "toi"                # changé par toi seulement : à garder
CONFLICT = "conflit"        # changé des deux côtés
ADDED = "ajout"             # sans base connue : lignes ajoutées par Emaki (rien de ton côté)
UNKNOWN = "à voir"          # sans base connue : différence dont on ne sait pas qui l'a faite
TAKE_ALL = (THEIRS, ADDED)  # pris par « Tout prendre sauf conflits »
KIND_TEXT = {THEIRS: "changement d'Emaki", MINE: "ta modification", CONFLICT: "conflit", ADDED: "ajout d'Emaki",
             UNKNOWN: "à voir"}


# --- chemins dans le JSON ------------------------------------------------------------------------------------
def _item_id(item, index):
    """Repère d'un élément de liste d'objets (style…) : sa clé, sinon son libellé, sinon sa position."""
    if isinstance(item, dict):
        for k in ("key", "label", "name"):
            if item.get(k) not in (None, ""):
                return f"{k}={item[k]}"
    return f"#{index}"


def _is_text(value) -> bool:
    if isinstance(value, str):
        return len(value) > TEXT_MIN or "\n" in value
    return isinstance(value, list) and all(isinstance(x, str) for x in value) and (
        not value or len(value) > 2 or any(len(x) > TEXT_MIN for x in value))


def leaves(data, path=()):
    """(chemin, valeur) de chaque feuille : texte de consigne ou réglage ; « _aide » est laissé de côté."""
    if isinstance(data, dict):
        for k, v in data.items():
            if not path and k == HELP_KEY:
                continue
            yield from leaves(v, path + (k,))
    elif isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        for i, item in enumerate(data):
            yield from leaves(item, path + (("item", _item_id(item, i)),))
    else:
        yield path, data


def get_path(data, path, default=None):
    cur = data
    for part in path:
        if isinstance(part, tuple):
            if not isinstance(cur, list):
                return default
            found = [x for i, x in enumerate(cur) if _item_id(x, i) == part[1]]
            if not found:
                return default
            cur = found[0]
        else:
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
    return cur


_MISSING = object()


def set_path(data, path, value, template=None):
    """Écrit value au chemin (crée ce qui manque, en reprenant l'élément de liste de template s'il existe).
    value _MISSING : supprime la clé."""
    cur = data
    for n, part in enumerate(path[:-1]):
        if isinstance(part, tuple):
            found = [x for i, x in enumerate(cur) if _item_id(x, i) == part[1]]
            if not found:
                src = get_path(template, path[:n + 1]) if template is not None else None
                cur.append(copy.deepcopy(src) if isinstance(src, dict) else {})
                found = [cur[-1]]
            cur = found[0]
        else:
            nxt = path[n + 1]
            if part not in cur or not isinstance(cur[part], (dict, list)):
                cur[part] = [] if isinstance(nxt, tuple) else {}
            cur = cur[part]
    last = path[-1]
    if value is _MISSING:
        if isinstance(cur, dict):
            cur.pop(last, None)
    else:
        cur[last] = value


def path_label(path) -> str:
    out = []
    for part in path:
        if isinstance(part, tuple):
            out.append(part[1].split("=", 1)[-1])
        else:
            out.append(str(part))
    return " › ".join(out)


def text_lines(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return value.split("\n")
    return [str(x) for x in value]


def lines_value(lines, like):
    """Les lignes, au format de la valeur d'origine (liste de lignes, ou texte sur plusieurs lignes)."""
    if isinstance(like, str):
        return "\n".join(lines)
    return list(lines)


# --- historique et base --------------------------------------------------------------------------------------
def load_history(path=None) -> dict:
    path = Path(path or HISTORY_FILE)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, EOFError):
        return {}


def update_history(path=None, files=None) -> list:
    """Ajoute à l'historique les consignes livrées actuelles qui n'y sont pas encore (lancé avec --templates).
    Renvoie les noms ajoutés."""
    path = Path(path or HISTORY_FILE)
    history = load_history(path)
    added = []
    for name, content in (files or prompt_ia.default_files()).items():
        versions = history.setdefault(name, [])
        if content not in versions:
            versions.append(content)
            added.append(name)
    if added or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, separators=(",", ":"))
    return added


def save_base(folder, name, content):
    """Garde la consigne livrée dont part la copie personnelle (base de la prochaine fusion)."""
    try:
        d = Path(folder) / BASE_DIR
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def _score(mine, candidate) -> int:
    """Ressemblance : lignes de texte et réglages identiques."""
    score = 0
    cand = dict(leaves(candidate))
    for path, value in leaves(mine):
        other = cand.get(path)
        if _is_text(value) or _is_text(other):
            a, b = text_lines(value), text_lines(other)
            matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
            score += sum(block.size for block in matcher.get_matching_blocks())
        elif other == value:
            score += 1
    return score


def find_base(name, mine, folder=None, history=None):
    """Consigne livrée dont part la copie : celle gardée dans .base, sinon la version de l'historique (ou la
    consigne actuelle) qui lui ressemble le plus. None si aucune ne lui ressemble assez."""
    if folder:
        try:
            return json.loads((Path(folder) / BASE_DIR / name).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            pass
    candidates = list((history if history is not None else load_history()).get(name, []))
    current = prompt_ia.default_files().get(name)
    if current is not None and current not in candidates:
        candidates.append(current)
    if not candidates:
        return None
    total = sum(len(text_lines(v)) if _is_text(v) else 1 for _, v in leaves(mine)) or 1
    best, best_score = None, -1
    for cand in candidates:   # à égalité, la plus récente
        s = _score(mine, cand)
        if s >= best_score:
            best, best_score = cand, s
    return best if best_score >= 0.5 * total else None


# --- comparaison -------------------------------------------------------------------------------------------
def _same_as(base_lines, lines):
    """Indices des lignes de lines reprises telles quelles de base_lines."""
    matcher = difflib.SequenceMatcher(None, base_lines, lines, autojunk=False)
    kept = set()
    for block in matcher.get_matching_blocks():
        kept.update(range(block.b, block.b + block.size))
    return kept


def text_blocks(mine, theirs, base=None):
    """Différences entre deux listes de lignes : liste de dict(kind, i1, i2, j1, j2) (mine[i1:i2] contre
    theirs[j1:j2]), plus les plages identiques (kind « same »)."""
    matcher = difflib.SequenceMatcher(None, mine, theirs, autojunk=False)
    mine_kept = _same_as(base, mine) if base is not None else None
    theirs_kept = _same_as(base, theirs) if base is not None else None
    out = []
    pieces = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1 and i2 - i1 > 1:   # lignes remplacées une à une : un bloc par
            pieces += [("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]   # ligne
        else:
            pieces.append((tag, i1, i2, j1, j2))
    for tag, i1, i2, j1, j2 in pieces:
        if tag == "equal":
            out.append(dict(kind="same", i1=i1, i2=i2, j1=j1, j2=j2))
            continue
        if base is None:
            kind = ADDED if i1 == i2 else UNKNOWN
        else:
            mine_changed = any(i not in mine_kept for i in range(i1, i2))
            theirs_changed = any(j not in theirs_kept for j in range(j1, j2))
            if mine_changed and theirs_changed:
                kind = CONFLICT
            elif mine_changed:
                kind = MINE
            else:
                kind = THEIRS   # lignes d'origine chez toi : changées ou supprimées par Emaki
        out.append(dict(kind=kind, i1=i1, i2=i2, j1=j1, j2=j2))
    return out


def rows(mine, theirs, blocks):
    """Lignes alignées pour l'affichage côte à côte : (ligne de gauche ou None, ligne de droite ou None,
    indice du bloc, indice de la ligne réelle à gauche ou None)."""
    out = []
    for n, b in enumerate(blocks):
        left = list(range(b["i1"], b["i2"]))
        right = list(range(b["j1"], b["j2"]))
        for k in range(max(len(left), len(right))):
            li = left[k] if k < len(left) else None
            rj = right[k] if k < len(right) else None
            out.append((mine[li] if li is not None else None, theirs[rj] if rj is not None else None, n, li))
    return out


def take_block(mine, theirs, block):
    """Nouvelle liste de lignes : le bloc de gauche remplacé par celui de droite."""
    return mine[:block["i1"]] + theirs[block["j1"]:block["j2"]] + mine[block["i2"]:]


# --- fichier entier ----------------------------------------------------------------------------------------
class FileMerge:
    """Fusion d'un fichier de consignes : copie de travail (modifiable), consigne livrée, base."""

    def __init__(self, name, mine, theirs, base=None):
        self.name = name
        self.original = copy.deepcopy(mine)
        self.mine = copy.deepcopy(mine)
        self.theirs = theirs
        self.base = base
        if HELP_KEY in theirs:   # l'aide suit toujours la consigne livrée
            self.mine[HELP_KEY] = copy.deepcopy(theirs[HELP_KEY])

    # sections de texte et réglages
    def _paths(self):
        seen, out = set(), []
        for src in (self.theirs, self.mine):
            for path, value in leaves(src):
                if path not in seen:
                    seen.add(path)
                    out.append(path)
        return out

    def text_paths(self):
        return [p for p in self._paths()
                if _is_text(get_path(self.theirs, p)) or _is_text(get_path(self.mine, p))]

    def setting_paths(self):
        texts = set(self.text_paths())
        return [p for p in self._paths() if p not in texts]

    def lines(self, path, side="mine"):
        src = {"mine": self.mine, "theirs": self.theirs, "base": self.base}[side]
        if src is None:
            return None
        value = get_path(src, path, _MISSING)
        if value is _MISSING:   # section absente (de la base aussi : elle n'existait pas encore)
            return []
        return text_lines(value)

    def blocks(self, path):
        return text_blocks(self.lines(path), self.lines(path, "theirs"), self.lines(path, "base")
                           if self.base is not None else None)

    def set_lines(self, path, lines):
        like = get_path(self.mine, path, _MISSING)
        if like is _MISSING:
            like = get_path(self.theirs, path, [])
            if not lines:   # section absente de ta copie et laissée vide : on ne la crée pas
                return
        set_path(self.mine, path, lines_value(lines, like), self.theirs)

    def take(self, path, block):
        self.set_lines(path, take_block(self.lines(path), self.lines(path, "theirs"), block))

    def settings(self):
        """Réglages qui diffèrent : dict(path, mine, theirs, base, kind) ; valeur absente : _MISSING."""
        out = []
        for path in self.setting_paths():
            m = get_path(self.mine, path, _MISSING)
            t = get_path(self.theirs, path, _MISSING)
            if m == t:
                continue
            b = get_path(self.base, path, _MISSING) if self.base is not None else None
            if self.base is None:
                kind = ADDED if m is _MISSING else UNKNOWN
            elif m == b:
                kind = THEIRS
            elif t == b:
                kind = MINE
            else:
                kind = CONFLICT
            out.append(dict(path=path, mine=m, theirs=t, base=b, kind=kind))
        return out

    def take_setting(self, path):
        t = get_path(self.theirs, path, _MISSING)
        set_path(self.mine, path, copy.deepcopy(t) if t is not _MISSING else _MISSING, self.theirs)

    def set_setting(self, path, value):
        set_path(self.mine, path, value, self.theirs)

    # bilan
    def counts(self) -> dict:
        counts = {THEIRS: 0, MINE: 0, CONFLICT: 0, ADDED: 0, UNKNOWN: 0}
        for path in self.text_paths():
            for b in self.blocks(path):
                if b["kind"] != "same":
                    counts[b["kind"]] += 1
        for s in self.settings():
            counts[s["kind"]] += 1
        return counts

    def take_all(self) -> int:
        """Prend tous les changements d'Emaki (et les ajouts), sauf les conflits. Renvoie le nombre pris."""
        n = 0
        for path in self.text_paths():
            for b in reversed(self.blocks(path)):   # de la fin vers le début : les indices restent justes
                if b["kind"] in TAKE_ALL:
                    self.take(path, b)
                    n += 1
        for s in self.settings():
            if s["kind"] in TAKE_ALL:
                self.take_setting(s["path"])
                n += 1
        return n

    def changed(self) -> bool:
        reference = copy.deepcopy(self.original)
        if HELP_KEY in self.theirs:
            reference[HELP_KEY] = self.theirs[HELP_KEY]
        return self.mine != reference

    def summary(self) -> str:
        c = self.counts()
        emaki = c[THEIRS] + c[ADDED]
        parts = []
        if emaki:
            parts.append(f"{emaki} changement{'s' if emaki > 1 else ''} d'Emaki")
        if c[CONFLICT]:
            parts.append(f"{c[CONFLICT]} conflit{'s' if c[CONFLICT] > 1 else ''}")
        if c[UNKNOWN]:
            parts.append(f"{c[UNKNOWN]} à voir")
        if c[MINE]:
            parts.append(f"{c[MINE]} de toi")
        return ", ".join(parts) or "identique"


def pending(folder=None, history=None) -> list:
    """Fichiers personnalisés qui diffèrent de la consigne livrée : liste de FileMerge (fichier illisible :
    dict(name, error))."""
    folder = Path(folder or prompt_ia.DATA_DIR)
    history = load_history() if history is None else history
    out = []
    for name, theirs in prompt_ia.default_files().items():
        path = folder / name
        if not path.is_file():
            continue
        try:
            mine = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(mine, dict):
                raise ValueError("le fichier ne contient pas un objet JSON")
        except (OSError, ValueError) as e:
            out.append(dict(name=name, error=str(e)))
            continue
        merge = FileMerge(name, mine, theirs, find_base(name, mine, folder, history))
        if any(merge.counts().values()):
            out.append(merge)
    return out


def needs_update(merges) -> int:
    """Nombre de fichiers où Emaki a des changements à proposer (hors tes seules modifications)."""
    n = 0
    for m in merges:
        if isinstance(m, dict):
            continue
        c = m.counts()
        if c[THEIRS] + c[ADDED] + c[CONFLICT] + c[UNKNOWN]:
            n += 1
    return n


def save(folder, merge: FileMerge) -> Path | None:
    """Enregistre la copie de travail : ancienne version copiée en <nom>.<date>.bak (et sa base en
    .base\\<nom>.<date>.bak), puis la nouvelle, et la consigne livrée gardée comme base de la prochaine fusion.
    Renvoie le chemin de la sauvegarde."""
    folder = Path(folder)
    path = folder / merge.name
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    backup = None
    if path.exists():
        backup = folder / f"{merge.name}.{stamp}.bak"
        backup.write_bytes(path.read_bytes())
        base_path = folder / BASE_DIR / merge.name
        if base_path.exists():
            (folder / BASE_DIR / f"{merge.name}.{stamp}.bak").write_bytes(base_path.read_bytes())
    path.write_text(json.dumps(merge.mine, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_base(folder, merge.name, merge.theirs)
    merge.original = copy.deepcopy(merge.mine)
    merge.base = copy.deepcopy(merge.theirs)
    return backup


def restore(folder, name, backup) -> bool:
    """Remet la version sauvegardée (bouton « Revenir à ma version d'avant ») et la base qui allait avec."""
    folder, backup = Path(folder), Path(backup)
    try:
        (folder / name).write_bytes(backup.read_bytes())
        stamp = backup.name[len(name) + 1:-len(".bak")]
        old_base = folder / BASE_DIR / f"{name}.{stamp}.bak"
        base_path = folder / BASE_DIR / name
        if old_base.exists():
            base_path.write_bytes(old_base.read_bytes())
        elif base_path.exists():   # pas de base avant : elle sera retrouvée dans l'historique
            base_path.unlink()
        return True
    except OSError:
        return False
