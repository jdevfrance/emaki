"""Prompts par catégories : une case par catégorie, dans l'ordre où le modèle lit les phrases.

Chroma (texte → image) : genre et plan d'abord, puis la disposition et chaque personne (plusieurs personnes),
le visage, la pose, l'action, le corps, les vêtements, les objets, le décor, la lumière, la caméra et le rendu
(ordre de la consigne d'Ollama, vérifié par la calibration).
Wan (image → vidéo) : l'image de départ donne déjà le sujet, la scène et le style ; le prompt dit surtout ce qui
bouge et la caméra : sujet (qui bouge, court), chaque personne, action dans l'ordre, objets en mouvement,
mouvements secondaires, caméra, fin du plan, ambiance.

Le texte envoyé au modèle est la suite des cases remplies, dans cet ordre (join). Entre les parties d'Emaki et
avec Ollama, un prompt circule sous forme étiquetée : une ligne par catégorie, « [LIGHTING] … » (labeled) ; parse
relit cette forme (étiquettes inconnues ou d'un autre modèle : rangées au plus proche, sinon en texte libre),
plain la remet en texte suivi. Un texte sans étiquette va entier dans « Texte libre ».

Pas de Tk ici (testable seul) ; les cases sont dans gui_app.PromptPartsEditor.
"""
from __future__ import annotations

import re

FREE = "FREE"
PERSON = "PERSON"

# (étiquette, libellé, aide) dans l'ordre de lecture du modèle ; PERSON : une case par personne (＋ Personne)
CHROMA = (
    ("MEDIUM", "Genre, plan, sujet", "Le genre de photo, le type de plan et le sujet : « A black and white "
                                       "full-body studio photograph of a man in his thirties ». Avec plusieurs "
                                       "personnes : leur nombre."),
    ("ARRANGEMENT", "Disposition", "Plusieurs personnes : qui est où (gauche, droite, devant, derrière), dans "
                                   "quel sens chacun regarde, les tailles, les contacts."),
    (PERSON, "Personne", "Tout sur cette personne, avec son étiquette (« The man on the left… ») : visage, "
                         "cheveux, pose, ce qu'elle fait, corps, vêtements."),
    ("FACE", "Visage, cheveux", "Visage, cheveux, expression, regard."),
    ("POSE", "Pose, orientation", "Position du corps, de face ou de profil (vers quel bord), poids, bras, "
                                  "mains, jambes, tête."),
    ("ACTION", "Action, interaction", "Ce que fait le sujet, ce qu'il tient, avec qui ou avec quoi il est en "
                                      "contact."),
    ("BODY", "Corps", "Carrure, proportions, muscles, peau, pilosité, nudité : ce qui est visible et ce qui est "
                      "couvert."),
    ("CLOTHING", "Vêtements, accessoires", "Ce qui est porté, matière, coupe, façon de tomber."),
    ("OBJECTS", "Objets", "Les objets de la scène et leur état (un verre renversé, une moto, des papiers au sol)."),
    ("SETTING", "Décor", "Le lieu, le fond, les surfaces."),
    ("LIGHTING", "Lumière", "Direction, dureté, contraste, couleur, ombres."),
    ("CAMERA", "Caméra, cadrage", "Hauteur et angle, focale, profondeur de champ, recadrage exact, place du "
                                  "sujet dans l'image."),
    ("RENDERING", "Rendu", "Noir et blanc ou couleur, grain, tirage, réalisme."),
    (FREE, "Texte libre", "Ce qui n'entre dans aucune case (texte collé ou ancien prompt : ✂ Répartir le range)."),
)

WAN = (
    ("SUBJECT", "Sujet, disposition", "Qui bouge, en une phrase courte (l'image de départ montre déjà le "
                                      "sujet) ; avec plusieurs personnes, leur place."),
    (PERSON, "Personne", "Ce que fait cette personne, avec son étiquette (« The man on the left… »)."),
    ("ACTION", "Action, dans l'ordre", "Les gestes du personnage, l'un après l'autre (« he walks…, then "
                                       "stops… »)."),
    ("OBJECTS", "Objets en mouvement", "Ce que font les objets, véhicules, animaux (la porte claque, la voiture "
                                       "démarre)."),
    ("SECONDARY", "Mouvements secondaires", "Cheveux, vêtements, poussière, eau, feuillage."),
    ("CAMERA", "Caméra", "Le mouvement de caméra (ou caméra fixe) et sa vitesse."),
    ("ENDING", "Fin du plan", "Où est le sujet à la fin, dans le cadre (garde le personnage dans l'image)."),
    ("MOOD", "Ambiance", "Courte : l'ambiance, le rythme (le style vient de l'image)."),
    (FREE, "Texte libre", "Ce qui n'entre dans aucune case (texte collé ou ancien prompt : ✂ Répartir le range)."),
)

SCHEMES = {"chroma": CHROMA, "wan": WAN}

# autres noms d'étiquettes (Ollama ne suit pas toujours la liste) ; puis passage d'un modèle à l'autre
SYNONYMS = {
    "GENRE": "MEDIUM", "SHOT": "MEDIUM", "MEDIUM AND GENRE": "MEDIUM", "STYLE AND SUBJECT": "MEDIUM",
    "PEOPLE": "ARRANGEMENT", "COMPOSITION": "ARRANGEMENT", "LAYOUT": "ARRANGEMENT", "PLACEMENT": "ARRANGEMENT",
    "PERSONNE": PERSON, "PERSON": PERSON, "CHARACTER": PERSON,
    "HAIR": "FACE", "FACE AND HAIR": "FACE", "HEAD": "FACE", "EXPRESSION": "FACE",
    "BODY POSE": "POSE", "POSTURE": "POSE", "ORIENTATION": "POSE",
    "ACTIONS": "ACTION", "INTERACTION": "ACTION", "INTERACTIONS": "ACTION", "MOTION": "ACTION",
    "MOVEMENT": "ACTION", "MOVEMENTS": "ACTION", "MAIN MOTION": "ACTION", "PRIMARY MOTION": "ACTION",
    "BODY AND NUDITY": "BODY", "NUDITY": "BODY", "ANATOMY": "BODY", "SKIN": "BODY",
    "CLOTHES": "CLOTHING", "OUTFIT": "CLOTHING", "ACCESSORIES": "CLOTHING", "WARDROBE": "CLOTHING",
    "OBJECT": "OBJECTS", "PROPS": "OBJECTS", "PROP": "OBJECTS", "OBJECT MOTION": "OBJECTS",
    "BACKGROUND": "SETTING", "LOCATION": "SETTING", "SCENE": "SETTING", "ENVIRONMENT": "SETTING",
    "LIGHT": "LIGHTING", "LIGHTS": "LIGHTING",
    "CAMERA AND CROP": "CAMERA", "FRAMING": "CAMERA", "CROP": "CAMERA", "CAMERA MOVEMENT": "CAMERA",
    "STYLE": "RENDERING", "RENDER": "RENDERING", "LOOK": "RENDERING", "FINISH": "RENDERING",
    "SECONDARY MOTION": "SECONDARY", "SECONDARY MOVEMENT": "SECONDARY", "ENVIRONMENTAL EFFECTS": "SECONDARY",
    "END": "ENDING", "FINAL": "ENDING", "END POSITION": "ENDING", "FINAL POSITION": "ENDING",
    "ATMOSPHERE": "MOOD", "PACE": "MOOD",
    "OTHER": FREE, "EXTRA": FREE, "NOTES": FREE, "TEXTE LIBRE": FREE,
}
CROSS = {   # étiquette d'un modèle lue dans l'autre
    "wan": {"MEDIUM": "SUBJECT", "ARRANGEMENT": "SUBJECT", "FACE": "SUBJECT", "POSE": "SUBJECT",
            "BODY": "SUBJECT", "CLOTHING": "SUBJECT", "SETTING": FREE, "LIGHTING": "MOOD", "RENDERING": "MOOD"},
    "chroma": {"SUBJECT": "MEDIUM", "SECONDARY": FREE, "ENDING": "POSE", "MOOD": "RENDERING"},
}

LABEL_RE = re.compile(r"\*{0,2}\[\s*\*{0,2}\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ ,/&'’-]*?)\s*(\d*)\s*\*{0,2}\s*\]\*{0,2}\s*:?")
END_PUNCT = ".!?;:…\"'»)"


# libellés français des cases (affichage « [Lumière] … » dans les fenêtres ✨ et 🔁) relus comme étiquettes
for _scheme in (CHROMA, WAN):
    for _tag, _label, _ in _scheme:
        SYNONYMS.setdefault(" ".join(_label.upper().replace("’", "'").split()), _tag)


def tags(scheme="chroma"):
    return [t for t, _, _ in SCHEMES[scheme]]


def label_of(tag, scheme="chroma", index=None):
    for t, label, _ in SCHEMES[scheme]:
        if t == tag:
            return f"{label} {index}" if tag == PERSON and index else label
    return tag


def help_of(tag, scheme="chroma"):
    return next((h for t, _, h in SCHEMES[scheme] if t == tag), "")


class PromptParts:
    """Les cases d'un prompt : values (étiquette -> texte) et persons (texte de chaque personne)."""

    def __init__(self, scheme="chroma", values=None, persons=None):
        self.scheme = scheme if scheme in SCHEMES else "chroma"
        self.values = {t: "" for t in tags(self.scheme) if t != PERSON}
        self.values.update({k: v for k, v in (values or {}).items() if k in self.values})
        self.persons = list(persons or [])
        self.negative = ""   # bloc négatif trouvé dans le texte relu (jamais envoyé avec le prompt)

    def copy(self):
        return PromptParts(self.scheme, dict(self.values), list(self.persons))

    def is_empty(self):
        return not any(v.strip() for v in self.values.values()) and not any(p.strip() for p in self.persons)

    def ordered(self):
        """[(étiquette, numéro de personne ou None, texte)] dans l'ordre de lecture du modèle (cases vides
        comprises)."""
        out = []
        for t in tags(self.scheme):
            if t == PERSON:
                out += [(PERSON, i + 1, p) for i, p in enumerate(self.persons)]
            else:
                out.append((t, None, self.values.get(t, "")))
        return out

    def join(self) -> str:
        """Texte envoyé au modèle : les cases remplies bout à bout ; une case suivie d'une autre finit par une
        ponctuation (un point ajouté au besoin) ; la dernière garde sa fin telle quelle."""
        pieces = [" ".join(text.split()) for _, _, text in self.ordered()]
        pieces = [p for p in pieces if p]
        return " ".join(p if k == len(pieces) - 1 or p[-1] in END_PUNCT else p + "."
                        for k, p in enumerate(pieces))

    def only_free(self) -> bool:
        """Tout le prompt est dans « Texte libre » (ancien prompt, réponse sans catégories) : il circule tel quel."""
        return not self.persons and all(not v.strip() for t, v in self.values.items() if t != FREE)

    def display(self) -> str:
        """Comme labeled, avec les libellés français (« [Lumière] … ») : lisible et relu par parse."""
        if self.only_free():
            return self.values[FREE].strip()
        lines = []
        for tag, n, text in self.ordered():
            text = " ".join(text.split())
            if text:
                lines.append(f"[{label_of(tag, self.scheme, n)}] {text}")
        return "\n".join(lines)

    def labeled(self) -> str:
        """Forme étiquetée (une ligne par case remplie) : entre les onglets, avec Ollama, dans les fichiers. Tout en
        texte libre : le texte seul, sans étiquette."""
        if self.only_free():
            return self.values[FREE].strip()
        lines = []
        for tag, n, text in self.ordered():
            text = " ".join(text.split())
            if text:
                lines.append(f"[{tag}{' ' + str(n) if n else ''}] {text}")
        return "\n".join(lines)


def _norm(name: str, scheme: str) -> str:
    name = " ".join(name.upper().replace("_", " ").replace("’", "'").split())
    tag = SYNONYMS.get(name, name)
    if tag not in tags(scheme):
        tag = CROSS.get(scheme, {}).get(tag, tag)
    return tag if tag in tags(scheme) else FREE


def _known(name: str) -> bool:
    """Étiquette connue (d'un des deux modèles, ou un de ses autres noms) : sinon, c'est du texte."""
    return (_norm(name, "chroma") != FREE or _norm(name, "wan") != FREE
            or " ".join(name.upper().split()) in ("FREE", "TEXTE LIBRE", "OTHER", "EXTRA", "NOTES"))


def has_labels(text: str) -> bool:
    text = normalize_labels(text or "")
    return any(_known(m.group(1)) for m in LABEL_RE.finditer(text))


def guess_scheme(text: str, default="chroma") -> str:
    found = {m.group(1).strip().upper() for m in LABEL_RE.finditer(text or "")}
    wan_only = {"SUBJECT", "SECONDARY", "ENDING", "MOOD"} & found
    chroma_only = {"MEDIUM", "FACE", "POSE", "BODY", "CLOTHING", "SETTING", "LIGHTING", "RENDERING",
                   "ARRANGEMENT"} & found
    if wan_only and not chroma_only:
        return "wan"
    if chroma_only and not wan_only:
        return "chroma"
    return default


_LINE_LABELS = None
_INLINE_LABELS = None


def _line_labels():
    """Formes d'étiquette en début de ligne qu'écrivent souvent les modèles locaux au lieu des crochets :
    « MEDIUM: … », « **MEDIUM:** … », « - Lighting: … », « ### MEDIUM », « **MEDIUM** » seul sur sa ligne.
    Seulement pour les vrais noms de catégories (et leurs autres noms), suivis de deux-points ou en titre."""
    global _LINE_LABELS
    if _LINE_LABELS is None:
        names = set(SYNONYMS) | {t for scheme in SCHEMES.values() for t, _, _ in scheme}
        names |= {n.replace(" ", "_") for n in names}
        alt = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
        name = r"(" + alt + r")(?:[ \t]+(\d+))?"
        _LINE_LABELS = re.compile(
            r"^[ \t]*(?:[-*•][ \t]+)?\*{0,2}[ \t]*" + name + r"[ \t]*\*{0,2}[ \t]*[:：][ \t]*\*{0,2}[ \t]*"   # NOM: …
            r"|^[ \t]*#{1,6}[ \t]*\*{0,2}[ \t]*" + name.replace("(", "(?P<h>", 1) + r"[ \t]*\*{0,2}[ \t]*[:：]?[ \t]*$"
            r"|^[ \t]*\*\*[ \t]*" + name.replace("(", "(?P<b>", 1) + r"[ \t]*\*\*[ \t]*$",
            re.IGNORECASE | re.MULTILINE)
    return _LINE_LABELS


def _inline_labels():
    """Étiquettes au milieu d'une ligne (« … SUBJECT: The man. ACTION: He walks. ») : seulement en MAJUSCULES,
    suivies de deux-points (une phrase ordinaire n'est pas prise pour une étiquette)."""
    global _INLINE_LABELS
    if _INLINE_LABELS is None:
        names = {n for n in set(SYNONYMS) | {t for sc in SCHEMES.values() for t, _, _ in sc} if n == n.upper()}
        names |= {n.replace(" ", "_") for n in names}
        alt = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
        _INLINE_LABELS = re.compile(r"(?<![\w\[])\*{0,2}(" + alt + r")(?:[ \t]+(\d+))?\*{0,2}[ \t]*[:：](?!\d)\*{0,2}[ \t]*")
    return _INLINE_LABELS


def normalize_labels(text: str) -> str:
    """Met les étiquettes écrites autrement (« MEDIUM: », « **MEDIUM:** », « ### MEDIUM », « … ACTION: … » au milieu
    d'une ligne) sous la forme « [MEDIUM] »."""
    if not text or "\n" not in text and ":" not in text and "#" not in text and "：" not in text:
        return text or ""

    def to_bracket(m):
        groups = [g for g in m.groups() if g is not None]
        label, number = groups[0], (groups[1] if len(groups) > 1 and groups[1] and groups[1].isdigit() else "")
        return f"[{label.replace('_', ' ')}{' ' + number if number else ''}] "
    text = _line_labels().sub(to_bracket, text)
    return _inline_labels().sub(lambda m: " " + to_bracket(m), text).replace("  [", " [").lstrip(" ") \
        if _inline_labels().search(text) else text


def parse(text: str, scheme="chroma") -> PromptParts:
    """Relit un prompt étiqueté ; sans étiquette, tout va dans « Texte libre »."""
    parts = PromptParts(scheme)
    text, parts.negative = split_negative((text or "").strip())   # « [NEGATIVE] … » : hors des cases
    text = normalize_labels(text)
    if not text:
        return parts
    matches = [m for m in LABEL_RE.finditer(text) if _known(m.group(1))]
    if not matches:
        parts.values[FREE] = text
        return parts

    def add(tag, n, chunk):
        chunk = " ".join(chunk.split()).strip(" -–—•*")
        if not chunk:
            return
        if tag == PERSON:
            i = max(int(n) - 1, 0) if n else len(parts.persons)
            while len(parts.persons) <= i:
                parts.persons.append("")
            parts.persons[i] = (parts.persons[i] + " " + chunk).strip()
        else:
            parts.values[tag] = (parts.values[tag] + " " + chunk).strip()

    add(FREE, None, text[:matches[0].start()])
    for k, m in enumerate(matches):
        end = matches[k + 1].start() if k + 1 < len(matches) else len(text)
        add(_norm(m.group(1), scheme), m.group(2), text[m.end():end])
    parts.persons = [p for p in parts.persons if p.strip()] if any(p.strip() for p in parts.persons) else []
    return parts


def plain(text: str, scheme=None) -> str:
    """Le prompt tel que le modèle doit le lire : sans étiquette (un texte sans étiquette est rendu tel quel)."""
    text = text or ""
    if not has_labels(text):
        return text.strip()
    return parse(text, scheme or guess_scheme(text)).join()


def canonical(text: str, scheme=None) -> str:
    """Forme de comparaison : deux prompts qui donnent le même texte au modèle (rangés ou non dans les cases)
    ont la même forme."""
    text = text or ""
    return parse(text, scheme or guess_scheme(text)).join()


def same(a: str, b: str, scheme=None) -> bool:
    return canonical(a, scheme) == canonical(b, scheme)


def labeled(text: str, scheme="chroma") -> str:
    """Forme étiquetée d'un texte (étiqueté ou non) pour ce modèle."""
    return parse(text, scheme).labeled()


def display(text: str, scheme="chroma") -> str:
    """Forme lisible d'un prompt (étiqueté ou non) : une ligne par case, libellé français entre crochets."""
    return parse(text, scheme).display()


def format_help(scheme="chroma", several=False) -> str:
    """Consigne de format pour Ollama : une ligne par catégorie, avec son étiquette, dans l'ordre."""
    rows = []
    for tag, _, _ in SCHEMES[scheme]:
        if tag == FREE:
            continue
        if tag == PERSON:
            rows.append("[PERSON 1], [PERSON 2]… (only with several people: everything about that person, "
                        "starting with his or her label)")
        else:
            rows.append(f"[{tag}]")
    return ("Write the prompt as labeled lines, one line per category, in this order: " + ", ".join(rows)
            + ". Each line starts with its label in square brackets, then full English sentences. Leave out a "
              "category with nothing to say. Write nothing else in the prompt.")


# --- prompt négatif glissé dans le prompt positif ----------------------------------------------------------
# Un modèle d'Ollama, un copier-coller (« NEGATIVE: … ») ou un texte de plans peut laisser un bloc négatif dans le
# prompt : le modèle lirait alors ces mots comme ce qu'il faut montrer. split_negative le sépare ; guard s'en sert
# juste avant l'appel au modèle (Chroma, SDXL, Wan, S2V).
_NEG_WORDS = (r"negative[_ ]?prompts?|neg(?:ative)?[_ ]prompt|prompts?\s+n[ée]gatifs?|n[ée]gatifs?|negatives?"
              r"|undesired|unwanted|to\s+avoid|avoid")
# En début de ligne (titre markdown, gras, étiquette entre crochets…), suivi de « : », « - » ou seul sur sa ligne
_NEG_LINE = re.compile(r"^[ \t>#*_`\-•]*\[?\s*(?:" + _NEG_WORDS + r")\s*\]?(?:\s*\([^)\n]{0,40}\))?[ \t*_`]*"
                       r"(?:[:：\-–—]|(?=\n)|$)", re.IGNORECASE | re.MULTILINE)
# Dans une ligne : seulement avec « : » (« … sofa. Negative prompt: blurry »), ou l'étiquette « [NEGATIVE] »
_NEG_INLINE = re.compile(r"(?:(?<=\s)|(?<=^)|(?<=[.;,]))[*_`]*(?:(?i:negative[_ ]?prompts?|neg(?:ative)?[_ ]prompt"
                         r"|prompts?\s+n[ée]gatifs?|n[ée]gatifs?)|NEGATIVES?)(?:\s*\([^)\n]{0,40}\))?[*_`]*\s*[:：]"
                         r"|\[\s*(?i:negative(?:\s+prompt)?|n[ée]gatif)\s*\]", re.MULTILINE)
# Ce qui suit le négatif et n'en fait plus partie : un autre bloc de la réponse d'Ollama
# (ou une ligne de catégorie : « [CAMERA] … », « LIGHTING: … ») ; un négatif est une liste de termes, sans étiquette
_NEG_END = re.compile(r"^[ \t>#*_`]*\[?(?:PROMPT|FORMAT|SETTINGS|NOTES?|ISSUES|ADVICE|TITLE|CUT|SECONDS|REDRAW)\]?"
                      r"[ \t*_`]*(?::|$)|^[ \t*]*\[\s*[A-Za-zÀ-ÿ]|^[ \t*]*[A-Z][A-Z_]{2,}(?:[ \t]+\d+)?[ \t*]*[:：]",
                      re.IGNORECASE | re.MULTILINE)


def split_negative(text: str) -> tuple[str, str]:
    """(prompt sans bloc négatif, termes négatifs trouvés sur une ligne) ; texte rendu tel quel s'il n'y en a pas.
    « colour negative film », « a negative space » restent dans le prompt (ni « : » ni début de ligne)."""
    text = text or ""
    found = []
    while True:
        m = _NEG_LINE.search(text)
        inline = _NEG_INLINE.search(text)
        if inline and (not m or inline.start() < m.start()):
            m = inline
        if not m:
            break
        end = _NEG_END.search(text, m.end())
        stop = end.start() if end else len(text)
        block = text[m.end():stop].strip(" \t\r\n*_`")
        if block:
            lines = (" ".join(line.split()).strip(" ,-•*") for line in block.splitlines())
            found.append(", ".join(line for line in lines if line))
        text = text[:m.start()].rstrip(" \t\r\n") + ("\n" + text[stop:] if stop < len(text) else "")
    if not found:
        return text, ""
    return text.strip(), ", ".join(f for f in found if f)


def _terms(text):
    return [" ".join(t.split()).strip(" .;:") for t in re.split(r"[,\n]", text or "") if t.strip(" \t\r.;:")]


def merge_terms(first: str, second: str) -> str:
    """first puis les termes de second qu'il n'a pas déjà (casse ignorée)."""
    seen = {t.lower() for t in _terms(first)}
    extra = [t for t in _terms(second) if t.lower() not in seen and not seen.add(t.lower())]
    first = ", ".join(line.strip(" \t\r,") for line in (first or "").splitlines() if line.strip(" \t\r,"))
    return ", ".join(x for x in [first] + extra if x)


def shared_terms(prompt: str, negative: str, limit=8) -> list:
    """Termes du négatif qui sont aussi écrits dans le prompt (mots entiers, casse ignorée) : le modèle reçoit les
    deux consignes à la fois (et à CFG 1, seule celle du prompt compte)."""
    low = " " + " ".join(re.sub(r"[^\w'-]+", " ", plain(prompt or "").lower()).split()) + " "
    out = []
    for term in _terms(negative):
        term = re.sub(r"^\(+|(:[\d.]+)?\)+$", "", term).strip()   # « (blurry:1.2) » → blurry
        key = " ".join(re.sub(r"[^\w'-]+", " ", term.lower()).split())
        if len(key) > 2 and f" {key} " in low and term not in out:
            out.append(term)
            if len(out) >= limit:
                break
    return out


def guard(settings, log=print):
    """Juste avant l'appel au modèle : bloc négatif retiré du prompt (et ajouté au négatif) ; avertit des termes
    du négatif écrits aussi dans le prompt. Renvoie les réglages (copiés si changés)."""
    import dataclasses
    prompt, extra = split_negative(getattr(settings, "prompt", "") or "")
    if extra:
        negative = merge_terms(getattr(settings, "negative_prompt", "") or "", extra)
        log(f"Bloc négatif trouvé dans le prompt (« {extra[:80]}{'…' if len(extra) > 80 else ''} ») : retiré du "
            "prompt et mis dans le négatif.")
        settings = dataclasses.replace(settings, prompt=prompt, negative_prompt=negative)
    shared = shared_terms(settings.prompt, getattr(settings, "negative_prompt", "") or "")
    if shared:
        log("Attention : " + ", ".join(f"« {s} »" for s in shared) + " à la fois dans le prompt et dans le négatif "
            "(le prompt l'emporte : le modèle les montrera plutôt).")
    return settings
