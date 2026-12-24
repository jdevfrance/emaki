"""Constructeur de prompt Chroma (portage de chroma-prompt-builder.html) : listes d'options, construction du
prompt, analyse du risque anatomique et du contraste, Simplifier / Aplatir / Aléatoire, profils et options
personnalisées. Aucun accès à l'interface. Données : prompt_builder_data.json (listes du fichier HTML
d'origine) complété par prompt_builder_extra.json (heroic fantasy, armures, équipement détaillé, préréglages
de tenue) ; réglages de l'utilisateur (profils, entrées ajoutées ou masquées) dans prompts/builder.json.
"""

import copy
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not ROOT.is_dir():   # Emaki.exe : modules dans l'archive de l'exe, données à côté de l'exe
    ROOT = ROOT.parent
DATA_FILE = ROOT / "prompt_builder_data.json"
import user_data  # noqa: E402  données personnelles : %USERPROFILE%\emaki.data

EXTRA_FILE = user_data.BUILDER_EXTRA_FILE   # emaki.data, ou dossier du programme tant que non exporté
STORE_FILE = user_data.PROMPTS_DIR / "builder.json"


def _merge_extra(data, extra):
    """Ajoute les entrées de prompt_builder_extra.json : lignes en fin de liste, nouvelles listes, nouveaux
    sous-onglets (insérés après l'onglet nommé), valeurs des ensembles, morphologies réduites, préréglages."""
    for tab in extra.get("tabs", []):
        position = data["tabs"].index(tab["after"]) + 1 if tab.get("after") in data["tabs"] else len(data["tabs"])
        data["tabs"].insert(position, tab["name"])
        for f in data["fields"]:
            if f["tab"] >= position:
                f["tab"] += 1
    for f in extra.get("fields", []):
        field = {k: v for k, v in f.items() if k != "after"}
        field["tab"] = data["tabs"].index(f["tab"])
        keys = [x["key"] for x in data["fields"]]
        if f.get("after") in keys:  # juste après le champ nommé (ex. les réglages de physique sous Morphologie)
            data["fields"].insert(keys.index(f["after"]) + 1, field)
        else:
            data["fields"].append(field)
    for key, rows in extra.get("tables", {}).items():
        table = data["tables"].setdefault(key, [])
        known = {row[0] for row in table}
        table.extend(row for row in rows if row[0] not in known)
    for name, values in extra.get("sets", {}).items():
        target = data["sets"].setdefault(name, [])
        target.extend(v for v in values if v not in target)
    data.setdefault("morphoTight", {}).update(extra.get("morphoTight", {}))
    data.setdefault("morphoRole", {}).update(extra.get("morphoRole", {}))
    data["physiqueAdjectives"] = extra.get("physiqueAdjectives", {})
    data["physiqueFeatures"] = extra.get("physiqueFeatures", {})
    data["bottomColour"] = extra.get("bottomColour", {})
    # Préréglages de tenue : ceux du fichier d'ajouts d'abord, puis ceux du fichier principal (nu académique)
    presets = dict(extra.get("presets", {}))
    presets.update((k, v) for k, v in data.get("presets", {}).items() if k not in presets)
    data["presets"] = presets
    # Préréglages de rendu : ceux du fichier d'ajouts d'abord, puis ceux du fichier principal (photos d'époque)
    render_presets = dict(extra.get("render_presets", {}))
    render_presets.update((k, v) for k, v in data.get("render_presets", {}).items() if k not in render_presets)
    data["render_presets"] = render_presets
    data["styles"] = extra.get("styles", {})
    data.setdefault("legacy", []).extend(extra.get("legacy", []))
    return data


DATA = json.loads(DATA_FILE.read_text(encoding="utf-8"))
if EXTRA_FILE.is_file():
    _merge_extra(DATA, json.loads(EXTRA_FILE.read_text(encoding="utf-8")))
OUTFIT_PRESETS = DATA.get("presets", {})  # nom -> {clé de liste: libellé}
RENDER_PRESETS = DATA.get("render_presets", {})  # rendu photo (type, appareil, lumière, cadrage…), même format
# Rendus stylisés (anime, 3D d'animation) : type d'image -> {finish : phrase de rendu, negative : négatif}.
STYLES = DATA.get("styles", {})
EQUIPMENT_KEYS = ("head", "vest", "shoulders", "arms", "feet", "cape", "weapon", "finish")
WEAR_KEYS = ("head", "vest", "shoulders", "arms", "feet", "cape")  # décrites ensemble : « He also wears … »
# Réglages du corps, indépendants du personnage : silhouette, puis zones du corps (ventre, poitrine, bras…).
PHYSIQUE_KEYS = ("height", "frame", "muscle", "fat", "belly", "chest", "arms_build", "thighs", "neck", "body_hair")
BODY_KEYS = ("frame", "muscle", "fat", "belly", "chest", "arms_build", "thighs", "neck")  # décrivent le corps
LOWER_BODY = {"height", "thighs"}  # invisibles quand le cadrage coupe au-dessus de la taille
FIELDS = DATA["fields"]  # [{key, label, tab}]
FIELD_LABELS = {f["key"]: f["label"] for f in FIELDS}
TABS = DATA["tabs"]
SETS = DATA["sets"]
BASE = DATA["tables"]  # listes d'origine : [libellé, fragment anglais, risque, contraste facultatif]
MINIMAL_NEGATIVE = DATA["minimalNegative"]
# Personnage nu : adulte sans ambiguïté, dans le prompt et dans le négatif.
ADULT_TEXT = "He is clearly a grown adult man, with a mature face and a fully adult body."
ADULT_NEGATIVE = "teen, young-looking, boyish, childlike"
# Sans ces termes, un nu masculin sort souvent « en poupée » : entrejambe lisse, flou ou dans l'ombre.
NUDE_NEGATIVE = ("smooth featureless groin, doll-like anatomy, censored, mosaic, blurred groin, covered groin, "
                 "shorts, underwear, briefs, swim trunks")
# Nu et drapé : les mots d'art (statue, dessin) rendent la peau lisse et l'anatomie simplifiée.
ART_NEGATIVE = "statue, sculpture, marble, mannequin, drawing, sketch"
BOOLS = [
    ("arms_on_chest", "Bras du sujet croisés sur la poitrine"),
    ("hands_apart", "Mains écartées de part et d'autre du cadre"),
    ("hands_strapped", "Doigts strappés (réalisme + masquage)"),
    ("hide_feet", "Ne pas montrer les pieds"),
    ("simple_bg", "Arrière-plan volontairement simple"),
    ("subject_large", "Sujet occupant les deux tiers de la hauteur"),
    ("frame_filter", "Retirer ce que le cadrage ne montre pas"),
]
BOOL_KEYS = [key for key, _ in BOOLS]
# Valeur d'une option absente d'un profil (profil enregistré avant l'ajout de l'option).
BOOL_DEFAULTS = {key: key in ("simple_bg", "frame_filter") for key in BOOL_KEYS}
RISK_TICKS, CONTRAST_TICKS = 14, 12

# Une tournure négative n'a pas de conditionnement pour la porter à CFG 1 : le modèle lit surtout le contenu nié.
NEG_RE = re.compile(r"\b(no|not|without|never|avoid|free of|rather than|instead of)\b", re.IGNORECASE)
STANDING_ORIENTATIONS = ("Face caméra", "Trois-quarts", "Profil", "De dos")
FLAT_CONTRASTS = ("Plat, noirs relevés", "Très plat, matte")


# Textes propres à une scène (modifiés dans l'assistant pour une image ponctuelle) :
# état[OVERRIDES] = {clé de liste: {"label": choix concerné, "text": texte anglais à sa place}}.
OVERRIDES = "overrides"


def active_overrides(state):
    """{clé: texte} des textes propres à la scène dont le choix est toujours sélectionné."""
    out = {}
    for key, spec in ((state or {}).get(OVERRIDES) or {}).items():
        if isinstance(spec, dict) and spec.get("label") == state.get(key) and isinstance(spec.get("text"), str):
            out[key] = spec["text"]
    return out


def prune_overrides(state):
    """Retire de l'état les textes propres dont le choix a changé (un autre choix repart de son texte)."""
    overrides = state.get(OVERRIDES)
    if isinstance(overrides, dict):
        for key in [k for k, v in overrides.items() if not isinstance(v, dict) or v.get("label") != state.get(k)]:
            del overrides[key]
        if not overrides:
            del state[OVERRIDES]
    return state


def in_set(name, value):
    return value in SETS.get(name, ())  # ensemble absent (fichier d'ajouts manquant) : aucune valeur


def cw(row):
    """Poids de contraste : quatrième colonne facultative d'une entrée."""
    return row[3] if len(row) > 3 and isinstance(row[3], (int, float)) and not isinstance(row[3], bool) else 0


COLOUR_WORDS = ("white", "black", "grey", "gray", "navy", "blue", "red", "green", "yellow", "orange", "purple",
                "pink", "brown", "burgundy", "beige", "khaki", "olive", "gold", "silver", "tan")


def colour_bleed_notes(prompt):
    """Remarque quand le prompt cite beaucoup de couleurs : le modèle relie mal chaque couleur à son objet."""
    text = prompt.lower().replace("black and white", "")
    found = [c for c in COLOUR_WORDS if re.search(r"\b" + c + r"\b", text)]
    if len(found) < 4:
        return []
    return [f"{len(found)} couleurs dans le prompt ({', '.join(found)}) : le modèle relie mal chaque couleur à son "
            "objet et peut les échanger (ex. un bas censé être blanc rendu sombre). Limiter les couleurs, ou "
            "corriger ensuite par retouche par zone (onglet ④, masque sur le vêtement, force 1,0) ; avec Chroma HD, "
            "un négatif nommant la mauvaise couleur aide aussi."]


def join_and(items):
    """« a », « a and b », « a, b and c » ; chaîne vide pour une liste vide."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def with_adjectives(noun_phrase, adjectives):
    """« a navy sailor » + [short, stocky] -> « a short, stocky navy sailor » (article accordé : « an athletic »)."""
    if not adjectives:
        return noun_phrase
    words = noun_phrase.split(" ", 1)
    rest = words[1] if len(words) == 2 and words[0].lower() in ("a", "an") else noun_phrase
    # « short », « short, stocky », « short, stocky, heavily muscled and chubby »
    listed = join_and(adjectives) if len(adjectives) > 2 else ", ".join(adjectives)
    article = "an" if listed[0].lower() in "aeiou" else "a"
    return f"{article} {listed} {rest}"


def shorten(text):
    clean = re.sub(r"\s+", " ", text).strip()
    return clean[:70] + "…" if len(clean) > 70 else clean


def contrast_level(value):
    if value <= -3:
        return "PLAT"
    if value <= 1:
        return "ÉQUILIBRÉ"
    if value <= 5:
        return "CONTRASTÉ"
    return "TRÈS CONTRASTÉ"


def risk_level(score):
    return "FAIBLE" if score <= 2 else "MOYEN" if score <= 6 else "ÉLEVÉ"


# ------------------------------------------------------------------ options personnalisées
def parse_entry(key, raw, errors):
    if not isinstance(raw, dict):
        errors.append(f"{key} : entrée ignorée, objet attendu.")
        return None
    label = str(raw.get("label", "")).strip()
    if not label:
        errors.append(f"{key} : entrée sans « label », ignorée.")
        return None
    en = str(raw.get("en", "")).strip()
    if not en:
        errors.append(f"{key} / {label} : « en » vide, l'entrée n'ajoutera rien au prompt.")

    def number(name, low, high):
        value = raw.get(name)
        try:
            return max(low, min(high, int(value)))
        except (TypeError, ValueError):
            if value not in (None, ""):
                errors.append(f"{key} / {label} : « {name} » invalide, ramené à 0.")
            return 0

    note = str(raw["note"]).strip() if raw.get("note") else None
    return {"label": label, "en": en, "risk": number("risk", 0, 10 ** 6), "contrast": number("contrast", -5, 5),
            "note": note}


def spec_for(cfg, key):
    """Spécification d'une liste dans l'objet d'options (créée au besoin, format { entries, remove, mode })."""
    if not isinstance(cfg.get("options"), dict):
        cfg["options"] = {k: cfg.pop(k) for k in list(cfg) if k in BASE}
    spec = cfg["options"].get(key)
    if isinstance(spec, list):
        spec = {"entries": spec}
    elif not isinstance(spec, dict):
        spec = {}
    cfg["options"][key] = spec
    return spec


def options_add_entry(cfg, key, label, en, risk, contrast, note):
    spec = spec_for(cfg, key)
    entries = [e for e in spec.get("entries") or [] if not (isinstance(e, dict) and e.get("label") == label)]
    entry = {"label": label, "en": en, "risk": int(risk or 0), "contrast": int(contrast or 0)}
    if note:
        entry["note"] = note
    entries.append(entry)
    spec["entries"] = entries
    if isinstance(spec.get("remove"), list):
        spec["remove"] = [x for x in spec["remove"] if x != label]
        if not spec["remove"]:
            del spec["remove"]
    return cfg


def options_remove_entry(cfg, key, label):
    """Retire une entrée ajoutée ; une entrée d'origine est masquée. Renvoie True si elle a été masquée."""
    spec = spec_for(cfg, key)
    if isinstance(spec.get("entries"), list):
        spec["entries"] = [e for e in spec["entries"] if not (isinstance(e, dict) and e.get("label") == label)]
        if not spec["entries"]:
            del spec["entries"]
    masked = any(row[0] == label for row in BASE[key])
    if masked:
        remove = spec.setdefault("remove", [])
        if label not in remove:
            remove.append(label)
    return masked


class Builder:
    """Listes courantes (origine + options de l'utilisateur) et toute la logique qui en dépend."""

    def __init__(self, options=None):
        self.options = {}
        self.report = {}
        self.apply_options(options or {})

    # ------------------------------------------------------------------ listes
    def is_customized(self, key, label):
        """Vrai si l'entrée a été ajoutée ou son texte modifié par l'utilisateur (différent des listes livrées)."""
        if label is None or key not in BASE:
            return False
        original = next((row[1] for row in BASE[key] if row[0] == label), None)
        return original is None or self.lookup(key, label)[1] != original

    def apply_options(self, cfg):
        """Applique les options (extend / replace / remove). Renvoie le rapport : ajouts, remplacements,
        masquages, avertissements et profils éventuellement fournis avec les options."""
        self.options = cfg if isinstance(cfg, dict) else {}
        self.tables = copy.deepcopy(BASE)
        self.custom_notes = {}
        report = {"added": 0, "replaced": 0, "removed": 0, "errors": [], "profiles": {}}
        self.report = report
        cfg = self.options
        opts = cfg.get("options")
        if not isinstance(opts, dict):
            opts = {k: v for k, v in cfg.items() if k in self.tables}
        if isinstance(cfg.get("profiles"), dict):
            report["profiles"] = {n: p for n, p in cfg["profiles"].items() if isinstance(p, dict)}

        for key, spec in opts.items():
            if key not in self.tables:
                report["errors"].append(f"Clé inconnue ignorée : {key}")
                continue
            mode, removals = "extend", None
            if isinstance(spec, list):
                entries = spec
            elif isinstance(spec, dict):
                entries = spec.get("entries", [])
                mode = str(spec.get("mode", "extend")).lower()
                removals = spec.get("remove")
            else:
                report["errors"].append(f"{key} : format non reconnu.")
                continue
            if not isinstance(entries, list):
                report["errors"].append(f"{key} : « entries » doit être une liste.")
                continue
            if mode == "replace":
                self.tables[key] = []
            elif mode != "extend":
                report["errors"].append(f"{key} : mode « {mode} » inconnu, « extend » utilisé.")

            table = self.tables[key]
            for raw in entries:
                e = parse_entry(key, raw, report["errors"])
                if not e:
                    continue
                row = [e["label"], e["en"], e["risk"], e["contrast"]]
                index = next((i for i, r in enumerate(table) if r[0] == e["label"]), -1)
                if index >= 0:
                    table[index] = row
                    report["replaced"] += 1
                else:
                    table.append(row)
                    report["added"] += 1
                if e["note"]:
                    self.custom_notes[(key, e["label"])] = e["note"]

            if isinstance(removals, list):
                labels = [str(x) for x in removals]
                kept = [r for r in table if r[0] not in labels]
                if kept:
                    report["removed"] += len(table) - len(kept)
                    self.tables[key] = kept
                else:
                    report["errors"].append(f"{key} : toutes les entrées seraient supprimées, suppression annulée.")
            if not self.tables[key]:
                report["errors"].append(f"{key} : liste vide après « replace », les valeurs d'origine sont "
                                        "restaurées.")
                self.tables[key] = copy.deepcopy(BASE[key])
        return report

    def labels(self, key):
        return [row[0] for row in self.tables[key]]

    def lookup(self, key, label):
        return next((row for row in self.tables[key] if row[0] == label), self.tables[key][0])

    def fallback(self, state, key):
        value = state.get(key)
        return self.tables[key][0][0] if value is None else value

    def note_for(self, key, label):
        return self.custom_notes.get((key, label), "")

    # ------------------------------------------------------------------- état
    def default_state(self):
        s = {f["key"]: self.tables[f["key"]][0][0] for f in FIELDS}
        s.update(arms_on_chest=False, hands_apart=False, hands_strapped=False,  # plus de tirage au hasard
                 hide_feet=False, simple_bg=True, subject_large=False, frame_filter=True)
        return s

    def normalize(self, s):
        """Projection complétée par les valeurs par défaut : un profil enregistré avant l'ajout d'un champ ne
        s'affiche pas indéfiniment « modifié »."""
        s = s or {}
        out = {f["key"]: s.get(f["key"], self.tables[f["key"]][0][0]) for f in FIELDS}
        out.update({key: bool(s.get(key, BOOL_DEFAULTS[key])) for key in BOOL_KEYS})
        if active_overrides(s):  # textes propres à la scène : un texte modifié rend le profil « modifié »
            out[OVERRIDES] = active_overrides(s)
        return out

    @staticmethod
    def migrate(s):
        out = dict(s)
        for rule in DATA["legacy"]:
            if out.get(rule["key"]) == rule["old"]:
                out[rule["key"]] = rule["new"]
                for k, v in rule.get("extra", {}).items():
                    out.setdefault(k, v)
        return out

    def state_from(self, s):
        """État complet à partir d'un profil : anciens libellés migrés, valeurs inconnues laissées de côté.
        Renvoie (état, liste des valeurs inconnues)."""
        migrated = self.migrate(s or {})
        unknown = []
        state = self.default_state()
        for f in FIELDS:
            value = migrated.get(f["key"])
            if value is None:
                continue
            if value in self.labels(f["key"]):
                state[f["key"]] = value
            else:
                unknown.append(f"{f['label']} : {value}")
        for key in BOOL_KEYS:
            state[key] = bool(migrated.get(key, BOOL_DEFAULTS[key]))
        overrides = migrated.get(OVERRIDES)
        if isinstance(overrides, dict):
            state[OVERRIDES] = {k: dict(v) for k, v in overrides.items() if k in self.tables and isinstance(v, dict)}
            prune_overrides(state)
        return state, unknown

    def apply_preset(self, state, name, presets=None):
        """Applique un préréglage : de tenue (personnage + pièces d'équipement, par défaut) ou de rendu
        (`presets=RENDER_PRESETS`). Pour une tenue, un cadrage qui coupe au-dessus de la taille cacherait presque
        tout : il passe à « Jusqu'aux genoux ». Renvoie (nouvel état, libellés absents des listes laissés de côté,
        changements faits en plus)."""
        s, missing, extra = dict(state), [], []
        preset = (OUTFIT_PRESETS if presets is None else presets).get(name, {})
        if any(k in preset for k in EQUIPMENT_KEYS):  # emplacements non cités : vidés (rien d'une tenue précédente)
            for key in EQUIPMENT_KEYS:
                if key in self.tables and key not in preset:
                    s[key] = self.tables[key][0][0]
        for key, label in preset.items():
            if key in BOOL_KEYS:
                s[key] = bool(label)
            elif isinstance(label, str) and label.startswith("≥ ") and key in self.tables:
                # « ≥ X » : valeur minimale dans l'ordre de la liste (ex. âge relevé à la trentaine pour un
                # personnage nu), la valeur actuelle est gardée si elle va déjà au-delà
                order, target = self.labels(key), label[2:]
                if target not in order:
                    missing.append(f"{FIELD_LABELS.get(key, key)} : {target}")
                elif s.get(key) not in order or order.index(s[key]) < order.index(target):
                    extra.append(f"{FIELD_LABELS.get(key, key).lower()} « {s.get(key)} » → « {target} »")
                    s[key] = target
            elif key in self.tables and label in self.labels(key):
                s[key] = label
            else:
                missing.append(f"{FIELD_LABELS.get(key, key)} : {label}")
        wide = "Jusqu'aux genoux"
        if any(k in preset for k in EQUIPMENT_KEYS) and in_set("NO_LEGS_FRAMINGS", s.get("framing")) \
                and wide in self.labels("framing") and any(not v.startswith("—") for v in preset.values()):
            extra.append(f"cadrage « {s['framing']} » → « {wide} » pour montrer la tenue")
            s["framing"] = wide
        return s, missing, extra

    def negative(self, state):
        """Prompt négatif proposé : le minimal (ou celui du rendu stylisé, le minimal repoussant justement dessin
        et 3D), plus, si le personnage est nu, l'exclusion de tout air juvénile et de l'anatomie lissée."""
        style = STYLES.get(state.get("photo_type"))
        base = style["negative"] if style else MINIMAL_NEGATIVE
        if in_set("NUDE_BOTTOMS", state.get("bottom")):
            return f"{base}, {ADULT_NEGATIVE}, {NUDE_NEGATIVE}, {ART_NEGATIVE}"
        if in_set("CONCEALED_NUDE_BOTTOMS", state.get("bottom")):  # nu caché : adulte, aucun vêtement
            return f"{base}, {ADULT_NEGATIVE}, shorts, underwear, briefs, swim trunks, {ART_NEGATIVE}"
        if in_set("SEMI_NUDE_BOTTOMS", state.get("bottom")):  # drapé : même exigence d'âge adulte
            return f"{base}, {ADULT_NEGATIVE}, {ART_NEGATIVE}"
        return base

    def randomize(self, current=None):
        """Scène tirée au hasard ; l'équipement et le physique choisis (`current`) sont conservés."""
        s = self.default_state()
        for f in FIELDS:
            s[f["key"]] = random.choice(self.tables[f["key"]])[0]
        for key in EQUIPMENT_KEYS + PHYSIQUE_KEYS:
            if key in self.tables:
                s[key] = (current or {}).get(key, self.tables[key][0][0])
        while in_set("NUDE_BOTTOMS", s["bottom"]):  # la nudité se choisit, elle ne se tire pas au hasard
            s["bottom"] = random.choice(self.tables["bottom"])[0]
        while s["photo_type"] in STYLES:  # un rendu stylisé (anime, 3D) aussi
            s["photo_type"] = random.choice(self.tables["photo_type"])[0]
        first = self.tables["interaction"][0][0]
        if s["secondary"] == "Aucun":
            s["interaction"] = first
        elif s["interaction"] == first:
            s["interaction"] = random.choice(self.tables["interaction"][1:8])[0]
        s["simple_bg"] = s["frame_filter"] = True
        return s

    # --------------------------------------------------------- construction
    def build(self, state):
        """Construit le prompt. Renvoie {prompt, guidance, level, score, contrast, contrast_level, notes}.
        Textes propres à la scène (OVERRIDES, assistant) : remplacent le texte du choix sélectionné, pour ce prompt
        seulement ; les listes et les préréglages ne changent pas."""
        active = active_overrides(state)
        if not active:
            return self._build(state)
        saved = self.tables
        self.tables = dict(saved)
        for key, text in active.items():
            self.tables[key] = [[row[0], text] + list(row[2:]) if row[0] == state.get(key) else row
                                for row in saved[key]]
        try:
            result = self._build(state)
        finally:
            self.tables = saved
        result["notes"].insert(0, "Texte modifié pour cette image (assistant) : "
                               + ", ".join(FIELD_LABELS.get(k, k) for k in active) + ".")
        return result

    def _build(self, state):
        blocks, notes = [], []
        score = 0

        def add(text):
            if text and text.strip():
                blocks.append(text.strip())

        lookup = self.lookup
        # 1. Type de photographie
        add(lookup("photo_type", state.get("photo_type"))[1])

        # 2 / 3. Sujet principal et morphologie
        morpho = lookup("morpho", state.get("morpho"))
        age = lookup("age", state.get("age"))
        hair = lookup("hair", state.get("hair"))
        beard = lookup("beard", state.get("beard"))
        score += morpho[2]
        framing = state.get("framing")
        # Cadrage serré : ne pas décrire un corps que le cadre ne montre pas (le modèle élargirait le champ ou
        # comprimerait le corps dedans) ; morphologie réduite au haut du corps.
        frame_filter = state.get("frame_filter") is not False
        morpho_tight = frame_filter and in_set("MORPHO_TIGHT_FRAMINGS", framing)
        hands_hidden = frame_filter and in_set("NO_HANDS_FRAMINGS", framing)
        # 3 bis (calculé d'abord). Physique réglé à part : taille, carrure, musculature, masse grasse, pilosité.
        # Ce que le cadrage ne montre pas n'est pas décrit ; la pilosité du torse seulement s'il est nu
        # (sinon le modèle ouvrirait le vêtement pour la montrer).
        nude = in_set("NUDE_BOTTOMS", state.get("bottom"))
        # Nu caché par la pose (calendrier) : nu sans aucun vêtement, mais anatomie hors de vue
        concealed = in_set("CONCEALED_NUDE_BOTTOMS", state.get("bottom"))
        unclothed = nude or concealed
        bare_chest = unclothed or "bare-chested" in lookup("top", state.get("top"))[1]
        physique, skipped = {}, []
        for key in PHYSIQUE_KEYS:
            row = lookup(key, state.get(key)) if key in self.tables else None
            if not row or not row[1]:
                continue
            if ((morpho_tight and key not in ("frame", "neck"))
                    or (frame_filter and key in LOWER_BODY and in_set("NO_LEGS_FRAMINGS", framing))
                    or (frame_filter and key == "belly" and in_set("NO_BELLY_FRAMINGS", framing))):
                skipped.append(row[0])
            elif key == "body_hair" and not bare_chest:
                skipped.append(f"{row[0]} (torse couvert)")
            else:
                physique[key] = row
                score += row[2]

        # 2 / 3. Sujet principal. Si le physique décrit le corps, la morphologie se réduit au rôle du personnage :
        # deux descriptions du corps se contrediraient (ex. « lean muscular build » + « rounded belly ») et le
        # modèle garderait la plus conforme à ses habitudes.
        morpho_text = morpho[1]
        body_set = any(k in physique for k in BODY_KEYS)  # la taille seule ne contredit rien
        # Texte de morphologie modifié par l'utilisateur (✎, « … » de l'assistant) : il prime sur les versions
        # réduites (rôle, cadrage serré), écrites pour le texte d'origine.
        custom = self.is_customized("morpho", state.get("morpho"))
        role = None if custom else (DATA.get("morphoRole") or {}).get(state.get("morpho"))
        tight = {} if custom else DATA.get("morphoTight") or {}
        role_used = bool(body_set and role)
        if custom and (body_set or morpho_tight):
            notes.append(f"Morphologie « {state.get('morpho')} » modifiée par vous : texte utilisé tel quel, sans "
                         "réduction au rôle ni au cadrage. Vérifier qu'il ne contredit pas le physique réglé ou ne "
                         "décrit pas un corps hors cadre.")
        if role_used:
            morpho_text = role
            if role != morpho[1]:
                notes.append(f"Morphologie réduite au rôle (« {role} ») : le corps est décrit par le physique réglé, "
                             "sans contradiction possible.")
        elif morpho_tight and state.get("morpho") in tight:
            morpho_text = tight[state["morpho"]]
            notes.append(f"« {framing} » : morphologie réduite au cou, aux épaules et au visage. Le reste du corps "
                         "n'est pas décrit puisqu'il n'est pas dans le cadre.")
        if physique:
            # Le physique aussi en adjectifs dans la phrase du sujet : le modèle donne bien plus de poids à cette
            # première description qu'aux phrases qui suivent (mesuré : sinon ventre et carrure sont ignorés).
            adjectives = [DATA.get("physiqueAdjectives", {}).get(k, {}).get(row[0]) for k, row in physique.items()]
            features = [DATA.get("physiqueFeatures", {}).get(k, {}).get(row[0]) for k, row in physique.items()]
            morpho_text = with_adjectives(morpho_text, [a for a in adjectives if a])
            if any(features):
                morpho_text += (" and " if " with " in morpho_text else " with ") + join_and([f for f in features if f])
        add(f"The main subject is {morpho_text}, {age[1]}, with {hair[1]} and {beard[1]}.")
        if physique:  # une phrase courte par élément : décrits en détail, ils resteraient ambigus dans une liste
            add(" ".join(f"He is {row[1]}." if key == "height" else f"He has {row[1]}."
                         for key, row in physique.items()))
        if skipped:
            notes.append("Physique non décrit : " + ", ".join(f"« {s} »" for s in skipped) +
                         f" (invisible avec le cadrage « {framing} » ou le haut choisi).")
        clothes_at = len(blocks)  # place des vêtements s'ils passent en tête (couleur du bas choisie)
        add(lookup("ethnicity", self.fallback(state, "ethnicity"))[1])

        # 4. Pose
        pose = lookup("pose", state.get("pose"))
        score += pose[2]
        add(pose[1])
        if state.get("arms_on_chest"):
            add("His arms rest folded across his chest, well away from his hips and thighs.")
        # Séparer les deux mains est le levier le plus efficace mesuré.
        if state.get("hands_apart"):
            if hands_hidden:
                notes.append(f"« Mains écartées » ignoré : « {framing} » ne montre pas les mains, la consigne ne "
                             "ferait qu'inciter le modèle à élargir le cadre.")
            else:
                add(DATA["handsApart"])
        if state.get("hands_strapped") and not hands_hidden:
            add(DATA["handsStrapped"])
        # Mains (liste ajoutée) : ce que font ou portent les mains. Non décrit si le cadrage ne les montre pas.
        hands = lookup("hands", state.get("hands")) if "hands" in self.tables else None
        if hands and hands[1]:
            if hands_hidden:
                notes.append(f"« {hands[0]} » ignoré : « {framing} » ne montre pas les mains.")
            else:
                score += hands[2]
                add(hands[1])
                if state.get("arms_on_chest") or in_set("HANDS_BUSY_POSES", state.get("pose")):
                    notes.append(f"Mains : « {hands[0]} » et une pose qui place déjà les mains (« {state.get('pose')} »"
                                 + (", bras croisés" if state.get("arms_on_chest") else "") + ") : le modèle doit "
                                 "choisir ; garder l'un ou l'autre.")
                if hands[0] == "Mains dans les poches" and (in_set("MINIMAL_BOTTOMS", state.get("bottom"))
                                                             or in_set("NUDE_BOTTOMS", state.get("bottom"))):
                    notes.append(f"Mains dans les poches avec « {state.get('bottom')} » : pas de poches ; préférer "
                                 "« Mains derrière le dos ».")
                if in_set("HIDDEN_HANDS", hands[0]) and state.get("hands_apart"):
                    notes.append("« Mains écartées » et mains cachées se contredisent : décocher « Mains écartées ».")

        # 5. Orientation
        orient = lookup("orientation", state.get("orientation"))
        score += orient[2]
        add(orient[1])

        # 6. Vêtements
        top = lookup("top", state.get("top"))
        bottom = lookup("bottom", state.get("bottom"))
        colour = lookup("top_color", self.fallback(state, "top_color"))
        legs_hidden = frame_filter and in_set("NO_LEGS_FRAMINGS", framing)
        score += top[2]
        pieces = [top[1]]
        if unclothed:
            # Personnage nu : aucun vêtement décrit. Un seul mot de vêtement dans le prompt suffit à en faire
            # apparaître un ; le haut choisi est donc ignoré (cadrage serré : le torse nu reste dit).
            if top[1] and "bare-chested" not in top[1]:
                notes.append(f"« {top[0]} » ignoré : le personnage est nu, aucun vêtement n'est décrit.")
            pieces = ["He is bare-chested."] if legs_hidden else [""]
        if not legs_hidden:
            score += bottom[2]
            pieces.append(bottom[1])
        elif bottom[1] and state.get("bottom") != "Hors cadre":
            notes.append(f"« {state.get('bottom')} » ignoré : le cadrage coupe au-dessus de la taille, le bas n'est "
                         "pas visible.")
        # Couleur du bas (liste ajoutée) : remplace le mot de couleur propre à chaque bas.
        bottom_colour = lookup("bottom_color", state.get("bottom_color")) if "bottom_color" in self.tables else None
        recoloured = False
        if bottom_colour and bottom_colour[1] and not legs_hidden and bottom[1] and not unclothed:
            rule = DATA.get("bottomColour", {}).get(bottom[0])
            if rule and rule[0] in bottom[1]:
                pieces[-1] = bottom[1].replace(rule[0], rule[1].replace("{b}", bottom_colour[1]), 1)
                recoloured = True
            else:
                notes.append(f"Couleur du bas ignorée : « {bottom[0]} » n'a pas de couleur réglable (modifier son "
                             "texte avec ✎ pour y écrire la couleur).")
        if unclothed or in_set("SEMI_NUDE_BOTTOMS", state.get("bottom")):
            # Personnage nu ou drapé : adulte sans ambiguïté, dit explicitement (en plus de l'âge et du négatif, voir negative)
            pieces.append(ADULT_TEXT)
            if in_set("YOUNG_AGES", state.get("age")):
                notes.append(f"Personnage nu et âge « {state.get('age')} » : pour qu'il paraisse nettement adulte, "
                             "choisir la trentaine ou plus (les préréglages « Nu » le font).")
        clothes = " ".join(p for p in pieces if p).replace("{c}", colour[1])
        if recoloured and clothes:
            # Couleur choisie : les vêtements juste après le sujet. Le modèle suit surtout le début du prompt ; un
            # détail de couleur noyé plus loin est souvent ignoré ou attribué à un autre objet.
            blocks.insert(clothes_at, clothes.strip())
        else:
            add(clothes)

        # 6 bis. Équipement : pièces portées (une seule phrase), arme, état. Comme pour les vêtements, ce que le
        # cadrage ne montre pas n'est pas décrit (le modèle élargirait le cadre pour le montrer).
        feet_framed = in_set("WIDE_FRAMINGS", framing) or in_set("FULL_LENGTH_FRAMINGS", framing)
        hidden = {"feet": bool(state.get("hide_feet")) or (frame_filter and not feet_framed), "arms": hands_hidden}
        equipment, worn, dropped = [], [], []
        for key in WEAR_KEYS + ("weapon", "finish"):
            row = lookup(key, state.get(key)) if key in self.tables else None
            if not row or not row[1]:
                continue
            if hidden.get(key) or (key == "weapon" and hands_hidden and in_set("HELD_WEAPONS", row[0])):
                dropped.append(row[0])
                continue
            score += row[2]
            equipment.append(row)
            if key in WEAR_KEYS and not row[1].endswith("."):
                worn.append(row[1])
        if worn:
            add(("He also wears " if any(pieces) else "He wears ") + join_and(worn) + ".")
        for row in equipment:  # entrées rédigées en phrases complètes (pieds nus, arme, état de l'équipement)
            if row[1].endswith(".") and row[1] not in worn:
                add(row[1])
        if dropped:
            notes.append("Équipement hors cadre, non décrit : " + ", ".join(f"« {d} »" for d in dropped) +
                         f" (cadrage « {framing} »" + (", pieds masqués)." if state.get("hide_feet") else ")."))

        # 7. État physique
        phys = lookup("state", state.get("state"))
        if unclothed:  # « skin and clothing » : le mot « clothing » suffit à faire revenir un short
            add(phys[1].replace("His skin and clothing are", "His skin is").replace("his skin and clothing",
                                                                                     "his skin"))
        else:
            add(phys[1])

        # 8 / 9. Sujet secondaire et interaction
        sec = lookup("secondary", state.get("secondary"))
        inter = lookup("interaction", state.get("interaction"))
        if state.get("secondary") != "Aucun":
            score += sec[2]
            add(sec[1])
            if inter[1]:
                score += inter[2]
                add(inter[1])
        elif inter[1]:
            notes.append("Interaction ignorée : aucun sujet secondaire sélectionné.")

        # 10. Lieu
        location = lookup("location", state.get("location"))
        add(location[1])

        # 11. Composition
        fr = lookup("framing", framing)
        score += fr[2]
        comp = fr[1] + (" The background stays simple and uncluttered, keeping the main subject clearly dominant "
                        "in the frame." if state.get("simple_bg") else " The main subject is clearly dominant in "
                                                                       "the frame.")
        if state.get("subject_large"):
            comp += " " + DATA["subjectLarge"]
        if state.get("hide_feet"):
            comp += " The feet are left outside the frame."
        add(comp)

        # 12 / 13. Caméra, lumière. Rendu stylisé : pas d'objectif (un objectif photo ramène vers la photo).
        style = STYLES.get(state.get("photo_type"))
        cam = lookup("camera", state.get("camera"))
        if not style:
            add(cam[1])
        light = lookup("light", state.get("light"))
        add(light[1])

        # 14. Contraste et colorimétrie : deux phrases séparées (fondues en une, le modèle en perd une).
        contr = lookup("contrast", self.fallback(state, "contrast"))
        pal = lookup("palette", self.fallback(state, "palette"))
        add(contr[1])
        add(pal[1])

        # 15. Réalisme (la texture de peau monte le micro-contraste : ce n'est pas un réglage neutre).
        skin = lookup("skin", self.fallback(state, "skin"))
        render = lookup("render", self.fallback(state, "render"))
        if style:  # rendu du style à la place de la peau, du réalisme photo et du traitement photo
            add(style["finish"])
            notes.append(f"Rendu stylisé « {state.get('photo_type')} » : objectif, texture de peau, réalisme et "
                         "traitement photo, ancrage « vraie photographie » non décrits ; négatif propre au style.")
        else:
            core = DATA["realismCore"]
            if unclothed:  # « realistic fabric » appelle un vêtement
                core = core.replace(", natural relaxed hands and realistic fabric", " and natural relaxed hands")
            add(" ".join(p for p in (skin[1], core, render[1]) if p))

        # Tournures négatives (l'ancrage du médium n'en a plus : « not an illustration » faisait lire « illustration »,
        # un mot du négatif, comme une consigne).
        for block in blocks:
            if NEG_RE.search(block):
                notes.append(f"Tournure négative : « {shorten(block)} ». À CFG 1 le conditionnement négatif n'est "
                             "jamais calculé : le modèle lit surtout ce qui est nié. Décrire ce qui occupe l'espace.")

        # 16. Ancrage du médium : sans lui, Chroma peut basculer vers ses priors d'illustration.
        render_label = self.fallback(state, "render")
        medium_label = self.fallback(state, "medium")
        medium_text = lookup("medium", medium_label)[1]
        if medium_label.startswith("Argentique") and in_set("SELF_MEDIUM_RENDERS", render_label):
            medium_text = self.tables["medium"][1][1] if len(self.tables["medium"]) > 1 else ""
            notes.append(f"Ancrage argentique remplacé par l'ancrage neutre : « {render_label} » nomme déjà son "
                         "support, les deux se contrediraient.")
        if not style:
            add(medium_text)
        if nude and in_set("WIDE_FRAMINGS", framing):
            notes.append(f"Personnage nu en « {framing} » : le corps entier tient dans l'image, chaque partie occupe "
                         "peu de pixels et l'anatomie reste approximative. Pour du détail : cadrer « Mi-cuisse » ou "
                         "« Jusqu'aux genoux », ou générer en portrait haut (ex. 1024×1536).")
        if nude and any(w in b.lower() for b in blocks for w in ("rugby", "changing room", "sports")):
            notes.append("Personnage nu avec un vocabulaire sportif (photo sportive, joueur de rugby, vestiaire) : ces mots "
                         "appellent fortement le short. Si un short apparaît : type « Étude de nu académique », décor d'atelier ou "
                         "de studio, "
                         "morphologie « Homme mince (non joueur) » ou texte de morphologie modifié (✎), et modèle "
                         "Chroma HD avec CFG > 1 pour que le négatif (shorts, underwear…) agisse.")

        # Contraste estimé : somme des poids, plus le cas d'un sujet sombre dans un décor sombre.
        cscore = sum(cw(r) for r in (lookup("photo_type", state.get("photo_type")), phys, location, cam, light,
                                     contr, pal, skin, render))
        # Armures et métal (listes ajoutées) : reflets spéculaires. Les entrées d'origine n'ont pas de poids ici.
        cscore += cw(top) + (0 if legs_hidden else cw(bottom)) + sum(cw(r) for r in equipment)
        cscore += sum(cw(r) for r in physique.values())  # muscles très dessinés : ombres et reliefs marqués
        dark_kit = "{c}" in top[1] and in_set("DARK_COLOURS", self.fallback(state, "top_color"))
        dark_scene = in_set("DARK_LOCATIONS", state.get("location"))
        if dark_kit and dark_scene:
            cscore += 2

        notes += self.analyse(state, score)
        notes += self.analyse_physique(state, physique, role_used)
        if "bottom_color" in self.tables:
            notes += colour_bleed_notes(" ".join(blocks))
        notes += self.analyse_equipment(state, equipment, sum(1 for p in pieces if p))
        notes += self.analyse_contrast(state, cscore, dark_kit and dark_scene)
        if not notes:
            notes.append("Aucun point critique détecté pour ce modèle.")
        return {"prompt": "\n\n".join(blocks), "guidance": DATA["guidance"], "level": risk_level(score),
                "score": score, "contrast": cscore, "contrast_level": contrast_level(cscore), "notes": notes}

    # -------------------------------------------------------------- analyse
    def analyse(self, state, score):
        n = []
        pose, inter, sec = state.get("pose", ""), state.get("interaction"), state.get("secondary")
        framing, morpho = state.get("framing"), state.get("morpho")
        has_second = sec != "Aucun"

        if pose == "Allongé sur le ventre (déconseillé)":
            n.append("Allongé sur le ventre : configuration la moins fiable du modèle (tête dupliquée, jambes "
                     "manquantes, cuisses fusionnées). Basculer sur le dos si la scène le permet.")
            if state.get("orientation") in ("Profil", "Trois-quarts"):
                n.append("Ventre + vue latérale ou trois-quarts : combinaison à éviter, l'anatomie devient très "
                         "instable.")

        if in_set("HIGH_RISK_INTERACTIONS", inter):
            n.append(f"Interaction à risque élevé ({inter}) : simplifier tout le reste de la composition, resserrer "
                     "le cadrage et générer plusieurs seeds.")
        elif in_set("MEDIUM_RISK_INTERACTIONS", inter):
            n.append(f"Interaction à risque moyen ({inter}) : garder l'arrière-plan simple et une seule action "
                     "visible.")

        if inter == "Massage du quadriceps":
            if not state.get("arms_on_chest"):
                n.append("Massage de cuisse : cocher « bras sur la poitrine » pour éloigner les mains du patient de "
                         "la zone traitée.")
            if pose != "Allongé sur le dos (table de soin)":
                n.append("Massage de cuisse : le patient devrait être allongé sur le dos.")
            if framing not in ("Jusqu'aux genoux", "Mi-cuisse", "Poitrine / taille"):
                n.append("Massage de cuisse : un cadrage jusqu'aux genoux limite le nombre de membres visibles.")

        if inter == "Hug frontal après match" and in_set("WIDE_FRAMINGS", framing):
            n.append("Hug frontal en plan large : préférer un cadrage poitrine ou taille, ou basculer sur une "
                     "accolade latérale.")

        if has_second and inter != "— (aucune)" and not in_set("SAFE_CONTACT_INTERACTIONS", inter):
            n.append("Contact entre deux corps : compter les bras dans la zone de contact. Un seul passe, deux est "
                     "risqué, quatre casse. Les formulations les plus fiables en test sont « Accolade vue de dos » "
                     "et « Marche de dos, bras aux épaules ».")

        if has_second:
            n.append("Deux visages nets se dégradent l'un l'autre : n'en garder qu'un seul lisible, l'autre "
                     "détourné, de dos ou contre une épaule.")
            n.append("Ne jamais flouter un personnage à mi-distance : c'est la configuration qui produit les "
                     "difformités (bras rallongés, membres non raccordés). Soit net, soit franchement lointain.")

        if in_set("WIDE_FRAMINGS", framing):
            n.append("Plan large : les mains occupent trop peu de pixels pour être structurées. Les sortir du "
                     "cadre, leur donner un objet volumineux, ou accepter le flou.")

        if in_set("HANDS_NEAR_THIGHS_POSES", pose) and in_set("HIGH_RISK_INTERACTIONS", inter):
            n.append("Les mains du sujet principal sont déjà proches de ses cuisses ou hanches, et une interaction "
                     "complexe ajoute d'autres mains dans la même zone. Changer de pose.")

        if has_second and in_set("WIDE_FRAMINGS", framing):
            n.append("Deux personnages en plan large : beaucoup d'anatomie visible pour peu de bénéfice. Resserrer "
                     "le cadrage.")

        if sec == "Second joueur, gabarit léger" and in_set("HEAVY_MORPHOS", morpho):
            n.append("Fort contraste de morphologie entre les deux personnages : ne pas y ajouter de forte "
                     "différence de profondeur, le modèle produirait une perspective forcée irréaliste.")

        if in_set("LIGHT_MORPHOS", morpho):
            n.append("Personnage léger en contexte rugby : le prior du modèle a tendance à le muscler "
                     "spontanément. Vérifier le rendu.")

        if state.get("top") == "Maillot de club typé (logos probables)":
            n.append("Maillot de club : logos, écussons et sponsors apparaîtront très probablement. Choisir un "
                     "maillot uni si ce n'est pas voulu.")

        if pose.startswith("Allongé") and state.get("orientation") in STANDING_ORIENTATIONS:
            n.append("Orientation d'un personnage debout appliquée à une pose allongée : préférer une vue du "
                     "dessus ou légèrement plongeante.")

        if state.get("orientation") == "Vue du dessus" and has_second:
            n.append("Vue du dessus avec deux personnages : attribution des membres difficile.")

        if score >= 7:
            n.append("Risque global élevé : sur Chroma1-Flash le CFG est cuit dans les poids (plage utile 1 à 1,5). "
                     "Le monter ne répare aucune erreur de structure et sature l'image. Les leviers restants : "
                     "« Simplifier », un autre seed, ou 16 pas avec un sampler multistep.")

        render = self.fallback(state, "render")
        if in_set("LOW_DETAIL_RENDERS", render) and score >= 5:
            n.append("Rendu à détail réduit sur une scène risquée : le grain et la perte de netteté masquent une "
                     "partie des défauts de mains. C'est un allié sur ce type de composition.")
        if in_set("CASUAL_RENDERS", render) and in_set("PRO_PHOTO_TYPES", state.get("photo_type")):
            n.append(f"Registre contradictoire : « {state.get('photo_type')} » en tête de prompt et « {render} » en "
                     "finition. Le modèle tranchera seul, souvent vers le studio. Aligner les deux.")
        if render == "Cinématique":
            n.append("Rendu cinématique : tendance à la peau lissée et au contraste publicitaire, contre lequel le "
                     "profil met en garde. Vérifier que la texture de peau reste présente.")

        if self.fallback(state, "ethnicity") != "Non spécifié" and has_second:
            n.append("Origine précisée avec deux personnages : le modèle a tendance à propager les attributs du "
                     "sujet principal au second. Si les deux doivent différer, décrire aussi le second personnage "
                     "ou générer plusieurs seeds.")

        if state.get("top") == "Maillot de rugby à bandes":
            n.append("Maillot à bandes : les rayures horizontales sont un endroit où le modèle ajoute volontiers "
                     "logos, irrégularités de largeur et couleurs supplémentaires. Vérifier la régularité du motif.")

        if in_set("MINIMAL_BOTTOMS", state.get("bottom")):
            if (framing in ("Corps entier", "Plan large sur l'environnement", "Jusqu'aux genoux", "Mi-cuisse")
                    and in_set("HIGH_RISK_INTERACTIONS", inter)):
                n.append("Tenue minimale, jambes visibles et interaction complexe : beaucoup de membres nus dans le "
                         "cadre, l'attribution devient difficile. Resserrer le cadrage ou simplifier le contact.")
            n.append("Ceintures élastiques : le modèle a tendance à y inventer du texte de marque. La description "
                     "garde volontairement une ceinture unie et lisse ; vérifier le rendu.")

        for key in [f["key"] for f in FIELDS] + BOOL_KEYS:
            label = state.get(key)
            if isinstance(label, str) and (key, label) in self.custom_notes:
                n.append(self.custom_notes[(key, label)])
        return n

    def analyse_physique(self, state, physique, role_used=False):
        """Remarques sur le physique réglé à part : contradictions avec la morphologie (quand elle n'a pas pu être
        réduite à son rôle, ex. entrée ajoutée par l'utilisateur), excès, taille."""
        n = []
        if not physique:
            return n
        morpho, chosen = state.get("morpho"), {k: row[0] for k, row in physique.items()}
        if not role_used and not in_set("NEUTRAL_MORPHOS", morpho) and len(physique) >= 2:
            n.append(f"Physique réglé en plus de « {morpho} », qui décrit déjà un corps (pas de version « rôle "
                     "seul » pour cette entrée) : les deux descriptions s'additionnent et le modèle garde la plus "
                     "habituelle en cas de désaccord. Choisir « Homme (physique réglé à part) » dans Morphologie.")
        if in_set("FLAT_BELLIES", chosen.get("belly")) and in_set("HEAVY_FATS", chosen.get("fat")):
            n.append(f"« {chosen['belly']} » avec « {chosen['fat']} » : possible (graisse sur les hanches, les "
                     "bras, le visage) mais inhabituel ; le modèle risque de choisir l'un ou l'autre.")
        if in_set("BIG_BELLIES", chosen.get("belly")) and in_set("LEAN_FATS", chosen.get("fat")):
            n.append(f"Contradiction : « {chosen['belly']} » et « {chosen['fat']} » (corps sec).")
        if not role_used and in_set("HEAVY_MORPHOS", morpho) and in_set("LEAN_FATS", chosen.get("fat")):
            n.append(f"Contradiction : « {morpho} » décrit un gabarit lourd, « {chosen['fat']} » un corps sec.")
        if not role_used and in_set("LIGHT_MORPHOS", morpho) and (in_set("BIG_MUSCLES", chosen.get("muscle"))
                                                                  or chosen.get("frame") in ("Large", "Massive")):
            n.append(f"Contradiction : « {morpho} » décrit un gabarit léger, le physique réglé un corps massif.")
        if chosen.get("height") in ("Petit", "Grand", "Très grand, imposant"):  # retenue : les jambes sont cadrées
            n.append("Taille : seul dans l'image, un personnage petit ou grand se distingue mal. Les proportions "
                     "(longueur des jambes) aident ; un second personnage ou un objet familier donne l'échelle.")
        if in_set("SMALL_FRAMES", chosen.get("frame")) and in_set("BIG_MUSCLES", chosen.get("muscle")):
            n.append("Carrure étroite avec une musculature très développée : proportions difficiles pour le modèle, "
                     "qui élargit souvent les épaules de lui-même.")
        if chosen.get("muscle") == "Culturiste":
            n.append("Culturiste : le modèle exagère facilement (veines saillantes, muscles « en ballon », peau "
                     "huilée). « Très musclé » donne un rendu plus naturel.")
        if in_set("BIG_MUSCLES", chosen.get("muscle")) and in_set("HEAVY_FATS", chosen.get("fat")):
            n.append("Très musclé et enrobé : gabarit d'homme fort (strongman), cohérent ; préciser « Massive » en "
                     "carrure aide le modèle à le lire ainsi.")
        return n

    def analyse_equipment(self, state, equipment, clothes_count):
        """Remarques sur l'équipement de heroic fantasy (listes ajoutées, absentes du fichier HTML d'origine)."""
        n = []
        labels = {row[0] for row in equipment}
        weapon = state.get("weapon")
        held = weapon in labels and in_set("HELD_WEAPONS", weapon)
        pose = state.get("pose")
        if held and (in_set("HANDS_BUSY_POSES", pose) or state.get("arms_on_chest")):
            n.append(f"Arme en main (« {weapon} ») et pose qui occupe déjà les mains (« {pose} »"
                     + (", bras croisés" if state.get("arms_on_chest") else "") + ") : le modèle doit choisir et "
                     "ajoute souvent une main de trop. Prendre une pose « arme en main » ou ranger l'arme "
                     "(fourreau, dos).")
        if in_set("WEAPON_POSES", pose) and not held:
            n.append(f"La pose « {pose} » suppose une arme en main : en choisir une dans Équipement, sinon le modèle "
                     "en invente une, souvent mal tenue.")
        if weapon == "Lames jumelles enchaînées (style Kratos)" and held:
            n.append("Lames enchaînées : les chaînes s'emmêlent facilement avec les bras et les doigts. Garder une "
                     "pose simple et un cadrage poitrine ou genoux ; générer plusieurs seeds.")
        if state.get("head") == "Heaume fermé (visage caché)":
            n.append("Heaume fermé : plus de risque de visage raté, mais l'expression et l'identité du personnage "
                     "disparaissent (âge, barbe et cheveux ne se verront pas).")
        worn_keys = {self.lookup(k, state.get(k))[0] for k in WEAR_KEYS if k in self.tables}
        pieces = clothes_count + sum(1 for row in equipment if row[0] in worn_keys)  # vêtements portés seulement
        if pieces >= 7:
            n.append(f"Tenue très chargée ({pieces} éléments) : au-delà de 5-6 pièces, le modèle en oublie ou les "
                     "fusionne. Garder celles qui comptent pour le personnage.")
        if in_set("GAME_PHOTO_TYPES", state.get("photo_type")) and self.fallback(state, "medium") != "Aucun ancrage":
            n.append("Rendu de jeu vidéo et ancrage « vraie photographie » se contredisent : choisir « Aucun "
                     "ancrage » dans Ancrage du médium, ou un type de photo réaliste.")
        if in_set("SHOWER_POSES", pose) and in_set("DRY_STATES", state.get("state")):
            n.append(f"Douche et état « {state.get('state')} » se contredisent (le prompt dira peau sèche / propre "
                     "et sèche sous l'eau) : choisir « Mouillé, mousse de savon » dans État physique.")
        if in_set("VIVID_PALETTES", self.fallback(state, "palette")) and self.fallback(state, "contrast") in FLAT_CONTRASTS:
            n.append(f"Colorimétrie « {self.fallback(state, 'palette')} » et contraste « {self.fallback(state, 'contrast')} » "
                     "se contredisent (couleurs vives contre rendu plat et mat) : le modèle tranche au hasard.")
        if in_set("CANDID_PHOTO_TYPES", state.get("photo_type")) and in_set("POSED_POSES", pose):
            n.append(f"« {state.get('photo_type')} » et « {pose} » (pose réglementaire) se "
                     "contredisent : le modèle garde la pose. Choisir un type de photo posé (ex. « Photo posée "
                     "pour les réseaux sociaux », « Portrait officiel militaire »).")
        if in_set("CAMO_TOPS", state.get("top")):
            n.append("Camouflage : motif fin et irrégulier, que le modèle rend souvent en bouillie dans les petites "
                     "surfaces (manches, plis). Il tient mieux en cadrage poitrine ou genoux qu'en plan large.")
        if in_set("MILITARY_UNIFORMS", state.get("top")):
            n.append("Uniforme militaire : écussons, grades, drapeaux et nom brodé apparaissent souvent tout seuls, "
                     "avec du faux texte. Vérifier la poitrine et les manches ; un autre seed suffit en général.")
        if in_set("SHINY_FINISHES", state.get("finish")) and state.get("finish") in labels:
            n.append("Métal poli ou doré : reflets spéculaires, contraste en hausse. « Aplatir » le ramène à un "
                     "équipement usé.")
        return n

    def analyse_contrast(self, state, cscore, dark_on_dark):
        n = []
        light, cam = state.get("light"), state.get("camera")
        render, skin = self.fallback(state, "render"), self.fallback(state, "skin")
        contr = self.fallback(state, "contrast")

        if in_set("WET_STATES", state.get("state")):
            n.append("Peau mouillée (pluie, douche) : l'eau couvre le sujet de reflets spéculaires. C'est le premier "
                     "poste de contraste du prompt. « Légèrement humide de sueur » donne le même contexte sans les "
                     "hautes lumières.")
        if in_set("SMARTPHONE_CAMERAS", cam) and state.get("photo_type") not in STYLES:  # stylisé : pas d'objectif
            n.append("Le mot « smartphone » appelle le traitement HDR calculé des téléphones : tons foncés "
                     "remontés, saturation et accentuation fortes. Un objectif plein format donne un rendu plus "
                     "neutre.")
        if in_set("TEXTURED_SKINS", skin):
            n.append(f"« {skin} » monte le micro-contraste et la netteté locale, façon curseur Clarté. À réserver "
                     "aux rendus doux par ailleurs.")
        if dark_on_dark:
            n.append("Vêtement sombre dans un décor sombre : les noirs s'écrasent et la peau ressort en orange sur "
                     "le fond. Éclaircir la pièce ou la tenue est le levier le plus efficace sur ce modèle.")
        if in_set("HIGH_CONTRAST_LIGHTS", light) and not in_set("SOFT_LIGHTS", light) and contr in FLAT_CONTRASTS:
            n.append(f"Consignes contradictoires : « {light} » est une lumière dure, « {contr} » demande l'inverse. "
                     "Le modèle tranchera seul, le plus souvent vers la lumière.")
        if in_set("HIGH_CONTRAST_RENDERS", render) and contr in FLAT_CONTRASTS:
            n.append(f"« {render} » porte déjà sa propre tonalité, marquée, et contredit « {contr} ». Aligner les "
                     "deux ou neutraliser le rendu.")
        palette = self.fallback(state, "palette")
        if in_set("MONOCHROME_RENDERS", render) and self.lookup("palette", palette)[1]:
            n.append(f"« {render} » est un rendu noir et blanc ou sépia : la colorimétrie « {palette} » décrit des "
                     "couleurs et le contredit. Choisir « — (aucune consigne) » en colorimétrie.")
        if cscore >= 6:
            n.append("Contraste estimé très élevé : c'est la signature du modèle distillé, pas un défaut de "
                     "réglage. « Aplatir » ramène la lumière, la tonalité et la colorimétrie à une base neutre.")
        elif cscore <= -8:
            n.append("Contraste estimé très bas : le risque devient le voile gris et les carnations ternes. "
                     "Remonter d'un cran la tonalité ou repasser la colorimétrie en neutre.")
        return n

    # ------------------------------------------------ Aplatir / Simplifier
    def flatten(self, state):
        """Ramène la photographie à une base neutre. Renvoie (nouvel état, changements)."""
        s, changes = dict(state), []

        def put(key, value, text):
            if s.get(key) != value:
                s[key] = value
                changes.append(text)

        if in_set("WET_STATES", s.get("state")):
            put("state", "Légèrement humide de sueur", "État : pluie → sueur légère")
        if in_set("SMARTPHONE_CAMERAS", s.get("camera")):
            put("camera", "50mm f/2", "Caméra : smartphone → 50 mm plein format")
        if in_set("HIGH_CONTRAST_LIGHTS", s.get("light")):
            put("light", "Jour couvert diffus (calibré)", "Lumière : dure → diffuse")
        if in_set("HIGH_CONTRAST_RENDERS", self.fallback(s, "render")):
            put("render", "Documentaire neutre (recommandé)", "Rendu : neutralisé")
        if in_set("TEXTURED_SKINS", self.fallback(s, "skin")):
            put("skin", "Naturelle (recommandé)", "Peau : micro-contraste réduit")
        put("contrast", "Plat, noirs relevés", "Contraste : noirs relevés")
        if in_set("MONOCHROME_RENDERS", self.fallback(s, "render")):
            put("palette", "— (aucune consigne)", "Colorimétrie : aucune (rendu noir et blanc ou sépia)")
        else:
            put("palette", "Doux, légèrement désaturé", "Colorimétrie : douce et neutre")
        if in_set("SHINY_FINISHES", s.get("finish")):
            put("finish", "Usé, marqué par les combats", "Équipement : métal poli → usé (moins de reflets)")
        if in_set("DARK_COLOURS", self.fallback(s, "top_color")) and in_set("DARK_LOCATIONS", s.get("location")):
            put("top_color", "Gris chiné", "Couleur du haut : sombre → gris chiné")
        if not changes:
            changes.append("Rien à aplatir : la photographie est déjà sur une base neutre.")
        return self._keep_known(s), changes

    def simplify(self, state):
        """Remplace les configurations les moins fiables pour ce modèle. Renvoie (nouvel état, changements)."""
        s, changes = dict(state), []
        if s.get("pose") == "Allongé sur le ventre (déconseillé)":
            s["pose"] = "Allongé sur le dos (table de soin)"
            changes.append("Pose : ventre → dos")

        swaps = {
            "Aider à se relever": ("Un assis, un debout", "Interaction : aide à se relever → un assis / un debout"),
            "Poignée de main": ("Debout côte à côte", "Interaction : poignée de main → côte à côte"),
            "Hug frontal après match": ("Accolade latérale (side hug)",
                                        "Interaction : hug frontal → accolade latérale"),
            "Manipulation d'un membre": ("Examen simple de l'épaule",
                                         "Interaction : manipulation → examen simple de l'épaule"),
        }
        if s.get("interaction") in swaps:
            s["interaction"], text = swaps[s["interaction"]]
            changes.append(text)

        if s.get("interaction") == "Massage du quadriceps":
            if s.get("pose") != "Allongé sur le dos (table de soin)":
                s["pose"] = "Allongé sur le dos (table de soin)"
                changes.append("Pose : patient allongé sur le dos")
            if not s.get("arms_on_chest"):
                s["arms_on_chest"] = True
                changes.append("Bras du patient placés sur la poitrine")
            if in_set("WIDE_FRAMINGS", s.get("framing")) or s.get("framing") == "Portrait serré (visage / épaules)":
                s["framing"] = "Jusqu'aux genoux"
                changes.append("Cadrage : jusqu'aux genoux")

        if s.get("framing") == "Plan large sur l'environnement":
            s["framing"] = "Corps entier"
            changes.append("Cadrage : plan large → corps entier")
        elif s.get("framing") == "Corps entier" and s.get("secondary") != "Aucun":
            s["framing"] = "Jusqu'aux genoux"
            changes.append("Cadrage : corps entier → jusqu'aux genoux")

        if in_set("HANDS_NEAR_THIGHS_POSES", s.get("pose")) and in_set("HIGH_RISK_INTERACTIONS", s.get("interaction")):
            s["pose"] = "Debout, détendu"
            changes.append("Pose : mains éloignées de la zone d'interaction")

        if s.get("pose", "").startswith("Allongé") and s.get("orientation") in STANDING_ORIENTATIONS:
            s["orientation"] = "Vue légèrement plongeante"
            changes.append("Orientation : angle caméra adapté à une pose allongée")

        if not s.get("simple_bg"):
            s["simple_bg"] = True
            changes.append("Arrière-plan simplifié")

        if in_set("HELD_WEAPONS", s.get("weapon")) and (in_set("HANDS_BUSY_POSES", s.get("pose"))
                                                        or s.get("arms_on_chest")):
            weapon = s["weapon"]
            s["weapon"] = ("Katana au fourreau" if "atana" in weapon else
                           "Fusil en bandoulière dans le dos" if weapon.startswith("Fusil") else
                           "Épée au fourreau (à la hanche)")
            changes.append(f"Arme : « {s['weapon']} » (les mains sont déjà occupées par la pose)")
        if not changes:
            changes.append("Rien à simplifier : la scène est déjà dans une configuration sûre pour ce modèle.")
        return self._keep_known(s), changes

    def _keep_known(self, s):
        """Une valeur absente des listes (entrée masquée par l'utilisateur) retombe sur la première entrée."""
        for f in FIELDS:
            if s.get(f["key"]) not in self.labels(f["key"]):
                s[f["key"]] = self.tables[f["key"]][0][0]
        return s


# ------------------------------------------------------------------ stockage
class BuilderStore:
    """Profils, options et préférences du constructeur, dans un fichier JSON local (prompts/builder.json)."""

    def __init__(self, path=None):
        self.path = Path(path or STORE_FILE)
        data = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        if not isinstance(data, dict):
            data = {}
        profiles = data.get("profiles")
        self.profiles = profiles if isinstance(profiles, dict) and profiles else copy.deepcopy(DATA["profiles"])
        self.options = data.get("options") if isinstance(data.get("options"), dict) else {}
        self.ui = data.get("ui") if isinstance(data.get("ui"), dict) else {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"profiles": self.profiles, "options": self.options, "ui": self.ui},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def export(self, path):
        options = self.options.get("options", self.options)
        Path(path).write_text(json.dumps({"profiles": self.profiles, "options": options, "ui": self.ui},
                                         indent=2, ensure_ascii=False), encoding="utf-8")

    def import_file(self, path):
        """Importe profils et options d'une sauvegarde (même format que l'export du fichier HTML).
        Renvoie le nombre de profils importés ; lève ValueError si le fichier n'est pas reconnu."""
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("Fichier non reconnu.")
        count = 0
        if isinstance(obj.get("profiles"), dict):
            for name, profile in obj["profiles"].items():
                if isinstance(profile, dict):
                    self.profiles[name] = profile
                    count += 1
        if isinstance(obj.get("options"), dict):
            self.options = {"options": obj["options"]}
        self.save()
        return count
