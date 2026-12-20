"""Bibliothèque de prompts (un fichier JSON par onglet) et mouvements de caméra pour l'image -> vidéo."""

import json
import time
from pathlib import Path

from user_data import PROMPTS_DIR  # %USERPROFILE%\emaki.data\prompts (voir user_data.py)


class PromptLibrary:
    """Prompts enregistrés sous un nom : prompts/<kind>.json = {nom: {"prompt", "negative", "saved"}}."""

    def __init__(self, kind, folder=PROMPTS_DIR):
        self.path = Path(folder) / f"{kind}.json"

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)  # écriture atomique : pas de fichier à moitié écrit en cas de coupure

    # Tri de la liste : clé -> (libellé du menu, libellé court du bouton)
    SORTS = {"name": ("Par nom (A → Z)", "A→Z"),
             "recent": ("Par date, les plus récents d'abord", "Récents"),
             "oldest": ("Par date, les plus anciens d'abord", "Anciens")}

    def entries(self, sort="name"):
        """[(nom, date d'enregistrement « AAAA-MM-JJ HH:MM » ou "")] dans l'ordre demandé. Sans date (ancien
        enregistrement) : en dernier par date décroissante, en premier par date croissante ; à date égale, par nom."""
        data = self._read()
        items = [(name, str((v or {}).get("saved", "")) if isinstance(v, dict) else "") for name, v in data.items()]
        items.sort(key=lambda x: x[0].lower())
        if sort == "recent":
            items.sort(key=lambda x: x[1], reverse=True)
        elif sort == "oldest":
            items.sort(key=lambda x: x[1])
        return items

    def names(self, sort="name"):
        return [name for name, _ in self.entries(sort)]

    @property
    def _sort_file(self):
        return self.path.parent / "tri.json"

    def get_sort(self):
        """Tri choisi pour cet onglet (prompts/tri.json, gardé d'une session à l'autre)."""
        try:
            value = json.loads(self._sort_file.read_text(encoding="utf-8")).get(self.path.stem)
        except (OSError, ValueError, AttributeError):
            value = None
        return value if value in self.SORTS else "name"

    def set_sort(self, sort):
        if sort not in self.SORTS:
            return
        try:
            data = json.loads(self._sort_file.read_text(encoding="utf-8"))
            data = data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            data = {}
        data[self.path.stem] = sort
        try:
            self._sort_file.parent.mkdir(parents=True, exist_ok=True)
            self._sort_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass

    def get(self, name):
        return self._read().get(name)

    def exists(self, name):
        return name in self._read()

    def save(self, name, prompt, negative=""):
        data = self._read()
        data[name] = {"prompt": prompt, "negative": negative, "saved": time.strftime("%Y-%m-%d %H:%M")}
        self._write(data)

    def delete(self, name):
        data = self._read()
        if data.pop(name, None) is not None:
            self._write(data)


def suggest_name(prompt, words=6):
    """Nom proposé à l'enregistrement : les premiers mots du prompt."""
    text = " ".join(prompt.split()[:words]).strip(" ,.;:")
    return text[:60] or "Sans titre"


# Mouvements de caméra (libellé affiché -> formulation anglaise, mieux comprise par Wan).
CAMERA_MOVES = {
    "Plan fixe": "static camera, locked-off shot, no camera movement",
    "Zoom avant (travelling avant)": "the camera dollies in toward the subject",
    "Zoom arrière (travelling arrière)": "the camera dollies out, revealing the surroundings",
    "Zoom optique avant": "optical zoom in on the subject",
    "Travelling latéral gauche": "the camera tracks sideways to the left",
    "Travelling latéral droite": "the camera tracks sideways to the right",
    "Panoramique gauche": "the camera pans to the left",
    "Panoramique droite": "the camera pans to the right",
    "Inclinaison vers le haut (tilt up)": "the camera tilts up",
    "Inclinaison vers le bas (tilt down)": "the camera tilts down",
    "Orbite autour du sujet": "the camera orbits around the subject",
    "Grue montante": "crane shot, the camera rises upward",
    "Grue descendante": "crane shot, the camera descends",
    "Suivi du sujet (tracking)": "tracking shot, the camera follows the subject",
    "Caméra à l'épaule": "handheld camera with subtle natural shake",
    "Vue drone en avancée": "aerial drone shot flying forward",
}

CAMERA_SPEEDS = {
    "Lente": "slow and smooth",
    "Normale": "",
    "Rapide": "fast and dynamic",
}


# Sujets : libellé -> (sujet en début de phrase, sujet en milieu de phrase, possessif)
SUBJECTS = {
    "Le personnage": ("The person", "the person", "their"),
    "La femme": ("The woman", "the woman", "her"),
    "L'homme": ("The man", "the man", "his"),
    "La fille": ("The girl", "the girl", "her"),
    "Le garçon": ("The boy", "the boy", "his"),
    "L'animal": ("The animal", "the animal", "its"),
}

# Actions : libellé -> (texte anglais avec {S} sujet en début de phrase, {s} en milieu, {P} possessif,
#                       nombre de frames conseillé ou None). Enchaînements chronologiques explicites
# (« then », « at the end ») et caméra fixe quand le sujet se déplace : Wan les suit mieux.
ACTION_PRESETS = {
    "Marche vers la caméra, se retourne et repart": (
        "{S} walks slowly toward the camera, stops, then turns {P} whole body around and walks away from the "
        "camera into the distance, {P} back to the camera at the end. Natural walking motion, steady pace. "
        "Static camera, full-body wide shot, the whole body stays in frame.", 97),
    "Marche vers la caméra": (
        "{S} walks toward the camera with a natural, relaxed gait, arms swinging slightly, and stops close to the "
        "camera. Static camera, the whole body is visible at the start.", None),
    "S'éloigne de dos": (
        "{S} turns around and walks away from the camera into the distance, {P} back to the camera, getting "
        "smaller in the frame. Natural walking motion. Static camera, wide shot.", None),
    "Se retourne vers la caméra et sourit": (
        "{S} is facing away from the camera, then slowly turns around to face the camera and smiles warmly. "
        "Subtle, natural movement, calm expression.", None),
    "Salue de la main": (
        "{S} looks at the camera, smiles and waves {P} hand in a friendly greeting, then lowers {P} arm. "
        "Natural gesture, slight head movement.", None),
    "S'assoit": (
        "{S} slowly bends {P} knees and sits down, then settles into a relaxed seated position. "
        "Smooth, natural motion.", None),
    "Danse lentement": (
        "{S} dances slowly and gracefully, swaying and moving {P} arms softly to the rhythm. "
        "Smooth, fluid motion, the whole body visible.", None),
    "Regarde autour de soi": (
        "{S} slowly looks around, turning {P} head to the left, then to the right, with a curious expression, "
        "then looks back at the camera.", None),
    "Éclate de rire": (
        "{S} bursts into natural laughter, head tilting back slightly, shoulders shaking, then smiles at the "
        "camera.", None),
    "Court vers la caméra": (
        "{S} runs toward the camera with an energetic, natural stride and stops just in front of the camera. "
        "Static camera, the whole body is visible at the start.", 97),
    "Cheveux au vent": (
        "A gentle breeze blows through {s}'s hair and clothes; {s} closes {P} eyes and breathes calmly. "
        "Subtle, natural motion.", None),
    "Se lave sous la douche (se frotte le corps)": (
        "{S} stands under a running shower and washes, slowly rubbing soap over {P} chest, arms and shoulders with "
        "both hands, water streaming down {P} body and white soap lather on {P} skin. Natural, unhurried "
        "movements. Static camera.", None),
    "Se sèche avec une serviette": (
        "{S} dries off with a towel, first rubbing {P} hair, then {P} face, chest and arms, with natural, "
        "unhurried movements. Static camera.", None),
    "Reste immobile, vivant (respiration, clignements)": (
        "{S} stands still, breathing naturally and blinking, with subtle micro-movements of the head and "
        "shoulders. Very natural, calm, lifelike. Static camera.", None),
    # Demi-tours dérivés de « Marche vers la caméra, se retourne et repart », qui fonctionne : mêmes tournures
    # (« walks/steps… stops, then turns his whole body around », « his back to the camera at the end », « natural
    # walking motion, steady pace », plan large), seule la fin change. Constaté avec des demi-tours « sur place »
    # (pivot, rotation lente et continue, « stays on the same spot ») : le personnage ne se retourne pas, ou
    # morphing (fondu entre la vue de face et la vue de dos).
    "Marche vers la caméra, se retourne et reste de dos": (
        "{S} walks slowly toward the camera, stops, then turns {P} whole body around and stays there, {P} back to "
        "the camera at the end. Natural walking motion, steady pace. Static camera, full-body wide shot, the "
        "whole body stays in frame.", 97),
    "Fait un pas, se retourne et reste de dos": (
        "{S} takes one step toward the camera, stops, then turns {P} whole body around and stays there, {P} back "
        "to the camera at the end. Natural walking motion, steady pace. Static camera, full-body wide shot, the "
        "whole body stays in frame.", None),
    "Sous la douche : se retourne et reste de dos": (
        "{S} stands under the running shower, takes one step forward, stops, then turns {P} whole body around and "
        "stays under the water, {P} back to the camera at the end, water streaming down {P} back. Natural "
        "walking motion, steady pace. Static camera, full-body wide shot, the whole body stays in frame.", None),
}
BUILTIN_ACTIONS = dict(ACTION_PRESETS)  # préréglages livrés ; ACTION_PRESETS = eux + ceux de l'utilisateur

# Actions qui finissent de dos : la description « de face » de l'image les contredit (voir gui_app). Une action
# modifiée ou ajoutée par l'utilisateur l'est aussi si son texte le dit (voir is_turn_away).
TURN_AWAY_ACTIONS = {"Marche vers la caméra, se retourne et repart", "S'éloigne de dos",
                     "Marche vers la caméra, se retourne et reste de dos", "Fait un pas, se retourne et reste de dos",
                     "Sous la douche : se retourne et reste de dos"}
TURN_AWAY_WORDS = ("back to the camera", "face away from the camera", "faces away from the camera", "from behind")

# Préréglages de l'utilisateur (ajoutés, ou livrés puis modifiés) : prompts/actions.json =
# {nom: {"text": modèle anglais, "frames": nombre conseillé ou null}}.
ACTIONS_FILE = PROMPTS_DIR / "actions.json"


def _user_actions():
    try:
        data = json.loads(ACTIONS_FILE.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if isinstance(v, dict) and isinstance(v.get("text"), str)}
    except (OSError, ValueError, AttributeError):
        return {}


def reload_actions():
    """Recharge ACTION_PRESETS (modifié sur place : les listes qui le référencent restent à jour)."""
    ACTION_PRESETS.clear()
    ACTION_PRESETS.update(BUILTIN_ACTIONS)
    for name, entry in _user_actions().items():
        frames = entry.get("frames")
        ACTION_PRESETS[name] = (entry["text"], int(frames) if isinstance(frames, (int, float)) and frames else None)
    return ACTION_PRESETS


def check_template(text):
    """Erreur lisible si le modèle d'action est invalide (accolades), None sinon."""
    if not text.strip():
        return "Le texte de l'action est vide."
    try:
        text.format(S="x", s="x", P="x")
    except (KeyError, IndexError, ValueError) as e:
        return (f"Texte invalide ({e}) : seules les marques {{S}}, {{s}} et {{P}} sont permises entre accolades "
                "(sujet en début de phrase, sujet en milieu de phrase, possessif).")
    return None


def save_action(name, text, frames=None):
    error = check_template(text)
    if error:
        raise ValueError(error)
    data = _user_actions()
    data[name] = {"text": text.strip(), "frames": frames}
    ACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = ACTIONS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ACTIONS_FILE)
    reload_actions()


def delete_action(name):
    """Supprime une action ajoutée, ou rétablit l'original d'une action livrée modifiée."""
    data = _user_actions()
    if data.pop(name, None) is not None:
        ACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        ACTIONS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_actions()


def action_state(name):
    """"builtin" (livrée, intacte), "modified" (livrée, modifiée) ou "user" (ajoutée)."""
    if name not in _user_actions():
        return "builtin"
    return "modified" if name in BUILTIN_ACTIONS else "user"


def is_turn_away(name):
    entry = ACTION_PRESETS.get(name)
    return name in TURN_AWAY_ACTIONS or bool(entry and any(w in entry[0] for w in TURN_AWAY_WORDS))


def action_phrase(action, subject="Le personnage"):
    """Texte anglais de l'action pour le sujet choisi ; renvoie (texte, frames conseillées ou None)."""
    template, frames = ACTION_PRESETS[action]
    start, middle, possessive = SUBJECTS.get(subject, SUBJECTS["Le personnage"])
    text = template.format(S=start, s=middle, P=possessive)
    return text, frames


reload_actions()


def camera_phrase(move, speed="Lente"):
    """Phrase à ajouter au prompt, ex. « Camera: the camera pans to the left, slow and smooth. »"""
    base = CAMERA_MOVES[move]
    adverb = "" if move == "Plan fixe" else CAMERA_SPEEDS.get(speed, "")
    return f"Camera: {base}{', ' + adverb if adverb else ''}."
