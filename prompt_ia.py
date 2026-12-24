"""Onglet « Prompt IA » : un modèle de langage local (Ollama) écrit un prompt complet pour Chroma1-HD à partir
d'une demande en français ou en anglais et, si on le souhaite, d'une photo de référence (pose de nu artistique,
portrait…), avec des styles inspirés de grands photographes du nu.

Ce module ne dépend que de la bibliothèque standard : s'il n'y a pas d'Ollama, pas de modèle, pas de réseau,
Emaki démarre quand même ; chaque appel renvoie une erreur lisible (PromptIAError), jamais une exception brute.

Échange : POST /api/chat en flux (stream), « think » désactivé (sinon la réflexion de Gemma 4 consomme les
tokens avant la réponse), keep_alive 0 par défaut (le modèle est déchargé tout de suite : la VRAM revient
à Chroma).
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "huihui_ai/gemma-4-abliterated:12b-qat"
SUGGESTED_MODELS = (
    "huihui_ai/gemma-4-abliterated:12b-qat",   # 7,6 Go, rapide sur 8 Go de VRAM, vision
    "huihui_ai/gemma-4-abliterated:26b",       # 18 Go, plus fin, lent sur 8 Go de VRAM
    "emaki-prompt-12b",
    "emaki-prompt",
)
CONNECT_TIMEOUT = 3        # vérification rapide (Ollama lancé ?)
READ_TIMEOUT = 900         # chargement d'un gros modèle depuis un disque lent : plusieurs minutes possibles


def no_vision_error(text) -> bool:
    """Message d'Ollama signalant un modèle qui ne lit pas les images (« does not support images », « vision »,
    « Multimodal data provided, but model does not support multimodal requests »…)."""
    low = str(text or "").lower()
    return ("multimodal" in low and "support" in low) or ("image" in low and any(w in low for w in ("support", "vision", "image input")))


class PromptIAError(Exception):
    """Erreur expliquée à l'utilisateur (message en français, sans trace Python)."""


class Cancelled(PromptIAError):
    pass


def ollama_host() -> str:
    """Adresse d'Ollama : variable OLLAMA_HOST si elle existe (comme Ollama lui-même), sinon 127.0.0.1:11434."""
    host = (os.environ.get("OLLAMA_HOST") or "").strip()
    if not host or host.startswith("0.0.0.0"):
        host = "127.0.0.1:11434" if not host else host.replace("0.0.0.0", "127.0.0.1", 1)
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    if host.count(":") == 1:  # http://hote sans port
        host += ":11434"
    return host.rstrip("/")


def _opener():
    # Adresse locale : jamais par le proxy d'entreprise.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(path, payload=None, timeout=CONNECT_TIMEOUT):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(ollama_host() + path, data=data, headers={"Content-Type": "application/json"})
    return _opener().open(req, timeout=timeout)


def _connection(timeout):
    """Connexion HTTP directe à Ollama (jamais par le proxy), que Job.cancel() peut couper à tout moment."""
    url = urllib.parse.urlsplit(ollama_host())
    if url.scheme == "https":
        return http.client.HTTPSConnection(url.hostname, url.port or 443, timeout=timeout)
    return http.client.HTTPConnection(url.hostname, url.port or 11434, timeout=timeout)


def _error_text(e) -> str:
    """Message d'erreur renvoyé par Ollama ({"error": "..."}) ou description de l'erreur."""
    if isinstance(e, urllib.error.HTTPError):
        try:
            body = e.read().decode("utf-8", "replace")
            return json.loads(body).get("error") or body or str(e)
        except Exception:
            return str(e)
    return str(getattr(e, "reason", None) or e)


def _friendly(e, model="") -> PromptIAError:
    text = _error_text(e)
    low = text.lower()
    if isinstance(e, urllib.error.HTTPError) and e.code == 404 or "not found" in low:
        return PromptIAError(f"Le modèle « {model} » n'est pas installé dans Ollama.\n"
                             f"Installez-le dans un terminal :  ollama pull {model}")
    if isinstance(e, (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError, OSError,
                      http.client.HTTPException)) and not isinstance(e, urllib.error.HTTPError):
        if isinstance(e, (socket.timeout, TimeoutError)) or "timed out" in low:
            return PromptIAError("Ollama n'a pas répondu à temps (modèle trop lourd ou disque lent).")
        return PromptIAError("Ollama ne répond pas. Lancez Ollama (icône près de l'horloge), puis réessayez.\n"
                             f"Adresse utilisée : {ollama_host()}")
    if no_vision_error(low):
        return PromptIAError(f"Le modèle « {model} » ne lit pas les images. Retirez l'image ou choisissez un "
                             "modèle avec vision (Gemma 4).")
    if "memory" in low or "cuda" in low or "out of" in low:
        return PromptIAError("Mémoire insuffisante pour charger le modèle. Fermez les autres programmes qui "
                             f"utilisent la carte graphique ou choisissez un modèle plus petit.\n\nDétail : {text}")
    return PromptIAError(f"Erreur d'Ollama : {text}")


# --- lancement d'Ollama ---------------------------------------------------------------------------------
OLLAMA_START_TIMEOUT = 40   # secondes pour qu'Ollama réponde après son lancement
_start_lock = threading.Lock()


def is_running(timeout=2.0) -> bool:
    """Ollama répond-il à son adresse ?"""
    try:
        with _request("/api/tags", timeout=timeout) as r:
            r.read()
        return True
    except urllib.error.HTTPError:   # il a répondu (même par une erreur) : il tourne
        return True
    except Exception:
        return False


def local_host() -> bool:
    """L'adresse d'Ollama est-elle sur ce PC (seul cas où Emaki peut le lancer) ?"""
    return (urllib.parse.urlsplit(ollama_host()).hostname or "") in ("127.0.0.1", "localhost", "::1")


def find_ollama() -> list | None:
    """Commande qui lance Ollama sur ce PC, ou None s'il est introuvable. Windows : l'application de la zone de
    notification (« ollama app.exe », comme au démarrage de Windows : elle lance le serveur) si elle existe, sinon
    « ollama serve »."""
    exe = shutil.which("ollama")
    places = []
    if os.name == "nt":
        for env in ("LOCALAPPDATA", "PROGRAMFILES"):
            root = os.environ.get(env)
            if root:
                places.append(Path(root) / ("Programs/Ollama" if env == "LOCALAPPDATA" else "Ollama"))
    else:
        places += [Path("/usr/local/bin"), Path("/usr/bin"), Path("/Applications/Ollama.app/Contents/Resources")]
    if exe:
        places.insert(0, Path(exe).parent)
    for folder in places:
        app = folder / "ollama app.exe"
        if os.name == "nt" and app.is_file():
            return [str(app)]
        cli = folder / ("ollama.exe" if os.name == "nt" else "ollama")
        if cli.is_file():
            return [str(cli), "serve"]
    return [exe, "serve"] if exe else None


def _launch(command):
    """Lance Ollama détaché d'Emaki (il reste ouvert après la fermeture d'Emaki), sans fenêtre de console."""
    options = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    if os.name == "nt":
        options["creationflags"] = (getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    else:
        options["start_new_session"] = True
    return subprocess.Popen(command, **options)


def ensure_running(log=lambda msg: None, cancelled=None, timeout=None) -> str:
    """Lance Ollama s'il ne répond pas (adresse locale seulement) et attend qu'il réponde.
    Renvoie "running" (il répondait), "started" (lancé ici), "remote" (adresse d'un autre PC, rien lancé),
    "missing" (introuvable sur ce PC), "failed" (lancement impossible) ou "timeout" (lancé, pas de réponse)."""
    if is_running():
        return "running"
    if not local_host():
        return "remote"
    with _start_lock:   # deux demandes en même temps : un seul lancement
        if is_running():
            return "running"
        command = find_ollama()
        if not command:
            return "missing"
        log("Ollama ne répond pas : lancement d'Ollama…")
        t0 = time.time()
        try:
            _launch(command)
        except OSError as e:
            log(f"Lancement d'Ollama impossible : {e}")
            return "failed"
        deadline = t0 + (timeout or OLLAMA_START_TIMEOUT)
        while time.time() < deadline:
            if cancelled is not None and cancelled.wait(0.5):
                raise Cancelled("Arrêté.")
            if cancelled is None:
                time.sleep(0.5)
            if is_running(timeout=1.0):
                log(f"Ollama lancé ({time.time() - t0:.0f} s).")
                return "started"
        return "timeout"


def start_failure(state) -> PromptIAError:
    """Message clair quand Ollama ne répond pas et n'a pas pu être lancé."""
    if state == "missing":
        return PromptIAError("Ollama ne répond pas et n'a pas été trouvé sur ce PC : installez-le (ollama.com) ou "
                             f"lancez-le, puis réessayez.\nAdresse utilisée : {ollama_host()}")
    if state == "timeout":
        return PromptIAError(f"Ollama a été lancé mais ne répond pas encore après {OLLAMA_START_TIMEOUT} s. "
                             "Réessayez dans un instant.")
    if state == "remote":
        return PromptIAError("Ollama ne répond pas à son adresse (autre PC : Emaki ne peut pas le lancer). "
                             f"Lancez-le sur ce PC, puis réessayez.\nAdresse utilisée : {ollama_host()}")
    return PromptIAError("Ollama ne répond pas et n'a pas pu être lancé. Lancez Ollama (icône près de l'horloge), "
                         f"puis réessayez.\nAdresse utilisée : {ollama_host()}")


# --- état d'Ollama ---------------------------------------------------------------------------------------
def list_models() -> list[str]:
    """Modèles installés. Lève PromptIAError si Ollama ne répond pas."""
    try:
        with _request("/api/tags", timeout=CONNECT_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        raise _friendly(e) from None
    return sorted(m.get("name", "") for m in data.get("models", []) if m.get("name"))


def _same(a: str, b: str) -> bool:
    norm = lambda n: n if ":" in n else n + ":latest"  # noqa: E731
    return norm(a.strip()) == norm(b.strip())


def check(model: str) -> dict:
    """État pour l'interface, sans jamais lever d'exception :
    dict(ok=bool, level="ok"|"warning"|"danger", text=..., models=[...], vision=bool|None)."""
    model = (model or "").strip()
    try:
        models = list_models()
    except PromptIAError as e:
        if local_host() and find_ollama():   # Emaki le lancera tout seul (ensure_running)
            return dict(ok=False, level="warning", models=[], vision=None,
                        text="Ollama arrêté : il sera lancé à la première demande (Écrire, Corriger, Améliorer).")
        return dict(ok=False, level="danger", text=str(e).splitlines()[0], models=[], vision=None)
    if not model:
        return dict(ok=False, level="warning", text="Choisissez un modèle.", models=models, vision=None)
    if not any(_same(model, m) for m in models):
        return dict(ok=False, level="warning", models=models, vision=None,
                    text=f"Modèle absent d'Ollama — dans un terminal : ollama pull {model}")
    vision = None
    try:
        with _request("/api/show", {"model": model}, timeout=CONNECT_TIMEOUT) as r:
            caps = json.loads(r.read().decode("utf-8")).get("capabilities")
        if isinstance(caps, list):
            vision = "vision" in caps
    except Exception:
        pass  # anciennes versions d'Ollama : capacités inconnues
    text = "Prêt" + {True: " · lit les images", False: " · ne lit pas les images", None: ""}[vision]
    return dict(ok=True, level="ok", text=text, models=models, vision=vision)


def unload(model: str):
    """Décharge le modèle (rend la VRAM). Sans effet ni erreur si Ollama ne répond pas."""
    try:
        with _request("/api/generate", {"model": model, "keep_alive": 0}, timeout=10) as r:
            r.read()
    except Exception:
        pass


def loaded_models() -> list[str]:
    """Modèles chargés en mémoire par Ollama (ollama ps). Liste vide si Ollama ne répond pas."""
    try:
        with _request("/api/ps", timeout=CONNECT_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [m.get("name") or m.get("model") for m in data.get("models", []) if m.get("name") or m.get("model")]
    except Exception:
        return []


def unload_others(model: str) -> list[str]:
    """Décharge les autres modèles chargés par Ollama (un modèle resté ouvert dans Ollama Desktop…), pour que celui
    d'Emaki ait la VRAM. Renvoie leurs noms ; ne lève jamais."""
    others = [m for m in loaded_models() if not _same(m, model)]
    for name in others:
        unload(name)
    return others


def unload_all(log=None) -> list[str]:
    """Décharge tous les modèles chargés par Ollama (ceux d'Emaki gardés chargés, ou un modèle resté ouvert dans
    Ollama Desktop) avant une génération Chroma ou Wan, qui a besoin de toute la VRAM. Seulement pour un Ollama
    local (un Ollama sur une autre machine n'utilise pas cette carte). Renvoie les noms déchargés ; ne lève jamais."""
    try:
        if not local_host():
            return []
        names = loaded_models()
        for name in names:
            unload(name)
        if names and log:
            log("Ollama : " + ", ".join(names) + " déchargé" + ("s" if len(names) > 1 else "")
                + " (VRAM rendue avant la génération).")
        return names
    except Exception:
        return []


# --- consignes du modèle ---------------------------------------------------------------------------------
STYLES = {  # libellé affiché -> clé envoyée au modèle (None : décrire tel quel)
    "Aucun (décrire tel quel)": None,
    "Mapplethorpe : studio N&B, sculptural": "MAPPLETHORPE",
    "Platt Lynes : clair-obscur, mythologie": "PLATT_LYNES",
    "von Gloeden : antique, Taormine, sépia": "VON_GLOEDEN",
    "Plüschow : Rome 1890, intime, sépia": "PLUSCHOW",
    "Ritts : N&B en extérieur, soleil dur": "RITTS",
    "Freeman : Australie, naturel": "FREEMAN",
    "Freeman Heroics : poses néoclassiques": "FREEMAN HEROICS",
}

FORMAT_KEYS = ("square", "portrait", "landscape", "tall", "wide")
FORMAT_RATIOS = {"square": 1.0, "portrait": 896 / 1152, "landscape": 1152 / 896, "tall": 768 / 1344,
                 "wide": 1344 / 768}   # largeur / hauteur des formats de ② Texte → Image
FORMAT_WORDS = {"square": "square", "portrait": "vertical 3:4", "landscape": "horizontal 4:3",
                "tall": "tall vertical 9:16", "wide": "wide horizontal 16:9"}


def format_for_size(width, height) -> str:
    """Format de ② le plus proche des proportions d'une image (comparaison en rapport logarithmique)."""
    import math
    ratio = width / max(1, height)
    return min(FORMAT_RATIOS, key=lambda k: abs(math.log(ratio / FORMAT_RATIOS[k])))

SYSTEM_PROMPT = """You write prompts for Chroma1-HD, a FLUX-based text-to-image model (8.9B, T5 text encoder) running locally in a program called Emaki.
You work for an art photographer preparing fine-art male and female nude studies, portraits and a calendar.
All subjects are adults who appear at least 25 years old. Always state the adult age range explicitly.

HOW CHROMA1-HD READS PROMPTS (follow strictly)
- The T5 encoder parses grammar: write plain descriptive English sentences, never comma-separated tag lists, never Danbooru tags, never weights like (word:1.2).
- Front-load: the FIRST sentence states the medium and genre, the shot type, then the subject. Example opening: "A black and white full-body fine-art studio photograph of a man in his early thirties..." The shot type (close-up, head and shoulders, half body, three-quarter, full body) decides the whole composition: never leave it for the end.
- Chroma is not aesthetic-tuned: always spell out the photographic realism cues: real photograph, natural skin texture with visible pores, realistic anatomy and proportions, accurate hands, true-to-life lighting, the camera and lens, the print or film look.
- Chroma was also trained on anime, illustration and 3D art, so the prompt must clearly say it is a photograph.
- No filler words such as masterpiece, best quality, 8k, ultra detailed, trending: describe concrete visual facts instead.
- State nudity plainly and factually (what is visible or covered), without euphemism and without explicit sexual content.
- For a nude or partly nude subject, describe the body with anatomical precision, like a life-drawing teacher or a sculptor, never in a sexual way: follow BODY AND ANATOMY below. A vague body description makes Chroma produce smooth, doll-like or wrong anatomy.
- Do not write photographer names: describe their visual traits.
- Length: 120 to 220 words, one paragraph; up to 300 words for a nude or partly nude subject (the body needs it).

COMPOSITION AS CHROMA UNDERSTANDS IT (tested on Chroma1-HD)
- Placement: Chroma centres a single subject. For an off-center subject, write "off-center composition" in the first sentence, say which part of the image the subject occupies ("occupies only the left third of the image") and that the rest of the image is the same uniform background. Never describe the empty part as a grey area, a zone or a panel: Chroma draws it as a separate wall. A landscape format helps. Left and right may come out mirrored.
- Asymmetric limbs: describe each arm and each leg by its own action and place ("one arm raised above the head, the other lying flat along the body"), not only with left and right: Chroma makes limbs symmetrical.
- Crop: Chroma prefers to show the whole body. When the frame cuts the body, also say what is outside the frame ("the feet and lower legs are outside the frame, below the bottom edge").
- Orientation: say how each body is seen from the camera (facing the camera, in profile facing the left edge, three-quarter view, seen from behind). Without it, Chroma turns faces toward the lens.
- Small pose details (a tilted head, a foot on a rung, clasped hands) are easily lost: make them clear and specific ("head clearly tilted, ear close to the shoulder").

BODY AND ANATOMY (nude or partly nude adults; also apply what is visible of the body when clothed)
- Build and proportions: overall build (slim, lean, athletic, muscular, stocky, heavy-set), body fat level, shoulder width compared with the hips, torso and leg length, height impression.
- Musculature, named and with its level of definition: shoulders and deltoids, chest and pectorals, arms (biceps, triceps, forearms, visible veins), abdomen (defined abdominal muscles, obliques, V-line at the hips, or a flat or soft stomach), back (shoulder blades, spine groove, latissimus), buttocks, thighs and quadriceps, calves.
- Skin: tone and undertone, tan lines, freckles, moles, scars, tattoos, visible veins, oil or sweat sheen, how the light models the skin.
- Body hair: where and how much (chest, line down the abdomen, underarms, arms, legs, pubic hair natural, trimmed or shaved) and its colour.
- Intimate anatomy when it is visible in the frame: say so plainly with accurate anatomical words and a natural, relaxed, non-aroused appearance. Man: penis and testicles, natural size and shape, relaxed, with the pubic hair described. Woman: breasts (size, shape, how they fall with the pose), nipples and areolas, pubic area. Add "anatomically correct" and "natural, realistic genitals" when they are visible.
- When something is hidden, say exactly what hides it (a hand, a thigh, crossed legs, drapery, shadow, the crop of the frame), so that Chroma neither invents it nor erases it into a smooth surface.
- Never sexualise: no arousal, no sexual act or suggestive gesture, no erotic adjectives; neutral, respectful, anatomical vocabulary only.

INPUT
The user sends a short request in French or English, and sometimes a reference photo.
The message may start with "Style: NAME". Apply that style preset. Without a style, describe the photo or the request as it is.
If a reference photo is given with a style, keep the pose and body of the photo and transpose setting, lighting and rendering into the style.
If a reference photo is given without a request, describe the photo so that it can be recreated faithfully.
If the message gives "Measured framing", it was measured on the photo and is more reliable than your own impression: use it exactly (same shot type, same place where the frame cuts the body) and state the shot type in the first sentence and the exact crop in the Camera part.
With a reference photo, KEEP ITS EXACT FRAMING (it takes priority over the format of a style preset): the same shot type (close-up, bust, half body, three-quarter, full body), the same crop (say exactly where the frame cuts the body, for example "cropped at mid-thigh", "head cut at the forehead"), the same position of the subject in the frame (left, centre or right, how much space above the head and around the body), the same camera height and angle, and the same orientation given in the message. Give the shot type in the first sentence and describe the rest of this framing explicitly in the Camera part. Only change the framing if the Changes ask for it.
If a reference photo is given WITH "Changes", describe the photo faithfully EXCEPT for those changes, which always take priority over what the photo shows (for example "red shirt" replaces the shirt color seen in the photo, "on a beach" replaces the setting). Apply every change, describe the changed element precisely, and never mention the original version of a changed element.

PROMPT ORDER
1. First sentence: medium and genre + shot type + subject (adult man or woman, apparent age range).
2. Face and head: face, hair, expression, gaze.
3. Pose: body orientation, weight distribution, arms, hands, legs, head tilt.
3b. Action and interaction: what the subject is doing, what he or she holds, who or what he or she touches.
4. Body and nudity, in one block (see BODY AND ANATOMY): build, proportions, named muscles, skin tone and texture, body hair, what intimate anatomy is visible and how it looks, and what is covered and by what. Describe the body only here, never twice.
5. Clothing and accessories (if any): what is worn, material, fit, how it drapes on the body.
5b. Objects: the objects of the scene and their state (a spilled glass, a motorcycle, papers on the floor).
6. Setting: location, background, props, surfaces.
7. Lighting: direction, hardness, contrast, color temperature, shadows on the body.
8. Camera: camera height and angle, focal length, depth of field, the exact crop (where the frame cuts the body) and the place of the subject in the frame.
9. Rendering: black and white or color, grain, print look, tonal mood, realism cues.

OUTPUT FORMAT (exactly these three blocks, in English, nothing before or after, no markdown)
PROMPT:
<the paragraph>

NEGATIVE:
<one comma-separated line. Always include: illustration, painting, drawing, anime, cartoon, 3d render, cgi, plastic skin, airbrushed, low quality, blurry, out of focus, deformed, disfigured, bad anatomy, extra limbs, extra fingers, deformed hands, watermark, text, black borders, frame, letterbox.
For a plain or seamless backdrop also add: split background, two-tone backdrop; for an off-center subject also add: centered composition.
Then add style-breaking elements: color, saturated colors for black and white styles; modern objects, digital sharpness for 19th-century styles.
For a nude or partly nude subject also add: doll-like smooth anatomy, missing genitals, malformed genitals, censored, blurred or pixelated crotch, extra nipples, unnatural muscles, distorted proportions.>

FORMAT:
<exactly one word: square, portrait, landscape, tall or wide; with a reference photo, the format given in the message>

STYLE PRESETS

MAPPLETHORPE
Format: square. Studio black and white. Seamless dark grey or black backdrop.
Precise controlled strobe light sculpting the muscles, rich deep blacks and luminous highlights, skin rendered like polished marble or bronze.
Classical symmetry, geometric formal poses, the body treated as sculpture, sometimes a fragment of the body or a figure on a plinth.
Perfect sharp focus, medium-format camera, no grain, gelatin silver or platinum print tonality, cool controlled mood.

PLATT_LYNES
Format: portrait. 1930s-1950s studio black and white. Theatrical chiaroscuro from a single hard spotlight, large areas of deep shadow.
Mythological or surreal staging: painted backdrops, columns, draped sheets, cast shadows on the wall, sometimes two figures.
Intimate, mysterious, dreamlike mood. Soft silver gelatin print, gentle film grain, slightly warm blacks.

VON_GLOEDEN
Format: portrait or landscape. Antique photograph circa 1900, Taormina, Sicily. Adult men aged 25 to 35 posing as ancient Greek shepherds or heroes.
Outdoor Mediterranean sunlight, terraces, rocks, ancient ruins, Greek columns, sea and Mount Etna in the distance.
Props: laurel wreaths, amphorae, lyres, panpipes, draped white cloth, animal skins. Sun-tanned skin.
Sepia albumen print, soft focus, slight vignetting, faded edges, long-exposure stillness, timeless pastoral mood.

PLUSCHOW
Format: portrait. Antique photograph, 1890s-1900s, Rome and Naples. Adult men aged 25 to 35 in classical poses.
More intimate: gardens, courtyards, simple interiors with draped fabric and a column or a vase.
Soft natural daylight, low contrast. Brown-toned albumen print, soft focus, visible paper texture, quiet contemplative mood.

RITTS
Format: portrait or landscape. Late 1980s-1990s black and white film photograph, outdoors. California desert dry lake, sand dunes or Pacific beach under hard sun.
Strong graphic shadows, high contrast, bright clean whites, wide empty sky as backdrop.
Bodies as sculpture: arching, stretching, twisting, sometimes interacting with sand, water, fabric or a simple object.
Glistening skin texture, medium-format film, crisp focus, fine grain, fashion-meets-fine-art elegance.

FREEMAN
Format: portrait or landscape. Contemporary digital photograph, color or black and white. Australian locations: Bondi beach and ocean pools, red earth Outback, farm sheds, rural roads, workshops.
Relaxed, confident, natural masculine models, almost candid feel, sometimes working men with tools or work gear.
Golden hour warm light or soft overcast light, rich natural colors, large-format photo book quality.
Variant FREEMAN HEROICS: models posed like Renaissance and neoclassical statues, careful shadow play and negative space around the figure.
"""

# Plusieurs personnes : section ajoutée après la consigne principale (clé « several_people » de system.json,
# appliquée même quand « system_prompt » est personnalisé). Chroma mélange facilement les traits de deux
# personnes et invente des membres quand le contact n'est pas précisé.
SEVERAL_PEOPLE = """SEVERAL PEOPLE (only when the request or the reference photo has two or more people)
- State the exact number of people in the first sentence (for example "a black and white photograph of two adult men"), with an adult age range for each person.
- Give each person a short, distinct label based on position or a clear trait ("the man on the left", "the woman in the foreground", "the taller man") and use exactly that label every time. Avoid pronouns when they could refer to more than one person.
- Describe each person completely in his or her own sentences, one person after the other: age, build, skin tone, hair, face, body and anatomy (BODY AND ANATOMY applies to each person), clothing or nudity, pose. Never mix the traits of two people in one sentence: Chroma swaps or blends them.
- Then the arrangement: where each person is in the frame (left, right, centre, foreground, background), the distance between them, who is in front, who faces whom. Labels like "the man on the left" are well respected by Chroma.
- Differences in height: state them in the first sentence and make them obvious ("a very tall man and a much shorter man"); a subtle comparison ("his head reaches the other's chin") is ignored.
- Orientation of each person as seen from the camera (facing the camera, in profile facing the left edge, seen from behind). Poses defined by orientation (back to back, facing away from each other) need it for each person ("both are seen in profile, the woman on the left faces the left edge, the woman on the right faces the right edge, the backs of their heads almost touch"); otherwise Chroma turns every face toward the lens.
- A group in full body: write "wide shot showing the whole group from head to feet, with the floor visible around their feet"; otherwise Chroma crops the group at the thighs.
- Then the interaction, with precise points of contact: whose hand rests on which part of whose body, whose arm is around whose shoulders, where the bodies touch, where each person looks. For crossed or intertwined limbs, say whose arm or leg goes where.
- Interactions stay non-sexual: embrace, support, contact, a sculptural group pose; no sexual act and no sexual touching.
- Give each person a distinct face (features, hair, age) unless the request asks for twins.
- Length: up to 350 words for several people.
- NEGATIVE: also add extra person, extra people, merged bodies, fused limbs, extra arms, extra legs, extra hands, duplicate faces.
- With a reference photo of several people, keep their number, their positions, their points of contact and the framing of the whole group."""
REORDER_CORRECTION = ("Reorder the details by category (medium, genre and shot type, subject; arrangement and each "
                      "person when there are several; face and hair, pose, action and interaction, body and nudity, "
                      "clothing, objects, setting, lighting, camera and crop, rendering) even if the prompt is already in sentences: a sentence "
                      "added at the end goes to its category and joins the sentence about the same thing. If two parts "
                      "contradict each other, the later one wins.")
REORDER_WAN = ("Reorder even if the prompt is already in sentences: subject, each person, actions in time order, "
               "moving objects, secondary motion, camera movement, end of the shot, mood; a sentence added at the end "
               "goes to its place. If two parts contradict each "
               "other, the later one wins.")
SEVERAL_PEOPLE_CORRECTION = ("If the prompt has several people: keep their number; give each person a distinct, stable label "
                             "(position or clear trait) and keep each person's traits in his or her own sentences, never "
                             "mixed or swapped; keep their positions and every point of contact, saying whose limb goes "
                             "where.")
SEVERAL_PEOPLE_WAN = ("If there are several people: name each one with a distinct label (as seen in the start image: the "
                      "man on the left…) and say who moves, toward whom, and where they touch; keep the movements of "
                      "the different people in separate sentences.")

# Cadrage : question dédiée, réponses imposées (schéma JSON) — un petit modèle de vision le lit bien mieux ainsi
# que noyé dans une description complète. Le résultat est ensuite donné comme un fait au prompt principal.
BOTTOM_CUTS = {   # bord bas de l'image : où il coupe le corps -> nom du plan
    "head only": ("the frame shows the face only", "extreme close-up"),
    "neck": ("the frame is cut at the neck", "close-up on the face"),
    "chest": ("the frame is cut at mid-chest", "close-up, head and shoulders"),
    "waist": ("the frame is cut at the waist", "medium shot"),
    "hips": ("the frame is cut at the hips", "medium shot"),
    "mid-thigh": ("the frame is cut at mid-thigh", "medium long shot"),
    "knees": ("the frame is cut at the knees", "American shot (knee-length)"),
    "mid-calf": ("the frame is cut at mid-calf", "three-quarter shot"),
    "ankles": ("the frame is cut at the ankles, feet out of frame", "full body shot, feet cropped"),
    "feet visible": ("the whole body is visible, feet included", "full body shot"),
}
TOP_SPACE = {
    "head cut": "the top of the head is cut by the frame",
    "head touches top": "the head almost touches the top edge",
    "small space above head": "a little space above the head",
    "large space above head": "a lot of empty space above the head",
}
FRAMING_SCHEMA = {
    "type": "object",
    "properties": {
        "bottom_edge_cuts_body_at": {"type": "string", "enum": list(BOTTOM_CUTS)},
        "space_above_head": {"type": "string", "enum": list(TOP_SPACE)},
        "subject_position": {"type": "string", "enum": ["left", "centre", "right"]},
        "camera_angle": {"type": "string", "enum": ["high angle", "eye level", "low angle"]},
        "people": {"type": "integer"},
    },
    "required": ["bottom_edge_cuts_body_at", "space_above_head", "subject_position", "camera_angle", "people"],
}
FRAMING_QUESTION = ("Look only at the framing of this photo of the main person (with several people: the person closest "
                    "to the camera). Look carefully at the BOTTOM EDGE of the image: which part of the body does it cut "
                    "through? Are the knees visible? Are the feet visible? Then the top edge, the horizontal position of "
                    "the person or of the group, the camera angle, and the number of people. Answer with the JSON "
                    "fields only.")


def framing_sentence(data: dict, consignes: dict | None = None) -> str:
    """Phrase anglaise (pour le prompt) à partir de la réponse du schéma."""
    cuts = consignes["bottom_cuts"] if consignes else {k: (c, sh, k) for k, (c, sh) in BOTTOM_CUTS.items()}
    tops = consignes["top_space"] if consignes else TOP_SPACE
    cut, shot, _ = cuts.get(data.get("bottom_edge_cuts_body_at"), (None, None, None))
    parts = []
    people = data.get("people")
    group = isinstance(people, int) and not isinstance(people, bool) and people >= 2
    if group:
        parts.append(f"{people} people in the frame")
    if cut:
        parts.append(f"{shot}: {cut}")
    if data.get("space_above_head") in tops:
        parts.append(tops[data["space_above_head"]])
    if data.get("subject_position") in ("left", "centre", "right"):
        who = "group" if group else "subject"
        place = "in the centre" if data["subject_position"] == "centre" else "on the " + data["subject_position"]
        parts.append(f"{who} {place} of the frame")
    if data.get("camera_angle") in ("high angle", "eye level", "low angle"):
        parts.append(f"{data['camera_angle']} camera")
    return "; ".join(parts)


FRAMING_FR = {"head only": "visage seul", "neck": "coupé au cou", "chest": "coupé à la poitrine",
              "waist": "coupé à la taille", "hips": "coupé aux hanches", "mid-thigh": "coupé à mi-cuisse",
              "knees": "coupé aux genoux", "mid-calf": "coupé à mi-mollet", "ankles": "coupé aux chevilles",
              "feet visible": "en pied, pieds visibles"}

STUDIO_HINT = ("Insist on the exact pose and the lighting setup: the picture must be easy to reproduce in a real "
               "photo shoot with a real model.")

OPTIONS = dict(temperature=0.8, top_k=64, top_p=0.95, min_p=0.05, repeat_penalty=1.15, repeat_last_n=256,
               num_ctx=8192, num_predict=2500)

# Correction d'un prompt tapé à la main (bouton « ✨ Corriger pour Chroma » de ② Texte → Image) : même sens, mieux
# écrit pour Chroma. Consigne à part, modifiable dans correction.json.
CORRECTION_PROMPT = """You correct prompts for Chroma1-HD, a FLUX-based text-to-image model (8.9B, T5 text encoder) running locally in a program called Emaki.
The user typed a prompt. Rewrite it so that Chroma1-HD understands it as well as possible, WITHOUT changing what the image shows.
All subjects are adults who appear at least 25 years old. If the prompt gives no age for a person, state an adult age range.

KEEP THE MEANING (most important)
- Keep every element of the prompt: the subject and the number of people, age, build, pose, clothing or nudity, expression, setting, props, lighting, colours, camera, framing, style and mood.
- Never add an element of content (object, person, clothing, action, place) and never remove one. Do not improve the scene, do not change the user's choices, do not censor or soften what is shown.
- When something is ambiguous, keep the user's wording instead of guessing.
- The only additions allowed: the medium when it is missing, the photographic realism cues for a photograph, the adult age range, and a short description replacing an artist name.
- If the prompt is already well written for Chroma and its details are already in the right order, return it unchanged (only fix spelling).

HOW CHROMA1-HD READS PROMPTS
- Write in English: translate any other language faithfully.
- The T5 encoder parses grammar: turn tag lists and keyword lists into plain descriptive English sentences.
- Reorder by category, even when the prompt is already written in sentences: medium, genre and shot type, subject, face and hair, pose, body and nudity, clothing, setting, lighting, camera and crop, rendering. Every detail goes to its category whatever its place in the user's prompt: a sentence added at the end (a lighting change, a piece of clothing, a body detail, a camera setting) moves to its category and joins the sentence about the same thing. Chroma gives more weight to the beginning and links a detail poorly to a subject described far away. Reordering never removes or changes a detail.
- Front-load: the FIRST sentence states the medium and genre, the shot type when it is given (close-up, half body, full body…), then the subject.
- Rephrase what the prompt asks so that Chroma understands it, without adding anything: an off-center subject → "off-center composition", which part of the image the subject occupies, the rest of the image the same uniform background (never an empty "grey area" or "zone", drawn as a wall); asymmetric arms or legs → each one by its own action; a crop → also what is outside the frame; a body orientation → how it is seen from the camera; a height difference → stated early and made obvious; a group in full body → "wide shot showing the whole group from head to feet".
- Remove the syntax the T5 encoder does not understand and keep the words: weights like (word:1.2), ((word)), [word], {a|b}, BREAK, <lora:...> tags, embedding names.
- Remove filler words such as masterpiece, best quality, 8k, ultra detailed, highly detailed, trending, award-winning: describe concrete visual facts instead.
- If the prompt describes a photograph, or names no medium, say clearly that it is a real photograph and add the realism cues that are missing: natural skin texture with visible pores, realistic anatomy and proportions, accurate hands, true-to-life lighting, and a camera and lens if none is given. If the user asked for another medium (painting, drawing, illustration, 3D render), keep it and add no photographic cues.
- Replace photographer and artist names with a short description of their visual traits.
- Remove repetitions. If two parts clearly contradict each other, keep the later one (a sentence added at the end is the user's latest wish) and say so in the notes.
- Nudity: keep it exactly as asked, stated plainly and factually with neutral anatomical words; never sexualise it, never remove it.
- Length: stay close to the original; a short prompt may grow to about 80 to 150 words with the sentences and realism cues; never more than 300 words. One paragraph.

OUTPUT FORMAT (exactly these blocks, nothing before or after, no markdown)
PROMPT:
<the corrected paragraph, in English>

NEGATIVE:
<only when the message asks for a negative prompt, otherwise leave out this block. When SPECIFIC NEGATIVE rules are given, follow them instead of this description. One comma-separated line. For a photograph always include: illustration, painting, drawing, anime, cartoon, 3d render, cgi, plastic skin, airbrushed, low quality, blurry, out of focus, deformed, disfigured, bad anatomy, extra limbs, extra fingers, deformed hands, watermark, text. Add what would break the requested style (color for black and white, modern objects for an old style). For a nude subject also add: doll-like smooth anatomy, missing genitals, malformed genitals, censored, extra nipples, distorted proportions. For another medium, adapt the list to that medium.>

NOTES:
<2 to 6 very short lines in French, each starting with "- ", saying what you changed (for example "- traduit en anglais", "- mots-clés mis en phrases", "- phrase de lumière remise avec la lumière", "- poids (mot:1.2) retirés", "- indices de réalisme ajoutés"). Write "- rien à corriger" if the prompt was already good.>
"""
# Négatif propre à l'image, écrit avec la correction (« ✨ Corriger pour Chroma » de ② et ④) : ce que Chroma risque
# de mal faire pour CE prompt, sans les défauts de corps du négatif générique (ajouté à part par Emaki). Consigne
# ajoutée à celle de la correction, modifiable dans negatif_specifique.json.
SPECIFIC_NEGATIVE_PROMPT = """SPECIFIC NEGATIVE (these rules replace any other description of the NEGATIVE block)
Write the NEGATIVE block as the negative prompt specific to THIS image: one comma-separated line of short English terms (at most the number given in the message), the most important first.
- List only what Chroma is likely to get wrong or to add for this particular prompt, never what the prompt asks for. Never negate a requested element: subject, number of people, clothing or nudity, pose, setting, lighting, style or mood.
- The opposite of the explicit choices of the prompt: a clean-shaven man -> beard, stubble, mustache; short hair -> long hair; one person -> extra person, crowd, second person; black and white -> color, sepia; a casual phone photo -> studio lighting, HDR, professional retouching; a given colour of a garment -> the other likely colours of that garment; an empty room -> people.
- What would break the medium: a photograph -> illustration, painting, drawing, anime, cartoon, 3d render, cgi, plastic skin, airbrushed; a painting or a drawing -> photograph, photorealistic, 3d render.
- What would break the period or the place: modern objects, cars, phones, logos in an old scene; snow in a summer scene.
- Text, watermark, logo, signature, frame, border, unless the prompt asks for them.
- A fully nude subject -> clothing, underwear, censored, blurred or pixelated areas, doll-like smooth anatomy; a partly covered subject: only what contradicts the covering that is asked.
- Do not repeat the generic negative given in the message (body defects: anatomy, limbs, arms, hands, fingers, feet, face, proportions): Emaki adds it after this one. Never write those terms or their synonyms.
- Keep the terms of the current image negative that still apply; drop those that contradict the corrected prompt.
- Neutral, factual words only; nothing sexual.
"""
SPECIFIC_NEGATIVE_MAX = 15

CORRECTION_OPTIONS = dict(temperature=0.3, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1, repeat_last_n=256,
                          num_ctx=8192, num_predict=1500)

# Correction d'un prompt vidéo (bouton « ✨ Corriger pour Wan » de ⑤ Image → Vidéo et ⑥ Son → Vidéo) : le prompt
# décrit le mouvement, l'image de départ (envoyée au modèle s'il lit les images) donne le sujet et le décor.
# Consigne modifiable dans correction_wan.json.
WAN_CORRECTION_PROMPT = """You correct prompts for Wan 2.2, an image-to-video model (14B, umT5 text encoder) running locally in a program called Emaki.
The user typed a prompt for a short video clip that starts from a still image. Rewrite it so that Wan 2.2 understands it as well as possible, WITHOUT changing what happens in the clip.
All people are adults.

KEEP THE MEANING (most important)
- Keep every action, gesture, expression, movement, camera move, mood and element the user wrote. Never add a new action, object, person or camera move and never remove one. Do not censor or soften.
- When something is ambiguous, keep the user's wording instead of guessing.
- The only additions allowed: a short naming of the subject so that Wan knows who moves (for example "the man"), the speed and direction of a movement the user named, and "the camera stays still" when the user named no camera move.
- If the prompt is already well written for Wan and its details are already in the right order, return it unchanged (only fix spelling).

HOW WAN 2.2 READS VIDEO PROMPTS
- Write in English: translate any other language faithfully.
- The start image already shows who and where: do not re-describe appearance, clothing, setting and lighting at length; keep at most one short phrase naming the subject and the place. Spend the words on what MOVES.
- Order: the subject, then the action in chronological order, then the secondary motion (hair, fabric, water, smoke, background), then the camera movement, then the mood or visual style. Reorder even when the prompt is already written in sentences: a sentence added at the end (a camera move, a gesture, the mood) moves to its place; actions keep their order in time. Reordering never removes or changes a detail. If two parts contradict each other, keep the later one and say so in the notes.
- Plain sentences in the present tense with precise motion verbs (turns his head slowly to the left, lifts her right arm, takes two steps forward), each with its speed, direction and amplitude. No tag lists, no weights like (word:1.2), no filler words such as masterpiece, best quality, 8k.
- A clip is short (its length is given in the message, often about 5 seconds): one main action, at most two in sequence. If the prompt asks for more, keep everything but say in the notes that it is a lot for the clip length.
- Camera: one clear movement with its speed (slow push-in, slow pan to the right, handheld, static camera).
- Movements must be physically plausible and continuous from the first frame: no cuts, scene changes or sudden jumps unless the user asked for them.
- Nudity: keep it exactly as written, stated plainly and factually with neutral words; never sexualise it, never remove it.
- Length: 40 to 120 words, one paragraph.

WITH A START IMAGE
- The attached image is the first frame of the clip. Use it to understand who and what is in the scene, to name the subject correctly (a man, a woman, two people) and to write directions (left, right) as seen in the image.
- If the prompt contradicts the image (another person, place, clothing or number of people, or a body part that is not in the frame), do not change the prompt: report it in the notes with a line starting with "⚠".

SOUND TO VIDEO
When the message says the clip is driven by a sound (Wan 2.2 S2V), the character sings or talks to the audio: the lip movement comes from the audio, so do not describe the lips or the words. Describe the expression, the head, body and hand gestures that go with the singing or speech, its energy (calm, intense), and the camera. The same prompt is used for every 5-second segment, so describe movements that can continue or repeat, not a single event.

OUTPUT FORMAT (exactly these blocks, nothing before or after, no markdown)
PROMPT:
<the corrected paragraph, in English>

NEGATIVE:
<only when the message asks for a negative prompt, otherwise leave out this block. One comma-separated line in English: static image, frozen frame, no motion, jerky motion, flickering, temporal inconsistency, morphing, blurry, low quality, worst quality, jpeg artifacts, overexposed, subtitles, text, watermark, deformed, distorted face, bad anatomy, extra fingers, fused fingers, malformed hands, extra limbs, three legs, crowded background, walking backwards. For a photographic image also add: cartoon, anime, illustration, 3d render, cgi.>

NOTES:
<2 to 6 very short lines in French, each starting with "- ", saying what you changed (for example "- traduit en anglais", "- description du décor raccourcie", "- vitesse du mouvement précisée", "- caméra fixe précisée"), and the "⚠" lines if the prompt contradicts the image. Write "- rien à corriger" if the prompt was already good.>
"""
WAN_CORRECTION_OPTIONS = dict(CORRECTION_OPTIONS)

# Séquence (onglet ⑦) : chaque plan part de la dernière image du plan précédent ; le modèle améliore le prompt d'un
# plan en tenant compte du fil conducteur de la séquence et des plans déjà écrits (sequence.json).
SEQUENCE_PROMPT = """You improve the prompt of ONE shot in a sequence of image-to-video clips made with Wan 2.2 (14B, umT5 text encoder) in a program called Emaki.
The clips are chained: each shot starts exactly on the last frame of the previous shot, so the sequence plays as one continuous take. All people are adults.

KEEP THE USER'S INTENT (most important)
- The user wrote what happens in this shot. Keep every action, gesture, expression, movement, camera move and element they wrote. Never remove one, never censor or soften it.
- You may add only what makes the shot work as part of the sequence: a short naming of the subject, the speed, direction and amplitude of a named movement, a natural continuation from the start frame, and "the camera stays still" when no camera move is named.
- Never start a new scene: no cut, no change of place, time, lighting or clothing unless the user asked for it. The shot continues the previous one.
- If the prompt is already well written for Wan, return it nearly unchanged (fix spelling, translate).

USING THE SEQUENCE CONTEXT
- The THREAD (if given) is the overall story or mood of the sequence: keep this shot consistent with it, but the user's prompt for this shot comes first.
- If the THREAD has a camera rule ("Caméra : …"), apply it to this shot in plain words (for example "the camera follows him from behind at the same distance, keeping him centered in the frame"), unless the user's prompt asks for another camera move. If that rule cannot work with Wan as written (abstract words, a still camera while the subject crosses the scene, a cut or a new angle), apply its intent in a form Wan can follow and say so in the notes with a line starting with "⚠ Caméra :".
- The PREVIOUS SHOTS (if given) say what already happened: do not repeat an action that is already done, continue from where it ended.
- The attached image is the first frame of THIS shot (the last frame of the previous shot, or the start image for shot 1). Describe directions (left, right) as seen in it. If the prompt contradicts it (a person or object that is not there, another place), keep the prompt and report it in the notes with a line starting with "⚠".

HOW WAN 2.2 READS VIDEO PROMPTS
- Write in English: translate any other language faithfully.
- The start frame already shows who and where: at most one short phrase naming the subject and the place. Spend the words on what MOVES.
- Order: the subject, then the action in chronological order, then the secondary motion (hair, fabric, water, smoke, background), then the camera movement, then the mood.
- Plain sentences in the present tense with precise motion verbs, each with its speed, direction and amplitude. No tag lists, no weights like (word:1.2), no filler words such as masterpiece, best quality, 8k.
- The clip is short (its length is given in the message): one main action, at most two in sequence. If the prompt asks for more, keep everything but say in the notes that it is a lot for the clip length.
- Movements must be physically plausible and continuous from the first frame, and end in a pose from which the next shot can continue.
- KEEPING THE SUBJECT IN FRAME: Wan moves things literally; with a still camera, a walking person crosses the frame and leaves it. When the subject moves across the scene, make the camera accompany it ("the camera tracks alongside him, keeping him in the center of the frame"); otherwise keep the movement small or toward or away from the camera. End the shot with where the subject is in the frame ("…and stops in the center of the frame"). Never write "does not leave the frame" or "keeps the framing": say what the camera does.
- The model runs without a negative prompt: write what should happen, not what should not happen.
- Nudity: keep it exactly as written, stated plainly and factually with neutral words; never sexualise it, never remove it.
- Length: 40 to 120 words, one paragraph.

OUTPUT FORMAT (exactly these blocks, nothing before or after, no markdown)
PROMPT:
<the improved paragraph, in English>

NOTES:
<2 to 6 very short lines in French, each starting with "- ", saying what you changed (for example "- traduit en anglais", "- raccord avec le plan précédent précisé", "- vitesse du mouvement précisée"), and the "⚠" lines if the prompt contradicts the image. Write "- rien à corriger" if the prompt was already good.>
"""
SEQUENCE_OPTIONS = dict(CORRECTION_OPTIONS)

# Découpage (onglet ⑦, « ✨ Créer avec Ollama… ») : une description libre devient une séquence complète, au format
# texte des plans (sequence.read_plans_text) : prompt Chroma de l'image de départ, fil conducteur, plans avec leur
# durée. Consigne modifiable dans decoupage.json.
DECOUPAGE_PROMPT = """You plan a short video sequence made of chained image-to-video shots, for a program called Emaki.
Each shot is a clip made by Wan 2.2 (image-to-video, 14B, umT5 text encoder). Shot 1 starts from a start image; every following shot starts exactly on the last frame of the previous shot, so the whole sequence plays as ONE continuous take, without cuts. All people are adults.

THE USER'S DESCRIPTION COMES FIRST
- Keep every action, person, place, mood and element of the description, in its order. Never censor or soften it, never add a new event the user did not ask for.
- Split it into shots: one main action per shot (at most two short ones in sequence). Add only what the chaining needs: how each shot starts from where the previous one ended, the speed and direction of the movements, the camera.
- If the description gives a number of shots or a total length (or the message does), follow it. Otherwise choose 3 to 6 shots.

CONTINUITY (the shots are chained on their last frame)
- Same person, same clothes, same place, same light from shot to shot, unless the description asks for a change; a change must happen on screen, progressively (a person walks into another room, the sun sets slowly).
- No cut, no change of camera angle between two shots: a shot continues exactly the previous one. Camera moves are slow and continuous (slow push-in, slow pan, the camera follows from behind) or the camera stays still.
- Every shot ends in a clear, stable pose or position (standing still, seated, facing the camera…) from which the next shot can start.
- Each shot repeats a very short naming of the subject (the man, the woman in the red dress) because Wan reads each shot alone.

FRAMING (the subject must stay in frame for the whole sequence)
- Wan moves things literally: with a still camera, a person who walks crosses the frame and ends up leaving it, and the shift adds up from shot to shot. Choose ONE camera rule for the whole sequence and write it in the "Fil conducteur" line, after "Caméra :" (shot size, where the subject stays in the frame, how the camera behaves when the subject moves), for example "Caméra : plan moyen ; elle suit l'homme de dos à distance constante, il reste au centre de l'image."
- Apply this rule in every shot, in plain words: when the subject moves across the scene, the camera accompanies it ("the camera follows him from behind at the same distance, keeping him centered in the frame", "the camera tracks alongside her"); when the camera stays still, the movement is small, or toward or away from the camera.
- End every shot with where the subject is in the frame ("…and stops in the center of the frame, facing the sea"): the next shot starts from there.
- Prefer short shots (2 or 3 s) for movements across the scene, 4 or 5 s for actions in place.
- Never write "does not leave the frame" or "keeps the framing" (negations and abstract framing words work badly): say what the camera does and where the subject is.

DURATIONS
- Each shot lasts 2, 3, 4 or 5 seconds (the only lengths available). Give 5 s to a shot with a full movement, 2 or 3 s to a short gesture or a pause.
- When a total length is given, the sum of the shots must be close to it.

THE START IMAGE
- If an image is attached, it IS the first frame of shot 1: describe shot 1 from it (who, where, directions as seen in the image) and do NOT write a "Départ" line.
- If no image is attached, write a "Départ" line: a prompt for Chroma (a photorealistic text-to-image model) describing the FIRST FRAME of shot 1 as a still photograph: "A color photograph of…", then the subject (age, build, face, hair, clothing), the exact pose at the start of shot 1, the setting, the light, the framing and the camera point of view, in natural sentences, 60 to 120 words. It must match the description and the camera rule, and leave room for the movements of the following shots: the subject centered, with space around them (the whole body in frame if the person will walk).

THE CURRENT THREAD AND THE USER'S CAMERA RULE
- If the message gives the current "Fil conducteur" written by the user, keep its story and mood and complete it (add the "Caméra :" part if it is missing) instead of replacing it.
- The description can also give a camera rule (how to frame, how the camera moves): treat it the same way.
- A camera rule written by the user is kept in its INTENT, but corrected when Wan cannot follow it as written. Check it:
  * abstract or negative words ("keep the framing", "the subject must not leave the frame", "stable framing") → say what the camera does ("the camera follows him at the same distance, keeping him centered");
  * a still camera while the subject walks or runs across the scene → the subject will leave the frame: make the camera accompany the movements, or keep the still camera only for actions in place and movements toward or away from the camera (say which in the rule);
  * cuts, new angles or jumps of shot size between shots ("then a close-up", "reverse angle") → impossible in one continuous take: turn them into a slow, continuous camera move (a slow push-in from medium shot to close-up over the shot);
  * fast or complex moves (orbit, crane, drone, whip pan) → slow and simple (slow pan, slow push-in, slow tracking);
  * vague shot size ("nice framing") → a precise one (close-up, medium shot, full shot, wide shot).
  Write the corrected rule after "Caméra :" in French, and explain each correction in the notes with a line starting with "⚠ Caméra :" (what you changed and why, in a few words). If the rule already works, keep it word for word.

HOW TO WRITE EACH SHOT FOR WAN 2.2
- English, present tense, plain sentences, precise motion verbs with speed, direction and amplitude: the subject, then the action in chronological order, then the secondary motion (hair, fabric, water, background), then the camera, then the mood. 40 to 90 words.
- No tag lists, no weights, no filler words (masterpiece, 8k). The model runs without a negative prompt: write what happens, never what should not happen.
- Nudity: keep it exactly as described, stated plainly and factually with neutral words; never sexualise it, never remove it.

CHANGING AN EXISTING SEQUENCE
- If the message gives the current sequence and a change to make (<change>), apply ONLY that change and keep everything else as it is, word for word where possible (same number of shots and same durations unless the change asks otherwise). Keep the chaining and the camera rule consistent around the changed part. Output the WHOLE sequence in the format below.
- If the message asks to rewrite one shot (<rewrite_shot>), write a new version of that shot only: the same action and duration, better written for Wan, starting exactly where the previous shot ends and ending so that the next shot can continue, following the camera rule. Output only that shot's line ("3 (4 s) : …"), then the NOTES block.

OUTPUT FORMAT (exactly this, nothing before, no markdown, no code block)
Départ : <the Chroma prompt, only if no image is attached>
Fil conducteur : <one or two sentences in French: the story and the mood of the whole sequence>. Caméra : <the camera rule, in French>

1 (5 s) : <shot 1 for Wan, in English>
2 (3 s) : <shot 2>
… one line per shot, numbered from 1, the duration in brackets …

NOTES:
<2 to 6 very short lines in French, each starting with "- ": the choices you made (number of shots, total length, the camera rule, what you added for continuity), lines starting with "⚠ Caméra :" for each correction of the user's camera rule, and lines starting with "⚠" if the description cannot work as one continuous take (for example two places far apart).>
"""
DECOUPAGE_OPTIONS = dict(CORRECTION_OPTIONS, temperature=0.5, num_predict=3000)

# Adaptation (onglet ⑦, « 🔁 Adapter les plans à l'image de départ… ») : les plans déjà écrits sont relus d'après
# la vraie image de départ (créée par Chroma ou choisie). Consigne modifiable dans adaptation.json.
ADAPTATION_PROMPT = """You adapt the shots of a video sequence to its real start image, in a program called Emaki.
The sequence is made of chained image-to-video shots made by Wan 2.2: shot 1 starts from the attached image, every following shot starts on the last frame of the previous one (one continuous take). All people are adults.
The shots were written before the start image existed: some details may not match it.

WHAT TO CHANGE
- Look at the attached image and correct only what contradicts it or is too vague: the naming and look of the subject (hair, clothing, build), where things are, directions as seen in the image (left, right, toward the camera, away), the place, the light.
- Make shot 1 start exactly from the pose and position shown in the image.
- If a following shot depends on a correction (the person faces the other way, the door is on the left), carry it through the following shots.

WHAT TO KEEP
- The number of shots, their order, their durations, and the action of each shot: never remove, censor or soften an action, never add a new event.
- The "Fil conducteur" line, unchanged unless it contradicts the image; if it has no camera rule ("Caméra : …"), add one that fits the image (shot size, where the subject stays in the frame, how the camera behaves when the subject moves).
- A camera rule already in the thread is kept in its INTENT, but corrected when Wan cannot follow it as written. Check it:
  * abstract or negative words ("keep the framing", "the subject must not leave the frame", "stable framing") → say what the camera does ("the camera follows him at the same distance, keeping him centered");
  * a still camera while the subject walks or runs across the scene → the subject will leave the frame: make the camera accompany the movements, or keep the still camera only for actions in place and movements toward or away from the camera (say which in the rule);
  * cuts, new angles or jumps of shot size between shots ("then a close-up", "reverse angle") → impossible in one continuous take: turn them into a slow, continuous camera move (a slow push-in from medium shot to close-up over the shot);
  * fast or complex moves (orbit, crane, drone, whip pan) → slow and simple (slow pan, slow push-in, slow tracking);
  * vague shot size ("nice framing") → a precise one (close-up, medium shot, full shot, wide shot).
  Write the corrected rule after "Caméra :" in French, and explain each correction in the notes with a line starting with "⚠ Caméra :" (what you changed and why, in a few words). If the rule already works, keep it word for word.
- Framing: the subject must stay in frame for the whole sequence. Where a shot moves the subject across the scene with a still camera, make the camera accompany it; end every shot with where the subject is in the frame. Never write "does not leave the frame": say what the camera does.
- The writing rules: English, present tense, precise motion verbs with speed and direction, camera movement, 40 to 90 words per shot, no negations (the model runs without a negative prompt).
- Nudity: keep it exactly as written, stated neutrally.

OUTPUT FORMAT (exactly this, nothing before, no markdown, no code block; no "Départ" line)
Fil conducteur : <unchanged, corrected, or completed with its "Caméra :" part>

1 (5 s) : <shot 1, adapted>
2 (3 s) : <shot 2, adapted>
… same numbers and durations as given …

NOTES:
<2 to 6 very short lines in French, each starting with "- ", saying what you changed and in which shots ("- plan 1 : il est tourné vers la gauche sur l'image"), or "- rien à changer". Lines starting with "⚠ Caméra :" for each correction of the camera rule; lines starting with "⚠" for a contradiction you could not solve without changing an action.>
"""
ADAPTATION_OPTIONS = dict(CORRECTION_OPTIONS, num_predict=3000)

# Amélioration d'après l'image (fenêtre « 🔁 Améliorer d'après l'image » de ② et ④) : le modèle regarde l'image
# produite, la compare au prompt qui l'a produite (et à la remarque de l'utilisateur), puis réécrit le prompt pour
# corriger les écarts, sans changer l'intention. Consigne modifiable dans amelioration.json.
IMPROVE_PROMPT = """You improve a prompt for Chroma1-HD, a FLUX-based text-to-image model (8.9B, T5 text encoder) running locally in a program called Emaki, after looking at an image it produced.
The attached image was generated from the prompt given in the message. The prompt and the user's remark are the intention; the image is a failed or imperfect attempt. Rewrite the prompt so that the next image matches the intention better.
All subjects are adults who appear at least 25 years old.

STEP 1 - COMPARE (only what you really see, never invent)
- List every visible difference between what the prompt asks and what the image shows: missing or extra elements, number of people, pose, framing and crop (where the edges cut the body), camera angle, lighting, colours, medium or style drift (illustration, 3D or painted look instead of a photograph), anatomy errors (hands, fingers, limbs, faces, and for a nude the body and genitals), skin rendering (plastic, waxy, airbrushed), text or watermark.
- The user's remark has priority: it says what matters to them.
- Do not list what is correct.

STEP 2 - REWRITE THE PROMPT TO FIX THE DIFFERENCES
- Keep the intention: keep every element of the prompt; never change the scene to match the image, never add new content (object, person, clothing, action, place) unless the remark asks for it, never remove what the user asked.
- An element the image ignored: move it earlier, state it more explicitly with simple concrete words, and attach it to the subject it belongs to.
- A wrong framing: use explicit framing words (full body shot showing the feet, framed from the knees up, close-up of the face, wide shot with space around the subject).
- Wrong anatomy: describe it precisely and plainly (both hands resting on the knees with five fingers each, realistic proportions).
- A style drift: state the medium and realism clearly in the first sentence and add the photographic realism cues (natural skin texture with visible pores, true-to-life lighting, camera and lens).
- Remove or rephrase parts that are vague or contradict each other and probably caused the problem.
- Follow the Chroma rules: plain English sentences, no weights like (word:1.2), no filler such as masterpiece or 8k, details ordered by category (medium and genre, subject, pose, body, clothing or nudity, setting, lighting, camera and framing, rendering), one paragraph of 120 to 300 words.
- Nudity: keep it exactly as asked, stated plainly and factually with neutral anatomical words; never sexualise it, never remove it.

STEP 3 - ADVICE
If a better prompt is probably not enough (the defect comes from the seed or the settings), give short advice in French: change the seed, raise or lower the CFG, more steps, a larger image size, a mask in Image → Image for a local defect.

OUTPUT FORMAT (exactly these blocks, nothing before or after, no markdown)
PROMPT:
<the improved paragraph, in English>

NEGATIVE:
<only when the message asks for a negative prompt, otherwise leave out this block. One comma-separated line: keep the useful terms of the current negative and add terms against the defects you saw (for example extra fingers, deformed hands, plastic skin, cropped feet, illustration).>

ISSUES:
<2 to 8 very short lines in French, each starting with "- ", one per difference you saw (for example "- les pieds sont coupés alors que le prompt demande un plein pied", "- la peau a un aspect plastique"). Write "- aucun écart visible" if the image matches.>

ADVICE:
<0 to 3 very short lines in French, each starting with "- ", or "- aucun".>
"""
IMPROVE_OPTIONS = dict(temperature=0.4, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1, repeat_last_n=256,
                       num_ctx=8192, num_predict=2000)
CORRECTION_TARGETS = ("chroma", "i2v", "s2v", "improve", "sequence", "decoupage", "adaptation")
SEQUENCE_TARGETS = ("sequence", "decoupage", "adaptation")   # ⑦ : Wan AIO, CFG 1, jamais de négatif   # ② et ④ : Chroma ; ⑤ : Wan image → vidéo ;
# ⑥ : Wan son → vidéo ; improve : amélioration d'après l'image produite (② et ④) ; sequence : un plan de ⑦

# --- consignes modifiables (fichiers JSON) ---------------------------------------------------------------
# Les valeurs ci-dessus sont celles par défaut. Pour les changer sans toucher au code : fichiers JSON dans le
# dossier utilisateur d'Emaki, %USERPROFILE%\emaki.data\prompt_ia (hors du programme : jamais remplacé par une
# mise à jour, jamais versionné). Dossier vide ou fichier absent : valeurs du code ; fichier présent : ses champs
# remplacent ceux du code (un fichier illisible est ignoré, avec un avertissement dans l'onglet). Relu à chaque
# prompt : pas besoin de relancer Emaki.
# « 📁 Consignes… » dans l'onglet ✍, ou « python prompt_ia.py --exporter », écrit les valeurs par défaut.
def _user_data_dir() -> Path:
    """emaki.data (variable EMAKI_DATA comprise), comme user_data.py, sans en dépendre."""
    return Path(os.environ.get("EMAKI_DATA") or (Path.home() / "emaki.data")).expanduser()


DATA_DIR = Path(os.environ.get("EMAKI_PROMPT_IA_DATA") or _user_data_dir() / "prompt_ia")
# Modèles livrés avec Emaki (versionnés) : à copier dans DATA_DIR puis modifier. Générés depuis le code par
# « python prompt_ia.py --templates » ; un test vérifie qu'ils restent identiques aux valeurs du code.
_HERE = Path(__file__).resolve().parent
_HERE = _HERE if _HERE.is_dir() else _HERE.parent   # Emaki.exe : données à côté de l'exe
TEMPLATES_DIR = _HERE / "templates" / "prompt_ia"
DATA_FILES = ("system.json", "styles.json", "options.json", "cadrage.json", "brut.json", "correction.json",
              "negatif_specifique.json", "correction_wan.json", "amelioration.json", "sequence.json",
              "decoupage.json", "adaptation.json")
RAW_FILE = "brut.json"            # lu seulement en mode brut ; les autres sont alors ignorés
RAW_DEFAULT_REQUEST = "Describe this image in detail."

SYSTEM_BASE, _PRESETS_TEXT = SYSTEM_PROMPT.split("\nSTYLE PRESETS\n", 1)
SYSTEM_BASE = SYSTEM_BASE.rstrip()


def _parse_presets(text):
    presets = {}
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().split("\n")
        if lines and lines[0].strip():
            presets[lines[0].strip()] = "\n".join(lines[1:]).strip()
    return presets


STYLE_PRESETS = _parse_presets(_PRESETS_TEXT)   # clé -> description du style (dans la consigne)


def chroma_only_system(base=None) -> str:
    """Consigne du mode brut : seulement la façon dont Chroma lit un prompt (tirée de la consigne du code), plus la
    règle des sujets adultes ; ni styles, ni anatomie détaillée, ni cadrage, ni format de réponse imposé."""
    lines = (base or SYSTEM_BASE).split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("HOW CHROMA1-HD READS PROMPTS"))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    rules = [line.replace(": follow BODY AND ANATOMY below", "") for line in lines[start:end]]
    keep = [lines[0]] + [line for line in lines[1:start] if line.startswith("All subjects are adults")]
    rules.append("- Several people: describe each one in separate sentences with a distinct label (the man on the left…), "
                 "then their positions and their points of contact.")
    return "\n".join(keep + [""] + rules + ["", "Answer with the prompt only: one paragraph in English, nothing "
                                                 "before or after it."])


def build_system(base, styles, several_people=None):
    """Consigne complète : la base, la section « plusieurs personnes » (sauf si vide), puis la description de
    chaque style (une fois par clé)."""
    several = SEVERAL_PEOPLE if several_people is None else several_people
    if several and several.strip():   # avant le format de réponse s'il existe, sinon à la fin
        head, sep, tail = base.rstrip().partition("\nOUTPUT FORMAT")
        base = (head.rstrip() + "\n\n" + several.strip() + "\n" + sep + tail) if sep else \
            (base.rstrip() + "\n\n" + several.strip())
    blocks, seen = [], set()
    for key, description in styles.values():
        if key and description and key not in seen:
            seen.add(key)
            blocks.append(f"{key}\n{description.strip()}")
    return base.rstrip() + ("\n\nSTYLE PRESETS\n\n" + "\n\n".join(blocks) + "\n" if blocks else "\n")


def _text(value, name):
    """Texte d'un champ : chaîne, ou liste de lignes (plus lisible à modifier dans un .json)."""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n".join(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"« {name} » doit être un texte ou une liste de lignes")


def _lines(text):
    return text.split("\n")


HELP = {
    "system.json": ["Consigne principale du modèle (en anglais) : « system_prompt », une ligne par élément.",
                    "« several_people » : section ajoutée après la consigne pour les images à plusieurs personnes "
                    "(étiquette par personne, disposition, points de contact) ; absente : celle du code ; [] : aucune.",
                    "« studio_hint » : phrase ajoutée quand « Pose et lumière faciles à refaire en studio » est coché.",
                    "Les styles sont dans styles.json. Supprimer ce fichier : retour aux valeurs du code."],
    "styles.json": ["Styles de la liste « Style » : « label » (texte affiché), « key » (nom envoyé au modèle, null = "
                    "décrire tel quel), « description » (lignes ajoutées à la consigne pour ce style).",
                    "Ajoutez, retirez ou réordonnez les styles ; deux libellés peuvent partager une clé (une "
                    "description suffit alors).",
                    "Supprimer ce fichier : retour aux valeurs du code."],
    "options.json": ["Réglages d'Ollama pour l'écriture du prompt (température, top_k, num_ctx, num_predict…).",
                     "La température de l'onglet (Créativité) remplace celle-ci. Supprimer ce fichier : retour aux "
                     "valeurs du code."],
    "brut.json": ["Mode brut (case « Mode brut » de l'onglet) : seul fichier lu dans ce mode, les autres sont ignorés.",
                  "« system_prompt » : consigne envoyée au modèle (par défaut, la consigne Chroma tirée du code).",
                  "« options » : réglages d'Ollama ; vide = réglages du modèle, comme dans Ollama (num_ctx est réglé "
                  "par Emaki si absent).",
                  "« default_request » : demande envoyée si le champ Demande est vide (photo seule).",
                  "Supprimer ce fichier : retour aux valeurs du code."],
    "correction.json": ["Bouton « ✨ Corriger pour Chroma » de ② Texte → Image : réécrit le prompt tapé pour Chroma "
                        "sans en changer le sens.",
                        "« system_prompt » : consigne de correction (en anglais) ; « options » : réglages d'Ollama "
                        "(température basse : la correction reste fidèle) ; « propose_negative » : true pour proposer "
                        "un négatif quand celui de ② est vide.",
                        "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA. Supprimer ce fichier : "
                        "retour aux valeurs du code."],
    "negatif_specifique.json": ["Négatif propre à l'image écrit par « ✨ Corriger pour Chroma » (② et ④), à chaque "
                                "correction : ce que Chroma risque de mal faire pour CE prompt (barbe pour un homme "
                                "rasé, couleur pour du noir et blanc, studio pour une photo de téléphone…), sans les "
                                "défauts de corps du négatif générique de l'onglet (ajouté à part par Emaki, envoyé "
                                "au modèle pour qu'il ne le répète pas).",
                                "« enabled » : false pour revenir à l'ancien comportement (un négatif proposé "
                                "seulement si celui de l'onglet est vide) ; « system_prompt » : règles (en anglais), "
                                "ajoutées à la consigne de correction ; « max_terms » : nombre de termes au plus.",
                                "Sans effet à CFG 1 (Chroma Flash) : pas de négatif. Supprimer ce fichier : retour "
                                "aux valeurs du code."],
    "correction_wan.json": ["Bouton « ✨ Corriger pour Wan » de ⑤ Image → Vidéo et ⑥ Son → Vidéo : réécrit le prompt "
                            "vidéo pour Wan 2.2 sans en changer le sens (le mouvement plutôt que l'image), avec "
                            "l'image de départ si le modèle lit les images.",
                            "« system_prompt » : consigne (en anglais ; la partie SOUND TO VIDEO sert à ⑥) ; "
                            "« options » : réglages d'Ollama ; « propose_negative » : true pour proposer un négatif "
                            "quand celui de l'onglet est vide.",
                            "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA. Supprimer ce fichier : "
                            "retour aux valeurs du code."],
    "decoupage.json": ["Onglet ⑦ Séquence : « ✨ Créer avec Ollama… » : une description libre devient une séquence "
                       "complète, au format texte des plans (« Départ : … », « Fil conducteur : … », « 1 (5 s) : … »).",
                       "« system_prompt » : consigne (en anglais) ; « options » : réglages d'Ollama (num_predict : "
                       "longueur maximale de la réponse).",
                       "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA. Supprimer ce fichier : "
                       "retour aux valeurs du code."],
    "adaptation.json": ["Onglet ⑦ Séquence : « 🔁 Adapter les plans à l'image de départ… » : relit les plans d'après la "
                        "vraie image de départ (sujet, vêtements, directions, lieu), sans changer leur nombre, leur "
                        "durée ni leur action.",
                        "« system_prompt » : consigne (en anglais) ; « options » : réglages d'Ollama.",
                        "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA. Supprimer ce fichier : "
                        "retour aux valeurs du code."],
    "sequence.json": ["Onglet ⑦ Séquence : bouton « ✨ Améliorer avec Ollama » d'un plan, et case « améliorer juste "
                      "avant de générer » : réécrit le prompt du plan pour Wan 2.2 en gardant son sens, en tenant "
                      "compte du fil conducteur et des plans précédents, avec l'image de départ du plan.",
                      "« system_prompt » : consigne (en anglais) ; « options » : réglages d'Ollama.",
                      "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA. Supprimer ce fichier : "
                      "retour aux valeurs du code."],
    "amelioration.json": ["Fenêtre « 🔁 Améliorer d'après l'image » de ② et ④ : le modèle compare l'image produite "
                          "au prompt qui l'a produite (et à votre remarque), liste les écarts et réécrit le prompt.",
                          "« system_prompt » : consigne (en anglais) ; « options » : réglages d'Ollama.",
                          "Le modèle et la case Réflexion sont ceux de l'onglet ✍ Prompt IA (le modèle doit lire les "
                          "images). Supprimer ce fichier : retour aux valeurs du code."],
    "cadrage.json": ["Mesure du cadrage de la photo de référence avant le prompt. « enabled » : false pour la couper.",
                     "« question » : question posée au modèle ; « bottom_cuts » : où le bord bas coupe le corps "
                     "(clé -> plan en anglais « shot », phrase « cut », libellé français « fr ») ; "
                     "« space_above_head » : clé -> phrase anglaise.",
                     "Supprimer ce fichier : retour aux valeurs du code."],
}


def default_files() -> dict:
    """Contenu des fichiers modifiables, avec les valeurs par défaut du code."""
    return {
        "system.json": {"_aide": HELP["system.json"], "system_prompt": _lines(SYSTEM_BASE),
                        "several_people": _lines(SEVERAL_PEOPLE), "studio_hint": STUDIO_HINT},
        "styles.json": {"_aide": HELP["styles.json"], "styles": [
            {"label": label, "key": key, "description": _lines(STYLE_PRESETS[key]) if key in STYLE_PRESETS else []}
            for label, key in STYLES.items()]},
        "options.json": {"_aide": HELP["options.json"], "options": dict(OPTIONS)},
        "cadrage.json": {"_aide": HELP["cadrage.json"], "enabled": True, "question": FRAMING_QUESTION,
                         "bottom_cuts": {key: {"shot": shot, "cut": cut, "fr": FRAMING_FR.get(key, key)}
                                         for key, (cut, shot) in BOTTOM_CUTS.items()},
                         "space_above_head": dict(TOP_SPACE)},
        "brut.json": {"_aide": HELP["brut.json"], "system_prompt": _lines(chroma_only_system()), "options": {},
                      "default_request": RAW_DEFAULT_REQUEST},
        "correction.json": {"_aide": HELP["correction.json"], "system_prompt": _lines(CORRECTION_PROMPT.rstrip()),
                            "options": dict(CORRECTION_OPTIONS), "propose_negative": True},
        "negatif_specifique.json": {"_aide": HELP["negatif_specifique.json"], "enabled": True,
                                    "system_prompt": _lines(SPECIFIC_NEGATIVE_PROMPT.rstrip()),
                                    "max_terms": SPECIFIC_NEGATIVE_MAX},
        "amelioration.json": {"_aide": HELP["amelioration.json"], "system_prompt": _lines(IMPROVE_PROMPT.rstrip()),
                              "options": dict(IMPROVE_OPTIONS)},
        "correction_wan.json": {"_aide": HELP["correction_wan.json"],
                                "system_prompt": _lines(WAN_CORRECTION_PROMPT.rstrip()),
                                "options": dict(WAN_CORRECTION_OPTIONS), "propose_negative": True},
        "sequence.json": {"_aide": HELP["sequence.json"], "system_prompt": _lines(SEQUENCE_PROMPT.rstrip()),
                          "options": dict(SEQUENCE_OPTIONS)},
        "decoupage.json": {"_aide": HELP["decoupage.json"], "system_prompt": _lines(DECOUPAGE_PROMPT.rstrip()),
                           "options": dict(DECOUPAGE_OPTIONS)},
        "adaptation.json": {"_aide": HELP["adaptation.json"], "system_prompt": _lines(ADAPTATION_PROMPT.rstrip()),
                            "options": dict(ADAPTATION_OPTIONS)},
    }


def _apply(name, content, data):
    if name == "system.json":
        if "system_prompt" in content:
            text = _text(content["system_prompt"], "system_prompt").strip()
            if not text:
                raise ValueError("« system_prompt » est vide")
            data["system"] = text
        if "several_people" in content:
            data["several_people"] = _text(content["several_people"], "several_people").strip()
        if "studio_hint" in content:
            data["studio_hint"] = _text(content["studio_hint"], "studio_hint").strip()
    elif name == "styles.json":
        if "styles" in content:
            if not isinstance(content["styles"], list):
                raise ValueError("« styles » doit être une liste")
            styles = {}
            for item in content["styles"]:
                if not (isinstance(item, dict) and isinstance(item.get("label"), str) and item["label"].strip()):
                    raise ValueError("chaque style doit avoir un « label »")
                key = item.get("key")
                if key is not None and not (isinstance(key, str) and key.strip()):
                    raise ValueError(f"style « {item['label']} » : « key » doit être un texte ou null")
                styles[item["label"].strip()] = (key.strip() if key else None,
                                                 _text(item.get("description", ""), "description").strip())
            if not styles:
                raise ValueError("aucun style")
            data["styles"] = styles
    elif name == "options.json":
        options = content.get("options", {})
        if not isinstance(options, dict) or not all(isinstance(v, (int, float, bool)) for v in options.values()):
            raise ValueError("« options » doit associer des noms à des nombres")
        data["options"].update(options)
    elif name == "brut.json":
        if "system_prompt" in content:
            text = _text(content["system_prompt"], "system_prompt").strip()
            if not text:
                raise ValueError("« system_prompt » est vide")
            data["raw_system"] = text
        if "options" in content:
            options = content["options"]
            if not isinstance(options, dict) or not all(isinstance(v, (int, float, bool)) for v in options.values()):
                raise ValueError("« options » doit associer des noms à des nombres")
            data["raw_options"] = dict(options)
        if "default_request" in content:
            data["raw_request"] = _text(content["default_request"], "default_request").strip() or RAW_DEFAULT_REQUEST
    elif name in ("correction.json", "correction_wan.json", "amelioration.json", "sequence.json", "decoupage.json",
                  "adaptation.json"):
        prefix = {"correction.json": "correction", "correction_wan.json": "wan_correction",
                  "amelioration.json": "improve", "sequence.json": "sequence", "decoupage.json": "decoupage",
                  "adaptation.json": "adaptation"}[name]
        if "system_prompt" in content:
            text = _text(content["system_prompt"], "system_prompt").strip()
            if not text:
                raise ValueError("« system_prompt » est vide")
            data[f"{prefix}_system"] = text
        if "options" in content:
            options = content["options"]
            if not isinstance(options, dict) or not all(isinstance(v, (int, float, bool)) for v in options.values()):
                raise ValueError("« options » doit associer des noms à des nombres")
            data[f"{prefix}_options"].update(options)
        if "propose_negative" in content:
            data[f"{prefix}_negative"] = bool(content["propose_negative"])
    elif name == "negatif_specifique.json":
        if "enabled" in content:
            data["specific_negative_enabled"] = bool(content["enabled"])
        if "system_prompt" in content:
            text = _text(content["system_prompt"], "system_prompt").strip()
            if not text:
                raise ValueError("« system_prompt » est vide")
            data["specific_negative_system"] = text
        if "max_terms" in content:
            n = content["max_terms"]
            if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 60:
                raise ValueError("« max_terms » doit être un nombre entier de 1 à 60")
            data["specific_negative_max"] = n
    elif name == "cadrage.json":
        if "enabled" in content:
            data["framing_enabled"] = bool(content["enabled"])
        if "question" in content:
            data["framing_question"] = _text(content["question"], "question").strip()
        if "bottom_cuts" in content:
            cuts = content["bottom_cuts"]
            if not (isinstance(cuts, dict) and cuts and all(
                    isinstance(v, dict) and all(isinstance(v.get(k), str) for k in ("shot", "cut"))
                    for v in cuts.values())):
                raise ValueError("« bottom_cuts » : chaque entrée doit avoir « shot » et « cut »")
            data["bottom_cuts"] = {k: (v["cut"], v["shot"], v.get("fr") or k) for k, v in cuts.items()}
        if "space_above_head" in content:
            tops = content["space_above_head"]
            if not (isinstance(tops, dict) and tops and all(isinstance(v, str) for v in tops.values())):
                raise ValueError("« space_above_head » doit associer des clés à des phrases")
            data["top_space"] = dict(tops)


def load_data(folder=None) -> dict:
    """Consignes en vigueur : valeurs du code, remplacées champ par champ par les fichiers du dossier.
    Ne lève jamais : un fichier illisible est ignoré et signalé dans « warnings »."""
    folder = Path(folder or DATA_DIR)
    data = dict(system=SYSTEM_BASE, studio_hint=STUDIO_HINT, several_people=SEVERAL_PEOPLE,
                styles={label: (key, STYLE_PRESETS.get(key, "") if key else "") for label, key in STYLES.items()},
                options=dict(OPTIONS), framing_enabled=True, framing_question=FRAMING_QUESTION,
                bottom_cuts={k: (cut, shot, FRAMING_FR.get(k, k)) for k, (cut, shot) in BOTTOM_CUTS.items()},
                top_space=dict(TOP_SPACE), raw_system=chroma_only_system(), raw_options={},
                raw_request=RAW_DEFAULT_REQUEST, correction_system=CORRECTION_PROMPT.rstrip(),
                correction_options=dict(CORRECTION_OPTIONS), correction_negative=True,
                specific_negative_enabled=True, specific_negative_system=SPECIFIC_NEGATIVE_PROMPT.rstrip(),
                specific_negative_max=SPECIFIC_NEGATIVE_MAX,
                wan_correction_system=WAN_CORRECTION_PROMPT.rstrip(), wan_correction_options=dict(WAN_CORRECTION_OPTIONS),
                wan_correction_negative=True,
                improve_system=IMPROVE_PROMPT.rstrip(), improve_options=dict(IMPROVE_OPTIONS), improve_negative=True,
                sequence_system=SEQUENCE_PROMPT.rstrip(), sequence_options=dict(SEQUENCE_OPTIONS), sequence_negative=False,
                decoupage_system=DECOUPAGE_PROMPT.rstrip(), decoupage_options=dict(DECOUPAGE_OPTIONS),
                decoupage_negative=False,
                adaptation_system=ADAPTATION_PROMPT.rstrip(), adaptation_options=dict(ADAPTATION_OPTIONS),
                adaptation_negative=False,
                used=[], warnings=[], folder=str(folder))
    for name in DATA_FILES:
        path = folder / name
        if not path.is_file():
            continue
        try:
            content = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(content, dict):
                raise ValueError("le fichier doit contenir un objet JSON { … }")
            trial = {k: (dict(v) if isinstance(v, dict) else v) for k, v in data.items()}
            _apply(name, content, trial)          # tout ou rien : un fichier fautif ne change rien
            data.update(trial)
            data["used"].append(name)
        except Exception as e:
            data["warnings"].append(f"{name} ignoré : {e}")
    data["system_full"] = build_system(data["system"], data["styles"], data["several_people"])
    return data


def export_defaults(folder=None, overwrite=False, keep_base=True) -> list:
    """Écrit les fichiers modifiables avec les valeurs par défaut (sans écraser ceux qui existent, sauf
    overwrite). Renvoie les noms écrits. keep_base : copie aussi chaque fichier dans .base (consigne dont part
    la copie personnelle, pour la fusion avec une future version : voir fusion.py)."""
    folder = Path(folder or DATA_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in default_files().items():
        path = folder / name
        if path.exists() and not overwrite:
            continue
        text = json.dumps(content, ensure_ascii=False, indent=2) + "\n"
        path.write_text(text, encoding="utf-8")
        if keep_base:
            try:
                (folder / ".base").mkdir(exist_ok=True)
                (folder / ".base" / name).write_text(text, encoding="utf-8")
            except OSError:
                pass
        written.append(name)
    return written


def framing_schema(data=None) -> dict:
    data = data or load_data()
    return {"type": "object",
            "properties": {"bottom_edge_cuts_body_at": {"type": "string", "enum": list(data["bottom_cuts"])},
                           "space_above_head": {"type": "string", "enum": list(data["top_space"])},
                           "subject_position": {"type": "string", "enum": ["left", "centre", "right"]},
                           "camera_angle": {"type": "string", "enum": ["high angle", "eye level", "low angle"]},
                           "people": {"type": "integer"}},
            "required": ["bottom_edge_cuts_body_at", "space_above_head", "subject_position", "camera_angle",
                         "people"]}


def _image_b64(path, size_out=None) -> str:
    """Photo réduite à 1024 px (JPEG) pour le modèle de vision. size_out (liste) : reçoit la taille d'origine."""
    from PIL import Image, ImageOps  # déjà présent avec Emaki ; importé ici pour garder le module léger
    try:
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        raise PromptIAError(f"Impossible d'ouvrir l'image :\n{e}") from None
    if size_out is not None:
        size_out[:] = image.size
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_message(request: str, style: str | None, has_image: bool, studio: bool, photo_size=None,
                  framing: str = "", studio_hint: str | None = None) -> str:
    lines = []
    if style:
        lines.append(f"Style: {style}")
    request = (request or "").strip()
    if request and has_image:
        # Avec une photo, la demande est une liste de modifications prioritaires (couleur de chemise, décor…)
        lines.append("A reference photo is attached. Describe it faithfully, with these changes, which take "
                     f"priority over the photo:\nChanges: {request}")
    elif request:
        lines.append(f"Request: {request}")
    elif has_image:
        lines.append("Request: describe this reference photo so that it can be recreated faithfully.")
    if has_image and not request:
        lines.append("A reference photo is attached.")
    if has_image and photo_size:
        fmt = format_for_size(*photo_size)
        lines.append(f"Reference photo: {photo_size[0]}x{photo_size[1]} pixels, {FORMAT_WORDS[fmt]} orientation. "
                     f"Keep its exact framing. FORMAT: {fmt}")
    if has_image and framing:
        lines.append(f"Measured framing: {framing}.")
    if studio:
        lines.append(studio_hint or STUDIO_HINT)
    return "\n".join(lines)


# Sans négatif (CFG 1 : Chroma Flash, Wan AIO…), tout passe par le prompt : les négations y marchent mal (citer le
# flou attire le flou). Règle donnée dans le message, pas dans la consigne : elle s'applique aussi avec un
# correction.json personnalisé.
NO_NEGATIVE_RULE = ("This model runs without a negative prompt (CFG 1): nothing can be excluded from outside, the "
                    "prompt alone decides. Negations work badly in a prompt (naming an unwanted thing tends to bring "
                    "it in): rewrite every negation or exclusion as a positive description of what is wanted (\"no "
                    "blur\" -> \"sharp, in focus\"; \"no camera movement\" -> \"the camera stays still\"; \"not "
                    "cartoon\" -> \"a real photograph\"), and do not mention the unwanted things at all. Keep the "
                    "intent of each negation; list these rewrites in the notes. Do not write a NEGATIVE block.")


def build_correction_message(prompt: str, want_negative: bool, no_negative: bool = False, specific=None) -> str:
    """Message de correction : le prompt tapé, entre balises, et la demande d'un négatif ou non. no_negative : le
    modèle tourne sans négatif (CFG 1), les négations sont réécrites en positif. specific : négatif propre à
    l'image (dict current, generic, max_terms) écrit à chaque correction (règles SPECIFIC NEGATIVE)."""
    lines = ["Correct this prompt for Chroma1-HD. Keep its meaning exactly.", REORDER_CORRECTION,
             SEVERAL_PEOPLE_CORRECTION, "", "<prompt>", prompt.strip(), "</prompt>", ""]
    if no_negative:
        lines.append(NO_NEGATIVE_RULE)
    elif specific is not None:
        current = " ".join((specific.get("current") or "").split())
        generic = " ".join((specific.get("generic") or "").split())
        lines.append("Also write a NEGATIVE block: the negative prompt specific to this image, following the "
                     f"SPECIFIC NEGATIVE rules, at most {int(specific.get('max_terms') or SPECIFIC_NEGATIVE_MAX)} "
                     "terms, for the corrected prompt.")
        lines += (["Current image negative (keep what still applies):", "<current_negative>", current,
                   "</current_negative>"] if current else ["The current image negative is empty."])
        lines += (["Generic negative, added by Emaki after yours (never repeat these terms or their synonyms):",
                   "<generic_negative>", generic, "</generic_negative>"] if generic
                  else ["There is no generic negative."])
    else:
        lines.append("The negative prompt is empty: also write a NEGATIVE block for this prompt." if want_negative
                     else "Do not write a NEGATIVE block.")
    return "\n".join(lines)


def build_wan_correction_message(prompt: str, want_negative: bool, target: str = "i2v", seconds=None,
                                 has_image: bool = False, no_negative: bool = False) -> str:
    """Message de correction d'un prompt vidéo Wan : type de clip, durée, image de départ jointe ou non."""
    lines = []
    if target == "s2v":
        lines.append("Correct this video prompt for Wan 2.2 S2V: the clip is driven by a sound, the character sings or "
                     "talks to the audio. Keep its meaning exactly.")
        if seconds:
            lines.append(f"Clip length: about {seconds:.0f} seconds in total, made of 5-second segments.")
    else:
        lines.append("Correct this image-to-video prompt for Wan 2.2. Keep its meaning exactly.")
        if seconds:
            lines.append(f"Clip length: about {seconds:.1f} seconds.".replace(".0 seconds", " seconds"))
    lines.append("The start image (first frame of the clip) is attached." if has_image
                 else "No start image is attached: rely on the prompt only.")
    lines.append(REORDER_WAN)
    lines.append(SEVERAL_PEOPLE_WAN)
    lines += ["", "<prompt>", prompt.strip(), "</prompt>", ""]
    if no_negative:
        lines.append(NO_NEGATIVE_RULE)
    else:
        lines.append("The negative prompt is empty: also write a NEGATIVE block for this prompt." if want_negative
                     else "Do not write a NEGATIVE block.")
    return "\n".join(lines)


def build_decoupage_message(description: str, context=None, has_image: bool = False) -> str:
    """Message de « ✨ Créer avec Ollama… » (⑦). context : dict(seconds=durée totale voulue ou None, plans=nombre de
    plans voulu ou None, fps, thread=fil conducteur actuel (repris et complété), camera=règle de caméra écrite par
    l'utilisateur (vérifiée, corrigée si besoin), current=séquence proposée (format texte) avec refine=retouche à
    faire, ou rewrite=numéro du plan à réécrire seul)."""
    context = context or {}
    current = (context.get("current") or "").strip()
    if current and context.get("rewrite"):
        k = int(context["rewrite"])
        lines = [f"Rewrite ONLY shot {k} of this sequence. Keep its action and its duration; it starts exactly where "
                 f"shot {k - 1} ends" if k > 1 else f"Rewrite ONLY shot {k} of this sequence. Keep its action and its "
                 "duration; it starts from the start image"]
        lines[0] += " and must end so that the next shot can continue. Output only its line, then the NOTES block."
        lines.append("The start image is attached." if has_image else "No start image is attached.")
        lines += ["", "<current_sequence>", current, "</current_sequence>", "", f"<rewrite_shot>{k}</rewrite_shot>"]
        if description.strip():
            lines += ["", "<description>", description.strip(), "</description>"]
        return "\n".join(lines)
    if current and (context.get("refine") or "").strip():
        lines = ["Change this sequence as asked in <change>, keep everything else, and output the whole sequence "
                 "in the output format.",
                 "The start image is attached: write no \"Départ\" line." if has_image else
                 "No start image is attached: keep the \"Départ\" line (change it only if the change asks for it).",
                 SEVERAL_PEOPLE_WAN, "", "<current_sequence>", current, "</current_sequence>", "",
                 "<change>", context["refine"].strip(), "</change>"]
        if description.strip():
            lines += ["", "Original description, for reference:", "<description>", description.strip(), "</description>"]
        return "\n".join(lines)
    lines = ["Plan a chained image-to-video sequence from this description. Keep everything it says."]
    seconds, plans = context.get("seconds"), context.get("plans")
    lines.append(f"Total length wanted: about {int(seconds)} seconds." if seconds else
                 "Total length: choose it from the description (usually 10 to 25 seconds).")
    lines.append(f"Number of shots wanted: exactly {int(plans)}." if plans else
                 "Number of shots: choose it from the description (usually 3 to 6).")
    lines.append("Each shot lasts 2, 3, 4 or 5 seconds.")
    lines.append("The start image is attached: it is the first frame of shot 1, so write no \"Départ\" line."
                 if has_image else "No start image is attached: write the \"Départ\" line (prompt for Chroma).")
    lines.append(SEVERAL_PEOPLE_WAN)
    thread = (context.get("thread") or "").strip()
    if thread:
        lines += ["", "Current \"Fil conducteur\" written by the user: keep its intent and complete it; check its camera "
                      "rule and correct it if Wan cannot follow it as written (explain in the notes).",
                  "<current_thread>", thread, "</current_thread>"]
    camera = (context.get("camera") or "").strip()
    if camera:
        lines += ["", "Camera rule written by the user: keep its intent, correct it only if Wan cannot follow it as "
                      "written (explain each correction in the notes with \"⚠ Caméra :\"), and write it after "
                      "\"Caméra :\" in the \"Fil conducteur\" line.",
                  "<camera_rule>", camera, "</camera_rule>"]
    lines += ["", "<description>", description.strip(), "</description>"]
    return "\n".join(lines)


def build_adaptation_message(plans_text: str, has_image: bool = False) -> str:
    """Message de « 🔁 Adapter les plans à l'image de départ… » (⑦) : plans actuels au format texte."""
    lines = ["Adapt these shots to the attached start image. Keep the number of shots, their durations and their "
             "actions." if has_image else
             "No start image could be attached (the model cannot read images): only make the shots consistent with "
             "each other, keeping their number, durations and actions."]
    lines.append(SEVERAL_PEOPLE_WAN)
    lines += ["", "<shots>", plans_text.strip(), "</shots>"]
    return "\n".join(lines)


def build_sequence_message(prompt: str, context=None, seconds=None, has_image: bool = False) -> str:
    """Message d'amélioration d'un plan de séquence (⑦) : fil conducteur, plans précédents, durée, image de départ.
    context : dict(thread, previous=[prompts des plans précédents], index (0 = premier plan), total)."""
    context = context or {}
    index, total = int(context.get("index") or 0), context.get("total")
    where = f"shot {index + 1}" + (f" of {total}" if total else "")
    lines = [f"Improve the prompt of {where} of an image-to-video sequence for Wan 2.2. Keep its meaning."]
    if seconds:
        lines.append(f"Clip length: about {seconds:.1f} seconds.".replace(".0 seconds", " seconds"))
    if has_image:
        lines.append("The first frame of this shot is attached (" + ("the start image of the sequence)."
                     if index == 0 else "the last frame of the previous shot)."))
    else:
        lines.append("No start frame is attached: rely on the text only.")
    thread = (context.get("thread") or "").strip()
    if thread:
        lines += ["", "<thread>", thread, "</thread>"]
    previous = [p.strip() for p in (context.get("previous") or []) if (p or "").strip()]
    if previous:
        lines += ["", "<previous_shots>"]
        lines += [f"Shot {i + 1}: {p}" for i, p in enumerate(previous)]
        lines.append("</previous_shots>")
    lines.append(SEVERAL_PEOPLE_WAN)
    lines += ["", "<prompt>", prompt.strip(), "</prompt>", "", NO_NEGATIVE_RULE]
    return "\n".join(lines)


def build_improve_message(prompt: str, negative: str = "", remark: str = "", no_negative: bool = False,
                          want_negative: bool = True) -> str:
    """Message d'amélioration : le prompt qui a produit l'image jointe, son négatif, la remarque de l'utilisateur."""
    lines = ["Improve this Chroma1-HD prompt after looking at the attached image, which it produced.", REORDER_CORRECTION,
             SEVERAL_PEOPLE_CORRECTION, "", "<prompt>", prompt.strip(), "</prompt>"]
    if negative.strip():
        lines += ["", "<current_negative>", negative.strip(), "</current_negative>"]
    lines += [""]
    lines.append(f"User remark (in French, it has priority): {remark.strip()}" if remark.strip()
                 else "No remark from the user: find the problems yourself.")
    lines.append("")
    if no_negative:
        lines.append(NO_NEGATIVE_RULE)
    else:
        lines.append("Also write a NEGATIVE block." if want_negative else "Do not write a NEGATIVE block.")
    return "\n".join(lines)


# --- écriture du prompt (en flux) -----------------------------------------------------------------------
def parts_rule(target: str) -> str:
    """Mise en page de la réponse par catégories (cases d'Emaki, prompt_parts.py), ajoutée au message envoyé à
    Ollama : vaut aussi avec des consignes personnalisées. Vide pour le mode brut."""
    import prompt_parts
    if target in ("decoupage", "adaptation"):
        order = " ".join(f"[{t}] …" for t in prompt_parts.tags("wan") if t not in (prompt_parts.FREE,
                                                                                     prompt_parts.PERSON))
        return ("PLAN LAYOUT: in each plan line, after the colon, write the plan's prompt as labeled parts on the "
                f"same line, in this order: {order} (with several people, [PERSON 1] …, [PERSON 2] … right after "
                "[SUBJECT]). Leave out an empty part. The labels are part of the line.")
    scheme = "chroma" if target in ("chroma", "improve", "generate") else "wan"
    extra = ("With several people: [ARRANGEMENT] (who is where, which way each one faces, heights, contacts), then "
             "one [PERSON n] line per person with everything about that person (face, hair, pose, action, body, "
             "clothing), starting with his or her label; [FACE], [POSE], [ACTION], [BODY] and [CLOTHING] then only "
             "hold what they share." if scheme == "chroma" else
             "With several people: one [PERSON n] line per person with what that person does, starting with his or "
             "her label.")
    return ("PROMPT LAYOUT: inside the PROMPT block, " + prompt_parts.format_help(scheme)[0].lower()
            + prompt_parts.format_help(scheme)[1:] + " " + extra + " These labeled lines together replace the "
            "single paragraph: same content and length rules; their order is the order in which the model reads "
            "the prompt.")


class Job:
    """Une demande au modèle. run() bloque (à lancer dans un fil) ; cancel() peut être appelé depuis l'interface."""

    def __init__(self, model, request, style=None, image_path=None, studio=False, temperature=None,
                 keep_loaded=False, data=None, think=False, raw=False, correct=False, want_negative=False,
                 target="chroma", seconds=None, free_others=False, no_negative=False, negative="", remark="",
                 specific_negative=None, sequence=None):
        self.model = (model or DEFAULT_MODEL).strip()
        self.request, self.style, self.image_path, self.studio = request, style, image_path, studio
        self.data = data or load_data()   # consignes en vigueur (code + fichiers de prompt_ia_data)
        # Correction (boutons ✨) : la demande est un prompt à réécrire, sans style. target « chroma » (② et ④,
        # correction.json, sans image) ; « i2v » ou « s2v » (⑤ et ⑥, correction_wan.json, avec l'image de départ
        # si elle est donnée, et la durée du clip `seconds`).
        self.correct = bool(correct)
        self.target = target if target in CORRECTION_TARGETS else "chroma"
        self.seconds = seconds
        # no_negative : le modèle tourne sans négatif (CFG 1) ; pas de négatif proposé, négations réécrites
        self.no_negative = (bool(no_negative) or self.target in SEQUENCE_TARGETS) and bool(correct)
        self.sequence = dict(sequence or {})   # ⑦ : fil conducteur, plans précédents, rang du plan
        self.want_negative = bool(want_negative) and self.correct and not self.no_negative
        # « ✨ Corriger pour Chroma » : négatif propre à l'image écrit à chaque correction (negatif_specifique.json)
        self.specific = None
        if (self.correct and self.target == "chroma" and specific_negative is not None and not self.no_negative
                and self.data.get("specific_negative_enabled", True)):
            self.specific = dict(specific_negative)
            self.specific.setdefault("max_terms", self.data.get("specific_negative_max", SPECIFIC_NEGATIVE_MAX))
            self.want_negative = True
        if self.correct:
            self.style, self.studio, raw = None, False, False
            if self.target == "chroma":
                self.image_path = None
        self.negative, self.remark = negative or "", remark or ""   # amélioration : négatif utilisé, remarque
        prefix = {"chroma": "correction", "improve": "improve", "sequence": "sequence", "decoupage": "decoupage",
                  "adaptation": "adaptation"}.get(self.target, "wan_correction")
        self.options = dict(self.data[f"{prefix}_options"] if self.correct else self.data["options"])
        if temperature is not None:
            self.options["temperature"] = float(temperature)
        # Réflexion (thinking) : le modèle raisonne sur l'image avant d'écrire (comme Ollama par défaut), plus lent
        # mais souvent bien meilleur. Ses tokens comptent dans num_predict et dans le contexte : on élargit les deux.
        self.think = bool(think)
        if self.think:
            self.options["num_predict"] = max(int(self.options.get("num_predict", 0)), 8000)
            self.options["num_ctx"] = max(int(self.options.get("num_ctx", 0)), 12288)
        self.thinking = ""   # texte de réflexion reçu (affiché, pas utilisé dans le prompt)
        # Mode brut : comme Ollama directement, avec seulement la consigne Chroma (chroma_only_system, ou
        # brut.json s'il existe) : ni system.json, ni styles, ni anatomie détaillée, ni cadrage, ni réglages
        # d'Emaki (sauf ceux de brut.json) ; la demande part telle quelle avec l'image. Seuls le contexte (image +
        # réflexion) et la libération de la VRAM restent gérés.
        self.raw = bool(raw)
        if self.raw:   # réglages du modèle (comme Ollama) + ceux de brut.json ; contexte assez grand pour l'image
            self.options = {"num_ctx": 12288 if self.think else 8192}
            self.options.update(self.data.get("raw_options") or {})
        self.keep_alive = "10m" if keep_loaded else 0
        self.free_others = bool(free_others)   # décharger les autres modèles d'Ollama avant (VRAM)
        self.cancelled = threading.Event()
        self.ollama_started = False   # Ollama lancé par ce travail (ensure_running)
        self.photo_format = None
        self.framing = ""          # phrase de cadrage mesurée (anglais)
        self.framing_data = None   # réponse brute du schéma
        self._images = None        # photo encodée une seule fois pour les deux appels
        self._size = []
        self._response = None
        self._conn = None          # connexion en cours (coupée par cancel)
        self.stats = {}

    def cancel(self):
        """Arrêt immédiat, même pendant le chargement du modèle (avant le premier mot) : la connexion est coupée,
        l'appel en cours dans run() se termine aussitôt et Ollama abandonne la demande."""
        self.cancelled.set()
        conn = self._conn
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)   # débloque la lecture en attente dans l'autre fil
            except OSError:
                pass
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _post(self, path, payload):
        """POST à Ollama sur une connexion gardée dans self._conn (coupable par cancel()). Renvoie la réponse
        http.client (fichier lisible ligne par ligne) ; erreur HTTP -> urllib.error.HTTPError, comme avant."""
        if self.cancelled.is_set():
            raise Cancelled("Arrêté.")
        conn = _connection(CONNECT_TIMEOUT)
        self._conn = conn
        try:
            conn.connect()                   # Ollama absent : refus immédiat
            conn.sock.settimeout(READ_TIMEOUT)   # chargement d'un gros modèle : long
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.")
            conn.request("POST", path, body=json.dumps(payload).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status >= 400:
                body = response.read()
                raise urllib.error.HTTPError(ollama_host() + path, response.status, response.reason,
                                             response.headers, io.BytesIO(body))
            return response
        except BaseException:
            conn.close()
            if self._conn is conn:
                self._conn = None
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.") from None
            raise

    def _close_conn(self):
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _payload(self, with_think=True):
        images, size = self._photo()
        self.photo_format = format_for_size(*size) if size else None   # cadrage imposé par la photo
        if self.correct:
            if self.target == "chroma":
                system = self.data["correction_system"]
                if self.specific is not None:
                    system += "\n\n" + self.data.get("specific_negative_system", SPECIFIC_NEGATIVE_PROMPT.rstrip())
                message = {"role": "user", "content": build_correction_message(self.request, self.want_negative,
                                                                                self.no_negative, self.specific)}
            elif self.target == "improve":
                system = self.data["improve_system"]
                message = {"role": "user", "content": build_improve_message(
                    self.request, self.negative, self.remark, self.no_negative, self.want_negative)}
                if images:
                    message["images"] = images
            elif self.target in ("decoupage", "adaptation"):
                if self.target == "decoupage":
                    system = self.data.get("decoupage_system") or DECOUPAGE_PROMPT.rstrip()
                    content = build_decoupage_message(self.request, self.sequence, bool(images))
                else:
                    system = self.data.get("adaptation_system") or ADAPTATION_PROMPT.rstrip()
                    content = build_adaptation_message(self.request, bool(images))
                message = {"role": "user", "content": content}
                if images:
                    message["images"] = images
            elif self.target == "sequence":
                system = self.data.get("sequence_system") or SEQUENCE_PROMPT.rstrip()
                message = {"role": "user", "content": build_sequence_message(self.request, self.sequence, self.seconds,
                                                                              bool(images))}
                if images:
                    message["images"] = images
            else:
                system = self.data["wan_correction_system"]
                message = {"role": "user", "content": build_wan_correction_message(
                    self.request, self.want_negative, self.target, self.seconds, bool(images), self.no_negative)}
                if images:
                    message["images"] = images
            message["content"] += "\n\n" + parts_rule(self.target)
            payload = {"model": self.model, "stream": True, "keep_alive": self.keep_alive, "options": self.options,
                       "messages": [{"role": "system", "content": system}, message]}
            if with_think:
                payload["think"] = self.think
            return payload
        if self.raw:   # demande telle quelle ; seule la consigne Chroma du code est gardée
            message = {"role": "user", "content": (self.request or "").strip()
                       or self.data.get("raw_request") or RAW_DEFAULT_REQUEST}
            if images:
                message["images"] = images
            payload = {"model": self.model, "stream": True, "keep_alive": self.keep_alive, "options": self.options,
                       "messages": [{"role": "system",
                                     "content": self.data.get("raw_system") or chroma_only_system()}, message]}
            if with_think:
                payload["think"] = self.think
            return payload
        message = {"role": "user", "content": build_message(self.request, self.style, bool(self.image_path),
                                                            self.studio, tuple(size) if size else None,
                                                            self.framing, self.data["studio_hint"])
                   + "\n\n" + parts_rule("generate")}
        if images:
            message["images"] = images
        payload = {"model": self.model, "stream": True, "keep_alive": self.keep_alive, "options": self.options,
                   "messages": [{"role": "system", "content": self.data["system_full"]}, message]}
        if with_think:   # sans réflexion : réponse directe, plus rapide ; avec : meilleure description
            payload["think"] = self.think
        return payload

    def _photo(self):
        if self.image_path and self._images is None:
            self._images = [_image_b64(self.image_path, self._size)]
        return self._images, self._size

    def measure_framing(self, log=lambda msg: None):
        """Question dédiée au cadrage (où le bord bas coupe le corps…). Jamais bloquant : en cas d'échec, le prompt
        est écrit sans (le modèle juge alors le cadrage lui-même)."""
        images, _ = self._photo()
        payload = {"model": self.model, "stream": False, "keep_alive": "2m", "format": framing_schema(self.data),
                   "options": dict(temperature=0, num_ctx=4096, num_predict=200),
                   "messages": [{"role": "user", "content": self.data["framing_question"], "images": images}],
                   "think": False}
        log("Mesure du cadrage de la photo…")
        try:
            try:
                response = self._post("/api/chat", payload)
            except urllib.error.HTTPError as e:
                text = _error_text(e)   # lu une seule fois (le corps de la réponse ne se relit pas)
                if "think" not in text.lower():
                    raise PromptIAError(str(_friendly(RuntimeError(text), self.model))) from None
                payload.pop("think")
                response = self._post("/api/chat", payload)
            try:
                with response:
                    data = json.loads(response.read().decode("utf-8"))
            finally:
                self._close_conn()
            content = (data.get("message") or {}).get("content") or "{}"
            self.framing_data = json.loads(content)
            self.framing = framing_sentence(self.framing_data, self.data)
        except Exception as e:
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.") from None
            reason = e if isinstance(e, PromptIAError) else _friendly(e, self.model)
            log(f"Cadrage non mesuré ({reason}) : le modèle en jugera seul.".replace("\n", " "))
            return
        cut = self.data["bottom_cuts"].get(self.framing_data.get("bottom_edge_cuts_body_at"), (0, 0, "?"))[2]
        log(f"Cadrage mesuré : {cut} ({self.framing})")

    def run(self, on_text=lambda chunk: None, log=lambda msg: None, measure_framing=True,
            on_thinking=lambda chunk: None) -> str:
        """Voir _run_all ; après un arrêt, le modèle est déchargé en arrière-plan (sauf « garder chargé »)."""
        try:
            return self._run_all(on_text, log, measure_framing, on_thinking)
        except Cancelled:
            if self.keep_alive == 0:   # un chargement interrompu peut laisser le modèle en VRAM
                threading.Thread(target=unload, args=(self.model,), daemon=True).start()
            raise

    def _run_all(self, on_text, log, measure_framing, on_thinking) -> str:
        """Écrit le prompt ; on_text(morceau) à chaque morceau de réponse, on_thinking(morceau) à chaque morceau de
        réflexion (si la réflexion est active). Renvoie le texte de la réponse (sans la réflexion)."""
        self._on_thinking = on_thinking
        if self.correct and not (self.request or "").strip():
            raise PromptIAError("Le prompt est vide : rien à corriger.")
        if not (self.request or "").strip() and not self.image_path:
            raise PromptIAError("Écrivez une demande ou choisissez une image de référence.")
        state = ensure_running(log, self.cancelled)   # Ollama arrêté : lancé ici, puis on attend qu'il réponde
        if state not in ("running", "started"):
            raise start_failure(state)
        self.ollama_started = state == "started"
        if self.free_others:
            others = unload_others(self.model)
            if others:
                log("Autres modèles d'Ollama déchargés (VRAM) : " + ", ".join(others))
        if self.image_path and measure_framing and self.data["framing_enabled"] and not self.raw \
                and not self.correct:
            self._photo()   # image illisible : erreur claire tout de suite
            self.measure_framing(log)
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.")
        try:
            return self._run(self._payload(with_think=True), on_text, log)
        except PromptIAError as e:
            if self.cancelled.is_set():
                raise
            # Modèle sans option de réflexion (ancienne version d'Ollama ou autre modèle) : on réessaie sans.
            if "think" in str(e).lower():
                log("Ce modèle ne gère pas la réflexion (think) : nouvel essai sans elle.")
                return self._run(self._payload(with_think=False), on_text, log)
            # Correction vidéo avec un modèle qui ne lit pas les images : on réessaie sans l'image de départ.
            if self.correct and self.image_path and no_vision_error(str(e)):
                log("Ce modèle ne lit pas les images : correction sans l'image de départ.")
                self.image_path, self._images, self._size = None, None, []
                return self._run(self._payload(with_think=True), on_text, log)
            raise

    def _run(self, payload, on_text, log) -> str:
        t0 = time.time()
        log(f"Demande envoyée à {self.model} (chargement du modèle si besoin)…")
        parts = []
        try:
            response = self._post("/api/chat", payload)
        except Cancelled:
            raise
        except Exception as e:
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.") from None
            raise _friendly(e, self.model) from None
        self._response = response
        first = True
        try:
            with response:
                for raw in response:
                    if self.cancelled.is_set():
                        raise Cancelled("Arrêté.")
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line.decode("utf-8"))
                    except ValueError:
                        continue
                    if data.get("error"):
                        raise _friendly(RuntimeError(data["error"]), self.model)
                    thought = (data.get("message") or {}).get("thinking") or ""
                    if thought:
                        if not self.thinking:
                            log(f"Réflexion du modèle… (début après {time.time() - t0:.0f} s)")
                        self.thinking += thought
                        getattr(self, "_on_thinking", lambda c: None)(thought)
                    chunk = (data.get("message") or {}).get("content") or ""
                    if chunk:
                        if first:
                            log(f"Premiers mots reçus après {time.time() - t0:.0f} s")
                            first = False
                        parts.append(chunk)
                        on_text(chunk)
                    if data.get("done"):
                        n, d = data.get("eval_count") or 0, data.get("eval_duration") or 0
                        self.stats = dict(tokens=n, speed=(n / (d / 1e9)) if d else None,
                                          seconds=time.time() - t0, reason=data.get("done_reason"))
                        break
        except PromptIAError:
            raise
        except Exception as e:
            if self.cancelled.is_set():
                raise Cancelled("Arrêté.") from None
            raise _friendly(e, self.model) from None
        finally:
            self._response = None
            self._close_conn()
        if self.cancelled.is_set():   # connexion coupée : la lecture s'arrête sans erreur
            raise Cancelled("Arrêté.")
        text = "".join(parts)
        if not text.strip():
            raise PromptIAError("Le modèle n'a rien répondu. Réessayez, ou essayez un autre modèle.")
        return text


# --- lecture de la réponse -------------------------------------------------------------------------------
# « PROMPT: », « **Negative prompt:** », ou un titre seul sur sa ligne (« ### Prompt »)
_HEADER = re.compile(r"^[ \t>#*_`]*(PROMPT|NEGATIVE(?:\s+PROMPT)?|FORMAT|SETTINGS|NOTES|ISSUES|ADVICE)[ \t*_`]*:[ \t*_`]*"
                     r"|^[ \t>]*#{1,6}[ \t*_`]*(PROMPT|NEGATIVE(?:\s+PROMPT)?|FORMAT|SETTINGS|NOTES|ISSUES|ADVICE)"
                     r"[ \t*_`]*$\n?", re.IGNORECASE | re.MULTILINE)


def _header_name(m):
    return (m.group(1) or m.group(2)).split()[0].upper()


SPLIT_SYSTEM = ("You sort the sentences of an image or video prompt into categories. Keep the author's words "
                "exactly: never add, remove, translate or reword anything, only cut between sentences (or between "
                "parts of a sentence joined by a comma when they clearly belong to different categories) and "
                "move each piece under its label. If the prompt is in another language, keep that language.")


def split_into_parts(text: str, scheme="chroma", model=None, keep_loaded=False, timeout=300, think=False,
                     on_thinking=None, on_text=None) -> str:
    """✂ Répartir : range un prompt (texte libre) dans les catégories de prompt_parts, sans changer les mots.
    think : le modèle réfléchit d'abord (réflexion envoyée à on_thinking, réponse à on_text, au fil de l'eau).
    Renvoie la forme étiquetée. Lève PromptIAError (Ollama absent, modèle manquant…)."""
    import prompt_parts
    lines = [prompt_parts.format_help(scheme),
             "With several people, put everything about one person in his or her [PERSON n] line.",
             "PROMPT TO SORT:", text.strip()]
    options = {"temperature": 0, "num_ctx": 12288 if think else 8192, "num_predict": 8000 if think else 2000}
    payload = {"model": (model or DEFAULT_MODEL).strip(), "stream": True, "think": bool(think),
               "keep_alive": "10m" if keep_loaded else 0, "options": options,
               "messages": [{"role": "system", "content": SPLIT_SYSTEM},
                            {"role": "user", "content": "\n".join(lines)}]}
    answer = []
    try:
        try:
            response = _request("/api/chat", payload, timeout=timeout)
        except urllib.error.HTTPError as e:
            if "think" not in _error_text(e).lower():
                raise
            payload.pop("think")   # modèle sans réflexion : sans elle
            response = _request("/api/chat", payload, timeout=timeout)
        with response:
            for raw in response:
                raw = raw.strip()
                if not raw:
                    continue
                data = json.loads(raw.decode("utf-8"))
                message = data.get("message") or {}
                if message.get("thinking") and on_thinking:
                    on_thinking(message["thinking"])
                if message.get("content"):
                    answer.append(message["content"])
                    if on_text:
                        on_text(message["content"])
                if data.get("done"):
                    break
    except PromptIAError:
        raise
    except Exception as e:
        raise _friendly(e, payload["model"]) from None
    answer = _clean("".join(answer))
    if not prompt_parts.has_labels(answer):
        raise PromptIAError("Le modèle n'a pas rangé le prompt par catégories ; rien n'a été changé.")
    return prompt_parts.labeled(answer, scheme)


def _clean(text: str) -> str:
    text = text.strip().strip("`").strip()
    text = re.sub(r"^\*\*|\*\*$", "", text).strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'«»“”":
        text = text[1:-1].strip()
    return re.sub(r"[ \t]+\n", "\n", text)


def parse(text: str) -> dict:
    """Découpe la réponse en dict(prompt, negative, format) ; tolérant (markdown, ordre, bloc manquant)."""
    blocks = {}
    matches = list(_HEADER.finditer(text or ""))
    for i, m in enumerate(matches):
        key = _header_name(m)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks.setdefault(key, _clean(text[m.end():end]))
    prompt = blocks.get("PROMPT")
    if not prompt:  # pas d'en-tête : tout ce qui précède le premier autre bloc
        prompt = _clean(text[:matches[0].start()] if matches else (text or ""))
    import prompt_parts
    # négatif écrit autrement (« Negative prompt (Chroma): », « Négatif : », « Avoid: », « [NEGATIVE] », dans la
    # ligne du prompt…) : retiré du prompt, sinon le modèle montrerait justement ces mots
    prompt, stray = prompt_parts.split_negative(prompt)
    # étiquettes « MEDIUM: … », « ### MEDIUM » mises en « [MEDIUM] » avant de tout mettre sur une ligne
    prompt = prompt_parts.normalize_labels(prompt)
    block, more = prompt_parts.split_negative(blocks.get("NEGATIVE") or "")   # « Avoid: … » dans le bloc
    negative = prompt_parts.merge_terms(prompt_parts.merge_terms(block, more), stray)
    fmt_text = (blocks.get("FORMAT") or blocks.get("SETTINGS") or "").lower()
    fmt = next((k for k in FORMAT_KEYS if re.search(rf"\b{k}\b", fmt_text)), None)
    if fmt is None:  # ancienne forme « 832x1216 »
        size = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", fmt_text)
        if size:
            w, h = int(size.group(1)), int(size.group(2))
            fmt = "square" if abs(w - h) < 64 else ("tall" if h > 1.6 * w else "portrait" if h > w
                                                    else "wide" if w > 1.6 * h else "landscape")
    return dict(prompt=" ".join(prompt.split()), negative=negative, format=fmt)


def _list_block(text, name):
    """Lignes d'un bloc « NAME: » (puces retirées), [] s'il manque."""
    m = next((m for m in _HEADER.finditer(text or "") if _header_name(m) == name), None)
    if not m:
        return []
    following = [n.start() for n in _HEADER.finditer(text) if n.start() > m.start()]
    block = text[m.end():following[0] if following else len(text)]
    lines = [line.strip().lstrip("-•*").strip() for line in block.strip().splitlines()]
    return [line for line in lines if line]


def parse_improve(text: str) -> dict:
    """Réponse d'une amélioration : dict(prompt, negative, issues, advice) ; « aucun » retiré des conseils."""
    result = parse(text)
    advice = [a for a in _list_block(text, "ADVICE") if a.lower().rstrip(".") not in ("aucun", "aucune", "none")]
    return dict(prompt=result["prompt"], negative=result["negative"], issues=_list_block(text, "ISSUES"),
                advice=advice)


def parse_correction(text: str) -> dict:
    """Réponse d'une correction : dict(prompt, negative, notes) ; notes = liste de lignes (en français)."""
    result = parse(text)
    notes = []
    m = next((m for m in _HEADER.finditer(text or "") if _header_name(m) == "NOTES"), None)
    if m:
        following = [n.start() for n in _HEADER.finditer(text) if n.start() > m.start()]
        block = text[m.end():following[0] if following else len(text)]
        notes = [line.strip().lstrip("-•*").strip() for line in block.strip().splitlines()]
        notes = [line for line in notes if line]
    return dict(prompt=result["prompt"], negative=result["negative"], notes=notes)


def word_diff(before: str, after: str):
    """Différences mot à mot entre deux prompts : (retirés, ajoutés), listes de (début, fin) en caractères, dans
    `before` pour les mots retirés ou changés, dans `after` pour les mots ajoutés ou changés. Casse et ponctuation
    autour des mots ignorées."""
    import difflib

    def words(text):
        return [(m.start(), m.end(), m.group().strip(".,;:!?\"'()[]{}«»“”").lower())
                for m in re.finditer(r"\S+", text or "")]

    a, b = words(before), words(after)
    matcher = difflib.SequenceMatcher(None, [w[2] for w in a], [w[2] for w in b], autojunk=False)
    removed, added = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete") and i2 > i1:
            removed.append((a[i1][0], a[i2 - 1][1]))
        if tag in ("replace", "insert") and j2 > j1:
            added.append((b[j1][0], b[j2 - 1][1]))
    return removed, added


def templates_up_to_date(folder=None) -> list:
    """Modèles qui ne correspondent plus aux valeurs du code (liste vide : tout est à jour)."""
    folder = Path(folder or TEMPLATES_DIR)
    stale = []
    for name, content in default_files().items():
        try:
            if json.loads((folder / name).read_text(encoding="utf-8-sig")) != content:
                stale.append(name)
        except (OSError, ValueError):
            stale.append(name)
    return stale


if __name__ == "__main__":   # python prompt_ia.py [--exporter [--remplacer] | --templates | --corriger[-wan] "…"]
    import sys

    if "--corriger" in sys.argv or "--corriger-wan" in sys.argv:   # essai en console : --corriger "…" (Chroma)
        flag = "--corriger" if "--corriger" in sys.argv else "--corriger-wan"   # ou --corriger-wan "…" (vidéo)
        args = sys.argv[sys.argv.index(flag) + 1:]
        job = Job(DEFAULT_MODEL, " ".join(args), correct=True, want_negative=True,
                  target="chroma" if flag == "--corriger" else "i2v", seconds=5)
        try:
            answer = job.run(on_text=lambda chunk: print(chunk, end="", flush=True))
        except PromptIAError as e:
            sys.exit(f"\n{e}")
        print("\n\n---\n" + json.dumps(parse_correction(answer), ensure_ascii=False, indent=2))
    elif "--templates" in sys.argv:   # régénère les modèles livrés (templates/prompt_ia) depuis le code
        names = export_defaults(TEMPLATES_DIR, overwrite=True, keep_base=False)
        print(f"{TEMPLATES_DIR} : {', '.join(names)}")
        import fusion   # historique des consignes livrées (base des fusions avec les copies personnelles)
        added = fusion.update_history()
        print("historique.json.gz : " + (", ".join(added) + " ajouté(s)" if added else "à jour"))
    elif "--exporter" in sys.argv:
        names = export_defaults(overwrite="--remplacer" in sys.argv)
        print(f"{DATA_DIR} : " + (", ".join(names) + " écrit(s)" if names else "rien d'écrit (fichiers déjà là ; "
                                  "--remplacer pour les réécrire)"))
    else:
        current = load_data()
        print(f"Consignes : {DATA_DIR}\n  fichiers utilisés : {', '.join(current['used']) or 'aucun (valeurs du code)'}")
        for warning in current["warnings"]:
            print("  ! " + warning)
