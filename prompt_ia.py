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
import io
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "huihui_ai/gemma-4-abliterated:12b-qat"
SUGGESTED_MODELS = (
    "huihui_ai/gemma-4-abliterated:12b-qat",   # 7,6 Go, rapide sur 8 Go de VRAM, vision
    "huihui_ai/gemma-4-abliterated:26b",       # 18 Go, plus fin, lent sur 8 Go de VRAM
    "emaki-prompt-12b",
    "emaki-prompt",
)
CONNECT_TIMEOUT = 3        # vérification rapide (Ollama lancé ?)
READ_TIMEOUT = 900         # chargement d'un gros modèle depuis un disque lent : plusieurs minutes possibles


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
    if isinstance(e, (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError)) and not isinstance(
            e, urllib.error.HTTPError):
        if isinstance(e, (socket.timeout, TimeoutError)) or "timed out" in low:
            return PromptIAError("Ollama n'a pas répondu à temps (modèle trop lourd ou disque lent).")
        return PromptIAError("Ollama ne répond pas. Lancez Ollama (icône près de l'horloge), puis réessayez.\n"
                             f"Adresse utilisée : {ollama_host()}")
    if "image" in low and ("support" in low or "vision" in low):
        return PromptIAError(f"Le modèle « {model} » ne lit pas les images. Retirez l'image ou choisissez un "
                             "modèle avec vision (Gemma 4).")
    if "memory" in low or "cuda" in low or "out of" in low:
        return PromptIAError("Mémoire insuffisante pour charger le modèle. Fermez les autres programmes qui "
                             f"utilisent la carte graphique ou choisissez un modèle plus petit.\n\nDétail : {text}")
    return PromptIAError(f"Erreur d'Ollama : {text}")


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

SYSTEM_PROMPT = """You write prompts for Chroma1-HD, a FLUX-based text-to-image model (8.9B, T5 text encoder) running locally in a program called Emaki.
You work for an art photographer preparing fine-art male and female nude studies, portraits and a calendar.
All subjects are adults who appear at least 25 years old. Always state the adult age range explicitly.

HOW CHROMA1-HD READS PROMPTS (follow strictly)
- The T5 encoder parses grammar: write plain descriptive English sentences, never comma-separated tag lists, never Danbooru tags, never weights like (word:1.2).
- Front-load: the FIRST sentence states the medium and genre, then the subject. Example opening: "A black and white fine-art studio photograph of a man in his early thirties..."
- Chroma is not aesthetic-tuned: always spell out the photographic realism cues: real photograph, natural skin texture with visible pores, realistic anatomy and proportions, accurate hands, true-to-life lighting, the camera and lens, the print or film look.
- Chroma was also trained on anime, illustration and 3D art, so the prompt must clearly say it is a photograph.
- No filler words such as masterpiece, best quality, 8k, ultra detailed, trending: describe concrete visual facts instead.
- State nudity plainly and factually (what is visible or covered), without euphemism and without explicit sexual content.
- Do not write photographer names: describe their visual traits.
- Length: 120 to 220 words, one paragraph.

INPUT
The user sends a short request in French or English, and sometimes a reference photo.
The message may start with "Style: NAME". Apply that style preset. Without a style, describe the photo or the request as it is.
If a reference photo is given with a style, keep the pose and body of the photo and transpose setting, lighting and rendering into the style.
If a reference photo is given without a request, describe the photo so that it can be recreated faithfully.
If a reference photo is given WITH "Changes", describe the photo faithfully EXCEPT for those changes, which always take priority over what the photo shows (for example "red shirt" replaces the shirt color seen in the photo, "on a beach" replaces the setting). Apply every change, describe the changed element precisely, and never mention the original version of a changed element.

PROMPT ORDER
1. Medium and genre (first sentence) + subject: adult man or woman, apparent age range, build, musculature, skin tone, hair, expression.
2. Pose: body orientation, weight distribution, arms, hands, legs, head tilt, gaze.
3. Nudity: what is visible or covered.
4. Setting: location, background, props, surfaces.
5. Lighting: direction, hardness, contrast, color temperature, shadows on the body.
6. Camera: shot type, camera height and angle, focal length, depth of field.
7. Rendering: black and white or color, grain, print look, tonal mood, realism cues.

OUTPUT FORMAT (exactly these three blocks, in English, nothing before or after, no markdown)
PROMPT:
<the paragraph>

NEGATIVE:
<one comma-separated line. Always include: illustration, painting, drawing, anime, cartoon, 3d render, cgi, plastic skin, airbrushed, low quality, blurry, out of focus, deformed, disfigured, bad anatomy, extra limbs, extra fingers, deformed hands, watermark, text.
Then add style-breaking elements: color, saturated colors for black and white styles; modern objects, digital sharpness for 19th-century styles.>

FORMAT:
<exactly one word: square, portrait, landscape, tall or wide>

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

STUDIO_HINT = ("Insist on the exact pose and the lighting setup: the picture must be easy to reproduce in a real "
               "photo shoot with a real model.")

OPTIONS = dict(temperature=0.8, top_k=64, top_p=0.95, min_p=0.05, repeat_penalty=1.15, repeat_last_n=256,
               num_ctx=8192, num_predict=2500)


def _image_b64(path) -> str:
    """Photo réduite à 1024 px (JPEG) pour le modèle de vision."""
    from PIL import Image, ImageOps  # déjà présent avec Emaki ; importé ici pour garder le module léger
    try:
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
    except Exception as e:
        raise PromptIAError(f"Impossible d'ouvrir l'image :\n{e}") from None
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_message(request: str, style: str | None, has_image: bool, studio: bool) -> str:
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
    if studio:
        lines.append(STUDIO_HINT)
    return "\n".join(lines)


# --- écriture du prompt (en flux) -----------------------------------------------------------------------
class Job:
    """Une demande au modèle. run() bloque (à lancer dans un fil) ; cancel() peut être appelé depuis l'interface."""

    def __init__(self, model, request, style=None, image_path=None, studio=False, temperature=None,
                 keep_loaded=False):
        self.model = (model or DEFAULT_MODEL).strip()
        self.request, self.style, self.image_path, self.studio = request, style, image_path, studio
        self.options = dict(OPTIONS)
        if temperature is not None:
            self.options["temperature"] = float(temperature)
        self.keep_alive = "10m" if keep_loaded else 0
        self.cancelled = threading.Event()
        self._response = None
        self.stats = {}

    def cancel(self):
        self.cancelled.set()
        response = self._response
        if response is not None:
            try:
                response.close()   # coupe la connexion : Ollama arrête la génération
            except Exception:
                pass

    def _payload(self, think=True):
        message = {"role": "user",
                   "content": build_message(self.request, self.style, bool(self.image_path), self.studio)}
        if self.image_path:
            message["images"] = [_image_b64(self.image_path)]
        payload = {"model": self.model, "stream": True, "keep_alive": self.keep_alive, "options": self.options,
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT}, message]}
        if think:
            payload["think"] = False   # pas de réflexion : réponse directe, plus rapide, jamais tronquée
        return payload

    def run(self, on_text=lambda chunk: None, log=lambda msg: None) -> str:
        """Écrit le prompt ; on_text(morceau) à chaque morceau reçu. Renvoie le texte complet."""
        if not (self.request or "").strip() and not self.image_path:
            raise PromptIAError("Écrivez une demande ou choisissez une image de référence.")
        try:
            return self._run(self._payload(think=True), on_text, log)
        except PromptIAError as e:
            # Modèle sans option de réflexion (ancienne version d'Ollama ou autre modèle) : on réessaie sans.
            if "think" in str(e).lower() and not self.cancelled.is_set():
                log("Le modèle refuse l'option « think » : nouvel essai sans elle.")
                return self._run(self._payload(think=False), on_text, log)
            raise

    def _run(self, payload, on_text, log) -> str:
        t0 = time.time()
        log(f"Demande envoyée à {self.model} (chargement du modèle si besoin)…")
        parts = []
        try:
            response = _request("/api/chat", payload, timeout=READ_TIMEOUT)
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
        text = "".join(parts)
        if not text.strip():
            raise PromptIAError("Le modèle n'a rien répondu. Réessayez, ou essayez un autre modèle.")
        return text


# --- lecture de la réponse -------------------------------------------------------------------------------
_HEADER = re.compile(r"^[ \t>#*_`]*(PROMPT|NEGATIVE(?:\s+PROMPT)?|FORMAT|SETTINGS)[ \t*_`]*:[ \t*_`]*",
                     re.IGNORECASE | re.MULTILINE)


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
        key = m.group(1).split()[0].upper()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks.setdefault(key, _clean(text[m.end():end]))
    prompt = blocks.get("PROMPT")
    if not prompt:  # pas d'en-tête : tout ce qui précède le premier autre bloc
        prompt = _clean(text[:matches[0].start()] if matches else (text or ""))
    negative = " ".join((blocks.get("NEGATIVE") or "").split())
    fmt_text = (blocks.get("FORMAT") or blocks.get("SETTINGS") or "").lower()
    fmt = next((k for k in FORMAT_KEYS if re.search(rf"\b{k}\b", fmt_text)), None)
    if fmt is None:  # ancienne forme « 832x1216 »
        size = re.search(r"(\d{3,4})\s*[x×]\s*(\d{3,4})", fmt_text)
        if size:
            w, h = int(size.group(1)), int(size.group(2))
            fmt = "square" if abs(w - h) < 64 else ("tall" if h > 1.6 * w else "portrait" if h > w
                                                    else "wide" if w > 1.6 * h else "landscape")
    return dict(prompt=" ".join(prompt.split()), negative=negative, format=fmt)
