# Emaki 絵巻

**Texte → Image → Vidéo, 100 % local, sans ComfyUI.**

Emaki est une application de bureau Windows (Python / Tkinter-ttk) qui enchaîne la génération d'images et
leur animation par IA. Elle réimplémente directement avec PyTorch et diffusers ce que font les workflows
ComfyUI, en lisant les mêmes fichiers de modèles. Aucune requête réseau pendant la génération : le mode hors
ligne de Hugging Face est forcé et la télémétrie désactivée.

Pensée pour une machine modeste : **8 Go de VRAM, 32 Go de RAM** (testée sur RTX 4070).

## Onglets

| | Onglet | Rôle | Modèles |
|---|---|---|---|
| ① | Constructeur de prompt | Construit un prompt Chroma à partir de listes d'options (personnage, morphologie, tenue, armures, équipement, rendu photo). Assistant pas à pas, profils, préréglages, tirage aléatoire, analyse du risque anatomique et du contraste. | — |
| ② | Texte → Image | Génère une image depuis le prompt. Retouches simples (température, teinte, luminosité, contraste, gamma, saturation, correction de dominante). | Chroma1-HD / HD-Flash, T5-XXL, VAE Flux |
| ③ | Face swap | Remplace un visage : détection SCRFD + ArcFace, inswapper_128, restauration GFPGAN v1.4, fusion douce. | InsightFace buffalo_l, inswapper_128, GFPGAN v1.4 |
| ④ | Image → Image | Retransforme une image (ex. dessin → photo) avec Chroma, ou 2e passe « photo » avec un checkpoint SDXL. Retouche par zone avec éditeur de masque (pinceau, gomme, polygone, baguette magique). | Chroma ou SDXL (Juggernaut XL…) |
| ⑤ | Image → Vidéo | Anime une image, avec préréglages de mouvements de caméra et d'actions. MP4 H.264 via NVENC (repli libx264). | Wan 2.2 I2V Rapid AIO (versions I2V et MEGA/VACE) |

Le résultat d'un onglet peut être envoyé vers un autre : prompt → image → face swap → image-à-image → vidéo.

## Optimisations

- **Poids fp8 en mmap** : lus à la demande depuis le fichier, chaque couche monte sur le GPU au moment de son
  calcul et est déquantifiée à la volée en bf16.
- **Cache** : les modèles restent chargés entre deux générations et les prompts déjà encodés sont réutilisés ;
  avec CFG, prompt et négatif passent en un seul batch.
- **Noyaux fusionnés** (`wan_fast.py`) : RoPE, normes et modulation des blocs Wan compilés avec
  `torch.compile` / Triton (≈ 6,9 s → 1,0 s par passe de 40 blocs sur RTX 4070). Sans Triton, le même code
  tourne non compilé, avec un résultat identique.
- **SageAttention** quand elle est disponible.
- **Samplers et schedulers repris de ComfyUI** (`samplers.py`) : euler, euler_ancestral, heun, ipndm,
  dpmpp_2m, dpmpp_sde ; beta, simple, normal, sgm_uniform, karras, exponential.

## Installation

Prérequis : Windows, GPU NVIDIA compatible CUDA 12.8, Python 3.10 ou plus récent.

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installe PyTorch 2.11 (cu128), diffusers 0.40, transformers, triton-windows, SageAttention
et onnxruntime-gpu 1.22 (compilé pour CUDA 12, comme PyTorch cu128).

## Modèles

Les fichiers de modèles ne sont pas dans le dépôt. Ceux de ComfyUI conviennent tels quels : au premier
lancement, Emaki cherche un dossier organisé comme `ComfyUI/models` (`unet/`, `diffusion_models/`,
`text_encoders/`, `vae/`), puis le dossier `models/` du projet. Chaque chemin reste modifiable dans
l'interface.

| Usage | Fichiers |
|---|---|
| Chroma (②, ④) | transformer `unet/Chroma1-HD*.gguf` (Q8_0 conseillé) ou `diffusion_models/Chroma1-HD.safetensors` ; encodeur `text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors` (ou fp16) ; VAE `vae/ae.safetensors` |
| Configs Chroma | `models/chroma-base/` : copie locale de `lodestones/Chroma1-HD` sans les poids (quelques Mo) |
| Wan (⑤) | un checkpoint « Wan 2.2 I2V Rapid AIO » `.safetensors` dans `models/` |
| Configs Wan | `models/wan21-i2v-base/` : copie locale de `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` (configs, tokenizer, CLIP vision) |
| SDXL (④, optionnel) | un checkpoint SDXL tout-en-un `.safetensors` ; configs dans `models/sdxl-base/` (copie de `stabilityai/stable-diffusion-xl-base-1.0` sans poids) |
| Face swap (③) | `~/.insightface/models/buffalo_l/` ; `face_swap/inswapper_128.onnx` ; `face_swap/experiments/pretrained_models/GFPGANv1.4.pth` |

## Lancement

Double-cliquer sur `Emaki.bat`, qui ouvre un splash screen pendant le chargement de PyTorch puis l'interface :

```bat
.venv\Scripts\pythonw.exe gui.py
```

L'image → vidéo est aussi utilisable en ligne de commande :

```bat
.venv\Scripts\python.exe i2v.py inputs\photo.jpg -p "la caméra avance lentement, elle sourit"
```

Options principales : `--frames` (4k+1, défaut 81), `--steps` (défaut 4), `--fps` (défaut 16), `--sampler`,
`--scheduler`, `--seed`, `--quality high|balanced|compact`. Liste complète : `python i2v.py -h`.

## Dossiers

| Dossier / fichier | Contenu | Versionné |
|---|---|---|
| `models/` | modèles et configs | non |
| `outputs/` | images, vidéos et face swaps produits | non |
| `inputs/` | images de départ | non |
| `prompts/` | prompts enregistrés, profils du constructeur (`builder.json`) | non |
| `face_swap/` | modèles inswapper / GFPGAN | non |
| `gui_settings.json` | réglages de l'interface (thème, chemins) | non |
| `prompt_builder_data.json` | listes d'options du constructeur de prompt | oui |
| `prompt_builder_extra.json` | listes complémentaires (heroic fantasy, armures, équipement, préréglages de tenue), chargées si le fichier est présent | — |

## Structure du code

| Fichier | Rôle |
|---|---|
| `gui.py` | lanceur et splash screen |
| `gui_app.py` | interface (tous les onglets) |
| `prompt_builder.py`, `prompts_lib.py` | constructeur de prompt, bibliothèque de prompts, mouvements de caméra |
| `chroma_t2i.py` | texte → image et image → image Chroma |
| `sdxl_i2i.py` | image → image SDXL |
| `i2v.py`, `wan_aio.py`, `wan_fast.py` | image → vidéo Wan : génération, chargement du checkpoint AIO, noyaux fusionnés |
| `samplers.py` | samplers et schedulers |
| `face_swap_engine.py`, `gfpgan_arch.py` | face swap et réseau GFPGAN |
| `image_adjust.py`, `mask_editor.py` | retouches d'image, éditeur de masque |

## Crédits

- Étapes d'InsightFace (détection, alignement, empreinte, inswapper) réécrites d'après insightface 0.7.3
  (licence MIT) pour fonctionner avec NumPy 2.
- Réseau GFPGAN repris de gfpgan 1.3.8 (TencentARC, licence Apache-2.0), sans dépendance à basicsr.
- Samplers et schedulers repris de ComfyUI v0.28.
- Checkpoints Wan 2.2 Rapid AIO : Phr00t. Chroma : lodestones.
