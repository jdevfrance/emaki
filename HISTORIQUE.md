# Historique d'Emaki 絵巻

Emaki a été développé avec Claude (Claude Code puis Claude), en partant d'outils écrits autour de ComfyUI.
Ce fichier garde la trace de la **préversion locale** (avant l'envoi sur GitHub), dont l'historique Git n'est
pas dans ce dépôt, et résume les étapes suivantes.

## Chronologie

| Période | Étape |
|---|---|
| mai → nov. 2026 | Outils autour de ComfyUI : lanceur de vidéos Wan par lots, constructeur de prompts (Tkinter puis HTML), optimiseur de prompts Chroma (Ollama), workflows Chroma HD et Wan 2.2 |
| 29 sept. → 9 oct. 2026 | **Préversion locale d'Emaki** avec Claude Code : 37 commits en 11 jours (détail plus bas) |
| 9 oct. → 28 nov. 2026 | Versions locales (pas d'historique Git conservé) |
| 28 nov. 2026 | Premier envoi sur GitHub (`jdevfrance/emaki`) |
| 7 déc. 2026 | Version de référence, Son → Vidéo, téléchargeur, lecture du prompt, sécurité (version 2026.12.07-2) |
| 12 déc. 2026 | Onglet ✍ Prompt IA : prompts Chroma écrits par un modèle local d'Ollama (version 2026.12.12) |

## Repères

- Environ 14 100 lignes de Python utiles (hors commentaires et lignes vides) dans 25 modules ; 20 300 lignes en
  comptant les données du constructeur, le script PowerShell et le README (décembre 2026).
- Tout est recodé en natif (diffusers, PyTorch), sans ComfyUI : chargement GGUF de Chroma, transfert des blocs
  vers le GPU pour tenir dans 8 Go de VRAM, samplers de ComfyUI, Wan 2.2 AIO et S2V, face swap, masques,
  détourage, constructeur de prompt, téléchargeur vérifié.
- Estimation de l'effort pour un développeur expérimenté seul, sans IA : 8 à 12 mois à plein temps (dont 2 à 3
  mois pour ce que contient la préversion de 11 jours). Il s'agit d'un ordre de grandeur, pas d'une mesure.

## Depuis GitHub

| Date | Commit | Changement |
|---|---|---|
| 2026-11-28 | `dee1e42` | Emaki 絵巻 : texte → image → vidéo, 100 % local (premier envoi sur GitHub) |
| 2026-11-28 | `1f2ccbb` | Ajout du README |
| 2026-12-07 | `c907c59` | Version locale de référence + onglet ⑥ Son → Vidéo (S2V) + téléchargement des modèles manquants |
| 2026-12-07 | `3cae632` | Version locale de Jose (emaki_lecture_prompt_v1) |
| 2026-12-07 | `ef3d139` | Version dans la barre de titre, correctifs de la lecture du prompt |
| 2026-12-07 | `e864596` | Script PowerShell de téléchargement de tous les modèles |
| 2026-12-07 | `befb8d1` | Sécurité : modèles figés et vérifiés (SHA-256), jeton HF protégé, images sans prompt |
| 2026-12-12 | — | Onglet ✍ Prompt IA (`prompt_ia.py`) : Ollama, styles de photographes du nu, photo de référence, historique |
| 2026-12-12 | — | Lecteur vidéo (⑤, ⑥) : barres Vitesse et Boucle A-B toujours visibles, image recentrée et plus jamais tronquée (version 2026.12.12-2) |
| 2026-12-12 | — | Boutons « ✕ Vider » rétablis (faits le 7 déc., jamais envoyés sur GitHub) : cartes d'entrée, coin de l'aperçu, « Vider les onglets… » (version 2026.12.12-3) |
| 2026-12-12 | — | « Vider » aligné sur la v5 du 7 déc. : ④ outil en cours respecté et retour au résultat, ③ message d'état effacé et détection tardive ignorée (version 2026.12.12-4) |
| 2026-12-12 | — | Face swap : plusieurs visages par image, visage choisi d'un clic, « Enchaîner », visages faits marqués ✓, annuler (version 2026.12.12-5) |
| 2026-12-12 | — | Prompt IA : avec une photo de référence, la demande est une liste de modifications prioritaires (« chemise rouge ») (version 2026.12.12-6) |
| 2026-12-12 | — | Prompt IA : cadrage de la photo mesuré à part (où le bord coupe le corps, espace au-dessus de la tête, position, angle) et imposé au prompt ; format tiré des proportions de la photo (version 2026.12.12-7) |
| 2026-12-12 | — | Prompt IA : description anatomique précise des nus (morphologie, muscles nommés, peau, pilosité, anatomie intime visible ou cachée, sans sexualisation), négatif anti-anatomie lisse (version 2026.12.12-8) |
| 2026-12-12 | — | Prompt IA : consignes modifiables par fichiers JSON dans emaki.data\prompt_ia (consigne, styles, réglages, cadrage), valeurs du code si absents (version 2026.12.12-9) |
| 2026-12-12 | — | Modèles des consignes de Prompt IA livrés dans templates\prompt_ia (générés depuis le code, test de cohérence) (version 2026.12.12-10) |
| 2026-12-13 | — | Prompt IA : case « Réflexion » (thinking, cochée par défaut), réflexion affichée en direct au-dessus de la réponse (version 2026.12.13) |
| 2026-12-13 | — | Prompt IA : « Mode brut » comme Ollama (demande telle quelle, consigne Chroma seule, ni fichiers ni réglages d'Emaki) (version 2026.12.13-2) |
| 2026-12-13 | — | Prompt IA : brut.json, consigne, réglages et demande par défaut du mode brut, modifiables (modèle livré dans templates) (version 2026.12.13-3) |
| 2026-12-13 | — | ② et ④ : bouton « ✨ Corriger pour Chroma » (Ollama réécrit le prompt tapé sans en changer le sens ; original et correction côte à côte ; correction.json) (version 2026.12.13-4) |
| 2026-12-13 | — | ⑤ et ⑥ : bouton « ✨ Corriger pour Wan » (prompt vidéo réécrit pour Wan 2.2 avec l'image de départ et la durée du clip ; correction_wan.json) (version 2026.12.13-5) |
| 2026-12-13 | — | Prompt IA et ✨ Corriger : VRAM libérée avant chaque appel à Ollama (Chroma, SDXL, face swap, détourage, autres modèles d'Ollama), affiché (version 2026.12.13-6) |
| 2026-12-13 | — | ✨ Corriger à CFG 1 (Wan AIO, Chroma Flash) : pas de négatif proposé, négations réécrites en formulations positives (version 2026.12.13-7) |
| 2026-12-13 | — | Arrêt immédiat des appels à Ollama (même pendant le chargement du modèle), modèle déchargé après l'arrêt, ✕ ferme la fenêtre de correction (version 2026.12.13-8) |
| 2026-12-13 | — | Fenêtre de correction : case « Réflexion (thinking) » (même réglage que l'onglet ✍) (version 2026.12.13-9) |
| 2026-12-13 | — | ④ collage d'une autre photo : force variable par pixel (cœur gardé, bords et ombres raccordés) au lieu d'une force unique (version 2026.12.13-10) |
| 2026-12-13 | — | ④ fenêtre de placement du collage : outils Déformer (pousser les pixels) et Gommer, annulation, report en pleine résolution (version 2026.12.13-11) |
| 2026-12-13 | — | ⑤ Image → Vidéo : calcul FP8 natif des Linear des blocs Wan (tensor cores Ada), essai et repli automatiques, mesure --bench-fp8 (version 2026.12.13-12) |
| 2026-12-13 | — | ② et ④ (Chroma) : calcul FP8 natif des Linear, GGUF et safetensors convertis en FP8 à la volée (version 2026.12.13-13) |
| 2026-12-13 | — | ② et ④ : FP8 natif retiré pour Chroma GGUF / BF16 (mesuré plus lent : conversion à chaque step), gardé pour les poids déjà en FP8 (version 2026.12.13-14) |
| 2026-12-13 | — | Prompt IA : section « plusieurs personnes » (étiquettes, disposition, points de contact), cadrage de groupe, règle dans les corrections (version 2026.12.13-15) |
| 2026-12-13 | — | ✨ Corriger (Chroma et Wan) : détails remis dans l'ordre par catégorie même dans un prompt en phrases ; la phrase la plus récente gagne (version 2026.12.13-16) |
| 2026-12-13 | — | Prompt IA → ② : une réponse sans négatif (mode brut) ne vide plus le négatif de ② (version 2026.12.13-17) |
| 2026-12-22 | — | Switch « ▦ Catégories / ¶ Texte » en haut de chaque zone de prompt (②, ④, ⑤, ⑥, ⑦ départ et plans, ✍) : en mode Texte, une seule zone modifiable comme avant, envoyée telle quelle au modèle ; retour aux catégories sans perte (texte inchangé : cases gardées ; modifié : texte libre ; étiqueté : rangé) ; mode gardé par zone (prompts\mode_saisie.json) ; pas de rangement automatique dans ✍ en mode Texte (version 2026.12.22-4) |
| 2026-12-23 | — | Flèches ← → sous le 🗑 de l'aperçu (② à ⑥) : parcourir les essais du dossier de sortie, du plus récent au plus ancien et retour ; ✕ et 🗑 agissent sur le fichier chargé ; chaque onglet ne voit que ses essais ; correctif : rendu d'aperçu en attente après un vidage (version 2026.12.23-1) |
| 2026-12-23 | — | Correctif : en mode ¶ Texte, « Remplacer le prompt » (✨ Corriger pour Chroma/Wan, 🔁 Améliorer) et les prompts reçus d'un autre onglet, de ✍ ou d'un prompt enregistré n'étaient pas écrits dans la zone ; ils le sont, Ctrl+Z rend l'ancien en une fois (version 2026.12.23-2) |
| 2026-12-23 | — | 🗑 sur un essai chargé par ← → : l'essai voisin encore présent s'affiche (sens du dernier clic, sinon l'autre côté) au lieu d'un aperçu vide (version 2026.12.23-3) |
| 2026-12-23 | — | Emaki Storyboard : une planche de storyboard (ou une image par plan) devient un film — découpe des cases, photo à la place d'une case, analyse Ollama (titre, coupe ou suite, durée, prompts Chroma et Wan), cases redessinées par Chroma, plans par Wan, avancement global avec temps restant ; fenêtre depuis ⑦ ou Storyboard.bat. ⑦ : coupes dans le moteur des séquences (plan à image propre, blocs indépendants, assemblage sans retrait) (version 2026.12.23-4) |
| 2026-12-23 | — | Storyboard : panneau « ⚙ Réglages » (Wan : steps, CFG, shift, sampler, scheduler, qualité, seed, Wan gardé ; Chroma : steps, CFG, shift, sampler, scheduler), propres au storyboard, au départ ceux de ⑤ et ② ; taille du film enregistrée (version 2026.12.23-5) |
| 2026-12-23 | — | Storyboard, prompts Wan plus fiables : style commun toujours ajouté (le film restait en couleur), champ « Personnages et objets récurrents », consigne d'analyse plus stricte (rien de vague, rien qui n'apparaisse avant son plan, caméra explicite, pas de zoom final sur un visage, plan suivant coupé signalé), réponses mal rangées remises en ordre (action en premier, étiquettes inventées retirées) (version 2026.12.23-6) |
| 2026-12-23 | — | Storyboard : intention par plan (ce que l'auteur veut voir, Ollama s'y tient) et « 📄 Intentions… » (texte « 1 : … ») ; caméra fixe par défaut ; caméra citée une seule fois ; ambiance réduite au ton (le style dit le support) ; prompts plus courts (version 2026.12.23-7) |
| 2026-12-24 | — | Storyboard : plus de négations dans les prompts Wan (consigne + phrases négatives retirées : « does not open » faisait ouvrir la porte) ; « Annuler » immédiat, même pendant le chargement du modèle d'Ollama, et bouton « ⏳ Arrêt en cours… » tout de suite (version 2026.12.24-1) |
| 2026-12-24 | — | Storyboard : une photo n'impose plus la coupe — en coupe, Wan part de la photo ; en suite, Wan part de la fin du plan précédent et la photo sert de référence à Ollama ; la photo s'affiche à la place de la case (version 2026.12.24-2) |
| 2026-12-24 | — | Correctif Storyboard : après « Annuler » (ou à la fin), le bouton restait sur « Arrêt en cours… » et tout restait grisé pendant et après la libération de la mémoire ; boutons rendus à la vraie fin du travail, « Libération de la mémoire… » affiché entre-temps (version 2026.12.24-3) |
| 2026-12-24 | — | 🗑 (② à ⑥) : après la suppression, l'essai précédent par date s'affiche (sinon le plus proche), aussi juste après une génération ou pour une image ouverte d'ailleurs — plus de zone vierge tant qu'il reste un essai ; flèches ← → plus grandes, grasses et en couleur (version 2026.12.24-4) |
| 2026-12-24 | — | Builder d'exe : Construire_exe.bat / construire_exe.py → Emaki.exe (lanceur Windows en C avec icône + modules du projet compilés en .pyc, rien du venv ; démarre le .venv trouvé à côté ou au-dessus) et dist\\Emaki\\ sans aucun .py ; modules : données trouvées à côté de l'exe (version 2026.12.24-5) |
| 2026-12-24 | — | Migration en un clic (Migrer_Emaki.bat, livré dans dist\\Emaki\\) : trouve une installation existante (même ancienne), vérifie la version de Python, sauvegarde, copie Emaki.exe et les données, met le venv à jour, vérifie torch/CUDA, modèles manquants, raccourci sur le Bureau (version 2026.12.24-6) |
| 2026-12-24 | — | Tous les tests sous Git (dossier tests/ : 67 fichiers de tests rapides et d'interface, faux Ollama, rotation.py, garde-fou Windows Tk 8.6.12, contrôle de démarrage) ; chemins relatifs au dépôt, plus aucun chemin propre à la machine (version 2026.12.24-7) |
| 2026-12-24 | — | Le négatif ne passe plus dans le prompt positif : blocs négatifs écrits autrement par Ollama (Prompt IA, correction, amélioration), ligne NEGATIVE collée au prompt Wan du Storyboard et aux plans de ⑦, case [NEGATIVE] ; garde-fou avant Chroma, SDXL, Wan et S2V (bloc retiré et mis dans le négatif, avertissement des termes communs) ; ancrage du constructeur sans « not an illustration » (version 2026.12.24-8) |
| 2026-12-26 | — | Aperçus ② à ⑥ au clavier : flèche droite = →, flèche gauche = ←, Suppr = 🗑 (pas dans les champs de texte ni les listes ; clic sur l'aperçu pour y ramener les touches ; sur la barre des onglets, les flèches parcourent les essais) (version 2026.12.26-1) |
| 2026-12-22 | — | Catégories vérifiées sur toutes les réponses d'Ollama (✍, ✨ Chroma et Wan, 🔁, plans de ⑦, Créer avec Ollama, Adapter) : ⑦ Créer / Adapter rangeait mal les plans écrits « SUBJECT: … » ou « ### SUBJECT » sur plusieurs lignes (la ligne « ### » était prise pour un commentaire) ; étiquettes en MAJUSCULES au milieu d'une ligne (« SUBJECT: … ACTION: … ») reconnues partout ; fil conducteur et sa règle de caméra intacts (version 2026.12.22-3) |
| 2026-12-22 | — | Prompt par catégories : étiquettes écrites autrement par les modèles locaux reconnues (« MEDIUM: … », « **MEDIUM:** », « - Lighting: », « ### MEDIUM ») ; ✍ Prompt IA : réponse sans catégories rangée automatiquement (✂ Répartir) ; ✂ Répartir dans ✍ affiche sa réflexion (si cochée) et sa réponse dans « Réponse du modèle » ; résultat de ✂ renvoyé à l'interface par une file d'attente (version 2026.12.22-2) |
| 2026-12-22 | — | ✍ Prompt IA : la réponse du modèle en direct (réflexion) passe à droite des cases, sur toute la hauteur (elle était écrasée sous les cases) ; zone des cases à hauteur limitée avec défilement ; cases du prompt : hauteur réajustée seulement quand leur texte ou leur largeur change (l'interface pouvait se figer en changeant d'onglet) (version 2026.12.22-1) |
| 2026-12-21 | — | « 🗑 » sous le ✕ de l'aperçu (② ③ ④ ⑤ ⑥) : supprime du disque l'image ou la vidéo générée affichée (avec sa version retouchée ou sans son), après confirmation, dans la Corbeille de Windows ; avertissement si le fichier n'est pas dans un dossier de sortie d'Emaki ou sert de départ dans un autre onglet (version 2026.12.21-3) |
| 2026-12-21 | — | Correctif Windows : Emaki ne démarrait plus (« bad event type or keysym ISO_Left_Tab ») ; Maj+Tab des cases du prompt lié seulement là où la touche existe ; cases grisées aussi par zone["state"] ; vérifié sous Python 3.11 avec les touches de Tk 8.6.12 (version 2026.12.21-2) |
| 2026-12-21 | — | Prompt par catégories partout (②, ④, ⑤, ⑥, ⑦, ✍) : une case par catégorie dans l'ordre de lecture du modèle (Chroma : genre et plan, disposition, une case par personne, visage, pose, action, corps, vêtements, objets, décor, lumière, caméra, rendu ; Wan : sujet, personnes, action, objets en mouvement, mouvements secondaires, caméra, fin du plan, ambiance), aperçu du texte envoyé au modèle, ✂ Répartir (Ollama range un texte libre), réponses d'Ollama rangées par catégorie (mise en page ajoutée au message), fenêtres ✨ / 🔁 / Créer avec Ollama ligne par catégorie ; forme étiquetée entre onglets, dans les prompts enregistrés et les séquences ; consigne Chroma : action et objets dans l'ordre (version 2026.12.21-1) |
| 2026-12-20 | — | Prompts enregistrés (②, ④, ⑤, ⑥) : bouton ⇅ pour trier la liste par nom ou par date (récents ou anciens d'abord, date affichée dans la liste), tri gardé par onglet (prompts\tri.json) ; Enregistrer et Supprimer deviennent 💾 et 🗑 (avec infobulle) pour laisser la place à la liste (version 2026.12.20-1) |
| 2026-12-19 | — | « Mettre à jour mes consignes » (Préférences › ✍ Prompt IA) : fusion façon WinMerge des consignes personnalisées avec les nouvelles consignes livrées (ta version modifiable à gauche, celle d'Emaki à droite, « ← » par bloc, « Tout prendre sauf conflits », réglages à part), classement à trois voies grâce à l'historique des consignes livrées (historique.json.gz) et à la copie d'origine gardée dans .base, sauvegarde .bak et retour arrière (version 2026.12.19-6) |
| 2026-12-19 | — | Ollama déchargé avant chaque génération (② Chroma, ⑤ I2V, ⑥ Son → Vidéo, ⑦ Séquence et son image de départ) : modèle gardé chargé ou ouvert dans Ollama Desktop, Ollama local seulement, noté dans le journal. Consigne Chroma : règles de composition tirées d'une série de calibration (sujet décentré, bras décrits par leur action, ce qui sort du cadre, orientation vue de l'appareil, tailles différentes, dos à dos, groupe en pied ; négatifs bords noirs et fond coupé), aussi pour ✨ Corriger (version 2026.12.19-5) |
| 2026-12-19 | — | Prompt IA (Chroma) : nouvel ordre des instructions : type de plan dès la première phrase (avec le genre et le sujet), visage, pose, corps et nudité en un seul bloc (plus décrit deux fois), vêtements, décor, lumière, caméra et recadrage exact, rendu ; même ordre pour ✨ Corriger et 🔁 Améliorer ; modèles de consignes régénérés (version 2026.12.19-4) |
| 2026-12-19 | — | Ollama : le message « Multimodal data provided, but model does not support multimodal requests » (modèle sans vision) est reconnu : explication claire en français, et la correction pour Wan se refait sans l'image de départ (version 2026.12.19-3) |
| 2026-12-19 | — | ⑦ Séquence : « ↻ Refaire » sous chaque raccord de la bande : refait le plan qui finit sur ce raccord et les suivants, avec d'autres seeds, les plans d'avant gardés ; « ↻ Recréer » sous l'image de départ créée par Chroma (version 2026.12.19-2) |
| 2026-12-19 | — | ⑦ Séquence : fenêtre « Créer avec Ollama » en plein écran (bouton Agrandir de Windows, bouton « ⛶ Plein écran », F11), choix retenu, textes à la largeur de la fenêtre (version 2026.12.19-1) |
| 2026-12-18 | — | ⑦ Séquence : barre d'étapes (Décrire › Image de départ › Adapter › Générer › Vérifier : faites, en cours, à venir ; un clic montre le bouton) et bouton « Étape suivante » (action logique selon l'état) ; fenêtre « Créer avec Ollama » : exemple grisé, menu « Exemples », aide quand la proposition est vide (version 2026.12.18-8) |
| 2026-12-18 | — | ⑦ Séquence : nouvelle fenêtre « ✨ Créer avec Ollama » : 1 · ce qui se passe, 2 · règle de caméra (corrigée pour Wan, « Garder ma version »), 3 · proposition par plans (durée modifiable, ↻ réécrit un seul plan) ou en texte brut, « Affiner » par une instruction, versions ← →, réflexion repliable, « Remplacer et créer l'image » (version 2026.12.18-7) |
| 2026-12-18 | — | ⑦ Séquence : votre règle de caméra (fil conducteur ou description) gardée dans son intention mais corrigée par Ollama si Wan ne peut pas la suivre (mots abstraits, caméra fixe pendant un déplacement, coupes, mouvements rapides, taille de plan vague), corrections expliquées dans les notes « ⚠ Caméra : » (version 2026.12.18-6) |
| 2026-12-18 | — | ⑦ Séquence : fil conducteur mis à jour par « ✨ Créer avec Ollama » (fil actuel repris et complété) avec une règle de caméra « Caméra : … » appliquée à chaque plan ; consignes decoupage, adaptation et sequence : garder le personnage dans le cadre (caméra qui accompagne, position de fin dans l'image) (version 2026.12.18-5) |
| 2026-12-18 | — | ⑦ Séquence : réflexion du modèle affichée en direct dans « ✨ Créer avec Ollama… » et « 🔁 Adapter les plans… » (agrandir/réduire, nombre de mots) (version 2026.12.18-4) |
| 2026-12-18 | — | ⑦ Séquence : couleurs aux raccords recalées sur l'image de départ (dérive de saturation, contraste et teinte corrigée plan après plan ; complet, léger ou aucun) (version 2026.12.18-3) |
| 2026-12-18 | — | ⑦ Séquence : « ✨ Créer avec Ollama… » (une description devient prompt de départ, fil conducteur et plans avec durées, à relire avant de remplacer ; consigne decoupage.json) et « 🔁 Adapter les plans à l'image de départ… » (plans relus d'après la vraie image ; adaptation.json) (version 2026.12.18-2) |
| 2026-12-18 | — | ⑦ Séquence : modèles Wan gardés en mémoire d'un plan à l'autre (chargés au plan 1, rangés dans la RAM entre deux plans, GPU libre pour Ollama, rendus à la fin) ; option dans la carte « Seed et réglages vidéo » et les Préférences (version 2026.12.18-1) |
| 2026-12-17 | — | ⑦ Séquence : départ par une image ou par un prompt (image créée par Chroma avec les réglages de ②, format au choix, « 🎨 Créer l'image de départ » ou créée avant le plan 1) ; ligne « Départ : » dans le fichier texte (version 2026.12.17-3) |
| 2026-12-17 | — | ⑦ Séquence : plans enregistrés et rechargés en texte simple (« 1 (5,1 s) : phrase », « 2 (3 s) : phrase »… : durée facultative en secondes ou en images, fil conducteur), plans.txt tenu à jour dans le dossier de la séquence (version 2026.12.17-2) |
| 2026-12-17 | — | Onglet ⑦ Séquence : plusieurs clips Wan enchaînés, chaque plan partant de la dernière image du précédent, un prompt et une durée par plan, amélioration facultative par Ollama (à la demande ou juste avant chaque plan, consigne sequence.json), dossier par séquence, reprise, assemblage sans image en double (version 2026.12.17-1) |
| 2026-12-16 | — | Ollama arrêté : lancé automatiquement à la première demande (Écrire, Corriger, Améliorer), attente de sa réponse, messages clairs s'il est introuvable (version 2026.12.16-5) |
| 2026-12-16 | — | Fenêtre de correction (② ④ ⑤ ⑥) : prompt de gauche modifiable, corrigé à nouveau par ↻ Recommencer ou Ctrl+Entrée (version 2026.12.16-4) |
| 2026-12-16 | — | ✨ Corriger pour Chroma (② ④) écrit aussi le négatif propre à l'image à chaque correction, sans répéter le négatif générique ; consigne dédiée negatif_specifique.json (version 2026.12.16-3) |
| 2026-12-16 | — | Fenêtres centrées sur l'écran : préférences, dialogues, Corriger, Améliorer, lecture du prompt, influence des mots, éditeurs de masque et de collage, référence, export des données (version 2026.12.16-2) |
| 2026-12-16 | — | Fenêtre ⚙ Préférences façon PyCharm (Général + une page par onglet, recherche, Appliquer / OK / Annuler, valeurs par défaut) : chemins des modèles, vitesse, Ollama, thème… sortis des onglets ; roue dentée ⚙ dans chaque onglet, Ctrl+, (version 2026.12.16-1) |
| 2026-12-15 | — | ② et ④ : prompt négatif en deux champs, celui de l'image et un négatif générique (corps, mains, visage) gardé d'une image à l'autre, fusionnés sans doublon à la génération (version 2026.12.15-2) |
| 2026-12-15 | — | ④ collage : outil ⌗ Torsion façon Photoshop (grille 2 × 2 à 6 × 6, points et cases à glisser) à la place du pinceau « Déformer » ; correctif : la partie calée n'arrive plus tournée d'un quart de tour quand les deux portions ont des proportions opposées (version 2026.12.15-1) |
| 2026-12-14 | — | ② et ④ : fenêtre « 🔁 Améliorer d'après l'image » (écarts image / prompt, prompt et négatif réécrits, relance au même seed, amelioration.json) (version 2026.12.14-1) |

## Préversion locale (29 septembre → 9 octobre 2026)

Commits de la préversion, du plus ancien au plus récent, tels qu'écrits à l'époque. Les numéros d'onglets
sont ceux de l'époque : ils ont changé depuis (aujourd'hui ① Constructeur, ② Texte → Image, ③ Face swap,
④ Image → Image, ⑤ Image → Vidéo, ⑥ Son → Vidéo). Tous co-écrits avec Claude Code (Claude Opus 5.5).

### 2026-09-29 21:53 — Emaki : T2I Chroma + I2V Wan 2.2 en local, sans ComfyUI

`9277468` · `.gitignore` (ajouté), `Emaki.bat` (ajouté), `chroma_t2i.py` (ajouté), `gui.py` (ajouté), `gui_app.py` (ajouté), `i2v.py` (ajouté), `requirements.txt` (ajouté), `wan_aio.py` (ajouté), `wan_fast.py` (ajouté)

Application ttk (splash animé, deux onglets, réglages mémorisés) :
- Texte -> Image avec Chroma (GGUF ou safetensors ComfyUI), texte réduit
  aux tokens utiles, attention sans le masque flottant de diffusers,
  option anti-saturation (APG) et préréglage « Rendu naturel ».
- Image -> Vidéo avec les checkpoints Wan 2.2 Rapid AIO (I2V et MEGA/VACE),
  export H.264 NVENC.

Performances sur 8 Go de VRAM : poids lus en mmap et préchargés pendant le
calcul (mémoire épinglée, streams CUDA), blocs résidents, SageAttention,
opérations Wan fusionnées via torch.compile, caches prompt/image, VAE sans
tuiles quand la VRAM suffit. Annulation de la génération en cours.

### 2026-09-29 22:00 — Lancement silencieux : plus de consoles qui clignotent

`6557890` · `.gitignore` (modifié), `gui.py` (modifié)

Sans console (pythonw.exe), chaque outil lancé par Triton / torch.compile
(ptxas.exe, compilateur C) ouvrait une fenêtre Windows Terminal : 12 fenêtres
mesurées pendant une compilation. Les sous-programmes démarrent désormais
avec CREATE_NO_WINDOW (0 fenêtre), et les fenêtres d'erreur système des
sous-programmes sont désactivées (l'échec remonte comme une erreur gérée).

### 2026-09-30 07:14 — Prompts : bibliothèque, reprise T2I -> I2V et mouvements de caméra

`19c39d3` · `.gitignore` (modifié), `gui_app.py` (modifié), `prompts_lib.py` (ajouté)

- Bibliothèque de prompts par onglet (prompts/t2i.json, prompts/i2v.json) :
  charger depuis la liste, enregistrer sous un nom, supprimer.
- Onglet vidéo : bouton pour reprendre le prompt de l'onglet Texte -> Image.
- Onglet vidéo : 16 mouvements de caméra x 3 vitesses, ajoutés au prompt
  sous forme de phrase anglaise (mieux comprise par Wan), sans doublon.
- Le dossier prompts/ (données personnelles) est exclu de git.

### 2026-09-30 07:50 — Retouche avant envoi, envoi du prompt et presets d'actions I2V

`f75d1c2` · `gui_app.py` (modifié), `image_adjust.py` (ajouté), `prompts_lib.py` (modifié)

- Onglet Texte -> Image : retouche de l'image (luminosité, contraste, gamma,
  saturation) avec aperçu en direct ; à l'envoi vers la vidéo, une copie
  _retouche.png pleine résolution est créée (métadonnées conservées),
  l'original n'est jamais modifié.
- Envoi du prompt vers l'onglet vidéo : case « avec le prompt » près du
  bouton d'envoi, et bouton pour envoyer le prompt seul.
- Onglet vidéo : 12 presets « Action du personnage » (texte anglais accordé
  au sujet choisi), avec proposition d'allonger la vidéo pour les actions
  enchaînées.

### 2026-09-30 20:25 — Thème sombre (par défaut) / clair et infobulles des listes déroulantes

`5badff0` · `gui.py` (modifié), `gui_app.py` (modifié)

- Deux palettes complètes (sombre par défaut, clair), bascule en direct par
  un bouton dans l'en-tête, choix mémorisé ; le splash suit le thème.
  Plus aucune couleur écrite en dur dans l'interface.
- Infobulle sur toutes les listes déroulantes : valeur complète, et texte
  anglais ajouté au prompt pour les actions et mouvements de caméra.
- Listes déroulantes élargies au plus long choix à l'ouverture.

### 2026-09-30 20:40 — Samplers et schedulers de ComfyUI dans les deux onglets

`6fa4ced` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié), `i2v.py` (modifié), `requirements.txt` (modifié), `samplers.py` (ajouté), `wan_aio.py` (modifié)

- Nouveau module samplers.py, repris de ComfyUI 0.28 pour les modèles
  flow : samplers euler, euler_ancestral (version RF), heun, ipndm,
  dpmpp_2m, dpmpp_sde (bruit brownien via torchsde) ; schedulers beta,
  simple, normal, sgm_uniform, karras, exponential.
- Wan et Chroma passent par ce module ; listes Sampler et Scheduler dans
  les deux onglets, avec infobulles (combinaisons recommandées par version,
  avertissement karras/exponential sur les modèles flow).
- Défauts inchangés ; l'ancien nom « euler_a » est converti automatiquement.
- requirements : torchsde.

### 2026-09-30 21:14 — Constructeur de prompt (onglet 1), colonne redimensionnable, thème anthracite

`e6ee835` · `gui.py` (modifié), `gui_app.py` (modifié), `prompt_builder.py` (ajouté), `prompt_builder_data.json` (ajouté)

- Nouvel onglet ① Constructeur de prompt : portage de chroma-prompt-builder.html
  (listes, risque anatomique, contraste, remarques, Simplifier / Aplatir /
  Aléatoire, profils, entrées personnalisées, import / export, JSON), envoi du
  prompt vers ② Texte → Image. Logique vérifiée identique au JS d'origine.
- Profils et options dans prompts/builder.json (non suivi).
- Onglets renumérotés : ② Texte → Image, ③ Image → Vidéo.
- Colonne de gauche redimensionnable à la souris (largeur mémorisée).
- Thème sombre gris anthracite.

### 2026-10-01 07:39 — I2V : step 1 aussi rapide que les suivants, étape texte débloquée

`d05b988` · `i2v.py` (modifié), `wan_aio.py` (modifié)

- Préchargement des blocs dès le premier passage (ordre d'exécution connu :
  blocs VACE puis blocs principaux), premier bloc chargé avant le step 1 ;
  une anticipation erronée est abandonnée et l'ordre réel la remplace.
- Lecture anticipée du transformer en arrière-plan (lecture séquentielle +
  rattachement des pages de la projection mémoire), lancée seulement après
  l'étape texte pour ne pas lui disputer le disque, limitée aux plages
  réelles du transformer dans le fichier.
- Mesures (v10 sur disque USB, cache vide) : étape texte 67 s -> 25 s ;
  step 1 à froid 21 s -> 14 s.

### 2026-10-01 07:39 — Aperçu vidéo : mode ping-pong en plus de la boucle

`b1d10fc` · `gui_app.py` (modifié)

### 2026-10-01 18:37 — Constructeur de prompt : heroic fantasy, équipement détaillé ; plein écran de l'aperçu T2I

`b954ce9` · `gui_app.py` (modifié), `prompt_builder.py` (modifié), `prompt_builder_extra.json` (ajouté)

- prompt_builder_extra.json (fusionné aux listes d'origine) : personnages de
  heroic fantasy (style Kratos, Soulcalibur…), armures et tenues minimales,
  coiffures, barbes, poses de combat, lieux (arène, forêt, village, cascade…).
- Sous-onglet Équipement : tête, épaules, bras, pieds, cape, arme, état ;
  préréglages de tenue en un clic ; pièces hors cadre non décrites ;
  remarques, Simplifier et Aplatir adaptés ; Aléatoire garde l'équipement.
- Comportement d'origine inchangé (identique au JS sur 2 x 3000 scènes).
- Onglet ② : double-clic sur l'aperçu = plein écran (pleine résolution,
  retouches comprises) ; Échap, double-clic ou clic droit pour fermer.

### 2026-10-02 13:10 — Plein écran vidéo, militaires, physique réglable, préréglages de rendu

`c0c1f82` · `gui_app.py` (modifié), `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Onglet ③ : double-clic sur la vidéo = plein écran synchronisé avec le
  lecteur (boucle, ping-pong), Espace lecture/pause, flèches image par image ;
  frames agrandies d'avance en arrière-plan, cadence du lecteur tenue.
- Constructeur : personnages militaires (US Marine, infanterie, commando,
  marin, instructeur), uniformes et camouflages, emplacement Gilet / harnais,
  lieux et poses militaires, 7 préréglages de tenue ; un préréglage vide les
  emplacements qu'il ne cite pas.
- Physique réglable à part (taille, carrure, musculature, masse grasse,
  pilosité), conservé par les préréglages et Aléatoire ; personnage
  « Homme (physique réglé à part) » ; remarques sur les contradictions.
- Préréglages de rendu (sous-onglet Photographie) : photo smartphone en pied
  (salle de lutte, gymnase, lieu conservé), documentaire, studio, film ;
  cadrage « En pied », lumière de gymnase, couleurs de smartphone, lieux.
- Comportement d'origine inchangé (identique au JS sur 2 x 3000 scènes).

### 2026-10-02 13:18 — Rendu smartphone : lumière LED neutre, décor moins jaune

`f4b9125` · `prompt_builder_extra.json` (modifié)

Lumière de gymnase en blanc neutre, balance des blancs neutre précisée,
tapis de lutte à cercles blancs (un seul anneau jaune), parquet clair.
Mesuré sur 4 images (même seed) : pixels jaune vif divisés par 2 à 10,
dominante des blancs réduite sauf sur un cas.

### 2026-10-02 13:20 — Retouche : température, teinte et blancs neutres automatiques

`797e532` · `gui_app.py` (modifié), `image_adjust.py` (modifié)

- image_adjust : balance des blancs (gains par canal, appliquée en premier),
  mesure de la dominante sur les zones claires et peu saturées, correction
  automatique affinée en 3 passes (dominante résiduelle < 1,5 sur 8 images).
- Onglet ② : curseurs Température et Teinte, bouton « Blancs neutres auto » ;
  la correction s'applique à l'aperçu, au plein écran, à l'image enregistrée
  (métadonnée « retouche ») et à l'image envoyée vers la vidéo.

### 2026-10-02 14:18 — Physique réglé : adjectifs dans la phrase du sujet, morphologie réduite au rôle

`fe671b5` · `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Le physique (taille, carrure, musculature, masse grasse) s'écrit aussi en
  adjectifs devant le personnage (« a short, stocky, heavily muscled and
  chubby navy sailor … and a rounded belly ») : mesuré sur images, sans cela
  le modèle ignorait ventre et carrure. Phrases détaillées ensuite, une par
  élément.
- Quand le physique décrit le corps, la morphologie se réduit au rôle
  (morphoRole) : plus de double description contradictoire. La taille seule
  garde la description complète.
- Tailles formulées en proportions ; remarques : taille peu lisible seule,
  photo « sur le vif » + pose réglementaire ; état « poussiéreux » formulé
  pour tous les vêtements.
- Comportement d'origine inchangé (identique au JS sur 2 x 3000 scènes).

### 2026-10-02 19:31 — Onglet ③ Image → Image (dessin → photo) ; aperçus agrandis

`8dd53bc` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié)

- chroma_t2i : image → image (init_image, denoise) : image encodée par le VAE,
  bruit partiel x = σ·bruit + (1−σ)·image, planning de steps / force dont on
  garde les derniers (comme ComfyUI) ; fit_init_size garde le format.
- Onglet ③ Image → Image (sous-classe de l'onglet ②, mêmes modèles) : image
  de départ, force de transformation (repères : 0,85-0,9 pour crayon / noir
  et blanc), taille au format du dessin, prompt « dessin → photo », voir
  l'original, retouche et envoi vers la vidéo ; réglages recommandés
  réappliqués quand le modèle change (Flash ↔ HD). Vidéo renumérotée ④.
- Progression repliable (détails à la demande, dépliés en cas d'erreur) :
  aperçus +88 % de hauteur (②, ③), +72 % (④) en 1920×1200.

### 2026-10-02 20:07 — Image → Image : force exacte, colorisation, modèle au choix

`aeb0d31` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié)

- Force = part de bruit exacte au départ (planning ramené à [force, 0]) :
  avec le scheduler beta, l'ancienne méthode ComfyUI donnait 0,96 de bruit
  réel pour 0,85 affiché, d'où une personne réinventée. Force enregistrée
  avec l'ancien calcul ignorée.
- Colorisation des dessins noir et blanc (teintes de peau) avant
  transformation, cochée d'office pour une image sans couleur : mesuré avec
  Chroma HD, photo ressemblante dès 0,88-0,91 (0,94 sans colorisation).
- Force par défaut 0,90 ; repères du curseur recalibrés ; prompt de départ
  sans tournure négative et prompt négatif « anti-dessin » par défaut.
- Transformer au choix dans l'onglet ③ (case « même transformer que ② »
  cochée par défaut), mémorisé.

### 2026-10-02 20:15 — Image → Image : avertissement modèle Flash, colorisation notée ; molette

`af5dc11` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié)

- Onglet ③ : avertissement quand le transformer est un modèle Flash (sans CFG,
  le négatif anti-dessin est sans effet, le crayon reste crayonné), avec la
  marche à suivre pour choisir Chroma HD.
- La colorisation est enregistrée dans les métadonnées de l'image.
- Molette au-dessus d'une liste déroulante ouverte : plus d'exception
  (KeyError « popdown »).

### 2026-10-02 20:20 — Image → Image : prompt par défaut sans « same person », négatif anti-diptyque

`52ad8c4` · `gui_app.py` (modifié)

« A real photograph of the same person in the same pose » est une tournure
de légende avant/après : à forte force, Chroma HD en a fait un diptyque
(deux visages, couture au milieu). Prompt par défaut reformulé (une seule
image continue), négatif complété (split image, diptych, side by side…),
et le bouton « Prompt dessin → photo » remplit aussi le négatif.

### 2026-10-02 20:20 — Image → Image : le bouton « Prompt dessin → photo » remplit aussi le négatif anti-dessin

`d062108` · `gui_app.py` (modifié)

### 2026-10-02 22:21 — Image → Image : retouche par zone avec éditeur de masque

`35dfb90` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié), `mask_editor.py` (ajouté)

- chroma_t2i : masque (blanc = zone redessinée) ; à chaque step, hors du
  masque, l'image d'origine bruitée au niveau du step remplace l'état
  courant (le modèle voit toute l'image et raccorde la zone), masque adouci
  (fondu en px) ; après décodage, pixels d'origine exacts hors de la zone.
  Mesuré : écart moyen 0,11 / 255 hors du masque.
- mask_editor.py : zoom à la molette centré sur la souris, déplacement de la
  vue, pinceau, gomme, polygone, baguette magique (sur image adoucie, trous
  bouchés), modes ajouter / retirer (Maj / Ctrl), annuler, inverser,
  agrandir / réduire, boucher les trous, fondu des bords.
- Onglet ③ : bouton Masque, masque rouge sur la vignette, force passée à
  0,95 à la création d'un masque, masque enregistré (dossier masques) et
  rechargé, « Repartir du dernier résultat » pour enchaîner les retouches.

### 2026-10-03 07:49 — Couleur du bas, vêtements en tête du prompt, taille du texte des prompts

`b23cfdb` · `gui_app.py` (modifié), `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Constructeur : liste « Couleur du bas » (même palette que le haut, blanc et
  noir formulés plus fermement) ; chaque bas sait quel mot de couleur
  remplacer ; couleur choisie -> vêtements placés juste après le sujet (le
  modèle suit surtout le début du prompt). Remarque quand le prompt cite 4
  couleurs ou plus (le modèle les échange d'un objet à l'autre).
  Comportement d'origine inchangé (identique au JS).
- Onglets ②, ③, ④ : boutons A− / A+ dans la carte Prompt et Ctrl + molette
  sur un prompt ; une police partagée par tous les prompts, mémorisée.

### 2026-10-03 07:51 — Physique : ventre, poitrine, bras, cuisses et cou réglables à part ; taille des prompts mémorisée

`601dc82` · `gui_app.py` (modifié), `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Masse grasse ne décrit plus de ventre (« Enrobé » = graisse et taille
  large) ; nouvelles listes Ventre, Poitrine / pectoraux, Bras, Cuisses /
  jambes, Cou, avec adjectifs dans la phrase du sujet (pot-bellied,
  barrel-chested, bull-necked) ; zones hors cadre non décrites ; remarques
  ventre plat + gros, gros ventre + corps sec.
- « Lourd, gros ventre » renommé « Lourd » : anciens profils convertis en
  « Lourd » + « Gros ventre rond » (règles de migration du fichier d'ajouts).
- Taille du texte des prompts réellement mémorisée (l'objet police était
  libéré, ce qui supprimait la police nommée).

### 2026-10-03 08:12 — Onglet ⑤ Face swap (InsightFace + inswapper + GFPGAN), inspiré de face_swap/

`5481d65` · `.gitignore` (modifié), `face_swap_engine.py` (ajouté), `gfpgan_arch.py` (ajouté), `gui_app.py` (modifié), `requirements.txt` (modifié)

- face_swap_engine.py : détection SCRFD et empreinte ArcFace (buffalo_l),
  inswapper_128, recollage adouci, restauration GFPGAN v1.4 dosable, accord
  de la couleur de peau, mesure de ressemblance ; étapes d'InsightFace
  réécrites (le paquet compilé pour NumPy 1.x ne marche pas avec NumPy 2).
- gfpgan_arch.py : réseau GFPGAN « clean » repris de gfpgan 1.3.8 (Apache-2.0)
  sans basicsr.
- Onglet ⑤ : source / cible (dernière image de ② ou de ③), visages numérotés,
  réglages, modèles du dossier face_swap, envoi vers ④ Image → Vidéo et
  vers ③ Image → Image ; VRAM rendue entre face swap et Chroma / Wan.
- Dépendances (venv d'Emaki seulement) : onnxruntime-gpu 1.22 (CUDA 12),
  onnx, opencv-python-headless ; dossier face_swap/ ignoré par git.

### 2026-10-03 08:17 — Face swap en 3e onglet (③), Image → Image en ④, Image → Vidéo en ⑤ ; aperçu : pas de rafraîchissement après fermeture

`c82432a` · `face_swap_engine.py` (modifié), `gui_app.py` (modifié), `prompt_builder.py` (modifié)

### 2026-10-03 08:22 — Texte → Image : aperçu de l'image à chaque step

`05f8483` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié)

- chroma_t2i : option preview ; à la fin de chaque step, la prédiction de
  l'image finale (x0) est convertie en couleurs par une projection linéaire
  latent -> RVB (16 x 3 + biais), ajustée sur 33 images encodées par le VAE
  Flux (corrélation 0,95 sur des images de contrôle) ; résolution 1/8,
  sans coût notable. Événement status type « preview ».
- Onglets ② et ④ : case « Aperçu de l'image à chaque step » (cochée par
  défaut, mémorisée) ; l'aperçu s'affiche avec « step i / n », l'image nette
  le remplace à la fin ; annulation / erreur : l'image précédente revient.

### 2026-10-03 08:42 — Aperçu net à chaque step (vrai décodage VAE) et « Revoir les steps »

`2763253` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié)

- Aperçu à chaque step : Aucun / Rapide (approché) / Net (par défaut) ; le
  mode Net décode la prédiction de chaque step avec le VAE, en demi-taille
  au-delà de ~800 000 px (en pleine taille pendant le sampling le VAE manque
  de VRAM : 6-8 s par step ; demi-taille : 0,1 s). Coût mesuré : +3 s sur
  une génération 1024 px de 12 steps. Repli automatique sur l'aperçu rapide
  en cas de mémoire insuffisante.
- Réglette « Revoir les steps » sous l'aperçu après la génération (dernière
  position = image finale), pour juger le nombre de steps utile.

### 2026-10-03 19:58 — Vidéo : consignes de mouvement en tête du prompt ; compteur de tokens

`3305e5b` · `gui_app.py` (modifié)

Régression : les prompts envoyés de ② vers la vidéo, allongés par les ajouts
du constructeur, repoussaient l'action ajoutée en fin de prompt au-delà des
512 tokens lus par l'encodeur UMT5 de Wan (consigne « se retourne » au token
515 : jamais vue). Les actions et mouvements de caméra sont désormais placés
en tête du prompt vidéo.

Compteur de tokens sous les prompts (②, ④ : tokenizer T5 de Chroma ;
⑤ : UMT5 de Wan), en rouge au-delà de 512 avec le dernier mot lu ;
tokenizer chargé en arrière-plan sans toucher à l'interface depuis ce fil.

### 2026-10-03 20:09 — Prompts de plus de 512 tokens lus en entier (Wan et Chroma), comme ComfyUI

`a12d84e` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié), `wan_aio.py` (modifié), `wan_fast.py` (modifié)

- wan_aio.encode_prompt : complété jusqu'à 512 tokens comme avant (identique
  au bit près pour un prompt court), mais plus de coupure au-delà.
- chroma_t2i : longueur commune prompt / négatif, au moins 512, sans coupure.
- wan_fast : le contexte [image CLIP | texte] des modèles I2V est séparé avec
  la vraie taille de l'image (257 jetons) ; diffusers supposait un texte de
  512 tokens exactement (faux au-delà). Vérifié : 868 = 257 + 611, vidéo v10
  générée avec un prompt de 611 tokens.
- Compteur : au-delà de 512, avertissement (lu, mais au-delà de la longueur
  d'entraînement) au lieu de « ignoré ».

### 2026-10-04 10:51 — Constructeur : liste « Mains », plus de strap ni de mains écartées tirés au hasard

`8a334e5` · `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Les cases « Doigts strappés » et « Mains écartées » étaient tirées au
  hasard (1 fois sur 2) dans l'état de départ et par « Aléatoire » (repris du
  fichier HTML) : décochées par défaut désormais.
- Liste « Mains » (Pose & tenue) : nues et détendues, poings serrés, dans les
  poches, derrière le dos, pouces dans la ceinture, bandages de boxe, gants
  de musculation, tenant une serviette / une bouteille / un ballon ; non
  décrite hors cadre ; remarques (pose qui place déjà les mains, poches sur
  un sous-vêtement, mains cachées + mains écartées).
- Comportement d'origine inchangé (identique au JS).

### 2026-10-04 10:54 — Douche : action vidéo « se lave / se frotte le corps », pose, lieu et état dans le constructeur

`ef6ee83` · `prompt_builder_extra.json` (modifié), `prompts_lib.py` (modifié)

- Actions vidéo : « Se lave sous la douche (se frotte le corps) » et « Se
  sèche avec une serviette ».
- Constructeur (image) : pose « Se lave sous la douche (se frotte le
  torse) », lieu « Douches du vestiaire », état « Mouillé, mousse de savon »
  (reflets : remarque de contraste) ; la pose occupe les mains.

### 2026-10-04 12:15 — Préréglages « Photo smartphone » : couleurs naturelles au lieu de vives

`47d3a71` · `prompt_builder_extra.json` (modifié)

Le préréglage demandait lui-même « vivid saturated smartphone colours,
punchy blues » et « crisp detail, vivid colours » : images trop saturées,
surtout avec Flash (sans CFG). Nouvelle colorimétrie « Couleurs naturelles
de téléphone » (balance neutre, saturation légèrement retenue), rendu
« photo de téléphone non retouchée », contraste doux. L'entrée « Couleurs
vives de smartphone » reste disponible dans la liste.

### 2026-10-04 12:21 — Constructeur : contradictions corrigées et signalées

`eb32296` · `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- « Masse grasse » Sec / Normal ne décrivent plus le ventre (doublon
  contradictoire avec la liste Ventre : « slightly soft stomach » + « flat
  stomach »).
- Remarques : pose de douche avec un état sec (« clean and dry ») ;
  colorimétrie vive avec un contraste plat / mat.

### 2026-10-06 08:34 — Constructeur : préréglages « Nu sous la douche », personnage nettement adulte

`a72edf6` · `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Bas « Nu (aucun vêtement) » : anatomie masculine adulte décrite de façon
  réaliste et non sexuelle (sinon le modèle rend un nu « en poupée »).
- Poses « Se rince sous le jet, tête en arrière », « Se savonne les bras »,
  « Appuyé au mur de la douche » ; état « Mouillé, ruisselant » ; lieux
  douche à l'italienne, douche extérieure, douches de caserne, douche
  industrielle rouillée.
- 5 préréglages « Nu… » : torse nu, nu, pieds nus, équipement retiré ; âge
  relevé à la trentaine s'il était plus jeune (valeur « ≥ » des préréglages).
- Personnage nu : phrase « clearly a grown adult man », négatif proposé
  (Builder.negative) avec exclusion de tout air juvénile et de l'anatomie
  lissée ; remarques si âge en vingtaine ou haut porté avec « Nu ».
- « Au hasard » ne tire jamais de personnage nu.
- Remarque peau mouillée : « Pluie » -> « Peau mouillée (pluie, douche) ».

### 2026-10-06 08:34 — Image → Image : affinage SDXL, envoi depuis ②, steps selon la force

`5713022` · `chroma_t2i.py` (modifié), `gui_app.py` (modifié), `sdxl_i2i.py` (ajouté)

- Checkpoints SDXL (Juggernaut, Lustify, BadBoysPhoto…) utilisables dans ④
  (sdxl_i2i.py, configs locales models/sdxl-base) : pipeline image → image
  diffusers, DPM++ 2M Karras, Chroma libéré avant, SDXL gardé en RAM et
  libéré avant une vidéo. Réglages auto (30 steps, CFG 5, force 0,3),
  réglages propres à Chroma grisés, indications de force propres à SDXL,
  « Rendu naturel » adapté. Modèles d'inpainting SDXL refusés clairement.
- Prompt SDXL de longueur quelconque : morceaux de 75 tokens coupés aux
  virgules / points et mis bout à bout (comme ComfyUI) ; identique à
  diffusers pour un prompt court. Compteur de tokens en morceaux.
- Modèle non Chroma choisi comme transformer : message clair au lieu de
  l'IndexError de diffusers (lecture de l'en-tête seulement).
- ② : bouton « Vers ④ Image → Image » (image retouchée comprise, prompt
  avec « avec le prompt ») ; dans ④ « Reprendre comme départ ».
- ④ Chroma : steps réduits selon la force (le planning ne couvre que cette
  part du débruitage), recalculés tant qu'on ne les modifie pas à la main.
- Constructeur : négatif envoyé selon la scène (Builder.negative).

### 2026-10-09 13:04 — Constructeur : rendus « anime » et « 3D de film d'animation (Disney / Pixar) »

`2ba2ab8` · `prompt_builder.py` (modifié), `prompt_builder_extra.json` (modifié)

- Types d'image « Illustration anime » et « Rendu 3D de film d'animation » et
  préréglages de rendu associés.
- Rendu stylisé : ni objectif, ni texture de peau, ni phrase de réalisme, ni
  traitement photo, ni ancrage « vraie photographie » (qui ramèneraient vers
  la photo) ; phrase de rendu propre au style et négatif propre au style (le
  négatif minimal repousse justement dessin et 3D), partie « adulte » gardée
  pour un personnage nu.
- « Au hasard » ne tire pas de rendu stylisé ; pas de remarque « smartphone »
  en rendu stylisé.
- Scènes photo inchangées (300 scènes comparées : prompt, remarques, négatif).

### 2026-10-09 13:04 — Assistant de description, lecteur vidéo (ralenti, boucle A-B), actions vidéo modifiables

`2fcb29f` · `gui_app.py` (modifié), `prompts_lib.py` (modifié)

- Assistant pas à pas (① et ②) : style, personnage, physique, tenue, action,
  lieu, récapitulatif avec le prompt ; sur une copie de la scène, préréglages
  en point de départ, appliqué au constructeur ou envoyé directement vers ②.
- Lecteur vidéo : vitesse ×1 à ×0,1 et boucle entre deux repères A et B
  (boucle et ping-pong dans l'intervalle, touches A / B en plein écran).
- Actions vidéo : demi-tours « reste de dos » dérivés de « Marche vers la
  caméra, se retourne et repart » (les demi-tours « sur place » ne se
  retournaient pas ou faisaient du morphing) ; éditeur des actions (modifier,
  rétablir l'original, ajouter, supprimer) dans prompts/actions.json.
- Action qui finit de dos : propose de retirer « He faces the camera
  directly » et l'anatomie vue de face, que le modèle essaie sinon de
  montrer pendant le demi-tour.

### 2026-10-09 14:52 — Assistant : textes propres à l'image, envoi et génération, envois vers ② fiabilisés

`16ea5d4` · `gui_app.py` (modifié), `prompt_builder.py` (modifié)

- Assistant : « … » à droite de chaque liste change le texte anglais du
  choix pour cette image seulement (état « overrides » de la scène) ; listes
  et préréglages inchangés. Gardé avec la scène et les profils, signalé
  « texte modifié », « ↺ » par liste et « Rétablir les textes initiaux » au
  récapitulatif ; un autre choix repart de son propre texte.
- Dernière étape : « Envoyer dans le prompt de ② » et « Envoyer et générer
  l'image » (sans annuler un rendu en cours).
- Constructeur : une morphologie au texte modifié (✎ ou assistant) est
  utilisée telle quelle, sans réduction au rôle ni au cadrage serré.
- Envoi vers ② / ④ / vidéo : question de remplacement rattachée à la
  fenêtre d'Emaki (elle pouvait s'ouvrir derrière), message « envoyé » ou
  « non envoyé » dans le constructeur, zone de prompt ramenée au début.
- Scènes sans texte modifié : prompt et remarques identiques (300 scènes).
