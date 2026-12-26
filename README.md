# Emaki 絵巻

**Texte → Image → Vidéo (et Son → Vidéo), 100 % local, sans ComfyUI.**

Emaki est une application de bureau Windows (Python / Tkinter-ttk) qui enchaîne la génération d'images et
leur animation par IA. Elle réimplémente directement avec PyTorch et diffusers ce que font les workflows
ComfyUI, en lisant les mêmes fichiers de modèles. Aucune requête réseau pendant la génération : le mode hors
ligne de Hugging Face est forcé et la télémétrie désactivée.

Pensée pour une machine modeste : **8 Go de VRAM, 32 Go de RAM** (testée sur RTX 4070).

## Onglets

| | Onglet | Rôle | Modèles |
|---|---|---|---|
| ① | Constructeur de prompt | Construit un prompt Chroma à partir de listes d'options (personnage, morphologie, tenue, armures, équipement, rendu photo). Assistant pas à pas, profils, préréglages (dont des photos d'époque, années 1910 à 1970, et des études de nu artistique masculin), tirage aléatoire, analyse du risque anatomique et du contraste. | — |
| ✍ | Prompt IA | Un modèle de langage local (Ollama, Gemma 4 débridé par défaut) écrit un prompt Chroma complet (prompt, négatif, format) à partir d'une demande en français et, si on veut, d'une photo de référence dont il reprend la pose. Styles inspirés des photographes du nu (Mapplethorpe, Platt Lynes, von Gloeden, Plüschow, Ritts, Freeman). Réponse affichée en direct, historique, envoi vers ② avec le format. | Ollama + `huihui_ai/gemma-4-abliterated:12b-qat` (ou tout modèle de vision) |
| ② | Texte → Image | Génère une image depuis le prompt. Retouches simples (température, teinte, luminosité, contraste, gamma, saturation, correction de dominante). | Chroma1-HD / HD-Flash, T5-XXL, VAE Flux |
| ③ | Face swap | Remplace un ou plusieurs visages : détection SCRFD + ArcFace, inswapper_128, restauration GFPGAN v1.4, fusion douce. Visage à remplacer choisi d'un clic dans l'aperçu ; « Enchaîner » : chaque résultat devient l'image à modifier (visages faits marqués ✓, retour arrière). | InsightFace buffalo_l, inswapper_128, GFPGAN v1.4 |
| ④ | Image → Image | Retransforme une image (ex. dessin → photo) avec Chroma, ou 2e passe « photo » avec un checkpoint SDXL. Retouche par zone avec éditeur de masque (pinceau, gomme, polygone, baguette magique). Détourage automatique, collage d'une partie d'une autre photo, exports en pleine résolution (voir plus bas). | Chroma ou SDXL (Juggernaut XL…) ; détourage : BiRefNet ou ISNet (.onnx) |
| ⑤ | Image → Vidéo | Anime une image, avec préréglages de mouvements de caméra et d'actions. MP4 H.264 via NVENC (repli libx264). | Wan 2.2 I2V Rapid AIO (versions I2V et MEGA/VACE) |
| ⑦ | Séquence | Enchaîne plusieurs clips image → vidéo : le plan 1 part d'une image ou d'un prompt (image créée par Chroma), chaque plan suivant part de la dernière image du plan précédent, puis tout est assemblé en une vidéo. Un prompt et une durée par plan, fil conducteur, amélioration des prompts par Ollama facultative. Voir « Séquence (⑦) ». | ceux de ⑤ (+ Chroma de ② et Ollama, facultatifs) |
| ⑥ | Son → Vidéo | Fait chanter ou parler le personnage d'une image sur un son (chanson, voix) : lèvres et mouvements synchronisés, extrait choisi au dixième de seconde, segments de 5 s enchaînés (mouvement passé repris d'un segment à l'autre), MP4 avec le son. LoRA d'accélération facultatif (lightx2v 4 steps). | Wan 2.2 S2V 14B, wav2vec2 large, UMT5 et VAE (ceux du checkpoint AIO de ⑤) |

Le résultat d'un onglet peut être envoyé vers un autre : prompt → image → face swap → image-à-image → vidéo.

Lecture du prompt (② et ④) : **🔍 Comment le modèle lit ce prompt…** sous le prompt montre les tokens dans
l'ordre de lecture, les éléments (séparés par virgules, points-virgules, points), les caractères ignorés par
l'encodeur (emoji, accolades…), la syntaxe de poids `(mot:1.3)` qui n'existe pas ici, un prompt en français,
le dépassement de 512 tokens. L'option « Lecture du prompt : l'afficher avant chaque génération » ouvre cette
fenêtre à chaque clic sur Générer. L'option « Carte d'influence des mots » (Chroma) mesure pendant la génération
à quels mots chaque zone de l'image a porté attention : ensuite, **🔍 Influence des mots sur cette image…** sous
l'image donne la part de chaque élément ou mot et la carte des zones concernées (enregistrable en PNG).

Correction du prompt (② et ④) : **✨ Corriger pour Chroma…** sous le prompt envoie le prompt tapé au modèle
d'Ollama de l'onglet ✍ Prompt IA (avec sa case Réflexion, « Libérer Chroma » et « Garder le modèle chargé »), qui
le réécrit pour Chroma **sans en changer le sens** : rien d'ajouté ni de retiré à la scène, mots-clés mis en
phrases, détails remis dans l'ordre par catégorie même dans un prompt déjà en phrases (une phrase ajoutée à la fin
rejoint sa catégorie ; en cas de contradiction, la plus récente gagne), traduction en anglais, médium et type de plan en premier,
indices de réalisme pour une photo, poids `(mot:1.2)`,
`masterpiece`, `8k` et noms de photographes retirés ou décrits. Une fenêtre montre l'original et la correction
côte à côte (mots retirés barrés, ajoutés surlignés), la liste des changements et la réflexion en direct ; la
correction reste modifiable. Le prompt de gauche aussi : changé dans la fenêtre (ajout, retrait, précision), il est
corrigé à son tour par **↻ Recommencer** ou **Ctrl+Entrée** (différences recalculées en direct, Ctrl+Z annule). La case **Réflexion (thinking)** de la fenêtre est le même réglage que celle de
l'onglet ✍ (cochée par défaut) ; changée, elle s'applique avec **↻ Recommencer**. **Remplacer le prompt** la place dans le champ (un Ctrl+Z dans le champ rend
l'ancien). **Négatif de l'image** : à chaque correction, le modèle écrit aussi le « Prompt négatif de cette image »
propre au prompt corrigé : ce que Chroma risque de mal faire pour cette image (barbe pour un homme rasé, couleur pour
du noir et blanc, studio et HDR pour une photo de téléphone, personne en trop, autre médium…). Il part du négatif
en place (il garde ce qui s'applique encore) et reçoit le négatif générique de l'onglet pour ne pas le répéter ;
les termes du générique qui resteraient sont retirés. La fenêtre montre le négatif proposé avec l'actuel ; la case
« Remplacer aussi le Prompt négatif de cette image » (cochée) le met dans le champ avec le prompt (Ctrl+Z dans le
champ rend l'ancien) ; le négatif générique ne change jamais. Sans effet à CFG 1 (Chroma Flash). Consigne dédiée :
`negatif_specifique.json` (règles, nombre de termes, `enabled` à false pour ne proposer un négatif que si le champ
est vide, comme avant). Bouton grisé pendant une génération ; Ollama arrêté : lancé tout seul (voir Prompt IA).
Consigne et réglages : `correction.json` (dossier des consignes, voir Prompt IA).
**Le négatif ne passe jamais dans le prompt** : un bloc négatif écrit autrement par Ollama (« Negative prompt: » dans
la ligne, « Négatif : », « ### Negative prompt », « Avoid: », case « [NEGATIVE] »…) est rangé dans le négatif, aussi
dans le Storyboard et les textes de plans de ⑦ (Wan, sans négatif à CFG 1 : ignoré, signalé dans la note) ; juste
avant l'appel à Chroma, SDXL, Wan ou S2V, un bloc négatif resté dans le prompt (copier-coller « NEGATIVE: … ») est
retiré et mis dans le négatif, et le journal signale un terme écrit à la fois dans le prompt et dans le négatif.
Essai en console : `python prompt_ia.py --corriger "homme nu, plage, (masterpiece:1.2)"`.

Améliorer d'après l'image (② et ④) : **🔁 Améliorer d'après l'image…** sous le prompt ouvre une fenêtre avec la
dernière image et le prompt qui l'a produite (lu dans le PNG ; à défaut, celui du champ). Écrivez ce qui ne va pas
(facultatif : « les pieds sont coupés », « la peau fait plastique »), puis **Analyser et améliorer** : le modèle de
l'onglet ✍ (avec vision) compare l'image au prompt, liste les **écarts constatés**, réécrit le prompt pour les
corriger sans changer l'intention (élément ignoré remonté et précisé, cadrage explicite, anatomie décrite, médium
réaffirmé) et ajuste le négatif (CFG > 1), avec des **conseils** si le prompt ne suffit pas (seed, CFG, steps,
masque). **Remplacer et générer** relance (même seed si « Garder le seed » est coché) et la nouvelle image s'affiche
dans la fenêtre pour un nouvel essai. Consigne et réglages : `amelioration.json`.

Même principe pour la vidéo (⑤ et ⑥) : **✨ Corriger pour Wan…** sous le prompt réécrit le prompt pour Wan 2.2,
sans changer l'action. Le prompt décrit alors **le mouvement** plutôt que l'image (déjà donnée par l'image de
départ) : sujet, action dans l'ordre avec vitesse et direction, mouvements secondaires (cheveux, tissu), une
caméra claire, une ou deux actions pour la durée du clip (frames ÷ FPS de ⑤, durée de l'extrait de ⑥). L'image de
départ est envoyée au modèle s'il lit les images (vignette dans la fenêtre) : un prompt qui la contredit (une femme
au lieu d'un homme, un autre décor) est **signalé en orange (⚠)**, pas réécrit. Pour ⑥, les lèvres viennent du son :
la correction décrit l'expression et les gestes qui vont avec le chant ou la parole, valables sur chaque segment de
5 s. Négatif vidéo proposé si le vôtre est vide. Consigne et réglages : `correction_wan.json`. Essai en console :
`python prompt_ia.py --corriger-wan "elle tourne la tête, zoom avant"`.

À **CFG 1** (Wan AIO, Chroma Flash), le négatif n'est pas utilisé par la génération : la correction n'en propose
pas et réécrit les négations du prompt en formulations positives (« pas de flou » → « net, au point », « sans
mouvement de caméra » → « la caméra reste fixe »), car nommer ce qu'on ne veut pas tend à le faire apparaître.
La fenêtre l'indique (« CFG 1 : sans négatif »). Le CFG est lu dans l'onglet au moment de la correction ; cette
règle s'applique aussi avec un `correction.json` ou `correction_wan.json` personnalisé.

Face swap ③ : c'est toujours le plus grand visage de la photo source qui est utilisé. Pour prendre une autre
personne (photo de groupe, visage lointain), **⬚ Sélectionner une zone…** sous la vignette source : la zone
encadrée devient la source (découpée en pleine résolution) ; **⤺ Image entière** revient à la photo complète.
La zone est retenue d'une session à l'autre.

Plusieurs visages sur une image (③) : chargez l'image, **cliquez le visage à remplacer** dans l'aperçu, puis
« Remplacer le visage ». Avec « Enchaîner » (coché par défaut), l'image modifiée devient l'image à modifier : ses
visages sont recherchés à nouveau, ceux déjà remplacés sont marqués ✓ et le suivant est présélectionné. Changez si
besoin la photo du visage ou sa zone (« Sélectionner une zone… »), cliquez le visage suivant, et ainsi de suite.
« ↶ Annuler le dernier remplacement » revient en arrière ; « Voir l'original » montre l'image de départ de la série.
Sans « Enchaîner », « ↳ Continuer sur le résultat affiché » fait la même chose à la demande.

## Vider les onglets

- **✕ Vider** dans le titre des cartes d'entrée : image de départ (④, ⑤), visage et cible (③), personnage et son (⑥).
- **✕** dans le coin de l'aperçu (② à ⑥) : vide l'image ou la vidéo affichée ; dans ③ et ④, la cible ou l'image de
  départ revient à l'écran.
- **✕ Vider les onglets…** en haut à droite : entrées et/ou sorties de ② à ⑥ en une fois.
- **🗑** sous le ✕ de l'aperçu (② à ⑥) : supprime du disque l'image ou la vidéo générée affichée, après
  confirmation, pour ne pas garder les essais dans `outputs` : dans ② et ④ avec sa version retouchée, dans ⑥ avec
  sa version sans son. Les fichiers vont dans la Corbeille de Windows (récupérables). La confirmation prévient si
  le fichier n'est pas dans un dossier de sortie d'Emaki (une image à soi, ouverte dans l'onglet) ou s'il sert
  d'image de départ dans un autre onglet.
- **←** et **→** sous le 🗑 (② à ⑥) : parcourent les essais du dossier de sortie de l'onglet. ← affiche le plus
  récent (si rien n'est affiché), puis remonte vers les plus anciens ; → revient vers les plus récents. Chaque
  onglet ne montre que ses propres essais (② sans les images de ④, ⑤ sans les vidéos de ⑥), une retouche ou une
  version sans son ne compte pas à part. Le fichier chargé devient celui de l'aperçu : ✕ et 🗑 agissent sur lui.
  L'infobulle donne le nom et la position (ex. 12 / 40) ; une flèche est grisée au bout de la liste.
  Après un 🗑, l'essai précédent par date s'affiche (sinon celui dont la date est la plus proche) : l'aperçu ne
  reste vide que s'il n'y a plus aucun essai dans le dossier.
- **Au clavier** (② à ⑥, onglet affiché) : **flèche droite** = →, **flèche gauche** = ←, **Suppr** = 🗑 (avec la
  même confirmation). Pas quand le curseur est dans un champ de texte, une liste ou une autre fenêtre : les touches
  y gardent leur rôle (un clic sur l'image ou la vidéo y ramène les touches). Juste après un clic sur un onglet, les
  flèches parcourent aussi les essais (au lieu de changer d'onglet) ; au bout de la liste ou pendant une génération :
  un bip.

Sauf avec 🗑, aucun fichier n'est supprimé du disque : ce qui est vidé n'est simplement plus rouvert au lancement suivant. Prompts
et réglages ne changent pas ; un onglet en pleine génération n'est pas vidé.

## Préférences (⚙)

Les réglages qu'on change rarement sont regroupés dans une fenêtre **⚙ Préférences**, à la façon de PyCharm :
la liste des pages à gauche, avec un champ de recherche, et la page choisie à droite.

- **Ouverture** : la roue dentée **⚙** en bas de la colonne de chaque onglet (à gauche du bouton principal) ouvre la
  page de cet onglet ; **Ctrl+,** ouvre celle de l'onglet affiché ; le bouton « ⚙ Préférences » de l'en-tête ouvre
  la page Général. Les lignes résumé des onglets (« Transformer : … ⚙ Chemins… ») y mènent aussi.
- **Pages** :
  - *Général* : thème clair ou sombre, taille du texte des prompts, modèle Ollama (commun à Prompt IA, ✨ Corriger
    et 🔁 Améliorer), « Libérer la VRAM avant », « Garder le modèle chargé », dossier des données ;
  - *① Constructeur* : listes d'options (Exporter, Importer, Modifier le JSON, Listes d'origine) ;
  - *✍ Prompt IA* : « Steps et CFG recommandés du modèle » à l'envoi vers ② ;
  - *② Texte → Image* et *④ Image → Image* : chemins des modèles (④ : même transformer que ② ou le sien, modèle
    de détourage), dossier de sortie, SageAttention, calcul FP8, aperçu à chaque step, lecture du prompt avant
    génération, carte d'influence, images à partager, liste par défaut du négatif générique (bouton ↺) ;
  - *③ Face swap* : chemins InsightFace, inswapper, GFPGAN ;
  - *⑤ Image → Vidéo* : checkpoint AIO, composants, dossier de sortie, SageAttention, FP8, qualité H.264 ;
  - *⑥ Son → Vidéo* : chemins S2V, LoRA d'accélération et sa force, SageAttention, qualité H.264 ;
  - *⑦ Séquence* : dossier des séquences.
- **Appliquer / OK / Annuler** : rien ne change dans les onglets avant « Appliquer » (ou « OK », qui ferme) ;
  « Annuler » oublie les modifications. Seuls les réglages modifiés dans la fenêtre sont écrits (une valeur que
  l'onglet a changée lui-même entre-temps n'est pas écrasée). Les réglages sont enregistrés aussitôt.
- **Rétablir les valeurs par défaut de cette page** : valeurs d'origine d'Emaki ; un chemin de modèle sans valeur
  par défaut est gardé.
- **Recherche** (Ctrl+F dans la fenêtre) : sans tenir compte des majuscules ni des accents ; seules les pages qui
  contiennent le mot restent dans la liste, et les réglages trouvés sont surlignés.
- Les réglages gardent leurs noms dans `emaki.data` : rien n'est perdu en passant à cette version.

Toutes les fenêtres qui s'ouvrent par-dessus Emaki (préférences, dialogues, Corriger, Améliorer, lecture du
prompt, influence des mots, éditeurs) apparaissent au centre de l'écran où se trouve Emaki.

## Séquence (⑦)

L'onglet **⑦ Séquence** enchaîne plusieurs clips Wan 2.2 (image → vidéo) en un plan-séquence : le plan 1 part de
l'image de départ, chaque plan suivant part de **la dernière image du plan précédent**, puis les clips sont
assemblés en `sequence.mp4`.

- **Barre d'étapes** (en haut de l'onglet) : « 1 Décrire › 2 Image de départ › 3 Adapter › 4 Générer ›
  5 Vérifier ». Étape faite : ✓ en vert ; étape en cours : encadrée ; « Adapter » est facultative (« passée » si
  des plans sont générés sans elle). Un clic sur une étape fait défiler la colonne jusqu'à son bouton, qui
  clignote. **Étape suivante** (à droite) lance l'action logique d'après l'état de la séquence : Créer avec
  Ollama (aucun plan), Écrire le plan N (plan vide), Choisir l'image ou Créer l'image de départ, Adapter les plans
  à l'image, Générer (ou Reprendre au plan N), Voir la séquence. Elle guide sans rien imposer : tout reste
  faisable à la main. L'état « adapté » et « vérifié » est enregistré dans `sequence.json`.
- **✨ Créer avec Ollama…** (carte « Séquence ») — la fenêtre se lit de gauche à droite (au premier usage : un
  exemple grisé dans la description, un menu **Exemples** qui remplit une description type et une règle de
  caméra, et la marche à suivre à la place de la proposition vide) :
  1. **Ce qui se passe**, dans l'ordre (Ctrl+Entrée : proposer), avec la durée totale et le nombre de plans
     (« Auto » sinon), et la case « Partir de l'image de départ actuelle ».
  2. **Règle de caméra** (facultative ; reprise du « Caméra : … » du fil conducteur). Ollama la vérifie : si Wan
     ne peut pas la suivre telle quelle, la version corrigée s'affiche dessous en orange, avec **Garder ma
     version** pour la refuser.
  3. **Proposition** : le prompt de départ (Chroma), le fil conducteur, puis un plan par ligne, avec sa durée
     (2 à 5 s, modifiable) et **↻** pour qu'Ollama réécrive ce plan seul, en raccord avec ses voisins. **Texte
     brut** bascule sur le format « 1 (5 s) : … » (copier, modifier librement). **Affiner** + **Retoucher** :
     une retouche en quelques mots (« plan 2 plus lent », « un plan de plus au début »), le reste est gardé.
     Chaque demande crée une version : **← →** pour revenir à une version d'avant.
  La réflexion du modèle s'affiche en direct, puis se replie quand la proposition arrive (▸ pour la relire).
  **Remplacer les plans** charge la proposition dans l'onglet ; **Remplacer et créer l'image** enchaîne avec
  l'image de départ par Chroma (réglages de ②). **Plein écran** : le bouton Agrandir de la barre de titre (Windows),
  le bouton « ⛶ Plein écran » en haut à droite ou F11 ; « 🗗 Réduire » (ou F11) la remet à sa taille ; Emaki retient
  le choix pour la prochaine ouverture.
  En détail : décrivez la séquence en quelques phrases (ce qui se passe, dans
  l'ordre), choisissez si besoin la durée totale et le nombre de plans (sinon « Auto »). Ollama (modèle de l'onglet
  ✍) propose le prompt de l'image de départ pour Chroma (ligne « Départ »), le fil conducteur et les plans avec
  leur durée, au format texte des plans. La proposition est modifiable ; « Remplacer les plans » la charge dans
  l'onglet (départ par prompt). Avec une image de départ déjà là, la case « Partir de l'image de départ actuelle »
  l'envoie à Ollama, qui écrit alors le plan 1 d'après elle (pas de ligne « Départ »). Case « Réflexion » cochée :
  le raisonnement du modèle s'affiche en direct en bas de la fenêtre (« Agrandir » pour le lire plus
  confortablement) ; il n'entre pas dans la séquence. Le **fil conducteur** est mis à jour : celui déjà écrit est
  envoyé à Ollama, qui le reprend et le complète ; il se termine par une règle de caméra (« Caméra : plan moyen ;
  elle suit l'homme de dos, il reste au centre de l'image. ») qu'Ollama applique dans chaque plan, avec la position
  du personnage à la fin du plan : c'est ce qui le garde dans le cadre d'un plan à l'autre. Vous pouvez écrire
  votre propre règle (dans le fil conducteur ou la description) : Ollama en garde l'intention mais la corrige si
  Wan ne peut pas la suivre telle quelle (« garder le cadrage » → la caméra suit le personnage ; caméra fixe
  pendant qu'il traverse la scène ; coupe ou nouvel angle → mouvement lent et continu ; mouvement rapide ou
  complexe → lent et simple ; taille de plan vague → précise), et explique chaque correction dans les notes
  (lignes « ⚠ Caméra : », en orange). Une règle déjà correcte est gardée mot pour mot. « ✨ Améliorer avec
  Ollama » d'un plan et « 🔁 Adapter les plans » suivent aussi cette règle. Consigne : `decoupage.json` (si vous
  avez copié d'anciennes consignes dans `emaki.data\prompt_ia`, supprimez `decoupage.json`, `adaptation.json` et
  `sequence.json` de ce dossier pour profiter des nouvelles).
- **🔁 Adapter les plans à l'image de départ…** (carte « Plans ») : une fois l'image de départ créée par Chroma ou
  choisie, Ollama la regarde et corrige dans les plans ce qui ne colle pas (sujet, vêtements, directions, lieu),
  sans changer le nombre de plans, leur durée ni leur action. Consigne : `adaptation.json`. Enchaînement conseillé :
  ✨ Créer avec Ollama → 🎨 Créer l'image de départ (recommencer jusqu'à ce qu'elle plaise) → 🔁 Adapter les plans
  → Générer la séquence.
- **Départ (plan 1)** : **Une image** (cliquez pour la choisir, ou « ↳ Dernière image de ② », « ↳ Image de ⑤ »),
  ou **Un prompt → image Chroma** : écrivez le prompt de l'image de départ et choisissez son format (celui de ② par
  défaut, ou 16:9, 9:16…). **🎨 Créer l'image de départ** la crée tout de suite avec les réglages de ② (modèle,
  steps, CFG, sampler, seed, négatif générique) : recommencez jusqu'à ce qu'elle vous plaise (seed aléatoire dans ②).
  Sans cela, « Générer la séquence » la crée d'abord, puis enchaîne les plans (Chroma est déchargé avant Wan). Si
  le prompt de départ change alors que des plans sont faits, Emaki demande s'il faut recréer l'image (tous les
  plans à refaire) ou garder l'actuelle.
- **Plans** : liste à gauche (＋ ajouter, ⧉ dupliquer, ↑ ↓ déplacer, ✕ supprimer). Pour chaque plan : son prompt
  (ce qui s'y passe, le mouvement, la caméra) et sa durée (33, 49, 65 ou 81 images : environ 2, 3, 4 ou 5 s à
  16 FPS).
- **Fil conducteur** (facultatif) : l'histoire ou l'ambiance de toute la séquence. Seul Ollama le lit, quand il
  améliore un plan ; Wan ne lit que le prompt de chaque plan.
- **Ollama est facultatif** :
  - **✨ Améliorer avec Ollama…** : à la demande. Le modèle de l'onglet ✍ réécrit le prompt du plan pour Wan sans
    en changer le sens, en tenant compte du fil conducteur, des plans précédents et de l'image de départ du plan
    (si elle existe déjà). Original et proposition côte à côte : « Remplacer le prompt » ou non (Ctrl+Z revient).
  - Case **« Améliorer avec Ollama avant de le générer »** : au fil de l'eau. Au moment de générer ce plan, Ollama
    regarde sa vraie image de départ (la fin du plan précédent) et réécrit le prompt. Votre texte reste tel quel
    dans le plan ; le prompt envoyé à Wan s'affiche sous le plan et est enregistré. Ollama est déchargé avant Wan.
    Ollama absent ou modèle manquant : le prompt écrit sert tel quel, la séquence continue.
  - Consigne modifiable : `sequence.json` (📁 Consignes… de l'onglet ✍).
- **Générer la séquence** : génère les plans à faire dans l'ordre, puis assemble. **▶ Générer ce plan** ne fait que
  le plan choisi (pour essayer, ou refaire un plan raté). Annuler garde les plans déjà faits ; le bouton devient
  « Reprendre au plan N ».
- **Raccord net** : à l'assemblage, la 1re image des plans 2 et suivants (la même que la dernière du plan d'avant)
  est retirée : pas d'arrêt sur image entre les plans.
- **Modifier un plan déjà fait** (prompt, durée, ordre, suppression, image de départ) : ce plan et les suivants
  sont à refaire, puisque chacun part de la fin du précédent. Les anciens fichiers restent jusqu'à ce qu'ils soient
  régénérés.
- **Réglages vidéo** : ceux de l'onglet ⑤ (checkpoint, résolution, steps, CFG, shift, sampler, FPS, qualité). La
  taille est calculée une fois, d'après l'image de départ, et gardée pour tous les plans. Sans prompt négatif
  (Wan AIO, CFG 1). Seed : incrémenté à chaque plan (par défaut), fixe ou aléatoire.
- **Raccords** : la bande sous l'aperçu montre l'image de départ et la dernière image de chaque plan (clic : ce
  plan). **↻ Refaire**, sous un raccord raté : refait le plan qui finit sur ce raccord et tous les suivants, avec
  d'autres seeds (après confirmation), puis réassemble ; les plans d'avant ne sont pas recalculés. **↻ Recréer**,
  sous l'image de départ créée par Chroma : nouvelle image de départ (tous les plans à refaire). « ▶ Séquence entière » montre la vidéo assemblée (aperçu : 30 premières secondes ; « Ouvrir dans le
  lecteur » pour tout voir).

Chaque séquence a son dossier, créé dès qu'elle a une image ou un prompt (dossier des séquences réglable dans
⚙ Préférences, page ⑦) :

```
sequences/<nom>_<date>/
    sequence.json      plans, prompts (écrits et envoyés), seeds, fil conducteur : rouvrir, reprendre, modifier
    plans.txt          les prompts en texte simple (« 1 : … »), lisibles dans le Bloc-notes
    depart.png         l'image de départ (copie de l'image choisie, ou image créée par Chroma)
    plan_01.mp4        clip de chaque plan
    plan_01_fin.png    sa dernière image (PNG sans perte)
    plan_01_raccord.png  la même aux couleurs recalées : départ du plan suivant
    sequence.mp4       la séquence assemblée
```

**Plans en texte simple** : **📄 Enregistrer en texte…** écrit les prompts et la durée de chaque plan dans un
fichier `.txt` à garder, à
modifier dans le Bloc-notes ou à réutiliser ; **📄 Charger un texte…** remplace les plans par ceux d'un fichier :

```
Départ : A color photograph of a man standing on a sandy beach at sunrise, seen from behind
Fil conducteur : Un homme seul sur une plage au lever du soleil.

1 (5,1 s) : il marche lentement vers la mer, la caméra le suit de dos
2 (4,1 s) : il s'arrête au bord de l'eau et regarde l'horizon
3 (5,1 s) : il s'assoit sur le sable
```

La durée entre parenthèses (ou crochets) est facultative : en secondes (`5 s`, `5,1 s`, `5`) ou en images
(`81 images`), convertie en nombre d'images de la forme 4k+1 attendu par Wan (au FPS de ⑤, entre 5 et 161
images) ; sans durée, le plan garde la sienne. Les numéros peuvent aussi s'écrire `1.`, `1)` ou `Plan 1 :` ; une ligne sans numéro continue le plan d'avant ;
sans aucun numéro, chaque paragraphe est un plan ; les lignes commençant par `#` sont ignorées ; les lignes
« Départ » (prompt de l'image de départ : la séquence passe alors en départ par prompt) et « Fil conducteur » sont
facultatives. Au chargement, les premiers plans dont le prompt et la durée n'ont pas changé
restent faits ; la case Ollama de chaque plan est gardée par numéro. Une copie, `plans.txt`, est tenue à jour dans le
dossier de la séquence.

La séquence est enregistrée automatiquement à chaque modification et rouverte au lancement suivant ;
**📂 Ouvrir…** rouvre une autre séquence (son `sequence.json`), **＋ Nouvelle** en commence une autre.

**Couleurs aux raccords** (carte « Seed et réglages vidéo ») : chaque plan part d'une image déjà passée par Wan ;
sur plusieurs plans, la saturation, le contraste et la teinte dérivent peu à peu. « Recalées sur le départ » (par
défaut) : la dernière image de chaque plan reprend les couleurs de l'image de départ (moyenne et écart de chaque
canal Lab, écarts bornés pour ne pas effacer un vrai changement de scène) avant de servir de départ au plan suivant
(`plan_XX_raccord.png` ; la dernière image brute reste dans `plan_XX_fin.png`). « Recalées (léger) » : à moitié.
« Telles quelles » : si la lumière doit changer au cours de la séquence (coucher de soleil, passage à l'intérieur).
Le journal indique la correction faite à chaque raccord ; le réglage s'applique aux plans générés ensuite.

**Wan gardé en mémoire entre les plans** (case cochée par défaut, carte « Seed et réglages vidéo » et ⚙
Préférences, page ⑦) : l'encodeur de texte, le VAE et le transformer sont chargés une fois, au premier plan
généré, puis rangés dans la RAM entre deux plans ; les plans suivants n'ont plus à les relire ni à les reconstruire
(le journal l'indique : « Modèles Wan gardés en mémoire depuis le plan précédent »). Le GPU reste entièrement libre
entre deux plans (Ollama peut améliorer le plan suivant). Coût : quelques Go de RAM pendant la génération, rendus à
la fin, en cas d'erreur ou d'annulation. Décochez si la RAM manque : chaque plan recharge alors tout, comme dans ⑤.
Pour un seul plan (« ▶ Générer ce plan »), rien n'est gardé.

## Storyboard → film (Emaki Storyboard)

Une planche de storyboard (ou une image par plan) devient un film Wan 2.2, plan par plan, avec ses coupes. Fenêtre à
part : bouton « 🎞 Storyboard → film… » de ⑦, ou `Storyboard.bat` (Emaki est chargé sans sa fenêtre, pour ses
modèles et ses réglages ; à la fermeture, ses réglages ne sont pas réécrits).

1. **Charger** : « 🖼 Charger une planche… » (cases sur fond uni, légende sous chaque case : découpée en plans dans
   l'ordre de lecture, cases carrées 512×512) ou « ＋ Images… » (une image par plan, dans l'ordre des noms ; le titre
   vient du nom : `05_contrechamp.png` → Contrechamp). « 📷 Photo à la place… » remplace une case par une vraie
   photo (ex. le plan 1 : la photo de la porte) : en coupe, Wan part d'elle telle quelle ; en suite, Wan part de la
   fin du plan précédent et la photo montre à Ollama à quoi le plan doit ressembler.
2. **Intention** (facultatif, conseillé) : pour chaque plan, en une ou deux phrases (en français), ce que tu veux
   voir — « Vus de dos, ils montent les rampes. Caméra fixe. » Ollama s'y tient et ne fait plus que la traduire en
   prompt Wan d'après la case ; sans intention, il devine (caméra fixe par défaut). « 📄 Intentions… » les charge
   toutes depuis un texte « 1 : … », « 2 : … ». Pas de négation (« la porte ne s'ouvre pas ») : Wan lit les mots,
   pas le « ne… pas », et ouvre la porte ; décrire seulement ce qu'on voit et ce qui bouge. Les phrases négatives
   qu'Ollama écrirait quand même sont retirées du prompt Wan (signalé dans la remarque du plan).
3. **Analyser** : « ✨ Analyser tous les plans » (ou un seul) : Ollama (modèle avec vision de ✍) regarde chaque case
   avec la précédente et la suivante, lit la légende, et propose le titre, **coupe** ou **suite**, la durée, le
   prompt Chroma qui redessine la case et le prompt Wan du mouvement (par catégories). Tout reste modifiable ; la
   remarque d'Ollama s'affiche en haut du plan.
4. **Générer le film** : les cases de coupe sont redessinées par Chroma (image → image, réglages de ②, « Force du
   redessin » : faible = case nettoyée, fort = plus de détails), puis chaque plan est animé par Wan (réglages de ⑤,
   taille du film au choix, 512×512 par défaut), puis tout est assemblé dans `<nom>.mp4`.
   - **Coupe** : le plan repart de sa propre image (case redessinée ou photo). **Suite** : il repart de la fin du
     plan précédent (même lieu, même caméra), comme dans ⑦.
   - **Avancement** : barre globale du film (redessins et plans, pondérés par leur nombre d'images), plan en cours,
     step de Wan, temps écoulé et temps restant estimé ; détail de Wan à côté, clip de chaque plan dans l'aperçu.
   - **Reprise** : un plan modifié (prompt, durée, coupe, image) n'est refait qu'avec la suite de son bloc ; les
     autres blocs restent faits. « ▶ Générer ce plan » refait un plan seul.
   - « Style commun » s'ajoute à chaque plan (ambiance de Wan, rendu de Chroma), sauf s'il y est déjà : sans lui,
     Wan revient vite à la couleur.
   - « Personnages et objets récurrents » : description fixe (en anglais) qu'Ollama recopie mot pour mot dans chaque
     plan où ils apparaissent, même en silhouette ; sans elle, Wan invente (des « figures » deviennent n'importe qui,
     dans n'importe quelle tenue).
5. **⚙ Réglages** (en haut) : steps, CFG, shift, sampler, scheduler et qualité vidéo de Wan, seed (plan 1, puis +1
   par plan, ou aléatoire), Wan gardé en RAM entre les plans ; steps, CFG, shift, sampler et scheduler de Chroma
   pour le redessin. Au départ ceux de ⑤ et ② ; seuls les réglages changés sont gardés avec le storyboard (les
   autres suivent Emaki), « ↺ Reprendre ceux d'Emaki » les efface. Wan changé alors que des plans sont faits :
   Emaki propose de les refaire ; Chroma changé : les cases de coupe sont redessinées à la génération suivante.
   La taille du film est aussi gardée avec le storyboard.

Un storyboard vit dans `storyboards/<nom>_<date>/` : `storyboard.json`, `planche.png`, `cases/`, `photos/`,
`departs/` (cases redessinées), `film/` (la séquence d'Emaki : clips, raccords, `sequence.mp4`) et le film.

## Prompt par catégories (②, ④, ⑤, ⑥, ⑦, ✍)

Partout où l'on écrit un prompt, une case par catégorie, dans l'ordre où le modèle lit les phrases ; toutes les
cases restent affichées. Le modèle reçoit les cases remplies mises bout à bout (aperçu « Envoyé au modèle » sous
les cases, avec le nombre de tokens) ; l'aperçu ne se modifie pas au clavier : on écrit dans les cases (Tab passe
à la suivante, Ctrl+Z annule la frappe puis revient au prompt d'avant le dernier remplacement).

- **Chroma** (②, ④, image de départ de ⑦, résultat de ✍) : Genre, plan, sujet · Disposition · Personne 1, 2…
  (＋ Personne : tout ce qui concerne une personne, Chroma ne mélange pas leurs traits) · Visage, cheveux · Pose,
  orientation · Action, interaction · Corps · Vêtements, accessoires · Objets · Décor · Lumière · Caméra, cadrage ·
  Rendu · Texte libre.
- **Wan** (⑤, ⑥, plans de ⑦) : l'image de départ donne déjà le sujet, la scène et le style ; le prompt dit ce qui
  bouge : Sujet, disposition (court) · Personne 1, 2… · Action, dans l'ordre · Objets en mouvement · Mouvements
  secondaires · Caméra · Fin du plan · Ambiance · Texte libre.

**Switch ▦ Catégories / ¶ Texte** en haut de chaque zone : en mode Texte, une seule zone de texte modifiable comme
avant, envoyée telle quelle au modèle. Rien ne se perd en passant de l'un à l'autre (texte inchangé : les cases
reviennent ; modifié : il va dans « Texte libre »). Le mode est gardé pour chaque zone (`prompts\mode_saisie.json`).

Un ancien prompt, un texte collé ou une réponse sans catégories va dans « Texte libre » (dans ✍, une réponse sans catégories est rangée automatiquement, avec la réflexion affichée si elle est cochée) ; **✂ Répartir** le range
dans les cases avec Ollama, sans changer les mots. Les réponses d'Ollama (✍ Prompt IA, ✨ Corriger, 🔁 Améliorer,
plans de ⑦, Créer avec Ollama) arrivent rangées : la consigne de mise en page est ajoutée au message (elle vaut
aussi avec des consignes personnalisées). Dans les fenêtres ✨ et 🔁 et dans « Créer avec Ollama », une ligne par
catégorie, libellé en couleur (« [Lumière] … »), différences surlignées.

Entre les onglets, dans les prompts enregistrés, l'état mémorisé, `sequence.json` et `plans.txt`, le prompt garde
ses cases sous forme étiquetée (« [LIGHTING] … ») ; Chroma et Wan reçoivent toujours le texte sans étiquette.

## Prompt négatif en deux champs (② et ④)

- **Prompt négatif de cette image** : ce qu'on veut éviter sur l'image en cours (barbe, HDR, objet en trop…). C'est
  lui que remplacent Prompt IA, « ✨ Corriger », « 🔁 Améliorer d'après l'image », « Rendu naturel » et les prompts
  enregistrés.
- **+ négatif générique** : les défauts à éviter sur toutes les images (anatomie, membres, mains, doigts, visage
  déformés). Gardé d'une image et d'une session à l'autre, jamais remplacé ; ↺ le remet par défaut ; décoché, il
  n'est pas utilisé. Chaque onglet (② et ④) a le sien.
- À la génération (et dans « Comment le modèle lit ce prompt »), les deux sont **concaténés** : le négatif de l'image
  tel quel, puis les termes du générique qu'il ne contient pas déjà (comparaison sans tenir compte de la casse). Le
  PNG garde le négatif complet. Un négatif proposé par Prompt IA ou par la correction perd les termes déjà présents
  dans le générique, pour ne pas les avoir en double.
- Comme tout négatif, il n'agit qu'avec un **CFG supérieur à 1** (Chroma HD) : sans effet avec Chroma Flash (CFG 1).

## Prompt IA (✍)

Un modèle de langage local écrit le prompt à votre place. Rien ne sort de la machine.

1. Installer [Ollama](https://ollama.com/download), puis dans un terminal :
   `ollama pull huihui_ai/gemma-4-abliterated:12b-qat`.
2. Dans l'onglet : choisir un **style** (ou « Aucun »), décrire la photo voulue en français (sujet, âge, pose, ce
   qui est montré ou caché, lieu) et, si on veut, choisir une **photo de référence** : la pose est reprise, le
   décor et la lumière transposés dans le style. Option « Pose et lumière faciles à refaire en studio ».
   Avec une photo, la demande sert à **modifier** : écrivez seulement ce qui change (« chemise rouge »,
   « sur une plage ») ; ces changements passent avant ce que montre la photo, le reste en est repris.
   Le **cadrage** de la photo est d'abord mesuré par une question dédiée au modèle (où le bord bas coupe le corps :
   genoux, mi-cuisse, pieds visibles… ; espace au-dessus de la tête ; position ; angle), puis imposé au prompt ;
   il s'affiche en tête de la réponse. Le format (carré, 3:4, 9:16…) suit les proportions de la photo.
   Pour un nu, le corps est décrit avec précision anatomique (morphologie, muscles nommés, peau, pilosité, ce qui
   est visible ou caché et par quoi), de façon neutre et jamais sexualisée, jusqu'à 300 mots ; le négatif exclut
   l'anatomie lisse « de poupée » et les zones floutées.
3. **Réflexion** (cochée par défaut) : le modèle raisonne sur l'image avant d'écrire, comme Ollama par défaut ;
   plus lent, descriptions nettement meilleures. Sa réflexion s'affiche en gris au-dessus de la réponse et n'entre
   pas dans le prompt. Décochez pour aller vite.
   **Mode brut** : comme Ollama directement, avec seulement la consigne Chroma (phrases et non mots-clés, médium en
   premier, indices de réalisme, longueur, sujets adultes). Ni system.json, ni styles, ni anatomie détaillée, ni
   cadrage, ni réglages d'Emaki (température, options.json) : le modèle garde les siens. Écrivez la demande comme
   dans Ollama (« décris cette image ») ; la réponse va dans le champ Prompt. Style, studio et température sont
   alors grisés. Seul `brut.json` (dossier des consignes) est lu dans ce mode : sa consigne, ses réglages (vides par
   défaut : ceux du modèle) et la demande envoyée quand le champ est vide.
4. **✍ Écrire le prompt** : la réponse s'affiche en direct (bouton **■ Arrêter**, immédiat même pendant le
   chargement du modèle ; le modèle est alors déchargé, sauf « Garder le modèle chargé »), puis le prompt, le négatif et
   le format sont rangés à droite, modifiables, et gardés dans l'historique.
   Avant chaque génération Chroma ou Wan (②, ⑤, ⑥, ⑦), Emaki décharge tout modèle encore chargé par un Ollama local
   (« Garder le modèle chargé », ou un modèle ouvert dans Ollama Desktop) : la VRAM revient à la génération.
5. **Envoyer vers ②** (ou **Envoyer et générer**) : prompt, négatif (sans négatif dans la réponse, en mode brut
   par exemple, celui de ② est gardé), format, et si coché les steps et le CFG
   recommandés du modèle Chroma.

Mémoire : avec 8 Go de VRAM, Chroma et le modèle de langage ne tiennent pas ensemble. Par défaut (case « Libérer
la VRAM avant »), avant chaque appel à Ollama (prompt écrit ici ou ✨ Corriger de ② ④ ⑤ ⑥), Emaki libère ce qu'il
garde en mémoire (Chroma, SDXL, face swap, détourage ; Wan ne garde rien) et décharge les autres modèles chargés
dans Ollama (Ollama Desktop…), sauf celui choisi ; ce qui a été libéré est affiché. Ollama décharge son modèle dès
le prompt écrit (`keep_alive 0`) ; pas de
génération d'image pendant que le modèle écrit. « Garder le modèle chargé » accélère une série de prompts ; il est
alors déchargé avant l'envoi vers ②. La réflexion de Gemma 4 est désactivée (réponse plus rapide, jamais coupée).

Consignes modifiables : **📁 Consignes…** (carte « Modèle Ollama ») ouvre `%USERPROFILE%\emaki.data\prompt_ia`.
S'il est vide, Emaki utilise les valeurs du code et propose d'y écrire les fichiers modèles : `system.json`
(consigne principale, section « plusieurs personnes » `several_people`, phrase « studio »), `styles.json` (liste des styles : libellé, clé, description — on peut en
ajouter), `options.json` (réglages d'Ollama), `cadrage.json` (mesure du cadrage, `enabled` pour la couper), `brut.json`
(mode brut seulement), `correction.json` (bouton « ✨ Corriger pour Chroma » de ② et ④ : consigne, réglages,
`propose_negative`), `negatif_specifique.json` (négatif propre à l'image écrit par cette correction : règles,
`max_terms`, `enabled`), `correction_wan.json` (même chose pour « ✨ Corriger pour Wan » de ⑤ et ⑥),
`amelioration.json` (fenêtre « 🔁 Améliorer d'après l'image » de ② et ④), `sequence.json` (« ✨ Améliorer avec
Ollama » d'un plan de ⑦), `decoupage.json` (« ✨ Créer avec Ollama… » de ⑦), `adaptation.json` (« 🔁 Adapter les
plans à l'image de départ… » de ⑦). Un
fichier présent remplace les valeurs correspondantes, relu à chaque prompt ; un fichier illisible est ignoré et
signalé ; le supprimer rend les valeurs du code. Le dossier est hors du programme : jamais versionné ni écrasé
par une mise à jour. Les modèles sont aussi livrés dans `templates\prompt_ia\` (versionnés) : copiez ce dossier dans
`emaki.data`, puis gardez seulement les fichiers que vous modifiez (un fichier présent fige ses valeurs, même si
celles du code évoluent). Ils sont générés depuis le code par `python prompt_ia.py --templates` ; un test vérifie
qu'ils restent identiques aux valeurs du code.

**Mettre à jour mes consignes** (Préférences › ✍ Prompt IA) : quand une nouvelle version d'Emaki change une
consigne que vous avez personnalisée, une fenêtre façon WinMerge compare votre fichier (à gauche, modifiable) à
la nouvelle consigne (à droite). Chaque différence est classée en comparant aussi avec la consigne d'origine de
votre copie (gardée dans `.base\` quand Emaki écrit le fichier, sinon retrouvée dans l'historique livré
`templates\prompt_ia\historique.json.gz`) : changement d'Emaki (à prendre sans rien perdre), votre
modification (gardée), conflit (les deux ont changé la même ligne), « à voir » (copie d'origine inconnue). « ← »
prend un bloc, « Tout prendre sauf conflits » prend tous les changements d'Emaki ; les réglages (températures,
cases…) sont dans une liste à part. Enregistrer copie d'abord votre version en `<nom>.<date>.bak` ; « ↶ Revenir
à ma version d'avant » la remet. F7 / Maj+F7 : différence suivante / précédente, Alt+← : prendre, Ctrl+S.

Plusieurs personnes : une section de la consigne (`several_people` dans `system.json`, ajoutée même quand la
consigne principale est personnalisée ; `[]` pour la retirer) fait annoncer leur nombre, donner à chacune une
étiquette stable (« l'homme à gauche ») et la décrire dans ses propres phrases (Chroma mélange sinon les traits),
puis la disposition et les points de contact précis (à qui est chaque bras), interactions non sexuelles ; négatif
contre les personnes en trop et les corps fusionnés. Avec une photo de groupe, le cadrage est mesuré sur la personne
la plus proche et le groupe est situé dans l'image. Les corrections ✨ (Chroma et Wan) reçoivent la même règle.

**Ollama arrêté** : à la première demande (✍ Écrire le prompt, ✨ Corriger, 🔁 Améliorer), Emaki le lance tout
seul et attend qu'il réponde (40 s au plus ; « Arrêter » interrompt l'attente) ; la fenêtre affiche « lancement
d'Ollama… » puis « Ollama lancé (n s) ». Sous Windows, c'est l'application de la zone de notification
(`%LOCALAPPDATA%\Programs\Ollama\ollama app.exe`, comme au démarrage de Windows) qui est lancée, sinon
`ollama serve` ; Ollama reste ouvert après la fermeture d'Emaki. Seulement pour une adresse locale (127.0.0.1,
localhost). Ollama introuvable sur le PC, ou sur un autre PC : un message dit quoi faire. Sans le modèle, l'onglet
l'indique (« Modèle absent d'Ollama — ollama pull … ») ; dans tous les cas, le reste d'Emaki fonctionne
normalement. Adresse : `OLLAMA_HOST` si elle est définie, sinon `127.0.0.1:11434`, sans passer par le proxy.

## Optimisations

- **Poids fp8 en mmap** : lus à la demande depuis le fichier, chaque couche monte sur le GPU au moment de son
  calcul et est déquantifiée à la volée en bf16.
- **Cache** : les modèles restent chargés entre deux générations et les prompts déjà encodés sont réutilisés ;
  avec CFG, prompt et négatif passent en un seul batch.
- **Noyaux fusionnés** (`wan_fast.py`) : RoPE, normes et modulation des blocs Wan compilés avec
  `torch.compile` / Triton (≈ 6,9 s → 1,0 s par passe de 40 blocs sur RTX 4070). Sans Triton, le même code
  tourne non compilé, avec un résultat identique.
- **SageAttention** quand elle est disponible.
- **Calcul FP8 natif** (②, ④ avec Chroma, ⑤ ; RTX 40 et plus récentes) : les grosses Linear des blocs
  multiplient directement en FP8 sur les tensor cores (`torch._scaled_mm`, activations quantifiées) au lieu de
  multiplier en BF16, quand leurs poids sont déjà en FP8 : Wan (mesuré sur RTX 4070 portable, 512×512, 97 frames :
  22,6 -> 19,5 s par step, −14 %) et Chroma en safetensors fp8. Avec Chroma en GGUF (Q8…) ou en BF16, pas de FP8 :
  convertir le poids à chaque step coûte plus que le gain (mesuré : 1,4 -> 1,9 s par step en 512, 4,4 -> 4,8 s en
  1024). Écart de calcul de 1 à 3 % par couche (l'image ou la vidéo change un peu à seed égal). Essai automatique au début de chaque
  génération (repli BF16 si la carte ne le permet pas ou si l'écart est trop grand), case « Calcul FP8 natif »
  (⚙ Préférences de l'onglet) pour comparer. Mesure sur sa carte : `.venv\Scripts\python.exe wan_aio.py --bench-fp8` (Wan) ou
  `--bench-fp8 chroma`.
- **Samplers et schedulers repris de ComfyUI** (`samplers.py`) : euler, euler_ancestral, heun, ipndm,
  dpmpp_2m, dpmpp_sde, uni_pc, uni_pc_bh2 ; beta, simple, normal, sgm_uniform, karras, exponential.
- **Son → Vidéo en 8 Go** : les Linear fp8 des 40 blocs et des 12 injecteurs audio voyagent ensemble vers le GPU
  (même préchargement que l'AIO) ; FFN calculé par morceaux de jetons ; décodage VAE latent par latent, la vidéo
  passe en RAM au fur et à mesure (pas de limite de durée côté VRAM).

## Installation

Prérequis : Windows, GPU NVIDIA compatible CUDA 12.8, Python 3.10 ou plus récent.

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installe PyTorch 2.11 (cu128), diffusers 0.40, transformers, triton-windows, SageAttention
et onnxruntime-gpu 1.22 (compilé pour CUDA 12, comme PyTorch cu128).

## Modèles

Les fichiers de modèles ne sont pas dans le dépôt. **Le plus simple : le bouton « ⬇ Télécharger les modèles
manquants… »**, qui apparaît dans la carte des modèles de chaque onglet quand un fichier manque. Il liste ce qui
manque avec la taille de chaque fichier et sa destination, indique l'espace libre sur chaque disque (avertissement
s'il ne reste pas 10 Go après le téléchargement, téléchargement bloqué s'il n'y a pas la place), range les fichiers
comme dans ComfyUI (`diffusion_models`, `unet`, `text_encoders`, `vae`, `loras`, `audio_encoders`, `checkpoints`) puis
met à jour les chemins de l'onglet. Un téléchargement interrompu reprend là où il s'était arrêté. C'est le seul
moment où Emaki se connecte (urllib, proxy du système ; variable `HF_TOKEN` utilisée si elle existe, envoyée
seulement à `huggingface.co`, jamais aux serveurs vers lesquels il redirige).

Chaque dépôt Hugging Face est téléchargé à un **commit figé** (et non à la dernière version de `main`, qui peut
changer), et chaque gros fichier est **vérifié par son empreinte SHA-256** avant d'être installé : un fichier
modifié sur le serveur ou abîmé en route est supprimé, jamais utilisé. HTTPS seulement. Pour vérifier des modèles
déjà installés : `.venv\Scripts\python.exe downloads.py --verifier` (ou `telecharger_modeles.ps1 -Verifier`).
Passer à une version plus récente d'un modèle : mettre à jour son commit (`REVISIONS`) et son empreinte dans
`downloads.py` et `telecharger_modeles.ps1`.

Sinon, à la main : Ceux de ComfyUI conviennent tels quels : au premier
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
| Détourage (④, optionnel) | `BiRefNet-general-epoch_244.onnx` (~900 Mo, meilleurs contours) ou `isnet-general-use.onnx` (~170 Mo), page *Releases* v0.0.0 de [rembg](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) ; dans le dossier de modèles ou un sous-dossier `segmentation/` (trouvé automatiquement), ou indiqué avec « … » |
| Zones de la personne (④, optionnel) | `model.onnx` du dossier `onnx/` de [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes/tree/584abc1e1d260e23c0fc627c5217a09b2b461046/onnx) (~110 Mo), renommé `segformer_b2_clothes.onnx`, dans le dossier de modèles ou `segmentation/` |
| Description de la référence (④, optionnel) | Ollama avec un modèle de vision, `gemma4:e4b` par défaut |
| Prompt IA (✍, optionnel) | [Ollama](https://ollama.com/download) et un modèle, de préférence avec vision : `ollama pull huihui_ai/gemma-4-abliterated:12b-qat` (7,6 Go ; le 26B, 18 Go, est plus fin mais lent sur 8 Go de VRAM) |
| Face swap (③) | `~/.insightface/models/buffalo_l/` ; `face_swap/inswapper_128.onnx` ; `face_swap/experiments/pretrained_models/GFPGANv1.4.pth` |
| Son → Vidéo (⑥) | `diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors` (ou bf16) ; `audio_encoders/wav2vec2_large_english_fp16.safetensors` ; encodeur de texte et VAE : le checkpoint AIO de ⑤, ou `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` et `vae/wan_2.1_vae.safetensors` ; facultatif : `loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors` (4 steps, CFG 1). Les fichiers GGUF ne sont pas pris en charge. |


Pour tout télécharger d'un coup (mêmes sources, commits et empreintes que les boutons « Télécharger » des
onglets, reprise des téléchargements interrompus, vérification de la place libre) :

```bat
powershell -ExecutionPolicy Bypass -File telecharger_modeles.ps1 -Liste
powershell -ExecutionPolicy Bypass -File telecharger_modeles.ps1
```

Par défaut : Chroma, Wan 2.2 Rapid AIO I2V, face swap, détourage (~42 Go). Options : `-S2V`, `-SDXL`,
`-Video mega|aucun`, `-SansFaceSwap`, `-SansExtras`, `-Ollama`, `-ModelsDir <dossier>`, `-Proxy <url>`,
`-Verifier` (empreintes des modèles déjà installés).

## Lancement

Double-cliquer sur `Emaki.bat`, qui ouvre un splash screen pendant le chargement de PyTorch puis l'interface :

```bat
.venv\Scripts\pythonw.exe gui.py
```

`Storyboard.bat` ouvre seulement la fenêtre « Storyboard → film » (`gui.py --storyboard`).

### Emaki.exe

`Construire_exe.bat` (ou `.venv\Scripts\python.exe construire_exe.py`) construit un **Emaki.exe** d'environ 1 Mo :
un petit lanceur Windows (`lanceur/lanceur_w64.exe`, source C à côté) suivi d'une archive avec tous les modules
du projet compilés en `.pyc` — rien du venv. Au lancement, l'exe démarre `.venv\Scripts\pythonw.exe` (cherché
dans son dossier puis dans les dossiers parents, ou la variable `EMAKI_PYTHON`), qui exécute l'archive : torch,
diffusers… viennent toujours du venv. `Emaki.exe --storyboard` ouvre seulement le Storyboard.

- `--projet` : `Emaki.exe` à la racine du projet ;
- `--dist` : `dist\Emaki\` sans aucun `.py` (l'exe + templates, profils, listes, `LISEZMOI.txt`) ; le venv et les
  modèles sont cherchés à côté ou dans un dossier parent ;
- sans option : les deux.

**Donner Emaki à quelqu'un qui a déjà Emaki (même une ancienne version)** : zipper `dist\Emaki\` et lui envoyer ;
il le dézippe où il veut et double-clique **`Migrer_Emaki.bat`**. Le script trouve son installation (le dossier qui
contient `.venv`, cherché autour du dossier dézippé, dans son profil et à la racine des disques, sinon il la
demande), vérifie que son venv est de la bonne version de Python, sauvegarde ce qu'il remplace
(`sauvegarde_avant_migration_<date>\`), copie Emaki.exe et les données (son `.venv`, ses modèles et ses sorties
restent), met le venv à jour (`pip install -r requirements.txt`, option `-Proxy`), vérifie torch et CUDA, propose de
télécharger les modèles manquants, crée le raccourci « Emaki » sur le Bureau et propose de lancer Emaki. Au premier
démarrage, Emaki propose de reprendre ses anciennes données (réglages, prompts) dans `emaki.data` : « Copier ».
Journal : `migration.log`.

Les `.pyc` sont ceux de la version du Python qui construit : après une mise à jour d'Emaki ou du Python du venv,
relancer `Construire_exe.bat` (l'exe le signale si les versions ne correspondent plus). Une erreur au démarrage est
écrite dans `emaki_exe_erreur.log` à côté de l'exe.

L'image → vidéo est aussi utilisable en ligne de commande :

```bat
.venv\Scripts\python.exe i2v.py inputs\photo.jpg -p "la caméra avance lentement, elle sourit"
```

Options principales : `--frames` (4k+1, défaut 81), `--steps` (défaut 4), `--fps` (défaut 16), `--sampler`,
`--scheduler`, `--seed`, `--quality high|balanced|compact`. Liste complète : `python i2v.py -h`.

La version (date de la version, plus le commit dans un dossier cloné avec git) s'affiche dans la barre de
titre et sur l'écran de démarrage ; elle est définie dans `version.py`.

## Détourage, collage et pleine résolution (onglet ④)

- **✂ Détourer le sujet** : sélection automatique du sujet (BiRefNet ou ISNet, en local, sur le GPU si possible).
  Le fond devient la zone masquée, à corriger au pinceau ; prompt de fond (ex. *deep black seamless studio
  backdrop*) et force 1,0 pour le remplacer, le sujet gardant ses pixels d'origine.
- **⤓ Exporter détouré** : l'image de départ détourée à sa résolution d'origine, en PNG / TIFF transparent ou sur
  fond noir, blanc, gris neutre ou couleur au choix. Bords affinés en pleine résolution (filtre guidé).
- **⧉ Portion d'une autre photo** : remplacer une portion de la personne (torse, bras, jambe…) par la même
  portion prise sur une autre photo.
  1. Sur l'image de départ (destination), peindre la portion à remplacer.
  2. Sur la photo source, peindre la portion à prendre (ou partir du détourage automatique et gommer).
  3. Calage automatique (`portion_fit.py`) : position, rotation, largeur et hauteur indépendantes, puis
     ajustement souple du contour (spline de plaque mince bornée) ; la portion source ne déborde pas de la
     portion de destination.
  4. Fenêtre de placement pré-remplie (portion de destination teintée en bleu) : valider ou ajuster (glisser,
     molette, Maj + molette ou clic droit, M, flèches). Options :
     - **Lumière de la destination** : *complète* (défaut en mode calé, peau sur peau : la partie prend le
       modelé et le niveau de lumière de la portion qu'elle remplace), *relative* (défaut en placement libre,
       vêtement ou accessoire : seule la direction de la lumière est reprise, la partie garde sa luminosité —
       un kilt clair posé sur un short noir reste clair) ou *aucune* ;
     - **Rapprocher les couleurs** (à décocher pour un vêtement : sinon il prend la teinte de ce qu'il couvre) ;
     - **Garder la forme** : même calage, sans déformation du contour ni découpe sur la portion peinte
       (vêtements : coupe et plis gardés) ;
     - **Outil** : *✥ Placer* (ci-dessus), *⌗ Torsion* ou *⌫ Gommer* :
       - *Torsion* (comme l'outil Torsion de Photoshop) : une grille est posée sur la partie ; glisser un
         **point** de la grille le déplace (le pixel dessous le suit exactement, la surface reste lisse), glisser
         l'**intérieur** d'une case la tord (les points voisins suivent, le pixel saisi reste sous le curseur).
         **Grille** : 2 × 2, 3 × 3 (défaut), 4 × 4 ou 6 × 6 cases, plus de points pour un réglage plus local ;
         changer de grille garde la torsion en cours. Main sur un point, croix dans la grille ;
       - *Gommer* : clic gauche efface, clic droit restaure ; molette : taille du pinceau (cercle affiché) ;
       - **Ctrl+Z** annule la dernière retouche, « Effacer les retouches » remet la grille au repos. Les
         retouches suivent la partie (taille, rotation, miroir) et sont reportées sur le montage en pleine
         résolution ; la gomme suit les pixels tordus.
  5. Montage en pleine résolution, qui devient l'image de départ, zone masquée avec une **force variable**
     (au lieu d'une seule force, qui laissait l'effet « copier-coller ») :
     - **Cœur** (0,35) : intérieur de la partie collée, peu redessiné : forme et détails gardés ;
     - **Bords** (0,8) : contour, des deux côtés, et reste de la portion remplacée, fortement redessinés :
       raccord, lumière et couleurs de la photo ;
     - **Ombres** (0,5) : anneau autour, modérément redessiné : ombres de contact, lumière renvoyée (0 : décor
       autour intact).
     Chaque pixel reste l'image d'origine tant que le bruit est au-dessus de sa force, puis il est redessiné
     (« differential diffusion ») ; la force la plus haute fixe le départ du planning (curseur grisé). Encore
     « collé » : monter Bords ou Cœur ; partie trop changée : baisser Cœur. Décocher « Force variable » : force
     unique (0,42 conseillé). Le masque retouché au pinceau ensuite revient à une force unique.
  Chroma ne corrige pas un angle de vue différent (face / trois-quarts) sans réinventer la portion : choisir
  des photos prises sous le même angle. Rien de peint sur la destination : placement libre de la partie.
- **🧍 Partir d'une référence** : créer un nouveau personnage en gardant de la photo de référence ce que l'on
  coche — la pose (toujours), la tenue (*au pixel près*, *réinterprétée* ou non), les cheveux, le visage, le
  décor, la lumière. Les zones (tenue, cheveux, visage, peau, fond) sont détectées par SegFormer B2 « clothes »
  (ONNX, local) et corrigeables au pinceau ; ce qui n'est pas gardé devient un mannequin gris redessiné par
  Chroma. Image de départ, masque, force et prompt sont préparés automatiquement ; la tenue gardée peut être
  décrite dans le prompt par un modèle de vision local (Ollama, `gemma4:e4b` par défaut, déchargé après usage).
  Sans le modèle de vêtements : silhouette seule (détourage), zones à peindre.
- **⤢ Résultat pleine résolution** : Chroma travaille en 768 à 1280 px. Le dernier résultat est recomposé à la
  taille de l'image de départ (ex. photo de 40 Mpx) : hors masque, pixels d'origine ; dans la zone, résultat
  agrandi, avec le détail fin de la photo quand la force est basse (≤ 0,65).
- Les grosses photos s'ouvrent dans les éditeurs sur une copie de travail de 2048 px : rapide, le masque revient
  à la taille de la photo.

## Données personnelles

Réglages et données propres à l'utilisateur sont rangés dans **`%USERPROFILE%\emaki.data`** (autre
emplacement possible avec la variable d'environnement `EMAKI_DATA`) : le programme peut être remplacé ou
recloné sans rien perdre.

| Dans `emaki.data` | Contenu |
|---|---|
| `gui_settings.json` | réglages de tous les onglets (rémanence entre deux sessions) |
| `prompts\builder.json` | constructeur : profils, entrées ajoutées / modifiées / masquées |
| `prompts\t2i.json`, `i2i.json`, `i2v.json`, `s2v.json`, `actions.json` | prompts enregistrés (liste de la carte « Prompt » : ⇅ trie par nom ou par date, récents ou anciens d'abord, avec la date affichée ; 💾 enregistre, 🗑 supprime), actions vidéo ; `tri.json` : tri choisi par onglet |
| `prompt_builder_extra.json` | listes complémentaires du constructeur |

Au démarrage, si de ces données se trouvent encore dans le dossier du programme (anciennes versions), une
fenêtre propose de les **copier** ou de les **déplacer** vers `emaki.data` (copie vérifiée, version déjà
présente sauvegardée en `.bak-<date>`). « Plus tard » : elles restent utilisées à leur place actuelle.
Outil relançable à la main : `.venv\Scripts\python.exe user_data.py`. Les images et vidéos restent dans
`outputs\` (ou le dossier de sortie choisi dans chaque onglet).

**Images à partager.** Comme ComfyUI, chaque PNG généré contient ses paramètres (prompt, prompt négatif, seed,
réglages, nom de l'image de départ) : quiconque reçoit le fichier peut les lire. Dans les onglets ② et ④ :

- case **« Images à partager : ne pas écrire le prompt dans le PNG »** (⚙ Préférences de l'onglet) : le prompt, le prompt négatif
  et le nom de l'image de départ ne sont plus écrits ; le seed et les réglages restent (« Reprendre le seed ») ;
- bouton **« Copie sans métadonnées… »** (sous l'image) : copie PNG ou JPEG, retouches comprises, sans aucune
  métadonnée.

## Son → vidéo en ligne de commande

Le son → vidéo aussi (ici 15 s à partir de 0:12, avec le LoRA 4 steps) :

```bat
.venv\Scripts\python.exe s2v.py inputs\guerrier.png chant.mp3 -p "the warrior chants a fierce haka" ^
    --checkpoint models\wan2.2_s2v_14B_fp8_scaled.safetensors ^
    --audio-encoder models\wav2vec2_large_english_fp16.safetensors ^
    --text-encoder models\wan22_aio_v10.safetensors --vae models\wan22_aio_v10.safetensors ^
    --lora models\wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors --start 12 --duration 15
```

Sans LoRA : `--steps 20 --cfg 6`. Liste complète : `python s2v.py -h`.

## Dossiers

| Dossier / fichier | Contenu | Versionné |
|---|---|---|
| `models/` | modèles et configs | non |
| `sequences/` | séquences de ⑦ : un dossier par séquence (voir « Séquence (⑦) ») | non |
| `storyboards/` | storyboards : un dossier par storyboard (voir « Storyboard → film ») | non |
| `outputs/` | images, vidéos et face swaps produits (dont `images/masques/` et `images/montages/`) | non |
| `inputs/` | images de départ | non |
| `prompts/` | prompts enregistrés, profils du constructeur (`builder.json`) | non |
| `face_swap/` | modèles inswapper / GFPGAN | non |
| `gui_settings.json` | ancien emplacement des réglages (voir « Données personnelles ») | non |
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
| `s2v.py`, `wan_s2v.py` | son → vidéo Wan 2.2 S2V : segments, son, export ; réseau S2V, LoRA, encodeur audio wav2vec2 |
| `sequence.py` | séquences de ⑦ : plans enchaînés sur la dernière image, coupes (plan à image de départ propre), sauvegarde `sequence.json`, reprise, assemblage ffmpeg sans image en double (sans torch ni Tk) |
| `storyboard.py` | storyboard → film : découpe d'une planche, analyse des cases par Ollama, redessin des coupes, film par le moteur des séquences, avancement global (sans torch ni Tk) |
| `storyboard_app.py` | fenêtre « Emaki Storyboard » (depuis ⑦ ou `Storyboard.bat`) |
| `tests/` | tous les tests (rapides et d'interface), le faux Ollama, l'outil de rotation et le garde-fou Windows (voir `tests/LISEZMOI.md`) |
| `construire_exe.py` | construit `Emaki.exe` (lanceur `lanceur/` + modules du projet compilés) et `dist\Emaki\` sans sources (`Construire_exe.bat`) |
| `samplers.py` | samplers et schedulers |
| `downloads.py` | téléchargement des modèles manquants (catalogue, espace disque, reprise) |
| `face_swap_engine.py`, `gfpgan_arch.py` | face swap et réseau GFPGAN |
| `image_adjust.py`, `mask_editor.py` | retouches d'image, éditeur de masque |
| `detourage.py` | détourage du sujet (BiRefNet / ISNet, ONNX), affinage des bords, export détouré, recomposition pleine résolution |
| `paste_editor.py` | collage d'une partie d'une photo source : placement, torsion (grille façon Photoshop) et gomme, rapprochement des couleurs, reprise de la lumière de la destination, montage et masque de jonction |
| `centering.py` | Centre les fenêtres qui s'ouvrent (préférences, dialogues, éditeurs de masque et de collage, Corriger, Améliorer…) sur l'écran de la fenêtre principale, réduites si elles sont plus grandes que l'écran |
| `preferences_window.py` | Fenêtre ⚙ Préférences : pages décrites par les onglets (réglages liés à leurs variables Tk), copies de travail jusqu'à Appliquer / OK, valeurs par défaut, recherche sans accents |
| `prompt_parts.py` | prompts par catégories : ordre des cases pour Chroma et Wan, forme étiquetée, texte du modèle ; les cases sont dans `gui_app.PromptPartsEditor` |
| `fusion.py` | « Mettre à jour mes consignes » : fusion à trois voies des consignes personnalisées avec les nouvelles consignes livrées (historique, base, sauvegarde .bak) ; l'interface est dans `gui_app.py` |
| `prompt_ia.py` | « Prompt IA » : consignes et styles, appel d'Ollama en flux (sans réflexion, modèle déchargé après), lecture de la réponse (prompt, négatif, format), correction d'un prompt tapé (✨ de ② et ④ pour Chroma, de ⑤ et ⑥ pour Wan) ; erreurs expliquées, jamais d'arrêt d'Emaki |
| `reference.py` | « Partir d'une référence » : découpage en zones (SegFormer), préparation de l'image de départ, description par Ollama, fenêtre de choix |
| `portion_fit.py` | calage automatique d'une portion source sur une portion de destination (moments, IoU, déformation souple), warp pleine résolution |

## Historique

Emaki est développé avec Claude depuis le 29 septembre 2026 : préversion locale de 37 commits en 11 jours, puis
dépôt GitHub depuis le 28 novembre. Chronologie, repères et détail de la préversion : [HISTORIQUE.md](HISTORIQUE.md).

## Crédits

- Étapes d'InsightFace (détection, alignement, empreinte, inswapper) réécrites d'après insightface 0.7.3
  (licence MIT) pour fonctionner avec NumPy 2.
- Réseau GFPGAN repris de gfpgan 1.3.8 (TencentARC, licence Apache-2.0), sans dépendance à basicsr.
- Samplers et schedulers repris de ComfyUI v0.28 ; UniPC d'après comfy/extra_samplers/uni_pc.py.
- Réseau Wan 2.2 S2V et préparation du son d'après WanModel_S2V / wan_sound_to_video de ComfyUI et le code officiel
  Wan-Video/Wan2.2 (Alibaba, licence Apache-2.0).
- Checkpoints Wan 2.2 Rapid AIO : Phr00t. Chroma : lodestones.
