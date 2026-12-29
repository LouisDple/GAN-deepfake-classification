---
marp: true
paginate: true
size: 16:9
title: Détection de deepfakes GAN — Présentation finale
---

## Slide 1 — Détecter les deepfakes faciaux au-delà des illusions
*ACTE 1 · IDÉE & ENJEU*

**De l'audit des raccourcis initiaux jusqu'au benchmark externe DF40 (Étapes 1 à 6.5)**

- **69 988 → 12 000** — Portraits vérifiés (Échantillon équilibré 0 fuite d'identité)
- **50,5 % → 5,0 %** — Erreur sous JPEG (10× plus robuste que ResNet-50 (seuil figé))
- **13,1 % – 14,7 %** — Test externe DF40 (Zéro-shot total (n = 2 000) contre 29,1 % dans le papier)

_Projet Machine Learning · Classification de deepfakes GAN & face reenactment · Dataset HQReenact & DF40_

<!-- Notes présentateur
Bienvenue à tous. Aujourd'hui, je vous raconte l'intégralité de notre projet de détection de deepfakes faciaux — c'est-à-dire des visages animés ou générés artificiellement par intelligence artificielle. Notre fil rouge est simple : obtenir un score de 100 % en laboratoire est très facile, mais construire un détecteur qui tient vraiment face à des photos compressées et à des IA jamais vues est beaucoup plus dur. Ces quinze diapositives retracent tout le chemin parcouru, de nos premières alertes méthodologiques jusqu'aux résultats finaux de l'Étape 6.5, en toute transparence — y compris là où nos modèles perdent du terrain. Question possible — « Pourquoi travailler sur 12 000 images plutôt que 70 000 ? » : parce que notre échantillon stratifié reproduit les proportions par outil à moins de 0,002 % près et la distribution de netteté des 69 988 images (test KS p = 0,93), tout en permettant des tests rigoureux et rapides.
-->


---

## Slide 2 — Un détecteur utile doit piéger des IA inconnues, pas réciter ses exemples
*ACTE 1 · IDÉE & ENJEU*

![Un détecteur utile doit piéger des IA inconnues, pas réciter ses exemples](figures/fig01_corpus_visages_fr.png)

- **Défi réel :** Les faux de demain viendront de générateurs absents de l'entraînement.
- **Notre terrain :** 6 générateurs répartis en 2 familles : warping et StyleGAN2.
- **Exigence clé :** Réglages de départ honnêtes sur images brutes non restaurées.

> **Et alors ?** On voit dès l'œil nu que les vrais portraits (en haut à gauche) sont nettement plus nets que les faux, et qu'environ 6,3 % des rendus HyperReenact sont du bruit gris corrompu : cela prouve qu'il faut auditer les images avant d'entraîner le moindre modèle.

<!-- Notes présentateur
Avant de parler d'algorithmes, regardons simplement les images. À l'écran, vous voyez un vrai portrait issu de la base FFHQ, sa version volontairement floutée pour nos tests de contrôle, et cinq faux produits par des IA de réanimation faciale (face reenactment : on transfère l'expression d'une personne sur le visage d'une autre). Cinq outils reposent sur le « warping » (déformation des pixels) et un seul — HyperReenact — utilise StyleGAN2 (reconstruction par réseau latent). Regardez surtout deux détails qui comptent pour la suite : les faux sont beaucoup plus doux que les vrais, et la case bordée de rouge en haut à droite est un fichier HyperReenact totalement raté (bruit gris statique). Question possible — « Pourquoi ne pas utiliser les images upscalées 1024×1024 du papier original ? » : parce que le logiciel de restauration GPEN1024 ajoute sa propre signature visuelle, ce qui masque les traces réelles des générateurs.
-->


---

## Slide 3 — Nos premiers scores à 100 % cachaient trois raccourcis trompeurs
*ACTE 1 · IDÉE & ENJEU*

![Nos premiers scores à 100 % cachaient trois raccourcis trompeurs](figures/fig02_piege_raccourcis_fr.png)

- **Raccourci netteté :** Sans IA, la netteté seule atteint 98,8 % (vs 98,1 % en audit).
- **Seuil fragile :** Sur un outil inconnu (LIA), jusqu'à 40 % passent inaperçus.
- **Regard biaisé :** En Phase 1, 83 % de l'attention visait le décor.

> **Et alors ?** Flouter légèrement les vrais portraits fait tomber le score de netteté de 98,8 % à 57,5 % (quasi hasard) : cela prouve qu'un score parfait en début de projet peut reposer sur une triche involontaire.

<!-- Notes présentateur
Voici la découverte qui a orienté toute la suite du projet. Très tôt, nos modèles affichaient presque 100 % de réussite. Au lieu de crier victoire, nous avons joué au détective. À gauche : une simple formule mathématique de netteté (variance du laplacien, sans réseau de neurones) sépare vrais et faux à 98,1 % ! Dès qu'on floute légèrement les vrais pour égaler la douceur des faux, cette formule s'effondre à 57,5 % — presque un pile ou face. À droite : deux failles invisibles dans les scores globaux. D'abord, sur un générateur jamais vu (LIA), l'alarme verrouillée rate 13,3 % des faux en couche 12 et jusqu'à 40 % en couche 8. Ensuite, nos cartes d'attention montraient que l'IA regardait surtout le fond (83 % hors visage, contre 66,3 % pour un regard neutre). Question possible — « Comment un modèle peut-il avoir un score de classement parfait tout en ratant 40 % des faux ? » : imaginez classer des copies sans fixer la moyenne : tous les faux restent légèrement au-dessus des vrais, mais tombent sous la barre de décision fixée trop haut.
-->


---

## Slide 4 — Six étapes progressives : verrouiller les données, geler, adapter, puis prouver
*ACTE 2 · MÉTHODOLOGIE*

![Six étapes progressives : verrouiller les données, geler, adapter, puis prouver](figures/fig03_pipeline_etapes1_6_fr.png)

- **Logique incrémentale :** Chaque étape corrige un défaut mesuré à l'étape précédente.
- **Frugalité GPU :** On réutilise les représentations gelées avant tout réglage léger.
- **Preuve causale :** L'Étape 6 isole chaque ingrédient sur le même protocole.

> **Et alors ?** Ce pipeline évite la boîte noire : on passe d'un diagnostic des biais à un test externe zéro-shot sur DF40, en mesurant exactement combien chaque décision apporte — ou coûte.

<!-- Notes présentateur
Ce schéma résume l'ensemble du projet en un coup d'œil. Plutôt que de lancer un gigantesque réseau à l'aveugle, nous avons avancé par paliers vérifiables. Après le diagnostic des pièges, l'Étape 1 verrouille les données pour éliminer toute fuite d'identité. L'Étape 2 établit des références solides avec de grands modèles visuels totalement gelés (méthode Ojha, 2023). L'Étape 3 teste un réglage ultra-léger de 0,0345 % du modèle avec recadrage du visage et entraînements sous flou et compression (méthode GenD, 2025). Les Étapes 4 et 5 combinent CLIP et DINOv2 et inspectent où le modèle regarde vraiment. Enfin, les Étapes 6 et 6.5 jouent le rôle de juge final : ablations une variable à la fois, vrais portraits appariés FFHQ et test externe sur DF40. Question possible — « Pourquoi autant d'étapes au lieu de tester directement le meilleur modèle ? » : sans étapes intermédiaires, impossible de savoir si un gain vient du recadrage, des données, de l'algorithme ou d'un simple biais.
-->


---

## Slide 5 — Zéro fuite d'identité et seuil verrouillé : les règles d'un test honnête
*ACTE 2 · MÉTHODOLOGIE*

- **1. Aucune fuite d'identité :** 12 000 images (8 400 train / 1 800 val / 1 800 test). Aucune personne source ou cible partagée entre groupes.
- **2. Échantillon fidèle :** Reproduit les 69 988 images totales : écart maximal de proportion par outil = 0,002 % (tests KS p > 0,09).
- **3. Seuil d'alarme figé :** Le seuil de décision est réglé sur un générateur de validation inédit, puis figé sans jamais regarder le test.
- **4. Métriques réalistes :** En plus de l'AUROC (classement global), on mesure toujours D-EER (%) et l'erreur réelle à seuil verrouillé.

| Protocole d'évaluation | Ce qu'il simule | Difficulté | Folds évalués |
| --- | --- | --- | --- |
| Intra-domaine (Tier 1) | Mêmes outils à l'entraînement et au test | Facile (référence papier) | 6 générateurs vus |
| Transfert 1 → 5 | Entraîné sur 1 seul outil, testé sur 5 inédits | Élevée | 6 × 5 paires |
| LOAO imbriqué (4-1-1) | 4 train / 1 val (seuil) / 1 test jamais vu | Très stricte | 6 générateurs |
| Cross-Family | Warping ↔ StyleGAN2 (HyperReenact) | Changement de famille | 2 folds asymétriques |

_Repères :  D-EER = taux d'erreur équilibré (fausses alertes = faux ratés)  ·  Fold = un découpage entraînement/test._

> **Et alors ?** En combinant séparation stricte par identité et seuil figé sur validation inédite, les scores ne peuvent plus être gonflés artificiellement par mémorisation des visages ou réglage triché.

<!-- Notes présentateur
Cette diapositive explique les garde-fous mis en place dès l'Étape 1. En deepfake, une erreur classique consiste à découper les images au hasard : le même visage finit alors dans l'entraînement et dans le test, et le modèle mémorise simplement la personne au lieu de repérer la falsification. Nous avons donc séparé strictement les identités sources ET cibles. Deuxième règle cruciale : le seuil d'alarme — c'est-à-dire la frontière entre « vrai » et « faux » — est toujours fixé sur un générateur tenu à part, puis verrouillé. Regardez le tableau : nous ne nous contentons jamais du test facile (intra-domaine) ; nous imposons quatre épreuves graduées jusqu'au saut entre familles d'IA. Notez un point d'honnêteté sur « Cross-Family » : le sens warping → latent dispose de 5 600 images d'entraînement, tandis que le sens inverse n'en a que 1 400 (HyperReenact seul). Question possible — « Que signifie exactement D-EER ? » : c'est le taux d'erreur au point d'équilibre idéal où l'on commet autant de fausses alertes que de faux ratés.
-->


---

## Slide 6 — Réglage chirurgical de 0,03 % du modèle : garder la culture générale, gagner l'armure
*ACTE 2 · MÉTHODOLOGIE*

### CNN classique naïf — *Baseline 0 · ResNet-50* (`100 % des poids (~23,5 M)`)
- Images brutes 256×256, sans flou ni JPEG.
- Apprend vite les raccourcis locaux.
- Sert de témoin d'échec en conditions réelles.

### Modèles fondation gelés — *Ojha (2023) & BIOSIG exact* (`0 % du backbone modifié`)
- CLIP (sémantique) et DINOv2 (géométrie).
- Simple frontière linéaire, RBF-SVC ou voisins.
- Préserve toute la culture visuelle générale.

### Adaptation ultra-légère — *GenD / LN-Only (2025) & Fusion* (`0,0345 % des poids (< 1 Mo)`)
- Seules les normalisations LayerNorm bougent.
- Recadrage visage + entraînements JPEG/flou.
- Fusion 50/50 de CLIP et DINOv2 sans surcoût.

_Repères :  Backbone = grand modèle pré-entraîné  ·  LayerNorm = réglage d'échelle interne  ·  RBF-SVC = frontière courbe légère  ·  Généralisation = réussir sur des données inédites._

> **Et alors ?** Geler 99,97 % de CLIP et n'ajuster que ses réglages d'échelle (LayerNorm) évite l'« oubli catastrophique » : le modèle apprend à résister à la compression sans détruire ses repères visuels universels.

<!-- Notes présentateur
Comment passer d'une photo à une décision fiable ? Nous avons confronté trois philosophies très différentes. À gauche, l'approche classique (ResNet-50) : on réentraîne tout le réseau sur nos images brutes. C'est rapide en laboratoire, mais très vulnérable aux raccourcis. Au milieu, la philosophie Ojha / BIOSIG : on prend deux géants visuels pré-entraînés — CLIP, qui comprend le sens global d'une image grâce au texte, et DINOv2, expert en géométrie et textures locales — et on ne touche à AUCUN de leurs paramètres. On pose juste un classifieur léger par-dessus. À droite, la philosophie GenD : on garde 99,97 % du géant gelé et on n'ajuste que ses minuscules boutons d'échelle internes (les LayerNorm, soit 0,0345 % des poids, moins d'un mégaoctet !), tout en recadrant le visage et en simulant flou et compression JPEG pendant l'entraînement. Question possible — « Pourquoi CLIP et DINOv2 ensemble ? » : CLIP excelle sur la cohérence sémantique globale, DINOv2 sur la finesse des textures faciales — leurs erreurs ne coïncident pas.
-->


---

## Slide 7 — L'Étape 6 isole chaque choix et ajoute l'appariement FFHQ et le test DF40
*ACTE 2 · MÉTHODOLOGIE*

### Étape 6 — Échelle causale (1 variable à la fois)
- **B0 · ResNet-50 brut** — Mesure l'effondrement d'un CNN naïf sous dégradation.
- **B1 / A1 · Gelés bruts** — Reproduit exactement BIOSIG (SVC, RF-1000T) et Ojha.
- **A2 · Gelé + crop/aug** — Isole le seul effet du recadrage et des perturbations.
- **A3 · LN-Only + CE** — Teste l'adaptation légère sans perte hypersphérique.
- **A4 · Full GenD** — Ajoute alignement et uniformité sur la sphère L2.
- **O1 / NC · Contrôles** — LoRA Q/V (0,13 %) et réentraînement total (100 %).

### Étape 6.5 — 4 leviers fidèles aux articles & Tier 5
- **4 200 vrais FFHQ appariés** — Exactes photos sources d'entraînement (100 % match, 0 fuite vers val/test).
- **5 générateurs multi-familles** — 4 warping + HyperReenact ensemble vers LIA inédit (1 fold).
- **Représentations Ojha exactes** — 768d projeté, 1024d CLS, multi-couches (L12+18+24) + SLERP.
- **Benchmark externe DF40** — n = 2 000 images (512 px, sans double recadrage), IC bootstrap 95 %.

_Repères :  CE = erreur classique  ·  LoRA = petits adaptateurs d'attention  ·  SLERP = mélange géométrique  ·  RF-1000T = 1 000 arbres  ·  Bootstrap = marge d'incertitude 95 %._

> **Et alors ?** Grâce à cette double rigueur (56 modèles-folds testés sur DF40, 34 méthodes uniques), chaque amélioration ou perte de score s'explique par une cause chiffrée plutôt que par une intuition.

<!-- Notes présentateur
Voici le cœur expérimental des Étapes 6 et 6.5. Quand un résultat est surprenant, on ne devine pas : on change une seule variable à la fois. La colonne de gauche montre notre échelle causale : partir de ResNet-50 brut, ajouter les modèles gelés, puis ajouter le recadrage et les augmentations (A2), puis activer les LayerNorm seuls (A3), puis la perte complète GenD (A4), et enfin comparer à deux témoins — LoRA sur l'attention et le réentraînement total (NC) comme contrôle négatif. La colonne de droite résume les quatre renforts fidèles aux papiers ajoutés à l'Étape 6.5 : récupérer exactement les 4 200 vrais portraits FFHQ d'origine pour l'entraînement apparié (afin de montrer au modèle le vrai et le faux du même visage !), entraîner sur 5 générateurs des deux familles au lieu d'un seul, tester les dimensions exactes d'Ojha, et évaluer l'ensemble zéro-shot sur le jeu externe DF40 (2 000 images équilibrées, sans double recadrage, avec intervalles de confiance à 95 %). Question possible — « L'appariement FFHQ n'introduit-il aucune fuite ? » : vérifié automatiquement — les 4 200 vrais appariés ne touchent strictement que le split d'entraînement.
-->


---

## Slide 8 — Sous compression JPEG, l'adaptation légère réduit l'erreur par 6,5× à 10×
*ACTE 3 · RÉSULTATS CLÉS*

![Sous compression JPEG, l'adaptation légère réduit l'erreur par 6,5× à 10×](figures/fig04_echelle_causale_jpeg_fr.png)

- **ResNet-50 s'effondre :** 50,5 % d'erreur (97,6 % de fausses alertes) : hasard pur.
- **Gelés bruts fragiles :** Ojha linéaire : 33,0 % ; BIOSIG SVC : 26,3 %.
- **Champion A3 LN-Only :** 5,04 % d'erreur (3,75 % fausses alertes) avec 0,0345 % réglés.

> **Et alors ?** L'essentiel du gain de GenD en petit régime vient du recadrage, des entraînements compressés et des LayerNorms : la version simplifiée A3 bat même Full GenD (5,04 % contre 7,79 %).

<!-- Notes présentateur
Passons aux résultats concrets. Imaginez qu'une image circule sur les réseaux sociaux : elle est automatiquement recompressée en JPEG. Sur ce graphique, les barres grises représentent l'erreur sur image propre ; les barres colorées montrent l'erreur sur la même image compressée en JPEG qualité 40, avec l'alarme verrouillée sans réajustement. Le résultat est sans appel : en haut, ResNet-50 explose à 50,5 % d'erreur — il classe presque toutes les vraies photos comme fausses ! Les modèles gelés sans entraînement au JPEG (Ojha et BIOSIG) perdent aussi fortement (26 à 33 %). En bas, notre champion A3 (LayerNorm seuls + recadrage + augmentations) divise l'erreur par 10 par rapport à ResNet-50 et par 6,5 par rapport à Ojha linéaire (5,04 %). Détail scientifiquement précieux : A3 fait mieux que la version complète Full GenD (7,79 %), preuve qu'à cette taille de dataset, la simplicité gagne. Question possible — « Pourquoi l'erreur propre monte-t-elle un peu (0,12 % → 2,58 %) pour A3 ? » : parce que A3 n'a plus le droit de tricher sur le flou natif et le décor.
-->


---

## Slide 9 — La fusion par rang sauve les modèles gelés (3,67 % JPEG) ; le réentraînement total échoue
*ACTE 3 · RÉSULTATS CLÉS*

![La fusion par rang sauve les modèles gelés (3,67 % JPEG) ; le réentraînement total échoue](figures/fig05_robustesse_degradations_fr.png)

- **Fusion par rang gratuite :** BIOSIG SVC CLIP+DINOv2 : 3,67 % JPEG, 2,17 % flou, 1,96 % 64 px.
- **Sans réentraînement GPU :** Remplace la moyenne brute (15,6 % → 3,67 % sous JPEG).
- **Oubli catastrophique prouvé :** Tout réentraîner dégrade la validation de 0,33 % à 21,0 %.

> **Et alors ?** À gauche, combiner le rang des scores de deux IA gelées efface presque la dérive de seuil ; à droite, modifier 100 % des poids fait exploser l'erreur dès l'époque 2 — justifiant le gel à 99,97 %.

<!-- Notes présentateur
Deux résultats majeurs se répondent sur cette diapositive. À gauche, nous avons testé une astuce post-hoc totalement gratuite (zéro entraînement GPU) : au lieu de moyenner les scores bruts de CLIP et DINOv2 — qui n'ont pas la même échelle sous compression — on combine leurs classements relatifs (fusion par rang 50/50). Regardez les barres vertes : sur BIOSIG RBF-SVC, l'erreur JPEG s'écroule de 15,6 % à 3,67 % (2,5 % de fausses alertes seulement), le flou fort reste à 2,17 % et l'image réduite à 64 pixels descend à 1,96 % ! À droite, c'est notre contrôle négatif : que se passe-t-il si on débloque 100 % de CLIP (304 millions de paramètres) ? Sur le fold le plus difficile, l'erreur de validation bondit de 0,33 % à l'époque 1 jusqu'à 21,0 % à l'époque 4. Question possible — « Alors pourquoi le contrôle négatif affiche-t-il de bons scores en test ? » : uniquement parce que notre arrêt automatique (early stopping) a sauvegardé l'époque 1, quand les poids étaient encore presque gelés !
-->


---

## Slide 10 — DINOv2 se focalise sur le visage (×3 vs Phase 1) ; LoRA recentre CLIP
*ACTE 3 · RÉSULTATS CLÉS*

![DINOv2 se focalise sur le visage (×3 vs Phase 1) ; LoRA recentre CLIP](figures/fig06_attention_faciale_patchcam_fr.png)

- **Piège de mesure résolu :** Recadrer à 1,3× change la surface : C/B = 1,00× est neutre.
- **DINOv2 ancré sur le visage :** Atteint 1,14× à 1,25× (contre 0,40× en Phase 1 : ×3 mieux).
- **Limite résiduelle de CLIP :** LN-Only garde 0,77× (bords) ; LoRA Q/V remonte à 0,94× / 1,11×.

> **Et alors ?** Normaliser par la surface corrige un faux paradoxe et confirme une vraie limite architecturale : seul le réglage de l'attention (LoRA Q/V) déplace physiquement le regard de CLIP vers le visage.

<!-- Notes présentateur
Nous voulions être sûrs que nos meilleurs scores ne venaient pas encore de l'arrière-plan. Pendant l'analyse, nous avons d'abord corrigé un piège géométrique : sur une image déjà recadrée autour du visage, une boîte fixe de 58 % coupe le front et le menton et compte 43 % du visage comme du « bord » ! Nous utilisons donc le ratio C/B normalisé par la surface : en dessous de 1,00×, le modèle regarde trop le décor ; au-dessus de 1,00×, il regarde vraiment le visage. Les résultats sont limpides : DINOv2 (en vert) vise clairement le visage (1,14× à 1,25×, trois fois mieux que le 0,40× de la Phase 1). En revanche, CLIP LN-Only entraîné sur warping → latent reste à 0,77× : ses boutons d'échelle ne modifient pas les poids d'attention ! Activer LoRA sur les projections Q et V corrige en partie ce biais (0,94× en couche finale, soit -4,9 points d'énergie périphérique, et 1,11× en couche 12). Question possible — « LoRA bat-il LN-Only sur la performance ? » : pas en score global (9,83 % vs 5,04 % sous JPEG), car il adapte plus de paramètres sur un petit dataset.
-->


---

## Slide 11 — Face au papier HQReenact : parité en intra-domaine, prudence entre niveaux
*ACTE 4 · DATASET ORIGINAL*

![Face au papier HQReenact : parité en intra-domaine, prudence entre niveaux](figures/fig07_comparaison_5_niveaux_biosig_fr.png)

- **Niveau 1 : parité exacte :** CLIP SVC : 0,00 % vs 0,19 % papier ; DINOv2 : 0,39 % vs 0,03 %.
- **Niveaux 2–3 : valeur ajoutée :** Outils inédits et stress tests JPEG/flou absents du papier.
- **Niveau 4 : repère zéro-shot :** Effort (5,03 %) et DeiTFake (40,85 %) ont 0 image HQReenact.
- **Niveau 5 : même hiérarchie :** CLIP domine largement DINOv2 sur DF40 dans les deux études.

> **Et alors ?** Comparer nos 0,17 % intra-HQ aux 5,03 % zéro-shot d'Effort serait trompeur : seul ce classement par niveau garantit une comparaison scientifique équitable avec le papier original.

<!-- Notes présentateur
Passons à la confrontation honnête avec le papier d'origine du dataset HQReenact (BIOSIG 2026). Il est essentiel de ne jamais comparer des pommes et des oranges : le papier travaille sur des images upscalées 1024×1024 par GPEN1024 (avec les 361 rendus ratés HyperReenact supprimés), tandis que nous travaillons sur les sorties brutes 256×256. Nous avons donc rangé toutes les expériences en cinq niveaux de difficulté. Au niveau 1 (générateurs vus), notre reproduction exacte retrouve exactement les chiffres du papier (moins de 0,4 % d'erreur). Aux niveaux 2 et 3, nous comblons des angles morts du papier : générateurs jamais vus et compression sévère. Au niveau 4, les détecteurs SOTA Effort (5,03 %) et DeiTFake (40,85 %) n'ont jamais vu HQReenact — impossible de dire qu'on les « bat » sur nos tests internes. Enfin, au niveau 5 (sortir de HQReenact vers DF40), la hiérarchie est identique : CLIP écrase DINOv2. Question possible — « Pourquoi nos erreurs DF40 (13,1 %) sont-elles plus basses que celles du papier (29,1 %) ? » : car df40_val_hf est un échantillon léger de 2 000 images déjà recadrées et que nos images brutes évitent le décalage GPEN1024.
-->


---

## Slide 12 — Sur le dataset externe DF40, les modèles gelés dominent — mais l'Étape 6.5 rattrape l'écart
*ACTE 4 · DATASET ORIGINAL*

![Sur le dataset externe DF40, les modèles gelés dominent — mais l'Étape 6.5 rattrape l'écart](figures/fig08_confrontation_df40_tier5_fr.png)

- **Podium 100 % gelé :** BIOSIG SVC : 13,12 % ; Ojha LP : 13,58 % (IC qui se recoupent).
- **GenD seul en retrait :** 19,32 % (Full GenD) et 19,38 % (A3) en cross-family.
- **Rattrapage Étape 6.5 :** E2 SVC 13,90 % et P3 LN-Only 14,70 % (5 générateurs*).

> **Et alors ?** Notre reproduction d'Ojha est un franc succès (statistiquement égale à BIOSIG SVC sur CLIP et devant sur DINOv2), mais un GenD adapté sur peu d'outils perd en généralisation externe tant qu'il n'est pas diversifié.

<!-- Notes présentateur
Voici la diapositive la plus honnête et la plus importante de toute la présentation. Nous avons évalué tous nos modèles zéro-shot sur 2 000 visages externes de DF40 — couvrant d'autres familles comme le face-swapping, la diffusion et l'édition faciale. Fait crucial : nous avons corrigé le recadrage externe pour qu'aucun modèle ne subisse de double zoom (external_face_crop_applied = False partout). Verdict sans détour : ce sont les modèles CLIP totalement gelés qui gagnent la médaille d'or — BIOSIG RBF-SVC (13,12 %) et Ojha linéaire (13,58 %, intervalles largement confondus). Sur DINOv2, Ojha linéaire (26,0 %) bat même les deux classifieurs du papier (28,0 % et 29,9 %). À l'inverse, nos premiers modèles GenD et A3 entraînés sur 1 à 4 outils de reenactment reculent autour de 19,3 % et souffrent d'une forte dérive de seuil (40 à 49 % d'erreur à seuil figé). Bonne nouvelle finale : dès l'Étape 6.5, en combinant 5 générateurs et les vrais appariés FFHQ (en violet), E2 remonte à 13,90 % et P3 à 14,70 % ! Question possible — « Est-ce que GenD était mal codé ? » : non, nos ablations prouvent que c'est un vrai phénomène de spécialisation sur petit dataset.
-->


---

## Slide 13 — Pourquoi GenD perdait sur DF40 — et comment l'Étape 6.5 réconcilie les deux mondes
*ACTE 4 · DATASET ORIGINAL*

![Pourquoi GenD perdait sur DF40 — et comment l'Étape 6.5 réconcilie les deux mondes](figures/fig09_compromis_robustesse_vs_df40_fr.png)

- **Spécialisation étroite :** Adapter CLIP sur 1 à 4 outils dégrade DF40 (13,6 % → 23,0 % même brut).
- **Effet volume clair :** Sur 4 outils, LoRA score 16,1 % ; sur 1 seul, il chute à 26,2 %.
- **Zone idéale atteinte* :** E2 [SVC], E1 [LP] et P3 cumulent < 5,5 % JPEG et < 15,5 % DF40.

> **Et alors ?** On ne doit plus choisir entre robustesse compression et transfert externe : enrichir un modèle sobre avec 5 générateurs variés, des vrais appariés et des augmentations place les modèles dans la zone verte.

<!-- Notes présentateur
Pourquoi nos premiers modèles GenD perdaient-ils face à BIOSIG sur DF40 ? Nous avons vérifié trois hypothèses : d'abord, le prétraitement crop/aug seul coûte déjà cher sur DF40 (A2 gelé + crop/aug grimpe à 23,65 % contre 13,58 % pour Ojha brut). Ensuite, même sans crop ni augmentation, adapter les LayerNorms sur seulement 1 à 4 générateurs de reenactment (A4-raw : 23,02 %) spécialise CLIP sur ce seul sous-domaine au détriment du face-swap et de la diffusion de DF40 ! L'effet taille est flagrant : LoRA Q/V obtient 16,1 % sur DF40 entraîné sur 4 outils, contre 26,2 % sur 1 seul. Enfin, l'appariement FFHQ + SLERP seul (P1) améliore un peu le propre et DF40 (19,32 % → 18,70 %) mais dégrade le flou (10,04 % → 13,67 %). Ce graphique Pareto montre la solution : les modèles de l'Étape 6.5 (en vert, sur 5 générateurs*) combinent enfin les deux qualités : très robustes au JPEG (3 à 5,3 %) et très forts sur DF40 (13,9 à 15,3 %). Question possible — « Attention, ces points verts sont sur 1 seul fold ? » : oui, exactement ! C'est indiqué par l'astérisque et c'est une limite que nous assumons à la slide suivante.
-->


---

## Slide 14 — Quatre limites claires et une feuille de route réaliste pour la suite
*ACTE 5 · LIMITES & PERSPECTIVES*

| Limite mesurée | Piste d'amélioration priorisée |
| --- | --- |
| **1. Dérive de seuil externe** : Sur DF40, l'erreur à seuil figé grimpe (39–49 % sur GenD/A3) à cause des faux positifs (70–90 %). | **P1 · Calibration cible** : Normalisation par rang et recalibrage léger sur petit lot cible non étiqueté. |
| **2. Un seul fold multi-familles** : Les champions Étape 6.5 (E2, P3) sont validés sur 5 outils → LIA (1 fold, n=300). | **P1 · Validation 6 folds** : Étendre le protocole 5 générateurs + apparié aux 6 outils + ajouter un jeu DFF. |
| **3. Bruit natif HyperReenact** : 6,3 % train / 6,7 % test sont des images corrompues (bruit gris), absentes du papier nettoyé. | **P2 · Filtrage qualité** : Détecter et séparer automatiquement les rendus corrompus pour isoler les vrais visages. |
| **4. Compromis flou & attention** : E3 [LP] souffre sous flou (31,0 % Err ; 23,7 % en SVC) ; CLIP LN-Only reste à 0,77× en w2l. | **P2 · Diversification** : Ajouter flou fort + détecteur facial adaptatif et tester sur des vidéos réelles / diffusion. |

> **Et alors ?** Aucun résultat n'est définitif tant que le seuil externe et la diversité des jeux de test ne sont pas sécurisés : la priorité n°1 est la calibration en production et la validation sur plusieurs datasets externes (DF40 + DFF).

<!-- Notes présentateur
Pour rester pleinement rigoureux, cette diapositive met face à face nos quatre limites mesurées et nos quatre pistes d'amélioration priorisées. Priorité numéro 1 : la dérive de seuil en transfert externe. Sur DF40, le classement (D-EER) de P3 est excellent à 14,7 %, mais avec son seuil figé sur HQReenact, il déclenche 70 % de fausses alertes (39 % d'erreur globale) ! La fusion par rang ou un recalibrage sans étiquette sur un petit lot du nouveau domaine corrige déjà ce problème. Deuxième priorité : nos meilleurs résultats Étape 6.5 reposent sur un seul fold (5 outils vers LIA, 300 images de test) — il faudra le généraliser aux 6 outils et télécharger DFF pour compléter le niveau 5 du papier original. Troisième point : nettoyer ou isoler les ~6,5 % de rendus corrompus HyperReenact. Quatrième point : renforcer la tolérance au flou fort (où E3 multi-couches monte à 31 % d'erreur) et étendre le benchmark aux images générées par modèles de diffusion récents. Question possible — « Si vous ne deviez lancer qu'une seule action demain ? » : évaluer E2 et P3 en validation croisée complète 6 folds + DFF avec calibration de seuil dédiée.
-->


---

## Slide 15 — Quatre leçons durables pour détecter les deepfakes avec rigueur
*ACTE 5 · CONCLUSION*

- **01. Douter des « 100 % »** — Un test facile masque toujours un raccourci (netteté 98,1 %, décor 83 %, faux ratés 40 %).
- **02. Geler protège la généralisation** — Ojha CLIP gelé égale BIOSIG sur DF40 (13,58 % vs 13,12 %) et bat le papier sur DINOv2.
- **03. La sobriété bat la force brute** — Ajuster 0,0345 % + aug divise l'erreur JPEG par 10× ; tout réentraîner provoque l'oubli.
- **04. Diversifier réconcilie les objectifs** — 5 générateurs + vrais FFHQ appariés réunissent robustesse JPEG (3,0–5,3 %) et DF40 (13,9–15,3 %).

> Recommandation opérationnelle :  Privilégier un détecteur sobre CLIP (E2 Ojha + Aug + Apparié ou P3 LN-Only + Apparié) couplé à une fusion par rang CLIP+DINOv2 (3,67 % JPEG, 2,17 % flou, 1,96 % 64 px) et une calibration du seuil cible.

*Merci pour votre attention — place aux questions et à la discussion critique.*

<!-- Notes présentateur
Pour conclure, si vous ne deviez retenir que quatre idées de ce projet : Un : méfiez-vous toujours des scores parfaits au démarrage — c'est notre audit initial qui a sauvé la crédibilité de l'étude. Deux : les modèles fondation gelés restent redoutablement efficaces pour sortir de son domaine d'entraînement — notre reproduction d'Ojha égale exactement la référence BIOSIG sur DF40. Trois : en régime de données limité, la chirurgie légère (0,0345 % des paramètres) et les bonnes augmentations écrasent à la fois ResNet-50 et le réentraînement total. Quatre : la vraie percée vient du duo diversité des générateurs + vrais portraits appariés + calibration du seuil. Notre recommandation concrète pour un déploiement réaliste est écrite en bas : combiner un socle sobre (E2 ou P3), une fusion par rang CLIP+DINOv2 et un suivi de la dérive de seuil. Je vous remercie et je suis ravi de répondre à toutes vos questions. Question possible — « Quel modèle déployer dès demain si vous n'en gardez qu'un ? » : si la priorité est le transfert vers des domaines inconnus, CLIP gelé + fusion par rang ; si l'on maîtrise 5 générateurs et l'appariement FFHQ, E2 ou P3 avec calibration du seuil cible.
-->
