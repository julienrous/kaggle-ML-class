# Prédire l’achat d’un billet de concert · V2 du groupe

> **Branche PE : contrôles complémentaires.** La V2 a obtenu **0,84992 sur Kaggle**, ce qui la place 3e sur 12 équipes. Cette branche reprend le code de Julien sans changer la soumission et ajoute :
>
> - **Exécution sous Windows** : `fcntl`, qui n'existe que sous Linux et macOS, est devenu facultatif dans `iteration2.py` et `iteration2_local_weights.py`. `v2.py` tourne maintenant sous Windows.
> - **Reproductibilité** : sous Windows avec Python 3.13 et les versions de `requirements.txt`, `v2.py export` donne 6 932 achats au lieu de 6 936, et 34 lignes sur 20 000 diffèrent. L'écart vient de la plateforme (opérations en virgule flottante des modèles de boosting). Pour obtenir le CSV identique octet pour octet, il faut exécuter le code sous Linux. Attention aussi : avec `core.autocrlf=true`, git convertit les fins de ligne des CSV au format Windows à l'extraction, ce qui change leur SHA-256 sans changer leur contenu.
> - **`analyses/controles.py`** : évaluation sur les 900 utilisateurs réservés, sensibilité du seuil, du nombre d'arbres et des constantes de `ecoutes_v2.py` (rendues réglables, valeurs par défaut inchangées et vérifiées identiques), ablation par famille de variables et comparaison de 11 classifieurs, dont SVM, kNN, Random Forest et MLP. Résultats : [resultats/controles/CONTROLES.md](resultats/controles/CONTROLES.md).
>
> Commande : `python analyses/controles.py --data /chemin/vers/donnees --cache work`. Durée : environ 30 minutes sur CPU, dont 5 pour la SVM.

Le fichier à déposer sur Kaggle est [test_v2.csv](resultats/test_v2.csv). Il contient une décision d’achat pour chacune des 20 000 offres du test, dont 6 936 achats prédits. Par rapport au fichier V1 `test_maximum.csv`, 151 offres passent de 0 à 1 et 125 de 1 à 0. La V1 a obtenu **0,84589 sur Kaggle** d’après le résultat communiqué par le groupe. Les scores de la V2 ci-dessous proviennent de la validation locale.

## Ce qui change dans la prédiction

Pour une personne dont le compte musical est actif, nous calculons deux probabilités d’achat du billet, puis en prenons la moyenne à parts égales.

- La première tient compte de la place de l’artiste dans les écoutes de cette personne, notamment sur les 14 derniers jours, ainsi que des recherches et sauvegardes. Elle rapproche aussi le prix de l’offre du budget habituel. Quand la dépense habituelle manque, nous estimons une référence par tranche de capacité de dépense sur le pli d’entraînement.
- La seconde tient compte de la façon dont la personne écoute l’artiste. Elle mesure entre autres la fraction de morceau écoutée, les sauts et l’évolution de la part de cet artiste entre les écoutes récentes et plus anciennes.

Chaque probabilité combine **17,5 % de LightGBM**, **22,5 % de XGBoost**, **20 % de HistGradientBoosting** et **40 % de régression logistique additive**. Nous avons conservé les hyperparamètres de la V1. Les deux premiers modèles enrichissent le bloc de variables `reference`, les deux autres le bloc `intent`. Pour une personne sans compte actif, nous utilisons la probabilité de la V1. Dans tous les cas, nous prédisons `buy = 1` à partir de **0,4374770003055628**, seuil inclus. [Recette](resultats/v2_recette.json) · [Hyperparamètres](resultats/essais) · [Calcul des variables d’écoute](campagne/ecoutes_v2.py)

## Comparaison avec la V1

Les cinq offres d’un utilisateur restent toujours dans le même pli. Chaque ligne du tableau donne le F1 global des **25 500 prédictions hors pli** obtenues sur les 5 100 utilisateurs de développement. Nous avons choisi la V2 et son seuil sur le découpage historique, puis les avons figés avant de tester deux autres répartitions de ces mêmes utilisateurs. Chaque version conserve son propre seuil sur les trois découpages. [Scores par pli et seuils exacts](resultats/v2_validation.json)

| Découpage par utilisateur | F1 V1 | F1 V2 | Écart V2 − V1 |
|---|---:|---:|---:|
| Historique (20261119) | 0,84906 | 0,84949 | +0,00043 |
| Contrôle 1 (20261127) | 0,84539 | 0,84712 | +0,00174 |
| Contrôle 2 (20261128) | 0,84582 | 0,84681 | +0,00099 |

Sur les deux découpages de contrôle, le gain moyen est de **0,00137**. Pour estimer sa variabilité, nous avons tiré 10 000 échantillons de 5 100 utilisateurs avec remise (NumPy, graine 20261129). À chaque tirage, nous avons conservé toutes les offres des mêmes personnes pour les deux versions et les deux contrôles, recalculé les F1 et moyenné les deux écarts. Les percentiles 2,5 % et 97,5 % du gain sont **−0,00042 et +0,00313**. Cet intervalle inclut zéro. Il décrit la variabilité entre utilisateurs à modèles entraînés fixes. Le gain sur le test Kaggle reste à mesurer.

Les 900 utilisateurs réservés ont été écartés de la recherche et de tous les scores du tableau. Après avoir fixé la recette, nous avons réentraîné les modèles sur les 6 000 utilisateurs étiquetés pour produire le CSV de test.

## Reproduire le CSV de la V2

Depuis un terminal Linux ou Kaggle avec Python 3.13, clonez la branche et placez les quatre fichiers de la compétition dans un même dossier (`train.csv`, `test.csv`, `sample_submission.csv` et `music_app.json`). Dans les commandes ci-dessous, remplacez `/chemin/vers/donnees` par ce dossier. Le serveur utilisait Python 3.13.15 et les versions indiquées dans [requirements.txt](requirements.txt).

```bash
git clone --branch Julien-test-2 --single-branch https://github.com/julienrous/kaggle-ML-class.git
cd kaggle-ML-class
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python campagne/v2.py export --data /chemin/vers/donnees --out work/test_v2.csv
cmp resultats/test_v2.csv work/test_v2.csv
```

Nous avons exécuté deux exports, dont le second avec un cache de variables vide. Les deux fichiers sont identiques octet pour octet. Leur SHA-256 est `1e5883724e9badc29166bef35bba4fdb44bb92d824dd2003e59b50def5d7cdaf`.

Pour reproduire aussi les trois découpages du tableau, exécutez `python campagne/v2.py validation --data /chemin/vers/donnees --out work/validation.json`. La validation enregistre aussi une ligne par offre de développement avec son utilisateur, son pli et les deux probabilités dans `work/hors_pli_<graine>.csv.gz`. Les entraînements sont séquentiels sur CPU.

## Archives de la V1

Les deux CSV, le notebook et les résultats ci-dessous documentent la version précédente.

### Tester les prédictions de la V1 sur Kaggle

Rejoignez la compétition de la classe avec votre compte Kaggle et acceptez ses règles. Dans le tableau ci-dessous, téléchargez le CSV voulu avec **Download raw file** sur GitHub. Ouvrez la page de soumission de la compétition et déposez le fichier. Chaque CSV contient 20 000 lignes, dans l’ordre du fichier exemple, et deux colonnes, `row_id` et `buy`.

| Fichier | Usage | F1 hors pli |
|---|---|---:|
| [test_maximum.csv](resultats/test_maximum.csv) | Meilleur score observé dans la recherche | 0,849062016 |
| [test_reference.csv](resultats/test_reference.csv) | Poids fixes 20 / 20 / 20 / 40, plus stables dans le contrôle des poids | 0,848881239 |

### Refaire les prédictions dans un notebook Kaggle

1. Téléchargez [Julien.ipynb](Julien.ipynb) via **Download raw file**, puis importez ce notebook dans Kaggle.
2. Attachez les données de la compétition. Le notebook repère automatiquement le dossier sous `/kaggle/input` contenant ensemble `train.csv`, `test.csv`, `sample_submission.csv` et `music_app.json`.
3. Utilisez une session Python sur CPU et exécutez toutes les cellules. Le notebook contient le code de préparation et d’entraînement et les paramètres des quatre modèles. Une session ayant déjà NumPy, pandas, scikit-learn ≥ 1.7, LightGBM et XGBoost installés peut l’exécuter hors ligne.
4. La dernière cellule affiche le F1 global, les trois scores par pli et la comparaison des empreintes SHA-256 avec les CSV historiques. Les deux fichiers de test se trouvent dans `/kaggle/working/`. Le dépôt comprend les [versions utilisées sur le serveur](requirements.txt) avec Python 3.13.15. Si les bibliothèques d’une session diffèrent, ses prédictions peuvent aussi différer.

Pour une exécution locale, définir `FML_INPUT` avec le chemin du dossier contenant les fichiers Kaggle et `FML_OUTPUT` avec un dossier de sortie accessible en écriture, puis exécuter le même notebook. Les scripts originaux de recherche et de préparation se trouvent dans [campagne/](campagne/). Les résultats publiés ici comprennent les hyperparamètres, les poids et les scores par pli. Les données individuelles d’entraînement proviennent de l’accès de chaque participant à la compétition.

### Le résultat en chiffres

| Modèle du meilleur mélange | Variables | Poids | F1 individuel¹ | Identifiant de l’essai |
|---|---|---:|---:|---|
| LightGBM, `LGBMClassifier` | `reference` | 17,5 % | 0,846314 | `efb5b5a5ca52` |
| XGBoost, `XGBClassifier` | `reference` | 22,5 % | 0,845968 | `eb6a4a0aa4a0` |
| HistGradientBoosting de scikit-learn | `intent` | 20 % | 0,846721 | `cdb478cfe91b` |
| Régression logistique additive | `intent` | 40 % | 0,844955 | `7c2a1c464a80` |

¹ Chaque modèle individuel utilise son propre seuil optimisé sur les mêmes plis. Ses hyperparamètres, son seuil exact et ses trois scores figurent dans `resultats/essais/<identifiant>.json`.

| Choix | Identifiant | Seuil | F1 global | Pli 1 | Pli 2 | Pli 3 |
|---|---|---:|---:|---:|---:|---:|
| Maximum observé | `d3f373d5f855` | 0,4458955780795002 | **0,849062016** | 0,847815 | 0,854405 | 0,844873 |
| Référence 20 / 20 / 20 / 40 | `45473098a0ed` | 0,4464387743725988 | 0,848881239 | 0,847671 | 0,854356 | 0,844522 |

Pour le maximum observé, on calcule `0.175 × p_LightGBM + 0.225 × p_XGBoost + 0.20 × p_HistGradientBoosting + 0.40 × p_additif`. Une offre reçoit `buy = 1` si le résultat est **supérieur ou égal** au seuil du mélange. Les quatre probabilités sont celles de la classe 1. Le F1 global se calcule sur toutes les prédictions réunies par la formule `2 TP / (2 TP + FP + FN)`.

### Comment nous avons mesuré le F1

- Les données d’entraînement comprennent 6 000 utilisateurs, soit 30 000 offres étiquetées. La graine 20261119 fixe la répartition par utilisateur. Les cinq offres d’une personne restent ensemble.
- Nous avons réservé 900 utilisateurs avant la recherche. Les 5 100 autres sont répartis en trois plis de 1 700 utilisateurs chacun. Pour chaque configuration, nous avons entraîné trois fois le modèle sur deux plis, puis prédit les offres du troisième. Cela donne 25 500 probabilités **hors pli** par modèle. Chaque offre est prédite par un modèle entraîné sur d’autres utilisateurs.
- Pour chaque répartition de poids, nous avons combiné ces probabilités ligne par ligne, essayé les seuils distincts et gardé celui qui maximise le F1 global. Les trois scores par pli du tableau utilisent ce même seuil global. Toute la campagne utilise ce découpage unique.
- Les 900 utilisateurs réservés sont restés hors sélection et hors évaluation. Une fois un mélange fixé, la production du CSV réentraîne chaque modèle sur les 30 000 offres étiquetées et applique le seuil fixé aux 20 000 offres de test.

### Variables et modèles

Le bloc **reference** contient 48 variables. Il décrit l’utilisateur, le concert et l’offre (prix total, budget habituel, distance, voyage à proximité de la date), les écoutes antérieures de l’artiste et certains rangs parmi les cinq offres de la personne. Le bloc **intent** reprend ces 48 variables et ajoute 20 indicateurs d’écoute, dont les recherches volontaires, les morceaux terminés ou sautés, les jours distincts d’écoute et la récence. Les événements musicaux utilisés précèdent la date de prédiction. Le fichier `resultats/variables.csv` donne les colonnes exactes dans l’ordre utilisé.

Les trois modèles d’arbres apprennent des interactions entre variables. La régression additive combine des variables standardisées, leurs classes de quantiles et des indicateurs de valeurs manquantes. L’imputation et les transformations de cette régression sont ajustées dans chaque pli d’entraînement. La configuration gagnante utilise huit classes de quantiles et `C = 0.1946`.

### De la recherche au choix du mélange

Le précédent repère, **0,848403**, associait 75 % de HistGradientBoosting sur `reference` et 25 % de régression additive sur `intent`. Nous avons ensuite alterné les recherches Optuna pour LightGBM et XGBoost sur CPU avec nos propres plis, variables et scores. La campagne a testé 882 configurations de chacune de ces deux familles. Nous avons essayé les meilleurs candidats de chaque famille en paires et en mélanges à trois ou quatre familles, en réutilisant leurs prédictions enregistrées. Le registre complet de la campagne compte **22 944 configurations individuelles et 51 526 mélanges distincts**.

À partir du 20 / 20 / 20 / 40, une première série de 24 variantes a donné le maximum de 0,849062 en transférant 2,5 points de LightGBM à XGBoost. La recherche plus fine a ensuite couvert toutes les répartitions à ±1 point des quatre poids, par pas de 0,05 point et avec une somme de 100 %. Sur 45 961 répartitions, 34 atteignent le même maximum local de 0,848979.

**Le gain du maximum sur la référence est de 0,000181.** Pour en apprécier la stabilité, nous avons aussi choisi les poids et le seuil sur deux plis, puis évalué ce choix sur le troisième, à tour de rôle. Sur la première série locale, le F1 moyen de cette procédure est de 0,847921, contre 0,848221 avec les poids de référence et seulement le seuil ajusté. Sur la grille fine il est de 0,847626, contre 0,848221. Ce contrôle porte sur le choix des poids et du seuil. Les familles et les quatre modèles avaient déjà été sélectionnés à l’aide des mêmes données de développement. Une évaluation indépendante du choix final reste à faire.
