# Contrôles complémentaires de la V2

Produit par `python analyses/controles.py`. Plis par utilisateur de Julien (graine 20261119) : 5 100 utilisateurs de développement en 3 plis, 900 utilisateurs réservés jamais utilisés pendant la recherche. « Hors pli » = F1 global des prédictions hors pli sur le développement, au meilleur seuil. « Réserve » = modèle entraîné sur les 5 100 utilisateurs, seuil figé sur le hors pli, évalué une fois sur les 900 utilisateurs réservés (4 500 offres).

## 1. Évaluation sur les 900 utilisateurs réservés

| Version | F1 hors pli (dév.) | F1 réserve (seuil figé) | IC 95 % réserve | F1 Kaggle public |
|---|---:|---:|---:|---:|
| V1 | 0,8491 | **0,8494** | [0,8356 ; 0,8629] | 0,84589 |
| V2 | 0,8495 | **0,8520** | [0,8385 ; 0,8651] | 0,84992 |

Gain V2 − V1 sur la réserve : 0,0027 (IC 95 % [-0,0023 ; 0,0078], positif dans 85% des tirages). Bootstrap de 2000 tirages d'utilisateurs.

## 2. Seuil et nombre d'arbres face à la taille d'entraînement

Seuil figé de la V2 : 0,4375. Achats réels dans la réserve : 1497.

| Entraînement | Proba moyenne | Achats prédits | F1 seuil figé | Seuil idéal | F1 seuil idéal | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| 2 plis sur 3 (sans le pli 1) | 0,3229 | 1514 | 0,8482 | 0,3472 | 0,8497 | 0,2324 |
| 2 plis sur 3 (sans le pli 2) | 0,3263 | 1511 | 0,8491 | 0,3568 | 0,8536 | 0,2283 |
| 2 plis sur 3 (sans le pli 3) | 0,3279 | 1534 | 0,8552 | 0,4371 | 0,8556 | 0,2278 |
| 5 100 utilisateurs | 0,3259 | 1517 | 0,8520 | 0,3360 | 0,8552 | 0,2280 |
| 5 100 utilisateurs, itérations x0.75 | 0,3258 | 1520 | 0,8512 | 0,3337 | 0,8542 | 0,2292 |
| 5 100 utilisateurs, itérations x1.5 | 0,3259 | 1515 | 0,8519 | 0,3203 | 0,8567 | 0,2271 |

## 3. Sensibilité aux constantes de `ecoutes_v2.py`

| Variante | F1 hors pli | F1 réserve |
|---|---:|---:|
| Constantes de Julien | 0,8491 | 0,8509 |
| Pseudo-comptes divisés par 2 | 0,8490 | 0,8517 |
| Pseudo-comptes multipliés par 2 | 0,8490 | 0,8534 |
| Pseudo-comptes nuls | 0,8489 | 0,8534 |
| Saut sous 20 % du morceau | 0,8490 | 0,8522 |
| Saut sous 40 % du morceau | 0,8495 | 0,8521 |
| Récent = 7 jours | 0,8484 | 0,8474 |
| Récent = 30 jours | 0,8470 | 0,8462 |

## 4. Apport des familles de variables

**HistGradientBoosting (paramètres de Julien)** — ajout cumulatif puis retrait d'une famille du modèle complet.

| Ajout de la famille | Contenu | Nb var. | F1 hors pli | AUC | F1 réserve |
|---|---|---:|---:|---:|---:|
| + base | Profil, concert et offre bruts (âge, budget, prix, visites, wishlist…) | 20 | 0,5400 | 0,6696 | 0,5462 |
| + offer | Offre retravaillée : prix total, prix/budget, distance, voyage près de la date | 31 | 0,5892 | 0,7465 | 0,5839 |
| + relative | Rangs parmi les 5 offres de la personne (visites, wishlist, prix, distance) | 35 | 0,5897 | 0,7463 | 0,5867 |
| + music | Écoutes de l'artiste (volume, part, recherches, sauvegardes, récence, genre) | 48 | 0,8459 | 0,9588 | 0,8472 |
| + musicrel | Rangs des écoutes parmi les 5 artistes de la personne | 51 | 0,8450 | 0,9583 | 0,8432 |
| + listen | Intention d'écoute : morceaux finis/sautés, jours distincts, écoutes pondérées | 71 | 0,8452 | 0,9590 | 0,8435 |
| + catalog | Position de l'artiste dans tout le catalogue écouté | 77 | 0,8426 | 0,9585 | 0,8387 |
| + peer | Écart aux autres offres de la personne | 86 | 0,8434 | 0,9585 | 0,8437 |
| + context | Contexte : dates signées, genre déclaré | 100 | 0,8432 | 0,9585 | 0,8393 |
| + v2 | Variables V2 : parts d'écoute récentes, budget par tranche, qualité d'écoute | 123 | 0,8460 | 0,9601 | 0,8514 |

| Famille retirée du modèle complet | F1 hors pli |
|---|---:|
| − base | 0,8423 |
| − offer | 0,8461 |
| − relative | 0,8465 |
| − music | 0,8473 |
| − musicrel | 0,8463 |
| − listen | 0,8457 |
| − catalog | 0,8452 |
| − peer | 0,8465 |
| − context | 0,8464 |
| − v2 | 0,8432 |

**Régression logistique additive (paramètres de Julien)** — ajout cumulatif puis retrait d'une famille du modèle complet.

| Ajout de la famille | Contenu | Nb var. | F1 hors pli | AUC | F1 réserve |
|---|---|---:|---:|---:|---:|
| + base | Profil, concert et offre bruts (âge, budget, prix, visites, wishlist…) | 20 | 0,5360 | 0,6595 | 0,5460 |
| + offer | Offre retravaillée : prix total, prix/budget, distance, voyage près de la date | 31 | 0,5884 | 0,7445 | 0,5905 |
| + relative | Rangs parmi les 5 offres de la personne (visites, wishlist, prix, distance) | 35 | 0,5887 | 0,7437 | 0,5896 |
| + music | Écoutes de l'artiste (volume, part, recherches, sauvegardes, récence, genre) | 48 | 0,8416 | 0,9568 | 0,8438 |
| + musicrel | Rangs des écoutes parmi les 5 artistes de la personne | 51 | 0,8422 | 0,9568 | 0,8455 |
| + listen | Intention d'écoute : morceaux finis/sautés, jours distincts, écoutes pondérées | 71 | 0,8447 | 0,9586 | 0,8448 |
| + catalog | Position de l'artiste dans tout le catalogue écouté | 77 | 0,8446 | 0,9584 | 0,8420 |
| + peer | Écart aux autres offres de la personne | 86 | 0,8430 | 0,9581 | 0,8432 |
| + context | Contexte : dates signées, genre déclaré | 100 | 0,8429 | 0,9580 | 0,8454 |
| + v2 | Variables V2 : parts d'écoute récentes, budget par tranche, qualité d'écoute | 123 | 0,8433 | 0,9582 | 0,8474 |

| Famille retirée du modèle complet | F1 hors pli |
|---|---:|
| − base | 0,8391 |
| − offer | 0,8387 |
| − relative | 0,8440 |
| − music | 0,8430 |
| − musicrel | 0,8436 |
| − listen | 0,8419 |
| − catalog | 0,8437 |
| − peer | 0,8445 |
| − context | 0,8432 |
| − v2 | 0,8429 |

## 5. Comparaison de classifieurs

Mêmes variables pour tous (bloc intent (68 variables)). Pour chaque famille, la grille est évaluée en hors pli ; seul le meilleur réglage (en gras) est ensuite évalué sur la réserve.

| Famille | Réglage | F1 hors pli | F1 plis 1/2/3 | AUC | F1 réserve | F1 Kaggle | Temps (s) |
|---|---|---:|---|---:|---:|---:|---:|
| Régression logistique | C=0.01 | 0,8262 | 0,831 / 0,828 / 0,819 | 0,9501 | — | — | 1 |
| Régression logistique | C=0.1 | 0,8342 | 0,838 / 0,838 / 0,826 | 0,9539 | — | — | 2 |
| Régression logistique | C=1.0 | **0,8355** | 0,838 / 0,841 / 0,827 | 0,9543 | 0,8363 | — | 2 |
| Régression logistique additive | 8 classes, C=0.1946 (Julien) | **0,8449** | 0,846 / 0,851 / 0,838 | 0,9586 | 0,8446 | — | 14 |
| Naive Bayes gaussien | défaut | **0,7235** | 0,733 / 0,725 / 0,712 | 0,8644 | 0,7275 | — | 1 |
| k plus proches voisins | k=25 | **0,7794** | 0,784 / 0,786 / 0,768 | 0,9207 | 0,7863 | — | 2 |
| k plus proches voisins | k=75 | 0,7753 | 0,779 / 0,779 / 0,767 | 0,9201 | — | — | 3 |
| k plus proches voisins | k=200 | 0,7638 | 0,763 / 0,769 / 0,760 | 0,9133 | — | — | 4 |
| SVM à noyau RBF | C=0.3 | 0,8237 | 0,827 / 0,829 / 0,815 | 0,9481 | — | — | 122 |
| SVM à noyau RBF | C=1.0 | **0,8298** | 0,829 / 0,837 / 0,824 | 0,9514 | 0,8401 | — | 103 |
| SVM à noyau RBF | C=3.0 | 0,8284 | 0,830 / 0,834 / 0,822 | 0,9505 | — | — | 99 |
| Réseau de neurones (MLP) | couches (64,), alpha=0.001 | **0,8338** | 0,837 / 0,836 / 0,828 | 0,9534 | 0,8393 | — | 10 |
| Réseau de neurones (MLP) | couches (64, 32), alpha=0.01 | 0,8328 | 0,837 / 0,841 / 0,821 | 0,9522 | — | — | 10 |
| Random Forest | feuille>=3 | **0,8150** | 0,814 / 0,819 / 0,812 | 0,9401 | 0,8043 | — | 16 |
| Random Forest | feuille>=10 | 0,8086 | 0,809 / 0,813 / 0,804 | 0,9375 | — | — | 14 |
| Random Forest | feuille>=30 | 0,7962 | 0,798 / 0,802 / 0,788 | 0,9307 | — | — | 13 |
| Extra Trees | feuille>=3 | **0,8240** | 0,829 / 0,827 / 0,816 | 0,9456 | 0,8238 | — | 47 |
| Extra Trees | feuille>=10 | 0,8217 | 0,823 / 0,828 / 0,813 | 0,9454 | — | — | 42 |
| HistGradientBoosting | paramètres de Julien | **0,8467** | 0,847 / 0,852 / 0,841 | 0,9593 | 0,8460 | — | 6 |
| LightGBM | paramètres de Julien | **0,8438** | 0,844 / 0,848 / 0,839 | 0,9585 | 0,8408 | — | 3 |
| XGBoost | paramètres de Julien | **0,8437** | 0,844 / 0,847 / 0,840 | 0,9588 | 0,8459 | — | 6 |
| Mélange V1 de l'équipe | 4 modèles | **0,8489** | 0,847 / 0,854 / 0,845 | 0,9602 | 0,8494 | 0,84589 | — |
| Mélange V2 de l'équipe | 4 modèles x 2 vues | **0,8491** | 0,849 / 0,855 / 0,843 | 0,9610 | 0,8520 | 0,84992 | — |
