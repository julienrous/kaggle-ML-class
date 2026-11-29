# Rage Against the Machine Learn — prédiction d’achat d’un billet de concert

Depuis la racine du projet, reproduire la soumission V2 avec cette commande :

```bash
python campagne/v2.py export --data <dossier_kaggle> --out test_v2.csv
```

Remplacer `<dossier_kaggle>` par le chemin du dossier contenant `train.csv`, `test.csv`, `sample_submission.csv` et `music_app.json`. Le mettre entre guillemets s’il contient des espaces. Dans un environnement Python 3.13, installer les dépendances avec `python -m pip install -r requirements.txt`. Le calcul utilise le CPU et crée son cache dans `work/`.

**Reproduction à l’octet près.** Utiliser Linux, Python 3.13.15 et les versions de `requirements.txt`. Exécuter `sha256sum test_v2.csv resultats/test_v2.csv` : les deux empreintes attendues sont `1e5883724e9badc29166bef35bba4fdb44bb92d824dd2003e59b50def5d7cdaf`. Sous Windows, les essais du groupe ont donné 34 à 44 décisions différentes sur 20 000, en raison de différences numériques des modèles de boosting.

## De l’exploration à la soumission

[L’exploration de Paul-Élie](exploration/README.md) étudie les recherches et sauvegardes volontaires, les comptes sans historique d’écoute, le rapport prix/budget et les voyages proches du concert. Ses scripts, son notebook et ses figures se trouvent dans `exploration/`.

La V2 combine LightGBM (17,5 %), XGBoost (22,5 %), HistGradientBoosting (20 %) et une régression logistique additive (40 %). Pour les comptes actifs, elle moyenne deux jeux de prédictions enrichies. Pour les autres, elle utilise le mélange historique. Le seuil d’achat est 0,4374770003055628. Les 900 utilisateurs réservés rejoignent l’entraînement final après la sélection. [Recette V2](resultats/v2_recette.json) · [Paramètres des modèles](resultats/essais/)

| Soumission | F1 hors pli historique | F1 Kaggle public |
|---|---:|---:|
| [V2](resultats/test_v2.csv) | 0,84949 | 0,84992 |
| [V1](resultats/test_maximum.csv) | 0,84906 | 0,84589 |

Pour reproduire le F1 sur les trois découpages par utilisateur, exécuter `python campagne/v2.py validation --data <dossier_kaggle> --out work/validation.json`. Les [scores archivés](resultats/v2_validation.json) donnent le F1 global et par pli. [Julien.ipynb](Julien.ipynb) reproduit la V1.
