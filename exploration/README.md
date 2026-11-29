# Exploration préliminaire (Paul-Élie)

Ce dossier rassemble le travail fait à la main avant le modèle final : lecture des données, première régression, puis premiers modèles et contrôles d'overfitting. Il sert à expliquer **pourquoi** les variables du modèle final existent.

## Contenu

| Fichier | Rôle |
|---|---|
| `explorations.ipynb` | Lecture du JSON des écoutes, première régression logistique (F1 0,7475 en validation croisée groupée par utilisateur), analyse des coefficients et des taux d'achat |
| `features.py` | Variables rangées en quatre questions : goût (écoutes), intention (wishlist, visites, voyage), accès (distance, date), prix |
| `modeling.py` | Régression logistique et gradient boosting dans des pipelines scikit-learn, validation croisée groupée par utilisateur, choix du seuil F1 |
| `diagnostics.py` | Contrôles de fuite (cible permutée, validation adversariale, chronologie) et courbes de validation et d'apprentissage |
| `figures/` | Courbes produites par `diagnostics.py` |

## Ce que l'exploration a montré

- **Le nombre d'écoutes seul trompe** : son coefficient est négatif, à cause de l'autoplay. Ce qui signale un fan, c'est d'avoir **cherché** ou **sauvegardé** l'artiste.
- **Les personnes sans écoutes achètent beaucoup** : 50 % contre 31 % pour les comptes actifs. Un compte vide veut dire « pas d'information », pas « pas fan ».
- **Le palier de prix pèse plus que la remise**, d'où un ratio prix / budget habituel.
- **Un voyage n'est un signal que s'il est prévu près de la date du concert.**

| Étape | F1 (validation croisée groupée) |
|---|---:|
| Prédire « achat » pour tout le monde | ≈ 0,50 |
| Première régression logistique (17 variables) | 0,7475 |
| Régression logistique, `features.py` | ≈ 0,811 |
| Gradient boosting, `features.py` | ≈ 0,841 |

## Exécuter

Les fichiers de la compétition (`train.csv`, `test.csv`, `music_app.json`) sont attendus à la racine du dépôt.

```bash
python exploration/diagnostics.py                 # données à la racine du dépôt
python exploration/diagnostics.py --data /chemin  # ou dans un autre dossier
```

Le notebook s'ouvre depuis le dossier `exploration/`. Sa première cellule définit `DATA = Path("..")`. Il faut la modifier si les données sont ailleurs.
