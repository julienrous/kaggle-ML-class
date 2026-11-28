"""
modeling.py - Modèles, validation croisée groupée et choix du seuil F1.

Usage (depuis le notebook) :
    from modeling import make_logreg, make_hgb, evaluate
    res = evaluate(make_hgb(num_cols, CAT_COLS), tr[num_cols + CAT_COLS], tr["buy"], tr["user_id"])
    print(res["f1"], res["threshold"], res["fold_f1"])
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42  # graine fixe -> résultats reproductibles (exigé pour les 40 points "performance")


# =============================================================================
# MODÈLES
# =============================================================================
def make_logreg(num_cols, cat_cols, C=1.0):
    """
    Régression logistique. Elle a besoin :
      - de valeurs sans NaN      -> imputation par la médiane + indicateur "était manquant"
                                    (le fait d'être manquant est souvent informatif ici)
      - de variables à la même échelle -> StandardScaler (la régularisation L2 pénalise
                                    les coefficients, donc l'échelle compte)
      - de catégories encodées   -> one-hot
    Tout est dans un Pipeline : imputation et scaling sont réappris DANS chaque fold de CV,
    donc aucune information du fold de validation ne fuit dans l'entraînement.
    """
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=C, max_iter=5000)),
    ])


def make_hgb(num_cols, cat_cols, **params):
    """
    Gradient Boosting d'arbres (version histogrammes de sklearn, proche de LightGBM).
      - gère les NaN nativement : pas d'imputation (un NaN peut partir à gauche ou à droite
        d'un split, le modèle apprend lequel est le mieux) ;
      - pas besoin de scaling (un arbre ne regarde que l'ordre des valeurs) ;
      - capte seul les interactions (ex : loin MAIS voyage prévu -> achète).
    Garde-fous contre l'overfit : learning_rate faible, arbres limités (max_leaf_nodes),
    min_samples_leaf, régularisation L2, et early stopping sur un échantillon de validation interne.
    """
    defaults = dict(
        learning_rate=0.05, max_iter=1000, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=50, random_state=SEED,
    )
    defaults.update(params)
    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    return Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(**defaults))])


# =============================================================================
# ÉVALUATION
# =============================================================================
def best_threshold(y, proba):
    """Cherche le seuil de décision qui maximise le F1 (le F1 dépend du seuil, pas l'AUC)."""
    ths = np.arange(0.05, 0.95, 0.01)
    f1s = np.array([f1_score(y, proba >= t) for t in ths])
    i = int(f1s.argmax())
    return float(ths[i]), float(f1s[i])


def evaluate(model, X, y, groups, n_splits=5):
    """
    Validation croisée GROUPÉE par utilisateur (GroupKFold) :
    les 5 lignes d'un même user sont toujours dans le même fold, comme sur Kaggle où
    les users du test n'ont jamais été vus. Sinon le score serait trop optimiste.

    Renvoie les probabilités out-of-fold (chaque ligne est prédite par un modèle qui ne l'a
    pas vue), le seuil optimal, le F1 global, le F1 par fold (stabilité) et la log-loss
    (métrique continue, moins bruitée que le F1, utile pour comparer des modèles).
    """
    cv = GroupKFold(n_splits=n_splits)
    proba = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    t, f1 = best_threshold(y, proba)
    fold_f1 = [
        f1_score(y.iloc[va], proba[va] >= t) for _, va in cv.split(X, y, groups)
    ]
    # Seuil optimal calculé fold par fold : s'il varie beaucoup, le F1 est fragile.
    fold_t = [best_threshold(y.iloc[va], proba[va])[0] for _, va in cv.split(X, y, groups)]
    return {
        "proba": proba,
        "threshold": t,
        "f1": f1,
        "fold_f1": np.round(fold_f1, 4),
        "f1_std": float(np.std(fold_f1)),
        "fold_thresholds": np.round(fold_t, 2),
        "logloss": float(log_loss(y, proba)),
    }
