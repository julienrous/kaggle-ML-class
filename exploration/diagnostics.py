"""
diagnostics.py - Contrôles de fuite (leakage) et courbes de validation / d'apprentissage.

Lancer :  python exploration/diagnostics.py [--data DOSSIER]
          (DOSSIER contient train.csv, test.csv et music_app.json ; par défaut la racine du dépôt)
Sorties : résultats des tests dans la console + figures PNG dans exploration/figures/

PARTIE A - FUITES : on vérifie qu'aucune information "du futur" ou "de la cible" n'entre
dans les features, et que la validation imite bien le test (utilisateurs jamais vus).
PARTIE B - OVERFIT : courbes score(train) vs score(validation) quand on fait varier
la complexité du modèle ou la quantité de données.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict

from features import CAT_COLS, all_num_cols, build_features, flatten_plays, load_data
from modeling import SEED, make_hgb, make_logreg

FIG_DIR = Path(__file__).resolve().parent / "figures"
# Palette (2 séries : train = bleu, validation = orange) et encres de texte
C_TRAIN, C_VAL = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# =============================================================================
# Outils
# =============================================================================
def fast_best_f1(y, p):
    """
    F1 maximal sur tous les seuils, en version vectorisée (beaucoup plus rapide que de
    boucler sur f1_score : on en a besoin des milliers de fois pour les courbes).
    Principe : on trie les probabilités ; prédire 1 pour les k plus grandes donne
    TP = nb de vrais 1 parmi elles, et F1 = 2TP / (k + nb total de 1).
    """
    y = np.asarray(y)
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    return float((2 * tp / (k + y.sum())).max())


def cv_splits(X, y, groups, seed=SEED):
    """Découpage de référence : groupé par utilisateur + même taux d'achat dans chaque fold."""
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def plot_train_val(ax, x, tr_mean, va_mean, va_std=None, logx=False, mark_best=True):
    """Trace train vs validation (+ bande ±1 écart-type entre folds) avec étiquettes directes."""
    ax.plot(x, tr_mean, color=C_TRAIN, lw=2, marker="o", ms=4, label="Train")
    ax.plot(x, va_mean, color=C_VAL, lw=2, marker="o", ms=4, label="Validation (CV)")
    if va_std is not None:
        ax.fill_between(x, va_mean - va_std, va_mean + va_std, color=C_VAL, alpha=0.15, lw=0)
    if logx:
        ax.set_xscale("log")
    if mark_best:
        i = int(np.nanargmax(va_mean))
        ax.axvline(x[i], color=INK2, lw=1, ls="--")
        ax.annotate(f"meilleur CV = {va_mean[i]:.3f}", (x[i], va_mean[i]),
                    textcoords="offset points", xytext=(6, -14), color=INK, fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="best")  # "best" = place sans chevaucher les courbes


# =============================================================================
# PARTIE A - CONTRÔLES DE FUITE
# =============================================================================
def leakage_checks(train, test, app, tr, te, num):
    print("=" * 70, "\nPARTIE A - CONTRÔLES DE FUITE\n" + "=" * 70)

    # A1. La cible n'est jamais utilisée comme feature
    assert "buy" not in num + CAT_COLS
    print("A1. 'buy' absent des features ............................ OK")

    # A2. Aucun utilisateur (ni compte musical) commun entre train et test
    u = set(train.user_id) & set(test.user_id)
    m = set(train.music_app_user_id.dropna()) & set(test.music_app_user_id.dropna())
    print(f"A2. users communs train/test = {len(u)}, comptes app communs = {len(m)}")

    # A3. Un compte musical n'est pas partagé par plusieurs utilisateurs
    #     (sinon deux users "liés" pourraient se retrouver de part et d'autre d'un fold)
    both = pd.concat([train, test])[["user_id", "music_app_user_id"]].dropna().drop_duplicates()
    print(f"A3. comptes app partagés par >1 user = {(both.groupby('music_app_user_id').size() > 1).sum()}")

    # A4. Toute l'activité d'écoute est AVANT l'instant de prédiction
    plays = flatten_plays(app)
    end = pd.Timestamp(app["history_ends_before"])
    pred_at = pd.to_datetime(train.prediction_at, utc=True).min()
    print(f"A4. dernière écoute = {plays.played_at.max()} < limite {end} "
          f"(= prediction_at {pred_at}) ... {'OK' if plays.played_at.max() < pred_at else 'FUITE !'}")

    # A5. Test de permutation : on mélange la cible au hasard. Si le pipeline ne fuit pas,
    #     le modèle ne doit RIEN trouver : AUC ≈ 0.5 et F1 ≈ celui de "tout prédire 1".
    y = tr["buy"].to_numpy()
    rng = np.random.default_rng(SEED)
    y_perm = pd.Series(rng.permutation(y))
    X = tr[num + CAT_COLS]
    p = cross_val_predict(make_hgb(num, CAT_COLS), X, y_perm, groups=tr.user_id,
                          cv=cv_splits(X, y_perm, tr.user_id), method="predict_proba")[:, 1]
    floor = 2 * y.mean() / (1 + y.mean())
    print(f"A5. cible permutée : AUC = {roc_auc_score(y_perm, p):.3f} (attendu ~0.5), "
          f"F1 = {fast_best_f1(y_perm, p):.3f} (plancher 'tout à 1' = {floor:.3f})")

    # A6. Validation adversariale : un modèle essaie de deviner si une ligne vient du train
    #     ou du test. AUC ≈ 0.5 -> mêmes distributions, la CV est représentative du test.
    adv = pd.concat([tr[num + CAT_COLS].assign(is_test=0, uid=tr.user_id),
                     te[num + CAT_COLS].assign(is_test=1, uid=te.user_id)], ignore_index=True)
    Xa, ya = adv[num + CAT_COLS], adv["is_test"]
    pa = cross_val_predict(make_hgb(num, CAT_COLS), Xa, ya, groups=adv.uid,
                           cv=GroupKFold(5), method="predict_proba")[:, 1]
    print(f"A6. validation adversariale train vs test : AUC = {roc_auc_score(ya, pa):.3f} (attendu ~0.5)")


# =============================================================================
# PARTIE B - COURBES
# =============================================================================
def curve_boosting_iterations(X, y, groups, num, ax_f1, ax_ll):
    """
    Courbe de validation sur le NOMBRE D'ARBRES (sans early stopping).
    staged_predict_proba donne les prédictions après 1, 2, ..., N arbres en un seul fit.
    Overfit visible quand la courbe train continue de monter et la validation stagne/baisse.
    """
    n_max, step = 1000, 20
    stages = np.arange(step, n_max + 1, step)
    oof = np.zeros((len(stages), len(y)))
    tr_f1, tr_ll = np.zeros((5, len(stages))), np.zeros((5, len(stages)))
    for f, (trn, va) in enumerate(cv_splits(X, y, groups)):
        m = make_hgb(num, CAT_COLS, early_stopping=False, max_iter=n_max).fit(X.iloc[trn], y.iloc[trn])
        pre, clf = m[:-1], m[-1]
        Xtr, Xva = pre.transform(X.iloc[trn]), pre.transform(X.iloc[va])
        j = 0
        for i, (ptr, pva) in enumerate(zip(clf.staged_predict_proba(Xtr), clf.staged_predict_proba(Xva)), 1):
            if i % step == 0:
                oof[j, va] = pva[:, 1]
                tr_f1[f, j] = fast_best_f1(y.iloc[trn], ptr[:, 1])
                tr_ll[f, j] = log_loss(y.iloc[trn], ptr[:, 1])
                j += 1
    va_f1 = np.array([fast_best_f1(y, oof[j]) for j in range(len(stages))])
    va_ll = np.array([log_loss(y, oof[j]) for j in range(len(stages))])

    plot_train_val(ax_f1, stages, tr_f1.mean(0), va_f1)
    style(ax_f1, "Boosting : F1 vs nombre d'arbres", "nombre d'arbres (learning rate 0.05)", "F1")
    ax_ll.plot(stages, tr_ll.mean(0), color=C_TRAIN, lw=2, label="Train")
    ax_ll.plot(stages, va_ll, color=C_VAL, lw=2, label="Validation (CV)")
    i = int(va_ll.argmin())
    ax_ll.axvline(stages[i], color=INK2, lw=1, ls="--")
    ax_ll.annotate(f"min CV à {stages[i]} arbres", (stages[i], va_ll[i]),
                   textcoords="offset points", xytext=(6, 10), color=INK, fontsize=8)
    ax_ll.legend(frameon=False, fontsize=8)
    style(ax_ll, "Boosting : log-loss vs nombre d'arbres (plus bas = mieux)",
          "nombre d'arbres (learning rate 0.05)", "log-loss")
    print(f"B1. arbres : meilleur F1 CV {va_f1.max():.4f} à {stages[va_f1.argmax()]} arbres ; "
          f"log-loss min à {stages[i]} ; à 1000 arbres F1 train {tr_f1.mean(0)[-1]:.3f} vs CV {va_f1[-1]:.3f}")


def validation_curve(make_model, param_values, X, y, groups, ax, title, xlabel, logx=False, label="B"):
    """Courbe de validation générique : F1 train et CV pour chaque valeur d'un hyperparamètre."""
    splits = cv_splits(X, y, groups)
    tr_m, va_m, va_s = [], [], []
    for v in param_values:
        oof, trs, folds = np.zeros(len(y)), [], []
        for trn, va in splits:
            m = make_model(v).fit(X.iloc[trn], y.iloc[trn])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
            trs.append(fast_best_f1(y.iloc[trn], m.predict_proba(X.iloc[trn])[:, 1]))
            folds.append(fast_best_f1(y.iloc[va], oof[va]))
        tr_m.append(np.mean(trs)); va_m.append(fast_best_f1(y, oof)); va_s.append(np.std(folds))
        print(f"   {label} {xlabel}={v}: train {tr_m[-1]:.4f}  CV {va_m[-1]:.4f} ± {va_s[-1]:.4f}", flush=True)
    plot_train_val(ax, np.array(param_values, dtype=float), np.array(tr_m), np.array(va_m),
                   np.array(va_s), logx=logx)
    style(ax, title, xlabel, "F1")


def learning_curve(X, y, groups, num, ax, fractions=(0.1, 0.25, 0.5, 0.75, 1.0)):
    """
    Courbe d'apprentissage : score en fonction de la quantité de données d'entraînement
    (on sous-échantillonne des UTILISATEURS, pas des lignes). Si l'écart train/CV se réduit
    quand on ajoute des données -> variance (plus de données aiderait) ; si les deux courbes
    sont basses et proches -> biais (il faut de meilleures features).
    """
    splits = cv_splits(X, y, groups)
    rng = np.random.default_rng(SEED)
    tr_m, va_m, va_s, sizes = [], [], [], []
    for frac in fractions:
        trs, vas = [], []
        for trn, va in splits:
            users = groups.iloc[trn].unique()
            keep = set(rng.choice(users, int(len(users) * frac), replace=False))
            sub = trn[groups.iloc[trn].isin(keep).to_numpy()]
            m = make_hgb(num, CAT_COLS).fit(X.iloc[sub], y.iloc[sub])
            trs.append(fast_best_f1(y.iloc[sub], m.predict_proba(X.iloc[sub])[:, 1]))
            vas.append(fast_best_f1(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        sizes.append(int(len(groups.unique()) * 0.8 * frac))
        tr_m.append(np.mean(trs)); va_m.append(np.mean(vas)); va_s.append(np.std(vas))
        print(f"   B4 {sizes[-1]} users: train {tr_m[-1]:.4f}  CV {va_m[-1]:.4f}", flush=True)
    plot_train_val(ax, np.array(sizes), np.array(tr_m), np.array(va_m), np.array(va_s), mark_best=False)
    style(ax, "Courbe d'apprentissage (boosting)", "nombre d'utilisateurs d'entraînement", "F1")


# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Contrôles de fuite et courbes de validation")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1],
                        help="dossier contenant train.csv, test.csv et music_app.json")
    args = parser.parse_args()
    FIG_DIR.mkdir(exist_ok=True)
    train, test, app = load_data(args.data)
    tr, te = build_features(train, app), build_features(test, app)
    num = all_num_cols()
    X, y, groups = tr[num + CAT_COLS], tr["buy"], tr["user_id"]

    leakage_checks(train, test, app, tr, te, num)

    print("=" * 70, "\nPARTIE B - COURBES DE VALIDATION\n" + "=" * 70, flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    curve_boosting_iterations(X, y, groups, num, axes[0], axes[1])
    fig.tight_layout(); fig.savefig(FIG_DIR / "boosting_iterations.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    validation_curve(lambda v: make_hgb(num, CAT_COLS, max_leaf_nodes=int(v)),
                     [2, 4, 8, 16, 31, 63, 127, 255], X, y, groups, axes[0],
                     "Boosting : complexité des arbres", "max_leaf_nodes", logx=True, label="B2")
    validation_curve(lambda v: make_logreg(num, CAT_COLS, C=v),
                     [1e-4, 1e-3, 1e-2, 1e-1, 1, 10], X, y, groups, axes[1],
                     "Logistique : force de régularisation", "C (petit = plus régularisé)",
                     logx=True, label="B3")
    fig.tight_layout(); fig.savefig(FIG_DIR / "validation_curves.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    learning_curve(X, y, groups, num, ax)
    fig.tight_layout(); fig.savefig(FIG_DIR / "learning_curve.png", dpi=160); plt.close(fig)
    print("Figures enregistrées dans", FIG_DIR.resolve())


if __name__ == "__main__":
    sys.exit(main())
