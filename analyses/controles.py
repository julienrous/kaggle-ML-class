"""Contrôles complémentaires de la solution V2, pour le rapport.

Chaque étape écrit un JSON dans `resultats/controles/` et le fichier `CONTROLES.md` les résume.

    python analyses/controles.py --data . --cache work                  # toutes les étapes
    python analyses/controles.py reserve seuil --data . --cache work    # quelques étapes

Étapes :
  reserve      V1 et V2 entraînées sur les 5 100 utilisateurs de développement, évaluées une seule
               fois sur les 900 utilisateurs réservés (jamais vus pendant la recherche).
  seuil        Le seuil et le nombre d'arbres ont été choisis avec des modèles entraînés sur
               3 400 utilisateurs : sont-ils encore adaptés avec plus de données ?
  constantes   Sensibilité de la V2 aux constantes choisies à la main dans `ecoutes_v2.py`.
  ablation     Apport de chaque famille de variables, à modèle fixé.
  classifieurs Comparaison de classifieurs (dont SVM, kNN, Random Forest), chacun avec une petite grille.

Protocole commun : plis par utilisateur de Julien (graine 20261119), F1 global des prédictions hors pli
sur les 5 100 utilisateurs de développement, seuil choisi sur ces prédictions hors pli. Les 900
utilisateurs réservés ne servent qu'à l'évaluation finale de chaque étape.
"""
import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "campagne"))

import v2  # noqa: E402
from ecoutes_v2 import lire_ecoutes, mesures  # noqa: E402
from experiments import SEED, threshold  # noqa: E402
from iteration2 import additive  # noqa: E402
from iteration2_ensemble import cpu_booster  # noqa: E402

SORTIE = RACINE / "resultats" / "controles"
ESSAIS = RACINE / "resultats" / "essais"
SCORE_KAGGLE = {"V1": 0.84589, "V2": 0.84992}
TIRAGES = 2000


# --------------------------------------------------------------------------------------------
# Outils
# --------------------------------------------------------------------------------------------
def essai(ident):
    return json.loads((ESSAIS / f"{ident}.json").read_text())


def scores(y, p, seuil=None):
    """F1 au seuil donné (ou au meilleur seuil si None), AUC et log loss."""
    if seuil is None:
        seuil, _ = threshold(y, p)
    out = {"seuil": float(seuil), "f1": float(f1_score(y, p >= seuil)),
           "positifs_predits": int((p >= seuil).sum()), "positifs_reels": int(y.sum()),
           "auc": float(roc_auc_score(y, p))}
    if p.min() >= 0 and p.max() <= 1:
        out["log_loss"] = float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)))
        out["proba_moyenne"] = float(p.mean())
    return out


def bootstrap_users(users, y, preds, seuils, graine=SEED):
    """Intervalle à 95 % du F1 de chaque prédiction, en tirant des utilisateurs avec remise."""
    uniques, inverse = np.unique(users, return_inverse=True)
    lignes = [np.flatnonzero(inverse == i) for i in range(len(uniques))]
    rng = np.random.default_rng(graine)
    tirs = {k: [] for k in preds}
    for _ in range(TIRAGES):
        idx = np.concatenate([lignes[i] for i in rng.integers(0, len(uniques), len(uniques))])
        for k, p in preds.items():
            tirs[k].append(f1_score(y[idx], p[idx] >= seuils[k]))
    return {k: np.array(v) for k, v in tirs.items()}


def intervalle(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def ecrire(nom, contenu):
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / f"{nom}.json").write_text(json.dumps(contenu, indent=2, ensure_ascii=False) + "\n")
    print(f"-> resultats/controles/{nom}.json", flush=True)


class Contexte:
    """Charge une fois les données et les variables de Julien."""

    def __init__(self, data, cache):
        self.data = data
        self.entrees = v2.charger(data, cache)
        self.d, self.offres, self.blocs, self.parts, self.qualite = self.entrees
        fold = self.d["fold"]
        self.y_tout = self.d["y"].astype(int)
        self.dev = np.flatnonzero(fold >= 0)
        self.reserve = np.flatnonzero(fold < 0)
        self.plis = fold[self.dev]
        self.users = self.offres.user_id.to_numpy()
        self._ecoutes = None

    @property
    def ecoutes(self):
        if self._ecoutes is None:
            self._ecoutes = lire_ecoutes(self.data, self.offres)
        return self._ecoutes

    def decoupes(self):
        """Les trois découpages entraînement / validation sur les utilisateurs de développement."""
        return [(self.dev[self.plis != k], self.dev[self.plis == k]) for k in range(3)]

    def hors_pli_v2(self, parts=None, qualite=None):
        """Probabilités hors pli V1 et V2 sur le développement (avec des variables d'écoute variantes)."""
        entrees = (self.d, self.offres, self.blocs,
                   self.parts if parts is None else parts, self.qualite if qualite is None else qualite)
        probas = {"V1": np.empty(len(self.dev)), "V2": np.empty(len(self.dev))}
        for k, (train, valid) in enumerate(self.decoupes()):
            for nom, p in v2.predire(*entrees, train, valid).items():
                probas[nom][self.plis == k] = p
        return probas


# --------------------------------------------------------------------------------------------
# 1. Évaluation unique sur les 900 utilisateurs réservés
# --------------------------------------------------------------------------------------------
def etape_reserve(ctx):
    validation = json.loads((RACINE / "resultats" / "v2_validation.json").read_text())["20261119"]
    probas = v2.predire(*ctx.entrees, ctx.dev, ctx.reserve)
    y = ctx.y_tout[ctx.reserve]
    users = ctx.users[ctx.reserve]
    seuils = {"V1": v2.V1["threshold"], "V2": v2.RECETTE["seuil"]}
    res = {"utilisateurs": int(len(np.unique(users))), "offres": int(len(y)), "versions": {}}
    tirs = bootstrap_users(users, y, probas, seuils)
    for nom, p in probas.items():
        fixe = scores(y, p, seuils[nom])
        oracle = scores(y, p)  # meilleur seuil a posteriori : borne haute, pas un score honnête
        res["versions"][nom] = {
            "f1_hors_pli_developpement": validation[nom]["f1_global"],
            "f1_reserve_seuil_fige": fixe["f1"], "ic95_reserve": intervalle(tirs[nom]),
            "ecart_reserve_moins_hors_pli": fixe["f1"] - validation[nom]["f1_global"],
            "f1_kaggle_public": SCORE_KAGGLE[nom], "detail_seuil_fige": fixe,
            "seuil_ideal_a_posteriori": oracle["seuil"], "f1_seuil_ideal_a_posteriori": oracle["f1"],
        }
    diff = tirs["V2"] - tirs["V1"]
    res["gain_v2"] = {"f1": res["versions"]["V2"]["f1_reserve_seuil_fige"] - res["versions"]["V1"]["f1_reserve_seuil_fige"],
                      "ic95": intervalle(diff), "part_tirages_positifs": float((diff > 0).mean())}
    ecrire("reserve", res)
    return res


# --------------------------------------------------------------------------------------------
# 2. Seuil et nombre d'arbres face à la taille d'entraînement
# --------------------------------------------------------------------------------------------
def build_iterations(facteur):
    """Remplace v2.build : multiplie le nombre d'itérations des modèles de boosting."""
    original = v2.build.__wrapped__ if hasattr(v2.build, "__wrapped__") else v2.build

    def build(c, active_column):
        c = copy.deepcopy(c)
        for cle in ("n_estimators", "max_iter"):
            if cle in c["params"]:
                c["params"][cle] = int(round(c["params"][cle] * facteur))
        return original(c, active_column)
    build.__wrapped__ = original
    return build


def etape_seuil(ctx):
    y = ctx.y_tout[ctx.reserve]
    seuil_v2 = v2.RECETTE["seuil"]
    lignes = []

    def mesurer(nom, train, facteur=1.0):
        original = v2.build
        v2.build = build_iterations(facteur)
        try:
            p = v2.predire(*ctx.entrees, train, ctx.reserve)["V2"]
        finally:
            v2.build = original
        fixe, ideal = scores(y, p, seuil_v2), scores(y, p)
        lignes.append({"configuration": nom, "utilisateurs_entrainement": int(len(np.unique(ctx.users[train]))),
                       "facteur_iterations": facteur, "proba_moyenne": fixe["proba_moyenne"],
                       "positifs_predits_seuil_fige": fixe["positifs_predits"],
                       "f1_seuil_fige": fixe["f1"], "seuil_ideal": ideal["seuil"], "f1_seuil_ideal": ideal["f1"],
                       "log_loss": fixe["log_loss"], "auc": fixe["auc"]})
        print(lignes[-1], flush=True)

    for k, (train, _) in enumerate(ctx.decoupes()):
        mesurer(f"2 plis sur 3 (sans le pli {k + 1})", train)
    mesurer("5 100 utilisateurs", ctx.dev)
    for facteur in (0.75, 1.5):
        mesurer(f"5 100 utilisateurs, itérations x{facteur}", ctx.dev, facteur)
    res = {"seuil_fige_v2": seuil_v2, "positifs_reels_reserve": int(y.sum()), "lignes": lignes}
    ecrire("seuil", res)
    return res


# --------------------------------------------------------------------------------------------
# 3. Sensibilité aux constantes de ecoutes_v2.py
# --------------------------------------------------------------------------------------------
PRIORS = ("prior_duree", "prior_finies", "prior_sauts", "prior_recherche", "prior_sauvee")


def variantes_constantes():
    from ecoutes_v2 import REGLAGES
    return {
        "Constantes de Julien": {},
        "Pseudo-comptes divisés par 2": {k: REGLAGES[k] / 2 for k in PRIORS},
        "Pseudo-comptes multipliés par 2": {k: REGLAGES[k] * 2 for k in PRIORS},
        "Pseudo-comptes nuls": {k: 0.0 for k in PRIORS},
        "Saut sous 20 % du morceau": {"seuil_saut": .2},
        "Saut sous 40 % du morceau": {"seuil_saut": .4},
        "Récent = 7 jours": {"jours_recents": 7},
        "Récent = 30 jours": {"jours_recents": 30},
    }


def etape_constantes(ctx):
    y_dev, y_res = ctx.y_tout[ctx.dev], ctx.y_tout[ctx.reserve]
    lignes = []
    for nom, reglages in variantes_constantes().items():
        t = time.monotonic()
        parts, qualite = mesures(ctx.data, ctx.offres, reglages, ctx.ecoutes)
        hp = ctx.hors_pli_v2(parts, qualite)["V2"]
        oof = scores(y_dev, hp)
        entrees = (ctx.d, ctx.offres, ctx.blocs, parts, qualite)
        p_res = v2.predire(*entrees, ctx.dev, ctx.reserve)["V2"]
        lignes.append({"variante": nom, "reglages": reglages, "f1_hors_pli": oof["f1"], "seuil": oof["seuil"],
                       "log_loss_hors_pli": oof["log_loss"],
                       "f1_reserve": float(f1_score(y_res, p_res >= oof["seuil"])),
                       "secondes": round(time.monotonic() - t)})
        print(lignes[-1], flush=True)
    ecrire("constantes", {"lignes": lignes})
    return lignes


# --------------------------------------------------------------------------------------------
# 4. Ablation des familles de variables
# --------------------------------------------------------------------------------------------
FAMILLES = [
    ("base", "Profil, concert et offre bruts (âge, budget, prix, visites, wishlist…)"),
    ("offer", "Offre retravaillée : prix total, prix/budget, distance, voyage près de la date"),
    ("relative", "Rangs parmi les 5 offres de la personne (visites, wishlist, prix, distance)"),
    ("music", "Écoutes de l'artiste (volume, part, recherches, sauvegardes, récence, genre)"),
    ("musicrel", "Rangs des écoutes parmi les 5 artistes de la personne"),
    ("listen", "Intention d'écoute : morceaux finis/sautés, jours distincts, écoutes pondérées"),
    ("catalog", "Position de l'artiste dans tout le catalogue écouté"),
    ("peer", "Écart aux autres offres de la personne"),
    ("context", "Contexte : dates signées, genre déclaré"),
    ("v2", "Variables V2 : parts d'écoute récentes, budget par tranche, qualité d'écoute"),
]


def table_complete(ctx):
    _, supplement, noms = v2.load_data(ctx.data, Path(ctx.cache) / "features.npz",
                                       Path(ctx.cache) / "iteration2_features.npz")
    base = pd.DataFrame(ctx.d["X"], columns=ctx.d["columns"])
    extra = pd.DataFrame(supplement, columns=noms)
    tout = pd.concat([base, extra], axis=1)
    familles = {f: [c for c in tout if c.split("_")[0] == f] for f, _ in FAMILLES if f != "v2"}
    return tout, familles


def variables_v2(ctx, train):
    budget = v2.variables_budget(ctx.offres, ctx.blocs["reference"], train)
    return pd.concat([ctx.parts, budget, ctx.qualite], axis=1)


def oof_modele(ctx, fabrique, colonnes_par_pli, score_fn=None):
    """Prédictions hors pli d'un modèle sur le développement, puis évaluation sur la réserve."""
    pred = np.empty(len(ctx.dev))
    for k, (train, valid) in enumerate(ctx.decoupes()):
        x = colonnes_par_pli(train)
        m = fabrique()
        m.fit(x[train], ctx.y_tout[train])
        pred[ctx.plis == k] = score_fn(m, x[valid]) if score_fn else m.predict_proba(x[valid])[:, 1]
    return pred


def score_proba(m, x):
    return m.predict_proba(x)[:, 1]


def evaluer(ctx, fabrique, matrice, avec_reserve=True, score_fn=score_proba):
    """matrice(train) -> np.ndarray de toutes les lignes ; renvoie hors pli + réserve au seuil hors pli."""
    t = time.monotonic()
    pred = oof_modele(ctx, fabrique, matrice, score_fn)
    y = ctx.y_tout[ctx.dev]
    s = scores(y, pred)
    s["f1_par_pli"] = [float(f1_score(y[ctx.plis == k], pred[ctx.plis == k] >= s["seuil"])) for k in range(3)]
    if avec_reserve:
        x = matrice(ctx.dev)
        m = fabrique()
        m.fit(x[ctx.dev], ctx.y_tout[ctx.dev])
        p = score_fn(m, x[ctx.reserve])
        s["f1_reserve"] = float(f1_score(ctx.y_tout[ctx.reserve], p >= s["seuil"]))
    s["secondes"] = round(time.monotonic() - t, 1)
    return s


def modele_hgb():
    return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **essai("cdb478cfe91b")["params"])


def etape_ablation(ctx):
    tout, familles = table_complete(ctx)
    modeles = {"HistGradientBoosting (paramètres de Julien)": modele_hgb,
               "Régression logistique additive (paramètres de Julien)": lambda: additive(essai("7c2a1c464a80")["params"])}

    def matrice(cols, avec_v2):
        def f(train):
            x = tout[cols]
            if avec_v2:
                x = pd.concat([x, variables_v2(ctx, train)], axis=1)
            return np.ascontiguousarray(x, dtype=np.float32)
        return f

    lignes = []
    noms = [f for f, _ in FAMILLES]
    for nom_modele, fabrique in modeles.items():
        # Ajout cumulatif des familles, dans l'ordre de FAMILLES.
        for i in range(len(noms)):
            incluses = noms[:i + 1]
            cols = [c for f in incluses if f != "v2" for c in familles[f]]
            s = evaluer(ctx, fabrique, matrice(cols, "v2" in incluses))
            lignes.append({"modele": nom_modele, "type": "ajout", "familles": incluses,
                           "nb_variables": len(cols) + (0 if "v2" not in incluses else len(variables_v2(ctx, ctx.dev).columns)), **s})
            print(nom_modele[:20], "+", incluses[-1], round(s["f1"], 5), flush=True)
        # Retrait d'une famille à partir du modèle complet.
        for retiree in noms:
            incluses = [f for f in noms if f != retiree]
            cols = [c for f in incluses if f != "v2" for c in familles[f]]
            s = evaluer(ctx, fabrique, matrice(cols, "v2" in incluses), avec_reserve=False)
            lignes.append({"modele": nom_modele, "type": "retrait", "famille_retiree": retiree, **s})
            print(nom_modele[:20], "-", retiree, round(s["f1"], 5), flush=True)
    ecrire("ablation", {"familles": dict(FAMILLES), "lignes": lignes})
    return lignes


# --------------------------------------------------------------------------------------------
# 5. Comparaison de classifieurs
# --------------------------------------------------------------------------------------------
def standardise(estimateur):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), estimateur)


def score_decision(m, x):
    return m.decision_function(x)


def grilles():
    """Famille -> liste de (réglage, fabrique, fonction de score). Grilles volontairement petites."""
    g = {
        "Régression logistique": [(f"C={c}", lambda c=c: standardise(LogisticRegression(C=c, max_iter=2000)), score_proba)
                                  for c in (0.01, 0.1, 1.0)],
        "Régression logistique additive": [("8 classes, C=0.1946 (Julien)", lambda: additive(essai("7c2a1c464a80")["params"]), score_proba)],
        "Naive Bayes gaussien": [("défaut", lambda: standardise(GaussianNB()), score_proba)],
        "k plus proches voisins": [(f"k={k}", lambda k=k: standardise(KNeighborsClassifier(k, weights="distance", n_jobs=8)), score_proba)
                                   for k in (25, 75, 200)],
        "SVM à noyau RBF": [(f"C={c}", lambda c=c: standardise(SVC(C=c, gamma="scale", cache_size=2000)), score_decision)
                            for c in (0.3, 1.0, 3.0)],
        "Réseau de neurones (MLP)": [(f"couches {h}, alpha={a}", lambda h=h, a=a: standardise(MLPClassifier(
            h, alpha=a, early_stopping=True, max_iter=300, random_state=SEED)), score_proba)
            for h, a in (((64,), 1e-3), ((64, 32), 1e-2))],
        "Random Forest": [(f"feuille>={f}", lambda f=f: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           RandomForestClassifier(500, min_samples_leaf=f, max_features="sqrt", n_jobs=8, random_state=SEED)), score_proba)
                          for f in (3, 10, 30)],
        "Extra Trees": [(f"feuille>={f}", lambda f=f: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         ExtraTreesClassifier(500, min_samples_leaf=f, max_features=0.5, n_jobs=8, random_state=SEED)), score_proba)
                        for f in (3, 10)],
        "HistGradientBoosting": [("paramètres de Julien", modele_hgb, score_proba)],
        "LightGBM": [("paramètres de Julien", lambda: cpu_booster(essai("efb5b5a5ca52")), score_proba)],
        "XGBoost": [("paramètres de Julien", lambda: cpu_booster(essai("eb6a4a0aa4a0")), score_proba)],
    }
    return g


def etape_classifieurs(ctx):
    x = np.ascontiguousarray(ctx.blocs["intent"], dtype=np.float32)
    matrice = lambda train: x  # noqa: E731 - même table « intent » (68 variables) pour tous

    lignes = []
    for famille, options in grilles().items():
        meilleur = None
        for reglage, fabrique, score_fn in options:
            s = evaluer(ctx, fabrique, matrice, avec_reserve=False, score_fn=score_fn)
            ligne = {"famille": famille, "reglage": reglage, **s}
            lignes.append(ligne)
            print(famille, reglage, round(s["f1"], 5), f"{s['secondes']}s", flush=True)
            if meilleur is None or s["f1"] > meilleur[0]["f1"]:
                meilleur = (ligne, fabrique, score_fn)
        # Seul le meilleur réglage de chaque famille est évalué sur la réserve.
        ligne, fabrique, score_fn = meilleur
        m = fabrique()
        m.fit(x[ctx.dev], ctx.y_tout[ctx.dev])
        ligne["f1_reserve"] = float(f1_score(ctx.y_tout[ctx.reserve], score_fn(m, x[ctx.reserve]) >= ligne["seuil"]))
        ligne["retenu"] = True

    # Les deux mélanges de l'équipe, mesurés par le même protocole.
    hp = ctx.hors_pli_v2()
    reserve = json.loads((SORTIE / "reserve.json").read_text()) if (SORTIE / "reserve.json").exists() else None
    y = ctx.y_tout[ctx.dev]
    for nom in ("V1", "V2"):
        s = scores(y, hp[nom])
        s["f1_par_pli"] = [float(f1_score(y[ctx.plis == k], hp[nom][ctx.plis == k] >= s["seuil"])) for k in range(3)]
        lignes.append({"famille": f"Mélange {nom} de l'équipe", "reglage": "4 modèles" + (" x 2 vues" if nom == "V2" else ""),
                       **s, "retenu": True, "f1_kaggle_public": SCORE_KAGGLE[nom],
                       "f1_reserve": reserve["versions"][nom]["f1_reserve_seuil_fige"] if reserve else None})
    ecrire("classifieurs", {"variables": "bloc intent (68 variables)", "lignes": lignes})
    return lignes


# --------------------------------------------------------------------------------------------
# Synthèse Markdown
# --------------------------------------------------------------------------------------------
def f(x, n=4):
    return "—" if x is None else f"{x:.{n}f}".replace(".", ",")


def synthese():
    lire = lambda n: json.loads((SORTIE / f"{n}.json").read_text()) if (SORTIE / f"{n}.json").exists() else None  # noqa: E731
    md = ["# Contrôles complémentaires de la V2",
          "",
          "Produit par `python analyses/controles.py`. Plis par utilisateur de Julien (graine 20261119) : 5 100 "
          "utilisateurs de développement en 3 plis, 900 utilisateurs réservés jamais utilisés pendant la recherche. "
          "« Hors pli » = F1 global des prédictions hors pli sur le développement, au meilleur seuil. "
          "« Réserve » = modèle entraîné sur les 5 100 utilisateurs, seuil figé sur le hors pli, évalué une fois "
          "sur les 900 utilisateurs réservés (4 500 offres).", ""]

    r = lire("reserve")
    if r:
        md += ["## 1. Évaluation sur les 900 utilisateurs réservés", "",
               "| Version | F1 hors pli (dév.) | F1 réserve (seuil figé) | IC 95 % réserve | F1 Kaggle public |",
               "|---|---:|---:|---:|---:|"]
        for nom, v in r["versions"].items():
            md.append(f"| {nom} | {f(v['f1_hors_pli_developpement'])} | **{f(v['f1_reserve_seuil_fige'])}** | "
                      f"[{f(v['ic95_reserve'][0])} ; {f(v['ic95_reserve'][1])}] | {f(v['f1_kaggle_public'], 5)} |")
        g = r["gain_v2"]
        md += ["", f"Gain V2 − V1 sur la réserve : {f(g['f1'])} (IC 95 % [{f(g['ic95'][0])} ; {f(g['ic95'][1])}], "
               f"positif dans {g['part_tirages_positifs']:.0%} des tirages). Bootstrap de {TIRAGES} tirages d'utilisateurs.", ""]

    s = lire("seuil")
    if s:
        md += ["## 2. Seuil et nombre d'arbres face à la taille d'entraînement", "",
               f"Seuil figé de la V2 : {f(s['seuil_fige_v2'])}. Achats réels dans la réserve : {s['positifs_reels_reserve']}.", "",
               "| Entraînement | Proba moyenne | Achats prédits | F1 seuil figé | Seuil idéal | F1 seuil idéal | Log loss |",
               "|---|---:|---:|---:|---:|---:|---:|"]
        for l in s["lignes"]:
            md.append(f"| {l['configuration']} | {f(l['proba_moyenne'])} | {l['positifs_predits_seuil_fige']} | "
                      f"{f(l['f1_seuil_fige'])} | {f(l['seuil_ideal'])} | {f(l['f1_seuil_ideal'])} | {f(l['log_loss'])} |")
        md.append("")

    c = lire("constantes")
    if c:
        md += ["## 3. Sensibilité aux constantes de `ecoutes_v2.py`", "",
               "| Variante | F1 hors pli | F1 réserve |", "|---|---:|---:|"]
        for l in c["lignes"]:
            md.append(f"| {l['variante']} | {f(l['f1_hors_pli'])} | {f(l['f1_reserve'])} |")
        md.append("")

    a = lire("ablation")
    if a:
        md += ["## 4. Apport des familles de variables", ""]
        for nom_modele in dict.fromkeys(l["modele"] for l in a["lignes"]):
            md += [f"**{nom_modele}** — ajout cumulatif puis retrait d'une famille du modèle complet.", "",
                   "| Ajout de la famille | Contenu | Nb var. | F1 hors pli | AUC | F1 réserve |", "|---|---|---:|---:|---:|---:|"]
            for l in a["lignes"]:
                if l["modele"] == nom_modele and l["type"] == "ajout":
                    fam = l["familles"][-1]
                    md.append(f"| + {fam} | {a['familles'][fam]} | {l['nb_variables']} | {f(l['f1'])} | {f(l['auc'])} | {f(l['f1_reserve'])} |")
            md += ["", "| Famille retirée du modèle complet | F1 hors pli |", "|---|---:|"]
            for l in a["lignes"]:
                if l["modele"] == nom_modele and l["type"] == "retrait":
                    md.append(f"| − {l['famille_retiree']} | {f(l['f1'])} |")
            md.append("")

    k = lire("classifieurs")
    if k:
        md += ["## 5. Comparaison de classifieurs", "",
               f"Mêmes variables pour tous ({k['variables']}). Pour chaque famille, la grille est évaluée en hors pli ; "
               "seul le meilleur réglage (en gras) est ensuite évalué sur la réserve.", "",
               "| Famille | Réglage | F1 hors pli | F1 plis 1/2/3 | AUC | F1 réserve | F1 Kaggle | Temps (s) |",
               "|---|---|---:|---|---:|---:|---:|---:|"]
        for l in k["lignes"]:
            b = "**" if l.get("retenu") else ""
            plis = " / ".join(f(x, 3) for x in l["f1_par_pli"])
            md.append(f"| {l['famille']} | {l['reglage']} | {b}{f(l['f1'])}{b} | {plis} | {f(l['auc'])} | "
                      f"{f(l.get('f1_reserve'))} | {f(l.get('f1_kaggle_public'), 5)} | {f(l.get('secondes'), 0) if l.get('secondes') is not None else '—'} |")
        md.append("")

    (SORTIE / "CONTROLES.md").write_text("\n".join(md), encoding="utf-8")
    print("-> resultats/controles/CONTROLES.md")


ETAPES = {"reserve": etape_reserve, "seuil": etape_seuil, "constantes": etape_constantes,
          "ablation": etape_ablation, "classifieurs": etape_classifieurs}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapes", nargs="*", help=f"parmi {', '.join(ETAPES)} (toutes par défaut)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("work"))
    p.add_argument("--synthese", action="store_true", help="refaire seulement CONTROLES.md")
    args = p.parse_args()
    inconnues = set(args.etapes) - set(ETAPES)
    if inconnues:
        p.error(f"étapes inconnues : {', '.join(sorted(inconnues))}")
    if not args.synthese:
        args.etapes = args.etapes or list(ETAPES)
        ctx = Contexte(args.data, args.cache)
        ctx.cache = args.cache
        for e in args.etapes:
            print(f"=== {e}", flush=True)
            ETAPES[e](ctx)
    synthese()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
