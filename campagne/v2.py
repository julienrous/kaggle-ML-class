"""Validation groupée ou export du mélange V2, avec les paramètres publiés."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from threadpoolctl import threadpool_limits

from ecoutes_v2 import mesures
from experiments import BLOCKS, SEED
from iteration2 import WINNER, build
from iteration2_features import load_data
from prepare import prepare


RESULTATS = Path(__file__).resolve().parents[1] / "resultats"
RECETTE = json.loads((RESULTATS / "v2_recette.json").read_text(encoding="utf-8"))
V1 = json.loads((RESULTATS / "essais" / (RECETTE["melange_source"] + ".json")).read_text(encoding="utf-8"))


def charger(data, cache):
    cache.mkdir(exist_ok=True, parents=True)
    base_path = cache / "features.npz"
    if not base_path.is_file():
        prepare(data, base_path)
    d, supplement, noms = load_data(data, base_path, cache / "iteration2_features.npz")
    train, test = (pd.read_csv(data / name) for name in ("train.csv", "test.csv"))
    offres = pd.concat([train.drop(columns="buy"), test], ignore_index=True)
    if not offres.row_id.is_unique or not np.array_equal(test.row_id, d["test_ids"]):
        raise ValueError("Identifiants d'offres incohérents")
    if not np.array_equal(train.buy, d["y"]) or set(train.user_id) & set(test.user_id):
        raise ValueError("Données d'entraînement incohérentes")
    tous = pd.DataFrame(d["X"], columns=d["columns"])
    ref = tous.loc[:, [c.startswith(BLOCKS[WINNER["block"]]) for c in tous]]
    intent = pd.concat([ref, pd.DataFrame(supplement, columns=noms).filter(regex="^listen_")], axis=1)
    parts, qualite = mesures(data, offres)
    return d, offres, {"reference": ref, "intent": intent}, parts, qualite


def variables_budget(offres, ref, train):
    # La dépense de référence de chaque tranche est estimée sur les utilisateurs d'entraînement.
    par_tranche = offres.iloc[train].groupby("spending_capacity_band").typical_ticket_spend.median()
    capacite = offres.spending_capacity_band.map(par_tranche)
    prix = ref.offer_total_price
    tarifs_reference = {"C01": 105, "C02": 85, "C03": 140, "C04": 75, "C05": 95}
    return pd.DataFrame({
        "prix_sur_capacite": prix / capacite,
        "budget_relatif": (prix / offres.typical_ticket_spend.fillna(capacite)).clip(.5, 1.5),
        "prix_premier_achat": prix.where(offres.first_timer == 1),
        "tarif_relatif": offres.ticket_price / offres.concert_id.map(tarifs_reference),
        "trajet_hors_date": ref.offer_trip_city * (1 - ref.offer_trip_near)
    })


def predire(d, offres, blocs, parts, qualite, train, cible):
    ref = blocs["reference"]
    extras = {
        "historique": None,
        "ecoutes_budget": pd.concat([parts, variables_budget(offres, ref, train)], axis=1),
        "qualite": qualite,
    }
    poids = V1["params"]["members"]
    vues = {}
    for vue, extra in extras.items():
        predictions = np.empty((len(cible), len(poids)))
        for j, ident in enumerate(poids):
            essai = json.loads((RESULTATS / "essais" / f"{ident}.json").read_text(encoding="utf-8"))
            table = blocs[essai["block"]]
            if extra is not None:
                table = pd.concat([table, extra], axis=1)
            x = np.ascontiguousarray(table, dtype=np.float32)
            modele = build(essai, ref.columns.get_loc("music_active"))
            modele.fit(x[train], d["y"][train])
            predictions[:, j] = modele.predict_proba(x[cible])[:, 1]
        if vue == "historique":
            # Reprend l'ordre des opérations de la V1, y compris à égalité avec le seuil.
            vues[vue] = sum(w * predictions[:, j] for j, w in enumerate(poids.values()))
        else:
            vues[vue] = predictions @ np.array(list(poids.values()))
    actif = ref.music_active.iloc[cible].eq(1).to_numpy()
    enrichi = sum(w * vues[v] for v, w in RECETTE["poids_vues_compte_actif"].items())
    v2 = np.where(actif, enrichi, vues[RECETTE["vue_sans_compte_actif"]])
    return {"V1": vues["historique"], "V2": v2}


def valider(entrees, graine, cache):
    d, offres = entrees[:2]
    plis = d["fold"].copy()
    dev = np.flatnonzero(plis >= 0)
    users = offres.user_id.to_numpy()
    groupes = np.unique(users[dev])
    reserves = np.unique(users[np.flatnonzero(plis < 0)])
    if len(groupes) != 5100 or len(reserves) != 900 or np.intersect1d(groupes, reserves).size:
        raise ValueError("La réserve par utilisateur a changé")
    if graine != SEED:
        permutation = np.random.default_rng(graine).permutation(groupes)
        par_user = {u: i % 3 for i, u in enumerate(permutation)}
        plis[dev] = [par_user[u] for u in users[dev]]
    probas = {nom: np.empty(len(dev)) for nom in ("V1", "V2")}
    folds = plis[dev]
    for k in range(3):
        train, valid = dev[folds != k], dev[folds == k]
        if np.intersect1d(users[train], users[valid]).size:
            raise ValueError("Utilisateur commun aux deux plis")
        for nom, p in predire(*entrees, train, valid).items():
            probas[nom][folds == k] = p
        print(f"Graine {graine}, pli {k + 1}/3 terminé", flush=True)
    y = d["y"][dev]
    hors_pli = pd.DataFrame({
        "row_id": offres.row_id.iloc[dev].to_numpy(), "user_id": users[dev],
        "pli": folds + 1, "buy": y, "p_v1": probas["V1"], "p_v2": probas["V2"],
    })
    hors_pli.to_csv(cache / f"hors_pli_{graine}.csv.gz", index=False)
    rapport = {}
    for nom, seuil in [("V1", V1["threshold"]), ("V2", RECETTE["seuil"])]:
        p = probas[nom]
        labels = p >= seuil
        rapport[nom] = {
            "seuil": seuil, "f1_global": float(f1_score(y, labels)),
            "f1_par_pli": [float(f1_score(y[folds == k], labels[folds == k])) for k in range(3)],
            "log_loss": float(log_loss(y, p)), "positifs_predits": int(labels.sum()),
        }
    return rapport


def exporter(entrees, data, sortie):
    d = entrees[0]
    n = len(d["y"])
    # Les 900 utilisateurs réservés rejoignent l'entraînement uniquement après sélection.
    probas = predire(*entrees, np.arange(n), np.arange(n, n + len(d["test_ids"])))
    sample = pd.read_csv(data / "sample_submission.csv")
    if len(sample) != 20000 or not sample.row_id.is_unique or not np.array_equal(sample.row_id, d["test_ids"]):
        raise ValueError("Identifiants différents du modèle de soumission")
    resultat = pd.DataFrame({"row_id": sample.row_id, "buy": (probas["V2"] >= RECETTE["seuil"]).astype(int)})
    resultat.to_csv(sortie, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validation", "export"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entrees = charger(args.data, args.cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "validation":
        rapport = {g: valider(entrees, g, args.cache) for g in (SEED, *RECETTE["graines_de_controle"])}
        args.out.write_text(json.dumps(rapport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        exporter(entrees, args.data, args.out)


if __name__ == "__main__":
    with threadpool_limits(2), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        main()
