"""Mesures d'écoute par personne et par artiste, avant l'ouverture des prédictions."""
import json
from datetime import date

import numpy as np
import pandas as pd


# Constantes choisies à la main par Julien ; `analyses/controles.py` mesure leur sensibilité.
REGLAGES = dict(
    seuil_saut=.3,          # une écoute sous 30 % du morceau compte comme un saut
    prior_duree=.84,        # pseudo-observation pour la fraction écoutée hors sauts
    prior_finies=.2, prior_sauts=.15, prior_recherche=.6, prior_sauvee=.2,
    lissage_log=.5,         # lissage du rapport récent / ancien
    jours_recents=14,
)


def lire_ecoutes(data, offres):
    """Lit music_app.json une fois : une ligne par écoute, et l'ensemble des comptes actifs."""
    with (data / "music_app.json").open() as stream:
        historique = json.load(stream)
    instant = historique["history_ends_before"]
    if not offres.prediction_at.eq(instant).all():
        raise ValueError("Les dates de prédiction diffèrent de la coupe de l'historique")
    coupe = date.fromisoformat(instant[:10])
    lignes = []
    actifs = set()
    for compte in historique["accounts"]:
        ident = compte["music_app_user_id"]
        if compte["activity_status"] == "active":
            actifs.add(ident)
        for session in compte["sessions"]:
            for piste in session["tracks"]:
                if piste["played_at"] >= instant:
                    raise ValueError("Écoute après la date de prédiction")
                age = (coupe - date.fromisoformat(piste["played_at"][:10])).days
                lignes.append((ident, piste["artist_id"], piste["played_ms"] / piste["track_ms"],
                               piste["played_ms"] / 60000, age, piste["source"] == "search", piste["saved"]))
    colonnes = ["music_app_user_id", "artist_id", "fraction", "minutes", "age", "cherche", "sauve"]
    return pd.DataFrame(lignes, columns=colonnes), actifs


def mesures(data, offres, reglages=None, ecoutes=None):
    r = {**REGLAGES, **(reglages or {})}
    brut, actifs = ecoutes if ecoutes is not None else lire_ecoutes(data, offres)
    cles = ["music_app_user_id", "artist_id"]
    plays = brut.drop(columns="age").copy()
    plays.insert(4, "recent", brut.age.le(r["jours_recents"]))
    plays["longue"] = plays.fraction.ge(r["seuil_saut"])
    plays["fraction_longue"] = plays.fraction.where(plays.longue)
    plays["carre"] = plays.fraction_longue ** 2
    plays["complete"] = plays.fraction.ge(.999)
    plays["courte"] = ~plays.longue
    for nom in ("cherche", "sauve"):
        plays["longue_" + nom] = plays.longue & plays[nom]
        plays["recent_" + nom] = plays.recent & plays[nom]
    plays["minutes_recentes"] = plays.minutes * plays.recent
    agg = plays.groupby(cles).agg(
        nombre=("fraction", "size"), longues=("longue", "sum"), finies=("complete", "sum"),
        courtes=("courte", "sum"), duree=("fraction_longue", "sum"), carree=("carre", "sum"),
        recherches_longues=("longue_cherche", "sum"), sauvegardes_longues=("longue_sauve", "sum"),
        recentes=("recent", "sum"), minutes=("minutes", "sum"), minutes_recentes=("minutes_recentes", "sum"),
        recherches=("cherche", "sum"), sauvegardes=("sauve", "sum"),
        recherches_recentes=("recent_cherche", "sum"), sauvegardes_recentes=("recent_sauve", "sum"))
    somme = agg.groupby(level=0).transform("sum")
    parts = pd.DataFrame(index=agg.index)
    for nom in ("recentes", "minutes_recentes", "minutes", "recherches", "sauvegardes"):
        parts["part_" + nom] = agg[nom] / somme[nom].clip(lower=1e-8)
    parts[["recherches_recentes", "sauvegardes_recentes"]] = agg[["recherches_recentes", "sauvegardes_recentes"]]

    qualite = pd.DataFrame(index=agg.index)
    # Une pseudo-observation stabilise les estimations avec une seule écoute.
    qualite["duree_hors_sauts"] = (agg.duree + r["prior_duree"]) / (agg.longues + 1)
    variance = (agg.carree + r["prior_duree"]**2) / (agg.longues + 1) - qualite.duree_hors_sauts**2
    qualite["variabilite_hors_sauts"] = np.sqrt(variance.clip(lower=0))
    qualite["duree_autres"] = (somme.duree - agg.duree + r["prior_duree"]) / (somme.longues - agg.longues + 1)
    qualite["duree_relative"] = qualite.duree_hors_sauts - qualite.duree_autres
    qualite["part_finies"] = (agg.finies + r["prior_finies"]) / (agg.longues + 1)
    qualite["part_sauts"] = (agg.courtes + r["prior_sauts"]) / (agg.nombre + 1)
    qualite["part_recherche_longue"] = (agg.recherches_longues + r["prior_recherche"]) / (agg.longues + 1)
    qualite["part_sauvee_longue"] = (agg.sauvegardes_longues + r["prior_sauvee"]) / (agg.longues + 1)
    qualite["part_recente"] = agg.recentes / somme.recentes.clip(lower=1)
    qualite["part_ancienne"] = (agg.nombre - agg.recentes) / (somme.nombre - somme.recentes).clip(lower=1)
    qualite["recent_contre_ancien"] = np.log((agg.recentes + r["lissage_log"]) / (somme.recentes + 2)) - np.log(
        (agg.nombre - agg.recentes + r["lissage_log"]) / (somme.nombre - somme.recentes + 2))

    t = offres[["row_id", *cles]].join(pd.concat([parts, qualite], axis=1), on=cles, validate="many_to_one")
    if not t.row_id.equals(offres.row_id):
        raise ValueError("L'ordre des offres a changé")
    # Un compte actif qui n'a jamais écouté cet artiste a une part nulle.
    volumes = t[parts.columns].fillna(0).where(t.music_app_user_id.isin(actifs), axis="index")
    return volumes.astype("float32"), t[qualite.columns].astype("float32")
