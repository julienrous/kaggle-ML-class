"""
features.py - Construction des features pour le challenge "Concert ticket purchase prediction".

Idée générale
-------------
Chaque ligne du CSV = une paire (utilisateur, concert). On veut répondre à 4 questions :
    1. GOÛT      : est-ce que cette personne aime CET artiste ?          -> JSON de l'app
    2. INTENTION : est-ce qu'elle est déjà en train d'acheter ?          -> wishlist, visites, voyage
    3. ACCÈS     : est-ce qu'elle peut y aller (distance, date) ?        -> géographie, timing
    4. PRIX      : est-ce que le prix lui convient ?                     -> palier de prix, remise, budget

Le JSON contient une ligne par écoute : on le RÉSUME par (compte, artiste) puis on le colle au CSV.

Usage (depuis le notebook) :
    from features import load_data, build_features, FEATURE_GROUPS, CAT_COLS
    train, test, app = load_data(".")
    tr = build_features(train, app)
    te = build_features(test, app)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Les 5 artistes des concerts (les autres artistes du catalogue sont des "Library ..." de fond).
CONCERT_ARTISTS = ["A01", "A02", "A03", "A04", "A05"]


# =============================================================================
# 1. CHARGEMENT
# =============================================================================
def load_data(data_dir="."):
    """Charge train.csv, test.csv et music_app.json depuis data_dir."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    with open(data_dir / "music_app.json", encoding="utf-8") as f:
        app = json.load(f)
    return train, test, app


def flatten_plays(app):
    """
    Transforme le JSON imbriqué (comptes -> sessions -> tracks) en un DataFrame plat :
    une ligne = une écoute. On garde l'id de session car une session = un jour d'écoute,
    ce qui permet de compter le nombre de JOURS différents où l'on a écouté un artiste.
    """
    rows = []
    for acc in app["accounts"]:
        uid = acc["music_app_user_id"]
        for s in acc["sessions"]:
            for t in s["tracks"]:
                rows.append({"music_app_user_id": uid, "session_id": s["session_id"], **t})
    plays = pd.DataFrame(rows)
    plays["played_at"] = pd.to_datetime(plays["played_at"], utc=True)
    return plays


# =============================================================================
# 2. FEATURES ISSUES DE L'APP (bloc "GOÛT")
# =============================================================================
def app_features(app):
    """
    Renvoie un DataFrame indexé par (music_app_user_id, artist_id) avec les features de goût,
    pour les 5 artistes des concerts.

    Points clés (découverts en EDA) :
      - 'autoplay' = écoute subie, 'search' = écoute choisie. Avoir beaucoup d'écoutes en autoplay
        ne prouve PAS qu'on est fan (le coefficient de artist_plays était négatif en v1).
        -> on sépare search / autoplay.
      - Un fan revient : le nombre de JOURS distincts d'écoute est plus robuste que le nombre
        d'écoutes (une seule session d'autoplay peut faire 30 écoutes).
      - La récence compte : un fan d'il y a un an n'est pas un fan d'aujourd'hui.
      - On travaille en PARTS (share) : 50 écoutes, c'est énorme pour un petit auditeur et
        négligeable pour un gros. La part de l'artiste dans les écoutes de la personne
        neutralise ce biais.
    """
    plays = flatten_plays(app)
    history_end = pd.Timestamp(app["history_ends_before"])

    plays["is_search"] = plays["source"].eq("search")
    plays["is_autoplay"] = ~plays["is_search"]
    plays["completion"] = (plays["played_ms"] / plays["track_ms"]).clip(upper=1)
    plays["days_ago"] = (history_end - plays["played_at"]).dt.total_seconds() / 86400
    plays["recent_30d"] = plays["days_ago"] <= 30

    # --- Totaux par utilisateur (dénominateurs des parts) ---
    user = plays.groupby("music_app_user_id").agg(
        u_plays=("track_id", "size"),
        u_search=("is_search", "sum"),
        u_saved=("saved", "sum"),
        u_days=("session_id", "nunique"),
        u_recent=("recent_30d", "sum"),
    )

    # --- Agrégats par (utilisateur, artiste), uniquement pour les 5 artistes de concert ---
    p5 = plays[plays["artist_id"].isin(CONCERT_ARTISTS)]
    art = p5.groupby(["music_app_user_id", "artist_id"]).agg(
        art_plays=("track_id", "size"),
        art_search=("is_search", "sum"),
        art_autoplay=("is_autoplay", "sum"),
        art_saved=("saved", "sum"),
        art_days=("session_id", "nunique"),
        art_recent=("recent_30d", "sum"),
        art_completion=("completion", "mean"),
        art_last_days_ago=("days_ago", "min"),
    )
    # Complétion des écoutes CHOISIES seulement : écouter jusqu'au bout un titre qu'on a cherché
    art["art_search_completion"] = (
        p5[p5["is_search"]].groupby(["music_app_user_id", "artist_id"])["completion"].mean()
    )

    # On veut une ligne pour CHAQUE (utilisateur actif, artiste de concert), même s'il n'a
    # jamais écouté l'artiste -> dans ce cas les compteurs valent 0 (c'est un vrai zéro,
    # puisque l'utilisateur est actif et qu'on observe ses écoutes).
    full_index = pd.MultiIndex.from_product(
        [user.index, CONCERT_ARTISTS], names=["music_app_user_id", "artist_id"]
    )
    art = art.reindex(full_index)
    count_cols = ["art_plays", "art_search", "art_autoplay", "art_saved", "art_days", "art_recent"]
    art[count_cols] = art[count_cols].fillna(0)
    # Jamais écouté -> "dernière écoute" très ancienne (fenêtre max ~ 1 an) plutôt que NaN
    art["art_last_days_ago"] = art["art_last_days_ago"].fillna(400)

    # --- Parts : poids de l'artiste dans les habitudes de la personne ---
    art = art.join(user, on="music_app_user_id")
    art["art_share"] = art["art_plays"] / art["u_plays"]
    art["art_search_share"] = art["art_search"] / art["u_search"].replace(0, np.nan)
    art["art_saved_share"] = art["art_saved"] / art["u_saved"].replace(0, np.nan)
    art["art_days_share"] = art["art_days"] / art["u_days"]
    art["art_recent_share"] = art["art_recent"] / art["u_recent"].replace(0, np.nan)
    art["art_autoplay_ratio"] = art["art_autoplay"] / art["art_plays"].replace(0, np.nan)

    # --- Affinité de GENRE (utile pour qui écoute le genre sans écouter l'artiste) ---
    # Les artistes "Library ..." servent exactement à ça : ils apportent des écoutes de genre.
    genre_share = pd.crosstab(plays["music_app_user_id"], plays["genre"], normalize="index")
    artist_genres = {a["artist_id"]: a["genres"] for a in app["catalog"]["artists"]}
    gen = []
    for a in CONCERT_ARTISTS:
        g = [c for c in artist_genres[a] if c in genre_share.columns]
        # Somme des parts d'écoute dans les genres du concert. Tous les concerts contiennent
        # 'pop' : on calcule aussi la version SANS pop, plus discriminante.
        g_no_pop = [c for c in g if c != "pop"]
        gen.append(pd.DataFrame({
            "music_app_user_id": genre_share.index,
            "artist_id": a,
            "genre_affinity": genre_share[g].sum(axis=1).values,
            "genre_affinity_no_pop": genre_share[g_no_pop].sum(axis=1).values,
        }))
    gen = pd.concat(gen).set_index(["music_app_user_id", "artist_id"])
    art = art.join(gen)

    keep = [
        "art_plays", "art_search", "art_autoplay", "art_saved", "art_days", "art_recent",
        "art_completion", "art_search_completion", "art_last_days_ago",
        "art_share", "art_search_share", "art_saved_share", "art_days_share",
        "art_recent_share", "art_autoplay_ratio",
        "genre_affinity", "genre_affinity_no_pop",
        "u_plays", "u_days",
    ]
    status = pd.DataFrame(
        [(a["music_app_user_id"], a["activity_status"]) for a in app["accounts"]],
        columns=["music_app_user_id", "activity_status"],
    )
    return art[keep].reset_index(), status


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau entre deux points (en km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# =============================================================================
# 3. CONSTRUCTION COMPLÈTE
# =============================================================================
_APP_CACHE = {}


def build_features(df, app):
    """
    Prend train ou test (CSV brut) + le JSON, renvoie le DataFrame enrichi.
    Exactement les mêmes transformations sont appliquées au train et au test.
    Aucune feature n'utilise la cible 'buy' -> pas de fuite.
    """
    df = df.copy()

    # Le résumé du JSON est long à calculer (~550k écoutes) : on le met en cache.
    if id(app) not in _APP_CACHE:
        _APP_CACHE[id(app)] = app_features(app)
    art, status = _APP_CACHE[id(app)]

    # ------------------------------------------------------------------ GOÛT (app)
    df = df.merge(status, on="music_app_user_id", how="left")
    df["activity_status"] = df["activity_status"].fillna("unlinked")  # pas de compte lié
    df = df.merge(art, on=["music_app_user_id", "artist_id"], how="left")
    # Piège "missing ≠ empty" : en EDA, empty / missing / unlinked achètent tous ~50%,
    # contre 31% pour les actifs. Pour eux, "0 écoute" ne veut PAS dire "pas fan" :
    # on n'a simplement pas l'information -> NaN (et pas 0). Le statut reste une feature.
    app_cols = [c for c in art.columns if c not in ("music_app_user_id", "artist_id")]
    df.loc[df["activity_status"] != "active", app_cols] = np.nan
    df["has_app_data"] = (df["activity_status"] == "active").astype(int)

    # Rang de l'artiste parmi les 5 concerts POUR CETTE PERSONNE (1 = son préféré des 5).
    # Capte la préférence relative : on peut aimer les 5 artistes mais en préférer un.
    df["art_rank_in_user"] = df.groupby("user_id")["art_search_share"].rank(ascending=False, method="min")
    df["art_days_rank_in_user"] = df.groupby("user_id")["art_days"].rank(ascending=False, method="min")

    # Genre DÉCLARÉ (bruité selon la consigne) : est-il dans les genres du concert ?
    df["stated_genre_match"] = [
        int(isinstance(s, str) and s in g.split("|"))
        for s, g in zip(df["stated_favourite_genre"], df["genres"])
    ]

    # ------------------------------------------------------------------ INTENTION
    # Voyage : en EDA, "bonne ville ET arrivée autour de la date du concert" -> ~73% d'achat,
    # mais "bonne ville, MAUVAISE date" -> ~10% (moins que sans recherche : 32%) !
    # Une recherche à la mauvaise date est donc un signal NÉGATIF : il faut séparer les cas.
    concert_day = pd.to_datetime(df["concert_at"], utc=True).dt.tz_localize(None).dt.normalize()
    arrival = pd.to_datetime(df["travel_search_arrival"])
    df["travel_gap_days"] = (concert_day - arrival).dt.days  # >0 : arrivée avant le concert
    has_search = df["travel_search_city"].notna()
    city_match = df["travel_search_city"] == df["venue_city"]
    on_date = df["travel_gap_days"].between(-2, 1)  # fenêtre observée en EDA
    df["travel_any"] = has_search.astype(int)
    df["travel_match_on_date"] = (city_match & on_date).astype(int)
    df["travel_match_wrong_date"] = (city_match & ~on_date).astype(int)
    df["travel_other_city"] = (has_search & ~city_match).astype(int)
    df.loc[~city_match, "travel_gap_days"] = np.nan  # l'écart n'a de sens que pour la bonne ville

    # Visites : NaN = tracking manquant (≠ 0 visite) -> on garde le NaN + un indicateur
    df["visits_missing"] = df["event_page_visits_7d"].isna().astype(int)

    # ------------------------------------------------------------------ PROPENSION UTILISATEUR
    # Chaque user a 5 lignes. Certains achètent beaucoup (surtout les non-actifs : 3-4 concerts
    # sur 5). Ces agrégats sur ses 5 lignes mesurent son "envie d'acheter en général".
    # Légitime : les 5 lignes d'un user de test sont toutes disponibles au moment de prédire.
    g = df.groupby("user_id")
    df["u_n_wishlist"] = g["wishlisted"].transform("sum")
    df["u_sum_visits"] = g["event_page_visits_7d"].transform("sum")
    df["u_n_travel_on_date"] = g["travel_match_on_date"].transform("sum")
    df["u_n_travel_any"] = g["travel_any"].transform("sum")
    # Part de l'intérêt de la personne qui porte sur CE concert (relatif à ses autres concerts)
    df["visits_share_in_user"] = df["event_page_visits_7d"] / df["u_sum_visits"].replace(0, np.nan)

    # ------------------------------------------------------------------ ACCÈS (distance, timing)
    # Les coordonnées brutes n'ont pas de sens ; la distance domicile -> salle, si.
    df["distance_km"] = haversine_km(df["home_lat"], df["home_lon"], df["venue_lat"], df["venue_lon"])
    df["log_distance"] = np.log1p(df["distance_km"])  # effet non linéaire : 0 vs 50 km >> 500 vs 550 km
    df["same_city"] = (df["home_city"] == df["venue_city"]).astype(int)

    # Timing : jours restants avant le concert vs délai de réservation habituel de la personne.
    pred_at = pd.to_datetime(df["prediction_at"], utc=True)
    df["days_to_concert"] = (pd.to_datetime(df["concert_at"], utc=True) - pred_at).dt.days
    df["lead_gap"] = df["days_to_concert"] - df["usual_booking_lead_days"]  # >0 : "trop tôt" pour elle
    df["abs_lead_gap"] = df["lead_gap"].abs()

    # ------------------------------------------------------------------ PRIX
    # EDA : 3 paliers de prix par concert (x0.8, x1.0, x1.25 du prix de base), attribués
    # indépendamment du budget -> effet du prix propre. Le prix ABSOLU est confondu avec le
    # concert ; le prix RELATIF (palier) ne l'est pas.
    base_price = df.groupby("concert_id")["ticket_price"].transform("median")
    df["price_ratio"] = df["ticket_price"] / base_price
    df["effective_ratio"] = df["price_ratio"] * (1 - df["discount_pct"] / 100)  # palier + remise
    df["total_cost"] = df["ticket_price"] * (1 - df["discount_pct"] / 100) + df["booking_fee"]
    # Coût comparé à ce que la personne paie d'habitude (NaN pour les first-timers)
    df["cost_vs_typical"] = df["total_cost"] / df["typical_ticket_spend"]
    # EDA : la sensibilité au prix est un peu plus forte pour les petits budgets.
    df["price_x_budget"] = df["effective_ratio"] * (6 - df["spending_capacity_band"])

    return df


# =============================================================================
# 4. GROUPES DE FEATURES (unités d'ablation pour le rapport)
# =============================================================================
FEATURE_GROUPS = {
    "profile": [
        "age", "spending_capacity_band", "past_purchase_count", "first_timer",
        "typical_ticket_spend", "usual_booking_lead_days",
    ],
    "taste_app": [
        "has_app_data", "art_plays", "art_search", "art_autoplay", "art_saved", "art_days",
        "art_recent", "art_completion", "art_search_completion", "art_last_days_ago",
        "art_share", "art_search_share", "art_saved_share", "art_days_share",
        "art_recent_share", "art_autoplay_ratio", "art_rank_in_user", "art_days_rank_in_user",
        "u_plays", "u_days",
    ],
    "taste_genre": ["genre_affinity", "genre_affinity_no_pop", "stated_genre_match"],
    "intent": [
        "wishlisted", "event_page_visits_7d", "visits_missing", "travel_any",
        "travel_match_on_date", "travel_match_wrong_date", "travel_other_city", "travel_gap_days",
    ],
    "user_propensity": [
        "u_n_wishlist", "u_sum_visits", "u_n_travel_on_date", "u_n_travel_any",
        "visits_share_in_user",
    ],
    "access": ["distance_km", "log_distance", "same_city", "days_to_concert", "lead_gap", "abs_lead_gap"],
    "price": [
        "price_ratio", "effective_ratio", "discount_pct", "total_cost",
        "cost_vs_typical", "price_x_budget",
    ],
}

# Variables catégorielles (encodées en one-hot dans les pipelines)
CAT_COLS = ["concert_id", "activity_status", "education"]


def all_num_cols(groups=None):
    """Liste des colonnes numériques pour une sélection de groupes (toutes par défaut)."""
    groups = groups or list(FEATURE_GROUPS)
    return [c for gname in groups for c in FEATURE_GROUPS[gname]]
