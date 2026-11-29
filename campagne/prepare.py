"""Build one feature vector per offer using only pre-sale observations."""
import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


FILES = ("train.csv", "test.csv", "sample_submission.csv", "music_app.json")
SEED = 20261119


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


def music_features(history, offers):
    """Aggregate once per account, then look up its five candidate artists."""
    snapshot = history["history_ends_before"]
    cutoff = date.fromisoformat(snapshot[:10])
    genre_map = {a["artist_id"]: set(a["genres"]) for a in history["catalog"]["artists"]}
    candidates = sorted(offers.artist_id.unique())
    records = []
    for account in history["accounts"]:
        counts, genre_counts = Counter(), Counter()
        last = {}
        total = 0
        for session in account["sessions"]:
            for t in session["tracks"]:
                if t["played_at"] >= snapshot:
                    raise ValueError("Listening event at or after the cutoff")
                a = t["artist_id"]
                days = (cutoff - date.fromisoformat(t["played_at"][:10])).days
                ratio = t["played_ms"] / t["track_ms"]
                total += 1
                genre_counts[t["genre"]] += 1
                counts[a, "plays"] += 1
                counts[a, "search"] += t["source"] == "search"
                counts[a, "saved"] += int(t["saved"])
                counts[a, "completion"] += ratio
                counts[a, "recent"] += days <= 14
                counts[a, "minutes"] += t["played_ms"] / 60000
                last[a] = min(last.get(a, days), days)
        for a in candidates:
            n = counts[a, "plays"]
            records.append({
                "music_app_user_id": account["music_app_user_id"], "artist_id": a,
                "music_active": int(account["activity_status"] == "active"),
                "music_empty": int(account["activity_status"] == "empty"),
                "music_missing": int(account["activity_status"] == "missing"),
                "music_total_log": np.log1p(total), "music_plays_log": np.log1p(n),
                "music_artist_share": n / max(total, 1),
                "music_search_log": np.log1p(counts[a, "search"]),
                "music_saved_log": np.log1p(counts[a, "saved"]),
                "music_completion": counts[a, "completion"] / n if n else np.nan,
                "music_recent_log": np.log1p(counts[a, "recent"]),
                "music_minutes_log": np.log1p(counts[a, "minutes"]),
                "music_days_since": last.get(a, np.nan),
                "music_genre_share": sum(genre_counts[g] for g in genre_map[a]) / max(total, 1),
            })
    return pd.DataFrame(records)


def make_features(offers, history):
    f = pd.DataFrame(index=offers.index)
    num = ["age", "spending_capacity_band", "past_purchase_count", "first_timer",
           "typical_ticket_spend", "usual_booking_lead_days", "ticket_price", "booking_fee",
           "discount_pct", "event_page_visits_7d", "wishlisted"]
    for k in num:
        f["base_" + k] = offers[k]
    for level in ["secondary", "undergraduate", "postgraduate"]:
        f["base_edu_" + level] = offers.education.eq(level)
    for concert in sorted(offers.concert_id.unique()):
        f["base_" + concert] = offers.concert_id.eq(concert)
    f["base_no_music_link"] = offers.music_app_user_id.isna()

    lat1, lon1, lat2, lon2 = [np.radians(offers[k]) for k in
                              ("home_lat", "home_lon", "venue_lat", "venue_lon")]
    chord = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    f["offer_log_km"] = np.log1p(12742 * np.arcsin(np.sqrt(chord.clip(0, 1))))
    f["offer_home_city"] = offers.home_city.eq(offers.venue_city)
    f["offer_genre_match"] = [int(g in genres.split("|")) if pd.notna(g) else np.nan
                              for g, genres in zip(offers.stated_favourite_genre, offers.genres)]
    date_concert = pd.to_datetime(offers.concert_at, utc=True).dt.normalize()
    date_trip = pd.to_datetime(offers.travel_search_arrival, utc=True)
    trip_gap = (date_trip - date_concert).dt.days
    f["offer_trip_recorded"] = date_trip.notna()
    f["offer_trip_city"] = offers.travel_search_city.eq(offers.venue_city).fillna(False)
    f["offer_trip_gap"] = trip_gap.abs()
    f["offer_trip_near"] = f.offer_trip_city & trip_gap.abs().le(2)
    lead = (date_concert - pd.to_datetime(offers.prediction_at, utc=True)).dt.days
    f["offer_booking_gap"] = (lead - offers.usual_booking_lead_days).abs()
    price = offers.ticket_price * (1 - offers.discount_pct / 100) + offers.booking_fee
    f["offer_total_price"] = price
    f["offer_price_ratio"] = price / offers.typical_ticket_spend
    f["offer_above_budget"] = price - offers.typical_ticket_spend

    music = offers[["music_app_user_id", "artist_id"]].merge(
        music_features(history, offers), on=["music_app_user_id", "artist_id"],
        how="left", sort=False, validate="many_to_one")
    if not music.artist_id.reset_index(drop=True).equals(offers.artist_id.reset_index(drop=True)):
        raise ValueError("Music join changed offer order")
    f = pd.concat([f, music.filter(regex="^music_(?!app_user_id$)")], axis=1)
    for k in ("base_event_page_visits_7d", "base_wishlisted", "offer_total_price", "offer_log_km"):
        f["relative_" + k] = f[k].groupby(offers.user_id).rank(pct=True)
    for k in ("music_plays_log", "music_recent_log", "music_genre_share"):
        f["musicrel_" + k] = f[k].groupby(offers.user_id).rank(pct=True)
    return f.astype("float32")


def prepare(raw, out):
    train, test, sample = [pd.read_csv(raw / n) for n in FILES[:3]]
    if not test.row_id.equals(sample.row_id) or len(test) != 20000:
        raise ValueError("Test and sample IDs do not match the competition format")
    if not set(train.buy.unique()) == {0, 1} or "buy" in test:
        raise ValueError("Unexpected label schema")
    if set(train.user_id) & set(test.user_id):
        raise ValueError("Training and test users overlap")
    offers = pd.concat([train.drop(columns="buy"), test], ignore_index=True)
    if (not offers.row_id.is_unique or offers.duplicated(["user_id", "concert_id"]).any()
            or not offers.groupby("user_id").size().eq(5).all() or offers.concert_id.nunique() != 5):
        raise ValueError("Expected one row for each of the same five concerts per user")
    with (raw / FILES[3]).open(encoding="utf-8") as stream:
        history = json.load(stream)
    if not offers.prediction_at.eq(history["history_ends_before"]).all():
        raise ValueError("Inconsistent snapshot")
    f = make_features(offers, history)
    # Split before fitting or tuning. Every user has the same five candidate concerts.
    users = np.random.default_rng(SEED).permutation(sorted(train.user_id.unique()))
    n_hold = round(len(users) * 0.15)
    assignments = {u: -1 for u in users[:n_hold]}
    assignments.update({u: i % 3 for i, u in enumerate(users[n_hold:])})
    out.parent.mkdir(parents=True, exist_ok=True)
    key = fingerprint([Path(__file__)] + [raw / n for n in FILES])
    with out.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, X=f.to_numpy(), columns=np.array(list(f)),
                            y=train.buy.to_numpy(dtype="int8"),
                            fold=train.user_id.map(assignments).to_numpy(dtype="int8"),
                            test_ids=test.row_id.to_numpy(dtype=str), key=np.array(key))
    out.with_suffix(".partial").replace(out)
    print(f"{len(train):,} training rows, {len(test):,} test rows, {f.shape[1]} features; "
          f"{len(users)-n_hold} development and {n_hold} reserved users.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("work/features.npz"))
    args = p.parse_args()
    prepare(args.data, args.out)
