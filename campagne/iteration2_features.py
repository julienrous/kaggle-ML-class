"""Additional pre-sale features. All aggregations concern one user's own history or offers."""
from collections import defaultdict
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import FILES, fingerprint


def artist_signals(account, artists, candidates, cutoff, snapshot):
    events = defaultdict(list)
    for s, session in enumerate(account["sessions"]):
        for t in session["tracks"]:
            if t["played_at"] >= snapshot:
                raise ValueError("Post-snapshot track")
            days = (cutoff - date.fromisoformat(t["played_at"][:10])).days
            events[t["artist_id"]].append((days, t["played_ms"] / t["track_ms"],
                                            t["source"] == "search", t["saved"], t["genre"], t["track_id"], s))
    signal, genre_sum = {}, defaultdict(float)
    for artist in artists:
        tracks = events[artist]
        days = np.array([t[0] for t in tracks])
        ratios = np.array([t[1] for t in tracks])
        searched = np.array([t[2] for t in tracks], dtype=bool)
        saved = np.array([t[3] for t in tracks], dtype=bool)
        intentional = searched | saved
        n = len(tracks)
        strength = (searched.astype(float) + ratios + 2 * saved - (ratios < .35))
        for t, v in zip(tracks, strength):
            genre_sum[t[4]] += v
        def avg(x):
            return x.mean() if x.size else np.nan
        signal[artist] = dict(
            intent=n and strength.sum() or 0., listens=n, searches=searched.sum(),
            completed=(ratios >= .8).sum(), skipped=(ratios < .35).sum(),
            deliberate_complete=(searched & (ratios >= .8)).sum(),
            deliberate_skip=(searched & (ratios < .35)).sum(),
            intentional_fraction=avg(intentional), search_completion=avg(ratios[searched]),
            auto_completion=avg(ratios[~searched]), saved_fraction=avg(saved),
            median_completion=np.median(ratios) if n else np.nan,
            unique_days=len(set(days)), unique_tracks=len({t[5] for t in tracks}),
            unique_sessions=len({t[6] for t in tracks}), week=(days <= 7).sum(),
            month=(days <= 30).sum(), old=(days > 30).sum(),
            decayed_intent=np.sum(strength * np.exp(-days / 15)),
            decayed_search=np.sum(searched * np.exp(-days / 30)))
    magnitude = sum(x["listens"] for x in signal.values())
    total_intent = sum(x["intent"] for x in signal.values())
    for a in candidates:
        current = signal[a]
        others = [v for k, v in signal.items() if k != a]
        record = {"music_app_user_id": account["music_app_user_id"], "artist_id": a}
        for k, v in current.items():
            record["listen_" + k] = v
        record.update(
            catalog_intent_share=current["intent"] / max(1, total_intent),
            catalog_margin=current["intent"] - max(x["intent"] for x in others),
            catalog_rank=sum(x["intent"] > current["intent"] for x in others),
            catalog_genre_intent=sum(genre_sum[g] for g in artists[a]) / max(1, total_intent),
            catalog_distinct=sum(x["listens"] > 0 for x in signal.values()),
            catalog_search_rate=sum(x["searches"] for x in signal.values()) / max(1, magnitude))
        yield record


def additions(raw, offers):
    with (raw / "music_app.json").open(encoding="utf-8") as stream:
        h = json.load(stream)
    snapshot = h["history_ends_before"]
    if not offers.prediction_at.eq(snapshot).all():
        raise ValueError("Inconsistent prediction date")
    cutoff = date.fromisoformat(snapshot[:10])
    artists = {a["artist_id"]: a["genres"] for a in h["catalog"]["artists"]}
    candidates = sorted(offers.artist_id.unique())
    rows = [r for account in h["accounts"] for r in
            artist_signals(account, artists, candidates, cutoff, snapshot)]
    del h
    f = offers[["row_id", "music_app_user_id", "artist_id"]].merge(
        pd.DataFrame(rows), how="left", on=["music_app_user_id", "artist_id"], validate="many_to_one")
    if not f.row_id.equals(offers.row_id):
        raise ValueError("Music join changed offer order")
    f = f.drop(columns=["row_id", "music_app_user_id", "artist_id"])
    user = offers.user_id
    for name in ("listen_intent", "listen_decayed_intent", "catalog_genre_intent"):
        g = f[name].groupby(user)
        f["peer_" + name + "_mean_diff"] = f[name] - g.transform("mean")
        f["peer_" + name + "_best_diff"] = f[name] - g.transform("max")
    for name in ("wishlisted", "event_page_visits_7d", "ticket_price"):
        g = offers[name].groupby(user)
        f["peer_" + name + "_others"] = (g.transform("sum", min_count=1) - offers[name]) / (g.transform("count") - 1).replace(0, np.nan)
    event = pd.to_datetime(offers.concert_at, utc=True).dt.normalize()
    trip = pd.to_datetime(offers.travel_search_arrival, utc=True)
    days = (trip - event).dt.days
    f["context_trip_same_city_days"] = days.where(offers.travel_search_city.eq(offers.venue_city))
    f["context_trip_signed"] = days
    f["context_booking_signed"] = (event - pd.to_datetime(offers.prediction_at, utc=True)).dt.days - offers.usual_booking_lead_days
    for genre in sorted(offers.stated_favourite_genre.dropna().unique()):
        f["context_genre_" + genre] = offers.stated_favourite_genre.eq(genre)
    return f.astype("float32")


def load_data(raw=Path("data"), base=Path("work/features.npz"), cache=Path("work/iteration2_features.npz")):
    with np.load(base, allow_pickle=False) as archive:
        d = dict(archive)
    if str(d["key"]) != fingerprint([Path(__file__).with_name("prepare.py")] + [raw / n for n in FILES]):
        raise ValueError("Rebuild work/features.npz with prepare.py for the current raw data")
    key = fingerprint([Path(__file__), base])
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as ar:
            if str(ar["key"]) == key:
                return d, ar["X"], ar["columns"]
    train, test = pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv")
    if not (np.array_equal(test.row_id, d["test_ids"]) and np.array_equal(train.buy, d["y"])):
        raise ValueError("Cached rows disagree with raw data")
    offers = pd.concat((train.drop(columns="buy"), test), ignore_index=True)
    f = additions(raw, offers)
    with cache.with_suffix(".partial").open("wb") as s:
        np.savez_compressed(s, key=key, X=f.to_numpy(), columns=np.array(list(f)))
    cache.with_suffix(".partial").replace(cache)
    return d, f.to_numpy(), np.array(list(f))
