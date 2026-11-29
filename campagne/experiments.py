"""Run grouped validation, search model/feature combinations and export a Kaggle CSV."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SEED = 20261119
BLOCKS = {
    "base": ("base_",),
    "offer": ("base_", "offer_"),
    "offer_relative": ("base_", "offer_", "relative_"),
    "music": ("base_", "music_"),
    "offer_music": ("base_", "offer_", "music_"),
    "offer_music_relative": ("base_", "offer_", "relative_", "music_"),
    "all": ("base_", "offer_", "relative_", "music_", "musicrel_"),
}


def grid(**values):
    return [dict(zip(values, v)) for v in itertools.product(*values.values())]


def plans():
    grids = {
        "logistic": grid(C=[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]),
        "boost": grid(max_leaf_nodes=[7, 15, 31, 63], learning_rate=[0.035, 0.075, 0.15],
                      max_iter=[100, 220], l2_regularization=[0, 3, 15], min_samples_leaf=[25, 70]),
        "trees": grid(n_estimators=[100, 240], min_samples_leaf=[3, 10, 30],
                      max_features=[0.5, 0.8, 1.0]),
    }
    start = [
        ("logistic", "base", {"C": 0.1}), ("logistic", "offer", {"C": 0.1}),
        ("logistic", "offer_relative", {"C": 0.1}),
        ("logistic", "offer_music_relative", {"C": 0.1}),
        ("logistic", "all", {"C": 0.1}),
        ("boost", "all", dict(max_leaf_nodes=15, learning_rate=0.075, max_iter=100,
                              l2_regularization=3, min_samples_leaf=25)),
        ("trees", "all", dict(n_estimators=100, min_samples_leaf=10, max_features=0.8)),
    ]
    # Keep model families mixed even though their search spaces have different sizes.
    rng = random.Random(SEED)
    queues = [[(family, block, pars) for block in BLOCKS for pars in options
               if (family, block, pars) not in start] for family, options in grids.items()]
    for q in queues:
        rng.shuffle(q)
    candidates = start + [item for row in itertools.zip_longest(*queues) for item in row if item]
    return [dict(model=m, block=b, params=p) for m, b, p in candidates]


def estimator(config, threads):
    m, params = config["model"], config["params"]
    if m == "boost":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=SEED, **params)
    if m == "trees":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             ExtraTreesClassifier(random_state=SEED, n_jobs=threads, **params))
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=600, random_state=SEED, **params))


def threshold(y, scores):
    """Exact pooled F1 maximum over distinct cutoffs, keeping tied scores together."""
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    end = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    true_pos = np.cumsum(y[order], dtype=int)[end]
    f1 = 2 * true_pos / (end + 1 + np.sum(y))
    best = np.argmax(f1)
    return float(s[end[best]]), float(f1[best])


def selected(data, config):
    indices = [i for i, name in enumerate(data["columns"]) if name.startswith(BLOCKS[config["block"]])]
    return np.ascontiguousarray(data["X"][:, indices])


def fit_score(config, threads, X, y, fit_rows, eval_rows):
    model = estimator(config, threads)
    model.fit(X[fit_rows], y[fit_rows])
    return model.predict_proba(X[eval_rows])[:, 1]


def evaluate(data, config, threads):
    start = time.monotonic()
    X, y, fold = selected(data, config), data["y"], data["fold"]
    oof = np.full(len(y), np.nan)
    for k in (0, 1, 2):
        valid = np.flatnonzero(fold == k)
        oof[valid] = fit_score(config, threads, X, y, np.flatnonzero((fold >= 0) & (fold != k)), valid)
    dev = fold >= 0
    cut, score = threshold(y[dev], oof[dev])
    per_fold = [float(f1_score(y[fold == k], oof[fold == k] >= cut)) for k in (0, 1, 2)]
    return {**config, "f1_oof": score, "threshold": cut,
            "fold_f1": per_fold, "seconds": round(time.monotonic() - start, 2)}


def run_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def search(args, data, folder):
    deadline = time.monotonic() + args.hours * 3600
    done = 0
    for config in plans():
        ident = run_id(config)
        path = folder / (ident + ".json")
        if path.exists():
            continue
        if done >= args.trials or time.monotonic() >= deadline:
            break
        result = evaluate(data, config, args.threads)
        result["id"] = ident
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(path)
        done += 1
        print(f"{ident} {result['model']:9} {result['block']:20} "
              f"F1={result['f1_oof']:.5f} threshold={result['threshold']:.4f} "
              f"{result['seconds']:.2f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["search", "leaderboard", "holdout", "submit"])
    p.add_argument("--features", type=Path, default=Path("work/features.npz"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--trials", type=int, default=7, help="number of new completed configurations")
    p.add_argument("--hours", type=float, default=48)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--id", help="choose an existing trial; default is highest development F1")
    p.add_argument("--out", type=Path, default=Path("submission.csv"))
    args = p.parse_args()
    if args.threads < 1 or args.hours <= 0 or args.trials < 1:
        p.error("threads, hours and trials must be positive")
    with np.load(args.features, allow_pickle=False) as archive:
        data = dict(archive)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    folder = args.runs / (str(data["key"]) + "-" + version)
    folder.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        if args.action == "search":
            search(args, data, folder)
            return
        results = sorted((json.loads(f.read_text(encoding="utf-8")) for f in folder.glob("*.json")),
                         key=lambda r: (-r["f1_oof"], r["id"]))
        if not results:
            p.error("no results yet; run search")
        if args.action == "leaderboard":
            for r in results[:20]:
                print(r["id"], r["model"], r["block"], round(r["f1_oof"], 5), r["params"])
            return
        result = next((r for r in results if r["id"] == args.id), None) if args.id else results[0]
        if result is None:
            p.error("unknown trial id")
        X, y, fold = selected(data, result), data["y"], data["fold"]
        cut = result["threshold"]
        if args.action == "holdout":
            valid = np.flatnonzero(fold == -1)
            prob = fit_score(result, args.threads, X, y, np.flatnonzero(fold >= 0), valid)
            print(result["id"], "reserved F1", f1_score(y[valid], prob >= cut))
            return
        prob = fit_score(result, args.threads, X, y, np.arange(len(y)), np.arange(len(y), len(X)))
        pred = (prob >= cut).astype(int)
        if len(pred) != 20000 or len(set(data["test_ids"])) != len(pred):
            raise ValueError("Invalid submission length or IDs")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["row_id", "buy"])
            writer.writerows(zip(data["test_ids"], pred))
        print(result["id"], args.out, len(pred), "rows,", int(pred.sum()), "positives")


if __name__ == "__main__":
    main()
