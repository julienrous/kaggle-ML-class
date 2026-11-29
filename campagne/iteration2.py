"""Group-validated, resumable adaptive Kaggle campaign. Run from the project directory."""
import argparse
import json
from itertools import count
import random
import sys
import time
import warnings
from pathlib import Path

try:
    import fcntl  # verrou de campagne, Linux/macOS seulement
except ImportError:
    fcntl = None

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from threadpoolctl import threadpool_limits

from experiments import BLOCKS, SEED, estimator, plans, run_id, threshold
from iteration2_ensemble import BOOSTERS, TARGET, cpu_booster, propose, run_blends
from iteration2_features import load_data
from iteration2_experts import ListeningExperts
from prepare import fingerprint

WINNER = next(c for c in plans() if run_id(c) == "be251ee68c53")
REFERENCE = WINNER["params"]
BLOCK = {"reference": (), "intent": ("listen_",), "catalog": ("catalog_",),
         "offers": ("peer_", "context_"), "profile": ("listen_", "catalog_"),
         "all": ("listen_", "catalog_", "peer_", "context_")}


def config(model, block, params):
    return dict(model=model, block=block, params=params)


def additive(params):
    binner = KBinsDiscretizer(n_bins=params["bins"], encode="onehot", strategy="quantile",
                              subsample=None, quantile_method="averaged_inverted_cdf")
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         FeatureUnion([("linear", StandardScaler()), ("bins", binner)]),
                         LogisticRegression(C=params["C"], max_iter=600, solver="liblinear",
                                            random_state=SEED))


def build(c, active_column):
    if c["model"] in BOOSTERS:
        return cpu_booster(c)
    if c["model"] == "experts":
        return ListeningExperts(c["params"], active_column, additive)
    if c["model"] == "additive":
        return additive(c["params"])
    return estimator(c, 2)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_pred(path, values):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.save(stream, values)
    tmp.replace(path)


def plan(stage, size, records):
    if stage == 0:
        return [config("boost", b, REFERENCE) for b in BLOCK] + [
            config("additive", b, {"C": .1, "bins": 12}) for b in ("reference", "intent", "offers", "all")]
    rng = random.Random(SEED + stage)
    ranked = sorted([r for r in records if r["stage"] < stage and r["model"] != "blend"],
                    key=lambda r: (-r["f1_oof"], r["id"]))
    best_blocks = list(dict.fromkeys(r["block"] for r in ranked))[:3]
    known = {r["id"] for r in ranked}
    batch = []
    families = ["boost", "additive", "boost", "trees", "boost", "additive", "boost", "boost"]
    if stage >= 3:
        families = ["experts", "boost", "additive", "experts", "boost", "trees", "boost", "experts"]
    for i in range(size):
        family = families[i % len(families)]
        leaders = [r for r in ranked if r["model"] == family][:4]
        for attempt in range(2000):
            parent = rng.choice(leaders) if leaders else None
            block = rng.choice(best_blocks if parent is None or rng.random() < .5
                               else [parent["block"], rng.choice(list(BLOCK))])
            if family == "boost":
                base = parent["params"] if parent else REFERENCE
                params = dict(max_leaf_nodes=int(np.clip(round(base["max_leaf_nodes"] * rng.choice([.65, 1, 1.35, 2])), 3, 63)),
                              learning_rate=round(float(np.clip(base["learning_rate"] * rng.uniform(.57, 1.43), .02, .3)), 4),
                              max_iter=int(np.clip(round(base["max_iter"] * rng.uniform(.65, 1.4)), 60, 550)),
                              min_samples_leaf=rng.choice([15, 25, 45, 70, 100, 160]),
                              l2_regularization=rng.choice([0, 1, 3, 6, 12, 25, 50]))
            elif family == "experts":
                source = rng.choice([r for r in ranked if r["model"] == "boost"][:4])
                active_params = dict(source["params"])
                active_params["learning_rate"] = round(active_params["learning_rate"] * rng.uniform(.85, 1.15), 4)
                inactive = rng.choice(["boost", "additive"])
                params = {"active_params": active_params, "inactive": inactive,
                          **({"inactive_leaves": rng.choice([3, 5, 7, 12])} if inactive == "boost"
                             else {"bins": rng.choice([5, 8, 12, 16])})}
            elif family == "additive":
                params = {"bins": rng.choice([5, 8, 12, 16, 24, 32, 48]),
                          "C": round(10 ** rng.uniform(-2.2, .35), 4)}
            else:
                params = {"n_estimators": rng.choice([60, 90, 130]), "min_samples_leaf": rng.choice([2, 4, 7, 12, 18]),
                          "max_features": round(rng.uniform(.4, .98), 3)}
            c = config(family, block, params)
            if run_id(c) not in known:
                break
        else:
            raise RuntimeError("No new configuration found")
        known.add(run_id(c))
        batch.append(c)
    return batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generations", type=int, default=2, help="number of adaptive generations after initial screening")
    p.add_argument("--until-stopped", action="store_true", help="continue until the external supervisor stops the job")
    p.add_argument("--export-only", action="store_true", help="refit and export the best recorded result")
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--runs", type=Path, default=Path("iteration2_runs"))
    args = p.parse_args()
    if args.generations < 0 or args.population < 1:
        p.error("generations must be nonnegative and population must be positive")
    root = args.runs
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / ".lock").open("a", encoding="utf-8")
    if fcntl is not None:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data, extra, names = load_data()
    signature = dict(data=str(data["key"]), code=fingerprint([Path(i) for i in
                     ("iteration2.py", "iteration2_features.py", "iteration2_experts.py", "experiments.py", "iteration2_ensemble.py")]), population=args.population)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != signature:
        sys.exit("Code, data or population changed. Use a fresh --runs directory.")
    write_json(manifest, signature)
    cols = [i for i, name in enumerate(data["columns"]) if name.startswith(BLOCKS[WINNER["block"]])]
    base = data["X"][:, cols]
    active_column = list(data["columns"][cols]).index("music_active")
    X = {b: np.ascontiguousarray(np.column_stack((base, extra[:, [s.startswith(keys) for s in names]])))
         for b, keys in BLOCK.items()}
    fold = data["fold"]
    dev = np.flatnonzero(fold >= 0)
    y = data["y"][dev]
    splits = [(np.flatnonzero(fold[dev] != k), np.flatnonzero(fold[dev] == k)) for k in range(3)]
    pred_dir, logs = root / "oof", root / "results"
    pred_dir.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in logs.glob("*.json")}
    def ordered():
        return sorted(records.values(), key=lambda v: (-v["f1_oof"], v["id"]))
    def publish(c, stage, pred, start=None):
        if start is None:
            start = time.monotonic()
        ident = run_id(c)
        cut, score = threshold(y, pred)
        r = dict(**c, id=ident, stage=stage, f1_oof=score, threshold=cut,
                 fold_f1=[float(f1_score(y[valid], pred[valid] >= cut)) for _, valid in splits],
                 seconds=round(time.monotonic() - start, 2))
        if c["model"] == "blend":
            r["components"] = [dict(id=i, model=records[i]["model"], block=records[i]["block"], weight=w)
                               for i, w in c["params"]["members"].items()]
        save_pred(pred_dir / (ident + ".npy"), pred)
        write_json(logs / (ident + ".json"), r)
        records[ident] = r
        print(f"G{stage} {c['model']:9} {c['block']:12} {ident} {score:.5f}", flush=True)
    def read_pred(r):
        return np.load(pred_dir / (r["id"] + ".npy"), allow_pickle=False)
    def export():
        best = ordered()[0]
        out = root / "submission_iteration2.csv"
        stamp = root / "submission_model.json"
        if out.exists() and stamp.exists() and json.loads(stamp.read_text(encoding="utf-8"))["id"] == best["id"]:
            return
        comps = best["params"]["members"] if best["model"] == "blend" else {best["id"]: 1.}
        scores = np.zeros(len(data["test_ids"]))
        for ident, w in comps.items():
            c = records[ident]
            model = build(c, active_column)
            matrix = X[c["block"]]
            model.fit(matrix[:len(fold)], data["y"])
            scores += w * model.predict_proba(matrix[len(fold):])[:, 1].astype(np.float64)
        pred = (scores >= best["threshold"]).astype(int)
        sample = pd.read_csv("data/sample_submission.csv")
        if len(pred) != 20000 or not np.array_equal(sample.row_id, data["test_ids"]) or not sample.row_id.is_unique:
            raise ValueError("Submission alignment problem")
        sample["buy"] = pred
        tmp = out.with_suffix(".partial")
        sample[["row_id", "buy"]].to_csv(tmp, index=False)
        tmp.replace(out)
        write_json(stamp, best)
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._discretization")
        if args.export_only:
            if not records:
                p.error("no result to export")
            export()
            return
        completed = root / "completed.json"
        first = json.loads(completed.read_text(encoding="utf-8"))["stage"] + 1 if completed.is_file() else 0
        stages = count(first) if args.until_stopped else range(first, args.generations + 1)
        for stage in stages:
            def fit_config(c):
                if run_id(c) in records:
                    return
                t = time.monotonic()
                pred = np.empty(len(dev))
                for train, valid in splits:
                    model = build(c, active_column)
                    matrix = X[c["block"]]
                    model.fit(matrix[dev[train]], y[train])
                    pred[valid] = model.predict_proba(matrix[dev[valid]])[:, 1]
                publish(c, stage, pred, t)
            def tune(family):
                fit_config(propose(records, family))
                run_blends(records, read_pred, publish, stage)

            # Recover unfinished blends before training any further candidates.
            run_blends(records, read_pred, publish, stage)
            counts = {f: sum(r["model"] == f for r in records.values()) for f in BOOSTERS}
            warming = min(counts.values()) < TARGET
            while min(counts.values()) < TARGET:
                family = min(BOOSTERS, key=counts.get)
                tune(family)
                counts[family] += 1
            if not warming:
                for family in BOOSTERS:
                    if not any(r["model"] == family and r["stage"] == stage for r in records.values()):
                        tune(family)
            for c in plan(stage, args.population, list(records.values())):
                fit_config(c)
            run_blends(records, read_pred, publish, stage)
            export()
            listing = root / "classement.partial"
            pd.DataFrame(ordered()).to_csv(listing, index=False)
            listing.replace(root / "classement.csv")
            write_json(completed, {"stage": stage})
            print(f"G{stage} complète | meilleur F1 {ordered()[0]['f1_oof']:.5f}", flush=True)


if __name__ == "__main__":
    main()
