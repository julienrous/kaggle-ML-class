"""One pre-specified local OOF grid around the final four-family incumbent."""
import argparse
try:
    import fcntl  # verrou de campagne, disponible sous Linux/macOS seulement
except ImportError:  # Windows : l'export et la validation n'en ont pas besoin
    fcntl = None
from itertools import permutations, product
import json
from pathlib import Path
from shutil import disk_usage
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from experiments import run_id, threshold
from iteration2 import save_pred, write_json
GIB = 1024 ** 3

ROOT = Path("iteration2_runs")
CENTER = "45473098a0ed"


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--joint-005", action="store_true", help="scan all four weights in steps of 0.05 percentage points")
    group.add_argument("--joint", action="store_true", help="scan all four weights within one percentage point")
    group.add_argument("--fine", action="store_true", help="scan the LightGBM/XGBoost split from 19 to 21 percent")
    args = parser.parse_args()
    with (ROOT / ".lock").open("a") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.fine, args.joint or args.joint_005, args.joint_005)


def ranked_threshold(y, scores):
    last = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(y)-1]
    values = 2 * np.cumsum(y, dtype=int)[last] / (last + 1 + y.sum())
    pos = np.argmax(values)
    return float(scores[last[pos]]), float(values[pos])


def binary_f1(target, positives, selected):
    return float(2 * np.count_nonzero(target & selected) / (positives + selected.sum()))


def evaluate(fine, joint, half_step=False):
    if disk_usage(ROOT).free < 20 * GIB:
        raise RuntimeError("Moins de 20 Gio libres")
    logs, oof = ROOT / "results", ROOT / "oof"
    records = {p.stem: json.loads(p.read_text()) for p in logs.glob("*.json")}
    center = records[CENTER]
    members = center["params"]["members"]
    ids = list(members)
    units = np.array([8, 8, 8, 16])
    assert np.array_equal(units / 40, list(members.values()))
    with np.load("work/features.npz") as data:
        fold = data["fold"]
        y = data["y"][fold >= 0]
        fold = fold[fold >= 0]
    sources = [np.load(oof / (i + ".npy")) for i in ids]
    assert all(p.shape == y.shape and np.isfinite(p).all() for p in sources)
    if fine or joint:
        assert [records[i]["model"] for i in ids] == ["lightgbm", "xgboost", "boost", "additive"]
        grid = [np.array([200+d, 200-d, 200, 400]) for d in sorted(range(-10, 11), key=abs)]
        if joint:
            radius = 20 if half_step else 10
            offsets = [(a, b, c, -a-b-c) for a, b, c in product(range(-radius, radius+1), repeat=3)
                       if abs(a+b+c) <= radius]
            offsets.sort(key=lambda d: sum(v*v for v in d))
            grid = [units * (50 if half_step else 25) + d for d in offsets]
        denominator = 2000 if half_step else 1000
    else:
        denominator = 40
        grid = [units]
        for step in (1, 2):
            for left, right in permutations(range(4), 2):
                w = units.copy()
                w[left] -= step
                w[right] += step
                grid.append(w)
    # Re-running this fixed series must neither repeat nor overwrite any result.
    candidates = []
    masks = [fold == k for k in range(3)]
    checks = [dict(fold=k) for k in range(3)]
    best_train = [-1.] * 3
    reused = 0
    stage = center.get("local_stage", max(r["stage"] for r in records.values()
                                          if "local_center" not in r) + 1)
    # Most rows stay close to their rank under the center weights.
    # A shared rank order yields exact cutoffs for the pool and its fold subsets.
    center_order = np.argsort(-np.load(oof / (CENTER + ".npy")), kind="stable")
    fold_targets = [(y[m], int(y[m].sum())) for m in masks]
    for index, w in enumerate(grid):
        if index % 100 == 0 and disk_usage(ROOT).free < 20 * GIB:
            raise RuntimeError("Moins de 20 Gio libres")
        start = time.monotonic()
        weights = dict(zip(ids, (w / denominator).tolist()))
        c = dict(model="blend", block="oof", params={"members": weights})
        ident = run_id(c)
        existing = ident in records
        if existing:
            reused += 1
        pred = sum(p * v for p, v in zip(sources, weights.values()))
        order = center_order[np.argsort(-pred[center_order], kind="stable")]
        ranked_scores, ranked_y, ranked_fold = pred[order], y[order], fold[order]
        if not existing:
            cut, score = ranked_threshold(ranked_y, ranked_scores)
            r = dict(**c, id=ident, stage=stage, local_center=CENTER, f1_oof=score,
                     threshold=cut, fold_f1=[binary_f1(*target, pred[m] >= cut)
                                             for m, target in zip(masks, fold_targets)],
                     components=[dict(id=i, model=records[i]["model"], block=records[i]["block"],
                                      weight=v) for i, v in weights.items()],
                     seconds=round(time.monotonic() - start, 3))
            if half_step:
                # This lossless recipe uses the immutable float64 member OOF arrays.
                r["oof_storage"] = "weighted_members"
            else:
                save_pred(oof / (ident + ".npy"), pred)
            write_json(logs / (ident + ".json"), r)
            records[ident] = r
        candidates.append(ident)
        for k, valid in enumerate(masks):
            train = ranked_fold != k
            cut, score = ranked_threshold(ranked_y[train], ranked_scores[train])
            if score > best_train[k]:
                best_train[k] = score
                held_score = float(f1_score(y[valid], pred[valid] >= cut))
                checks[k].update(selected=ident, selected_f1=held_score)
                if ident == CENTER:
                    checks[k]["center_f1"] = held_score
    assert candidates[0] == CENTER and len(set(candidates)) == len(grid)
    local = sorted((records[i] for i in candidates), key=lambda r: -r["f1_oof"])
    if half_step:
        assert len(candidates) == 45961
        # Materialize the local winner for direct inspection and verify against the
        # campaign implementation, including its tie-breaking at equal cutoffs.
        winner = local[0]
        best_pred = sum(p*v for p, v in zip(sources, winner["params"]["members"].values()))
        assert threshold(y, best_pred) == (winner["threshold"], winner["f1_oof"])
        assert np.allclose(winner["fold_f1"], [f1_score(y[m], best_pred[m] >= winner["threshold"])
                                               for m in masks], rtol=0, atol=1e-15)
        path = oof / (winner["id"] + ".npy")
        if not path.exists():
            save_pred(path, best_pred)
    listing = ROOT / "classement.partial"
    pd.DataFrame(sorted(records.values(), key=lambda r: (-r["f1_oof"], r["id"]))).to_csv(listing,index=False)
    listing.replace(ROOT / "classement.csv")
    report = dict(center=CENTER, reused=reused, candidates=[r["id"] for r in local], fold_checks=checks)
    name = "local_weights_joint.json" if joint else ("local_weights_19_21.json" if fine else "local_weights.json")
    if half_step:
        name = "local_weights_joint_005.json"
    write_json(ROOT / name, report)
    print(json.dumps(dict(best=local[0], center=center, checks=checks), ensure_ascii=False))


if __name__ == "__main__":
    main()
