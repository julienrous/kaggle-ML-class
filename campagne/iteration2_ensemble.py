"""CPU boosters, alternating Optuna searches and cross-family OOF blends."""
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from optuna.distributions import FloatDistribution, IntDistribution
from xgboost import XGBClassifier

from experiments import SEED, run_id

BOOSTERS = ("lightgbm", "xgboost")
CORE = (*BOOSTERS, "boost", "additive")
TARGET = 40
HISTORICAL = "d6804c6c0b64"

COMMON = {
    "n_estimators": IntDistribution(80, 400, step=20),
    "learning_rate": FloatDistribution(.02, .18, log=True),
    "reg_lambda": FloatDistribution(.01, 50., log=True),
    "colsample_bytree": FloatDistribution(.65, 1.),
}
SPACE = {
    "lightgbm": dict(COMMON, num_leaves=IntDistribution(5, 40),
                     min_child_samples=IntDistribution(15, 150)),
    "xgboost": dict(COMMON, max_depth=IntDistribution(2, 7),
                    min_child_weight=FloatDistribution(1., 40., log=True)),
}


def cpu_booster(c):
    params = dict(random_state=SEED, n_jobs=2, **c["params"])
    if c["model"] == "lightgbm":
        return LGBMClassifier(device_type="cpu", deterministic=True, force_col_wise=True,
                              verbosity=-1, **params)
    return XGBClassifier(device="cpu", tree_method="hist", **params)


def propose(records, family):
    # The committed OOF records are the trial journal, including after a pause.
    history = [r for r in records.values() if r["model"] == family]
    block = ("reference", "intent")[len(history) % 2]
    space = SPACE[family]
    seed = SEED + len(history) * 2 + BOOSTERS.index(family)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=5)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    for r in sorted(history, key=lambda r: (r["stage"], r["id"])):
        if r["block"] == block:
            study.add_trial(optuna.trial.create_trial(params=r["params"], distributions=space,
                                                      value=r["f1_oof"]))
    while True:
        trial = study.ask(fixed_distributions=space)
        c = dict(model=family, block=block, params=trial.params)
        if run_id(c) not in records:
            return c
        study.tell(trial, records[run_id(c)]["f1_oof"])


def blend_candidates(records):
    ranked = sorted((r for r in records.values() if r["model"] != "blend"),
                    key=lambda r: (-r["f1_oof"], r["id"]))
    leaders = {}
    for r in ranked:
        group = leaders.setdefault(r["model"], [])
        if len(group) < 2:
            group.append(r["id"])
    if any(f not in leaders for f in BOOSTERS):
        return
    # Submit the new pair first. Both leaders per family enter pair searches.
    families = list(dict.fromkeys((*BOOSTERS, *leaders)))
    for a, b in combinations(families, 2):
        if a not in BOOSTERS and b not in BOOSTERS:
            continue
        for left, right in product(leaders[a], leaders[b]):
            for w in (.5, .25, .75):
                yield {left: w, right: 1-w}

    # Preserve the internal weights of the historical winner when enriching it.
    if HISTORICAL in records:
        base = records[HISTORICAL]["params"]["members"]
    elif "boost" in leaders and "additive" in leaders:
        # A fresh run directory has no imported historical winner.
        base = {leaders["boost"][0]: .75, leaders["additive"][0]: .25}
    else:
        return
    for size in (1, 2):
        for group in combinations(BOOSTERS, size):
            for ids in product(*(leaders[f] for f in group)):
                for w in (.125, .25, .5):
                    yield {**{i: v*(1-w) for i, v in base.items()},
                           **dict.fromkeys(ids, w/size)}

    for size in (3, 4):
        for group in combinations(CORE, size):
            for ids in product(*(leaders[f] for f in group)):
                # Equal weights, then give each family a turn at double weight.
                for emphasis in (None, *ids):
                    denominator = size + int(emphasis is not None)
                    yield {i: (1 + int(i == emphasis)) / denominator for i in ids}


def run_blends(records, read_pred, publish, stage):
    cached = lru_cache(maxsize=24)(lambda ident: read_pred(records[ident]))
    for weights in blend_candidates(records):
        c = dict(model="blend", block="oof", params={"members": weights})
        if run_id(c) in records:
            continue
        # Float64 accumulation also matches the local final CSV export.
        pred = sum(w * np.asarray(cached(i), dtype=np.float64) for i, w in weights.items())
        publish(c, stage, pred)
