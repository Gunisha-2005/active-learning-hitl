"""The pool-based active learning loop (Section II-A of the report)."""
import time

import numpy as np

from .models import train_model, predict_proba
from .oracle import NoisyOracle
from .strategies import select


def initial_seed_set(y, per_class, seed, n_classes=10):
    rng = np.random.RandomState(seed)
    return np.concatenate([rng.choice(np.where(y == c)[0], per_class, replace=False)
                           for c in range(n_classes)])


def run_active_learning(X_pool, y_pool, X_test, y_test, strategy, seed,
                        init_per_class=10, batch=100, budget=1000, noise=0.0,
                        T=20, verbose=True):
    """Run one active learning experiment and return a result dictionary.

    1) train on L, 2) score U, 3) send the b best to the oracle,
    4) move them to L; repeat until |L| = budget.
    """
    rng = np.random.RandomState(seed)
    oracle = NoisyOracle(y_pool, noise=noise, seed=seed)

    lab_idx = initial_seed_set(y_pool, init_per_class, seed)
    lab_y = oracle.label(lab_idx)              # seed labels also come from the oracle
    unl_mask = np.ones(len(X_pool), bool)
    unl_mask[lab_idx] = False

    hist = {"n_labels": [], "acc": [], "query_classes": [], "query_conf": [],
            "query_wrong": [], "round_time": []}
    rnd = 0
    while True:
        t0 = time.time()
        model = train_model(X_pool[lab_idx], lab_y, seed=seed * 1000 + rnd)
        acc = float((predict_proba(model, X_test).argmax(1) == y_test).mean())
        hist["n_labels"].append(int(len(lab_idx)))
        hist["acc"].append(acc)
        if verbose:
            print(f"  [{strategy} s{seed} n{noise}] labels={len(lab_idx):5d} acc={acc:.4f}", flush=True)
        if len(lab_idx) >= budget:
            hist["round_time"].append(time.time() - t0)
            break

        unl_idx = np.where(unl_mask)[0]
        b = min(batch, budget - len(lab_idx))
        pick, _ = select(strategy, model, X_pool[unl_idx], b, rng,
                         X_lab=X_pool[lab_idx], T=T, seed=seed * 1000 + rnd)
        new = unl_idx[pick]

        # Record what was queried: true class, model confidence at query time.
        conf = predict_proba(model, X_pool[new]).max(1)
        new_y = oracle.label(new)
        hist["query_classes"].append(y_pool[new].tolist())
        hist["query_conf"].append(float(conf.mean()))
        hist["query_wrong"].append(int((new_y != y_pool[new]).sum()))

        lab_idx = np.concatenate([lab_idx, new])
        lab_y = np.concatenate([lab_y, new_y])
        unl_mask[new] = False
        hist["round_time"].append(time.time() - t0)
        rnd += 1

    hist.update(strategy=strategy, seed=seed, noise=noise,
                label_noise_rate=float((lab_y != y_pool[lab_idx]).mean()))
    return hist
