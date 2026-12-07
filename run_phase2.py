"""Run the Phase 2 experiments on Fashion-MNIST.

Examples
--------
    python run_phase2.py                     # everything, 2 worker processes
    python run_phase2.py --workers 1 --quick # tiny smoke test
    python run_phase2.py --only clean        # clean-oracle runs only

Each run is saved to results/phase2/<noise>_<strategy>_s<seed>.json and is
skipped if that file already exists, so the script can be resumed.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "results", "phase2")

STRATS_CLEAN = ["random", "least_conf", "margin", "entropy", "bald", "margin_div"]
STRATS_NOISY = ["random", "margin", "bald", "margin_div"]
SEEDS = [0, 1, 2]
CFG = dict(pool_size=10000, init_per_class=20, batch=200, budget=2000, T=20)


def job_list(only):
    jobs = []
    if only in ("all", "clean"):
        jobs += [(0.0, s, k) for k in SEEDS for s in STRATS_CLEAN]
    if only in ("all", "noisy"):
        jobs += [(nz, s, k) for nz in (0.1, 0.2) for k in SEEDS for s in STRATS_NOISY]
    if only in ("all", "full"):
        jobs += [("full", "full", k) for k in SEEDS]
    return jobs


def run_job(job, cfg=CFG):
    import torch
    torch.set_num_threads(1)
    from al.data import load_fashion_mnist
    from al.loop import run_active_learning
    from al.models import train_model, accuracy

    noise, strat, seed = job
    path = os.path.join(OUT, f"{noise}_{strat}_s{seed}.json")
    if os.path.exists(path):
        return path
    Xp, yp, Xt, yt = load_fashion_mnist(pool_size=cfg["pool_size"])
    t0 = time.time()
    if strat == "full":
        # Reference model trained on every pool label (~32 epochs).
        model = train_model(Xp, yp, seed=seed, steps=5000)
        res = {"strategy": "full", "seed": seed, "acc": accuracy(model, Xt, yt),
               "n_labels": len(yp)}
    else:
        res = run_active_learning(Xp, yp, Xt, yt, strat, seed, noise=noise,
                                  init_per_class=cfg["init_per_class"],
                                  batch=cfg["batch"], budget=cfg["budget"], T=cfg["T"])
    res["seconds"] = time.time() - t0
    res["config"] = cfg
    with open(path, "w") as f:
        json.dump(res, f)
    print(f"DONE {path} in {res['seconds']:.0f}s", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="all", choices=["all", "clean", "noisy", "full"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, small budget")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.quick:
        OUT = os.path.join(HERE, "results", "quick")
        os.makedirs(OUT, exist_ok=True)
        cfg = dict(CFG, budget=400)
        for s in STRATS_CLEAN:
            run_job((0.0, s, 0), cfg)
        sys.exit()

    jobs = job_list(args.only)
    # Reference models first, then clean runs, then noisy; within each group
    # the slow BALD runs start first so the workers finish together.
    jobs.sort(key=lambda j: (j[0] != "full", j[0] != 0.0, j[1] != "bald"))
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(run_job, jobs):
            pass
