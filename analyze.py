"""Turn results/phase2/*.json into the tables and figures used in the report.

    python analyze.py        # prints tables, writes figures/*.pdf and results/summary.json
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "phase2")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

TARGET_FRAC = 0.95
NAMES = {"random": "Random", "least_conf": "Least conf.", "margin": "Margin",
         "entropy": "Entropy", "bald": "BALD", "margin_div": "Margin+div."}
# Validated categorical palette in fixed order; the passive baseline is neutral gray.
COLORS = {"random": "#7a7a7a", "least_conf": "#257de0", "margin": "#f47230",
          "entropy": "#00b894", "bald": "#f2a600", "margin_div": "#ee7fac"}
MARKERS = {"random": "o", "least_conf": "s", "margin": "^", "entropy": "v",
           "bald": "D", "margin_div": "P"}
FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.5})


def load():
    runs = {}
    for p in glob.glob(os.path.join(RES, "*.json")):
        r = json.load(open(p))
        key = "full" if r["strategy"] == "full" else (r["noise"], r["strategy"])
        runs.setdefault(key, []).append(r)
    for v in runs.values():
        v.sort(key=lambda r: r["seed"])
    return runs


def first_hit(n, a, t):
    for x, y in zip(n, a):
        if y >= t:
            return x
    return None


def aulc(n, a):
    return float(np.trapezoid(a, n) / (n[-1] - n[0]))


def main():
    runs = load()
    full = np.array([r["acc"] for r in runs["full"]])
    full_acc = float(full.mean())
    target = TARGET_FRAC * full_acc
    n_pool = runs["full"][0]["n_labels"]
    print(f"full-data accuracy ({n_pool} labels) = {full_acc:.4f} ± {full.std():.4f}; target = {target:.4f}")
    summary = {"full_acc": full_acc, "full_sd": float(full.std()), "target": target, "clean": {},
               "noise": {}, "queries": {}}

    # ---------- Table: clean oracle ----------
    strats = [s for s in NAMES if (0.0, s) in runs]
    print("\nCLEAN ORACLE")
    print(f"{'strategy':12s} {'mean-curve':>10s} {'per-run':>14s} {'acc@1000':>14s} {'acc@2000':>14s} {'AULC':>12s} {'min/run':>8s}")
    base_aulc = None
    for s in strats:
        rs = runs[(0.0, s)]
        n = rs[0]["n_labels"]
        A = np.array([r["acc"] for r in rs])
        mc = A.mean(0)
        hits = [first_hit(n, a, target) for a in A]
        au = np.array([aulc(n, a) for a in A])
        i1000 = n.index(1000)
        d = {"n": n, "mean": mc.tolist(), "sd": A.std(0).tolist(), "mean_curve_hit": first_hit(n, mc, target),
             "per_run_hits": hits, "acc1000": [float(A[:, i1000].mean()), float(A[:, i1000].std())],
             "acc2000": [float(A[:, -1].mean()), float(A[:, -1].std())],
             "aulc": [float(au.mean()), float(au.std())], "aulc_runs": au.tolist(),
             "minutes": float(np.mean([r["seconds"] for r in rs]) / 60), "seeds": len(rs)}
        summary["clean"][s] = d
        hs = [h for h in hits if h is not None]
        hit_str = (f"{np.mean(hs):.0f}±{np.std(hs):.0f}" if len(hs) == len(hits)
                   else f"{len(hs)}/{len(hits)} reach")
        print(f"{s:12s} {str(d['mean_curve_hit']):>10s} {hit_str:>14s} "
              f"{d['acc1000'][0]:.3f}±{d['acc1000'][1]:.3f} {d['acc2000'][0]:.3f}±{d['acc2000'][1]:.3f} "
              f"{d['aulc'][0]:.4f}±{d['aulc'][1]:.4f} {d['minutes']:8.1f}")
    base = np.array(summary["clean"]["random"]["aulc_runs"])
    print("\npaired AULC gain over random (per seed):")
    for s in strats:
        diff = np.array(summary["clean"][s]["aulc_runs"]) - base
        summary["clean"][s]["aulc_gain"] = diff.tolist()
        print(f"  {s:12s} {np.round(diff, 4)}  wins {int((diff > 0).sum())}/{len(diff)}")

    # labels needed by random to match each strategy's accuracy at 1000 labels
    rn = summary["clean"]["random"]
    for s in strats:
        a1000 = summary["clean"][s]["acc1000"][0]
        summary["clean"][s]["random_labels_to_match_1000"] = first_hit(rn["n"], rn["mean"], a1000)

    # ---------- Fig 1: learning curves ----------
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for s in strats:
        d = summary["clean"][s]
        n, m, sd = np.array(d["n"]), np.array(d["mean"]), np.array(d["sd"])
        ax.plot(n, m, color=COLORS[s], marker=MARKERS[s], ms=3.5, label=NAMES[s],
                lw=1.2 if s not in ("random", "margin", "margin_div") else 1.8)
        if s in ("random", "margin_div"):
            ax.fill_between(n, m - sd, m + sd, color=COLORS[s], alpha=0.15, lw=0)
    ax.axhline(full_acc, color="#333333", ls="--", lw=0.8)
    ax.text(200, full_acc + 0.002, f"all {n_pool:,} labels", ha="left", va="bottom", fontsize=7)
    ax.axhline(target, color="#333333", ls=":", lw=0.8)
    ax.text(200, target + 0.002, "95% target", ha="left", va="bottom", fontsize=7)
    ax.set_xlabel("Number of human-labeled examples")
    ax.set_ylabel("Test accuracy")
    ax.legend(ncol=2, fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_learning_curves.pdf"))
    fig.savefig(os.path.join(FIG, "fig1_learning_curves.png"), dpi=200)

    # ---------- Query analysis (clean) ----------
    print("\nQUERY STATISTICS (clean)")
    for s in strats:
        rs = runs[(0.0, s)]
        counts = np.mean([np.bincount(np.concatenate(r["query_classes"]), minlength=10) for r in rs], 0)
        conf = float(np.mean([np.mean(r["query_conf"]) for r in rs]))
        # within-batch class entropy (bits): low = redundant batches
        ent = []
        for r in rs:
            for q in r["query_classes"]:
                p = np.bincount(q, minlength=10) / len(q)
                ent.append(-(p[p > 0] * np.log2(p[p > 0])).sum())
        first = [-(lambda p: (p[p > 0] * np.log2(p[p > 0])).sum())(np.bincount(r["query_classes"][0], minlength=10) / len(r["query_classes"][0])) for r in rs]
        cv = float(counts.std() / counts.mean())
        q = {"counts": counts.tolist(), "conf": conf, "cv": cv, "batch_entropy": float(np.mean(ent)),
             "first_batch_entropy": float(np.mean(first)),
             "most": FASHION[int(counts.argmax())], "least": FASHION[int(counts.argmin())]}
        summary["queries"][s] = q
        print(f"{s:12s} conf={conf:.3f} CV={cv:.2f} batchH={q['batch_entropy']:.2f} firstH={q['first_batch_entropy']:.2f} "
              f"most={q['most']} ({counts.max():.0f}) least={q['least']} ({counts.min():.0f})")

    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    show = [s for s in ("random", "margin", "bald", "margin_div") if s in strats]
    w = 0.8 / len(show)
    x = np.arange(10)
    for i, s in enumerate(show):
        ax.bar(x + (i - (len(show) - 1) / 2) * w, summary["queries"][s]["counts"], w * 0.9,
               color=COLORS[s], label=NAMES[s], edgecolor="white", linewidth=0.3)
    ax.axhline(180, color="#333333", ls=":", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(FASHION, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Queried labels (of 1,800)")
    ax.legend(ncol=4, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_query_classes.pdf"))
    fig.savefig(os.path.join(FIG, "fig2_query_classes.png"), dpi=200)

    # ---------- Noisy oracle ----------
    print("\nNOISY ORACLE")
    noise_levels = sorted({k[0] for k in runs if k != "full"})
    nstr = [s for s in ("random", "margin", "bald", "margin_div") if all((nz, s) in runs for nz in noise_levels)]
    for s in nstr:
        summary["noise"][s] = {}
        for nz in noise_levels:
            rs = runs[(nz, s)]
            n = rs[0]["n_labels"]
            A = np.array([r["acc"] for r in rs])
            au = np.array([aulc(n, a) for a in A])
            wrong = np.mean([r["label_noise_rate"] for r in rs])
            summary["noise"][s][str(nz)] = {"acc2000": [float(A[:, -1].mean()), float(A[:, -1].std())],
                                           "aulc": [float(au.mean()), float(au.std())],
                                           "aulc_runs": au.tolist(), "label_noise": float(wrong),
                                           "mean": A.mean(0).tolist(), "n": n,
                                           "hit": first_hit(n, A.mean(0), target)}
            print(f"{s:12s} noise={nz:.1f} acc2000={A[:, -1].mean():.3f}±{A[:, -1].std():.3f} "
                  f"AULC={au.mean():.4f} hit={first_hit(n, A.mean(0), target)} realized noise={wrong:.3f}")
    for nz in noise_levels:
        b = np.array(summary["noise"]["random"][str(nz)]["aulc_runs"])
        for s in nstr:
            diff = np.array(summary["noise"][s][str(nz)]["aulc_runs"]) - b
            summary["noise"][s][str(nz)]["gain"] = diff.tolist()
            print(f"  noise {nz}: {s:12s} AULC gain vs random {np.round(diff, 4)}")

    if len(noise_levels) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1), sharey=False)
        for s in nstr:
            xs = [100 * nz for nz in noise_levels]
            axes[0].plot(xs, [summary["noise"][s][str(nz)]["acc2000"][0] for nz in noise_levels],
                         color=COLORS[s], marker=MARKERS[s], ms=4, label=NAMES[s])
            axes[1].plot(xs, [100 * (summary["noise"][s][str(nz)]["aulc"][0] - summary["noise"]["random"][str(nz)]["aulc"][0])
                              for nz in noise_levels], color=COLORS[s], marker=MARKERS[s], ms=4)
        axes[0].set_ylabel("Accuracy at 2,000 labels")
        axes[1].set_ylabel("AULC gain over random (pts)")
        axes[1].axhline(0, color="#333333", lw=0.8)
        for a in axes:
            a.set_xlabel("Oracle label noise (%)")
            a.set_xticks([100 * nz for nz in noise_levels])
        fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, fontsize=6.5, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(os.path.join(FIG, "fig3_noise.pdf"))
        fig.savefig(os.path.join(FIG, "fig3_noise.png"), dpi=200)

    json.dump(summary, open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
