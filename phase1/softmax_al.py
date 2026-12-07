"""Phase 1: active learning with a from-scratch NumPy softmax classifier on
UCI Optical Digits (scikit-learn's 1,797-image copy).

Everything that learns or selects (softmax regression, gradient descent,
the four query strategies, the oracle and the loop) is written in NumPy.
scikit-learn is used only to load the data and make the stratified split.

    python phase1/softmax_al.py            # 10 paired runs, writes results/phase1.json
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "phase1.json")
EPS = 1e-12


class SoftmaxRegression:
    def __init__(self, n_classes=10, lr=0.5, lam=1e-3, steps=3000):
        self.k, self.lr, self.lam, self.steps = n_classes, lr, lam, steps

    @staticmethod
    def _softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def fit(self, X, y):
        n, d = X.shape
        self.W = np.zeros((d, self.k))
        self.b = np.zeros(self.k)
        Y = np.eye(self.k)[y]
        for _ in range(self.steps):
            P = self._softmax(X @ self.W + self.b)            # Eq. (5)
            G = P - Y
            self.W -= self.lr * (X.T @ G / n + self.lam * self.W)   # Eq. (6)
            self.b -= self.lr * G.mean(0)
        return self

    def predict_proba(self, X):
        return self._softmax(X @ self.W + self.b)


def scores(strategy, P, rng):
    if strategy == "random":
        return rng.rand(len(P))
    if strategy == "least_conf":
        return 1 - P.max(1)
    if strategy == "margin":
        s = np.sort(P, 1)
        return -(s[:, -1] - s[:, -2])
    if strategy == "entropy":
        return -(P * np.log(P + EPS)).sum(1)
    raise ValueError(strategy)


def run(strategy, seed, Xp, yp, Xt, yt, init_per_class=2, batch=10, budget=300):
    rng = np.random.RandomState(seed)
    lab = np.concatenate([rng.choice(np.where(yp == c)[0], init_per_class, replace=False)
                          for c in range(10)])
    unl = np.setdiff1d(np.arange(len(yp)), lab)
    n_lab, accs, queried = [], [], []
    while True:
        m = SoftmaxRegression().fit(Xp[lab], yp[lab])
        n_lab.append(len(lab))
        accs.append(float((m.predict_proba(Xt).argmax(1) == yt).mean()))
        if len(lab) >= budget:
            break
        s = scores(strategy, m.predict_proba(Xp[unl]), rng)
        new = unl[np.argsort(-s)[:batch]]
        queried += yp[new].tolist()            # simulated oracle: true label
        lab = np.concatenate([lab, new])
        unl = np.setdiff1d(unl, new)
    return n_lab, accs, queried


def labels_to_target(n, a, target):
    hit = [x for x, y in zip(n, a) if y >= target]
    return hit[0] if hit else None


def main():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xp, Xt, yp, yt = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    full = float((SoftmaxRegression().fit(Xp, yp).predict_proba(Xt).argmax(1) == yt).mean())
    target = 0.95 * full
    print(f"pool={len(yp)} test={len(yt)} full-data acc={full:.5f} target={target:.4f}")

    res = {"full_acc": full, "target": target, "runs": {}}
    for s in ["random", "least_conf", "margin", "entropy"]:
        runs = [run(s, k, Xp, yp, Xt, yt) for k in range(10)]
        n = runs[0][0]
        A = np.array([r[1] for r in runs])
        per_run = [labels_to_target(n, a, target) for a in A]
        mean_curve = A.mean(0)
        aulc = float(np.trapezoid(mean_curve, n) / (n[-1] - n[0]))
        res["runs"][s] = {"n": n, "acc": A.tolist(), "per_run_target": per_run,
                          "queried": [r[2] for r in runs]}
        print(f"{s:10s} mean-curve target={labels_to_target(n, mean_curve, target)} "
              f"per-run={np.mean(per_run):.0f}±{np.std(per_run):.0f} "
              f"acc@100={A[:, n.index(100)].mean():.3f} AULC={aulc:.3f}")
    m, r = res["runs"]["margin"]["per_run_target"], res["runs"]["random"]["per_run_target"]
    print("Wilcoxon margin vs random p =", wilcoxon(m, r).pvalue)
    with open(OUT, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
