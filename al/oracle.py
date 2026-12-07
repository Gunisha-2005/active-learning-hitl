"""Simulated human oracles."""
import numpy as np


class NoisyOracle:
    """Returns the true label, except that with probability `noise` it returns
    a different class chosen uniformly at random (a careless annotator).
    noise = 0 gives the perfect oracle used in Phase 1."""

    def __init__(self, y_true, noise=0.0, n_classes=10, seed=0):
        self.y_true = y_true
        self.noise = noise
        self.k = n_classes
        self.rng = np.random.RandomState(10_000 + seed)
        self.n_queries = 0
        self.n_wrong = 0

    def label(self, idx):
        y = self.y_true[idx].copy()
        flip = self.rng.rand(len(idx)) < self.noise
        shift = self.rng.randint(1, self.k, size=len(idx))
        y[flip] = (y[flip] + shift[flip]) % self.k
        self.n_queries += len(idx)
        self.n_wrong += int(flip.sum())
        return y


class HumanOracle:
    """Asks a person at the terminal for each label (used by interactive_label.py)."""

    def __init__(self, class_names, show_fn):
        self.class_names = class_names
        self.show = show_fn

    def label(self, images):
        out = []
        for img in images:
            self.show(img)
            while True:
                ans = input("label (0-9): ").strip()
                if ans.isdigit() and 0 <= int(ans) < len(self.class_names):
                    out.append(int(ans))
                    break
        return np.array(out)
