"""Interactive demo: YOU are the oracle.

The model shows you the Fashion-MNIST images it is least sure about (margin
sampling) and you type their labels. After each round it retrains and reports
test accuracy, and at the end it tells you how often your labels agreed with
the dataset's labels.

    python interactive_label.py --rounds 3 --batch 10

Images are drawn in a matplotlib window if one is available, otherwise as
ASCII art in the terminal.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from al.data import load_fashion_mnist, CLASS_NAMES      # noqa: E402
from al.loop import initial_seed_set                     # noqa: E402
from al.models import train_model, accuracy              # noqa: E402
from al.oracle import HumanOracle                        # noqa: E402
from al.strategies import select                         # noqa: E402

SHADES = " .:-=+*#%@"


def show_ascii(img):
    for row in img[0][::2]:
        print("".join(SHADES[min(9, int(v * 10))] * 2 for v in row))


def make_show(use_plot):
    if not use_plot:
        return show_ascii
    import matplotlib.pyplot as plt
    plt.ion()

    def show(img):
        plt.clf()
        plt.imshow(img[0], cmap="gray_r")
        plt.axis("off")
        plt.title("Which class is this?")
        plt.pause(0.05)
    return show


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--ascii", action="store_true", help="draw images in the terminal")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    Xp, yp, Xt, yt = load_fashion_mnist(pool_size=5000)
    Xt, yt = Xt[:2000], yt[:2000]
    print("Classes:", ", ".join(f"{i}={n}" for i, n in enumerate(CLASS_NAMES)))

    lab = initial_seed_set(yp, 5, seed=0)        # 50 seed labels from the dataset
    lab_y = yp[lab].copy()
    oracle = HumanOracle(CLASS_NAMES, make_show(not args.ascii))
    rng = np.random.RandomState(0)
    human_idx, human_y = [], []

    for r in range(args.rounds + 1):
        model = train_model(Xp[lab], lab_y, seed=r, steps=400)
        print(f"\nround {r}: {len(lab)} labels, test accuracy {accuracy(model, Xt, yt):.3f}")
        if r == args.rounds:
            break
        unl = np.setdiff1d(np.arange(len(yp)), lab)
        pick, _ = select("margin", model, Xp[unl], args.batch, rng)
        new = unl[pick]
        ys = oracle.label(Xp[new])
        human_idx += new.tolist()
        human_y += ys.tolist()
        lab = np.concatenate([lab, new])
        lab_y = np.concatenate([lab_y, ys])

    agree = np.mean(np.array(human_y) == yp[human_idx])
    print(f"\nYour labels matched the dataset on {agree:.0%} of {len(human_y)} hard examples.")


if __name__ == "__main__":
    main()
