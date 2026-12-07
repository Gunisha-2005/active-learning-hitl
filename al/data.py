"""Dataset loading.

The datasets are NOT included in the repository. Fashion-MNIST is read from
four gzipped IDX files in DATA_DIR. If they are missing they are downloaded
from DATA_URL (set this to your ERAU web-space folder) and, failing that,
from the official Fashion-MNIST GitHub repository.
"""
import gzip
import os
import urllib.request

import numpy as np

DATA_DIR = os.environ.get("AL_DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))

# Put the four .gz files in your ERAU web space and point this URL at that folder.
DATA_URL = os.environ.get("AL_DATA_URL", "https://YOUR-ERAU-WEB-SPACE/ds312/fashion-mnist/")
FALLBACK_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"

FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _download(fname):
    os.makedirs(DATA_DIR, exist_ok=True)
    dest = os.path.join(DATA_DIR, fname)
    for base in (DATA_URL, FALLBACK_URL):
        try:
            print(f"downloading {base}{fname}")
            urllib.request.urlretrieve(base + fname, dest)
            return dest
        except Exception as exc:  # try the next mirror
            print(f"  failed: {exc}")
    raise RuntimeError(f"could not download {fname}; place it in {DATA_DIR}")


def _read_idx(fname, is_image):
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        path = _download(fname)
    with gzip.open(path, "rb") as f:
        offset = 16 if is_image else 8
        arr = np.frombuffer(f.read(), dtype=np.uint8, offset=offset)
    return arr.reshape(-1, 28, 28) if is_image else arr.astype(np.int64)


def load_fashion_mnist(pool_size=20000, seed=0):
    """Return (X_pool, y_pool, X_test, y_test).

    Images are scaled to [0, 1] and shaped (N, 1, 28, 28). The pool is a
    stratified random subset of the 60,000 training images (fixed seed), which
    keeps acquisition scoring affordable on a CPU. The test set is the full
    official 10,000-image test split and is never queried.
    """
    xtr = _read_idx(FILES["train_x"], True)
    ytr = _read_idx(FILES["train_y"], False)
    xte = _read_idx(FILES["test_x"], True)
    yte = _read_idx(FILES["test_y"], False)

    rng = np.random.RandomState(seed)
    per_class = pool_size // 10
    idx = np.concatenate([rng.choice(np.where(ytr == c)[0], per_class, replace=False)
                          for c in range(10)])
    rng.shuffle(idx)

    def prep(x):
        return (x.astype(np.float32) / 255.0)[:, None, :, :]

    return prep(xtr[idx]), ytr[idx], prep(xte), yte
