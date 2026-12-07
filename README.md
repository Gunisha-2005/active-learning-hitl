# Label-Efficient Human-Assisted Machine Learning via Active Learning

DS 312 Final Project — Gunisha Malhotra, Embry-Riddle Aeronautical University

Pool-based active learning: the model picks which unlabeled examples a human
should label. This repository contains

| Path | What it is |
|---|---|
| `phase1/softmax_al.py` | Phase 1: softmax regression, gradient descent, 4 query strategies and the AL loop written **from scratch in NumPy**, on UCI Optical Digits |
| `al/` | Phase 2 package: data loader, CNN with MC dropout (`models.py`), acquisition functions incl. BALD and margin + k-center diversity (`strategies.py`), noisy/human oracles (`oracle.py`), AL loop (`loop.py`) |
| `run_phase2.py` | Runs all Phase 2 experiments on Fashion-MNIST (resumable) |
| `analyze.py` | Builds the report's tables (printed) and figures (`figures/`) |
| `interactive_label.py` | Demo in which **you** are the oracle and label the images the model is unsure about |
| `results/` | Raw JSON results of every run used in the report |

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
```

## Data

The datasets are not in the repository.

* **Optical Digits** (Phase 1) is loaded by scikit-learn; nothing to download.
* **Fashion-MNIST** (Phase 2): the four `.gz` files are hosted on my ERAU web
  space. The loader looks in `data/` first, then downloads from `AL_DATA_URL`,
  then from the official Fashion-MNIST GitHub repository:

```bash
export AL_DATA_URL="https://<ERAU-web-space>/ds312/fashion-mnist/"   # trailing slash
```

Files: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`,
`t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`.

## Running

```bash
# Phase 1 (about 2 minutes on a laptop CPU)
python phase1/softmax_al.py

# Phase 2: 3 reference models + 18 clean + 24 noisy-oracle runs
# (about 1 hour on 2 CPU cores; results/phase2/*.json are reused if present)
python run_phase2.py --workers 2
python run_phase2.py --only clean      # just the clean-oracle runs
python run_phase2.py --quick           # small smoke test

# Tables and figures
python analyze.py

# Be the oracle yourself
python interactive_label.py --rounds 3 --batch 10          # matplotlib window
python interactive_label.py --rounds 3 --batch 10 --ascii  # terminal only
```

To regenerate results from scratch, delete `results/phase2/` first.

## Settings used in the report

Pool 10,000 Fashion-MNIST training images (1,000 per class, fixed seed),
full 10,000-image test set; 200 seed labels (20 per class); batches of 200
up to 2,000 labels; CNN conv16-conv32-fc128 with dropout 0.25/0.5, Adam
lr 1e-3, weight decay 1e-4, 500–1,000 steps per round; BALD with T = 20;
seeds 0, 1, 2; oracle noise 0, 10% and 20%.

## Report

`report/report.pdf` is the final IEEE-format report; `report/report.tex`
rebuilds it (`pdflatex report && bibtex report && pdflatex report && pdflatex report`).
