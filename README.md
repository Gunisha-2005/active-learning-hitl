# Label-Efficient Human-Assisted Machine Learning via Active Learning

**DS 312 Final Project** · Gunisha Malhotra · Embry-Riddle Aeronautical University

Labeling data by hand is slow and expensive. In **active learning**, the model
chooses which unlabeled examples a human should label next: the ones it is most
unsure about. This project compares several ways of making that choice and
measures how many human labels each one saves.

- **Phase 1:** UCI Optical Digits with a softmax classifier written from scratch in NumPy
- **Phase 2:** Fashion-MNIST with a convolutional neural network (PyTorch), including a simulated human who makes mistakes 10% or 20% of the time

**Main result:** margin sampling reached higher accuracy with 1,000 labels than random labeling did with 2,000, and kept its advantage when the human's labels were noisy.

The full report is in [`report/report.pdf`](report/report.pdf).

---

## Repository contents

| Path | What it is |
|---|---|
| `phase1/softmax_al.py` | Phase 1: softmax regression, gradient descent, 4 query strategies and the active learning loop, written from scratch in NumPy |
| `al/data.py` | Loads Fashion-MNIST (downloads it automatically if missing) |
| `al/models.py` | Small CNN with dropout, training, and Monte Carlo dropout predictions |
| `al/strategies.py` | Query strategies: random, least confidence, margin, entropy, BALD, and margin + k-center diversity |
| `al/oracle.py` | Simulated human labeler (with optional label noise) and a real-human labeler |
| `al/loop.py` | The active learning loop |
| `run_phase2.py` | Runs all Phase 2 experiments |
| `analyze.py` | Produces the report's tables and figures |
| `interactive_label.py` | Demo where **you** label the images the model is unsure about |
| `results/` | Raw results of every run used in the report |
| `figures/` | Figures used in the report |
| `report/` | Final report (PDF) and its LaTeX source |

---

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Gunisha-2005/active-learning-hitl.git
cd active-learning-hitl
pip install -r requirements.txt
```

## Data

The datasets are **not** stored in this repository.

- **Optical Digits (Phase 1)** is built into scikit-learn. Nothing to download.
- **Fashion-MNIST (Phase 2)** is downloaded automatically the first time you run
  the code, from the official Fashion-MNIST repository, and saved in `data/`.
  To use a different copy, either put the four `.gz` files in `data/` or set
  `AL_DATA_URL` to a folder that contains them:

  ```bash
  export AL_DATA_URL="https://your-host/fashion-mnist/"   # keep the trailing slash
  ```

  Files: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`,
  `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`.

## How to run

```bash
# Phase 1 (about 2 minutes on a laptop)
python phase1/softmax_al.py

# Phase 2: all experiments (about 1 hour on 2 CPU cores)
python run_phase2.py --workers 2

# Phase 2: quick smoke test (a few minutes)
python run_phase2.py --quick

# Rebuild the tables and figures from the results
python analyze.py

# Try being the human labeler yourself
python interactive_label.py --rounds 3 --batch 10           # picture window
python interactive_label.py --rounds 3 --batch 10 --ascii   # terminal only
```

`run_phase2.py` skips any run whose result file already exists in
`results/phase2/`. To rerun everything from scratch, delete that folder first.

## Experiment settings (Phase 2)

| Setting | Value |
|---|---|
| Unlabeled pool | 10,000 Fashion-MNIST training images (1,000 per class) |
| Test set | Official 10,000-image test set (never queried) |
| Starting labels | 200 (20 per class) |
| Batch size / budget | 200 labels per round, up to 2,000 |
| Network | conv16 → conv32 → dense128, dropout 0.25 / 0.5 |
| Training | Adam, learning rate 0.001, weight decay 0.0001, 500–1,000 steps per round |
| BALD | 20 Monte Carlo dropout samples |
| Seeds | 0, 1, 2 |
| Label noise | 0%, 10%, 20% |

## Rebuilding the report

```bash
cd report
pdflatex report && bibtex report && pdflatex report && pdflatex report
```
