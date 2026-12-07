"""Acquisition functions. Each returns indices (into the unlabeled pool U) of
the b examples to send to the oracle, plus the per-example scores."""
import numpy as np

from .models import predict_proba, mc_dropout_proba, embed

EPS = 1e-12


def entropy(p, axis=-1):
    return -(p * np.log(p + EPS)).sum(axis)


def score_least_confidence(p):
    return 1.0 - p.max(1)                               # Eq. (1)


def score_margin(p):
    s = np.sort(p, 1)
    return -(s[:, -1] - s[:, -2])                       # Eq. (2)


def score_entropy(p):
    return entropy(p, 1)                                # Eq. (3)


def score_bald(pt):
    """pt: (T, N, K) MC-dropout probabilities. Eq. (4)."""
    return entropy(pt.mean(0), 1) - entropy(pt, 2).mean(0)


def top_b(scores, b):
    return np.argsort(-scores)[:b]


def kcenter_greedy(cand_emb, labeled_emb, b):
    """Greedy k-center (core-set) selection of b rows of cand_emb, using the
    labeled set as the initial centers (Sener & Savarese, 2018)."""
    def sqd(A, B):
        return (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T

    mind = sqd(cand_emb, labeled_emb).min(1)
    chosen = []
    for _ in range(b):
        j = int(np.argmax(mind))
        chosen.append(j)
        mind = np.minimum(mind, sqd(cand_emb, cand_emb[j:j + 1])[:, 0])
        mind[chosen] = -np.inf
    return np.array(chosen)


def select(strategy, model, X_unl, b, rng, X_lab=None, T=20, cand_factor=10, seed=0):
    """Return (chosen indices into X_unl, scores or None)."""
    if strategy == "random":
        return rng.choice(len(X_unl), b, replace=False), None
    if strategy == "bald":
        s = score_bald(mc_dropout_proba(model, X_unl, T=T, seed=seed))
        return top_b(s, b), s

    p = predict_proba(model, X_unl)
    if strategy == "least_conf":
        s = score_least_confidence(p)
    elif strategy in ("margin", "margin_div"):
        s = score_margin(p)
    elif strategy == "entropy":
        s = score_entropy(p)
    else:
        raise ValueError(strategy)

    if strategy != "margin_div":
        return top_b(s, b), s

    # Diversity-aware margin: shortlist the cand_factor*b most uncertain
    # examples, then pick a spread-out batch from them in embedding space.
    cand = top_b(s, cand_factor * b)
    chosen = kcenter_greedy(embed(model, X_unl[cand]), embed(model, X_lab), b)
    return cand[chosen], s
