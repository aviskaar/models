"""Metrics for the selection gates (doc 04): macro-F1, false alarms, ECE, Brier, latency.

All functions take P(scam) for each row and the true label as 1 = fraudulent,
0 = legitimate.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

GATES = {"macro_f1": 0.90, "macro_f1_per_language": 0.85, "fpr_legit": 0.03, "ece": 0.05, "p95_ms": 50.0}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of P(scam), equal-width bins."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def binary_report(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, int)
    pred = (p >= threshold).astype(int)
    legit, scam = y == 0, y == 1
    out = {
        "n": int(len(y)),
        "n_scam": int(scam.sum()),
        "n_legit": int(legit.sum()),
        "fpr_legit": float(pred[legit].mean()) if legit.any() else None,
        "recall_scam": float(pred[scam].mean()) if scam.any() else None,
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(p, y),
    }
    # Macro-F1 and ROC-AUC need both classes present; a one-class slice reports only its error rate.
    both = legit.any() and scam.any()
    out["macro_f1"] = float(f1_score(y, pred, average="macro")) if both else None
    # Threshold-free: how well the model ranks scams above legitimate messages.
    out["roc_auc"] = float(roc_auc_score(y, p)) if both else None
    out["accuracy"] = float((pred == y).mean())
    flagged = pred == 1
    out["precision_scam"] = float(y[flagged].mean()) if flagged.any() else None
    r, pr = out["recall_scam"], out["precision_scam"]
    out["f1_scam"] = float(2 * pr * r / (pr + r)) if r is not None and pr and (pr + r) > 0 else None
    return out


def sliced_report(p, y, slices: dict[str, np.ndarray], min_n: int = 30) -> dict:
    """Overall report plus one per slice; slices smaller than min_n are marked insufficient."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    out = {"overall": binary_report(p, y)}
    for name, mask in slices.items():
        mask = np.asarray(mask, bool)
        out[name] = binary_report(p[mask], y[mask]) if mask.sum() >= min_n else {"n": int(mask.sum()),
                                                                                   "insufficient_data": True}
    return out


def novelty_mask(train_texts: list[str], eval_texts: list[str], max_similarity: float = 0.8) -> np.ndarray:
    """True for eval rows with no near-copy in training (character 3-5-gram TF-IDF cosine < max_similarity).

    Scam data is full of templates; scores on rows that are near-copies of
    training rows measure memorisation, not detection.
    """
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    a = vec.fit_transform(train_texts)
    b = vec.transform(eval_texts)
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(a)
    dist, _ = nn.kneighbors(b)
    return (1.0 - dist[:, 0]) < max_similarity


def latency_ms(predict_one, texts: list[str], warmup: int = 10) -> dict:
    import time

    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for t in texts:
        start = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)), "n": len(times)}
