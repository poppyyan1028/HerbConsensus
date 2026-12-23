"""Evaluate ranking changes on grouped external folds and one course holdout."""

import numpy as np
from sklearn.model_selection import GroupKFold

from .ranking import MODES

SEEDS = (20261214, 31415, 1729, 89, 103, 515)


def metrics(truth, predicted):
    return 2 * np.take_along_axis(truth, predicted, axis=1).sum(1) / (5 + truth.sum(1))


def align(keys, rows, seed):
    # The previous model is available for the published test symptom sets.
    # Retain the longest observed subset when a leaflet has more symptoms.
    size = keys.sum(1)
    matches = (rows @ keys.T == size) * size
    rng = np.random.default_rng(seed)
    chosen = (matches + rng.random(matches.shape) * 0.1).argmax(1)
    usable = matches.max(1) > 0
    exact = usable & (matches.max(1) == rows.sum(1))
    return chosen, usable, exact


def evaluate(y, pred, mask):
    base = metrics(y[mask], pred["literal"][mask])
    return {
        k: float((metrics(y[mask], v[mask]) - base).mean()) for k, v in pred.items()
    }


def validate(model, x, y, groups, counts, seed):
    idx, ok, exact = align(model.q, x, seed)
    folds = GroupKFold(5, shuffle=True, random_state=seed)
    preds = {k: np.zeros((len(y), 5), dtype=int) for k in MODES}
    gains = []
    for fit, val in folds.split(x, groups=groups):
        val = val[ok[val]]
        keys, inv = np.unique(idx[val], return_inverse=True)
        fold = model.predict(keys, x[fit], y[fit])
        for k, v in fold.items():
            preds[k][val] = v[inv]
        gains.append(evaluate(y, preds, val))
    result = {"folds": gains}
    for key, mask in [
        ("exact", exact),
        ("partial", ok & ~exact),
        ("all", ok),
        ("multiple", ok & (model.size[idx, 0] > 1)),
        ("single", ok & (model.size[idx, 0] == 1)),
        ("rare", ok & (counts[idx] < 50)),
    ]:
        result[key] = evaluate(y, preds, mask)
    return result
