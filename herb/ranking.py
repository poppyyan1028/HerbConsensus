"""Literal leaflet pooling, with separate gates for singleton and multi-symptom queries."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

MODES = ("literal", "selective_multi", "consensus")


def zscore(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-8
    )


def domain_ratio(train, test):
    # Smoothed prevalence relative to the official training split.
    scale = len(test) / len(train)
    p = train.sum(0) * scale
    q = test.sum(0)
    return (q + 4) / (p + 4)


def external_stats(bag, truth):
    # A marginal table for each symptom, weighted by the competition metric.
    support = bag.sum(0)
    utility = truth * (11 / (5 + truth.sum(1, keepdims=True)))
    avg = (bag.T @ utility + 6 * utility.mean(0)) / (support[:, None] + 6)
    return support, avg, bag, utility


def domain_posterior(train, modern, query):
    """Fit a domain classifier with matched length histograms and 1:3 prior odds."""
    tlen = train.sum(1).clip(max=5).astype(int)
    elen = modern.sum(1).clip(max=5).astype(int)
    covariates = np.vstack((train, modern))
    label = np.r_[np.zeros(len(train)), np.ones(len(modern))]
    lengths = np.r_[tlen, elen]
    weights = np.ones(len(label))
    # Equal class weights within each length band, limiting the influence of long leaflets.
    for i in np.unique(lengths):
        historic = (lengths == i) & (label == 0)
        new = (lengths == i) & (label == 1)
        n = min(historic.sum(), new.sum())
        weights[historic] = n / max(historic.sum(), 1)
        weights[new] = n / max(new.sum(), 1)
    model = LogisticRegression(C=0.25, max_iter=400, tol=1e-6)
    model.fit(csr_matrix(covariates), label, sample_weight=weights)
    return expit(model.decision_function(query)[:, None] - np.log(3)).astype(np.float32)


def neighbor_mass(query, rows, power):
    keys, n = np.unique(rows, axis=0, return_counts=True)
    shared = query @ keys.T
    overlap = shared / np.maximum(1, query.sum(1, keepdims=True) + keys.sum(1) - shared)
    return (overlap**power) @ n.astype("f")[:, None]


class Model:
    def __init__(self, query, scores, train, test):
        self.q = query
        self.s = expit((zscore(scores) - 2.15) * 3.5 - 1.55)
        self.train = train
        self.size = query.sum(1, keepdims=True)
        ratio = domain_ratio(train, test)
        drift = np.exp((query @ np.log(ratio))[:, None] / self.size)
        self.signal = np.sqrt(np.max(query * ratio, axis=1, keepdims=True) * drift)
        self.hist = neighbor_mass(query, train, 4)
        self.held = neighbor_mass(query, test, 4)
        self.scale = len(test) / len(train)

    def scores(self, ids, x, y):
        q = self.q[ids]
        signal = self.signal[ids]
        s = self.s[ids]
        size = self.size[ids]
        support, table, _, utility = external_stats(x, y)
        weights = q * (support / (support + 25))
        count = weights.sum(1, keepdims=True)
        prior = weights @ table / np.maximum(count, 1e-8)
        rel = np.sqrt(count / size)
        f = np.clip(1 - (1.35 / signal) ** 1.65, 0, 0.92) * rel
        wider = np.clip(1 - (1.05 / signal) ** 1.65, 0, 0.92) * rel
        post = domain_posterior(self.train, x, q)
        hybrid = np.maximum(f, np.sqrt(wider * post * rel))
        shared = q @ x.T
        overlap = shared / np.maximum(1, x.sum(1) + size - shared)
        k = overlap**2 * shared**2
        ext = (overlap**4).sum(1, keepdims=True)
        hist = self.hist[ids] * (3 * len(x) / len(self.train))
        prob = (ext + 12 * post) / (hist + ext + 12)
        g = np.maximum(hybrid, prob * rel)

        def pool(kernel, backoff, alpha):
            return (kernel @ utility + alpha * backoff) / (
                kernel.sum(1, keepdims=True) + alpha
            )

        local = pool(k, prior, 8)

        def blend(gate, model):
            return s + gate * (model - s)

        yield "literal", blend(g, local)

        # Relative mass of similar inputs in independent leaflets and course data.
        # Shrink to domain classifier where the two clouds have little support.
        ratio = (ext + 3 * post) / (0.72 * hist + ext + 3)

        # Combine the frequency shift of entire symptom sets with the estimated
        # conditional source probability. Use the same rule for every input.
        lift = (self.held[ids] + 4 * signal) / (self.hist[ids] * self.scale + 4)
        rise = np.clip(1 - 0.78 / lift, 0, 0.97)
        local_support = ext / (ext + 3)

        # A rise in frequency alone can be misleading on frequent historical inputs.
        # Require a second source of evidence: relative leaflet support.
        agreement = np.sqrt(np.clip(ratio * rise, 0, 1))
        confidence = agreement * np.sqrt(local_support)
        guard = g + (1 - g) * confidence

        # Preserve the old model when the course sample density dominates.
        selective = g + (1 - g) * confidence * np.minimum(1, ratio * 2)

        multi = pool(k, prior, 3)
        yield (
            "selective_multi",
            blend(np.where(size > 1, selective, g), np.where(size > 1, multi, local)),
        )
        # Requiring both measured inputs to favor transfer prevents frequent
        # historical symptoms from moving solely due to the size of one source.
        eligible_single = (ratio > 0.5) & (lift > 1.35)
        singleton_gate = np.where(eligible_single, guard, g)
        yield (
            "consensus",
            blend(
                np.where(size > 1, selective, singleton_gate),
                np.where(size > 1, multi, local),
            ),
        )

    def predict(self, ids, x, y):
        out = {}
        for name, value in self.scores(ids, x, y):
            top = np.argpartition(-value, 4, axis=1)[:, :5]
            chosen = np.take_along_axis(value, top, axis=1)
            out[name] = np.take_along_axis(top, np.argsort(-chosen, axis=1), axis=1)
        return out
