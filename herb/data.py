"""Course data, feature matrices and the submission format."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = DATA / "features"


def rows(name, header):
    path = DATA / "course" / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header.split():
            raise ValueError(f"{path}: expected columns {header}")
        yield from reader


def vocabulary(name):
    header = {"items": "item_id herb_name", "symptoms": "symptom_id symptom_name"}[name]
    items = []
    for index, word in rows(name, header):
        if int(index) != len(items) or not word.strip() or word in items:
            raise ValueError(f"Invalid or unordered vocabulary: {name}")
        items.append(word)
    return items


def as_matrix(mapping, ids, width):
    matrix = np.zeros((len(ids), width), np.float32)
    for i, uid in enumerate(ids):
        matrix[i, list(mapping[uid])] = 1
    return matrix


class Course:
    def __init__(self):
        self.herbs = vocabulary("items")
        self.symptoms = vocabulary("symptoms")
        self.features = {}
        self.labels = {}
        for uid, encoded in rows("user_features", "user_id symptom_ids"):
            u = int(uid)
            items = json.loads(encoded)
            if (
                u in self.features
                or not items
                or len(set(items)) != len(items)
                or any(type(i) != int or not 0 <= i < len(self.symptoms) for i in items)
            ):
                raise ValueError(f"Invalid symptoms for {uid}")
            self.features[u] = items
        test = set()
        for uid, encoded in rows("test", "user_id symptom_ids"):
            u = int(uid)
            if u in test or self.features.get(u) != json.loads(encoded):
                raise ValueError(f"Inconsistent test record {uid}")
            test.add(u)
        for uid, item in rows("train_interactions", "user_id item_id"):
            u, h = int(uid), int(item)
            target = self.labels.setdefault(u, set())
            if u in test or h in target or not 0 <= h < len(self.herbs):
                raise ValueError(f"Invalid interaction: {uid}, {item}")
            target.add(h)
        if self.features.keys() != self.labels.keys() | test:
            raise ValueError("Unmatched user IDs")
        self.train = np.array(sorted(self.labels))
        self.test = np.array(sorted(test))
        sizes = len(self.train), len(test), len(self.symptoms), len(self.herbs)
        if sizes != (27012, 6753, 390, 805):
            raise ValueError(f"Unexpected course data dimensions: {sizes}")

    def bag(self, ids):
        return as_matrix(self.features, ids, len(self.symptoms))

    def holdout(self):
        ids = self.train.copy()
        np.random.default_rng(2026).shuffle(ids)
        n = round(len(ids) * 0.1)
        return np.sort(ids[n:]), np.sort(ids[:n])

    def combinations(self):
        keys = [tuple(sorted(self.features[u])) for u in self.test]
        index = {key: i for i, key in enumerate(sorted(set(keys)))}
        return np.unique(
            [index[k] for k in keys],
            return_index=True,
            return_inverse=True,
            return_counts=True,
        )[1:]


def load_logits(path, ids, width):
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["uids"], ids):
            raise ValueError(f"{path}: user IDs are out of order")
        logits = f["logits"]
    if logits.shape != (len(ids), width) or not np.isfinite(logits).all():
        raise ValueError(f"{path}: invalid logits")
    return logits


def write_submission(path, ids, predicted, width):
    if (
        predicted.shape != (len(ids), 5)
        or not np.issubdtype(predicted.dtype, np.integer)
        or len(np.unique(ids)) != len(ids)
        or predicted.min() < 0
        or predicted.max() >= width
        or (np.diff(np.sort(predicted, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Expected five distinct valid item IDs for each unique user")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id", "item_ids"])
        for uid, items in zip(ids, predicted, strict=True):
            writer.writerow(
                [int(uid), json.dumps(items.tolist(), separators=(",", ":"))]
            )
    return hashlib.sha256(path.read_bytes()).hexdigest()
