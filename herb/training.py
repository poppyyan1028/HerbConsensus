"""Name encoding and deterministic CPU training of the three neural branches."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import FEATURES, ROOT, Course, as_matrix, vocabulary

FIRST_SEEDS = (2026, 7, 123)
EXTRA_SEEDS = (11, 42, 99, 777, 1234)


def encode(model, output=None):
    from transformers import AutoModel, AutoTokenizer

    target = Path(output) if output else FEATURES
    target.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    encoder = AutoModel.from_pretrained(model).eval()
    with torch.inference_mode():
        for kind, vocab, key in (
            ("herb", "items", "item_ids"),
            ("symptom", "symptoms", "symptom_ids"),
        ):
            names = vocabulary(vocab)
            chunks = []
            for offset in range(0, len(names), 64):
                batch = tokenizer(
                    names[offset : offset + 64],
                    padding=True,
                    truncation=True,
                    max_length=32,
                    return_tensors="pt",
                )
                cls = encoder(**batch).last_hidden_state[:, 0, :]
                chunks.append(nn.functional.normalize(cls, dim=-1).numpy())
            vectors = np.concatenate(chunks).astype("f")
            if vectors.shape != (len(names), 1024) or not np.isfinite(vectors).all():
                raise ValueError("Expected finite 1024-dimensional BGE embeddings")
            dest = target / f"bge_large_{kind}.npz"
            np.savez(
                dest, vectors=vectors, **{key: np.arange(len(names), dtype=np.int32)}
            )
            print(dest, vectors.shape)


def embeddings(kind, names, small_first):
    ids = "item_ids" if kind == "herb" else "symptom_ids"

    def read(filename, width):
        with np.load(FEATURES / filename, allow_pickle=False) as f:
            if not np.array_equal(f[ids], np.arange(len(names))):
                raise ValueError(f"{filename}: invalid ID order")
            if width == 512 and f[f"{kind}_names"].tolist() != names:
                raise ValueError(f"{filename}: vocabulary mismatch")
            values = f["vectors"].astype("f")
        if values.shape != (len(names), width) or not np.isfinite(values).all():
            raise ValueError(f"{filename}: invalid embeddings")
        return values

    small = read(f"{kind}_bge.npz", 512)
    large = read(f"bge_large_{kind}.npz", 1024)
    # exp32 used a different concatenation order from exp39, exp46 and exp48.
    pair = (small, large) if small_first else (large, small)
    return torch.from_numpy(np.concatenate(pair, axis=1))


def padded(features, ids):
    x = np.zeros((len(ids), max(len(features[u]) for u in ids)), dtype=np.int64)
    for i, u in enumerate(ids):
        values = features[u]
        x[i, : len(values)] = np.asarray(values) + 1
    return torch.from_numpy(x)


class Twin(nn.Module):
    def __init__(self, sv, hv):
        super().__init__()
        self.register_buffer("sv", nn.functional.pad(sv, (0, 0, 1, 0)))
        self.register_buffer("hv", hv)

        def tower():
            return nn.Sequential(
                nn.Linear(sv.size(1), 256), nn.ReLU(), nn.Linear(256, 32)
            )

        self.sym = tower()
        self.herb = tower()

    def forward(self, x):
        mask = x.ne(0).unsqueeze(-1)
        pooled = (self.sv[x] * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.sym(pooled) @ self.herb(self.hv).T


def fit(sv, hv, x, targets, query, seeds, epochs, tag):
    total = None
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        rng = np.random.default_rng(seed)
        model = Twin(sv, hv)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(x))
            for start in range(0, len(x), 256):
                idx = torch.as_tensor(order[start : start + 256])
                loss = loss_fn(model(x[idx]), targets[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch == 1 or epoch % 100 == 0:
                print(
                    f"{tag} seed={seed} epoch={epoch}/{epochs} loss={loss.item():.6f}",
                    flush=True,
                )
        model.eval()
        with torch.inference_mode():
            scores = model(query).numpy()
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite logits: {tag}, seed {seed}")
        total = scores if total is None else total + scores
    return total / len(seeds)


def train(smoke, branch):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = Course()
    dest = ROOT / "runs" / ("smoke" if smoke else "full")
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("champ3", "extra5", "student", "holdout"):
        if branch not in ("all", name):
            continue
        train_ids, test_ids = (
            data.holdout() if name == "holdout" else (data.train, data.test)
        )
        sv = embeddings("symptom", data.symptoms, name == "champ3")
        hv = embeddings("herb", data.herbs, name == "champ3")
        query = padded(data.features, test_ids)
        x = padded(data.features, train_ids)
        y = torch.from_numpy(as_matrix(data.labels, train_ids, len(data.herbs)))
        epochs = 1 if smoke else (500 if name in ("champ3", "extra5") else 300)
        seeds = EXTRA_SEEDS if name == "extra5" else FIRST_SEEDS
        if name == "holdout":
            seeds = (2026,)
        if name == "student":
            teacher = fit(sv, hv, x, y, query, (2026,), epochs, "teacher")
            top = np.argsort(-teacher, axis=1, kind="stable")[:, :3]
            pseudo = torch.zeros_like(torch.from_numpy(teacher))
            pseudo.scatter_(1, torch.as_tensor(top.copy()), 1.0)
            y = torch.cat([y, pseudo])
            x = padded(data.features, np.concatenate([train_ids, test_ids]))
        logits = fit(sv, hv, x, y, query, seeds, epochs, name)
        np.savez(dest / f"{name}.npz", uids=test_ids, logits=logits)
        print(f"Saved {name} in {dest}", flush=True)
