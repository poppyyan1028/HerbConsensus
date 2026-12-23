"""Small synthetic checks. No course files, training or downloads required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from herb.data import load_logits, write_submission
from herb.leaflets import extract, groups_for
from herb.pipeline import ensemble
from herb.ranking import MODES, Model, neighbor_mass
from herb.validation import align, metrics


class CoreTests(unittest.TestCase):
    def test_nested_ensemble(self):
        a, b, c = np.random.default_rng(23).normal(size=(3, 5, 9))

        def norm(x):
            return (x - x.mean(axis=1, keepdims=True)) / (
                x.std(axis=1, keepdims=True) + 1e-12
            )

        expected = 0.5 * norm(0.375 * norm(a) + 0.625 * norm(b)) + 0.5 * norm(
            (norm(c) + norm(a)) * 0.5
        )
        np.testing.assert_allclose(ensemble(a, b, c), expected)
        np.testing.assert_allclose(
            ensemble(a, b, c), ensemble(a + 8, b * 2, c - 1), atol=1e-10
        )

    def test_alignment(self):
        keys = np.array([[1, 0, 0], [1, 1, 0]], dtype="f")
        rows = np.array([[1, 1, 0], [1, 0, 1], [0, 0, 1]], dtype="f")
        idx, ok, exact = align(keys, rows, 11)
        self.assertEqual(idx[:2].tolist(), [1, 0])
        self.assertEqual(ok.tolist(), [True, True, False])
        self.assertEqual(exact.tolist(), [True, False, False])

    def test_jaccard_counts_repeated_rows(self):
        q = np.array([[1, 0]], dtype="f")
        rows = np.array([[1, 0], [1, 0], [1, 1], [0, 1]], dtype="f")
        self.assertAlmostEqual(neighbor_mass(q, rows, 4).item(), 2 + 1 / 16)

    def test_prediction_gates(self):
        q = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype="f")
        x = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="f")
        y = np.eye(3, 7, dtype="f")
        model = Model(q, np.arange(21).reshape(3, 7), np.tile(q, (3, 1)), q)
        scores = dict(model.scores(np.arange(3), x, y))
        self.assertEqual(set(scores), set(MODES))
        for v in scores.values():
            np.testing.assert_array_equal(v[2], model.s[2])
        np.testing.assert_array_equal(
            scores["literal"][0], scores["selective_multi"][0]
        )
        np.testing.assert_array_equal(
            scores["consensus"][1], scores["selective_multi"][1]
        )

    def test_literal_extraction(self):
        text = "成份：甲药、乙药，辅料丙药;适应症：头痛;用法用量"
        with patch(
            "herb.leaflets.vocabulary",
            side_effect=[["甲药", "乙药", "丙药"], ["头痛", "头晕"]],
        ):
            x, y = extract(
                [("", text), ("", text), ("", text.replace("头痛", "眩晕"))],
                symptom_aliases={},
            )
        self.assertEqual(x.tolist(), [[1, 0]])
        self.assertEqual(y.tolist(), [[1, 1, 0]])

    def test_groups_are_transitive(self):
        rows = np.array(
            [[1, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1]], dtype="f"
        )
        a, b, c, d = groups_for(rows)
        self.assertEqual(a, b)
        self.assertEqual(b, c)
        self.assertNotEqual(c, d)

    def test_metric_and_export(self):
        pred = np.array([[1, 2, 3, 4, 5]])
        self.assertAlmostEqual(
            metrics(np.array([[1, 1, 0, 0, 0, 0]]), pred).item(), 2 / 7
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            write_submission(path, [3], pred, 6)
            self.assertEqual(
                path.read_bytes(),
                'user_id,item_ids\r\n3,"[1,2,3,4,5]"\r\n'.encode("utf-8-sig"),
            )
            for invalid in [[[1, 1, 2, 3, 4]], [[0, 1, 2, 3, 6]]]:
                with self.assertRaises(ValueError):
                    write_submission(path, [3], np.array(invalid), 6)

    def test_misaligned_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            np.savez(path, uids=[1, 2], logits=np.zeros((2, 5)))
            with self.assertRaises(ValueError):
                load_logits(path, [2, 1], 5)
