import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analyze import blocks, curves, estimates, rates
from calibrate import calibrate, threshold
from experiment import baseline_fit, baseline_score, dataset, np, pl
from sklearn.metrics import average_precision_score, roc_auc_score


class WarningTests(unittest.TestCase):
    def test_budget_and_ties(self):
        y = np.array([1, 0, 1] + [0] * 9)
        p = np.array([0.9, 0.8, 0.8] + [0.6] * 9)
        self.assertEqual(threshold(y, p), 0.8)
        p[3] = 0.8
        self.assertEqual(threshold(y, p), 0.9)
        self.assertGreater(threshold(y, np.ones(len(y))), 1)
        self.assertGreater(threshold(y, 1 - y), 1)

    def test_no_inversion(self):
        y = np.array([1, 1, 1, 0, 1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "Nonpositive"):
            calibrate(y, np.repeat([0.25, 0.75], 4))

    def test_history(self):
        x = pl.DataFrame(dict(carrier=[2, 2, 3], month=[1] * 3, band=[0] * 3, y=[1, 1, 0]))
        fitted = baseline_fit(x)
        scores = baseline_score(x.with_columns(pl.Series("carrier", [2, 7, 3])), fitted)
        np.testing.assert_allclose(scores, [(2 + 100 * 2 / 3) / 102, 2 / 3, (100 * 2 / 3) / 101])

    def test_areas_with_ties(self):
        y = np.array([1, 0, 1, 0, 1, 0])
        p = np.array([0.6, 0.6, 0.5, 0.5, 0.4, 0.3])
        roc, ap, _ = curves(y, p)
        self.assertAlmostEqual(roc, roc_auc_score(y, p))
        self.assertAlmostEqual(ap, average_precision_score(y, p))
        self.assertIsNone(rates(y * 0, p > 0.9)["recall"])
        self.assertIsNone(curves(y * 0, p)[0])

    def test_matched_draws(self):
        draws = blocks(31, 7, 2718)
        self.assertTrue(np.all(draws.sum(1) == 31))
        y = np.tile([1, 0], 31)
        alert = np.arange(len(y)) % 3 == 0
        _, boot = estimates(y, [alert, alert.copy()], np.repeat(np.arange(31), 2), draws)
        np.testing.assert_array_equal(boot[:, 0], boot[:, 1])

    def test_no_test_before_freeze(self):
        with TemporaryDirectory() as d, patch("experiment.OUT", Path(d)):
            for split in ("test_seen", "test_unseen", "own_test_seen"):
                with self.assertRaisesRegex(ValueError, "Test blocked"):
                    dataset(split, "B6")


if __name__ == "__main__":
    unittest.main()
