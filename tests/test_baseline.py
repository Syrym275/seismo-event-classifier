"""Check that the P/S rule does not use held-out data to fill missing scores."""
import unittest

import numpy as np
import pandas as pd

from baseline_classic import rule_scores


class RuleScoreTests(unittest.TestCase):
    def test_missing_scores_use_train_median_regardless_of_held_out_values(self):
        train = np.array([True, True, True, False, False, False])
        feature = pd.Series([1.0, 3.0, np.nan, np.nan, np.inf, 100.0])
        scores = rule_scores(feature, train)
        np.testing.assert_array_equal(scores, [1.0, 3.0, 2.0, 2.0, 2.0, 100.0])

        feature.iloc[-1] = -100.0
        changed = rule_scores(feature, train)
        np.testing.assert_array_equal(changed[:-1], scores[:-1])
        self.assertEqual(changed[-1], -100.0)

    def test_no_finite_train_scores_fails_even_if_held_out_scores_exist(self):
        feature = pd.Series([np.nan, np.inf, 1.0, 3.0])
        train = np.array([True, True, False, False])
        with self.assertRaisesRegex(ValueError, "finite training score"):
            rule_scores(feature, train)


if __name__ == "__main__":
    unittest.main()
