"""Checks for the scores, on predictions where the right answer is known."""
import numpy as np
import pandas as pd

from upheld.metrics import compare, evaluate, resamples, scores

LEVEL = np.array([0, 1, 2, 3] * 25)
PERFECT = np.eye(4)[LEVEL]
CONSTANT = np.tile([0.4, 0.2, 0.3, 0.1], (100, 1))
DF = pd.DataFrame({'case_id': np.repeat(range(50), 2).astype(str), 'level': LEVEL})


def test_perfect_predictions_score_one_and_constant_ones_score_chance():
    assert scores(LEVEL, PERFECT).round(3).tolist() == [1, 1, 1]
    assert scores(LEVEL, CONSTANT)['qwk'] == 0
    assert scores(LEVEL, CONSTANT)['auc_upheld'] == 0.5


def test_resamples_keep_the_issues_of_a_case_together():
    for rows in resamples(DF['case_id'], n=5):
        counts = DF['case_id'].iloc[rows].value_counts()
        assert (counts % 2 == 0).all()


def test_interval_contains_the_score_and_a_real_gain_is_above_zero():
    result = evaluate(DF, 0.6 * CONSTANT + 0.4 * PERFECT)
    assert ((result['ci_low'] <= result['score']) & (result['score'] <= result['ci_high'])).all()
    assert (compare(DF, PERFECT, CONSTANT)['ci_low'] > 0).all()