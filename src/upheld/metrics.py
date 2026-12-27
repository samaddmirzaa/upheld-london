"""Scores for the four-level predictions, with 95% confidence intervals."""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score


def scores(level, probs):
    """The three scores for true levels (0-3) and predicted probabilities (one column per level)."""
    predicted = probs.argmax(axis=1)
    return pd.Series({
        'qwk': cohen_kappa_score(level, predicted, weights='quadratic', labels=[0, 1, 2, 3]),
        'macro_f1': f1_score(level, predicted, average='macro', labels=[0, 1, 2, 3], zero_division=0),
        'auc_upheld': roc_auc_score(level > 0, 1 - probs[:, 0]),
    })


def resamples(case_id, n=300):
    """n random redraws of the rows. Whole cases are drawn, because issues in one case are not independent."""
    rows = list(pd.Series(range(len(case_id))).groupby(np.asarray(case_id)).apply(np.array))
    rng = np.random.default_rng(0)
    for _ in range(n):
        yield np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])


def evaluate(df, probs):
    """Each score with its 95% confidence interval."""
    level = df['level'].to_numpy()
    draws = pd.DataFrame([scores(level[i], probs[i]) for i in resamples(df['case_id'])])
    return pd.DataFrame({'score': scores(level, probs), 'ci_low': draws.quantile(0.025), 'ci_high': draws.quantile(0.975)})


def compare(df, probs, baseline):
    """How much better probs is than baseline, with a 95% interval. Above 0 throughout = a real improvement."""
    level = df['level'].to_numpy()
    draws = pd.DataFrame([scores(level[i], probs[i]) - scores(level[i], baseline[i]) for i in resamples(df['case_id'])])
    return pd.DataFrame({'gain': scores(level, probs) - scores(level, baseline),
                         'ci_low': draws.quantile(0.025), 'ci_high': draws.quantile(0.975)})