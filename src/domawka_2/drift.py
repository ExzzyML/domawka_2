import numpy as np
import pandas as pd

EPS = 1e-6


def _psi_from_counts(e_cnt, a_cnt):
    e = np.maximum(np.asarray(e_cnt, float) / np.sum(e_cnt), EPS)
    a = np.maximum(np.asarray(a_cnt, float) / np.sum(a_cnt), EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def _as_labels(s):
    return s.astype(object).where(s.notna(), "NaN")


def psi_discrete(expected, actual):
    e = _as_labels(expected).value_counts()
    a = _as_labels(actual).value_counts()
    cats = e.index.union(a.index)
    return _psi_from_counts(e.reindex(cats, fill_value=0).values,
                            a.reindex(cats, fill_value=0).values)


def psi_numeric(expected, actual, n_bins=10):
    inner = np.unique(expected.dropna().quantile(np.linspace(0, 1, n_bins + 1)[1:-1]).values)

    def counts(s):
        idx = np.searchsorted(inner, s.dropna().values, side="right")
        cnt = np.bincount(idx, minlength=len(inner) + 1)
        return np.append(cnt, s.isna().sum())

    return _psi_from_counts(counts(expected), counts(actual))


def psi_report(train_df, other_df, num_cols, cat_cols, n_bins=10):
    result = {}
    for col in list(num_cols) + list(cat_cols):
        e, a = train_df[col], other_df[col]
        if col in cat_cols or e.nunique() <= n_bins:
            result[col] = psi_discrete(e, a)
        else:
            result[col] = psi_numeric(e, a, n_bins)
    return pd.Series(result)