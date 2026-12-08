import numpy as np
import pandas as pd

DAYS_EMPLOYED_ANOMALY = 365243


class CreditPreprocessor:
    """Предобработка заявок: fit запоминает статистики по train,
    transform применяет их к любым данным."""

    def __init__(self, num_cols, cat_cols, clip_quantile=0.99,
                 one_hot=True, anomaly_flag=True):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.clip_quantile = clip_quantile
        self.one_hot = one_hot
        self.anomaly_flag = anomaly_flag

    def _base(self, X):
        """Шаги без статистик: можно применять к любым данным."""
        X = X[self.num_cols + self.cat_cols].copy()
        X[self.num_cols] = X[self.num_cols].astype(float)

        if "DAYS_EMPLOYED" in self.num_cols:
            anom = X["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY
            if self.anomaly_flag:
                X["DAYS_EMPLOYED_ANOM"] = anom.astype(int)
            X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].where(~anom, np.nan)

        for c in self.cat_cols:
            X[c] = X[c].fillna("Missing")
        return X

    def _finish(self, X):
        """Шаги со статистиками: используют только то, что запомнил fit."""
        if "AMT_INCOME_TOTAL" in self.num_cols:
            X["AMT_INCOME_TOTAL"] = X["AMT_INCOME_TOTAL"].clip(upper=self.income_cap_)
        X[self.num_cols] = X[self.num_cols].fillna(self.medians_)

        for c in self.cat_cols:
            X[c] = X[c].where(X[c].isin(self.categories_[c]), "Other")

        if self.one_hot:
            for c in self.cat_cols:
                X[c] = pd.Categorical(X[c], categories=self.categories_[c] + ["Other"])
            X = pd.get_dummies(X, columns=self.cat_cols, dtype=int)
        return X

    def fit(self, X, y=None):
        Xb = self._base(X)

        clipped = Xb.copy()
        if "AMT_INCOME_TOTAL" in self.num_cols:
            self.income_cap_ = Xb["AMT_INCOME_TOTAL"].quantile(self.clip_quantile)
            clipped["AMT_INCOME_TOTAL"] = clipped["AMT_INCOME_TOTAL"].clip(upper=self.income_cap_)
        self.medians_ = clipped[self.num_cols].median()

        self.categories_ = {
            c: sorted(Xb[c].dropna().unique().tolist()) for c in self.cat_cols
        }

        self.feature_names_ = list(self._finish(Xb.copy()).columns)
        return self

    def transform(self, X):
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("Сначала вызови fit() на train.")
        X = self._finish(self._base(X))
        return X[self.feature_names_]

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)