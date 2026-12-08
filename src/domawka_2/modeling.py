import time

from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

from .config import CAT_COLS
from .preprocessing import CreditPreprocessor

CB_PARAMS = dict(iterations=500, learning_rate=0.05, depth=6,
                 eval_metric="AUC", random_seed=42, verbose=100)


def to_catboost_frame(df, cat_cols=CAT_COLS):
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype(object)
    return df


def run_catboost(num_cols, X_train, y_train, X_valid, y_valid, params=None,
                 cat_cols=CAT_COLS, anomaly_flag=True):
    params = {**CB_PARAMS, **(params or {})}
    cat_cols = list(cat_cols)

    prep = CreditPreprocessor(num_cols, cat_cols, one_hot=False,
                              anomaly_flag=anomaly_flag).fit(X_train)
    Xtr = to_catboost_frame(prep.transform(X_train), cat_cols)
    Xva = to_catboost_frame(prep.transform(X_valid), cat_cols)

    model = CatBoostClassifier(**params, cat_features=cat_cols)
    t0 = time.time()
    model.fit(Xtr, y_train)
    fit_seconds = time.time() - t0

    return dict(
        prep=prep, model=model, params=params, fit_seconds=fit_seconds,
        train_auc=roc_auc_score(y_train, model.predict_proba(Xtr)[:, 1]),
        valid_auc=roc_auc_score(y_valid, model.predict_proba(Xva)[:, 1]),
        Xtr=Xtr, Xva=Xva, cat_cols=cat_cols,
    )