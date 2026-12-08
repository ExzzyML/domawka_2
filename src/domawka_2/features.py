import numpy as np
import pandas as pd
from .config import NUM_COLS

RATIO_COLS = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM"]


def safe_div(a, b):
    """Деление, где нулевой знаменатель даёт NaN, а не inf."""
    result = a / b.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def add_ratios(df):
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM"] = safe_div(df["AMT_CREDIT"], df["AMT_ANNUITY"])
    return df


HISTORY_COLS = [
    "BUREAU_CNT", "BUREAU_DEBT_SUM", "HAS_BUREAU",
    "PREV_CNT", "PREV_APPROVED_SHARE", "HAS_PREV",
]


def bureau_features(bureau):
    g = bureau.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "BUREAU_CNT": g.size(),
        "BUREAU_DEBT_SUM": g["AMT_CREDIT_SUM_DEBT"].sum(min_count=1),
    })
    return out.reset_index()


def previous_features(prev):
    approved = prev["NAME_CONTRACT_STATUS"] == "Approved"
    g = approved.groupby(prev["SK_ID_CURR"])
    out = pd.DataFrame({"PREV_CNT": g.size(), "PREV_APPROVED_SHARE": g.mean()})
    return out.reset_index()


def add_history(df, agg, count_col, flag_name):
    """Присоединяет агрегат к таблице клиентов (по одной строке на клиента)."""
    n_before = len(df)
    out = df.merge(agg, on="SK_ID_CURR", how="left", validate="one_to_one")
    assert len(out) == n_before, "merge изменил число строк"
    assert (out["SK_ID_CURR"].values == df["SK_ID_CURR"].values).all(), "порядок строк нарушен"

    out[count_col] = out[count_col].fillna(0)
    out[flag_name] = (out[count_col] > 0).astype(int)
    return out


INST_COLS = ["INST_CNT", "INST_DAYS_LATE_MEAN", "INST_PAY_RATIO_MEAN", "HAS_INST"]


def installments_features(inst):
    tmp = pd.DataFrame({
        "SK_ID_CURR": inst["SK_ID_CURR"],
        "DAYS_LATE": inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"],
        "PAY_RATIO": safe_div(inst["AMT_PAYMENT"], inst["AMT_INSTALMENT"]),
    })
    g = tmp.groupby("SK_ID_CURR")
    out = pd.DataFrame({
        "INST_CNT": g.size(),
        "INST_DAYS_LATE_MEAN": g["DAYS_LATE"].mean(),
        "INST_PAY_RATIO_MEAN": g["PAY_RATIO"].mean(),
    })
    return out.reset_index()


OWN_COLS = [
    "EXT_SOURCE_MEAN", "EMPLOYED_TO_AGE", "INCOME_PER_CHILD",
    "CREDIT_GOODS_RATIO", "BUREAU_DEBT_INCOME_RATIO",
]


def add_own_features(df):
    """Пять собственных признаков; TARGET не используется."""
    df = df.copy()
    df["EXT_SOURCE_MEAN"] = df[["EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)

    employed = df["DAYS_EMPLOYED"].where(df["DAYS_EMPLOYED"] != 365243)
    df["EMPLOYED_TO_AGE"] = safe_div(employed, df["DAYS_BIRTH"])

    df["INCOME_PER_CHILD"] = df["AMT_INCOME_TOTAL"] / (1 + df["CNT_CHILDREN"])
    df["CREDIT_GOODS_RATIO"] = safe_div(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["BUREAU_DEBT_INCOME_RATIO"] = safe_div(df["BUREAU_DEBT_SUM"], df["AMT_INCOME_TOTAL"])
    return df


def load_history_tables(data_dir):
    bureau = pd.read_csv(data_dir / "bureau.csv",
                         usecols=["SK_ID_CURR", "AMT_CREDIT_SUM_DEBT"])
    prev = pd.read_csv(data_dir / "previous_application.csv",
                       usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS"])
    inst = pd.read_csv(
        data_dir / "installments_payments.csv",
        usecols=["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                 "AMT_INSTALMENT", "AMT_PAYMENT"],
        dtype={"SK_ID_CURR": "int32", "DAYS_INSTALMENT": "float32",
               "DAYS_ENTRY_PAYMENT": "float32", "AMT_INSTALMENT": "float32",
               "AMT_PAYMENT": "float32"},
    )
    return bureau, prev, inst


def history_aggregates(bureau, prev, inst):
    return {
        "bureau": bureau_features(bureau),
        "prev": previous_features(prev),
        "inst": installments_features(inst),
    }


def build_features(app, aggs):
    """Все признаки для таблицы заявок: app должна содержать SK_ID_CURR и FEATURES."""
    X = add_ratios(app)
    X = add_history(X, aggs["bureau"], "BUREAU_CNT", "HAS_BUREAU")
    X = add_history(X, aggs["prev"], "PREV_CNT", "HAS_PREV")
    X = add_history(X, aggs["inst"], "INST_CNT", "HAS_INST")
    return add_own_features(X)


ALL_NUM_COLS = NUM_COLS + RATIO_COLS + HISTORY_COLS + INST_COLS + OWN_COLS