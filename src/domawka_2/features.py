import numpy as np
import pandas as pd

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