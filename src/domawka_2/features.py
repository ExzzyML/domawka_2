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