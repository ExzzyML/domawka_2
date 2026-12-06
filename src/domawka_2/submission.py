import pandas as pd

from .config import DATA_DIR, FEATURES


def load_test():
    return pd.read_csv(DATA_DIR / "application_test.csv",
                       usecols=["SK_ID_CURR"] + FEATURES)


def make_submission(ids, proba, path):
    sub = pd.DataFrame({"SK_ID_CURR": ids.values, "TARGET": proba})
    sub.to_csv(path, index=False)
    return sub


def check_submission(sub):
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    assert list(sub.columns) == list(sample.columns), "не те колонки"
    assert len(sub) == len(sample), f"строк {len(sub)}, ожидалось {len(sample)}"
    assert sub["SK_ID_CURR"].is_unique, "дубликаты SK_ID_CURR"
    assert set(sub["SK_ID_CURR"]) == set(sample["SK_ID_CURR"]), "не те SK_ID_CURR"
    assert sub["TARGET"].notna().all(), "есть NaN в TARGET"
    assert sub["TARGET"].between(0, 1).all(), "вероятности вне [0, 1]"
    print("Проверки пройдены: формат совпадает с sample_submission.csv")