import numpy as np
import pandas as pd

from src.preprocess import (
    clean_data,
    separate_inputs_and_answer,
    make_train_test_split,
    scale_columns,
    COLUMNS_TO_SCALE,
)


def build_fake_transactions(total_rows=1000, fraud_rows=50):
    """Create fake data with the same columns as creditcard.csv."""
    rng = np.random.default_rng(0)   # fixed seed -> same data every run
    columns = {"Time": np.arange(total_rows) * 10.0}
    for i in range(1, 29):
        columns[f"V{i}"] = rng.normal(size=total_rows)
    columns["Amount"] = rng.uniform(1, 500, size=total_rows)
    columns["Class"] = [1] * fraud_rows + [0] * (total_rows - fraud_rows)
    return pd.DataFrame(columns)


def get_split():
    """Small helper: fake data -> X, y -> train/test split."""
    X, y = separate_inputs_and_answer(build_fake_transactions())
    return make_train_test_split(X, y)


# ---------------- Part A: cleaning ----------------
def test_clean_data_removes_empty_rows():
    df = build_fake_transactions()
    blank = pd.DataFrame(np.nan, index=range(5), columns=df.columns)
    dirty = pd.concat([df, blank], ignore_index=True)
    assert len(clean_data(dirty)) == 1000


def test_clean_data_removes_duplicate_rows():
    df = build_fake_transactions()
    dirty = pd.concat([df, df.head(10)], ignore_index=True)
    assert len(clean_data(dirty)) == 1000


def test_clean_data_makes_class_an_integer():
    df = build_fake_transactions()
    df["Class"] = df["Class"].astype(float)   # like 0.0 / 1.0 in a CSV
    assert clean_data(df)["Class"].dtype.kind == "i"