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

    # ---------------- Part B: split ----------------
def test_separate_inputs_and_answer():
    X, y = separate_inputs_and_answer(build_fake_transactions())
    assert "Class" not in X.columns
    assert X.shape == (1000, 30)
    assert len(y) == 1000


def test_split_sizes_are_80_20():
    X_train, X_test, y_train, y_test = get_split()
    assert len(X_train) == 800
    assert len(X_test) == 200


def test_split_keeps_the_same_fraud_rate():
    # 50 fraud in 1000 rows = 5%; stratify=y must keep ~5% in both parts
    X_train, X_test, y_train, y_test = get_split()
    assert abs(y_train.mean() - 0.05) < 0.005
    assert abs(y_test.mean() - 0.05) < 0.005


def test_train_and_test_rows_do_not_overlap():
    X_train, X_test, y_train, y_test = get_split()
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_split_is_repeatable():
    first = get_split()
    second = get_split()
    assert first[0].index.equals(second[0].index)


    # ---------------- Part C: scaling ----------------
def test_scaled_training_columns_have_mean_0_and_std_1():
    X_train, X_test, _, _ = get_split()
    train_scaled, _, _ = scale_columns(X_train, X_test)
    for col in COLUMNS_TO_SCALE:
        assert abs(train_scaled[col].mean()) < 0.01
        assert abs(train_scaled[col].std() - 1) < 0.01


def test_scaling_leaves_other_columns_alone():
    X_train, X_test, _, _ = get_split()
    train_scaled, _, _ = scale_columns(X_train, X_test)
    assert train_scaled["V1"].equals(X_train["V1"])


def test_scaler_learns_from_training_data_only():
    """Test rows must be scaled with the TRAINING mean and std (no leakage)."""
    X_train, X_test, _, _ = get_split()
    _, test_scaled, scaler = scale_columns(X_train, X_test)

    assert scaler.n_samples_seen_ == len(X_train)

    mean_from_train = X_train["Amount"].mean()
    std_from_train = X_train["Amount"].std(ddof=0)
    expected = (X_test["Amount"] - mean_from_train) / std_from_train
    assert np.allclose(test_scaled["Amount"], expected)


def test_scaling_does_not_change_the_original_data():
    X_train, X_test, _, _ = get_split()
    mean_before = X_train["Amount"].mean()
    scale_columns(X_train, X_test)
    assert X_train["Amount"].mean() == mean_before