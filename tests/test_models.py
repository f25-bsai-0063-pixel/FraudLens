import numpy as np
import pandas as pd

from src.models import (
    train_decision_tree,
    train_knn,
    train_naive_bayes,
    train_logistic_regression,
    train_all_models,
)

EXPECTED_NAMES = {"Decision Tree", "KNN", "Naive Bayes", "Logistic Regression"}


def build_fake_training_data(total_rows=600, fraud_rows=60):
    """Fake data where fraud rows have a higher V1, so models can learn it."""
    rng = np.random.default_rng(1)
    names = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = pd.DataFrame(rng.normal(size=(total_rows, 30)), columns=names)
    y = pd.Series([1] * fraud_rows + [0] * (total_rows - fraud_rows), name="Class")
    X.loc[y == 1, "V1"] += 3
    return X, y


def test_train_all_models_returns_the_four_models():
    X, y = build_fake_training_data()
    assert set(train_all_models(X, y)) == EXPECTED_NAMES


def test_every_model_predicts_only_0_and_1():
    X, y = build_fake_training_data()
    for name, model in train_all_models(X, y).items():
        answers = model.predict(X)
        assert len(answers) == len(X), name
        assert set(answers) <= {0, 1}, name


def test_every_model_gives_fraud_probabilities():
    X, y = build_fake_training_data()
    for name, model in train_all_models(X, y).items():
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2), name
        assert probs.min() >= 0 and probs.max() <= 1, name


def test_decision_tree_respects_max_depth():
    X, y = build_fake_training_data()
    tree = train_decision_tree(X, y, max_depth=3)
    assert tree.get_depth() <= 3


def test_knn_learns_from_a_sample_only():
    X, y = build_fake_training_data()
    knn = train_knn(X, y, max_rows=100)
    assert knn.n_samples_fit_ == 100


def test_naive_bayes_equal_priors():
    X, y = build_fake_training_data()
    model = train_naive_bayes(X, y, equal_priors=True)
    assert np.allclose(model.class_prior_, [0.5, 0.5])


def test_logistic_regression_finds_the_fake_fraud():
    X, y = build_fake_training_data()
    model = train_logistic_regression(X, y)
    share_caught = (model.predict(X)[y == 1] == 1).mean()
    assert share_caught > 0.8