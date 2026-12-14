import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rad.models import build_model


@pytest.mark.parametrize("name", ["svm_rbf", "knn", "lda", "mlp", "lightgbm", "catboost"])
def test_new_model_grid_and_held_out_probabilities(name):
    if name in ("lightgbm", "catboost"):
        pytest.importorskip(name)
    X, y = make_classification(n_samples=100, n_features=8, n_informative=5,
                               class_sep=1.5, random_state=42)
    X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    model, grid = build_model(name, seed=42)
    pipe = make_pipeline(StandardScaler().set_output(transform="pandas"), model)
    prefix = list(pipe.named_steps)[-1]
    search = GridSearchCV(pipe, {f"{prefix}__{k}": v for k, v in grid.items()},
                          cv=2, scoring="roc_auc", error_score="raise")
    search.fit(X[:80], y[:80])
    p = search.predict_proba(X[80:])
    assert p.shape == (20, 2)
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
