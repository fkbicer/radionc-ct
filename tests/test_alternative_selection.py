import numpy as np
import pytest
from rad.selection import build_preprocessor
from tests.conftest import SELECTION, make_cohort


@pytest.mark.parametrize("method", ["anova", "mutual_info", "mrmr", "tree", "shap", "pca"])
def test_alternatives_fit_training_only_and_transform_test(method):
    if method == "shap":
        pytest.importorskip("shap")
    X, y = make_cohort(n=70, n_noise=12)
    prep = build_preprocessor({**SELECTION, "radiomic_method": method}, seed=42)
    prep.set_params(radiomic_pipe__select__k=5)
    prep.fit(X.iloc[:50], y[:50])
    out = prep.transform(X.iloc[50:])
    assert out.shape == (20, 7)
    assert np.isfinite(out.to_numpy()).all()
    assert prep.fit_index_ == list(X.index[:50])
    assert {"clin__age", "clin__male"} <= set(out.columns)


def test_feature_count_is_selected_in_inner_cv(config):
    from rad.validation import run_nested_cv
    X, y = make_cohort(n=60, n_noise=8)
    config["selection"]["radiomic_method"] = "anova"
    config["validation"].update(outer_folds=2, inner_folds=2, repeats=1)
    result = run_nested_cv(X, y, "logreg", config)
    for fold in result.folds:
        assert fold["params"]["prep__radiomic_pipe__select__k"] in (5, 15, 30)
        assert set(fold["fit_index"]).isdisjoint(fold["test_index"])
