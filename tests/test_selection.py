import numpy as np
import pandas as pd
import pytest

from rad.selection import (
    CorrelationFilter,
    ElasticNetSelector,
    MissingRateFilter,
    NearConstantFilter,
    StabilityFilter,
    build_preprocessor,
)
from tests.conftest import SELECTION, make_cohort


def test_no_selection_preserves_columns_and_learns_imputation_from_train_only():
    X, y = make_cohort(n=80, n_noise=20)
    X["gtv__empty"] = np.nan
    prep = build_preprocessor({**SELECTION, "radiomic_method": "none"})
    prep.fit(X.iloc[:60], y[:60])
    out = prep.transform(X.iloc[60:])
    assert set(out.columns) == set(X.columns)
    assert np.isfinite(out.to_numpy()).all()
    assert prep.fit_index_ == list(X.index[:60])
    expected = X.iloc[:60]["gtv__mostly_missing"].median()
    imputer = prep.radiomic_.named_steps["impute"]
    pos = list(imputer.feature_names_in_).index("gtv__mostly_missing")
    assert imputer.statistics_[pos] == expected


def test_uncapped_selection_can_retain_more_than_fifteen():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(200, 25)))
    y = (X.sum(axis=1) > 0).astype(int)
    full = ElasticNetSelector(C=10, k_max=None, seed=42).fit(X, y)
    capped = ElasticNetSelector(C=10, k_max=15, seed=42).fit(X, y)
    assert len(full.selected_) > 15
    assert len(capped.selected_) == 15
    assert set(capped.selected_) <= set(full.selected_)


@pytest.mark.parametrize("method", ["correlation", "elastic_net", "lasso"])
def test_radiomic_methods_preserve_clinical_and_remove_redundancy(method):
    X, y = make_cohort(n=80, n_noise=20)
    prep = build_preprocessor({**SELECTION, "radiomic_method": method}).fit(X, y)
    out = prep.transform(X)
    assert {"clin__age", "clin__male"} <= set(out.columns)
    assert "gtv__constant" not in out.columns
    assert not {"gtv__informative_0", "gtv__informative_0_copy"} <= set(out.columns)
    assert np.isfinite(out.to_numpy()).all()


@pytest.mark.parametrize("method", ["lasso", "elastic_net"])
def test_clinical_selection_runs_without_radiomics(method):
    X, y = make_cohort(n=80, n_noise=5)
    X = X.filter(like="clin__")
    prep = build_preprocessor({**SELECTION, "clinical_method": method}).fit(X, y)
    out = prep.transform(X)
    assert 0 < out.shape[1] <= X.shape[1]
    selector = prep.clinical_.named_steps["enet"]
    assert selector.k_max is None
    assert selector.l1_ratio == (1.0 if method == "lasso" else 0.5)


@pytest.mark.parametrize("method", ["none", "correlation", "elastic_net", "lasso"])
def test_new_selectors_work_inside_nested_cv(method, config):
    from rad.validation import run_nested_cv

    X, y = make_cohort(n=60, n_noise=8)
    config["selection"]["radiomic_method"] = method
    config["validation"].update(outer_folds=2, inner_folds=2, repeats=1)
    result = run_nested_cv(X, y, "logreg", config)
    assert result.oof.shape == (1, len(y))
    assert np.isfinite(result.oof).all()
    for fold in result.folds:
        assert set(fold["fit_index"]).isdisjoint(fold["test_index"])


def test_cleaning_filters_drop_what_they_should():
    X, y = make_cohort()
    assert "gtv__mostly_missing" not in MissingRateFilter(0.2).fit(X).columns_
    assert "gtv__constant" not in NearConstantFilter().fit(X.fillna(0)).columns_


def test_stability_filter_uses_icc_table_and_keeps_unlisted():
    X = pd.DataFrame({"a": [1.0, 2], "b": [1.0, 2], "c": [1.0, 2], "d": [1.0, 2]})
    icc = pd.Series({"a": 0.9, "b": 0.4, "c": np.nan})
    kept = StabilityFilter(icc, 0.75).fit(X).columns_
    assert kept == ["a", "d"]
    assert StabilityFilter(None).fit(X).columns_ == list(X.columns)


def test_correlated_pair_collapses_to_the_more_informative_one():
    X, y = make_cohort()
    Xs = X[["gtv__informative_0", "gtv__informative_0_copy", "gtv__noise_0", "gtv__noise_1"]]
    kept = CorrelationFilter(0.9).fit(Xs, y).columns_
    assert sum(c.startswith("gtv__informative_0") for c in kept) == 1


def test_elasticnet_selector_respects_k_max_and_finds_signal():
    X, y = make_cohort()
    Xn = X[[c for c in X.columns if c.startswith("gtv__") and c not in ("gtv__constant", "gtv__mostly_missing")]]
    Xn = (Xn - Xn.mean()) / Xn.std()
    sel = ElasticNetSelector(C=0.1, l1_ratio=0.5, k_max=10).fit(Xn, y)
    assert 1 <= len(sel.selected_) <= 10
    assert any(c.startswith("gtv__informative") for c in sel.selected_)


def test_elasticnet_fallback_when_everything_is_zeroed():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 30)), columns=[f"f{i}" for i in range(30)])
    y = rng.integers(0, 2, size=60)
    sel = ElasticNetSelector(C=1e-4, l1_ratio=1.0, fallback_k=4).fit(X, y)
    assert sel.used_fallback_ and len(sel.selected_) == 4


def test_full_preprocessor_reduces_to_a_handful_and_keeps_clinical():
    X, y = make_cohort()
    prep = build_preprocessor(SELECTION).fit(X, y)
    out = prep.transform(X)
    radiomic = [c for c in out.columns if not c.startswith("clin__")]
    assert 1 <= len(radiomic) <= 15
    assert {"clin__age", "clin__male"} <= set(out.columns)
    assert "gtv__constant" not in out.columns and "gtv__mostly_missing" not in out.columns
    assert not out.isna().any().any()


def test_preprocessor_works_with_clinical_only_and_radiomic_only():
    X, y = make_cohort()
    only_clin = build_preprocessor(SELECTION).fit(X[["clin__age", "clin__male"]], y)
    assert list(only_clin.transform(X[["clin__age", "clin__male"]]).columns) == ["clin__age", "clin__male"]
    only_rad = build_preprocessor(SELECTION).fit(X[[c for c in X.columns if c.startswith("gtv__")]], y)
    assert only_rad.transform(X[[c for c in X.columns if c.startswith("gtv__")]]).shape[1] >= 1
