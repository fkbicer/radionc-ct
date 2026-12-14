import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from rad.config import load_config
from rad.variants import resolve_variant
from rad.validation import make_outer_splits, run_nested_cv
from tests.conftest import make_cohort

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("k", [5, 10])
def test_profiles_and_patient_coverage(k):
    cfg = resolve_variant(load_config(ROOT / "configs/default.yaml"),
                          ROOT / "configs/experiments.yaml", "all_features", f"cv{k}")
    assert cfg["validation"]["outer_folds"] == k
    assert cfg["validation"]["inner_folds"] == 3
    assert cfg["validation"]["repeats"] == 10
    X, y = make_cohort(n=100, n_noise=2)
    splits = make_outer_splits(X, y, k, 2, 42)
    other = make_outer_splits(X[["clin__age"]], y, k, 2, 42)
    for r in range(2):
        seen = []
        for (_, _, tr, te), (_, _, tr2, te2) in zip(splits[r*k:(r+1)*k], other[r*k:(r+1)*k]):
            assert not set(tr) & set(te)
            assert len(te) == 100 // k
            np.testing.assert_array_equal(te, te2)
            np.testing.assert_array_equal(tr, tr2)
            seen.extend(te)
        assert sorted(seen) == list(range(100))


def test_reference_splits_match_previous_implementation():
    X, y = make_cohort(n=100, n_noise=2)
    actual = make_outer_splits(X, y, 5, 1, 42)
    old = StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)
    for (_, _, tr, te), (old_tr, old_te) in zip(actual, old):
        np.testing.assert_array_equal(tr, old_tr)
        np.testing.assert_array_equal(te, old_te)


def test_invalid_patient_ids_and_class_counts_rejected():
    X, y = make_cohort(n=40, n_noise=2)
    X.index = ["duplicate"] * len(X)
    with pytest.raises(ValueError, match="patient IDs"):
        make_outer_splits(X, y, 5, 1, 42)
    X.index = range(len(X))
    with pytest.raises(ValueError, match="Each class"):
        make_outer_splits(X, [0]*38 + [1]*2, 5, 1, 42)


def test_models_and_feature_sets_share_test_patients(config):
    X, y = make_cohort(n=60, n_noise=2)
    config["validation"].update(outer_folds=5, repeats=1, inner_folds=3)
    a = run_nested_cv(X, y, "prior", config)
    b = run_nested_cv(X[["clin__age", "clin__male"]], y, "lda", config)
    assert [f["test_index"] for f in a.folds] == [f["test_index"] for f in b.folds]
    assert np.isfinite(b.oof).all()


def test_manifest_matches_actual_prediction_splits(tmp_path, config):
    from rad.experiment import run_experiment
    X, y = make_cohort(n=60, n_noise=2)
    config.update(ladder={"M0": {"prior": True}}, _root=str(tmp_path))
    config["validation"].update(outer_folds=10, repeats=2, bootstrap=10)
    out = run_experiment(config, X, y, out_dir=tmp_path / "run", log=lambda *_: None)
    manifest = pd.read_csv(out / "cv_splits.csv")
    record = json.loads((out / "run.json").read_text())
    assert record["cv_split_sha256"] == hashlib.sha256((out / "cv_splits.csv").read_bytes()).hexdigest()
    assert len(manifest) == 2 * len(X)
    for r, f, _, test in make_outer_splits(X, y, 10, 2, config["seed"]):
        rows = manifest[(manifest["repeat"] == r) & (manifest["fold"] == f)]
        assert rows.patient_id.tolist() == list(X.index[test])


def test_cli_cv_profile_preview(capsys):
    from rad.cli import main
    main(["--config", str(ROOT / "configs/default.yaml"), "run", "--variant", "all_features",
          "--experiments", str(ROOT / "configs/experiments.yaml"), "--cv-profile", "cv10", "--show-config"])
    result = json.loads(capsys.readouterr().out)
    assert result["validation"]["outer_folds"] == 10
    assert result["experiment_variant"]["cv_profile"] == "cv10"
