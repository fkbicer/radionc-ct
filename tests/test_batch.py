from pathlib import Path
import json
import pandas as pd
import pytest
from rad.config import load_config
from rad.batch import plan, run_batch
from tests.conftest import make_cohort

ROOT = Path(__file__).resolve().parents[1]


def test_full_matrix_has_722_unique_conditions():
    jobs = plan(load_config(ROOT / "configs/default.yaml"), ROOT / "configs/experiments.yaml")
    assert len(jobs) == len({key for key, _ in jobs}) == 722
    assert sum(c["models"] == ["prior"] for _, c in jobs) == 2
    assert sum("M1" in c["ladder"] for _, c in jobs) == 60


def test_resume_and_changed_data_guard(tmp_path, monkeypatch):
    import rad.batch as batch
    cfg = load_config(ROOT / "configs/default.yaml")
    X, y = make_cohort(n=60, n_noise=2)
    y = pd.Series(y, index=X.index)
    monkeypatch.setattr(batch, "load_inputs", lambda _: (X, y, None, []))
    monkeypatch.setattr(batch, "plan", lambda *_: [("job", cfg)])
    calls = []
    def fake(*args, **kwargs):
        calls.append(1)
        pd.DataFrame([{"auc": .6}]).to_csv(kwargs["out_dir"] / "metrics.csv", index=False)
    monkeypatch.setattr(batch, "run_experiment", fake)
    run_batch(cfg, "unused", tmp_path)
    run_batch(cfg, "unused", tmp_path)
    assert len(calls) == 1
    assert (tmp_path / "summary.csv").exists()
    # A partial/failed condition is retried; completed ones alone are skipped.
    (tmp_path / "conditions/job/complete.json").unlink()
    def broken(*args, **kwargs):
        raise RuntimeError("simulated interruption")
    monkeypatch.setattr(batch, "run_experiment", broken)
    with pytest.raises(RuntimeError, match="failed"):
        run_batch(cfg, "unused", tmp_path)
    assert "simulated interruption" in (tmp_path / "conditions/job/error.txt").read_text()
    monkeypatch.setattr(batch, "run_experiment", fake)
    run_batch(cfg, "unused", tmp_path)
    assert len(calls) == 2
    X.iloc[0, 0] += 1
    with pytest.raises(ValueError, match="changed"):
        run_batch(cfg, "unused", tmp_path)
