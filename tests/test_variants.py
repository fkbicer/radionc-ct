from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from rad.config import load_config
from rad.variants import resolve_variant


ROOT = Path(__file__).resolve().parents[1]


def test_reference_preserves_all_existing_training_settings():
    cfg = load_config(ROOT / "configs/default.yaml")
    before = deepcopy(cfg)
    resolved = resolve_variant(cfg, ROOT / "configs/experiments.yaml", "reference")
    assert resolved.pop("experiment_variant")["name"] == "reference"
    assert resolved == cfg == before
    resolved["selection"]["enet"]["C"] = 9
    resolved["ladder"]["M6"]["groups"].clear()
    assert cfg == before


@pytest.mark.parametrize("change,match", [
    (lambda s: s["variants"]["reference"].update(models=["unknown"]), "models"),
    (lambda s: s["variants"]["reference"].update(sets=["M3"]), "sets"),
    (lambda s: s["variants"]["reference"].update(cv="missing"), "CV|cv"),
    (lambda s: s["selection_profiles"]["current"].update(radiomic="unknown"), "implemented"),
    (lambda s: s["cv_profiles"]["current"].update(outer_folds=1), "outer_folds"),
    (lambda s: s["cv_profiles"]["current"].update(repeats=True), "repeats"),
])
def test_invalid_or_unimplemented_settings_fail_before_training(tmp_path, change, match):
    spec = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
    change(spec)
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match=match):
        resolve_variant(load_config(ROOT / "configs/default.yaml"), path, "reference")


def test_preview_does_not_load_patient_data(monkeypatch, capsys):
    from rad.cli import main
    import json

    monkeypatch.chdir(ROOT)
    main(["run", "--variant", "reference", "--show-config"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["experiment_variant"]["name"] == "reference"
    assert preview["validation"]["outer_folds"] == 5
    assert preview["selection"]["k_max"] == 15


def test_variant_cannot_silently_change_via_cli_overrides(capsys):
    from rad.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(ROOT / "configs/default.yaml"), "run", "--variant", "reference",
              "--experiments", str(ROOT / "configs/experiments.yaml"), "--repeats", "1"])
    assert exc.value.code == 2
    assert "Edit the named variant" in capsys.readouterr().err


@pytest.mark.parametrize("name,rad,clinical", [
    ("all_features", "none", "all"),
    ("correlation_only", "correlation", "all"),
    ("elastic_net_uncapped", "elastic_net", "all"),
    ("lasso", "lasso", "all"),
    ("clinical_all", "none", "all"),
    ("clinical_lasso", "none", "lasso"),
    ("clinical_elastic_net", "none", "elastic_net"),
])
def test_named_variant_reaches_training_configuration(name, rad, clinical):
    cfg = resolve_variant(load_config(ROOT / "configs/default.yaml"),
                          ROOT / "configs/experiments.yaml", name)
    assert cfg["selection"]["radiomic_method"] == rad
    assert cfg["selection"].get("clinical_method", "all") == clinical
    assert set(cfg["ladder"]) == ({"M1"} if name.startswith("clinical_") else {"M2", "M5", "M6"})
