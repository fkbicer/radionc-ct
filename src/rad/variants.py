"""Resolve named experiments into the existing run configuration.

Profiles describe one experiment, not a Cartesian product or a batch runner.
Only implemented selectors and models are accepted.
"""

from copy import deepcopy
from pathlib import Path

import yaml


from .model_names import MODEL_NAMES

SUPPORTED_MODELS = set(MODEL_NAMES)


def _mapping(value, label, keys):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a non-empty mapping")
    unknown = set(value) - set(keys)
    if unknown:
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")
    return value


def _names(value, label, available):
    if (not isinstance(value, list) or not value
            or any(not isinstance(v, str) for v in value)):
        raise ValueError(f"{label} must be a non-empty list of names")
    if len(set(value)) != len(value) or set(value) - set(available):
        raise ValueError(f"Invalid or duplicate {label}: {value}")
    return value


def resolve_variant(cfg, path, name, cv_profile=None):
    """Return an isolated config; omitted numerical settings inherit from cfg.

    The base config owns data paths, extraction settings and random seeds.
    Variant metadata is automatically included in the existing run.json record.
    """
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    _mapping(spec, "experiment file", {"version", "selection_profiles", "cv_profiles", "variants"})
    if type(spec.get("version")) is not int or spec["version"] != 1:
        raise ValueError("Experiment file version must be 1")
    for section in ("selection_profiles", "cv_profiles", "variants"):
        if not isinstance(spec.get(section), dict) or not spec[section]:
            raise ValueError(f"{section} must be a non-empty mapping")
    if name not in spec["variants"]:
        raise ValueError(f"Unknown experiment variant: {name}")
    variant = _mapping(spec["variants"][name], "variant", {"sets", "models", "selection", "cv"})
    variant = dict(variant)
    if cv_profile is not None:
        variant["cv"] = cv_profile
    if set(variant) != {"sets", "models", "selection", "cv"}:
        raise ValueError("Variant requires sets, models, selection and cv")
    sets = _names(variant["sets"], "sets", cfg["ladder"])
    models = _names(variant["models"], "models", SUPPORTED_MODELS)
    profiles = {}
    for key, section in (("selection", "selection_profiles"), ("cv", "cv_profiles")):
        value = variant[key]
        if not isinstance(value, str) or value not in spec[section]:
            raise ValueError(f"Unknown {key} profile: {value}")
        profiles[key] = spec[section][value]
    selection = _mapping(profiles["selection"], "selection profile", {"radiomic", "clinical"})
    # Keep preview lightweight: importing selection would load sklearn.
    if (selection.get("radiomic") not in {"none", "correlation", "elastic_net", "elastic_net_capped", "lasso", "anova", "mutual_info", "mrmr", "tree", "shap", "pca"}
            or selection.get("clinical") not in {"all", "elastic_net", "lasso"}):
        raise ValueError("Selection profile contains methods that are not implemented")
    cv = _mapping(profiles["cv"], "CV profile", {"outer_folds", "inner_folds", "repeats"})
    for key, value in cv.items():
        minimum = 1 if key == "repeats" else 2
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    result = deepcopy(cfg)
    result["models"] = list(models)
    result["ladder"] = {s: deepcopy(cfg["ladder"][s]) for s in sets}
    result["validation"].update(cv)
    # Default methods remain implicit for exact compatibility with old configs.
    result["selection"].pop("radiomic_method", None)
    result["selection"].pop("clinical_method", None)
    if selection["radiomic"] != "elastic_net_capped":
        result["selection"]["radiomic_method"] = selection["radiomic"]
    if selection["clinical"] != "all":
        result["selection"]["clinical_method"] = selection["clinical"]
    result["experiment_variant"] = {
        "name": name, "source": str(path), "version": spec["version"],
        "selection_profile": variant["selection"], "selection_methods": deepcopy(selection),
        "cv_profile": variant["cv"],
    }
    return result
