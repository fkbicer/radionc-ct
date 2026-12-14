"""Resumable, condition-level experiment matrix with immutable input identity."""
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import time
import traceback

import pandas as pd

from .experiment import load_inputs, run_experiment, run_record
from .model_names import MODEL_NAMES
from .variants import resolve_variant


def plan(cfg, experiments):
    jobs = []
    for cv in ("cv5", "cv10"):
        for variant in ("all_features", "correlation_only", "elastic_net_uncapped", "reference",
                        "lasso", "anova", "mutual_info", "mrmr", "tree", "shap", "pca",
                        "clinical_all", "clinical_lasso", "clinical_elastic_net", "prior"):
            base = resolve_variant(cfg, experiments, "reference" if variant == "prior" else variant, cv)
            sets = ["M0"] if variant == "prior" else (["M1"] if variant.startswith("clinical_") else ["M2", "M5", "M6"])
            for dataset in sets:
                for model in (["prior"] if dataset == "M0" else MODEL_NAMES):
                    one = deepcopy(base)
                    one["ladder"] = {dataset: cfg["ladder"][dataset]}
                    one["models"] = [model]
                    jobs.append((f"{cv}__{variant}__{dataset}__{model}", one))
    return jobs


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def run_batch(cfg, experiments, output, check_only=False):
    jobs = plan(cfg, experiments)
    X, y, icc, notes = load_inputs(cfg)
    print("\n".join(notes), flush=True)
    from .clinical import columns_for
    from .validation import make_outer_splits
    from .models import build_model
    for group in ("gtv", "periphery", "clin"):
        if not columns_for(X, [group]):
            raise ValueError(f"Missing input group: {group}")
    for k in (5, 10):
        make_outer_splits(X, y, k, 10, cfg["seed"])
    for model in MODEL_NAMES:
        build_model(model, cfg["seed"])
    import shap  # fail before starting hundreds of conditions if unavailable
    identity = hashlib.sha256()
    for data in (X.to_csv(), y.to_csv(), icc.to_csv() if icc is not None else "no ICC",
                 json.dumps(jobs, sort_keys=True, default=str),
                 json.dumps(run_record(cfg)["packages"], sort_keys=True)):
        identity.update(data.encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        identity.update(path.name.encode())
        identity.update(path.read_bytes())
    fingerprint = identity.hexdigest()
    print(f"Ready: {len(jobs)} conditions; {len(X)} patients; fingerprint {fingerprint[:12]}", flush=True)
    if check_only:
        return
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is already running this batch")
        manifest = root / "batch.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["fingerprint"] != fingerprint:
                raise ValueError("Data, code or settings changed. Use a new --output directory.")
        else:
            atomic_json(manifest, {"fingerprint": fingerprint, "record": run_record(cfg),
                                   "conditions": [key for key, _ in jobs]})
            X.assign(label=y).to_csv(root / "input_snapshot.csv")
        summaries = []
        failures = []
        for i, (key, one) in enumerate(jobs, 1):
            dest = root / "conditions" / key
            done = dest / "complete.json"
            print(f"[{i}/{len(jobs)}] {key}", flush=True)
            if not done.exists():
                dest.mkdir(parents=True, exist_ok=True)
                started = time.time()
                try:
                    with (dest / "progress.log").open("a") as log:
                        def emit(message):
                            print(message, flush=True)
                            log.write(message + "\n")
                            log.flush()
                        run_experiment(one, X, y, icc, out_dir=dest, log=emit)
                    metrics = pd.read_csv(dest / "metrics.csv")
                    if len(metrics) != 1:
                        raise ValueError("Expected one result per condition")
                    atomic_json(done, {"seconds": time.time()-started})
                except Exception:
                    (dest / "error.txt").write_text(traceback.format_exc())
                    failures.append(key)
                    print(f"FAILED: {key}; see error.txt", flush=True)
                    continue
            row = pd.read_csv(dest / "metrics.csv")
            row["condition"] = key
            row["seconds"] = json.loads(done.read_text())["seconds"]
            summaries.append(row)
            temp = root / "summary.tmp"
            pd.concat(summaries, ignore_index=True).to_csv(temp, index=False)
            temp.replace(root / "summary.csv")
        atomic_json(root / "failures.json", failures)
        if failures:
            raise RuntimeError(f"{len(failures)} conditions failed; rerun the same command to retry")
