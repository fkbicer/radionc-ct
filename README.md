# radionc-ct

Radiomics from treatment-planning CT, combined with clinical variables, to predict outcome in lung cancer. The pipeline is built and tested on the public TCIA Lung1 (NSCLC-Radiomics) stage III cohort (286 patients analysed, target: death within 2 years). The same pipeline is meant for hospital CT data, where the target becomes a three-class problem: no metastasis, oligometastatic, polymetastatic.

Raw patient images never enter git. Folders carry a study ID only (`P001`, `LUNG1-001`); no name, protocol number or birth date. Derived, pseudonymized feature tables may be versioned.

## Pipeline

1. **Extract** (`rad extract`): the largest CT series and its RTSTRUCT are read, HU converted, masks built for the tumor (GTV) and a 5 mm ring around it (ring excludes the GTV), then PyRadiomics computes 107 features per region (shape, firstorder, GLCM, GLRLM, GLSZM, NGTDM, GLDM; original image, 2 mm resampling, `binWidth=25`). Total: 214 features per patient. Settings live in `configs/default.yaml`.
2. **Dataset** (`rad dataset`): joins radiomics, 5 clinical variables (age, sex, T stage, N stage, histology; 9 columns) and the label `label_2yr`. Survival time, event and label are never used as features (`LeakageError`).
3. **Selection** (inside every training fold): missing-rate filter, near-constant filter, correlation clusters (|rho| > 0.9, keep one per cluster), then elastic net keeps at most 15 radiomic features. Clinical columns are imputed and scaled only.
4. **Models and validation** (`rad run`): by default logistic regression, linear SVM, random forest and XGBoost (ten models in the comparison variants, see below) on five feature sets (M0 baseline, M1 clinical, M2 GTV, M5 GTV + ring, M6 M5 + clinical). Repeated stratified nested cross-validation (5 folds x 10 repeats, inner 3 folds), split by patient. Bootstrap confidence intervals, paired bootstrap with Holm correction for set comparisons.

## Results (Lung1, stage III)

Two result sets exist. Both use fold-internal selection and tuning and patient-level splits.

**1. Reference run** (4 models, capped elastic net, 5 x 10 nested CV), mean out-of-fold AUC:

| Set | Logistic | SVM | Random forest | XGBoost |
|---|---|---|---|---|
| M0 baseline | 0.491 | | | |
| M1 clinical | 0.491 | 0.475 | 0.527 | 0.569 |
| M2 GTV | 0.579 | 0.581 | 0.583 | 0.574 |
| M5 GTV + ring | 0.595 | 0.596 | **0.606** | 0.582 |
| M6 M5 + clinical | 0.591 | 0.588 | **0.606** | 0.593 |

**2. Full comparison** (`results/comparison_v1/`, 722 conditions): 11 radiomic selection settings x 10 models x M2/M5/M6, clinical-only variants (M1), prior baseline (M0), each with 5-fold and 10-fold CV (10 repeats, 3 inner folds).

- Best: CatBoost on M5 (GTV + ring), correlation filter only (about 74 features kept), 10-fold: AUC 0.633 (95% CI 0.580-0.715). Median condition: 0.576; 136 of 722 conditions exceed 0.60.
- Clinical variables alone stay near chance (best 0.574). Adding the ring to the GTV helps modestly: M5 - M2 = +0.023 on average over 220 matched conditions (M5 higher in 86%). Adding clinical data to M5 does not help (M6 - M5 = -0.010).
- Boosted trees (CatBoost, XGBoost, LightGBM) and random forest are the strongest families. Selection method and 5- vs 10-fold change little (10-fold minus 5-fold: -0.001 on average); very small feature sets (LASSO, PCA) are worse.
- Most selected features in the reference chain: ring NGTDM Strength (98% of folds), ring first-order Maximum (90%), GTV GLDM Large Dependence Low Gray Level Emphasis (86%).
- Caveats: the best value is the maximum over 722 conditions (optimistic) and the top conditions lie within one CI width of each other; no independent validation; no permutation test; Lung1 has CT only (no PET), no treatment data and no periphery contour (the ring is derived). Results are exploratory.

Published files: `summary.csv` (one row per condition), `feature_selection.csv` (selection frequencies), `hyperparameters.csv`, `experiment_config.json` (settings, library versions, split fingerprints).

## Where things are

```text
data/
  raw/<id>/inbox/        incoming DICOM, untouched (git-ignored)
  features/              pseudonymized outputs (versioned)
    radiomics_wide.csv   one row per patient, 214 radiomic columns
    dataset.csv          radiomics + clinical + label (model input)
    audit.csv            status and problems of every patient
    per_patient/         per-patient feature rows
outputs/<timestamp>/     run results, git-ignored: metrics.csv, comparisons.csv,
                         selected_features.csv, oof_predictions.csv, report.html, run.json
lung1_stage3_cohort.csv  clinical table of the stage III cohort
results/comparison_v1/   published aggregated results of the 722-condition comparison
```

## Usage

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "numpy>=1.23,<2" wheel
pip install -r requirements.txt --no-build-isolation   # pyradiomics needs it
pip install -e .

python -m rad extract --workers 4      # DICOM -> features (resumable); check data/features/audit.csv
python -m rad dataset                  # clinical + label + radiomics -> data/features/dataset.csv
python -m rad select                   # what the selection chain keeps on all data (inspection only)
python -m rad run                      # model ladder x models, nested CV -> outputs/<timestamp>/
python -m rad explain --set M6 --model logreg   # coefficients / SHAP
python -m rad report                   # rebuild report.html of the last run
python -m rad quality --run outputs/<timestamp> # calibration tables, contour review images
python -c 'from rad.pdf_report import build_pdf; print(build_pdf("outputs/<timestamp>"))' # PDF report
pytest
```

`quality` writes calibration tables and contour overlays (GTV red, ring teal) into the run folder; images are derived from DICOM and stay out of git. `reviewed_visually` in `review.csv` stays `False` until an expert has checked them.

## Named experiments

`configs/experiments.yaml` defines named combinations of data sets, models,
selection profiles and CV profiles. The initial `reference` variant reproduces
the existing default run: M0/M1/M2/M5/M6, four models, capped elastic-net
selection, all clinical columns, and 5 outer folds × 10 repeats with 3 inner folds.
Numerical selection settings, paths and seeds come from `--config`.

```bash
python -m rad run --variant reference --show-config  # inspect settings; no data loading or training
python -m rad run --variant reference                # run the reference experiment
```

Plain `python -m rad run` keeps its existing behavior. Named variants cannot be
combined with `--models`, `--sets` or `--repeats`; edit the variant instead so its
name consistently describes the experiment. The resolved configuration and
variant metadata are saved by the existing `run.json` recorder.

Available variants also include `all_features`, `correlation_only`,
`elastic_net_uncapped`, and `lasso` for M2/M5/M6; `clinical_all`,
`clinical_lasso`, and `clinical_elastic_net` run M1 only.

`all_features` keeps every radiomic column: median imputation (zero for columns
entirely missing in training) and scaling only, with no missing-rate, constant,
ICC, correlation or coefficient filtering. The other radiomic variants share
the existing missing-rate, constant, optional ICC and correlation filters.
`correlation_only` ends there, while the others add coefficient selection.
Uncapped elastic net and LASSO have no feature-count cap. LASSO uses L1 only
(`l1_ratio=1`); both inherit `C` from `selection.enet.C`.
As in the reference selector, if every coefficient is zero, selection falls
back to the top `fallback_k` ANOVA F features. Thus these are regularized
selection methods with an explicit ANOVA fallback, not guaranteed pure L1/EN
selection on every fold. Clinical selection acts on encoded columns separately;
M6 variants continue to keep all clinical columns. All fitting happens inside
the training folds. EN/LASSO regularization settings remain fixed; alternative
selectors below tune their output dimension inside inner CV.

```bash
python -m rad run --variant all_features --show-config
python -m rad run --variant elastic_net_uncapped --show-config
python -m rad run --variant clinical_lasso --show-config
```

Additional selectors, new models, batch combinations and resume support will be
added in subsequent changes. Unsupported selectors/models and invalid profile
references are rejected before training.

## Notes

### Full resumable comparison

```bash
python -m rad batch --check-only
caffeinate -i .venv/bin/python -m rad batch --output outputs/comparison_v1
```

The second command is for macOS and runs 722 conditions on the existing joined
feature/clinical tables (no DICOM extraction). It includes all ten models for
the capped reference selector, three clinical variants, and two prior baselines.
Results are checkpointed per completed condition. Repeating the same command
skips completed conditions and retries incomplete/failed ones. An interrupted
condition starts again, not at its last fold. Keep the output directory intact.
Code, dependency, data or setting changes require a new output directory.
The process lock prevents simultaneous writers. `summary.csv` aggregates metrics;
each `conditions/<id>/` retains metrics, selected features, repeat-level OOF
predictions, fold parameters, split assignments and configuration. `batch.json`
records provenance; `input_snapshot.csv` preserves model inputs. Exceptions are
saved in `error.txt`; failed conditions are listed in `failures.json` on completion.
These outputs are git-ignored: keep a separate backup for report preparation.
Per-condition comparisons.csv may be empty because each condition contains one
set/model; paired comparisons will be generated from saved predictions later.

### CV comparison

Every named variant supports `--cv-profile cv5` (80/20) or `--cv-profile cv10`
(90/10). Both use ten repeats and three inner folds. `current` remains the
original five-fold profile. For example:

```bash
python -m rad run --variant all_features --cv-profile cv5 --show-config
python -m rad run --variant all_features --cv-profile cv10 --show-config
```

Remove `--show-config` to train. Models and feature sets share outer splits when
patient IDs/order, labels, seed and CV settings match. Each run saves
`cv_splits.csv` (one test assignment per patient per repeat) and its SHA-256 in
`run.json`. The training group is the complement of that fold's test patients.
Changing cohort or patient order requires a new comparison; verify split hashes
before pairing runs. Five-fold and ten-fold results have different splits and
should be reported separately. Duplicate patient IDs and insufficient per-class
counts are rejected. This stage does not launch the full experiment matrix.

### Model comparison

Comparison variants now use ten models: `logreg`, `svm` (linear), `rf`,
`xgboost`, `svm_rbf`, `knn`, `lda` (shrinkage LDA), `mlp`, `lightgbm`,
and `catboost`. `reference` and the default plain run retain the original four.
Install the optional comparison dependencies with `pip install -e '.[comparison]'`.
Missing optional models fail explicitly rather than silently disappearing.
Each model has a small inner-CV grid. MLP uses small hidden layers and L2
regularization with the LBFGS solver; CatBoost receives the same encoded numeric
clinical columns as the other models. These grids have different sizes, so
training cost differs. All comparisons use the same outer patient splits.


Alternative variants: `anova`, `mutual_info`, `mrmr`, `tree`, `shap`, `pca`.
They share the reference cleaning/ICC/correlation preprocessing and keep clinical
columns. The output dimension (5/15/30, clipped to available features and, for
PCA, training sample count) is selected jointly with model settings inside inner
CV. PCA outputs components, not original feature names. `mrmr` specifically uses
target mutual information minus mean absolute Spearman redundancy; it is not
an implementation of pairwise-MI mRMR. Tree selection uses a fixed 100-tree,
depth-5 random forest. SHAP ranks mean absolute training-fold TreeSHAP values
from that same selector forest, independently of the downstream classifier.
SHAP requires the optional `shap` package (`pip install shap`).


- Contours are rasterised by pixel centre (the old PIL polygon fill inflated volumes by about 9%).
- Missing CT slices are interpolated from neighbours (`dicom.missing_slice`) and counted in `audit.csv`.
- Wavelet and LoG features are off by default (enable in `configs/default.yaml`) and were not part of the results above.
- Tests cover HU conversion, geometry, phantom volume, ring thickness, ID audit, ROI matching, label rules, leakage guard and table joins. PyRadiomics phantom tests need `pyradiomics` and `SimpleITK`. DICOM reading should still be checked on real data.
