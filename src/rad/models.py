"""The classifiers of the comparison (report 4.7) and a prior-only baseline.

Logistic regression, a linear SVM, a random forest and XGBoost.

``build_model`` returns ``(estimator, grid)``. Grids are small on purpose: with a
few hundred patients a big search overfits the inner loop.
"""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from .selection import make_enet_logreg

from .model_names import MODEL_NAMES


def build_model(name, seed=0):
    if name == "svm_rbf":
        base = SVC(kernel="rbf", class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(base, method="sigmoid", cv=3, ensemble=False), {
            "estimator__C": [0.1, 1.0, 10.0], "estimator__gamma": ["scale", 0.01],
        }
    if name == "knn":
        return KNeighborsClassifier(n_jobs=1), {
            "n_neighbors": [3, 7, 15], "weights": ["uniform", "distance"],
        }
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr"), {
            "shrinkage": ["auto", 0.1, 0.5, 0.9],
        }
    if name == "mlp":
        return MLPClassifier(solver="lbfgs", max_iter=2000, max_fun=30000,
                             random_state=seed), {
            "hidden_layer_sizes": [(16,), (32,), (16, 8)], "alpha": [0.1, 1.0],
        }
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("LightGBM requires: pip install lightgbm") from exc
        return LGBMClassifier(n_estimators=150, reg_lambda=5.0, class_weight="balanced",
                              n_jobs=1, random_state=seed, verbosity=-1,
                              deterministic=True, force_col_wise=True), {
            "num_leaves": [7, 15], "learning_rate": [0.03, 0.1],
        }
    if name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("CatBoost requires: pip install catboost") from exc
        return CatBoostClassifier(iterations=150, l2_leaf_reg=5.0,
            auto_class_weights="Balanced", thread_count=1, random_seed=seed,
            verbose=False, allow_writing_files=False), {
            "depth": [3, 5], "learning_rate": [0.03, 0.1],
        }
    if name == "logreg":
        return make_enet_logreg(C=0.1, l1_ratio=0.5, seed=seed), {
            "C": [0.01, 0.1, 1.0],
            "l1_ratio": [0.2, 0.5, 0.8],
        }
    if name == "svm":
        # SVC(probability=True) is deprecated (scikit-learn 1.9); calibrate explicitly instead.
        base = SVC(kernel="linear", class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(base, method="sigmoid", cv=3, ensemble=False), {
            "estimator__C": [0.01, 0.1, 1.0],
        }
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", n_jobs=1, random_state=seed
        ), {"max_depth": [3, 5], "min_samples_leaf": [3, 8]}
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is required for the 'xgboost' model (pip install xgboost)") from exc
        return XGBClassifier(
            n_estimators=200, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
            eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=seed, verbosity=0,
        ), {"max_depth": [2, 3], "learning_rate": [0.03, 0.1]}
    if name == "prior":
        return DummyClassifier(strategy="prior"), {}
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
