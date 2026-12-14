"""Training-fold selectors with a tunable output dimension."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif


class AlternativeSelector(BaseEstimator, TransformerMixin):
    def __init__(self, method="anova", k=15, seed=0):
        self.method = method
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        if X.shape[1] == 0:
            raise ValueError("No radiomic features survived preprocessing")
        k = min(self.k, X.shape[1])
        if self.method == "pca":
            self.pca_ = PCA(n_components=min(k, len(X)), svd_solver="full").fit(X)
            self.columns_ = [f"rad_pca__PC{i+1}" for i in range(self.pca_.n_components_)]
            return self
        if self.method == "anova":
            scores = f_classif(X, y)[0]
        elif self.method in ("mutual_info", "mrmr"):
            scores = mutual_info_classif(X, y, random_state=self.seed)
        elif self.method in ("tree", "shap"):
            model = RandomForestClassifier(n_estimators=100, max_depth=5,
                class_weight="balanced", random_state=self.seed, n_jobs=1).fit(X, y)
            if self.method == "tree":
                scores = model.feature_importances_
            else:
                try:
                    import shap
                except ImportError as exc:
                    raise ImportError("SHAP selection requires the optional package: pip install shap") from exc
                values = shap.TreeExplainer(model).shap_values(X)
                if isinstance(values, list):
                    scores = np.abs(np.stack(values)).mean(axis=(0, 1))
                else:
                    values = np.asarray(values)
                    scores = np.abs(values).mean(axis=(0, 2) if values.ndim == 3 else 0)
        else:
            raise ValueError(f"Unknown selector: {self.method}")
        scores = np.nan_to_num(scores, nan=0.0)
        if self.method == "mrmr":
            # Explicit relevance-minus-redundancy variant: MI with target,
            # mean absolute Spearman correlation with already selected features.
            corr = np.nan_to_num(X.corr(method="spearman").abs().to_numpy())
            chosen = []
            for _ in range(k):
                merit = scores.copy() - (corr[:, chosen].mean(axis=1) if chosen else 0)
                merit[chosen] = -np.inf
                chosen.append(int(np.argmax(merit)))
        else:
            chosen = np.argsort(-scores, kind="stable")[:k]
        self.columns_ = list(X.columns[sorted(chosen)])
        return self

    def transform(self, X):
        if self.method == "pca":
            return pd.DataFrame(self.pca_.transform(X), index=X.index, columns=self.columns_)
        return X[self.columns_]
