"""Model zoo: estimators, hyper-parameter search spaces and a weighted stacking ensemble."""
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import config as C
from .feature_engineering import CONTEXT_CAT

MODEL_NAMES = {
    "logreg": "Logistic Regression",
    "svm": "SVM (RBF)",
    "mlp": "Neural network (MLP)",
    "rf": "Random Forest",
    "et": "Extra Trees",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
    "cat": "CatBoost",
    "stack": "Stacking ensemble",
}
TREE_MODELS = {"rf", "et", "xgb", "lgbm", "cat"}
SCALED_MODELS = {"logreg", "svm", "mlp", "stack"}   # distance / gradient based models need scaling
STACK_BASES = ["rf", "et", "xgb", "lgbm", "cat", "svm", "mlp"]


def make_model(name: str, pos_weight: float = 1.0):
    """pos_weight=1 -> no class re-weighting (off-track label, mildly imbalanced).
    pos_weight>1 -> balanced weighting (slowdown label, 7.7% positives)."""
    balanced = pos_weight != 1.0
    cw = "balanced" if balanced else None
    s = C.SEED
    if name == "logreg":
        return LogisticRegression(max_iter=5000, class_weight=cw, random_state=s)
    if name == "svm":
        return SVC(kernel="rbf", probability=True, class_weight=cw, random_state=s)
    if name == "mlp":
        return MLPClassifier(max_iter=800, random_state=s)
    if name == "rf":
        return RandomForestClassifier(class_weight="balanced_subsample" if balanced else None, n_jobs=-1, random_state=s)
    if name == "et":
        return ExtraTreesClassifier(class_weight="balanced_subsample" if balanced else None, n_jobs=-1, random_state=s)
    if name == "xgb":
        return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=-1,
                             scale_pos_weight=pos_weight, random_state=s, verbosity=0)
    if name == "lgbm":
        return LGBMClassifier(subsample_freq=1, scale_pos_weight=pos_weight, random_state=s, n_jobs=-1, verbose=-1)
    if name == "cat":
        return CatBoostClassifier(scale_pos_weight=pos_weight, random_seed=s, verbose=0,
                                  thread_count=-1, allow_writing_files=False)
    raise ValueError(name)


PARAM_SPACE = {
    "logreg": {"clf__C": loguniform(1e-3, 1e2)},
    "svm": {"clf__C": loguniform(0.1, 100), "clf__gamma": loguniform(1e-4, 1e-1)},
    "mlp": {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
            "clf__alpha": loguniform(1e-5, 1e-1), "clf__learning_rate_init": loguniform(1e-4, 1e-2)},
    "rf": {"clf__n_estimators": randint(200, 600), "clf__max_depth": [3, 5, 8, 12, None],
           "clf__min_samples_split": [2, 5, 10, 20], "clf__min_samples_leaf": [1, 3, 5, 10, 20],
           "clf__max_features": ["sqrt", 0.3, 0.5]},
    "et": {"clf__n_estimators": randint(200, 600), "clf__max_depth": [5, 8, 12, 20, None],
           "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": ["sqrt", 0.3, 0.5, 0.8]},
    "xgb": {"clf__n_estimators": randint(100, 600), "clf__max_depth": randint(2, 7),
            "clf__learning_rate": loguniform(0.01, 0.3), "clf__subsample": uniform(0.6, 0.4),
            "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": [1, 3, 5, 10]},
    "lgbm": {"clf__n_estimators": randint(100, 800), "clf__learning_rate": loguniform(0.01, 0.2),
             "clf__num_leaves": randint(7, 63), "clf__min_child_samples": randint(5, 50),
             "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
             "clf__reg_lambda": loguniform(1e-3, 10)},
    "cat": {"clf__iterations": randint(200, 800), "clf__depth": randint(3, 8),
            "clf__learning_rate": loguniform(0.01, 0.2), "clf__l2_leaf_reg": uniform(1, 9)},
}
N_ITER = {"logreg": 15, "svm": 15, "mlp": 10, "rf": 20, "et": 20, "xgb": 20, "lgbm": 20, "cat": 10}


class WeightedStacking(BaseEstimator, ClassifierMixin):
    """Stacking with sample-weight support: out-of-fold probabilities of the base models
    feed a logistic-regression meta-learner; bases are then refit on all training rows."""

    def __init__(self, base_estimators=None, n_splits=5, random_state=C.SEED):
        self.base_estimators = base_estimators
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X), np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        oof = np.zeros((len(y), len(self.base_estimators)))
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, va in skf.split(X, y):
            for j, (_, est) in enumerate(self.base_estimators):
                m = clone(est).fit(X[tr], y[tr], sample_weight=w[tr])
                oof[va, j] = m.predict_proba(X[va])[:, 1]
        self.meta_ = LogisticRegression(max_iter=5000, random_state=self.random_state)
        self.meta_.fit(self._logit(oof), y, sample_weight=w)
        self.fitted_ = [(n, clone(est).fit(X, y, sample_weight=w)) for n, est in self.base_estimators]
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def predict_proba(self, X):
        X = np.asarray(X)
        base = np.column_stack([m.predict_proba(X)[:, 1] for _, m in self.fitted_])
        return self.meta_.predict_proba(self._logit(base))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_pipeline(name: str, features: list, pos_weight: float = 1.0, stack_bases=None) -> Pipeline:
    num = [f for f in features if f not in CONTEXT_CAT]
    cat = [f for f in features if f in CONTEXT_CAT]
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if name in SCALED_MODELS:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), num)]
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    clf = WeightedStacking(stack_bases) if name == "stack" else make_model(name, pos_weight)
    return Pipeline([("pre", pre), ("clf", clf)])


def recency_weights(origins, half_life=C.RECENCY_HALF_LIFE) -> np.ndarray:
    """Exponential recency weights: the most recent training origin gets weight 1 and
    weight halves every `half_life` years (drift mitigation, chosen on validation)."""
    origins = np.asarray(origins)
    if half_life is None:
        return np.ones(len(origins))
    return 0.5 ** ((origins.max() - origins) / half_life)
