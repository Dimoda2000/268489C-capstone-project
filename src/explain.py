"""Explainability: SHAP (global + per-country), logistic-regression coefficients, LIME cases."""
import matplotlib

matplotlib.use("Agg")
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import config as C
from .feature_engineering import pretty
from .models import MODEL_NAMES, TREE_MODELS
from .predict import load_bundle
from .target import build_dataset

warnings.filterwarnings("ignore")


def transformed(pipe, X: pd.DataFrame) -> pd.DataFrame:
    pre = pipe.named_steps["pre"]
    Z = pre.transform(X)
    names = [n.replace("missingindicator_", "missing: ") for n in pre.get_feature_names_out()]
    return pd.DataFrame(Z, columns=names, index=X.index)


def shap_values(model_key: str, pipe, Z: pd.DataFrame, background: pd.DataFrame):
    """SHAP values for the HIGH RISK class.
    Tree models: exact TreeExplainer (log-odds for boosting, probability for forests).
    Logistic regression: LinearExplainer (log-odds).
    SVM / MLP / stacking: model-agnostic PermutationExplainer on P(HIGH RISK)."""
    clf = pipe.named_steps["clf"]
    if model_key == "logreg":
        ex = shap.LinearExplainer(clf, background)
        vals, base = ex.shap_values(Z), ex.expected_value
    elif model_key in TREE_MODELS:
        ex = shap.TreeExplainer(clf)
        vals, base = ex.shap_values(Z), ex.expected_value
        if isinstance(vals, list):
            vals, base = vals[1], np.atleast_1d(base)[-1]
        elif np.ndim(vals) == 3:
            vals, base = vals[:, :, 1], np.atleast_1d(base)[-1]
    else:
        f = lambda X: clf.predict_proba(np.asarray(X))[:, 1]
        masker = shap.maskers.Independent(background.values, max_samples=100)
        ex = shap.PermutationExplainer(f, masker, seed=C.SEED)
        out = ex(Z.values, max_evals=2 * Z.shape[1] + 1, silent=True)
        vals, base = out.values, np.atleast_1d(out.base_values)[0]
    return np.asarray(vals), float(np.atleast_1d(base)[0])


def explain_service(ds: pd.DataFrame, service: str):
    b = load_bundle(service)
    key = b["selected"]
    info = b["models"][key]
    pipe, feats = info["pipeline"], info["features"]
    label = b["label"]
    lab = ds[ds[label].notna()]
    Zl = transformed(pipe, lab[feats])
    bg = Zl.sample(min(300, len(Zl)), random_state=C.SEED)

    # ---- global explanation on all labelled rows
    Zg = Zl if key in TREE_MODELS or key == "logreg" else Zl.sample(min(400, len(Zl)), random_state=C.SEED)
    sv, base = shap_values(key, pipe, Zg, bg)
    imp = pd.DataFrame({"feature": Zg.columns, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["label"] = imp["feature"].map(pretty)
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(C.REPORTS_DIR / f"shap_global_{service}.csv", index=False)

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top["label"], top["mean_abs_shap"], color="#3b6ea5")
    ax.set(title=f"{service.upper()}: mean |SHAP| ({MODEL_NAMES[key]})", xlabel="mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / f"shap_bar_{service}.png", dpi=130)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(sv, Zg.rename(columns=pretty), max_display=20, show=False)
    plt.title(f"{service.upper()}: SHAP beeswarm ({MODEL_NAMES[key]})")
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / f"shap_beeswarm_{service}.png", dpi=130)
    plt.close("all")

    # ---- per-country explanation for the 2024 -> 2030 outlook
    cur = ds[(ds["origin"] == C.DEPLOY_ORIGIN) & (ds[f"{service}_basic"] < C.TARGET_LEVEL)]
    Zc = transformed(pipe, cur[feats])
    svc, _ = shap_values(key, pipe, Zc, bg)
    local = pd.DataFrame(svc, columns=Zc.columns, index=pd.Index(cur["iso3"].tolist()))
    local.to_parquet(C.DATA_PROCESSED / f"shap_2024_{service}.parquet")
    Zc.set_axis(pd.Index(cur["iso3"].tolist())).to_parquet(C.DATA_PROCESSED / f"features_2024_{service}.parquet")
    joblib.dump({"base_value": base, "model": key}, C.DATA_PROCESSED / f"shap_meta_{service}.joblib")

    # ---- logistic regression coefficients (standardised inputs) as an interpretable cross-check
    lr = b["models"]["logreg"]["pipeline"]
    names = transformed(lr, lab[feats].head(1)).columns
    coef = pd.DataFrame({"feature": names, "label": [pretty(n) for n in names],
                         "coef_std": lr.named_steps["clf"].coef_[0]})
    coef["odds_ratio_per_sd"] = np.exp(coef["coef_std"])
    coef.reindex(coef["coef_std"].abs().sort_values(ascending=False).index) \
        .to_csv(C.REPORTS_DIR / f"logreg_coefficients_{service}.csv", index=False)

    # ---- LIME case studies: Sri Lanka + one false negative + one false positive from the test set
    lime_rows = []
    explainer = LimeTabularExplainer(Zl.values, feature_names=[pretty(c) for c in Zl.columns],
                                     class_names=["LOW", "HIGH"], discretize_continuous=True,
                                     random_state=C.SEED)
    clf = pipe.named_steps["clf"]
    cases = []
    if "LKA" in set(cur["iso3"]):
        cases.append(("Sri Lanka 2024 outlook", Zc.values[list(cur["iso3"]).index("LKA")]))
    tp = pd.read_csv(C.REPORTS_DIR / f"test_predictions_{service}.csv")
    test_rows = ds[ds["origin"].isin(C.TEST_ORIGINS) & ds[label].notna()]
    for kind, q in [("false negative", "actual == 1 and model_pred == 0"),
                    ("false positive", "actual == 0 and model_pred == 1")]:
        hit = tp.query(q)
        if len(hit):
            r = hit.iloc[0]
            row = test_rows[(test_rows["iso3"] == r["iso3"]) & (test_rows["origin"] == r["origin"])]
            cases.append((f"{kind}: {r['country']} ({int(r['origin'])})", transformed(pipe, row[feats]).values[0]))
    for title, x in cases:
        exp = explainer.explain_instance(x, clf.predict_proba, num_features=8)
        for feat, w in exp.as_list():
            lime_rows.append({"case": title, "condition": feat, "weight": w})
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(8, 4)
        plt.title(f"LIME - {service.upper()} - {title}")
        plt.tight_layout()
        safe = "".join(ch if ch.isalnum() else "_" for ch in title)[:40]
        fig.savefig(C.FIGURES_DIR / f"lime_{service}_{safe}.png", dpi=120)
        plt.close(fig)
    pd.DataFrame(lime_rows).to_csv(C.REPORTS_DIR / f"lime_cases_{service}.csv", index=False)
    return imp


def main():
    ds = build_dataset()
    for s in C.SERVICES:
        imp = explain_service(ds, s)
        print(s, imp.head(10)[["label", "mean_abs_shap"]].to_string(index=False))


if __name__ == "__main__":
    main()
