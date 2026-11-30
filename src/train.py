"""Model training and all experiments.

Protocol per service (water, sanitation):
  1. Tune hyper-parameters on TRAIN origins, scored on VAL origins (PredefinedSplit, log-loss).
     Log-loss is used instead of ROC-AUC because validation ROC-AUC saturates (~0.98-0.99 for
     almost every configuration) and cannot separate models or settings.
  2. Fit on TRAIN (recency-weighted) -> choose the decision threshold on VAL (max F1).
  3. Refit on TRAIN+VAL -> evaluate once on TEST origins (full test set + borderline subset).
  4. Repeat for every feature group (ablation A-D) and every model in src/models.py.
  5. Compare with B0 (majority) and B1 (JMP trend rule) on identical rows.
  6. Country-holdout GroupKFold and rolling-origin CV as robustness checks.
  7. Final model = lowest validation log-loss on the full feature set, refit on all labelled data.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold, PredefinedSplit, RandomizedSearchCV

from . import config as C
from . import evaluate as E
from .feature_engineering import feature_groups
from .models import (MODEL_NAMES, N_ITER, PARAM_SPACE, STACK_BASES, make_model, make_pipeline,
                     recency_weights)
from .target import borderline, build_dataset, rule_baseline

warnings.filterwarnings("ignore")

BASE_MODELS = [m for m in MODEL_NAMES if m != "stack"]
SLOWDOWN_MODELS = ["logreg", "rf", "et", "xgb", "lgbm", "cat"]


def split(d: pd.DataFrame):
    return (d[d["origin"].isin(C.TRAIN_ORIGINS)], d[d["origin"].isin(C.VAL_ORIGINS)],
            d[d["origin"].isin(C.TEST_ORIGINS)])


def _strip(params: dict) -> dict:
    return {k.replace("clf__", ""): (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}


def build(name, features, params, tuned_bases=None):
    """Pipeline for `name` with tuned params; the stack is assembled from tuned base models."""
    if name == "stack":
        bases = [(b, make_model(b).set_params(**_strip(tuned_bases[b]))) for b in STACK_BASES]
        return make_pipeline("stack", features, stack_bases=bases)
    return make_pipeline(name, features).set_params(**params)


def fit(pipe, d, features, label):
    pipe.fit(d[features], d[label].astype(int), clf__sample_weight=recency_weights(d["origin"].values))
    return pipe


def tune(name, features, tr, va, label):
    if name not in PARAM_SPACE:
        return {}
    both = pd.concat([tr, va])
    fold = np.r_[np.full(len(tr), -1), np.zeros(len(va))]
    w = np.r_[recency_weights(tr["origin"].values), np.ones(len(va))]  # val weights unused (never fitted on)
    search = RandomizedSearchCV(make_pipeline(name, features), PARAM_SPACE[name], n_iter=N_ITER[name],
                                scoring="neg_log_loss", cv=PredefinedSplit(fold), random_state=C.SEED,
                                refit=False, n_jobs=1, error_score="raise")
    search.fit(both[features], both[label].astype(int), clf__sample_weight=w)
    return search.best_params_


def run_temporal(name, features, d, label, tuned_bases=None):
    """Steps 1-3 of the protocol for one model and feature set."""
    tr, va, te = split(d)
    params = tune(name, features, tr, va, label)
    m = fit(build(name, features, params, tuned_bases), tr, features, label)
    p_val = m.predict_proba(va[features])[:, 1]
    y_val = va[label].astype(int).values
    thr = E.best_threshold(y_val, p_val)
    m_final = fit(build(name, features, params, tuned_bases), pd.concat([tr, va]), features, label)
    p_test = m_final.predict_proba(te[features])[:, 1]
    return {"params": params, "val_logloss": log_loss(y_val, np.clip(p_val, 1e-6, 1 - 1e-6)),
            "val_acc": accuracy_score(y_val, p_val >= thr), "threshold": thr, "p_test": p_test}


def _row(service, group, model, subset, m, extra=None):
    r = {"service": service, "feature_set": group, "model": model, "subset": subset}
    r.update({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    if extra:
        r.update(extra)
    return r


def run_service(ds: pd.DataFrame, service: str):
    label = C.LABELS[service]
    d = ds[ds[label].notna()].copy()
    tr, va, te = split(d)
    y = te[label].astype(int).values
    bl = borderline(te, service).values
    subsets = {"all": np.ones(len(te), bool), "borderline": bl}
    rows, store = [], {}

    # baselines on identical rows
    maj = int(tr[label].mean() >= 0.5)
    rule = rule_baseline(te, service).values
    rule_score = (te[f"{service}_required_rate"] - te[f"{service}_rate_5y"]).values
    rule_val_acc = accuracy_score(va[label].astype(int), rule_baseline(va, service).values)
    for sub, mask in subsets.items():
        rows.append(_row(service, "-", "B0 Majority", sub,
                         E.metrics(y[mask], np.full(mask.sum(), tr[label].mean()), pred=np.full(mask.sum(), maj))))
        rows.append(_row(service, "-", "B1 JMP trend rule", sub,
                         E.metrics(y[mask], rule_score[mask], pred=rule[mask], is_probability=False),
                         {"val_acc": round(rule_val_acc, 4)}))

    for gname, feats in feature_groups(service).items():
        for mname in BASE_MODELS + ["stack"]:
            print(f"  [{service}] {gname:16s} {mname}", flush=True)
            bases = {b: store[(gname, b)]["params"] for b in STACK_BASES} if mname == "stack" else None
            res = run_temporal(mname, feats, d, label, bases)
            pred = (res["p_test"] >= res["threshold"]).astype(int)
            for sub, mask in subsets.items():
                rows.append(_row(service, gname, MODEL_NAMES[mname], sub,
                                 E.metrics(y[mask], res["p_test"][mask], pred=pred[mask]),
                                 {"threshold": res["threshold"], "val_logloss": round(res["val_logloss"], 4),
                                  "val_acc": round(res["val_acc"], 4)}))
            store[(gname, mname)] = res

    # model selection on VALIDATION only: lowest validation log-loss, full feature set
    all_models = BASE_MODELS + ["stack"]
    best = min(all_models, key=lambda m: store[("D_full", m)]["val_logloss"])

    # every full-feature model vs the rule: country-cluster bootstrap + McNemar
    sig = []
    for m in all_models:
        r = store[("D_full", m)]
        pm = (r["p_test"] >= r["threshold"]).astype(int)
        for sub, mask in subsets.items():
            mc = E.mcnemar_test(y[mask], pm[mask], rule[mask])
            f1d = E.cluster_bootstrap_ci(y[mask], pm[mask], rule[mask], te["iso3"].values[mask], f1_score, n_boot=1000)
            accd = E.cluster_bootstrap_ci(y[mask], pm[mask], rule[mask], te["iso3"].values[mask], accuracy_score, n_boot=1000)
            sig.append({"service": service, "subset": sub, "model": MODEL_NAMES[m], "selected": m == best,
                        "delta_f1_vs_rule": round(f1d[0], 4), "f1_ci_low": round(f1d[1], 4), "f1_ci_high": round(f1d[2], 4),
                        "delta_acc_vs_rule": round(accd[0], 4), "acc_ci_low": round(accd[1], 4),
                        "acc_ci_high": round(accd[2], 4), **mc})

    # figures: rule + the four models with the best validation log-loss
    top = sorted(all_models, key=lambda m: store[("D_full", m)]["val_logloss"])[:4]
    probs = {MODEL_NAMES[m]: store[("D_full", m)]["p_test"] for m in top}
    probs["B1 JMP trend rule (score)"] = rule_score
    E.plot_curves(y, probs, f"{service.upper()} off-track - test origins {C.TEST_ORIGINS}", f"curves_{service}.png")
    preds = {"B1 rule": rule}
    preds.update({MODEL_NAMES[m]: (store[("D_full", m)]["p_test"] >= store[("D_full", m)]["threshold"]).astype(int)
                  for m in top})
    E.plot_confusions(y, preds, f"{service.upper()} off-track - confusion matrices (test)", f"confusion_{service}.png")

    # error analysis table for the selected model
    b = store[("D_full", best)]
    err = te[["iso3", "country", "region", "income_group", "origin", f"{service}_basic",
              f"{service}_rate_5y", f"{service}_required_rate"]].copy()
    err["actual"] = y
    err["rule_pred"] = rule
    err["model_prob"] = b["p_test"]
    err["model_pred"] = (b["p_test"] >= b["threshold"]).astype(int)
    err["borderline"] = bl
    err.to_csv(C.REPORTS_DIR / f"test_predictions_{service}.csv", index=False)
    return rows, sig, store, best


def _tuned_bases(store):
    return {b: store[("D_full", b)]["params"] for b in STACK_BASES}


def country_cv(ds, service, store, n_splits=5):
    """Country-holdout evaluation on all labelled origins with the tuned parameters."""
    label = C.LABELS[service]
    d = ds[ds[label].notna()].reset_index(drop=True)
    feats = feature_groups(service)["D_full"]
    rows = []
    for fold, (tri, tei) in enumerate(GroupKFold(n_splits=n_splits).split(d, d[label], d["iso3"])):
        trd, ted = d.iloc[tri], d.iloc[tei]
        y = ted[label].astype(int).values
        rows.append({"service": service, "fold": fold, "model": "B1 JMP trend rule",
                     **E.metrics(y, (ted[f"{service}_required_rate"] - ted[f"{service}_rate_5y"]).values,
                                 pred=rule_baseline(ted, service).values, is_probability=False)})
        for m in BASE_MODELS + ["stack"]:
            res = store[("D_full", m)]
            pipe = fit(build(m, feats, res["params"], _tuned_bases(store)), trd, feats, label)
            p = pipe.predict_proba(ted[feats])[:, 1]
            rows.append({"service": service, "fold": fold, "model": MODEL_NAMES[m],
                         **E.metrics(y, p, thr=res["threshold"])})
    return pd.DataFrame(rows)


def rolling_origin(ds, service, store, best):
    """For each evaluation origin T, train on all origins <= T - H (embargo) and test on T."""
    label = C.LABELS[service]
    d = ds[ds[label].notna()]
    feats = feature_groups(service)["D_full"]
    res = store[("D_full", best)]
    rows = []
    for T in range(2005 + C.HORIZON, C.LAST_YEAR - C.HORIZON + 1):
        trd = d[d["origin"] <= T - C.HORIZON]
        ted = d[d["origin"] == T]
        y = ted[label].astype(int).values
        pipe = fit(build(best, feats, res["params"], _tuned_bases(store)), trd, feats, label)
        mm = E.metrics(y, pipe.predict_proba(ted[feats])[:, 1], thr=res["threshold"])
        rr = E.metrics(y, (ted[f"{service}_required_rate"] - ted[f"{service}_rate_5y"]).values,
                       pred=rule_baseline(ted, service).values, is_probability=False)
        rows.append({"service": service, "eval_origin": T, "train_rows": len(trd), "test_rows": len(ted),
                     "model": MODEL_NAMES[best], "model_acc": mm["accuracy"], "model_f1": mm["f1"],
                     "model_auc": mm["roc_auc"], "rule_acc": rr["accuracy"], "rule_f1": rr["f1"],
                     "rule_auc": rr["roc_auc"]})
    return pd.DataFrame(rows)


def slowdown_experiment(ds):
    """Extension: will sanitation progress slow sharply in the next 6 years?
    The positive rate shifts strongly over time (2.8% of train origins vs 20.5% of test
    origins), so the primary evaluation is country-grouped CV over all origins with nested
    tuning; the temporal split is reported as a stress test. Balanced class weights are used
    (7.7% positives); no recency weighting."""
    label = C.LABELS["slowdown"]
    d = ds[ds[label].notna()].reset_index(drop=True)
    feats = feature_groups("san")["D_full"]
    y_all = d[label].astype(int).values
    oof = {m: np.zeros(len(d)) for m in SLOWDOWN_MODELS}
    for tri, tei in GroupKFold(n_splits=5).split(d, y_all, d["iso3"]):
        trd = d.iloc[tri]
        pos_w = (1 - trd[label].mean()) / trd[label].mean()
        for m in SLOWDOWN_MODELS:
            search = RandomizedSearchCV(make_pipeline(m, feats, pos_w), PARAM_SPACE[m], n_iter=8,
                                        scoring="average_precision", cv=GroupKFold(n_splits=3),
                                        random_state=C.SEED, n_jobs=1)
            search.fit(trd[feats], trd[label].astype(int), groups=trd["iso3"])
            oof[m][tei] = search.predict_proba(d.iloc[tei][feats])[:, 1]
    rows = [{"evaluation": "country CV (nested)", "model": "B0 Majority (never slows)",
             **E.metrics(y_all, np.full(len(d), y_all.mean()), pred=np.zeros(len(d)))},
            {"evaluation": "country CV (nested)", "model": "B1 rule: recent deceleration",
             **E.metrics(y_all, -d["san_accel"].fillna(0).values, pred=(d["san_accel"] < 0).astype(int).values,
                         is_probability=False)}]
    for m in SLOWDOWN_MODELS:
        thr = E.best_threshold(y_all, oof[m])  # optimistic (chosen on OOF); PR-AUC / ROC-AUC are threshold-free
        rows.append({"evaluation": "country CV (nested)", "model": MODEL_NAMES[m], "threshold": thr,
                     **E.metrics(y_all, oof[m], thr=thr)})
    E.plot_curves(y_all, {MODEL_NAMES[m]: oof[m] for m in SLOWDOWN_MODELS} |
                  {"B1 deceleration score": -d["san_accel"].fillna(0).values},
                  "Sanitation slowdown - country-grouped CV (out-of-fold)", "curves_slowdown.png")

    tr, va, te = split(d)
    trva = pd.concat([tr, va])
    y = te[label].astype(int).values
    pos_w = (1 - trva[label].mean()) / trva[label].mean()
    for m in SLOWDOWN_MODELS:
        pipe = make_pipeline(m, feats, pos_w).fit(trva[feats], trva[label].astype(int))
        rows.append({"evaluation": "temporal (train 2005-10, test 2016-18)", "model": MODEL_NAMES[m],
                     **E.metrics(y, pipe.predict_proba(te[feats])[:, 1], thr=0.5)})
    rows.append({"evaluation": "temporal (train 2005-10, test 2016-18)", "model": "B1 rule: recent deceleration",
                 **E.metrics(y, -te["san_accel"].fillna(0).values, pred=(te["san_accel"] < 0).astype(int).values,
                             is_probability=False)})
    return pd.DataFrame(rows)


def fit_final(ds, service, store, best):
    """Refit every model on all labelled origins (2005-2018) for deployment."""
    label = C.LABELS[service]
    d = ds[ds[label].notna()]
    feats = feature_groups(service)["D_full"]
    out = {}
    for m in BASE_MODELS + ["stack"]:
        res = store[("D_full", m)]
        pipe = fit(build(m, feats, res["params"], _tuned_bases(store)), d, feats, label)
        out[m] = {"pipeline": pipe, "features": feats, "threshold": res["threshold"],
                  "params": _strip(res["params"]) if m != "stack" else {"bases": STACK_BASES, "meta": "LogisticRegression"}}
    bundle = {"service": service, "selected": best, "models": out, "label": label, "horizon": C.HORIZON,
              "target_level": C.TARGET_LEVEL, "recency_half_life": C.RECENCY_HALF_LIFE,
              "trained_on_origins": sorted(d["origin"].unique().tolist())}
    joblib.dump(bundle, C.MODELS_DIR / f"{service}_models.joblib")
    return bundle


def main():
    ds = build_dataset()
    all_rows, all_sig, cv_rows, roll_rows, selection = [], [], [], [], {}
    for s in C.SERVICES:
        print(f"== {s}", flush=True)
        rows, sig, store, best = run_service(ds, s)
        all_rows += rows
        all_sig += sig
        print(f"  [{s}] country CV / rolling origin / final fit", flush=True)
        cv_rows.append(country_cv(ds, s, store))
        roll_rows.append(rolling_origin(ds, s, store, best))
        bundle = fit_final(ds, s, store, best)
        selection[s] = {"selected_model": MODEL_NAMES[best],
                        "selection_criterion": "lowest validation log-loss (full feature set)",
                        "val_logloss": {MODEL_NAMES[m]: round(store[("D_full", m)]["val_logloss"], 4)
                                        for m in BASE_MODELS + ["stack"]},
                        "threshold": store[("D_full", best)]["threshold"],
                        "recency_half_life": C.RECENCY_HALF_LIFE,
                        "hyperparameters": {MODEL_NAMES[m]: v["params"] for m, v in bundle["models"].items()}}
    pd.DataFrame(all_rows).to_csv(C.REPORTS_DIR / "results_temporal.csv", index=False)
    pd.DataFrame(all_sig).to_csv(C.REPORTS_DIR / "significance_vs_rule.csv", index=False)
    cv = pd.concat(cv_rows)
    cv.to_csv(C.REPORTS_DIR / "results_country_cv_folds.csv", index=False)
    cv.groupby(["service", "model"])[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]] \
        .agg(["mean", "std"]).round(4).to_csv(C.REPORTS_DIR / "results_country_cv.csv")
    pd.concat(roll_rows).to_csv(C.REPORTS_DIR / "results_rolling_origin.csv", index=False)
    json.dump(selection, open(C.REPORTS_DIR / "model_selection.json", "w"), indent=2, default=str)
    print("== slowdown extension", flush=True)
    slowdown_experiment(ds).to_csv(C.REPORTS_DIR / "results_slowdown.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
