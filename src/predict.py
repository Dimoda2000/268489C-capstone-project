"""Score the 2024 origin (horizon 2024 -> 2030) with the deployed models."""
import joblib
import numpy as np
import pandas as pd

from . import config as C
from .models import MODEL_NAMES
from .target import build_dataset, rule_baseline


def load_bundle(service: str) -> dict:
    return joblib.load(C.MODELS_DIR / f"{service}_models.joblib")


def predict_origin(ds: pd.DataFrame, origin: int = C.DEPLOY_ORIGIN) -> pd.DataFrame:
    cur = ds[ds["origin"] == origin].copy()
    out = cur[["iso3", "country", "region", "income_group", "origin"]].copy()
    for s in C.SERVICES:
        b = load_bundle(s)
        sel = b["models"][b["selected"]]
        feats = sel["features"]
        eligible = cur[f"{s}_basic"].notna() & (cur[f"{s}_basic"] < C.TARGET_LEVEL)
        out[f"{s}_basic"] = cur[f"{s}_basic"]
        out[f"{s}_rate_5y"] = cur[f"{s}_rate_5y"]
        out[f"{s}_required_rate"] = cur[f"{s}_required_rate"]
        out[f"{s}_projected_2030"] = (cur[f"{s}_basic"] + cur[f"{s}_rate_5y"] * (C.TARGET_YEAR - origin)).clip(0, 100)
        prob = np.full(len(cur), np.nan)
        prob[eligible.values] = sel["pipeline"].predict_proba(cur.loc[eligible, feats])[:, 1]
        out[f"{s}_prob"] = prob
        for m, info in b["models"].items():
            pm = np.full(len(cur), np.nan)
            pm[eligible.values] = info["pipeline"].predict_proba(cur.loc[eligible, feats])[:, 1]
            out[f"{s}_prob_{m}"] = pm
        out[f"{s}_threshold"] = sel["threshold"]
        status = np.where(~cur[f"{s}_basic"].notna(), "No data",
                          np.where(~eligible, "Near-universal (>=99%)",
                                   np.where(prob >= sel["threshold"], "HIGH RISK", "LOW RISK")))
        out[f"{s}_status"] = status
        out[f"{s}_rule"] = np.where(eligible, np.where(rule_baseline(cur, s) == 1, "HIGH RISK", "LOW RISK"), status)
        out[f"{s}_model"] = MODEL_NAMES[b["selected"]]
    return out


def main():
    ds = build_dataset()
    pred = predict_origin(ds)
    pred.to_csv(C.DATA_PROCESSED / "predictions_2030.csv", index=False)
    for s in C.SERVICES:
        print(s, pred[f"{s}_status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
