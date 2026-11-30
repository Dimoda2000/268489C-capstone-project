"""Target construction, rule baseline and dataset assembly.

Primary label (per service s in {wat, san}, basic national coverage v):
    For an origin year t with v[t] < 99 (not yet universal), the straight-line path
    from v[t] to 99% in 2030 gives the value a country needs at t+H:
        path[t+H] = v[t] + (99 - v[t]) * H / (2030 - t)
    offtrack_s = 1 (HIGH RISK)  if the *realised* v[t+H] < path[t+H]
                 0 (LOW RISK)   otherwise
    Realised outcomes come from the raw JMP series (no filling), so the label is
    observed strictly after every feature year.

JMP-style rule baseline (B1): extrapolate the last-5-year rate. Algebraically it
predicts HIGH RISK iff rate_5y < required_rate, i.e. hist_to_required < 1.

Extension label (sanitation): slowdown_san = 1 if the realised annual rate over
(t, t+H] is below 2/3 of the rate over [t-5, t]; only defined where rate_5y > 0.2.
"""
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import load_jmp
from .feature_engineering import build_features
from .preprocessing import build_panel


def make_labels(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    H = C.HORIZON
    for s in C.SERVICES:
        v = raw.pivot(index="iso3", columns="year", values=f"{s}_basal_t")
        for t in range(C.FIRST_YEAR + C.MIN_HISTORY, C.LAST_YEAR - H + 1):
            now, fut, past = v.get(t), v.get(t + H), v.get(t - C.MIN_HISTORY)
            ok = now.notna() & fut.notna() & past.notna() & (now < C.TARGET_LEVEL)
            path = now + (C.TARGET_LEVEL - now) * H / (C.TARGET_YEAR - t)
            lab = pd.DataFrame({"iso3": v.index, "origin": t,
                                f"offtrack_{s}": np.where(ok, (fut < path).astype(float), np.nan),
                                f"{s}_realised_{H}y": fut.values})
            if s == "san":
                hist = (now - past) / C.MIN_HISTORY
                fut_rate = (fut - now) / H
                ok2 = ok & (hist > C.SLOWDOWN_MIN_RATE)
                lab["slowdown_san"] = np.where(ok2, (fut_rate < C.SLOWDOWN_FRACTION * hist).astype(float), np.nan)
            rows.append((s, lab))
    per_svc = [pd.concat([lab for s2, lab in rows if s2 == s], ignore_index=True) for s in C.SERVICES]
    merged = per_svc[0]
    for df in per_svc[1:]:
        merged = merged.merge(df, on=["iso3", "origin"], how="outer")
    return merged


def rule_baseline(df: pd.DataFrame, service: str) -> pd.Series:
    """B1: JMP-style trend extrapolation. 1 = HIGH RISK."""
    return (df[f"{service}_rate_5y"] < df[f"{service}_required_rate"]).astype(int)


def borderline(df: pd.DataFrame, service: str) -> pd.Series:
    lo, hi = C.BORDERLINE
    r = df[f"{service}_hist_to_required"]
    return r.between(lo, hi)


def build_dataset(force: bool = False) -> pd.DataFrame:
    out = C.DATA_PROCESSED / "dataset.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)
    panel = build_panel(force=force)
    feats = build_features(panel)
    labels = make_labels(load_jmp())
    ds = feats.merge(labels, on=["iso3", "origin"], how="left")
    ds.to_parquet(out, index=False)
    return ds


def class_distribution(ds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lab in ["offtrack_wat", "offtrack_san", "slowdown_san"]:
        d = ds[ds[lab].notna()]
        for split, origins in [("train", C.TRAIN_ORIGINS), ("val", C.VAL_ORIGINS),
                               ("test", C.TEST_ORIGINS), ("all labelled", sorted(d["origin"].unique()))]:
            x = d[d["origin"].isin(origins)]
            rows.append({"label": lab, "split": split, "n": len(x), "countries": x["iso3"].nunique(),
                         "high_risk_pct": round(x[lab].mean() * 100, 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ds = build_dataset(force=True)
    print(ds.shape)
    cd = class_distribution(ds)
    cd.to_csv(C.REPORTS_DIR / "class_distribution.csv", index=False)
    print(cd.to_string(index=False))
