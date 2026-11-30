"""Shared loaders and helpers for the WASHGuard Streamlit app."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.feature_engineering import pretty  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402

SERVICE_LABEL = {"wat": "Drinking water", "san": "Sanitation"}
STATUS_COLORS = {"HIGH RISK": "#c0392b", "LOW RISK": "#2e86c1",
                 "Near-universal (>=99%)": "#7dcea0", "No data": "#bdc3c7"}


def page_setup(title: str):
    st.set_page_config(page_title=f"WASHGuard - {title}", page_icon="💧", layout="wide")


@st.cache_data
def predictions() -> pd.DataFrame:
    return pd.read_csv(C.DATA_PROCESSED / "predictions_2030.csv")


@st.cache_data
def panel() -> pd.DataFrame:
    return pd.read_parquet(C.DATA_PROCESSED / "panel.parquet")


@st.cache_data
def local_shap(service: str):
    sv = pd.read_parquet(C.DATA_PROCESSED / f"shap_2024_{service}.parquet")
    fx = pd.read_parquet(C.DATA_PROCESSED / f"features_2024_{service}.parquet")
    meta = joblib.load(C.DATA_PROCESSED / f"shap_meta_{service}.joblib")
    return sv, fx, meta


@st.cache_data
def report_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(C.REPORTS_DIR / name)


@st.cache_data
def selection() -> dict:
    return json.load(open(C.REPORTS_DIR / "model_selection.json"))


def figure(name: str) -> Path:
    return C.FIGURES_DIR / name


def explain_country(service: str, iso3: str, top_n: int = 5):
    """Split a country's SHAP values into risk-increasing and risk-reducing factors.
    Text is generated from model output, never hard-coded per country."""
    sv, fx, meta = local_shap(service)
    if iso3 not in sv.index:
        return None
    row = sv.loc[iso3]
    row = row[~row.index.str.startswith("missing: ")]  # missing-indicators are not actionable factors
    vals = fx.loc[iso3]
    df = pd.DataFrame({"feature": row.index, "shap": row.values,
                       "value": [vals.get(f, np.nan) for f in row.index]})
    df["label"] = df["feature"].map(pretty)
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index)
    return {"risk": df[df["shap"] > 0].head(top_n), "protective": df[df["shap"] < 0].head(top_n),
            "all": df, "base": meta["base_value"], "model": meta["model"]}


def fmt_value(feature: str, value) -> str:
    if pd.isna(value):
        return "n/a"
    if feature.startswith("region_"):
        return "yes" if value > 0.5 else "no"
    if feature in ("is_ldc", "is_lldc", "is_sids", "is_fragile"):
        return "yes" if value > 0.5 else "no"
    if feature == "income_group":
        return ["Low", "Lower-middle", "Upper-middle", "High"][int(round(value))] if value == value else "n/a"
    if "rate" in feature or "accel" in feature:
        return f"{value:+.2f} pp/yr"
    if feature == "log_gdp_pc":
        return f"US${np.exp(value):,.0f}"
    if feature == "log_population":
        return f"{np.exp(value) / 1e6:,.1f} M"
    if feature == "log_oda_pc":
        return f"US${np.expm1(value):,.0f}"
    return f"{value:,.1f}"
