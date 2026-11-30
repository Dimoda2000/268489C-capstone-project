"""Build one feature row per country x origin year t using only information from years <= t.

Momentum windows fit inside five years so that every origin from 2005 onwards has
complete history (the JMP series start in 2000):
    rate_5y     = (v[t] - v[t-5]) / 5        long-run pace
    rate_recent = (v[t] - v[t-2]) / 2        recent pace
    rate_early  = (v[t-2] - v[t-5]) / 3      earlier pace
    accel       = rate_recent - rate_early   >0 speeding up, <0 slowing down
"""
import numpy as np
import pandas as pd

from . import config as C

SVC_NAMES = {"wat": "water", "san": "sanitation"}


def _pivot(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot(index="iso3", columns="year", values=col)


def _at(wide: pd.DataFrame, year: int) -> pd.Series:
    if year in wide.columns:
        return wide[year]
    return pd.Series(np.nan, index=wide.index)


def features_for_origin(panel: pd.DataFrame, t: int) -> pd.DataFrame:
    """Features for all countries at origin year t. Only columns <= t are touched."""
    panel = panel[panel["year"] <= t]
    wides = {}

    def w(col):
        if col not in wides:
            wides[col] = _pivot(panel, col)
        return wides[col]

    f = pd.DataFrame(index=w("wat_basal_t").index)
    f["origin"] = t
    years_left = C.TARGET_YEAR - t

    for s in C.SERVICES:
        v = w(f"{s}_basal_t")
        now, m2, m5 = _at(v, t), _at(v, t - 2), _at(v, t - 5)
        # --- current levels
        f[f"{s}_basic"] = now
        f[f"{s}_basic_urban"] = _at(w(f"{s}_basal_u"), t)
        f[f"{s}_basic_rural"] = _at(w(f"{s}_basal_r"), t)
        f[f"{s}_limited"] = _at(w(f"{s}_lim_t"), t)
        f[f"{s}_unimproved"] = _at(w(f"{s}_unimp_t"), t)
        f[f"{s}_noservice"] = _at(w(f"{s}_ns_t"), t)   # open defecation / surface water
        f[f"{s}_safely_managed"] = _at(w(f"{s}_sm_t"), t)
        # --- inequality
        f[f"{s}_urban_rural_gap"] = f[f"{s}_basic_urban"] - f[f"{s}_basic_rural"]
        # --- momentum
        f[f"{s}_rate_5y"] = (now - m5) / 5
        f[f"{s}_rate_recent"] = (now - m2) / 2
        f[f"{s}_rate_early"] = (m2 - m5) / 3
        f[f"{s}_accel"] = f[f"{s}_rate_recent"] - f[f"{s}_rate_early"]
        f[f"{s}_rural_rate_5y"] = (_at(w(f"{s}_basal_r"), t) - _at(w(f"{s}_basal_r"), t - 5)) / 5
        f[f"{s}_urban_rate_5y"] = (_at(w(f"{s}_basal_u"), t) - _at(w(f"{s}_basal_u"), t - 5)) / 5
        f[f"{s}_gap_change_5y"] = f[f"{s}_urban_rural_gap"] - (
            _at(w(f"{s}_basal_u"), t - 5) - _at(w(f"{s}_basal_r"), t - 5))
        # --- target distance
        gap = (C.TARGET_LEVEL - now).clip(lower=0)
        f[f"{s}_target_gap"] = gap
        f[f"{s}_required_rate"] = gap / years_left
        f[f"{s}_hist_to_required"] = (f[f"{s}_rate_5y"] / f[f"{s}_required_rate"].replace(0, np.nan)).clip(-5, 10)
        f[f"{s}_projected_2030_gap"] = (now + f[f"{s}_rate_5y"] * years_left).clip(upper=100) - C.TARGET_LEVEL
        f[f"{s}_headroom"] = 100 - now
        # pace margins: the label boundary is (future pace - required pace) < 0, so the
        # margin of past pace over required pace states it directly (rule = margin < 0)
        f[f"{s}_pace_margin"] = f[f"{s}_rate_5y"] - f[f"{s}_required_rate"]
        f[f"{s}_recent_margin"] = f[f"{s}_rate_recent"] - f[f"{s}_required_rate"]

    # --- socioeconomic / infrastructure (WDI)
    gdp = w("gdp_pc")
    f["log_gdp_pc"] = np.log(_at(gdp, t))
    f["gdp_pc_growth_5y"] = (np.log(_at(gdp, t)) - np.log(_at(gdp, t - 5))) / 5 * 100
    f["log_population"] = np.log(_at(w("population"), t))
    f["pop_growth"] = _at(w("pop_growth"), t)
    f["urban_pct"] = _at(w("urban_pct"), t)
    f["urban_pct_change_5y"] = _at(w("urban_pct"), t) - _at(w("urban_pct"), t - 5)
    f["electricity"] = _at(w("electricity"), t)
    f["electricity_change_5y"] = _at(w("electricity"), t) - _at(w("electricity"), t - 5)
    f["health_exp_gdp"] = _at(w("health_exp_gdp"), t)
    f["log_oda_pc"] = np.log1p(_at(w("oda_pc"), t).clip(lower=0))

    # --- context (static country attributes from JMP)
    meta = panel.drop_duplicates("iso3").set_index("iso3")
    income_rank = {"Low income": 0, "Lower middle income": 1, "Upper middle income": 2, "High income": 3}
    f["income_group"] = meta["region_income"].map(income_rank)
    for flag, name in [("region_ldc", "is_ldc"), ("region_lldc", "is_lldc"),
                       ("region_sids", "is_sids"), ("region_fragileoecdany", "is_fragile")]:
        f[name] = meta[flag]
    f["region"] = meta["region_sdg"]
    f["country"] = meta["name"]
    return f.reset_index()


def build_features(panel: pd.DataFrame, origins=None) -> pd.DataFrame:
    origins = origins or list(range(C.FIRST_YEAR + C.MIN_HISTORY, C.LAST_YEAR + 1))
    feats = pd.concat([features_for_origin(panel, t) for t in origins], ignore_index=True)
    return feats


# ---------------------------------------------------------------- feature groups
def _svc_cols(s, kind):
    level = [f"{s}_basic", f"{s}_basic_urban", f"{s}_basic_rural", f"{s}_limited",
             f"{s}_unimproved", f"{s}_noservice", f"{s}_safely_managed", f"{s}_urban_rural_gap"]
    momentum = [f"{s}_rate_5y", f"{s}_rate_recent", f"{s}_rate_early", f"{s}_accel",
                f"{s}_rural_rate_5y", f"{s}_urban_rate_5y", f"{s}_gap_change_5y"]
    target = [f"{s}_target_gap", f"{s}_required_rate", f"{s}_hist_to_required",
              f"{s}_projected_2030_gap", f"{s}_headroom", f"{s}_pace_margin", f"{s}_recent_margin"]
    return {"level": level, "momentum": momentum, "target": target}[kind]


SOCIO = ["log_gdp_pc", "gdp_pc_growth_5y", "log_population", "pop_growth", "urban_pct",
         "urban_pct_change_5y", "electricity", "electricity_change_5y", "health_exp_gdp", "log_oda_pc"]
CONTEXT_NUM = ["income_group", "is_ldc", "is_lldc", "is_sids", "is_fragile"]
CONTEXT_CAT = ["region"]


def feature_groups(service: str) -> dict:
    """Nested feature sets for the ablation study (A ⊂ B ⊂ C ⊂ D)."""
    other = "san" if service == "wat" else "wat"
    wash_levels = _svc_cols(service, "level") + _svc_cols(other, "level")
    dynamics = (_svc_cols(service, "momentum") + _svc_cols(service, "target")
                + _svc_cols(other, "momentum") + _svc_cols(other, "target"))
    return {
        "A_wash_levels": wash_levels,
        "B_plus_momentum": wash_levels + dynamics,
        "C_plus_socio": wash_levels + dynamics + SOCIO,
        "D_full": wash_levels + dynamics + SOCIO + CONTEXT_NUM + CONTEXT_CAT,
    }


def pretty(name: str) -> str:
    """Human-readable feature label for charts and the app."""
    for s, full in SVC_NAMES.items():
        if name.startswith(s + "_"):
            rest = name[len(s) + 1:]
            return f"{full.capitalize()}: " + rest.replace("_", " ")
    return name.replace("_", " ").replace("log ", "log ").capitalize()
