"""Integrate JMP + WDI on ISO3-year, run data-quality checks and handle missing values.

Missing-value policy (leakage-safe):
  * Gaps are filled only with *causal* forward-fill within a country (limit 3 years):
    a value at year y may only use observations from years <= y. Linear interpolation
    was rejected because it fills a gap using a later observation, which would leak
    future information into features at an origin year inside the gap.
  * Anything still missing is left as NaN and handled in the model pipeline
    (median imputation fit on training data only + missing-indicator columns).
"""
import numpy as np
import pandas as pd

from . import config as C
from .data_loader import JMP_COLS, load_jmp, load_wdi

PCT_COLS = [c for cols in JMP_COLS.values() for c in cols]
WDI_PCT_COLS = ["urban_pct", "electricity"]
FFILL_LIMIT = 3


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Checks listed in the methodology: duplicates, out-of-range %, implausible jumps."""
    rows = []
    dup = df.duplicated(["iso3", "year"]).sum()
    rows.append(("duplicate iso3-year rows", int(dup)))
    for col in PCT_COLS + WDI_PCT_COLS:
        s = df[col]
        rows.append((f"{col} < 0", int((s < -1e-6).sum())))
        rows.append((f"{col} > 100", int((s > 100 + 1e-6).sum())))
    for col in ["wat_basal_t", "san_basal_t"]:
        jump = df.sort_values("year").groupby("iso3")[col].diff().abs()
        rows.append((f"{col} year-on-year jump > 10pp", int((jump > 10).sum())))
    return pd.DataFrame(rows, columns=["check", "count"])


def missingness(df: pd.DataFrame, cols) -> pd.DataFrame:
    return (df[cols].isna().mean() * 100).round(1).rename("missing_pct").to_frame()


def build_panel(force: bool = False) -> pd.DataFrame:
    """Return the cleaned country-year panel used by feature engineering."""
    out = C.DATA_PROCESSED / "panel.parquet"
    if out.exists() and not force:
        return pd.read_parquet(out)

    jmp = load_jmp()
    wdi = load_wdi()
    wdi_cols = list(C.WDI_INDICATORS.values())

    # ISO3 is the join key; WDI aggregates (e.g. WLD, SSF) drop out on the left join.
    panel = jmp.merge(wdi, on=["iso3", "year"], how="left")
    panel = panel[(panel["year"] >= C.FIRST_YEAR) & (panel["year"] <= C.LAST_YEAR)]

    # Country-matching report: JMP areas with no WDI match at all.
    matched = wdi.groupby("iso3")[wdi_cols].apply(lambda g: g.notna().any().any())
    unmatched = sorted(set(jmp["iso3"]) - set(matched[matched].index))
    pd.Series(unmatched, name="iso3").to_csv(C.REPORTS_DIR / "unmatched_wdi_iso3.csv", index=False)

    before_q = quality_report(panel)

    # Floating-point noise in the JMP estimates can push values marginally outside [0, 100].
    for col in PCT_COLS + WDI_PCT_COLS:
        panel[col] = panel[col].clip(0, 100)

    # Reindex to a complete iso3 x year grid so forward-fill respects calendar gaps.
    grid = pd.MultiIndex.from_product(
        [panel["iso3"].unique(), range(C.FIRST_YEAR, C.LAST_YEAR + 1)], names=["iso3", "year"])
    panel = panel.set_index(["iso3", "year"]).reindex(grid).reset_index()
    static = ["name", "region_sdg", "region_income", "region_ldc", "region_lldc",
              "region_sids", "region_fragileoecdany"]
    panel[static] = panel.groupby("iso3")[static].transform(lambda s: s.ffill().bfill())
    fill_cols = PCT_COLS + wdi_cols + ["pop_t", "prop_u"]
    panel = panel.sort_values(["iso3", "year"])
    before_m = missingness(panel, PCT_COLS + wdi_cols)
    panel[fill_cols] = panel.groupby("iso3")[fill_cols].ffill(limit=FFILL_LIMIT)

    after_m = missingness(panel, PCT_COLS + wdi_cols)
    miss = before_m.join(after_m, lsuffix="_raw", rsuffix="_after_ffill")
    miss.to_csv(C.REPORTS_DIR / "missingness.csv")
    before_q.to_csv(C.REPORTS_DIR / "data_quality_checks.csv", index=False)

    assert not panel.duplicated(["iso3", "year"]).any()
    for col in PCT_COLS:
        assert panel[col].dropna().between(0, 100).all(), col

    panel.to_parquet(out, index=False)
    return panel


if __name__ == "__main__":
    p = build_panel(force=True)
    print(p.shape)
    print(pd.read_csv(C.REPORTS_DIR / "missingness.csv", index_col=0))
    print(pd.read_csv(C.REPORTS_DIR / "data_quality_checks.csv").query("count > 0"))
