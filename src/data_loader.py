"""Acquire raw data: the WHO/UNICEF JMP world household file and World Bank WDI indicators.

Both sources are public. Downloads are cached in data/raw so the pipeline is
reproducible offline after the first run.
"""
import json
import time
import urllib.request

import pandas as pd

from . import config as C

META_COLS = ["iso3", "name", "year", "pop_t", "prop_u", "region_sdg", "region_income",
             "region_ldc", "region_lldc", "region_sids", "region_fragileoecdany"]

# JMP columns kept per service. basal = "at least basic"; ns = no service
# (open defecation for sanitation, surface water for drinking water); sm = safely managed.
JMP_COLS = {
    "wat": ["wat_basal_t", "wat_basal_u", "wat_basal_r", "wat_lim_t", "wat_unimp_t",
            "wat_ns_t", "wat_sm_t", "wat_sm_u", "wat_sm_r", "wat_pip_t"],
    "san": ["san_basal_t", "san_basal_u", "san_basal_r", "san_lim_t", "san_unimp_t",
            "san_ns_t", "san_sm_t", "san_sm_u", "san_sm_r", "san_sew_t"],
}


def download_jmp(force: bool = False) -> None:
    if C.JMP_FILE.exists() and not force:
        return
    print(f"Downloading JMP world file -> {C.JMP_FILE}")
    urllib.request.urlretrieve(C.JMP_URL, C.JMP_FILE)


def load_jmp(force: bool = False) -> pd.DataFrame:
    """Return one row per iso3-year with water + sanitation columns and country metadata."""
    cache = C.DATA_PROCESSED / "jmp_extract.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    download_jmp()
    frames = []
    for svc in C.SERVICES:
        df = pd.read_excel(C.JMP_FILE, sheet_name=svc, engine="openpyxl")
        keep = [c for c in META_COLS if c in df.columns] + JMP_COLS[svc]
        frames.append(df[keep])
    wat, san = frames
    meta = [c for c in META_COLS if c in wat.columns]
    merged = wat.merge(san.drop(columns=[c for c in meta if c not in ("iso3", "year")]),
                       on=["iso3", "year"], how="outer")
    merged = merged[merged["iso3"].notna()].copy()
    merged["year"] = merged["year"].astype(int)
    for flag in ["region_ldc", "region_lldc", "region_sids", "region_fragileoecdany"]:
        merged[flag] = merged[flag].fillna("").astype(str).str.strip().ne("").astype(int)
    merged["region_income"] = merged["region_income"].fillna("").replace("", "Unclassified")
    merged.to_parquet(cache, index=False)
    return merged


def _fetch_wdi_indicator(code: str, retries: int = 3) -> pd.DataFrame:
    url = C.WDI_API.format(code=code)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                payload = json.load(resp)
            rows = payload[1] or []
            return pd.DataFrame(
                {"iso3": r["countryiso3code"], "year": int(r["date"]), "value": r["value"]}
                for r in rows if r["countryiso3code"]
            )
        except Exception as exc:  # network hiccups: retry with backoff
            if attempt == retries - 1:
                raise
            print(f"  retry {code}: {exc}")
            time.sleep(2 * (attempt + 1))


def load_wdi(force: bool = False) -> pd.DataFrame:
    """Return one row per iso3-year with the configured WDI indicators (wide format)."""
    if C.WDI_FILE.exists() and not force:
        return pd.read_csv(C.WDI_FILE)
    parts = []
    for code, name in C.WDI_INDICATORS.items():
        print(f"Downloading WDI {code} ({name})")
        df = _fetch_wdi_indicator(code)
        df["indicator"] = name
        parts.append(df)
    long = pd.concat(parts, ignore_index=True)
    wide = long.pivot_table(index=["iso3", "year"], columns="indicator", values="value").reset_index()
    wide.columns.name = None
    wide.to_csv(C.WDI_FILE, index=False)
    return wide
