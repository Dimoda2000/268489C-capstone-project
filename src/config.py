"""Central configuration: paths, constants and methodological choices.

Every methodological parameter that affects results lives here so that it can be
cited in the report and changed in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_EXTERNAL, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# ---------------------------------------------------------------- data sources
JMP_URL = "https://washdata.org/data/country/WLD/household/download"
JMP_FILE = DATA_RAW / "JMP_2025_WLD.xlsx"
WDI_FILE = DATA_RAW / "wdi_indicators.csv"
WDI_API = "https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&date=2000:2024&per_page=20000"

# World Bank WDI indicators (code -> short name)
WDI_INDICATORS = {
    "NY.GDP.PCAP.KD": "gdp_pc",            # GDP per capita, constant 2015 US$
    "SP.POP.TOTL": "population",
    "SP.POP.GROW": "pop_growth",           # annual %
    "SP.URB.TOTL.IN.ZS": "urban_pct",      # urban population, % of total
    "EG.ELC.ACCS.ZS": "electricity",       # access to electricity, % of population
    "SH.XPD.CHEX.GD.ZS": "health_exp_gdp", # current health expenditure, % of GDP
    "DT.ODA.ODAT.PC.ZS": "oda_pc",         # net ODA received per capita, current US$
}

# ---------------------------------------------------------------- target design
SERVICES = ("wat", "san")               # hygiene dropped: <50% coverage, starts ~2009
TARGET_LEVEL = 99.0                      # JMP convention: >=99% counts as "universal"
TARGET_YEAR = 2030
HORIZON = 6                              # 2024 + 6 = 2030 -> deployed outlook is exactly 2030
FIRST_YEAR = 2000
LAST_YEAR = 2024
MIN_HISTORY = 5                          # years of history needed before an origin year
BORDERLINE = (0.5, 2.0)                  # historical/required rate ratio defining "hard" cases
SLOWDOWN_FRACTION = 2 / 3                # future rate < 2/3 of historical rate -> slowdown
SLOWDOWN_MIN_RATE = 0.2                  # only evaluate slowdown where hist rate > 0.2 pp/yr

# ---------------------------------------------------------------- temporal split
# Labels at origin t use the value at t+HORIZON, so a training origin must satisfy
# t + HORIZON <= first test origin (embargo). This applies to validation too, since
# the refit on train+val must only use outcomes known at the first test origin.
# Origins 2011-2015 are excluded from the main split (their labels overlap the test
# period) and are only used in the rolling-origin sensitivity analysis.
TRAIN_ORIGINS = [2005, 2006, 2007, 2008]  # labels observed 2011-2014
VAL_ORIGINS = [2009, 2010]                # labels observed 2015-2016
TEST_ORIGINS = [2016, 2017, 2018]         # labels observed 2022-2024
DEPLOY_ORIGIN = 2024

# Drift mitigation: the "future pace minus past pace" of countries falls steadily across
# training origins (sanitation +0.105 pp/yr at 2005 -> -0.014 at 2010), so recent origins
# are more representative. Half-life of 2 years chosen on validation log-loss (not test).
RECENCY_HALF_LIFE = 2

LABELS = {
    "wat": "offtrack_wat",
    "san": "offtrack_san",
    "slowdown": "slowdown_san",
}
