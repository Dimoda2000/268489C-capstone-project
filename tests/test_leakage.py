"""Leakage and integrity tests. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.feature_engineering import features_for_origin
from src.preprocessing import build_panel
from src.target import build_dataset, rule_baseline


@pytest.fixture(scope="module")
def panel():
    return build_panel()


@pytest.fixture(scope="module")
def ds():
    return build_dataset()


@pytest.mark.parametrize("t", [2005, 2010, 2016, 2018])
def test_features_use_no_future_data(panel, t):
    """Features at origin t must be identical whether or not years > t exist."""
    full = features_for_origin(panel, t).set_index("iso3").sort_index()
    trunc = features_for_origin(panel[panel["year"] <= t], t).set_index("iso3").sort_index()
    num = full.select_dtypes("number").columns
    pd.testing.assert_frame_equal(full[num], trunc[num])


def test_embargo_between_splits():
    """Every outcome used for fitting (train + val) is observed by the first test origin."""
    assert max(C.TRAIN_ORIGINS + C.VAL_ORIGINS) + C.HORIZON <= min(C.TEST_ORIGINS)
    assert max(C.TEST_ORIGINS) + C.HORIZON <= C.LAST_YEAR


def test_no_duplicate_rows(ds):
    assert not ds.duplicated(["iso3", "origin"]).any()


def test_coverage_in_range(panel):
    for c in ["wat_basal_t", "san_basal_t", "wat_basal_r", "san_basal_u"]:
        assert panel[c].dropna().between(0, 100).all()


def test_labels_only_for_non_universal(ds):
    for s in C.SERVICES:
        lab = ds[ds[f"offtrack_{s}"].notna()]
        assert (lab[f"{s}_basic"] < C.TARGET_LEVEL).all()


def test_rule_baseline_matches_feasibility_study(ds):
    """The trend rule should reproduce the ~0.93-0.96 accuracy found in the feasibility check."""
    for s in C.SERVICES:
        d = ds[ds[f"offtrack_{s}"].notna()]
        acc = (rule_baseline(d, s) == d[f"offtrack_{s}"]).mean()
        assert 0.90 < acc < 0.98, (s, acc)
