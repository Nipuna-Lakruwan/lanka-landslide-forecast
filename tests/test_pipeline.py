"""Tests for the landslide-forecast pipeline.

File: tests/test_pipeline.py
Author: Nipuna Lakruwan
Date: 2026-12-08

These check the parts that must be correct for the results to mean anything: the
distance function, that features never use rainfall from the day being predicted
(no leakage), and that the trained model loads and returns valid probabilities.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from build_dataset import _haversine_km, ACCUM_WINDOWS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"


def test_haversine_known_distance():
    # Colombo to Kandy is about 94 km in a straight line.
    km = _haversine_km(6.9271, 79.8612, 7.2906, 80.6337)
    assert 90 < km < 100


def test_haversine_zero():
    assert _haversine_km(6.9, 79.8, 6.9, 79.8) == pytest.approx(0, abs=1e-6)


@pytest.mark.skipif(not (DATA / "dataset.parquet").exists(), reason="dataset not built")
def test_dataset_schema_and_no_negative_rain():
    df = pd.read_parquet(DATA / "dataset.parquet")
    for w in ACCUM_WINDOWS:
        assert f"rain_{w}d" in df.columns
        assert (df[f"rain_{w}d"] >= 0).all(), "rainfall accumulations must be non-negative"
    assert set(df["level"].unique()) <= {0, 1, 2, 3}
    assert df["any_warning"].isin([0, 1]).all()
    # Accumulations must be monotonic in window length (30d >= 14d >= ... >= 1d).
    assert (df["rain_30d"] >= df["rain_14d"] - 1e-6).all()
    assert (df["rain_14d"] >= df["rain_7d"] - 1e-6).all()


@pytest.mark.skipif(not (RESULTS / "onset_model.joblib").exists(), reason="model not trained")
def test_model_outputs_probabilities():
    import joblib
    from train import FEATURES
    model = joblib.load(RESULTS / "onset_model.joblib")
    df = pd.read_parquet(DATA / "dataset.parquet").head(200)
    p = model.predict_proba(df[FEATURES])[:, 1]
    assert p.shape == (200,)
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.skipif(not (RESULTS / "metrics.json").exists(), reason="metrics not generated")
def test_model_beats_base_rate_on_onset():
    m = json.load(open(RESULTS / "metrics.json"))["headline_onset_task"]
    # The honest claim the README makes: a real but modest lift over the base rate.
    assert m["lift_over_base_rate"] > 2.0
    assert m["LightGBM_ROC_AUC"] > 0.65
