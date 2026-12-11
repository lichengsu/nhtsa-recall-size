"""Tests for input handling, leakage guards and metrics.

Run with: python -m pytest -q
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from recall.evaluate import classification_metrics, regression_metrics  # noqa: E402
from recall.features import add_history_features, clean_text, normalize_manufacturer  # noqa: E402
from recall.predict import MODEL_PATH, RecallInputError, load_bundle, predict_recall, validate  # noqa: E402

TODAY = dt.date(2026, 12, 10)
SYSTEMS = {"AIR BAGS", "ELECTRICAL SYSTEM", "STRUCTURE"}


def good_report(**overrides):
    r = {
        "manufacturer": "Ford Motor Company",
        "report_date": "2026-11-01",
        "vehicles": [{"make": "Ford", "model": "F-150", "year": 2024},
                     {"make": "Ford", "model": "F-150", "year": 2025}],
        "components": ["AIR BAGS: FRONTAL"],
        "defect_summary": "Ford is recalling certain 2024-2025 F-150 vehicles.",
        "consequence_summary": "The air bag may not deploy.",
    }
    r.update(overrides)
    return r


# ---- validation of unexpected inputs -------------------------------------

def test_valid_report_builds_one_row():
    camp, warns = validate(good_report(), SYSTEMS, TODAY)
    assert len(camp) == 1
    assert camp.iloc[0]["n_make_model_years"] == 2
    assert camp.iloc[0]["primary_system"] == "AIR BAGS"
    assert warns == []


@pytest.mark.parametrize("field,value,msg", [
    ("manufacturer", "", "manufacturer"),
    ("manufacturer", None, "manufacturer"),
    ("vehicles", [], "vehicles"),
    ("vehicles", "F-150", "vehicles"),
    ("vehicles", [{"make": "Ford"}], "make' and 'model"),
    ("vehicles", [{"make": "Ford", "model": "F-150", "year": "abc"}], "must be a number"),
    ("vehicles", [{"make": "Ford", "model": "F-150", "year": 1800}], "outside"),
    ("components", [], "components"),
    ("report_date", "11/01/2026", "YYYY-MM-DD"),
    ("report_date", "2005-01-01", "2010"),
    ("influenced_by", "CONGRESS", "influenced_by"),
    ("do_not_drive", "maybe", "true/false"),
])
def test_bad_inputs_raise_clear_errors(field, value, msg):
    with pytest.raises(RecallInputError, match=msg):
        validate(good_report(**{field: value}), SYSTEMS, TODAY)


def test_not_a_dict():
    with pytest.raises(RecallInputError):
        validate(["not", "a", "dict"], SYSTEMS, TODAY)


def test_soft_problems_become_warnings():
    r = good_report(defect_summary="", components=["HOVERCRAFT SKIRT"], report_date=None,
                    vehicles=[{"make": "Ford", "model": "F-150", "year": 2024}] * 2)
    camp, warns = validate(r, SYSTEMS, TODAY)
    text = " ".join(warns)
    assert "Empty defect_summary" in text
    assert "not seen in training" in text
    assert "today's date" in text
    assert "duplicate" in text
    assert camp.iloc[0]["n_make_model_years"] == 1


def test_overlong_text_is_truncated():
    camp, warns = validate(good_report(defect_summary="x " * 5000), SYSTEMS, TODAY)
    assert len(camp.iloc[0]["defect_text"]) == 6000
    assert any("truncated" in w for w in warns)


# ---- leakage guards --------------------------------------------------------

def test_clean_text_masks_counts_but_keeps_model_years():
    t = clean_text("Ford is recalling 1,234,567 certain 2019-2021 F-150 trucks (54321 units).")
    assert "1,234,567" not in t and "54321" not in t
    assert "2019" in t and "2021" in t


def test_history_uses_only_strictly_earlier_recalls():
    camp = pd.DataFrame({
        "rc_date": pd.to_datetime(["2020-01-01", "2020-06-01", "2020-06-01", "2021-01-01"]),
        "manufacturer": ["Acme Inc.", "ACME", "Acme, Inc", "acme"],
        "primary_system": ["STRUCTURE"] * 4,
        "log_units": [1.0, 2.0, 3.0, 4.0],
        "n_make_model_years": [1, 1, 1, 1],
    }, index=["a", "b", "c", "d"])
    h = add_history_features(camp)
    assert np.isnan(h.loc["a", "mfr_prior_median"])          # nothing before it
    assert h.loc["b", "mfr_prior_count"] == 1                # same-day 'c' excluded
    assert h.loc["c", "mfr_prior_count"] == 1
    assert h.loc["d", "mfr_prior_count"] == 3
    assert h.loc["d", "mfr_prior_median"] == 2.0             # median of 1, 2, 3


def test_manufacturer_names_normalize():
    assert normalize_manufacturer("Ford Motor Company") == normalize_manufacturer("FORD MOTOR CO.")
    assert normalize_manufacturer(None) == "UNKNOWN"


# ---- metrics ---------------------------------------------------------------

def test_regression_metrics_on_known_values():
    m = regression_metrics([1, 2, 3], [1, 2.3, 5])
    assert m["within_2x"] == pytest.approx(2 / 3)
    assert m["within_10x"] == pytest.approx(2 / 3)


def test_classification_metrics_perfect_ranking():
    m = classification_metrics([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9], flag_share=0.25)
    assert m["pr_auc"] == 1.0 and m["precision_at_top"] == 1.0


# ---- end to end (needs `python run_all.py` first) --------------------------

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python run_all.py` first")
def test_end_to_end_prediction_is_sane():
    bundle = load_bundle()
    out = predict_recall(good_report(), bundle, TODAY)
    lo, hi = out["interval_80"]
    assert 1 <= lo <= out["predicted_vehicles"] <= hi
    assert out["manufacturer_prior_recalls"] > 100     # Ford has a long history


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="run `python run_all.py` first")
def test_unknown_manufacturer_still_scores_with_warning():
    bundle = load_bundle()
    out = predict_recall(good_report(manufacturer="Brand New Trailer Works LLC"), bundle, TODAY)
    assert out["manufacturer_prior_recalls"] == 0
    assert any("earlier recalls found" in w for w in out["warnings"])


# ---- exposure analysis -----------------------------------------------------

def test_origin_tags_match_expected_phrases():
    from recall.insights import tag_origin
    tags = tag_origin(pd.Series([
        "The engine control software may cause a stall.",
        "The bolts may have been improperly torqued.",
        "The tire placard label may list the wrong pressure.",
        "The air bag inflator may rupture.",
    ]))
    assert tags["Software / programming"].tolist() == [True, False, False, False]
    assert tags["Assembly / process error"].tolist() == [False, True, False, False]
    assert tags["Labeling / documentation"].tolist() == [False, False, True, False]


def test_concentration_on_known_sizes():
    from recall.insights import concentration
    camp = pd.DataFrame({"units": [9000] + [10] * 99})   # 1 big recall of 100
    c = concentration(camp).set_index("top_share_of_recalls")
    assert c.loc[0.01, "share_of_vehicles"] == pytest.approx(9000 / 9990)


# ---- use case --------------------------------------------------------------

def test_report_from_records_omits_the_answer():
    from recall.use_case import report_from_records
    rec = pd.DataFrame([{
        "CAMPNO": "26V000001", "MAKETXT": "ACME", "MODELTXT": m, "YEARTXT": y,
        "COMPNAME": "STRUCTURE:FRAME", "MFGNAME": "Acme Inc.", "RCDATE": "20261101",
        "DESC_DEFECT": "Acme is recalling certain trailers.", "CONEQUENCE_DEFECT": "Crash risk.",
        "INFLUENCED_BY": "MFR", "FMVSS": np.nan, "DO_NOT_DRIVE": "No", "PARK_OUTSIDE": "No",
        "POTAFF": "1234"} for m, y in [("HAULER", "2024"), ("HAULER", "2025"), ("HAULER", "2025")]])
    r = report_from_records(rec, "26V000001")
    assert r["report_date"] == "2026-11-01"
    assert len(r["vehicles"]) == 2                     # duplicate vehicle row collapsed
    assert "1234" not in str(r)                        # vehicle count never passed in
    camp, _ = validate(r, SYSTEMS, TODAY)
    assert camp.iloc[0]["primary_system"] == "STRUCTURE"


def test_escalation_threshold_catches_target_share():
    from recall.use_case import escalation_threshold
    units = np.array([10, 20, 200_000, 300_000, 400_000, 500_000, 600_000])
    pred = np.log10([10, 20, 1_000, 2_000, 3_000, 4_000, 5_000])
    thr = escalation_threshold(units, pred, target_recall=0.8)
    caught = (10 ** pred[units >= 100_000] >= thr).mean()
    assert caught >= 0.8
