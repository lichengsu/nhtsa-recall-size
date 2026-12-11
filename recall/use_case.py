"""Use case: run the forecasting tool on real recalls as if they were new reports."""

import math

import numpy as np
import pandas as pd

from .evaluate import LARGE
from .predict import predict_recall


def report_from_records(records, campno):
    """Rebuild the tool's JSON input from a filed recall's raw records.

    Only fields available when the defect report is filed are copied; the
    reported vehicle count is not.

    Args:
        records (pandas.DataFrame): Raw records from ``load_data.read_records``.
        campno (str): NHTSA campaign number, e.g. "26V733000".

    Returns:
        dict: Recall description accepted by ``predict.predict_recall``.

    Raises:
        KeyError: If the campaign is not in the records.
    """
    d = records[records["CAMPNO"] == campno]
    if d.empty:
        raise KeyError(f"Campaign {campno} not found.")
    r = d.iloc[0]
    veh = d[["MAKETXT", "MODELTXT", "YEARTXT"]].drop_duplicates()
    comps = d["COMPNAME"].value_counts().index.tolist()  # most frequent first
    return {
        "manufacturer": r["MFGNAME"],
        "report_date": f"{r['RCDATE'][:4]}-{r['RCDATE'][4:6]}-{r['RCDATE'][6:]}",
        "vehicles": [{"make": m, "model": mo, "year": None if y == "9999" else int(y)}
                     for m, mo, y in veh.itertuples(index=False)],
        "components": comps,
        "defect_summary": r["DESC_DEFECT"] if isinstance(r["DESC_DEFECT"], str) else "",
        "consequence_summary": (r["CONEQUENCE_DEFECT"]
                                if isinstance(r["CONEQUENCE_DEFECT"], str) else ""),
        "influenced_by": r["INFLUENCED_BY"],
        "fmvss": r["FMVSS"] if isinstance(r["FMVSS"], str) else None,
        "do_not_drive": r["DO_NOT_DRIVE"],
        "park_outside": r["PARK_OUTSIDE"],
    }


def score_month(records, camp, bundle, month):
    """Score every vehicle recall filed in one month with the forecasting tool.

    Args:
        records (pandas.DataFrame): Raw records.
        camp (pandas.DataFrame): Campaign table (for the actual counts).
        bundle (dict): Fitted model bundle from ``predict.load_bundle``.
        month (str): Month as "YYYY-MM".

    Returns:
        pandas.DataFrame: One row per recall, sorted by forecast (largest
        first), with forecast, 80% range, escalation flag, scope-rule
        estimate, and the actual count for comparison.
    """
    sel = camp[camp["rc_date"].dt.strftime("%Y-%m") == month]
    rows = []
    for campno in sel.index:
        out = predict_recall(report_from_records(records, campno), bundle)
        rows.append({
            "campaign": campno,
            "manufacturer": sel.at[campno, "manufacturer"],
            "component": sel.at[campno, "primary_system"],
            "model_lines": int(sel.at[campno, "n_make_model_years"]),
            "forecast": out["predicted_vehicles"],
            "range_low": out["interval_80"][0],
            "range_high": out["interval_80"][1],
            "escalate": out["escalate"],
            "scope_rule": out["scope_rule_estimate"],
            "actual": int(sel.at[campno, "units"]),
        })
    df = pd.DataFrame(rows).sort_values("forecast", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def monthly_review_capture(test, model_log, scope_log, review_share=0.10):
    """Share of large recalls caught by reviewing the top forecasts each month.

    Simulates a monthly review in which recall operations examines the
    highest-forecast ``review_share`` of that month's new recalls.

    Args:
        test (pandas.DataFrame): Test campaigns with ``rc_date`` and ``units``.
        model_log (numpy.ndarray): Model forecasts (log10 vehicles).
        scope_log (numpy.ndarray): Scope-rule estimates (log10 vehicles).
        review_share (float): Share of each month's recalls reviewed.

    Returns:
        dict: Months, recalls reviewed, large recalls, and how many large
        recalls each method's review list contains.
    """
    d = test.assign(model=model_log, scope=scope_log,
                    month=test["rc_date"].dt.strftime("%Y-%m"),
                    large=test["units"] >= LARGE)
    caught = {"model": 0, "scope_rule": 0}
    reviewed = 0
    for _, g in d.groupby("month"):
        k = max(1, math.ceil(review_share * len(g)))
        reviewed += k
        for key, col in (("model", "model"), ("scope_rule", "scope")):
            caught[key] += int(g.nlargest(k, col)["large"].sum())
    total = int(d["large"].sum())
    return {"months": int(d["month"].nunique()), "recalls": len(d), "reviewed": reviewed,
            "large_recalls": total,
            "caught_model": caught["model"], "caught_scope_rule": caught["scope_rule"],
            "share_model": caught["model"] / total, "share_scope_rule": caught["scope_rule"] / total}


def escalation_threshold(units, pred_log, target_recall=0.80):
    """Forecast level above which a recall is escalated, set on validation data.

    The threshold is the lowest forecast that still keeps ``target_recall``
    of large (100k+) recalls at or above it.

    Args:
        units (array-like): Actual vehicle counts.
        pred_log (array-like): Forecasts (log10 vehicles).
        target_recall (float): Share of large recalls the rule should catch.

    Returns:
        float: Threshold in vehicles.
    """
    units, pred_log = np.asarray(units), np.asarray(pred_log)
    return float(10 ** np.quantile(pred_log[units >= LARGE], 1 - target_recall))
