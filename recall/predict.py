"""Score one new recall report, with input validation."""

import datetime as dt
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .baselines import MIN_HISTORY
from .features import add_basic_features, add_history_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "recall_size_model.joblib"
MAX_TEXT = 6000      # NHTSA's own field limit for the defect summary
MAX_VEHICLES = 5000  # far above the largest report in the data (~1,900 lines)
VALID_INFLUENCE = {"MFR", "ODI", "OVSC"}


class RecallInputError(ValueError):
    """Raised when a recall description cannot be scored."""


def load_bundle(path=MODEL_PATH):
    """Load the fitted model saved by run_all.py.

    Args:
        path (pathlib.Path): Model bundle path.

    Returns:
        dict: Ensemble, interval offsets, history table and known systems.

    Raises:
        FileNotFoundError: If run_all.py has not been run yet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python run_all.py` first.")
    return joblib.load(path)


def _as_bool(value, field):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"yes", "true", "1", "no",
                                                            "false", "0", ""}:
        return value.strip().lower() in {"yes", "true", "1"}
    if value is None:
        return False
    raise RecallInputError(f"'{field}' must be true/false, got {value!r}.")


def validate(report, known_systems, today=None):
    """Check a recall description and normalize it into one campaign row.

    Hard problems (missing manufacturer or vehicles, malformed dates or
    years) raise ``RecallInputError``. Soft problems that still allow a
    prediction (empty text, unseen component system, unusual years) are
    returned as warnings.

    Args:
        report (dict): Recall description; see README "Predicting a new recall".
        known_systems (set[str]): Component systems seen in training.
        today (datetime.date | None): Reference date for checks; defaults to today.

    Returns:
        tuple[pandas.DataFrame, list[str]]: One-row campaign table and warnings.

    Raises:
        RecallInputError: If the report cannot be scored.
    """
    if not isinstance(report, dict):
        raise RecallInputError("The recall must be a JSON object (a dict).")
    today = today or dt.date.today()
    warnings = []

    mfr = report.get("manufacturer")
    if not isinstance(mfr, str) or not mfr.strip():
        raise RecallInputError("'manufacturer' is required (the company filing the report).")

    raw_date = report.get("report_date")
    if raw_date in (None, ""):
        rc_date = pd.Timestamp(today)
        warnings.append("No report_date given; using today's date.")
    else:
        try:
            rc_date = pd.Timestamp(dt.date.fromisoformat(str(raw_date)[:10]))
        except ValueError:
            raise RecallInputError(f"'report_date' must be YYYY-MM-DD, got {raw_date!r}.")
        if rc_date.year < 2010:
            raise RecallInputError("The model covers recalls filed in 2010 or later.")
        if rc_date.date() > today + dt.timedelta(days=31):
            warnings.append("report_date is in the future; history is taken up to that date.")

    vehicles = report.get("vehicles")
    if not isinstance(vehicles, list) or not vehicles:
        raise RecallInputError("'vehicles' must be a non-empty list of "
                               "{make, model, year} entries.")
    if len(vehicles) > MAX_VEHICLES:
        raise RecallInputError(f"'vehicles' has {len(vehicles)} entries; the limit is "
                               f"{MAX_VEHICLES}.")
    rows = []
    for i, v in enumerate(vehicles):
        if not isinstance(v, dict):
            raise RecallInputError(f"vehicles[{i}] must be an object with make/model/year.")
        make = str(v.get("make") or "").strip().upper()
        model = str(v.get("model") or "").strip().upper()
        if not make or not model:
            raise RecallInputError(f"vehicles[{i}] needs both 'make' and 'model'.")
        year = v.get("year")
        if year in (None, "", 9999, "9999"):
            year_num = math.nan
        else:
            try:
                year_num = int(year)
            except (TypeError, ValueError):
                raise RecallInputError(f"vehicles[{i}].year must be a number, got {year!r}.")
            if not 1950 <= year_num <= rc_date.year + 3:
                raise RecallInputError(
                    f"vehicles[{i}].year {year_num} is outside 1950-{rc_date.year + 3}.")
        rows.append((make, model, year_num))
    vdf = pd.DataFrame(rows, columns=["make", "model", "year"])
    if vdf.duplicated().any():
        warnings.append(f"Dropped {int(vdf.duplicated().sum())} duplicate vehicle entries.")
        vdf = vdf.drop_duplicates()
    if vdf["year"].isna().any():
        warnings.append("Some vehicles have no model year; scope features are less reliable.")

    comps = report.get("components") or []
    if isinstance(comps, str):
        comps = [comps]
    # Keep the order given: the first listed component is treated as the primary one.
    systems = list(dict.fromkeys(str(c).split(":")[0].strip().upper()
                                 for c in comps if str(c).strip()))
    if not systems:
        raise RecallInputError("'components' is required, e.g. [\"AIR BAGS\"].")
    unknown = [s for s in systems if s not in known_systems]
    if unknown:
        warnings.append(f"Component system(s) not seen in training: {unknown}. "
                        "They are ignored by the model.")

    defect = str(report.get("defect_summary") or "")
    consequence = str(report.get("consequence_summary") or "")
    if not defect.strip():
        warnings.append("Empty defect_summary; the prediction relies on scope and history only.")
    for name, text in [("defect_summary", defect), ("consequence_summary", consequence)]:
        if len(text) > MAX_TEXT:
            warnings.append(f"{name} truncated to {MAX_TEXT} characters.")
    defect, consequence = defect[:MAX_TEXT], consequence[:MAX_TEXT]

    infl = str(report.get("influenced_by") or "MFR").strip().upper()
    if infl not in VALID_INFLUENCE:
        raise RecallInputError(f"'influenced_by' must be one of {sorted(VALID_INFLUENCE)}.")

    years = vdf["year"].dropna()
    camp = pd.DataFrame([{
        "rc_date": rc_date,
        "manufacturer": mfr.strip(),
        "influenced_by": infl,
        "fmvss": report.get("fmvss") or None,
        "do_not_drive": _as_bool(report.get("do_not_drive"), "do_not_drive"),
        "park_outside": _as_bool(report.get("park_outside"), "park_outside"),
        "defect_text": defect,
        "consequence_text": consequence,
        "n_records": len(vdf) * len(systems),
        "n_makes": vdf["make"].nunique(),
        "n_models": vdf["model"].nunique(),
        "n_model_years": years.nunique(),
        "min_model_year": years.min() if len(years) else np.nan,
        "max_model_year": years.max() if len(years) else np.nan,
        "n_components": len(systems),
        "makes": "|".join(sorted(vdf["make"].unique())),
        "systems": "|".join(sorted(systems)),
        "primary_system": systems[0],
        "n_make_model_years": len(vdf),
    }], index=["new"])
    return camp, warnings


def predict_recall(report, bundle, today=None):
    """Predict how many vehicles a new recall will cover.

    Args:
        report (dict): Recall description (see ``validate``).
        bundle (dict): Output of ``load_bundle``.
        today (datetime.date | None): Reference date for input checks.

    Returns:
        dict: Point estimate, 80% interval, large-recall flag (forecast
        100k+), escalation flag (forecast at or above the threshold set on
        validation data), the scope-rule estimate for comparison, how much
        manufacturer history was found, and any warnings.

    Raises:
        RecallInputError: If the report cannot be scored.
    """
    camp, warnings = validate(report, bundle["known_systems"], today)
    feats = add_basic_features(add_history_features(camp, history=bundle["history"]))
    row = feats.iloc[0]
    if row["mfr_prior_count"] < MIN_HISTORY:
        warnings.append(f"Only {int(row['mfr_prior_count'])} earlier recalls found for this "
                        "manufacturer; expect a wider error.")
    log_pred = float(bundle["ensemble"].predict(feats)[0])
    lo, hi = bundle["interval_log10"]
    scope = bundle["scope_rule"].predict(feats)[0]
    return {
        "predicted_vehicles": int(round(10 ** log_pred)),
        "interval_80": [max(1, int(round(10 ** (log_pred + lo)))),
                        int(round(10 ** (log_pred + hi)))],
        "large_recall": bool(10 ** log_pred >= bundle["large_threshold"]),
        "escalate": bool(10 ** log_pred >= bundle.get("escalation_threshold",
                                                      bundle["large_threshold"])),
        "scope_rule_estimate": int(round(10 ** scope)),
        "manufacturer_prior_recalls": int(row["mfr_prior_count"]),
        "warnings": warnings,
    }
