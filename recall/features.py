"""Turn campaign rows into model features, using only what is known at filing."""

import re

import numpy as np
import pandas as pd

_SUFFIXES = re.compile(
    r"\b(INC|INCORPORATED|LLC|L L C|CO|CORP|CORPORATION|COMPANY|LTD|LIMITED|LP|"
    r"GMBH|AG|SA|THE)\b"
)
# Long numbers and comma-grouped counts ("12,345") may state the recall size;
# model years (1950-2035) are kept because they describe the scope.
_COUNT = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{5,}\b")
_YEAR = re.compile(r"^(19[5-9]\d|20[0-3]\d)$")

NUMERIC_FEATURES = [
    "log_n_records", "log_n_makes", "log_n_models", "log_n_model_years",
    "log_n_make_model_years", "n_components", "my_span", "newest_my_age",
    "oldest_my_age", "unknown_my", "odi_influenced", "ovsc_influenced",
    "fmvss_compliance", "do_not_drive", "park_outside",
    "mfr_prior_count", "mfr_prior_median", "mfr_prior_median_per_line",
    "mfr_sys_prior_count", "mfr_sys_prior_median", "sys_prior_median",
    "rc_year",
]


def normalize_manufacturer(name):
    """Normalize a manufacturer name so spelling variants match.

    Args:
        name (str | None): Manufacturer name as filed, e.g. "Ford Motor Company".

    Returns:
        str: Upper-case name without punctuation or legal suffixes, or
        "UNKNOWN" when empty.
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return "UNKNOWN"
    s = re.sub(r"\(.*?\)", " ", str(name).upper())
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = _SUFFIXES.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or "UNKNOWN"


def clean_text(text):
    """Lower-case recall text and mask numbers that could state the recall size.

    Args:
        text (str | None): Defect or consequence summary.

    Returns:
        str: Cleaned text; empty string for missing input.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    t = str(text).lower()
    t = re.sub(r"<[^>]+>", " ", t)  # stray HTML in older records
    t = _COUNT.sub(" numtoken ", t)
    t = re.sub(r"\b\d+\b", lambda m: m.group(0) if _YEAR.match(m.group(0)) else " ", t)
    return re.sub(r"\s+", " ", t).strip()


def add_history_features(camp, history=None):
    """Add each manufacturer's and component system's track record before each recall.

    Args:
        camp (pandas.DataFrame): Campaigns to featurize (needs rc_date,
            manufacturer, primary_system, log_units for history rows).
        history (pandas.DataFrame | None): Earlier labelled campaigns to draw
            history from; defaults to ``camp`` itself (strictly-earlier rows).

    Returns:
        pandas.DataFrame: ``camp`` with history columns added (NaN when there
        is no earlier recall to learn from).
    """
    camp = camp.copy()
    camp["mfr_norm"] = camp["manufacturer"].map(normalize_manufacturer)
    if history is None:
        pool = camp.copy()
        pool["is_query"] = True
    else:
        pool = history.copy()
        pool["mfr_norm"] = pool["manufacturer"].map(normalize_manufacturer)
        pool["is_query"] = False
        q = camp.copy()
        q["is_query"] = True
        q["log_units"] = np.nan
        pool = pd.concat([pool, q.set_index(q.index.astype(str) + "__q")])
    pool["log_per_line"] = pool["log_units"] - np.log10(pool["n_make_model_years"].clip(lower=1))

    def stats(keys, col, prefix):
        """Count and median of ``col`` over labelled rows with the same key, filed earlier."""
        out = pd.DataFrame(index=pool.index, columns=[f"{prefix}_count", f"{prefix}_median"],
                           dtype=float)
        labelled = pool[pool[col].notna()].sort_values("rc_date")
        past_by_key = {k: (g["rc_date"].to_numpy(), g[col].to_numpy())
                       for k, g in labelled.groupby(keys, sort=False)}
        for key, grp in pool.groupby(keys, sort=False):
            hd, hv = past_by_key.get(key, (np.array([], dtype="datetime64[ns]"), np.array([])))
            for idx, d in zip(grp.index, grp["rc_date"].to_numpy()):
                past = hv[: np.searchsorted(hd, d, side="left")]
                out.at[idx, f"{prefix}_count"] = len(past)
                out.at[idx, f"{prefix}_median"] = np.median(past) if len(past) else np.nan
        return out

    m = stats(["mfr_norm"], "log_units", "mfr_prior")
    mpl = stats(["mfr_norm"], "log_per_line", "mfr_prior_pl")
    ms = stats(["mfr_norm", "primary_system"], "log_units", "mfr_sys_prior")
    s = stats(["primary_system"], "log_units", "sys_prior")
    pool = pool.join(m).join(mpl[["mfr_prior_pl_median"]]).join(ms).join(s[["sys_prior_median"]])
    pool = pool.rename(columns={"mfr_prior_pl_median": "mfr_prior_median_per_line"})
    res = pool[pool["is_query"]]
    if history is not None:
        res.index = [i[:-3] for i in res.index]
    cols = ["mfr_prior_count", "mfr_prior_median", "mfr_prior_median_per_line",
            "mfr_sys_prior_count", "mfr_sys_prior_median", "sys_prior_median"]
    return camp.join(res[cols])


def add_basic_features(camp):
    """Add scope, model-year and flag features derived from the campaign row.

    Args:
        camp (pandas.DataFrame): Campaign table from ``load_data.build_campaigns``.

    Returns:
        pandas.DataFrame: Copy with numeric feature columns and a ``text`` column.
    """
    c = camp.copy()
    for col in ["n_records", "n_makes", "n_models", "n_model_years", "n_make_model_years"]:
        c[f"log_{col}"] = np.log10(c[col].clip(lower=0) + 1)
    c["rc_year"] = c["rc_date"].dt.year
    c["my_span"] = (c["max_model_year"] - c["min_model_year"] + 1).fillna(0)
    c["newest_my_age"] = c["rc_year"] - c["max_model_year"]
    c["oldest_my_age"] = c["rc_year"] - c["min_model_year"]
    c["unknown_my"] = c["min_model_year"].isna().astype(int)
    c["odi_influenced"] = c["influenced_by"].eq("ODI").astype(int)
    c["ovsc_influenced"] = c["influenced_by"].eq("OVSC").astype(int)
    c["fmvss_compliance"] = c["fmvss"].notna().astype(int)
    c["do_not_drive"] = c["do_not_drive"].astype(int)
    c["park_outside"] = c["park_outside"].astype(int)
    c["text"] = (c["defect_text"].map(clean_text) + " . "
                 + c["consequence_text"].map(clean_text))
    return c


def build_features(camp):
    """Build the full feature table used by every model and baseline.

    Args:
        camp (pandas.DataFrame): Campaign table from ``load_data.build_campaigns``.

    Returns:
        pandas.DataFrame: Campaign rows with NUMERIC_FEATURES, ``systems`` and
        ``text`` ready for the model pipelines.
    """
    return add_basic_features(add_history_features(camp))
