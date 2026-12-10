"""Descriptive analysis of where recall exposure (vehicles recalled) comes from."""

import numpy as np
import pandas as pd

from .evaluate import LARGE

# Defect-origin tags from the defect and consequence text. A recall can carry
# several tags or none; the tags are keyword rules, not a trained classifier.
ORIGIN_PATTERNS = {
    "Software / programming": r"software|programm|calibrat|firmware|over-the-air",
    "Assembly / process error": (
        r"improperly (?:installed|assembled|torqued|tightened|secured|routed|crimped|"
        r"welded|seated|connected)|not (?:been )?(?:properly )?(?:torqued|tightened|"
        r"installed|seated)|incorrect(?:ly)? (?:installed|assembled|torque|part)|missing|"
        r"misassembl|out of specification|weld"),
    "Labeling / documentation": r"label|owner's manual|placard|certification",
}


def _summary(groups, total):
    """Count, median size, share of 100k+ recalls and share of all vehicles per group."""
    out = groups["units"].agg(
        recalls="size", median_vehicles="median",
        share_large=lambda s: (s >= LARGE).mean(), vehicles="sum")
    out["share_of_vehicles"] = out["vehicles"] / total
    return out


def concentration(camp):
    """Share of all recalled vehicles held by the largest recalls.

    Args:
        camp (pandas.DataFrame): Campaign table with ``units``.

    Returns:
        pandas.DataFrame: For each top share of recalls (1%, 5%, 10%, 20%),
        the share of all recalled vehicles they account for, plus the
        cumulative curve used for the chart (``curve`` attribute).
    """
    u = np.sort(camp["units"].to_numpy())[::-1]
    cum = np.cumsum(u) / u.sum()
    rows = [{"top_share_of_recalls": q, "recalls": int(len(u) * q),
             "share_of_vehicles": float(cum[int(len(u) * q) - 1])}
            for q in (0.01, 0.05, 0.10, 0.20)]
    out = pd.DataFrame(rows)
    out.attrs["curve"] = (np.arange(1, len(u) + 1) / len(u), cum)
    return out


def by_component(camp, top=12):
    """Recall exposure by primary component system.

    Args:
        camp (pandas.DataFrame): Campaign table.
        top (int): Systems to keep, ranked by vehicles recalled.

    Returns:
        pandas.DataFrame: One row per system with recalls, share of recalls,
        median size, share 100k+, vehicles and share of all vehicles.
    """
    t = _summary(camp.groupby("primary_system"), camp["units"].sum())
    t["share_of_recalls"] = t["recalls"] / len(camp)
    return t.sort_values("vehicles", ascending=False).head(top).reset_index()


def by_driver(feats):
    """Recall size by the scope drivers an OEM controls or can detect earlier.

    Args:
        feats (pandas.DataFrame): Feature table (needs my_span, oldest_my_age,
            n_makes, influenced_by, units).

    Returns:
        pandas.DataFrame: driver, level, and the ``_summary`` columns.
    """
    total = feats["units"].sum()
    drivers = {
        "Model years covered": pd.cut(feats["my_span"], [-1, 1, 2, 4, 7, 100],
                                      labels=["1", "2", "3-4", "5-7", "8+"]),
        "Years from first affected model year to filing": pd.cut(
            feats["oldest_my_age"], [-10, 0, 1, 3, 6, 100],
            labels=["0 or less", "1", "2-3", "4-6", "7+"]),
        "Brands sharing the part": feats["n_makes"].clip(upper=3).map(
            {1: "1", 2: "2", 3: "3+"}),
        "Who initiated the recall": feats["influenced_by"].map(
            {"MFR": "Manufacturer", "ODI": "NHTSA investigation", "OVSC": "NHTSA compliance"}),
    }
    parts = []
    for name, level in drivers.items():
        t = _summary(feats.assign(level=level).groupby("level", observed=True), total)
        parts.append(t.reset_index().assign(driver=name))
    return pd.concat(parts, ignore_index=True)[
        ["driver", "level", "recalls", "median_vehicles", "share_large", "vehicles",
         "share_of_vehicles"]]


def tag_origin(text):
    """Tag defect-origin categories found in recall text.

    Args:
        text (pandas.Series): Defect plus consequence text.

    Returns:
        pandas.DataFrame: One boolean column per ORIGIN_PATTERNS category.
    """
    low = text.fillna("").str.lower()
    return pd.DataFrame({k: low.str.contains(p, regex=True) for k, p in ORIGIN_PATTERNS.items()})


def by_origin(camp):
    """Recall exposure by defect origin tagged from the text.

    Args:
        camp (pandas.DataFrame): Campaign table with defect and consequence text.

    Returns:
        pandas.DataFrame: One row per origin tag plus "All recalls".
    """
    tags = tag_origin(camp["defect_text"] + " " + camp["consequence_text"])
    total = camp["units"].sum()
    rows = []
    for name in list(ORIGIN_PATTERNS) + ["All recalls"]:
        s = camp["units"] if name == "All recalls" else camp.loc[tags[name].to_numpy(), "units"]
        rows.append({"origin": name, "recalls": len(s), "median_vehicles": float(s.median()),
                     "share_large": float((s >= LARGE).mean()),
                     "share_of_vehicles": float(s.sum() / total)})
    return pd.DataFrame(rows)


def software_trend(camp):
    """Share of recalls tagged software/programming, early vs. recent years.

    Args:
        camp (pandas.DataFrame): Campaign table.

    Returns:
        dict: Software share for reports filed 2010-2015 and 2021-2026.
    """
    sw = tag_origin(camp["defect_text"] + " " + camp["consequence_text"])[
        "Software / programming"].to_numpy()
    yr = camp["rc_date"].dt.year.to_numpy()
    return {"2010_2015": float(sw[yr <= 2015].mean()), "2021_2026": float(sw[yr >= 2021].mean())}
