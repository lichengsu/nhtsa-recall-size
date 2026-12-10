"""Load NHTSA's recall flat file and build one row per vehicle recall."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = ROOT / "data" / "raw" / "FLAT_RCL_POST_2010.zip"

# Field order from NHTSA's RCL.txt data dictionary (data/raw/RCL.txt).
COLUMNS = [
    "RECORD_ID", "CAMPNO", "MAKETXT", "MODELTXT", "YEARTXT", "MFGCAMPNO",
    "COMPNAME", "MFGNAME", "BGMAN", "ENDMAN", "RCLTYPECD", "POTAFF", "ODATE",
    "INFLUENCED_BY", "MFGTXT", "RCDATE", "DATEA", "RPNO", "FMVSS",
    "DESC_DEFECT", "CONEQUENCE_DEFECT", "CORRECTIVE_ACTION", "NOTES",
    "RCL_CMPT_ID", "MFR_COMP_NAME", "MFR_COMP_DESC", "MFR_COMP_PTNO",
    "DO_NOT_DRIVE", "PARK_OUTSIDE",
]

# Date windows for the time-based split (by Part 573 report received date).
TRAIN_END = pd.Timestamp("2021-12-31")
VALID_END = pd.Timestamp("2023-12-31")


def read_records(path=RAW_ZIP):
    """Read the raw tab-delimited recall file (one row per make/model/year/component).

    Args:
        path (pathlib.Path): Zip archive from static.nhtsa.gov holding one .txt file.

    Returns:
        pandas.DataFrame: All records as strings, with the 29 documented columns.

    Raises:
        FileNotFoundError: If the archive is missing.
        ValueError: If the file does not have the documented 29 columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python download_data.py` or see README.md."
        )
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        if len(names) != 1:
            raise ValueError(f"Expected one .txt file in {path.name}, found {names}")
        raw = zf.read(names[0]).decode("latin-1")
    df = pd.read_csv(
        io.StringIO(raw), sep="\t", header=None, dtype=str, quoting=3,
        keep_default_na=False, na_values=[""],
    )
    if df.shape[1] != len(COLUMNS):
        raise ValueError(
            f"Expected {len(COLUMNS)} tab-separated fields, found {df.shape[1]}. "
            "NHTSA may have changed the file layout; check data/raw/RCL.txt."
        )
    df.columns = COLUMNS
    return df


def _model_year(s):
    """Convert YEARTXT to a number, treating 9999 and junk as missing."""
    y = pd.to_numeric(s, errors="coerce")
    return y.where((y >= 1950) & (y <= 2035))


def build_campaigns(records):
    """Collapse records into one row per vehicle recall campaign.

    Only information that is in the manufacturer's Part 573 defect report
    at filing time is kept. Owner-notification dates, the corrective-action
    text and notes are dropped because they are added or revised later.

    Args:
        records (pandas.DataFrame): Output of ``read_records``.

    Returns:
        pandas.DataFrame: One row per vehicle (RCLTYPECD == "V") campaign,
        indexed by CAMPNO, with the target ``units`` and ``log_units``.
    """
    v = records[records["RCLTYPECD"] == "V"].copy()
    v["model_year"] = _model_year(v["YEARTXT"])
    v["system"] = v["COMPNAME"].str.split(":").str[0].str.strip()
    v["rc_date"] = pd.to_datetime(v["RCDATE"], format="%Y%m%d", errors="coerce")
    v["potaff"] = pd.to_numeric(v["POTAFF"], errors="coerce")

    g = v.groupby("CAMPNO", sort=True)
    camp = pd.DataFrame({
        "rc_date": g["rc_date"].first(),
        "units": g["potaff"].first(),
        "manufacturer": g["MFGNAME"].first(),
        "influenced_by": g["INFLUENCED_BY"].first(),
        "fmvss": g["FMVSS"].first(),
        "do_not_drive": g["DO_NOT_DRIVE"].first().eq("Yes"),
        "park_outside": g["PARK_OUTSIDE"].first().eq("Yes"),
        "defect_text": g["DESC_DEFECT"].first().fillna(""),
        "consequence_text": g["CONEQUENCE_DEFECT"].first().fillna(""),
        "n_records": g.size(),
        "n_makes": g["MAKETXT"].nunique(),
        "n_models": g["MODELTXT"].nunique(),
        "n_model_years": g["model_year"].nunique(),
        "min_model_year": g["model_year"].min(),
        "max_model_year": g["model_year"].max(),
        "n_components": g["COMPNAME"].nunique(),
        "makes": g["MAKETXT"].agg(lambda s: "|".join(sorted(set(s)))),
        "systems": g["system"].agg(lambda s: "|".join(sorted(set(s)))),
        "primary_system": g["system"].agg(lambda s: s.value_counts().index[0]),
    })
    camp["n_make_model_years"] = g.apply(
        lambda d: d[["MAKETXT", "MODELTXT", "YEARTXT"]].drop_duplicates().shape[0],
        include_groups=False,
    )

    # Sanity checks: the target must be one value per campaign and non-missing.
    n_targets = g["potaff"].nunique()
    if (n_targets > 1).any():
        raise ValueError("Some campaigns list more than one POTAFF value.")
    before = len(camp)
    camp = camp[camp["units"].notna() & camp["rc_date"].notna()]
    camp = camp[camp["units"] >= 1]
    camp.attrs["dropped_invalid"] = before - len(camp)
    camp["log_units"] = np.log10(camp["units"])
    camp["split"] = np.select(
        [camp["rc_date"] <= TRAIN_END, camp["rc_date"] <= VALID_END],
        ["train", "valid"], default="test",
    )
    return camp


def load_campaigns(path=RAW_ZIP):
    """Read the raw file and return the campaign table.

    Args:
        path (pathlib.Path): Zip archive of the NHTSA recall flat file.

    Returns:
        pandas.DataFrame: See ``build_campaigns``.
    """
    return build_campaigns(read_records(path))
