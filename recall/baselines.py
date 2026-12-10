"""Non-AI baselines: the lookups a recall analyst could do by hand."""

import numpy as np

MIN_HISTORY = 3  # earlier recalls needed before a group's median is trusted


class GlobalMedian:
    """Predict the training-set median recall size for every recall."""

    name = "Global median"

    def fit(self, df):
        """Store the median of ``log_units``.

        Args:
            df (pandas.DataFrame): Training campaigns with ``log_units``.

        Returns:
            GlobalMedian: self.
        """
        self.value_ = float(np.median(df["log_units"]))
        return self

    def predict(self, df):
        """Return the stored median for each row.

        Args:
            df (pandas.DataFrame): Campaigns to predict.

        Returns:
            numpy.ndarray: Predicted log10 units, one per row.
        """
        return np.full(len(df), self.value_)


class HistoryLookup:
    """Median size of the manufacturer's earlier recalls of the same component system.

    Falls back to the manufacturer's earlier recalls, then the component
    system's, then the global median when a group has fewer than
    ``MIN_HISTORY`` earlier recalls. Uses only recalls filed before each row.
    """

    name = "Manufacturer × component lookup"

    def fit(self, df):
        """Store the global median used as the last fallback.

        Args:
            df (pandas.DataFrame): Training campaigns with ``log_units``.

        Returns:
            HistoryLookup: self.
        """
        self.global_ = float(np.median(df["log_units"]))
        return self

    def predict(self, df):
        """Return the lookup prediction for each row.

        Args:
            df (pandas.DataFrame): Campaigns with history features.

        Returns:
            numpy.ndarray: Predicted log10 units, one per row.
        """
        pred = np.full(len(df), self.global_)
        sysm = df["sys_prior_median"].to_numpy(dtype=float)
        pred = np.where(np.isfinite(sysm), sysm, pred)
        ok = (df["mfr_prior_count"] >= MIN_HISTORY).to_numpy()
        pred = np.where(ok, df["mfr_prior_median"].to_numpy(dtype=float), pred)
        ok = (df["mfr_sys_prior_count"] >= MIN_HISTORY).to_numpy()
        return np.where(ok, df["mfr_sys_prior_median"].to_numpy(dtype=float), pred)


class ScopeRule:
    """Vehicles per model line × number of model lines in the recall.

    "Model line" is one make/model/model-year combination listed in the
    report. The per-line size is the manufacturer's median over its earlier
    recalls, or the training-set median when the manufacturer has fewer than
    ``MIN_HISTORY`` earlier recalls.
    """

    name = "Scope rule (per-line size × lines)"

    def fit(self, df):
        """Store the global median vehicles per model line.

        Args:
            df (pandas.DataFrame): Training campaigns with ``log_units`` and
                ``n_make_model_years``.

        Returns:
            ScopeRule: self.
        """
        per_line = df["log_units"] - np.log10(df["n_make_model_years"].clip(lower=1))
        self.global_per_line_ = float(np.median(per_line))
        return self

    def predict(self, df):
        """Return the scope-rule prediction for each row.

        Args:
            df (pandas.DataFrame): Campaigns with history features.

        Returns:
            numpy.ndarray: Predicted log10 units, one per row.
        """
        ok = (df["mfr_prior_count"] >= MIN_HISTORY).to_numpy()
        per_line = np.where(ok, df["mfr_prior_median_per_line"].to_numpy(dtype=float),
                            self.global_per_line_)
        return per_line + np.log10(df["n_make_model_years"].clip(lower=1).to_numpy())


BASELINES = [GlobalMedian, HistoryLookup, ScopeRule]
