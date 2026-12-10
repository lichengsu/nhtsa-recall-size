"""ML models: a linear text + features model and a gradient-boosted tree model."""

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import NUMERIC_FEATURES

SEED = 561


def _split_systems(s):
    """Split the '|'-joined component systems into tokens."""
    return [t for t in s.split("|") if t]


def _columns(text_branch):
    """Shared column transformer; only the text branch differs between models."""
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler())
    systems = CountVectorizer(tokenizer=_split_systems, lowercase=False,
                              token_pattern=None, binary=True, min_df=5)
    parts = [("num", numeric, NUMERIC_FEATURES), ("sys", systems, "systems")]
    if text_branch is not None:
        parts.append(("txt", text_branch, "text"))
    return ColumnTransformer(parts)


def _tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40000,
                           sublinear_tf=True, stop_words="english")


def ridge_regressor(alpha=3.0, use_text=True):
    """Linear model: TF-IDF text + scaled numeric + component systems.

    Args:
        alpha (float): Ridge penalty strength.
        use_text (bool): False drops the text branch (ablation).

    Returns:
        sklearn.pipeline.Pipeline: Unfitted regressor on log10 units.
    """
    return Pipeline([("cols", _columns(_tfidf() if use_text else None)),
                     ("model", Ridge(alpha=alpha))])


def lgbm_regressor(n_components=64, use_text=True, **params):
    """Gradient-boosted trees on numeric features + compressed text (SVD of TF-IDF).

    Args:
        n_components (int): SVD dimensions kept from the TF-IDF text matrix.
        use_text (bool): False drops the text branch (ablation).
        **params: Overrides for ``LGBMRegressor``.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted regressor on log10 units.
    """
    text = (make_pipeline(_tfidf(), TruncatedSVD(n_components, random_state=SEED))
            if use_text else None)
    base = dict(n_estimators=600, learning_rate=0.03, num_leaves=31,
                min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbose=-1)
    base.update(params)
    return Pipeline([("cols", _columns(text)), ("model", LGBMRegressor(**base))])


def logistic_classifier(C=1.0):
    """Linear classifier for 'large recall' (>= 100k vehicles).

    Args:
        C (float): Inverse L2 penalty strength.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted classifier.
    """
    return Pipeline([("cols", _columns(_tfidf())),
                     ("model", LogisticRegression(C=C, max_iter=3000,
                                                  class_weight="balanced"))])


def lgbm_classifier(n_components=64, **params):
    """Gradient-boosted classifier for 'large recall' (>= 100k vehicles).

    Args:
        n_components (int): SVD dimensions kept from the TF-IDF text matrix.
        **params: Overrides for ``LGBMClassifier``.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted classifier.
    """
    text = make_pipeline(_tfidf(), TruncatedSVD(n_components, random_state=SEED))
    base = dict(n_estimators=500, learning_rate=0.03, num_leaves=15,
                min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbose=-1)
    base.update(params)
    return Pipeline([("cols", _columns(text)), ("model", LGBMClassifier(**base))])


def predict_clipped(model, df, lo=0.0, hi=8.0):
    """Predict log10 units, clipped to 1 – 100 million vehicles.

    Args:
        model (sklearn.pipeline.Pipeline): Fitted regressor.
        df (pandas.DataFrame): Feature table.
        lo (float): Lowest allowed log10 prediction.
        hi (float): Highest allowed log10 prediction.

    Returns:
        numpy.ndarray: Clipped log10 predictions.
    """
    return np.clip(model.predict(df), lo, hi)


class Ensemble:
    """Average of the Ridge and LightGBM predictions (log10 units)."""

    def __init__(self, use_text=True):
        self.ridge = ridge_regressor(alpha=3.0, use_text=use_text)
        self.lgbm = lgbm_regressor(objective="l1", use_text=use_text)

    def fit(self, df):
        """Fit both members on ``df`` with target ``log_units``.

        Args:
            df (pandas.DataFrame): Feature table with ``log_units``.

        Returns:
            Ensemble: self.
        """
        self.ridge.fit(df, df["log_units"])
        self.lgbm.fit(df, df["log_units"])
        return self

    def predict_parts(self, df):
        """Return each member's clipped prediction.

        Args:
            df (pandas.DataFrame): Feature table.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: Ridge and LightGBM predictions.
        """
        return predict_clipped(self.ridge, df), predict_clipped(self.lgbm, df)

    def predict(self, df):
        """Return the averaged prediction.

        Args:
            df (pandas.DataFrame): Feature table.

        Returns:
            numpy.ndarray: Predicted log10 units.
        """
        r, g = self.predict_parts(df)
        return (r + g) / 2
