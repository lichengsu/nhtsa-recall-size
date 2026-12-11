"""Reproduce every number, table and figure on the webpage.

Usage:
    python run_all.py

Steps:
    1. Load the NHTSA recall snapshot and build one row per vehicle recall.
    2. Model selection: fit on 2010-2021, compare on 2022-2023 (validation).
    3. Final test: refit on 2010-2023, score 2024-2026 recalls once.
    4. Write tables to outputs/, figures to docs/figures/, the fitted model
       to models/, and headline numbers to outputs/key_numbers.json.
"""

import argparse
import re
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from recall import chart_style as cs
from recall import insights
from recall import use_case as uc
from recall.predict import load_bundle
from recall.baselines import BASELINES, GlobalMedian, HistoryLookup, ScopeRule
from recall.evaluate import (LARGE, bootstrap_mae_diff, bootstrap_metric_ci,
                             classification_metrics, regression_metrics)
from recall.features import NUMERIC_FEATURES, build_features
from recall.load_data import RAW_ZIP, TRAIN_END, VALID_END, build_campaigns, read_records
from recall.models import SEED, Ensemble

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "figures"
MODEL_DIR = ROOT / "models"
SYSTEM_SHORT = {
    "ENGINE AND ENGINE COOLING": "Engine cooling", "AIR BAGS": "Air bags",
    "EXTERIOR LIGHTING": "Exterior lighting", "FUEL SYSTEM, GASOLINE": "Fuel system",
    "ELECTRICAL SYSTEM": "Electrical", "SERVICE BRAKES, HYDRAULIC": "Brakes",
    "BACK OVER PREVENTION": "Rear camera", "POWER TRAIN": "Power train",
}
WALKTHROUGH = "26V733000"  # BMW water-pump connector recall, Nov 2026
INTERVAL = (0.10, 0.90)  # 80% prediction interval from validation residuals
FEATURE_LABELS = {
    "mfr_prior_median_per_line": "Mfr's past vehicles per model line",
    "mfr_prior_median": "Mfr's past median recall size",
    "mfr_prior_count": "Mfr's number of past recalls",
    "mfr_sys_prior_median": "Mfr's past size, same component",
    "mfr_sys_prior_count": "Mfr's past recalls, same component",
    "sys_prior_median": "Component's past median size",
    "log_n_make_model_years": "Model lines listed (make/model/year)",
    "log_n_records": "Rows in the report",
    "log_n_model_years": "Model years listed",
    "log_n_models": "Models listed",
    "log_n_makes": "Makes listed",
    "oldest_my_age": "Age of oldest model year",
    "newest_my_age": "Age of newest model year",
    "my_span": "Model-year span",
    "rc_year": "Report year",
    "n_components": "Components listed",
}

import matplotlib.pyplot as plt  # noqa: E402  (after chart_style sets the backend)


def score_all(train, evalset):
    """Fit every baseline and model on ``train`` and predict ``evalset``.

    Args:
        train (pandas.DataFrame): Labelled feature rows to fit on.
        evalset (pandas.DataFrame): Rows to predict.

    Returns:
        tuple[dict[str, numpy.ndarray], Ensemble]: Predictions by method
        name, and the fitted ensemble.
    """
    preds = {B.name: B().fit(train).predict(evalset) for B in BASELINES}
    ens = Ensemble().fit(train)
    r, g = ens.predict_parts(evalset)
    preds["Ridge (text + features)"] = r
    preds["LightGBM (features + text)"] = g
    preds["Ensemble (Ridge + LightGBM)"] = (r + g) / 2
    return preds, ens


def text_ablation(train, evalset):
    """The ensemble without the defect text, to measure what reading the text adds.

    Args:
        train (pandas.DataFrame): Labelled feature rows to fit on.
        evalset (pandas.DataFrame): Rows to predict.

    Returns:
        numpy.ndarray: Predicted log10 units.
    """
    return Ensemble(use_text=False).fit(train).predict(evalset)


def results_table(y, units, preds, ci=False):
    """Regression and large-recall metrics for each method.

    Args:
        y (pandas.Series): True log10 units.
        units (pandas.Series): True vehicle counts.
        preds (dict[str, numpy.ndarray]): Predictions by method.
        ci (bool): Add bootstrap 95% CIs for MAE and PR-AUC.

    Returns:
        pandas.DataFrame: One row per method.
    """
    is_large = (units >= LARGE).astype(int).to_numpy()
    rows = []
    for name, p in preds.items():
        row = {"method": name, **regression_metrics(y, p)}
        if name != GlobalMedian.name:  # constant score cannot rank
            row.update(classification_metrics(is_large, p))
        if ci:
            lo, hi = bootstrap_metric_ci(y.to_numpy(), p, lambda a, b: np.abs(a - b).mean())
            row.update(mae_ci_low=lo, mae_ci_high=hi)
            if name != GlobalMedian.name:
                from sklearn.metrics import average_precision_score
                lo, hi = bootstrap_metric_ci(is_large, p, average_precision_score)
                row.update(pr_auc_ci_low=lo, pr_auc_ci_high=hi)
        rows.append(row)
    return pd.DataFrame(rows)


def segment_table(df, pred_ml, pred_base):
    """MAE of the final model and the scope rule within segments of the test set.

    Args:
        df (pandas.DataFrame): Test rows.
        pred_ml (numpy.ndarray): Ensemble predictions.
        pred_base (numpy.ndarray): Scope-rule predictions.

    Returns:
        pandas.DataFrame: Segment, group, count, both MAEs and mean signed
        error (positive = over-predicts) of the model.
    """
    d = df.assign(err_ml=pred_ml - df["log_units"], err_base=pred_base - df["log_units"])
    d["Manufacturer history"] = pd.cut(d["mfr_prior_count"], [0, 3, 20, np.inf], right=False,
                                       labels=["0-2 earlier recalls", "3-19 earlier recalls",
                                               "20+ earlier recalls"])
    d["Actual size"] = pd.cut(d["units"], [0, 100, 1_000, 10_000, 100_000, np.inf],
                              labels=["<100", "100-999", "1k-9.9k", "10k-99k", "100k+"],
                              right=False)
    d["Report year"] = d["rc_year"].astype(str)
    top_sys = d["primary_system"].value_counts().index[:8]
    d["Component system"] = d["primary_system"].where(d["primary_system"].isin(top_sys),
                                                      "Other")
    rows = []
    for seg in ["Manufacturer history", "Actual size", "Report year", "Component system"]:
        for grp, g in d.groupby(seg, observed=True):
            rows.append({"segment": seg, "group": str(grp), "n": len(g),
                         "mae_model": g["err_ml"].abs().mean(),
                         "mae_scope_rule": g["err_base"].abs().mean(),
                         "bias_model": g["err_ml"].mean()})
    return pd.DataFrame(rows)


def lgbm_importance(ens):
    """Gain importance of the LightGBM member, grouped into readable families.

    Args:
        ens (Ensemble): Fitted ensemble.

    Returns:
        pandas.DataFrame: Feature family and share of total gain.
    """
    cols = ens.lgbm.named_steps["cols"]
    names = cols.get_feature_names_out()
    gain = ens.lgbm.named_steps["model"].booster_.feature_importance("gain")
    fam = []
    for n in names:
        if n.startswith("txt__"):
            fam.append("Defect & consequence text")
        elif n.startswith("sys__"):
            fam.append("Component system")
        elif "missingindicator" in n:
            fam.append("History missing")
        else:
            fam.append(n.split("__", 1)[1])
    fam = [FEATURE_LABELS.get(f, f) for f in fam]
    s = pd.Series(gain, index=fam).groupby(level=0).sum()
    return (s / s.sum()).sort_values(ascending=False).rename("gain_share").rename_axis(
        "feature").reset_index()


def ridge_text_terms(ens, k=15):
    """Text terms with the largest positive and negative Ridge coefficients.

    Args:
        ens (Ensemble): Fitted ensemble.
        k (int): Terms to keep in each direction.

    Returns:
        pandas.DataFrame: Term, coefficient, and direction.
    """
    cols = ens.ridge.named_steps["cols"]
    names = cols.get_feature_names_out()
    coef = ens.ridge.named_steps["model"].coef_
    txt = pd.Series(coef, index=names)
    txt = txt[txt.index.str.startswith("txt__")]
    txt.index = txt.index.str[5:]
    top = txt.sort_values()
    out = pd.concat([top.tail(k)[::-1].rename("coef").to_frame().assign(direction="larger"),
                     top.head(k).rename("coef").to_frame().assign(direction="smaller")])
    return out.reset_index(names="term")


# ---------------------------------------------------------------- figures ---

def fig_distribution(camp):
    """Histogram of recall sizes on a log axis."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bins = np.arange(0, 7.75, 0.25)
    ax.hist(camp["log_units"], bins=bins, color=cs.BLUE, edgecolor=cs.SURFACE, linewidth=1.5)
    ax.set_xticks(range(0, 8))
    ax.set_xticklabels(["1", "10", "100", "1k", "10k", "100k", "1M", "10M"])
    ax.axvline(np.log10(LARGE), color=cs.INK_SECONDARY, linewidth=1, linestyle="--")
    ax.text(np.log10(LARGE) + 0.07, ax.get_ylim()[1] * 0.92, "100k+ = large recall",
            color=cs.INK_SECONDARY, fontsize=9)
    ax.set_xlabel("Vehicles covered by the recall (log scale)")
    ax.set_ylabel("Recalls")
    ax.set_title("Recall sizes span seven orders of magnitude")
    cs.save(fig, FIG / "size_distribution.png")


def fig_model_comparison(test_tbl):
    """Horizontal bars of test MAE with bootstrap CIs."""
    t = test_tbl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    colors = [cs.BLUE if "Ensemble" in m else (cs.AQUA if ("Ridge" in m or "LightGBM" in m)
              else cs.NEUTRAL) for m in t["method"]]
    y = np.arange(len(t))
    ax.barh(y, t["typical_factor"], color=colors, height=0.6)
    for yi, (f, w2, w10) in enumerate(zip(t["typical_factor"], t["within_2x"], t["within_10x"])):
        ax.text(f + 0.1, yi, f"{f:.1f}×   ({w10:.0%} within 10×)", va="center",
                color=cs.INK_SECONDARY, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(t["method"])
    ax.set_xlabel("Typical error: predicted ÷ actual, either direction (median, ×)")
    ax.set_xlim(1, max(t["typical_factor"]) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("Test set (2024–2026): typical miss of each method")
    cs.save(fig, FIG / "model_comparison.png")


def fig_scatter(test, p_ml, p_base):
    """Predicted vs actual for scope rule and model, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), sharex=True, sharey=True)
    for ax, p, title, color in [(axes[0], p_base, "Scope rule (non-AI)", cs.NEUTRAL),
                                (axes[1], p_ml, "Ensemble model", cs.BLUE)]:
        ax.scatter(test["log_units"], p, s=9, alpha=0.35, color=color, linewidths=0)
        ax.plot([0, 7.5], [0, 7.5], color=cs.INK_SECONDARY, linewidth=1)
        for k in (-1, 1):
            ax.plot([0, 7.5], [k, 7.5 + k], color=cs.MUTED, linewidth=0.8, linestyle="--")
        ax.set_xlim(0, 7.5)
        ax.set_ylim(0, 7.5)
        ticks = range(0, 8)
        lab = ["1", "10", "100", "1k", "10k", "100k", "1M", "10M"]
        ax.set_xticks(ticks)
        ax.set_xticklabels(lab)
        ax.set_yticks(ticks)
        ax.set_yticklabels(lab)
        ax.set_title(title)
        ax.set_xlabel("Actual vehicles")
    axes[0].set_ylabel("Predicted vehicles")
    axes[1].text(0.2, 7.0, "dashed lines = 10× off", color=cs.INK_SECONDARY, fontsize=8.5)
    cs.save(fig, FIG / "predicted_vs_actual.png")


def fig_pr(test, scores):
    """Precision-recall curves for flagging 100k+ recalls."""
    is_large = (test["units"] >= LARGE).astype(int)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    styles = {"Ensemble (Ridge + LightGBM)": cs.BLUE,
              "Scope rule (per-line size × lines)": cs.ORANGE,
              "Manufacturer × component lookup": cs.NEUTRAL}
    for name, color in styles.items():
        prec, rec, _ = precision_recall_curve(is_large, scores[name])
        ap = classification_metrics(is_large, scores[name])["pr_auc"]
        ax.plot(rec, prec, color=color, linewidth=2, label=f"{name}  (PR-AUC {ap:.2f})")
    ax.axhline(is_large.mean(), color=cs.MUTED, linewidth=1, linestyle=":")
    ax.text(0.98, is_large.mean() + 0.02, f"base rate {is_large.mean():.0%}", ha="right",
            color=cs.INK_SECONDARY, fontsize=8.5)
    ax.set_xlabel("Recall: share of large recalls caught")
    ax.set_ylabel("Precision: share of flags that are large")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Flagging 100k+ recalls on the test set")
    cs.save(fig, FIG / "large_recall_pr.png")


def fig_segments(seg):
    """MAE by manufacturer history and by actual size, model vs scope rule."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, name in zip(axes, ["Manufacturer history", "Actual size"]):
        s = seg[seg["segment"] == name].reset_index(drop=True)
        x = np.arange(len(s))
        w = 0.38
        ax.bar(x - w / 2 - 0.01, s["mae_scope_rule"], w, color=cs.NEUTRAL, label="Scope rule")
        ax.bar(x + w / 2 + 0.01, s["mae_model"], w, color=cs.BLUE, label="Ensemble model")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(s["group"], s["n"])], fontsize=8.5)
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean abs. error (log10 units)")
    axes[0].legend(fontsize=8.5)
    cs.save(fig, FIG / "error_by_segment.png")


def fig_importance(imp, terms):
    """Feature-family gain shares and top Ridge text terms."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    top = imp.head(10).iloc[::-1]
    axes[0].barh(top["feature"], top["gain_share"], color=cs.BLUE, height=0.6)
    axes[0].set_xlabel("Share of LightGBM split gain")
    axes[0].set_title("What the tree model leans on")
    axes[0].grid(axis="y", visible=False)
    t = pd.concat([terms[terms.direction == "larger"].head(8),
                   terms[terms.direction == "smaller"].head(8)[::-1]]).iloc[::-1]
    colors = [cs.BLUE if c > 0 else cs.ORANGE for c in t["coef"]]
    axes[1].barh(t["term"], t["coef"], color=colors, height=0.6)
    axes[1].axvline(0, color=cs.AXIS, linewidth=0.8)
    axes[1].set_xlabel("Ridge coefficient (+ = larger recall)")
    axes[1].set_title("Words that move the size estimate")
    axes[1].grid(axis="y", visible=False)
    cs.save(fig, FIG / "drivers.png")


def fig_concentration(conc):
    """Cumulative share of recalled vehicles vs. share of recalls (largest first)."""
    x, y = conc.attrs["curve"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(x * 100, y * 100, color=cs.BLUE, linewidth=2)
    for _, r in conc[conc["top_share_of_recalls"].isin([0.01, 0.05])].iterrows():
        px, py = r["top_share_of_recalls"] * 100, r["share_of_vehicles"] * 100
        ax.plot([px], [py], "o", color=cs.BLUE, markersize=7, markeredgecolor=cs.SURFACE,
                markeredgewidth=2)
        ax.annotate(f"Top {px:.0f}% of recalls = {py:.0f}% of vehicles", (px, py),
                    xytext=(px + 2.5, py - 4), color=cs.INK, fontsize=9)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Share of recall campaigns, largest first (%)")
    ax.set_ylabel("Cumulative share of\nvehicles recalled (%)")
    ax.set_title("A small share of campaigns drives most recall volume")
    cs.save(fig, FIG / "exposure_concentration.png")


def fig_components(comp):
    """Share of recalls vs. share of vehicles recalled, by component system."""
    t = comp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(t))
    h = 0.38
    ax.barh(y + h / 2 + 0.01, t["share_of_recalls"] * 100, h, color=cs.NEUTRAL,
            label="Share of recall campaigns")
    ax.barh(y - h / 2 - 0.01, t["share_of_vehicles"] * 100, h, color=cs.BLUE,
            label="Share of vehicles recalled")
    ax.set_yticks(y)
    ax.set_yticklabels([s.title().replace("Back Over", "Backover") for s in t["primary_system"]])
    ax.set_xlabel("% of total, 2010–2026")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("Air bags and electrical systems dominate recalled volume")
    cs.save(fig, FIG / "exposure_by_component.png")


def fig_drivers(drv):
    """Median recall size by each exposure driver, small multiples."""
    names = ["Model years covered", "Years from first affected model year to filing",
             "Brands sharing the part", "Who initiated the recall"]
    titles = ["Model years covered", "Years from first affected\nmodel year to filing",
              "Brands sharing the part", "Who initiated the recall"]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.6), sharey=True)
    for ax, name, title in zip(axes, names, titles):
        t = drv[drv["driver"] == name]
        x = np.arange(len(t))
        ax.bar(x, t["median_vehicles"], color=cs.BLUE, width=0.62)
        for xi, (m, lg) in enumerate(zip(t["median_vehicles"], t["share_large"])):
            ax.text(xi, m * 1.15, f"{m:,.0f}", ha="center", fontsize=8, color=cs.INK_SECONDARY)
        ax.set_xticks(x)
        labels = [lv.replace("NHTSA ", "NHTSA\n") for lv in t["level"]]
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylim(50, 40000)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: {100: "100", 1000: "1k", 10000: "10k"}.get(int(round(v)), "")))
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Median vehicles per recall (log)")
    cs.save(fig, FIG / "exposure_drivers.png")


def fig_triage(board, threshold, month):
    """Monthly triage board: forecast, 80% range and actual for the top recalls."""
    t = board.head(12).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    y = np.arange(len(t))
    ax.hlines(y, t["range_low"], t["range_high"], color=cs.BLUE, alpha=0.35, linewidth=5)
    ax.plot(t["forecast"], y, "o", color=cs.BLUE, markersize=7, label="Forecast (80% range shaded)",
            markeredgecolor=cs.SURFACE, markeredgewidth=1.5)
    ax.plot(t["actual"], y, "D", color=cs.ORANGE, markersize=6, label="Actual (reported later)",
            markeredgecolor=cs.SURFACE, markeredgewidth=1.5)
    ax.axvline(threshold, color=cs.INK_SECONDARY, linestyle="--", linewidth=1)
    ax.text(threshold * 1.1, len(t) - 0.35, f"Escalation threshold: {threshold:,.0f} vehicles",
            fontsize=8.5, color=cs.INK_SECONDARY, va="bottom")
    ax.set_ylim(-0.7, len(t) + 0.2)

    def short_mfr(m):
        return re.split(r" Motor| of North| Cars|,|\(", m)[0].strip()

    def short_sys(c):
        return SYSTEM_SHORT.get(c, c.capitalize())

    labels = [f"{int(r)}. {short_mfr(m)} · {short_sys(c)}"
              for r, m, c in zip(t["rank"], t["manufacturer"], t["component"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(10, 1e7)
    ax.set_xticks([10, 100, 1e3, 1e4, 1e5, 1e6, 1e7])
    ax.set_xticklabels(["10", "100", "1k", "10k", "100k", "1M", "10M"])
    ax.set_xlabel("Vehicles (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title(f"Recall triage board: 12 highest forecasts, {pd.Period(month).strftime('%B %Y')}")
    cs.save(fig, FIG / "use_case_triage.png")


def main(data_path=RAW_ZIP):
    """Run the full pipeline and write all outputs.

    Args:
        data_path (pathlib.Path): NHTSA recall zip; defaults to the committed
            10 Dec 2026 snapshot that the webpage numbers come from.

    Returns:
        None. Writes outputs/, docs/figures/ and models/.
    """
    for d in (OUT, FIG, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    cs.apply()
    np.random.seed(SEED)

    print("Loading", Path(data_path).name)
    records = read_records(data_path)
    camp = build_campaigns(records)
    feats = build_features(camp)
    train = feats[feats["split"] == "train"]
    valid = feats[feats["split"] == "valid"]
    test = feats[feats["split"] == "test"]
    trainval = feats[feats["split"] != "test"]
    print(f"Recalls: train {len(train)}, validation {len(valid)}, test {len(test)}")

    # ---- model selection on validation (fit on 2010-2021) -------------------
    vpreds, ens_v = score_all(train, valid)
    val_tbl = results_table(valid["log_units"], valid["units"], vpreds)
    val_tbl.to_csv(OUT / "validation_results.csv", index=False)
    resid = valid["log_units"].to_numpy() - vpreds["Ensemble (Ridge + LightGBM)"]
    q_lo, q_hi = np.quantile(resid, INTERVAL)

    # ---- final test (fit on 2010-2023, score 2024-2026 once) ----------------
    tpreds, ens = score_all(trainval, test)
    test_tbl = results_table(test["log_units"], test["units"], tpreds, ci=True)
    test_tbl.to_csv(OUT / "test_results.csv", index=False)
    p_ml = tpreds["Ensemble (Ridge + LightGBM)"]
    p_notext = text_ablation(trainval, test)
    abl_tbl = results_table(test["log_units"], test["units"],
                            {"Ensemble without text": p_notext, "Ensemble with text": p_ml})
    abl_tbl.to_csv(OUT / "test_text_ablation.csv", index=False)
    diff_text = bootstrap_mae_diff(test["log_units"], p_ml, p_notext)
    p_scope = tpreds[ScopeRule.name]
    p_lookup = tpreds[HistoryLookup.name]
    diff_scope = bootstrap_mae_diff(test["log_units"], p_ml, p_scope)
    diff_lookup = bootstrap_mae_diff(test["log_units"], p_ml, p_lookup)
    diff_notext_scope = bootstrap_mae_diff(test["log_units"], p_notext, p_scope)
    inside = ((test["log_units"] >= p_ml + q_lo) & (test["log_units"] <= p_ml + q_hi)).mean()

    seg = segment_table(test, p_ml, p_scope)
    seg.to_csv(OUT / "test_segments.csv", index=False)
    imp = lgbm_importance(ens)
    imp.to_csv(OUT / "lgbm_feature_importance.csv", index=False)
    terms = ridge_text_terms(ens)
    terms.to_csv(OUT / "ridge_text_terms.csv", index=False)

    miss = test.assign(pred_units=np.round(10 ** p_ml).astype(int),
                       scope_rule_units=np.round(10 ** p_scope).astype(int),
                       abs_err_log10=np.abs(p_ml - test["log_units"]))
    miss = miss.sort_values("abs_err_log10", ascending=False).head(12)
    miss[["rc_date", "manufacturer", "primary_system", "n_make_model_years", "units",
          "pred_units", "scope_rule_units", "abs_err_log10", "defect_text"]].assign(
        defect_text=lambda d: d["defect_text"].str.slice(0, 220)
    ).to_csv(OUT / "test_worst_misses.csv")

    preds_out = test[["rc_date", "manufacturer", "primary_system", "n_make_model_years",
                      "units"]].assign(model_pred=np.round(10 ** p_ml).astype(int),
                                       scope_rule_pred=np.round(10 ** p_scope).astype(int),
                                       lookup_pred=np.round(10 ** p_lookup).astype(int))
    preds_out.to_csv(OUT / "test_predictions.csv")

    # ---- operating rules for the use case (thresholds set on validation) -----
    esc_model = uc.escalation_threshold(valid["units"], vpreds["Ensemble (Ridge + LightGBM)"])
    esc_scope = uc.escalation_threshold(valid["units"], vpreds[ScopeRule.name])
    is_large_t = (test["units"] >= LARGE).to_numpy()
    escalation = {}
    for name, thr, p in (("model", esc_model, p_ml), ("scope_rule", esc_scope, p_scope)):
        flag = 10 ** p >= thr
        escalation[name] = {"threshold_vehicles": thr, "flagged": int(flag.sum()),
                            "flag_share": float(flag.mean()),
                            "precision": float(is_large_t[flag].mean()),
                            "recall": float(is_large_t[flag].sum() / is_large_t.sum())}
    review = uc.monthly_review_capture(test, p_ml, p_scope)

    # ---- where recall exposure comes from (all recalls, descriptive) ---------
    conc = insights.concentration(camp)
    conc.to_csv(OUT / "exposure_concentration.csv", index=False)
    comp = insights.by_component(camp)
    comp.to_csv(OUT / "exposure_by_component.csv", index=False)
    drv = insights.by_driver(feats)
    drv.to_csv(OUT / "exposure_drivers.csv", index=False)
    origin = insights.by_origin(camp)
    origin.to_csv(OUT / "exposure_by_origin.csv", index=False)
    sw_trend = insights.software_trend(camp)

    # ---- figures -------------------------------------------------------------
    fig_concentration(conc)
    fig_components(comp)
    fig_drivers(drv)
    fig_distribution(camp)
    fig_model_comparison(test_tbl)
    fig_scatter(test, p_ml, p_scope)
    fig_pr(test, tpreds)
    fig_segments(seg)
    fig_importance(imp, terms)

    # ---- model bundle for predict.py ----------------------------------------
    # History = every labelled recall in the snapshot, so a new report is compared
    # with the manufacturer's full track record (labels are public at filing).
    history = camp[["rc_date", "manufacturer", "primary_system", "log_units",
                    "n_make_model_years"]].copy()
    known_systems = set(trainval["systems"].str.split("|").explode())
    joblib.dump({"ensemble": ens, "interval_log10": (float(q_lo), float(q_hi)),
                 "scope_rule": ScopeRule().fit(trainval), "history": history,
                 "known_systems": known_systems, "numeric_features": NUMERIC_FEATURES,
                 "trained_through": str(VALID_END.date()), "large_threshold": LARGE,
                 "escalation_threshold": esc_model},
                MODEL_DIR / "recall_size_model.joblib")

    # ---- use case: score the latest complete month with the deployed tool ----
    bundle = load_bundle()
    last = camp["rc_date"].max()
    month = (last.to_period("M") - (0 if last.is_month_end else 1)).strftime("%Y-%m")
    board = uc.score_month(records, camp, bundle, month)
    board.to_csv(OUT / f"use_case_{month}.csv", index=False)
    # Walk-through case, chosen for illustration because it combines the exposure
    # drivers of Section 3 (shared part, many model years, long time in the field).
    case_id = WALKTHROUGH if WALKTHROUGH in set(board["campaign"]) else board.iloc[0]["campaign"]
    case_report = uc.report_from_records(records, case_id)
    with open(ROOT / "examples" / f"use_case_{case_id}.json", "w", encoding="utf-8") as fh:
        json.dump(case_report, fh, indent=2)
    fig_triage(board, esc_model, month)

    # ---- headline numbers ----------------------------------------------------
    t = test_tbl.set_index("method")
    v = val_tbl.set_index("method")
    key = {
        "data": {
            "source_file": Path(data_path).name,
            "vehicle_recalls": int(len(camp)),
            "dropped_invalid": int(camp.attrs.get("dropped_invalid", 0)),
            "first_report": str(camp["rc_date"].min().date()),
            "last_report": str(camp["rc_date"].max().date()),
            "median_units": float(camp["units"].median()),
            "max_units": int(camp["units"].max()),
            "share_large": float((camp["units"] >= LARGE).mean()),
            "manufacturers": int(feats["mfr_norm"].nunique()),
            "split_rows": {"train": len(train), "valid": len(valid), "test": len(test)},
            "split_dates": {"train_end": str(TRAIN_END.date()), "valid_end": str(VALID_END.date())},
        },
        "exposure": {
            "total_vehicles_recalled": int(camp["units"].sum()),
            "share_of_vehicles_in_large_recalls": float(
                camp.loc[camp["units"] >= LARGE, "units"].sum() / camp["units"].sum()),
            "concentration": conc.round(4).to_dict(orient="records"),
            "by_origin": origin.round(4).to_dict(orient="records"),
            "software_share_of_recalls": sw_trend,
        },
        "use_case": {
            "escalation": escalation,
            "monthly_review_top10pct": review,
            "month": month,
            "month_recalls": int(len(board)),
            "month_large": int((board["actual"] >= LARGE).sum()),
            "month_escalated": int(board["escalate"].sum()),
            "month_escalated_large": int((board["escalate"] & (board["actual"] >= LARGE)).sum()),
            "walkthrough_campaign": case_id,
            "walkthrough": board[board["campaign"] == case_id].iloc[0].to_dict(),
        },
        "validation": v.round(4).to_dict(orient="index"),
        "test": t.round(4).to_dict(orient="index"),
        "test_text_ablation": abl_tbl.set_index("method").round(4).to_dict(orient="index"),
        "test_mae_diff_text_vs_no_text": diff_text,
        "test_mae_diff_no_text_vs_scope_rule": diff_notext_scope,
        "test_mae_diff_vs_scope_rule": diff_scope,
        "test_mae_diff_vs_lookup": diff_lookup,
        "interval_80": {"log10_low": float(q_lo), "log10_high": float(q_hi),
                        "factor_low": float(10 ** q_lo), "factor_high": float(10 ** q_hi),
                        "test_coverage": float(inside)},
    }
    with open(OUT / "key_numbers.json", "w") as fh:
        json.dump(key, fh, indent=2, default=float)

    pd.set_option("display.width", 200)
    cols = ["typical_factor", "mae_log10", "within_2x", "within_10x", "spearman", "pr_auc",
            "precision_at_top", "recall_at_top"]
    print("\nValidation (fit 2010-2021, scored 2022-2023)")
    print(val_tbl.set_index("method")[cols].round(3).to_string())
    print("\nTest (fit 2010-2023, scored 2024-2026)")
    print(test_tbl.set_index("method")[cols + ["mae_ci_low", "mae_ci_high"]].round(3).to_string())
    print("\nText ablation (test)")
    print(abl_tbl.set_index("method")[cols].round(3).to_string())
    print("With-text minus no-text MAE:", {k: round(x, 3) for k, x in diff_text.items()})
    print("No-text minus scope rule MAE:",
          {k: round(x, 3) for k, x in diff_notext_scope.items()})
    print("\nEnsemble MAE minus scope rule MAE:", {k: round(x, 3) for k, x in diff_scope.items()})
    print("Escalation rules (test):", {k: {a: round(b, 3) for a, b in v_.items()}
                                       for k, v_ in escalation.items()})
    print("Monthly top-10% review (test):", review)
    print(f"Use case {month}: {len(board)} recalls; walkthrough {case_id}")
    print(board.head(10).to_string(index=False))
    print(f"80% interval: x{10 ** q_lo:.2f} to x{10 ** q_hi:.2f}; test coverage {inside:.1%}")
    print("Wrote outputs/, docs/figures/, models/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=RAW_ZIP,
                        help="recall zip to use (default: committed snapshot)")
    main(parser.parse_args().data)
