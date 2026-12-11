# Recall Exposure Planning

Code for 15.561 Homework 4. It has two parts:

1. **Exposure analysis:** where U.S. vehicle recall volume comes from (concentration, component systems, and the characteristics of large recalls), using every NHTSA vehicle recall filed in 2010–2026.
2. **Recall-size forecast:** a model that predicts **how many vehicles a new recall will cover** from the defect report alone (manufacturer, vehicles listed, component, defect text). It is compared with rule-based methods on recalls filed in 2024–2026.
3. **Application:** the deployed tool scores every recall filed in November 2026 as an OEM escalation screen, with a walkthrough of one campaign.

**Webpage with the findings:** https://lichengsu.github.io/nhtsa-recall-size/

## Data

- **Source:** NHTSA Office of Defects Investigation recall flat file, [`FLAT_RCL_POST_2010.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip). Field definitions are in [`RCL.txt`](https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt), and the overview is at [nhtsa.gov/nhtsa-datasets-and-apis](https://www.nhtsa.gov/nhtsa-datasets-and-apis). This is public U.S. DOT data.
- **Snapshot:** downloaded 10 Dec 2026 and committed unmodified as `data/raw/FLAT_RCL_POST_2010.zip` (15 MB). NHTSA updates the file daily, so the committed copy is what makes the numbers reproducible.
- **Unit of analysis:** one row per vehicle recall campaign (13,817 recalls from 2010–2026). Equipment, tire, and child-seat recalls are excluded.
- **Label:** `POTAFF`, the potential number of vehicles affected, modelled as log10(vehicles).

## Reproduce the results

Python 3.10+ (developed on 3.12).

```bash
git clone https://github.com/lichengsu/nhtsa-recall-size.git
cd nhtsa-recall-size
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux), then:

```bash
pip install -r requirements.txt
python run_all.py          # ~1 minute: figures, tables, model, key numbers
python -m pytest -q        # 27 tests
```

`run_all.py` reads the committed snapshot and regenerates every figure in `docs/figures/` and every table in `outputs/`. It prints the validation and test tables and writes the headline numbers to `outputs/key_numbers.json`. It also saves the fitted model to `models/recall_size_model.joblib`, which `predict.py` uses and which is not committed. Results are deterministic (seed 561). Expected console output is in `outputs/run_log.txt`.

To try a newer NHTSA file (the numbers will differ slightly from the webpage):

```bash
python download_data.py
python run_all.py --data data/latest/FLAT_RCL_POST_2010.zip
```

## Predicting a new recall

```bash
python predict.py examples/example_recall.json
```

Input is a JSON object:

| Field | Required | Example |
|---|---|---|
| `manufacturer` | yes | `"Honda (American Honda Motor Co.)"` |
| `vehicles` | yes | `[{"make": "HONDA", "model": "CR-V", "year": 2024}, ...]` |
| `components` | yes | `["ELECTRICAL SYSTEM: 12V/24V/48V BATTERY: CABLES"]` (the part before `:` is the system) |
| `defect_summary`, `consequence_summary` | recommended | free text |
| `report_date` | no (default today) | `"2026-11-20"` |
| `influenced_by` | no (default `MFR`) | `MFR`, `ODI` or `OVSC` |
| `fmvss`, `do_not_drive`, `park_outside` | no | `"208"`, `true`, `false` |

The output is the predicted vehicle count, an 80% range, a 100k+ "large recall" flag, an `escalate` flag (forecast at or above 14,408 vehicles, the threshold set on validation data to catch 80% of 100k+ recalls), the scope-rule estimate for comparison, and any warnings. Invalid input exits with code 2 and a message naming the bad field (see `examples/bad_recall.json`). A missing model exits with code 3.

## Where each result on the webpage comes from

| Webpage item | Produced by | Output file |
|---|---|---|
| Exposure: Fig 1 concentration | `insights.concentration`, `fig_concentration` | `docs/figures/exposure_concentration.png`, `outputs/exposure_concentration.csv` |
| Exposure: Fig 2 component systems | `insights.by_component`, `fig_components` | `docs/figures/exposure_by_component.png`, `outputs/exposure_by_component.csv` |
| Exposure: Fig 3 and drivers table | `insights.by_driver`, `fig_drivers` | `docs/figures/exposure_drivers.png`, `outputs/exposure_drivers.csv` |
| Exposure: defect-origin table, software trend | `insights.by_origin`, `insights.software_trend` | `outputs/exposure_by_origin.csv`, `outputs/key_numbers.json` → `exposure` |
| Headline stats, results table, CIs | `run_all.py` → `results_table`, `bootstrap_*` in `recall/evaluate.py` | `outputs/test_results.csv`, `outputs/key_numbers.json` |
| Validation results (model selection) | `run_all.py` | `outputs/validation_results.csv` |
| Fig A1: size distribution | `fig_distribution` | `docs/figures/size_distribution.png` |
| Fig 4: typical error by method | `fig_model_comparison` | `docs/figures/model_comparison.png` |
| Fig 5: forecast vs actual | `fig_scatter` | `docs/figures/predicted_vs_actual.png`, `outputs/test_predictions.csv` |
| Fig 6: large-recall PR curves | `fig_pr` | `docs/figures/large_recall_pr.png` |
| Text ablation | `text_ablation` | `outputs/test_text_ablation.csv` |
| Fig 7: model drivers | `lgbm_importance`, `ridge_text_terms` | `docs/figures/drivers.png`, `outputs/lgbm_feature_importance.csv`, `outputs/ridge_text_terms.csv` |
| 80% range coverage | `run_all.py` | `outputs/key_numbers.json` → `interval_80` |
| Fig 9 and failure analysis | `segment_table`, worst-miss export | `docs/figures/error_by_segment.png`, `outputs/test_segments.csv`, `outputs/test_worst_misses.csv` |
| Section 6: escalation threshold, 36-month screening results | `recall/use_case.py` (`escalation_threshold`, `monthly_review_capture`) | `outputs/key_numbers.json` → `use_case` |
| Fig 8: November 2026 triage board | `use_case.score_month`, `fig_triage` (runs the `predict.py` tool on each filed report) | `docs/figures/use_case_triage.png`, `outputs/use_case_2026-11.csv` |
| BMW walkthrough | `use_case.report_from_records` | `examples/use_case_26V733000.json`; run `python predict.py examples/use_case_26V733000.json` |
| Data counts (13,817 recalls, splits) | `recall/load_data.py` | `outputs/key_numbers.json` → `data` |

## Repository layout

```
data/raw/             NHTSA snapshot (zip) and its field definitions (RCL.txt)
recall/
  load_data.py        Reads the zip, checks the layout, builds one row per vehicle recall, time split
  features.py         Scope, model-year and flag features; text cleaning (masks counts);
                      manufacturer history computed only from strictly earlier recalls
  baselines.py        Non-AI rules: global median, manufacturer x component lookup, scope rule
  models.py           Ridge (TF-IDF), LightGBM (features + SVD text), and their average
  evaluate.py         Log-scale error metrics, PR-AUC, bootstrap confidence intervals
  insights.py         Exposure analysis: concentration, components, drivers, defect origin
  use_case.py         Application: rebuild tool inputs from filed reports, monthly triage, escalation threshold
  predict.py          Input validation and scoring for one new recall
  chart_style.py      Shared matplotlib style
run_all.py            Runs everything; writes outputs/, docs/figures/, models/
predict.py            Command-line scorer for a JSON recall description
download_data.py      Optional: fetch the latest NHTSA file into data/latest/
tests/                pytest suite: bad inputs, leakage guards, metrics, exposure analysis, end-to-end
examples/             A valid and an invalid recall description, and the Section 6 walkthrough input
docs/                 The webpage (GitHub Pages) and its figures
outputs/              Tables and key numbers behind the webpage
```

## Evaluation design in brief

- **Time-based split:** train on reports filed 2010–2021, validate on 2022–2023 (all model and setting choices), and test once on Jan 2024 – Dec 2026 after refitting on 2010–2023.
- **Leakage controls:** counts written in the text are masked. Corrective-action text, notes, and notification dates are excluded because they are written after filing. Production dates are excluded because their availability changes by year. Manufacturer history uses only recalls filed strictly before each report.
- **Baselines get the same history** as the model, so the comparison is like for like.

No API keys or credentials are used anywhere in this project.
