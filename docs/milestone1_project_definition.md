# Milestone 1 — Project Definition

**Title:** WASH-Risk: Machine Learning-Based Early Warning of Countries at Risk of Missing 2030 Drinking-Water and Sanitation Targets
**Module:** CS5998 Capstone Project · **Application name:** WASHGuard

| Bounded choice | Selection |
|---|---|
| Problem type | Binary classification (HIGH / LOW risk of missing the 2030 target), with probability output |
| Data type | Tabular country-year panel (time series per country), 2000–2024 |
| Technique category | Supervised machine learning + explainable AI (SHAP, LIME) |
| System context | Reproducible data pipeline + interactive decision-support dashboard (Streamlit) |

## 1. Problem statement
SDG 6 commits countries to universal access to drinking water and sanitation by 2030. According to the JMP, progress is uneven, and a ranking by current coverage alone misses trajectory. A country can have high coverage but stagnating progress, or low coverage with rapid gains. This project asks: *using only information available at year t, will a country's realised progress over the next six years fall short of the pace needed to reach universal (≥99%) basic coverage by 2030?* It produces a calibrated risk probability and an explanation for each country, so monitoring agencies can focus attention early.

**Project objectives.**
1. Build an automated, reproducible pipeline that collects and integrates JMP WASH data and World Bank WDI indicators.
2. Engineer leakage-free features describing current coverage, inequality, momentum and distance from the 2030 target.
3. Construct a defensible HIGH/LOW risk label and train and compare several classifiers against simple baselines, including the JMP-style trend rule.
4. Explain the predictions globally and per country (SHAP, LIME).
5. Deliver an interactive early-warning dashboard (WASHGuard) showing each country's 2030 risk, probability and main risk factors.

## 2. Data sources (public, no Kaggle)
- **WHO/UNICEF JMP 2025 household database** (`washdata.org`, world file `JMP_2025_WLD.xlsx`): 232 countries and areas, 2000–2024. It gives basic, limited, unimproved, no-service and safely managed service levels, national/urban/rural, for water and sanitation.
  - Feasibility check: basic national coverage is ~99% complete, rural/urban ~76–82%, safely managed 65–70%.
  - Hygiene is **excluded** (<50% complete, mostly starting ~2009).
- **World Bank WDI API** (no key): GDP per capita (constant 2015 US$), population and its growth, urban %, electricity access, health expenditure (% GDP), and ODA per capita. Coverage is 86–100%, except ODA at 66%.
- The two sources are joined on ISO3 codes. 18 small territories have no WDI data.

## 3. Intended methods (linked to programme modules)
- **Data engineering / wrangling:**
  - automated acquisition and caching
  - ISO3 integration and quality checks (range, duplicates, jumps)
  - causal forward-fill, with no future information used
  - missingness documentation
- **Feature engineering (time-series):** current levels, urban–rural gaps, 5-year and recent pace, acceleration, target distance (required pace, pace ratio, projected 2030 gap), and socioeconomic and context features. About 60 features in 4 nested groups.
- **Target construction:** for origin year t, HIGH RISK = realised coverage at t+6 is below the straight-line path from v(t) to 99% in 2030. This produces ~2,100–2,400 labelled country-origin rows per service. Leakage is avoided by construction and checked by unit tests.
- **Machine learning:** majority baseline and JMP trend-rule baseline, then nine models: Logistic Regression, SVM, neural network (MLP), Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost and a stacking ensemble. Randomised hyperparameter search on validation log-loss, with recency weighting for drift.
- **Evaluation / statistics:**
  - temporal split with embargo: train origins 2005–08, validation 2009–10, test 2016–18
  - country-grouped cross-validation and rolling-origin evaluation
  - metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, calibration
  - country-cluster bootstrap confidence intervals and McNemar tests against the rule
  - ablation across feature groups
- **Explainable AI:** SHAP (global and per country), logistic-regression coefficients, LIME case studies.
- **Visualisation / deployment:** Streamlit dashboard with a world risk map, country explorer, risk drivers, and model-performance pages.

## 4. Expected outputs
1. A reproducible pipeline (`run_pipeline.py`) with pinned dependencies and fixed seeds.
2. An EDA and a documented modelling dataset.
3. A model-comparison and ablation report, including the answer to whether ML beats the trend rule.
4. Explainability artefacts.
5. 2024→2030 risk predictions for every country.
6. The WASHGuard dashboard.
7. A final report with a reproducibility checklist.

## 5. Key risks, assumptions and mitigations
| Risk / assumption | Mitigation |
|---|---|
| JMP estimates are smoothed fits, so a simple trend rule is already strong (feasibility check: ~95% accuracy) | The rule is used as the main baseline. Results are also reported on borderline cases, where it is weaker. Pace-margin features are included, and gains are judged with CIs and significance tests. |
| Drift: country behaviour changes over time (catch-up in the 2000s, slowdown later) | Recency-weighted training; rolling-origin evaluation. |
| Hindsight smoothing: back-estimates use later surveys | Documented limitation. Results are framed as optimistic for true real-time use. |
| Label leakage through overlapping horizons | An embargo in the split, with unit tests checking that features use no year > t. |
| Distribution shift (the HIGH-risk share rises as 2030 nears) | Rolling-origin evaluation; the shift is reported. |
| Missing data (rural/urban, safely managed, WDI) | Causal fill, median imputation fitted on training data only, missing indicators. |
| Assumption: 99% equals "universal" and a straight-line path is the benchmark | Follows JMP convention. The choice is stated explicitly in the report. |
| Correlation is not causation | Findings are worded as predictive associations only. |

**LLM use:** none in the pipeline. All components are classical data science and ML.
