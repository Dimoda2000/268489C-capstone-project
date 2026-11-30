# Final report outline (target 25–30 pages)

Page budgets are approximate. Items marked 📊 have a ready-made figure or table in `reports/`.

## 1. Introduction (3 pp)
- 1.1 WASH and SDG 6: targets 6.1 and 6.2, and the JMP service ladder
- 1.2 Problem: coverage rankings ignore trajectory
- 1.3 Project objectives (see `milestone1_project_definition.md`)
- 1.4 Objectives, scope (basic water and sanitation, 2000–2024, country level) and contribution
  - an early-warning formulation
  - a leakage-free label
  - an honest comparison against the JMP trend rule
  - XAI
  - a dashboard

## 2. Background and related work (3 pp)
- JMP monitoring methodology, including the fact that estimates are regression fits
- Socioeconomic determinants of WASH access
- ML for development indicators and early warning
- Explainable AI (SHAP, LIME)
- Gap: little work predicts *target-missing risk* with temporal validation against a trend benchmark

## 3. Data (3 pp)
- 3.1 Sources: JMP 2025 world file and the WDI API (indicator codes in `src/config.py`)
- 3.2 Integration on ISO3; 18 unmatched territories 📊 `unmatched_wdi_iso3.csv`
- 3.3 Quality checks 📊 `data_quality_checks.csv`
- 3.4 Missingness and handling 📊 `missingness.csv`, `figures/missingness.png`
  - why causal forward-fill rather than interpolation
  - why hygiene was dropped

## 4. Methodology (6 pp)
- 4.1 Target construction: formula, H = 6, the 99% threshold, eligibility rules
  - 📊 `class_distribution.csv`, `figures/label_share_by_origin.png`
- 4.2 Leakage control: features only use years ≤ t, labels come from raw values, the embargo, and the unit tests
- 4.3 Features and groups A–D (`src/feature_engineering.py`)
- 4.4 Baselines: majority class and the JMP trend rule (show that the rule ⇔ `hist_to_required < 1`)
- 4.5 Models, tuning (RandomizedSearchCV with PredefinedSplit), threshold selection and class weighting
- 4.6 Evaluation protocol: temporal split, borderline subset, country GroupKFold, rolling origin, metrics, country-cluster bootstrap, McNemar
- 4.7 XAI methods
- 4.8 Extension: the slowdown label
- 📊 Architecture diagram: `docs/architecture.md`

## 5. Results (7 pp)
- 5.1 EDA highlights 📊 `figures/eda_*.png`, including "high coverage ≠ low risk"
- 5.2 Baselines vs models on the test set 📊 `results_temporal.csv`, `figures/curves_*.png`, `figures/confusion_*.png`
- 5.3 Borderline cases and significance vs the rule 📊 `significance_vs_rule.csv`
- 5.4 Ablation: which feature groups matter 📊 `figures/ablation.png`
- 5.5 Robustness: country hold-out and rolling origin 📊 `results_country_cv.csv`, `figures/rolling_origin.png`
- 5.6 Explainability 📊 `figures/shap_*`, `logreg_coefficients_*.csv`, `lime_cases_*.csv`
- 5.7 Extension: slowdown prediction 📊 `results_slowdown.csv`, `figures/curves_slowdown.png`
- 5.8 2030 outlook and the Sri Lanka case study 📊 `data/processed/predictions_2030.csv`
- 5.9 Dashboard walkthrough (screenshots)

## 6. Discussion (3 pp)
- Why the trend rule is hard to beat: JMP smoothing and near-linear trajectories
- Where ML helps: probability calibration, ranking (AUC) and the slowdown task
- Model trade-offs: performance vs interpretability; the selection was made on validation, not test
- Error analysis by region and income group
- Non-causal interpretation

## 7. Limitations and trade-offs (reflection, 1.5 pp)
- Hindsight smoothing and vintage revisions
- Distribution shift toward 2030
- Choice of the 99% threshold and straight-line path
- Autocorrelated country-origin rows (handled with cluster bootstrap and GroupKFold)
- Missing safely managed and rural/urban data
- Small positive count for slowdown in early years
- Things that failed or changed, with reasons:
  - original label → rule-dominated
  - 10-year features → unavailable for early origins
  - interpolation → leakage
  - class weighting → distorted probabilities

## 8. Conclusion and future work (1 pp)
- Use JMP report vintages for real-time evaluation
- Add safely managed targets as data coverage improves
- Sub-national data

## Appendix A — Reproducibility checklist (`docs/reproducibility_checklist.md`)
## Appendix B — Hyperparameters (`reports/model_selection.json`)
## Appendix C — Feature dictionary
