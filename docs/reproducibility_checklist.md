# Appendix A — Reproducibility checklist

## 1. Code and environment
- [x] **Dependencies listed.** `requirements.txt` pins exact versions:
  - Python 3.12.10
  - pandas 3.0.6, numpy 2.5.3
  - scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10
  - shap 0.52.0, lime 0.2.0.1
  - streamlit 1.64.0
- [x] **Hardware specified.** Intel Core i5-13420H (8 cores / 12 threads), 16 GB RAM, Windows 11, CPU only (no GPU). The full pipeline takes about 80 min; `src.train` is the bulk of it.
- [x] **Random seeds.** `SEED = 42` in `src/config.py` is used by every estimator, `RandomizedSearchCV`, the bootstrap, SHAP background sampling and LIME. Two full runs of `python run_pipeline.py` produced byte-identical metric tables, model selection and SHAP rankings. The only exception is one PR-AUC value in the country-CV table, which differs by 2×10⁻¹⁶ (floating-point rounding). This check was done on the earlier 3-model version. The current 9-model version seeds every estimator the same way (including SVM, MLP, LightGBM and CatBoost), but it has not yet been re-verified with a second full run. Do that before the final submission.
- [x] **Single entry point.** `python run_pipeline.py` runs acquisition → cleaning → features/labels → training/evaluation → 2030 predictions → XAI.
- [x] **Tests.** `python -m pytest -q` runs 9 tests: no future data in features, embargo, duplicates, value ranges, label eligibility, and the rule-baseline sanity check.

## 2. Data
- [x] **Data availability.** Both sources are public and downloaded automatically:
  - JMP: `https://washdata.org/data/country/WLD/household/download` → `JMP_2025_WLD.xlsx`, sheets `wat` and `san`
  - WDI: `https://api.worldbank.org/v2/`, indicator codes in `src/config.py`, no API key needed

  Raw files are cached in `data/raw/`. Note that JMP revises estimates each round, so `--refresh` after a new JMP release will change the results.
- [x] **Splits defined.** The unit is country × origin year, for countries below 99% at the origin. H = 6.

  | Split | Origins | Outcome years | Water rows (HIGH %) | Sanitation rows (HIGH %) |
  |---|---|---|---|---|
  | Train | 2005–2008 | 2011–2014 | 634 (63.2%) | 698 (67.9%) |
  | Validation | 2009–2010 | 2015–2016 | 319 (66.8%) | 357 (69.5%) |
  | Test | 2016–2018 | 2022–2024 | 423 (78.0%) | 493 (75.1%) |
  | Embargoed from the main split | 2011–2015 | — | used in rolling-origin CV | |
  | Deployment | 2024 | 2030 (unknown) | 130 scored | 154 scored |

  Country hold-out uses 5-fold GroupKFold by ISO3 over all labelled origins. Rolling-origin trains on origins ≤ T−6 and tests on T, for T = 2011…2018.
- [x] **Preprocessing fully described** (`src/preprocessing.py`, notebook 02):
  - ISO3 join; values clipped to [0, 100]; duplicate and jump checks (0 violations)
  - causal forward-fill within each country (≤ 3 years)
  - median imputation plus missing-indicators, fitted on training folds only
  - standard scaling for LR only; one-hot encoding of the SDG region
  - derived features: `src/feature_engineering.py`

## 3. Model and training
- [x] **Hyperparameters.**
  - Search spaces: `PARAM_SPACE` in `src/models.py` (RandomizedSearchCV; 10–20 iterations per model; scored by **log-loss** on the predefined validation split). The stacking ensemble reuses the tuned base models.
  - Selected values for every model: `reports/model_selection.json`, also stored in `models/*_models.joblib`.
  - Decision thresholds: chosen on validation to maximise F1, with ties broken toward 0.5.
  - Sample weights: recency weighting with a half-life of 2 years (`RECENCY_HALF_LIFE` in `src/config.py`).
  - Class weighting: none for the off-track label; balanced for the slowdown label.
  - MLP: hidden layers, L2 `alpha`, `learning_rate_init` and `max_iter=800` (Adam optimiser, sklearn default batch size min(200, n)), all listed in the JSON. For XGBoost, LightGBM and CatBoost the equivalents of learning rate and epochs are `learning_rate` and `n_estimators` / `iterations`.
- [x] **Architecture.** `sklearn.Pipeline` = `ColumnTransformer` (imputer [+ scaler] + one-hot) → classifier (LR, SVC, MLPClassifier, RandomForest, ExtraTrees, XGBoost, LightGBM, CatBoost, or `WeightedStacking` from `src/models.py`). The system diagram is in `docs/architecture.md`.
- [x] **Model selection** uses the lowest validation log-loss on the full feature set, never test data. The deployed models are refit on all labelled origins (2005–2018).
