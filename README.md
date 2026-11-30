# WASH-Risk · WASHGuard
**Machine learning-based early warning of countries at risk of missing 2030 drinking-water and sanitation targets**

CS5998 Capstone Project — MSc Data Science & AI

| Problem type | Data type | Technique | System context |
|---|---|---|---|
| Binary classification with probabilities | Tabular country-year panel (2000–2024) | ML (9 models incl. gradient boosting, neural net, stacking) + XAI (SHAP, LIME) | Reproducible pipeline + Streamlit dashboard |

## The question
*At origin year t, will a country's **realised** basic water or sanitation coverage fall short of the straight-line path to universal (≥99%) coverage by 2030?*

For countries below 99% at t, the label is HIGH RISK if the actual coverage at t+6 is below that path. Because 2024 + 6 = 2030, the deployed model gives exactly the 2030 outlook. All features use years ≤ t only, labels come from future raw values, and a train/validation/test embargo prevents overlap. `tests/test_leakage.py` checks all of this.

## Data (public, downloaded automatically)
- **WHO/UNICEF JMP 2025 world household file**: 232 countries and areas, 2000–2024.
- **World Bank WDI API**: GDP per capita, population and growth, urbanisation, electricity, health expenditure, ODA.
- Joined on ISO3. Hygiene is excluded because it has <50% coverage.

## Quick start
```bash
pip install -r requirements.txt
python run_pipeline.py          # ~80 min on a laptop CPU (9 models x 4 feature sets x 2 services); add --refresh to re-download raw data
python -m pytest -q             # leakage and integrity tests
streamlit run app/app.py        # WASHGuard dashboard
```

## Repository layout
```
src/            config · data_loader · preprocessing · feature_engineering · target · train · evaluate · explain · predict
notebooks/      01 EDA → 07 XAI (executed; they read the pipeline outputs)
app/            Streamlit app: Dashboard, Country Explorer, Global Risk Map, Risk Drivers, Model Performance, Methodology
reports/        metrics tables (csv/json) and figures/
models/         fitted pipelines (joblib) with features, thresholds and hyperparameters
data/processed/ panel, modelling dataset, 2030 predictions, SHAP values   (data/raw is re-downloaded)
docs/           Milestone-1 definition · architecture diagram · reproducibility checklist · report outline
tests/          leakage / integrity tests
```

## Evaluation protocol
- **Baselines:** B0 majority class; B1 JMP-style trend rule (extrapolate the last 5-year pace).
- **Models (9):** Logistic Regression, SVM (RBF), neural network (MLP), Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost and a stacking ensemble (logistic meta-learner over the other seven).
- **Temporal split:** train on origins 2005–08, validate on 2009–10, test on 2016–18 (outcomes 2022–24). Tuning, threshold choice and model selection use validation only, with **log-loss** as the criterion. Training rows are recency-weighted (half-life 2 years) to handle drift.
- **Also reported:**
  - a borderline-case subset
  - a country hold-out (GroupKFold)
  - rolling-origin evaluation
  - a 4-level feature ablation
  - country-cluster bootstrap CIs and McNemar tests against the rule
  - an extension task: predicting a sharp sanitation *slowdown*

## Headline results (test origins 2016–18)
| | Water accuracy / F1 | Sanitation accuracy / F1 |
|---|---|---|
| B0 majority | 0.780 / 0.876 | 0.750 / 0.858 |
| B1 JMP trend rule | 0.955 / 0.970 | 0.974 / 0.982 |
| Best ML | **0.962 / 0.975** (Random Forest) | **0.978 / 0.985** (XGBoost, CatBoost, LightGBM) |
| Deployed model (chosen on validation) | Extra Trees 0.953 / 0.969 | CatBoost 0.978 / 0.985 |

1. **The trend rule is a very strong baseline.** JMP estimates are smoothed fits, so trajectories are near-linear. Tree ensembles match or slightly exceed it. The gains are small and not statistically significant, because the rule already classifies ~96–97% correctly.
2. **Why the first version was worse than the rule, and the fixes:**
   - *Drift:* in the training years countries accelerated after each origin; in the test years they slowed down (`reports/figures/drift_pace_change.png`).
   - *Tuning signal:* hyperparameters and models were chosen on a saturated validation ROC-AUC.
   - *Fixes:* log-loss for tuning and selection, explicit pace-margin features, and recency weighting. Each was justified on training/validation data only.
3. **Robustness.** In the country hold-out, the deployed models match the rule's accuracy (water 0.944 vs 0.943; sanitation 0.961 vs 0.960). They also give calibrated probabilities (Brier 0.03–0.06). In rolling-origin evaluation they are equal to or above the rule in 15 of 16 years.
4. **Linear and kernel models** (LR, SVM, MLP) are clearly weaker (water test accuracy 0.90–0.92). The decision boundary depends on interactions that tree ensembles capture better.
5. **Ablation:** momentum and target-distance features drive performance. Socioeconomic and context features add no measurable gain.
6. **Slowdown extension:** ML clearly beats the simple rule. XGBoost reaches country-CV PR-AUC 0.47 and F1 0.51, vs 0.16 and 0.19 for the "recent deceleration" rule.
7. **2030 outlook:** 119 of 130 scored countries are HIGH RISK for water and 141 of 154 for sanitation.

All findings are predictive associations, not causal effects.

## Reproducibility
- Seed `42` everywhere.
- Pinned `requirements.txt`.
- Hardware: Intel i5-13420H CPU, 16 GB RAM, no GPU.
- Full checklist: [docs/reproducibility_checklist.md](docs/reproducibility_checklist.md).
