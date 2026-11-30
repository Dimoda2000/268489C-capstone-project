import streamlit as st

from utils import C, page_setup, report_csv

page_setup("Methodology")
st.title("📐 Methodology & limitations")

st.markdown(f"""
### Prediction task
*At origin year t, will a country's realised basic drinking-water / sanitation coverage fall short of the
pace needed to reach universal (≥{C.TARGET_LEVEL:.0f}%) coverage by {C.TARGET_YEAR}?*

### Label (leakage-free)
For countries below {C.TARGET_LEVEL:.0f}% at t, the straight-line path to {C.TARGET_LEVEL:.0f}% in {C.TARGET_YEAR} gives
the coverage needed at t+{C.HORIZON}:

`path(t+{C.HORIZON}) = v(t) + ({C.TARGET_LEVEL:.0f} − v(t)) × {C.HORIZON} / ({C.TARGET_YEAR} − t)`

**HIGH RISK = 1** if the *realised* JMP value at t+{C.HORIZON} is below that path. The horizon of {C.HORIZON} years is chosen
because {C.DEPLOY_ORIGIN} + {C.HORIZON} = {C.TARGET_YEAR}: the deployed prediction is exactly the 2030 outlook.

### Features (only years ≤ t)
Current levels (national / urban / rural, limited, unimproved, no service, safely managed), urban-rural gaps, momentum
(5-yr pace, recent vs earlier pace, acceleration), target distance (required pace, pace ratio, trend-projected 2030 gap),
the other service's features, WDI socioeconomic indicators and country context (region, income group, LDC/fragile flags).

### Evaluation
* Temporal split with embargo: train {C.TRAIN_ORIGINS}, validation {C.VAL_ORIGINS}, test {C.TEST_ORIGINS}.
  Every outcome used for fitting is observed before the first test origin.
* Baselines: majority class and the **JMP-style trend rule** (extrapolate the last 5-year pace).
* Models: Logistic Regression, SVM (RBF), neural network (MLP), Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost and a
  stacking ensemble. Tuned and selected on validation log-loss; threshold chosen on validation (max F1); training rows
  recency-weighted (half-life 2 years) to handle drift.
* Robustness: country hold-out GroupKFold, rolling-origin evaluation, borderline-case subset, country-cluster
  bootstrap CIs and McNemar tests against the rule.
* Explainability: SHAP (global & per country), LR coefficients, LIME case studies.

### Key limitations
* **Strong rule baseline.** JMP estimates are smoothed regression fits, so trends are near-linear and the trend rule is
  already ~95-97% accurate. The best tree ensembles match or slightly exceed it; the differences are not statistically
  significant. The main added value of ML is calibrated probabilities, better ranking and the slowdown task.
* **Behaviour drift.** In the training years countries tended to accelerate; in the test years (outcomes 2022-24,
  including COVID-19) they slowed down. Models learn the training-era pattern; recency weighting reduces this effect.
* **Hindsight smoothing.** JMP back-estimates for earlier years are revised using later surveys, so historical features
  are cleaner than what was available in real time; performance is likely optimistic for true real-time use.
* **Distribution shift.** The share of HIGH RISK rows grows as 2030 approaches (the required pace rises).
* **Hygiene excluded** (coverage < 50%, series mostly start ≈ 2009). Safely managed indicators are used only as features.
* 18 small territories have no WDI data; their socioeconomic features are imputed.
* Predictions are associations, not causal effects.
""")

st.subheader("Class distribution")
st.dataframe(report_csv("class_distribution.csv"), hide_index=True, width="stretch")
st.subheader("Missingness (% of country-years, 2000-2024)")
st.dataframe(report_csv("missingness.csv").rename(columns={"Unnamed: 0": "variable"}), hide_index=True,
             width="stretch")
