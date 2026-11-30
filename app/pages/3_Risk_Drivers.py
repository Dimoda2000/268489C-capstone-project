import plotly.express as px
import streamlit as st

from utils import SERVICE_LABEL, figure, page_setup, report_csv, selection

page_setup("Risk Drivers")
st.title("🧭 What drives risk? — global explanations")

service = st.radio("Service", list(SERVICE_LABEL), format_func=SERVICE_LABEL.get, horizontal=True)
sel = selection()[service]
imp = report_csv(f"shap_global_{service}.csv")
imp = imp[~imp["feature"].str.startswith("missing: ")]
n = st.slider("Features shown", 5, 30, 15)
top = imp.head(n).iloc[::-1]
fig = px.bar(top, x="mean_abs_shap", y="label", orientation="h",
             labels={"mean_abs_shap": "mean |SHAP value|", "label": ""},
             title=f"Global feature importance — {sel['selected_model']} (all labelled origins)")
fig.update_layout(height=30 * n + 120)
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("SHAP beeswarm")
    st.image(str(figure(f"shap_beeswarm_{service}.png")))
    st.caption("Each dot = one country-origin. Colour = feature value; position = push towards HIGH (right) or LOW (left) risk.")
with c2:
    st.subheader("Logistic regression cross-check")
    coef = report_csv(f"logreg_coefficients_{service}.csv")
    coef = coef[~coef["feature"].str.startswith("missing: ")].head(15)
    st.dataframe(coef[["label", "coef_std", "odds_ratio_per_sd"]].rename(
        columns={"label": "feature", "coef_std": "coefficient (per SD)", "odds_ratio_per_sd": "odds ratio per SD"}),
        hide_index=True, width="stretch")
    st.caption("Positive coefficient = higher values are associated with higher odds of HIGH RISK, holding other inputs fixed. "
               "Correlated inputs make individual coefficients unstable; read alongside SHAP.")

st.subheader("LIME case studies")
lime = report_csv(f"lime_cases_{service}.csv")
for case, g in lime.groupby("case", sort=False):
    with st.expander(case):
        st.dataframe(g[["condition", "weight"]], hide_index=True, width="stretch")
st.caption("Importance reflects predictive association within this dataset, not causal effect.")
