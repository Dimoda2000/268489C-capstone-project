import plotly.express as px
import streamlit as st

from utils import C, SERVICE_LABEL, figure, page_setup, report_csv, selection

page_setup("Model Performance")
st.title("📊 Model performance")

service = st.radio("Service", list(SERVICE_LABEL), format_func=SERVICE_LABEL.get, horizontal=True)
sel = selection()[service]
res = report_csv("results_temporal.csv")
res = res[res["service"] == service]
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]

st.markdown(f"Temporal hold-out: train origins {C.TRAIN_ORIGINS}, validation {C.VAL_ORIGINS}, "
            f"test {C.TEST_ORIGINS} (outcomes 2022-2024). Models tuned and selected on **validation log-loss**; "
            f"training rows recency-weighted (half-life {sel.get('recency_half_life', '-')} years). "
            f"Selected: **{sel['selected_model']}**.")

subset = st.radio("Test subset", ["all", "borderline"], horizontal=True,
                  format_func={"all": "All test rows", "borderline": "Borderline cases (0.5 ≤ pace/needed ≤ 2)"}.get)
full = res[(res["subset"] == subset) & res["feature_set"].isin(["-", "D_full"])]
st.subheader("Baselines vs models (full feature set)")
cols = ["model", "val_acc", "val_logloss", "n", "pos_rate"] + metrics
st.dataframe(full[[c for c in cols if c in full.columns]].round(3), hide_index=True, width="stretch")
st.caption("val_acc / val_logloss = validation (2009-10) performance used for selection; all other columns = test (2016-18).")

sig = report_csv("significance_vs_rule.csv")
s = sig[(sig["service"] == service) & (sig["subset"] == subset)]
st.subheader("Each model vs the trend rule (test)")
st.dataframe(s.drop(columns=["service", "subset"]), hide_index=True, width="stretch")
st.caption("Δ = model − rule, with 95% country-cluster bootstrap CIs; McNemar p-value on paired predictions.")

st.subheader("Ablation — does each feature group help?")
ab = res[(res["subset"] == subset) & (res["feature_set"] != "-")]
metric = st.selectbox("Metric", ["f1", "roc_auc", "accuracy", "recall", "pr_auc"])
fig = px.bar(ab, x="feature_set", y=metric, color="model", barmode="group",
             category_orders={"feature_set": ["A_wash_levels", "B_plus_momentum", "C_plus_socio", "D_full"]})
rule = res[(res["subset"] == subset) & (res["model"] == "B1 JMP trend rule")][metric]
if len(rule) and rule.notna().all():
    fig.add_hline(y=float(rule.iloc[0]), line_dash="dash", annotation_text="trend rule")
lo = max(0, ab[metric].min() - 0.05)
fig.update_yaxes(range=[lo, 1])
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Country hold-out (GroupKFold, 5 folds)")
    cv = report_csv("results_country_cv_folds.csv")
    cv = cv[cv["service"] == service].groupby("model")[metrics].agg(["mean", "std"]).round(3)
    cv.columns = [f"{a} {b}" for a, b in cv.columns]
    st.dataframe(cv, width="stretch")
with c2:
    st.subheader("Rolling-origin evaluation")
    ro = report_csv("results_rolling_origin.csv")
    ro = ro[ro["service"] == service]
    long = ro.melt(id_vars="eval_origin", value_vars=["model_f1", "rule_f1", "model_acc", "rule_acc"])
    st.plotly_chart(px.line(long, x="eval_origin", y="value", color="variable", markers=True,
                            labels={"eval_origin": "evaluation origin year"}), width="stretch")

st.subheader("Curves and confusion matrices (test)")
st.image(str(figure(f"curves_{service}.png")))
st.image(str(figure(f"confusion_{service}.png")))

if service == "san":
    st.subheader("Extension — sanitation progress slowdown")
    st.dataframe(report_csv("results_slowdown.csv").round(3), hide_index=True, width="stretch")
    st.image(str(figure("curves_slowdown.png")))
