import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils import (C, SERVICE_LABEL, explain_country, fmt_value, page_setup, panel,
                   predictions)

page_setup("Country Explorer")
st.title("🔎 Country Risk Explorer")

pred = predictions()
pnl = panel()
countries = pred.dropna(subset=["country"]).sort_values("country")
default = int(np.where(countries["iso3"].values == "LKA")[0][0]) if "LKA" in set(countries["iso3"]) else 0
country = st.selectbox("Select country", countries["country"].tolist(), index=default)
row = countries[countries["country"] == country].iloc[0]
iso3 = row["iso3"]
st.caption(f"{row['region']} · ISO3 {iso3}")

for s, name in SERVICE_LABEL.items():
    st.header(name)
    status = row[f"{s}_status"]
    c1, c2, c3, c4, c5 = st.columns(5)
    colour = {"HIGH RISK": "🔴", "LOW RISK": "🔵"}.get(status, "🟢" if "universal" in status else "⚪")
    c1.metric("2030 risk classification", f"{colour} {status}")
    c2.metric("P(high risk)", "—" if np.isnan(row[f"{s}_prob"]) else f"{row[f'{s}_prob']:.0%}",
              help=f"Classified HIGH RISK when probability ≥ threshold {row[f'{s}_threshold']:.2f}")
    c3.metric("Basic coverage 2024", f"{row[f'{s}_basic']:.1f}%" if not np.isnan(row[f"{s}_basic"]) else "n/a")
    c4.metric("Pace 2019-24", f"{row[f'{s}_rate_5y']:+.2f} pp/yr"
              if not np.isnan(row[f"{s}_rate_5y"]) else "n/a")
    c5.metric("Pace needed to 99% by 2030", f"{row[f'{s}_required_rate']:.2f} pp/yr"
              if not np.isnan(row[f"{s}_required_rate"]) else "n/a")
    if status in ("HIGH RISK", "LOW RISK"):
        p = row[f"{s}_prob"]
        certainty = "confident" if abs(p - row[f"{s}_threshold"]) > 0.3 else "borderline — interpret with caution"
        st.caption(f"Model: {row[f'{s}_model']} · simple trend rule says **{row[f'{s}_rule']}** · "
                   f"prediction strength: {certainty}")

    left, right = st.columns([1.1, 1])
    with left:
        h = pnl[pnl["iso3"] == iso3].sort_values("year")
        fig = go.Figure()
        for col, lab, dash in [(f"{s}_basal_t", "National", "solid"), (f"{s}_basal_u", "Urban", "dot"),
                               (f"{s}_basal_r", "Rural", "dot")]:
            if h[col].notna().any():
                fig.add_trace(go.Scatter(x=h["year"], y=h[col], name=lab, mode="lines+markers" if lab == "National" else "lines",
                                         line=dict(dash=dash)))
        v24 = row[f"{s}_basic"]
        if not np.isnan(v24) and v24 < C.TARGET_LEVEL:
            fig.add_trace(go.Scatter(x=[C.DEPLOY_ORIGIN, C.TARGET_YEAR], y=[v24, C.TARGET_LEVEL],
                                     name="Path needed to 99%", line=dict(color="green", dash="dash")))
            fig.add_trace(go.Scatter(x=[C.DEPLOY_ORIGIN, C.TARGET_YEAR], y=[v24, row[f"{s}_projected_2030"]],
                                     name="Trend continued", line=dict(color="grey", dash="dash")))
        fig.add_hline(y=C.TARGET_LEVEL, line=dict(color="green", width=0.6))
        fig.update_layout(height=360, yaxis_title="% population with at least basic service",
                          yaxis_range=[max(0, (h[f"{s}_basal_t"].min() or 0) - 10), 101],
                          margin=dict(l=10, r=10, t=30, b=10), title="Historical trend and 2030 target")
        st.plotly_chart(fig, width="stretch")
    with right:
        ex = explain_country(s, iso3) if status in ("HIGH RISK", "LOW RISK") else None
        if ex is None:
            st.info("Already at or above 99% (near-universal) — not scored." if "universal" in status
                    else "No explanation available.")
            continue
        top = ex["all"].head(10).iloc[::-1]
        bar = go.Figure(go.Bar(x=top["shap"], y=top["label"], orientation="h",
                               marker_color=["#c0392b" if v > 0 else "#2e86c1" for v in top["shap"]],
                               text=[fmt_value(f, v) for f, v in zip(top["feature"], top["value"])],
                               textposition="auto"))
        bar.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10),
                          title=f"SHAP contributions ({ex['model']}) — red raises risk",
                          xaxis_title="SHAP value")
        st.plotly_chart(bar, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("**⚠ Risk factors**")
        for _, r in ex["risk"].iterrows():
            st.markdown(f"- ⚠ {r['label']} = {fmt_value(r['feature'], r['value'])}")
        if ex["risk"].empty:
            st.markdown("- none")
    with b:
        st.markdown("**✓ Protective factors**")
        for _, r in ex["protective"].iterrows():
            st.markdown(f"- ✓ {r['label']} = {fmt_value(r['feature'], r['value'])}")
        if ex["protective"].empty:
            st.markdown("- none")

st.caption("Explanations are generated from SHAP values of the deployed model and describe predictive "
           "associations, not causal effects.")
