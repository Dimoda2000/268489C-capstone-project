"""WASHGuard - early-warning dashboard (home page).  Run:  streamlit run app/app.py"""
import plotly.express as px
import streamlit as st

from utils import C, SERVICE_LABEL, STATUS_COLORS, page_setup, predictions, selection

page_setup("Dashboard")
st.title("💧 WASHGuard — WASH 2030 Early-Warning Dashboard")
st.caption("Machine-learning early warning of countries at risk of missing universal (≥99%) basic "
           "drinking-water and sanitation coverage by 2030. Data: WHO/UNICEF JMP 2025 + World Bank WDI.")

pred = predictions()
sel = selection()
service = st.radio("Service", list(SERVICE_LABEL), format_func=SERVICE_LABEL.get, horizontal=True)
status = pred[f"{service}_status"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Countries & areas analysed", int((status != "No data").sum()))
c2.metric("HIGH RISK", int((status == "HIGH RISK").sum()))
c3.metric("LOW RISK", int((status == "LOW RISK").sum()))
c4.metric("Already near-universal", int((status == "Near-universal (>=99%)").sum()))
c5.metric(f"Mean {SERVICE_LABEL[service].lower()} coverage (2024)", f"{pred[f'{service}_basic'].mean():.1f}%")

st.markdown(f"**Model:** {sel[service]['selected_model']} (selected on validation ROC-AUC) · "
            f"decision threshold {sel[service]['threshold']:.2f} · outlook horizon {C.DEPLOY_ORIGIN}→{C.TARGET_YEAR}")

fig = px.choropleth(pred, locations="iso3", color=f"{service}_status", hover_name="country",
                    color_discrete_map=STATUS_COLORS,
                    hover_data={f"{service}_prob": ":.0%", f"{service}_basic": ":.1f", "iso3": False,
                                f"{service}_status": True},
                    labels={f"{service}_status": "Risk", f"{service}_prob": "P(high risk)",
                            f"{service}_basic": "Basic coverage 2024 (%)"})
fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="2030 outlook")
fig.update_geos(showframe=False, projection_type="natural earth")
st.plotly_chart(fig, width="stretch")

st.subheader("By region")
tab = (pred.assign(high=status.eq("HIGH RISK"), low=status.eq("LOW RISK"), uni=status.eq("Near-universal (>=99%)"))
       .groupby("region")[["high", "low", "uni"]].sum().astype(int)
       .rename(columns={"high": "HIGH RISK", "low": "LOW RISK", "uni": "Near-universal"}))
st.dataframe(tab.sort_values("HIGH RISK", ascending=False), width="stretch")

st.info("Risk = probability that realised coverage in 2030 falls below the straight-line path to 99%. "
        "Associations are predictive, not causal. Use the pages in the sidebar for country explanations, "
        "drivers, model performance and methodology.")
