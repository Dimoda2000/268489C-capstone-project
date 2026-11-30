import plotly.express as px
import streamlit as st

from utils import MODEL_NAMES, SERVICE_LABEL, page_setup, predictions

page_setup("Global Risk Map")
st.title("🗺️ Global Risk Map — probability of missing the 2030 target")

pred = predictions()
c1, c2, c3 = st.columns([1, 1.5, 1.5])
service = c1.radio("Service", list(SERVICE_LABEL), format_func=SERVICE_LABEL.get)
regions = c2.multiselect("Region", sorted(pred["region"].dropna().unique()))
model_opts = {f"{service}_prob": f"Deployed model ({pred[f'{service}_model'].iloc[0]})"}
model_opts.update({f"{service}_prob_{k}": v for k, v in MODEL_NAMES.items() if f"{service}_prob_{k}" in pred.columns})
model_col = c3.selectbox("Model probability", list(model_opts), format_func=model_opts.get)
d = pred if not regions else pred[pred["region"].isin(regions)]

fig = px.choropleth(d, locations="iso3", color=model_col, hover_name="country", range_color=(0, 1),
                    color_continuous_scale="RdYlBu_r",
                    hover_data={model_col: ":.0%", f"{service}_status": True, f"{service}_basic": ":.1f",
                                "iso3": False},
                    labels={model_col: "P(high risk)", f"{service}_status": "Classification",
                            f"{service}_basic": "Coverage 2024 (%)"})
fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0))
fig.update_geos(showframe=False, projection_type="natural earth")
st.plotly_chart(fig, width="stretch")
st.caption("Grey = near-universal (≥99%, not scored) or no data.")

st.subheader("Ranked table")
cols = ["country", "region", f"{service}_status", model_col, f"{service}_basic", f"{service}_rate_5y",
        f"{service}_required_rate", f"{service}_projected_2030", f"{service}_rule"]
tab = d[cols].dropna(subset=[model_col]).sort_values(model_col, ascending=False)
st.dataframe(tab.rename(columns={model_col: "P(high risk)", f"{service}_status": "classification",
                                 f"{service}_basic": "coverage 2024 %", f"{service}_rate_5y": "pace pp/yr",
                                 f"{service}_required_rate": "needed pp/yr",
                                 f"{service}_projected_2030": "trend 2030 %", f"{service}_rule": "trend rule"}),
             width="stretch", hide_index=True,
             column_config={"P(high risk)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
st.download_button("Download predictions (CSV)", d.to_csv(index=False), "washguard_predictions_2030.csv")
