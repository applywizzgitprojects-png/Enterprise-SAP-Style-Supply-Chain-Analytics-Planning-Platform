import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Inventory Optimisation", page_icon="📦", layout="wide")
st.title("Inventory Optimisation – SAP-Style Policy Engine")
st.caption("EOQ • Safety Stock • Reorder Point • Service Level • Scenario Simulation • Cost & Risk Governance")

# =========================================================
# GLOBAL DATA ACCESS
# =========================================================
df = st.session_state.get("df")
m = st.session_state.get("column_map")

if df is None or m is None:
    st.error("Dataset or column mapping not found. Please upload & map data on the Info page.")
    st.stop()

date_col = m.get("date")
sku_col = m.get("sku")
qty_col = m.get("quantity")
lead_col = m.get("lead_time")  # optional

if not all([date_col, sku_col, qty_col]):
    st.error("Mandatory mappings missing: Date, SKU, Quantity.")
    st.stop()

# =========================================================
# SIDEBAR (SAP STYLE)
# =========================================================
st.sidebar.header("Planning Parameters")

planning_frequency = st.sidebar.selectbox(
    "Planning Frequency",
    ["Daily", "Weekly", "Monthly"],
    index=1
)
periods_per_year = {"Daily": 365, "Weekly": 52, "Monthly": 12}[planning_frequency]
lead_time_unit = st.sidebar.selectbox(
    "Lead Time Unit",
    ["Days", "Weeks", "Months"],
    index=0
)

service_level = st.sidebar.slider("Service Level (%)", 85, 99, 95) / 100.0

order_cost = st.sidebar.number_input("Order Cost (€/order)", min_value=10, max_value=5000, value=300, step=10)
holding_cost = st.sidebar.number_input("Holding Cost (€/unit/year)", min_value=1, max_value=500, value=20, step=1)

default_lead_time = st.sidebar.number_input(
    "Default Lead Time (if missing)",
    min_value=1, max_value=365, value=7, step=1
)

scenario_demand = st.sidebar.slider("Scenario: Demand Change (%)", -50, 100, 0)

risk_threshold = st.sidebar.selectbox(
    "Risk Sensitivity (Safety Stock Threshold)",
    ["Conservative", "Balanced", "Aggressive"],
    index=1
)
risk_mult = {"Conservative": 0.75, "Balanced": 1.0, "Aggressive": 1.25}[risk_threshold]

top_n = st.sidebar.slider("Top N SKUs (overview)", 5, 50, 20)

st.sidebar.markdown("---")
st.sidebar.markdown("### Active Mapping")
st.sidebar.json({"date": date_col, "sku": sku_col, "quantity": qty_col, "lead_time": lead_col})

# =========================================================
# DATA CLEANING
# =========================================================
work = df.copy()

work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce")
work = work.dropna(subset=[date_col, sku_col, qty_col])

if work.empty:
    st.error("No valid rows after cleaning. Check mappings and data quality.")
    st.stop()

# Lead time (average)
if lead_col and lead_col in work.columns:
    work[lead_col] = pd.to_numeric(work[lead_col], errors="coerce")
    lt_val = work[lead_col].dropna().mean()
    lt_raw = float(lt_val) if pd.notna(lt_val) else float(default_lead_time)
else:
    lt_raw = float(default_lead_time)

lt_raw = max(1.0, lt_raw)

# Convert lead time into planning periods
# If lead time is expressed as Days/Weeks/Months, convert to the chosen planning frequency.
def lead_time_to_periods(lt_value: float) -> float:
    if planning_frequency == "Daily":
        # daily periods: 1 day per period
        if lead_time_unit == "Days":
            return lt_value
        if lead_time_unit == "Weeks":
            return lt_value * 7
        return lt_value * 30  # months approx
    elif planning_frequency == "Weekly":
        # weekly periods: 7 days per period
        if lead_time_unit == "Days":
            return lt_value / 7
        if lead_time_unit == "Weeks":
            return lt_value
        return (lt_value * 30) / 7
    else:
        # monthly periods: 30 days per period
        if lead_time_unit == "Days":
            return lt_value / 30
        if lead_time_unit == "Weeks":
            return (lt_value * 7) / 30
        return lt_value

lt_periods = max(1.0, float(lead_time_to_periods(lt_raw)))

# =========================================================
# CORE POLICY CALCULATION
# =========================================================
# Demand per SKU (in original time granularity). We treat it as “per record” average.
# For enterprise feel, compute mean and std on the cleaned dataset per SKU.
grp = work.groupby(sku_col)[qty_col]
mean_d = grp.mean() * (1 + scenario_demand / 100.0)
std_d = grp.std().fillna(0.0)

# Z-score from service level
z = float(norm.ppf(service_level))

# Annual demand estimate
annual_demand = mean_d * periods_per_year

# EOQ formula
# EOQ = sqrt( (2 * D * S) / H )
eoq = np.sqrt((2 * annual_demand * order_cost) / holding_cost)
eoq = eoq.replace([np.inf, -np.inf], np.nan).fillna(0)

# Safety stock (demand variability during lead time)
sigma_lt = std_d * np.sqrt(lt_periods)
safety_stock = z * sigma_lt

# Reorder point
rop = (mean_d * lt_periods) + safety_stock

# Cost model (classic inventory cost approximation)
# Ordering cost/year = (D / Q) * S
ordering_cost = (annual_demand / eoq.replace(0, np.nan)) * order_cost
ordering_cost = ordering_cost.replace([np.inf, -np.inf], np.nan).fillna(0)

# Holding cost/year ≈ (Q/2 + Safety) * H
holding_cost_total = (eoq / 2 + safety_stock) * holding_cost

total_cost = ordering_cost + holding_cost_total

policy = pd.DataFrame({
    "SKU": mean_d.index.astype(str),
    "Avg Demand (per period)": mean_d.values,
    "Demand StdDev": std_d.values,
    "Lead Time (periods)": lt_periods,
    "Service Level": service_level,
    "EOQ": np.round(eoq.values, 0),
    "Safety Stock": np.round(safety_stock.values, 0),
    "Reorder Point": np.round(rop.values, 0),
    "Ordering Cost/yr (€)": np.round(ordering_cost.values, 0),
    "Holding Cost/yr (€)": np.round(holding_cost_total.values, 0),
    "Total Cost/yr (€)": np.round(total_cost.values, 0),
})

policy = policy.sort_values("Avg Demand (per period)", ascending=False).reset_index(drop=True)

# Risk flag logic (enterprise governance)
# Compare safety stock to expected lead-time demand. If safety stock is high relative to LT demand => volatile.
expected_lt_demand = policy["Avg Demand (per period)"] * policy["Lead Time (periods)"]
policy["Risk Flag"] = np.where(
    policy["Safety Stock"] > expected_lt_demand * risk_mult,
    "High Volatility / Buffer Heavy",
    "Normal"
)

# Recommendation logic (SAP style)
policy["Recommendation"] = np.where(
    policy["Risk Flag"].str.contains("High Volatility"),
    "Review forecast accuracy / supplier reliability",
    "Policy OK"
)

# =========================================================
# EXECUTIVE KPI STRIP
# =========================================================
k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("SKUs Planned", f"{policy.shape[0]:,}")
k2.metric("Planning Frequency", planning_frequency)
k3.metric("Service Level", f"{service_level*100:.0f}%")
k4.metric("Lead Time", f"{lt_raw:.1f} {lead_time_unit.lower()}  (~{lt_periods:.2f} periods)")
k5.metric("Avg Total Cost / SKU", f"€{policy['Total Cost/yr (€)'].mean():,.0f}")

st.markdown("---")

# =========================================================
# SAP-LIKE TABS
# =========================================================
tab_overview, tab_drill, tab_cost, tab_export = st.tabs(
    ["Policy Overview", "SKU Drilldown", "Cost & Risk", "Export"]
)

# ---------------------------------------------------------
# TAB 1: OVERVIEW
# ---------------------------------------------------------
with tab_overview:
    st.subheader("Inventory Policy Table (Top SKUs)")

    st.dataframe(policy.head(top_n), use_container_width=True)

    st.info(
        "Interpretation: **Reorder Point** triggers replenishment, **Safety Stock** protects service level, "
        "**EOQ** balances ordering vs holding cost."
    )

    fig = px.bar(
        policy.head(top_n),
        x="SKU",
        y=["Reorder Point", "Safety Stock"],
        barmode="group",
        title="Reorder Point vs Safety Stock (Top SKUs)"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: DRILLDOWN
# ---------------------------------------------------------
with tab_drill:
    st.subheader("SKU Drilldown (Operational View)")

    sku_pick = st.selectbox("Select SKU", policy["SKU"].tolist())
    row = policy[policy["SKU"] == sku_pick].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("EOQ", int(row["EOQ"]))
    c2.metric("Safety Stock", int(row["Safety Stock"]))
    c3.metric("Reorder Point", int(row["Reorder Point"]))
    c4.metric("Risk Flag", row["Risk Flag"])

    st.write("**Recommendation:**", row["Recommendation"])

    # Show demand distribution for SKU
    sku_series = work[work[sku_col].astype(str) == str(sku_pick)][qty_col].dropna()

    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=sku_series, nbinsx=20, name="Demand distribution"))
    fig2.update_layout(
        template="plotly_white",
        title="Demand Distribution (Raw Records)",
        xaxis_title="Quantity",
        yaxis_title="Count"
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: COST & RISK
# ---------------------------------------------------------
with tab_cost:
    st.subheader("Cost & Risk Governance")

    risk_counts = policy["Risk Flag"].value_counts().reset_index()
    risk_counts.columns = ["Risk Flag", "Count"]

    fig3 = px.pie(risk_counts, names="Risk Flag", values="Count", title="Policy Risk Breakdown")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Top Cost Drivers")
    cost_top = policy.sort_values("Total Cost/yr (€)", ascending=False).head(top_n)
    fig4 = px.bar(cost_top, x="SKU", y="Total Cost/yr (€)", title="Highest Inventory Cost SKUs")
    st.plotly_chart(fig4, use_container_width=True)

    st.info(
        "Governance Note: High total cost often comes from high demand + high buffer. "
        "These SKUs are candidates for better forecasting, reduced lead time, or MOQ negotiation."
    )

# ---------------------------------------------------------
# TAB 4: EXPORT
# ---------------------------------------------------------
with tab_export:
    st.subheader("Export Inventory Policy (Audit-ready)")

    st.dataframe(policy.head(200), use_container_width=True)

    st.download_button(
        "Download Inventory Policy CSV",
        data=policy.to_csv(index=False).encode("utf-8"),
        file_name="inventory_policy_sap_style.csv",
        mime="text/csv"
    )

    st.caption(
        "This export can be used for downstream workflows (Power BI, Excel, ERP ingestion, audit review)."
    )
