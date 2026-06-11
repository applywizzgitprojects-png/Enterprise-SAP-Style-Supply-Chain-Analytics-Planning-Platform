import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

# =========================================================
# PAGE CONFIG (enterprise neutral)
# =========================================================
st.set_page_config(
    page_title="Statistical Governance (SAP MM / SD)",
    layout="wide"
)

st.title("Statistical Validation and Decision Governance")
st.caption(
    "Governance layer to validate inventory and commercial hypotheses aligned with SAP MM and SD. "
    "Results are reproducible and suitable for audit and executive review."
)

# =========================================================
# GLOBAL DATA ACCESS (CSV-agnostic)
# =========================================================
df = st.session_state.get("df")
m = st.session_state.get("column_map")

if df is None or m is None:
    st.error("Dataset and column mapping are required. Upload and map columns on the Data Setup page.")
    st.stop()

date_col = m.get("date")
sku_col = m.get("sku")
qty_col = m.get("quantity")

rev_col = m.get("revenue")
cust_col = m.get("customer")
stock_col = m.get("stock")
lead_col = m.get("lead_time")
cat_col = m.get("category")
sup_col = m.get("supplier")

if not all([date_col, sku_col, qty_col]):
    st.error("Mandatory mappings missing: Date, SKU/Material, Quantity.")
    st.stop()

# =========================================================
# SETTINGS
# =========================================================
ALPHA = 0.05  # significance level

# =========================================================
# DATA CLEANING
# =========================================================
work = df.copy()

work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce")

for col in [rev_col, stock_col, lead_col]:
    if col and col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

work = work.dropna(subset=[date_col, sku_col, qty_col])

if work.empty:
    st.error("No valid records remain after cleaning. Please review mappings and source data quality.")
    st.stop()

# =========================================================
# SIDEBAR – SCENARIO SELECTION (SAP style)
# =========================================================
st.sidebar.header("Analytical Validation Scenarios")

tests = []

if stock_col:
    tests.append("MM – Inventory Availability vs Sales Volume")
if lead_col:
    tests.append("MM – Lead Time Impact on Demand")
if sup_col and rev_col:
    tests.append("MM – Supplier Revenue Concentration")
if cust_col and rev_col:
    tests.append("SD – Customer Frequency vs Revenue")
if cat_col and rev_col:
    tests.append("SD – Category Revenue Differences")

if not tests:
    st.error(
        "No governance tests available with the current column mapping. "
        "Map at least one of: Stock, Lead Time, Revenue, Supplier, Customer, Category."
    )
    st.stop()

selected_test = st.sidebar.selectbox("Select hypothesis", tests)
st.sidebar.markdown("---")
st.sidebar.metric("Significance level (alpha)", f"{ALPHA:.2f}")

# =========================================================
# EXECUTIVE SNAPSHOT
# =========================================================
min_dt = work[date_col].min()
max_dt = work[date_col].max()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Records analysed", f"{len(work):,}")
k2.metric("Distinct materials/SKUs", f"{work[sku_col].nunique():,}")
k3.metric("Start date", min_dt.strftime("%Y-%m-%d") if pd.notna(min_dt) else "—")
k4.metric("End date", max_dt.strftime("%Y-%m-%d") if pd.notna(max_dt) else "—")

st.markdown("---")

# =========================================================
# HELPERS
# =========================================================
def _sig_flag(p_value: float) -> str:
    return "Significant" if p_value < ALPHA else "Not significant"

def decision_panel(p_value: float, effect_text: str, recommendation_text: str):
    decision = "Reject H0" if p_value < ALPHA else "Fail to Reject H0"

    c1, c2, c3 = st.columns(3)
    c1.metric("Decision", decision)
    c2.metric("P-value", f"{p_value:.4f}")
    c3.metric("Result", _sig_flag(p_value))

    st.markdown("**Effect interpretation**")
    st.write(effect_text)

    st.markdown("**Recommended business action**")
    st.write(recommendation_text)

def safe_group_list(series: pd.Series):
    unique_vals = series.dropna().unique()
    return [v for v in unique_vals if pd.notna(v)]

# =========================================================
# TEST 1 — MM: STOCK VS DEMAND (Pearson)
# =========================================================
if selected_test == "MM – Inventory Availability vs Sales Volume":
    st.subheader("MM: Inventory Availability vs Sales Volume")
    st.write(
        "Business question: Do lower inventory levels correlate with reduced sales volume? "
        "Method: Pearson correlation (linear relationship)."
    )

    stock = work[stock_col].dropna()
    qty = work.loc[stock.index, qty_col].dropna()
    aligned = pd.concat([stock, qty], axis=1).dropna()

    if aligned.shape[0] < 10:
        st.error("Insufficient data points to run correlation. Provide more records or review mappings.")
        st.stop()

    corr, p = stats.pearsonr(aligned.iloc[:, 0], aligned.iloc[:, 1])

    decision_panel(
        p_value=p,
        effect_text=f"Pearson correlation r = {corr:.3f}. "
                    f"{'Higher stock is associated with higher sales.' if corr > 0 else 'Higher stock is associated with lower sales.'}",
        recommendation_text=(
            "If significant and negative: review replenishment triggers, safety stock, and service-level targets. "
            "If not significant: stock may not be the primary driver; validate demand drivers and substitution effects."
        )
    )

# =========================================================
# TEST 2 — MM: LEAD TIME IMPACT (Regression)
# =========================================================
elif selected_test == "MM – Lead Time Impact on Demand":
    st.subheader("MM: Lead Time Impact on Demand")
    st.write(
        "Business question: Does longer lead time impact demand levels? "
        "Method: Linear regression (lead time as predictor of demand)."
    )

    subset = work[[lead_col, qty_col]].dropna()
    if subset.shape[0] < 15:
        st.error("Insufficient data points to run regression. Provide more records or review mappings.")
        st.stop()

    X = subset[[lead_col]].values
    y = subset[qty_col].values

    model = LinearRegression().fit(X, y)
    r2 = float(model.score(X, y))

    # use correlation p-value as a quick significance proxy
    corr, p = stats.pearsonr(subset[lead_col], subset[qty_col])

    slope = float(model.coef_[0])
    intercept = float(model.intercept_)

    decision_panel(
        p_value=p,
        effect_text=(
            f"Regression form: Demand = {intercept:.3f} + ({slope:.3f} × Lead Time). "
            f"R² = {r2:.3f}. Correlation r = {corr:.3f}."
        ),
        recommendation_text=(
            "If significant and slope is negative: prioritize supplier development, alternate sourcing, or buffer policy updates. "
            "If slope is positive or insignificant: validate whether lead time is a consequence of volume, not a driver."
        )
    )

# =========================================================
# TEST 3 — MM: SUPPLIER REVENUE CONCENTRATION (Kruskal-Wallis)
# =========================================================
elif selected_test == "MM – Supplier Revenue Concentration":
    st.subheader("MM: Supplier Revenue Concentration")
    st.write(
        "Business question: Is revenue distribution significantly different across suppliers? "
        "Method: Kruskal-Wallis (non-parametric multi-group comparison)."
    )

    subset = work[[sup_col, rev_col]].dropna()
    suppliers = safe_group_list(subset[sup_col])

    if len(suppliers) < 2:
        st.error("Need at least 2 suppliers with revenue to run this test.")
        st.stop()

    groups = [subset.loc[subset[sup_col] == s, rev_col].values for s in suppliers]
    groups = [g for g in groups if len(g) >= 3]

    if len(groups) < 2:
        st.error("Not enough samples per supplier. Ensure each supplier has at least a few revenue records.")
        st.stop()

    stat, p = stats.kruskal(*groups)

    decision_panel(
        p_value=p,
        effect_text=f"Kruskal-Wallis statistic = {stat:.3f}. Compared {len(groups)} suppliers.",
        recommendation_text=(
            "If significant: revenue concentration differs by supplier; review sourcing dependency and negotiate SLAs. "
            "If not significant: supplier revenue distribution appears comparable; focus on lead time and quality KPIs."
        )
    )

# =========================================================
# TEST 4 — SD: CUSTOMER FREQUENCY VS REVENUE (Spearman)
# =========================================================
elif selected_test == "SD – Customer Frequency vs Revenue":
    st.subheader("SD: Customer Frequency vs Revenue")
    st.write(
        "Business question: Do repeat-buying customers contribute disproportionately to revenue? "
        "Method: Spearman rank correlation (monotonic relationship)."
    )

    subset = work[[cust_col, rev_col]].dropna()
    if subset.empty:
        st.error("Customer and revenue data are required to run this test.")
        st.stop()

    rfm = (
        subset.groupby(cust_col)
        .agg(frequency=(cust_col, "count"), revenue=(rev_col, "sum"))
    )

    if rfm.shape[0] < 5:
        st.error("Insufficient number of customers for a reliable test.")
        st.stop()

    corr, p = stats.spearmanr(rfm["frequency"], rfm["revenue"])

    decision_panel(
        p_value=p,
        effect_text=f"Spearman correlation rho = {corr:.3f}. Based on {rfm.shape[0]} customers.",
        recommendation_text=(
            "If significant: prioritize key-account management, pricing governance, and retention programs. "
            "If not significant: revenue may be driven by basket size, not purchase frequency; validate segmentation."
        )
    )

# =========================================================
# TEST 5 — SD: CATEGORY REVENUE DIFFERENCES (ANOVA)
# =========================================================
elif selected_test == "SD – Category Revenue Differences":
    st.subheader("SD: Category Revenue Differences")
    st.write(
        "Business question: Do product categories differ significantly in revenue performance? "
        "Method: One-way ANOVA (mean comparison across categories)."
    )

    subset = work[[cat_col, rev_col]].dropna()
    cats = safe_group_list(subset[cat_col])

    if len(cats) < 2:
        st.error("Need at least 2 categories with revenue to run ANOVA.")
        st.stop()

    groups = [subset.loc[subset[cat_col] == c, rev_col].values for c in cats]
    groups = [g for g in groups if len(g) >= 3]

    if len(groups) < 2:
        st.error("Not enough samples per category. Ensure each category has multiple revenue records.")
        st.stop()

    f_stat, p = stats.f_oneway(*groups)

    decision_panel(
        p_value=p,
        effect_text=f"ANOVA F-statistic = {f_stat:.3f}. Compared {len(groups)} categories.",
        recommendation_text=(
            "If significant: prioritize categories with stronger economics and service outcomes. "
            "If not significant: category-level performance is similar; shift focus to SKU/customer segmentation."
        )
    )

# =========================================================
# AUDIT FOOTER
# =========================================================
st.markdown("---")
st.caption(
    "All outputs are computed dynamically from the uploaded dataset and saved mapping. "
    "This module supports governance decisions and audit traceability for SAP MM and SD analytics."
)
