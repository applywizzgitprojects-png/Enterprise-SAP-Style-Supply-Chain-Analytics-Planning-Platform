import streamlit as st
import pandas as pd

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="SAP Supply Chain – Data Governance",
    layout="wide"
)

st.title("SAP-Style Supply Chain Analytics")
st.caption(
    "Data onboarding, column standardisation, and governance framework "
    "aligned with SAP MM, SD, and PP processes"
)

st.markdown("---")

# =========================================================
# BUSINESS CONTEXT & SAP NARRATIVE
# =========================================================
with st.expander("Business Problem Statement", expanded=True):
    st.markdown(
        """
**Business Context**

The organization is facing recurring challenges related to supply chain execution, including:
- Frequent stock-outs impacting service levels
- Excess inventory resulting in high holding costs
- Demand volatility and inconsistent replenishment cycles
- Delays in order fulfillment caused by planning and lead-time inefficiencies

**Objective**

The objective of this project is to simulate **SAP-style supply chain analytics** aligned with  
**SAP MM (Materials Management), SD (Sales & Distribution), and PP (Production Planning)** in order to:

- Improve service level performance and fill rate
- Enhance OTIF (On-Time In-Full) delivery
- Optimize inventory levels and working capital
- Support data-driven planning and governance decisions
        """
    )

# =========================================================
# SAP MODULE COVERAGE
# =========================================================
with st.expander("SAP Modules Covered", expanded=False):
    st.markdown(
        """
| SAP Module | Scope Covered in This Project |
|-----------|------------------------------|
| **MM** | Procurement, inventory policy, safety stock, reorder point, inventory turnover |
| **SD** | Demand analysis, sales-driven consumption, revenue and customer insights |
| **PP** | Forecast-driven planning interpretation and demand-supply alignment |
        """
    )

# =========================================================
# END-TO-END SAP FLOW
# =========================================================
with st.expander("End-to-End Supply Chain Flow (SAP Thinking)", expanded=False):
    st.markdown(
        """
The project follows a realistic SAP-aligned supply chain flow:

Customer Demand  
→ Sales Orders (SD)  
→ Inventory Availability Check (MM)  
→ Reorder Trigger / Planning Signal  
→ Procurement or Production Planning (MM / PP)  
→ Fulfillment & Delivery  
→ KPI Improvement (OTIF, Fill Rate, Inventory Efficiency)
        """
    )

# =========================================================
# SAP-STYLE DATA STRUCTURE
# =========================================================
with st.expander("SAP-Style Data Structure & Mapping", expanded=False):
    st.markdown(
        """
Although the input dataset can be **any CSV**, columns are mapped to SAP-equivalent entities
to enable consistent, ERP-style analytics.

| Business Entity | SAP Equivalent |
|-----------------|---------------|
| Product / SKU | MARA – Material Master |
| Customer | KNA1 – Customer Master |
| Supplier / Vendor | LFA1 – Vendor Master |
| Stock Level | MARD – Inventory by Storage Location |
| Sales Transactions | VBAK / VBAP – Sales Orders |
| Forecast Output | PIR – Planned Independent Requirements |
        """
    )

st.markdown("---")

# =========================================================
# DATA UPLOAD
# =========================================================
st.subheader("Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing supply chain transactional or master data",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state["df"] = df

    st.success(f"Dataset loaded successfully: {df.shape[0]:,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(25), use_container_width=True)

    st.markdown("---")
    st.subheader("Column Mapping (SAP Alignment)")

    columns = ["(Not Available)"] + list(df.columns)

    def auto_map(label, keywords):
        selected = "(Not Available)"
        for col in df.columns:
            if any(k in col.lower() for k in keywords):
                selected = col
                break
        return st.selectbox(label, columns, index=columns.index(selected))

    col_date = auto_map("Date (Mandatory)", ["date", "order", "transaction", "created"])
    col_sku = auto_map("Material / SKU (Mandatory)", ["sku", "material", "product", "item", "code"])
    col_qty = auto_map("Quantity / Demand (Mandatory)", ["quantity", "qty", "units", "demand"])
    col_rev = auto_map("Revenue / Sales Value (Optional)", ["revenue", "amount", "sales", "value"])
    col_stock = auto_map("Stock Level (Optional)", ["stock", "inventory", "on hand"])
    col_lead = auto_map("Lead Time (Optional)", ["lead", "lead time"])
    col_cust = auto_map("Customer (Optional)", ["customer", "client", "customer id"])
    col_cat = auto_map("Product Category (Optional)", ["category", "segment", "family"])
    col_sup = auto_map("Supplier / Vendor (Optional)", ["supplier", "vendor", "manufacturer"])

    if st.button("Save Column Mapping"):
        if col_date == "(Not Available)" or col_sku == "(Not Available)" or col_qty == "(Not Available)":
            st.error("Date, Material/SKU, and Quantity are mandatory mappings.")
        else:
            column_map = {
                "date": col_date,
                "sku": col_sku,
                "quantity": col_qty,
                "revenue": None if col_rev == "(Not Available)" else col_rev,
                "stock": None if col_stock == "(Not Available)" else col_stock,
                "lead_time": None if col_lead == "(Not Available)" else col_lead,
                "customer": None if col_cust == "(Not Available)" else col_cust,
                "category": None if col_cat == "(Not Available)" else col_cat,
                "supplier": None if col_sup == "(Not Available)" else col_sup,
            }

            st.session_state["column_map"] = column_map
            st.success("Column mapping saved successfully. You may now proceed to analytics modules.")
            st.json(column_map)

else:
    st.info("Upload a CSV file to begin data onboarding and column standardisation.")

st.markdown("---")

# =========================================================
# GOVERNANCE & DOCUMENTATION GUIDANCE
# =========================================================


with st.expander("Business Recommendation Framework", expanded=False):
    st.markdown(
        """
Each analytical module should conclude with actionable business recommendations,
explicitly linked to SAP modules and KPIs.

Examples:
- Reduce safety stock for slow-moving materials (MM → Holding Cost Reduction)
- Improve supplier selection for long lead-time vendors (MM → OTIF Improvement)
- Align production planning with forecasted demand (PP → Backorder Reduction)
- Optimize reorder points for volatile materials (MM → Fill Rate Improvement)
        """
    )
