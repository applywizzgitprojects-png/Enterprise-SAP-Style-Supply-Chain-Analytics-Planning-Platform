import streamlit as st

def map_columns(df):
    st.sidebar.header("🧩 Column Mapping")

    st.sidebar.markdown(
        "Map your CSV columns to **business meanings**.\n"
        "This allows the platform to work with any dataset."
    )

    cols = list(df.columns)

    mapping = {}

    # Required fields
    mapping["date"] = st.sidebar.selectbox("📅 Date Column *", cols)
    mapping["sku"] = st.sidebar.selectbox("📦 SKU / Product Column *", cols)
    mapping["quantity"] = st.sidebar.selectbox("🔢 Quantity Column *", cols)

    st.sidebar.markdown("---")

    # Optional fields
    mapping["revenue"] = st.sidebar.selectbox(
        "💰 Revenue Column (optional)",
        ["None"] + cols
    )

    mapping["customer"] = st.sidebar.selectbox(
        "👤 Customer Column (optional)",
        ["None"] + cols
    )

    mapping["stock"] = st.sidebar.selectbox(
        "🏷 Stock Level Column (optional)",
        ["None"] + cols
    )

    mapping["lead_time"] = st.sidebar.selectbox(
        "⏱ Lead Time Column (optional)",
        ["None"] + cols
    )

    mapping["category"] = st.sidebar.selectbox(
        "📂 Category Column (optional)",
        ["None"] + cols
    )

    mapping["supplier"] = st.sidebar.selectbox(
        "🚚 Supplier Column (optional)",
        ["None"] + cols
    )

    # Convert "None" to None
    for k, v in mapping.items():
        if v == "None":
            mapping[k] = None

    # Validation
    required = ["date", "sku", "quantity"]
    missing = [k for k in required if not mapping.get(k)]

    if missing:
        st.sidebar.error(f"Missing required mappings: {missing}")
        st.stop()

    st.session_state["column_map"] = mapping
    return mapping
