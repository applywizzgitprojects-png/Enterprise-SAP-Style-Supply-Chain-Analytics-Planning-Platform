import pandas as pd
import streamlit as st

def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

@st.cache_data(show_spinner=False)
def load_csv(uploaded_file) -> pd.DataFrame:
    df = pd.read_csv(uploaded_file)
    return _clean_columns(df)

def ensure_dataset_loaded() -> pd.DataFrame:
    """
    Loads a CSV via upload once and stores it in st.session_state['df'].
    This makes the dataset available to all pages.
    """
    st.sidebar.header("📂 Data")
    uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

    if uploaded is None:
        st.info("⬅️ Upload a CSV from the sidebar to start using the app.")
        st.stop()

    df = load_csv(uploaded)
    st.session_state["df"] = df
    return df
