# =========================================================
# ENTERPRISE DEMAND FORECASTING (SAP SD + PP)
# =========================================================

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.tsa.stattools import adfuller

from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.optimizers import Adam

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Demand Planning & Forecasting (SAP SD / PP)",
    page_icon="📈",
    layout="wide"
)

st.title("Demand Planning & Forecasting – SAP SD / PP")
st.caption(
    "Enterprise demand planning module simulating SAP SD demand signals "
    "and SAP PP Planned Independent Requirements (PIR)."
)

# =========================================================
# DATA ACCESS (FROM INFO PAGE)
# =========================================================
df = st.session_state.get("df")
m = st.session_state.get("column_map")

if df is None or m is None:
    st.error("Please upload and map data in the Info page before proceeding.")
    st.stop()

date_col = m.get("date")
sku_col = m.get("sku")
qty_col = m.get("quantity")

if not all([date_col, sku_col, qty_col]):
    st.error("Mandatory mappings missing: Date, SKU, Quantity.")
    st.stop()

# =========================================================
# SIDEBAR – SAP STYLE CONTROLS
# =========================================================
st.sidebar.header("Planning Configuration (SAP SD)")

sku_list = sorted(df[sku_col].dropna().astype(str).unique())
selected_sku = st.sidebar.selectbox("Material / SKU", sku_list)

agg_label = st.sidebar.selectbox(
    "Time Aggregation",
    ["Daily", "Weekly", "Monthly"],
    index=1
)
freq_map = {"Daily": "D", "Weekly": "W", "Monthly": "M"}
freq = freq_map[agg_label]

smoothing_window = st.sidebar.slider("Smoothing Window", 1, 12, 4)
forecast_horizon = st.sidebar.slider("Forecast Horizon (Periods)", 6, 104, 26)

with st.sidebar.expander("LSTM Parameters"):
    lookback = st.slider("Lookback Window", 6, 52, 24)
    epochs = st.slider("Epochs", 20, 200, 80)
    batch_size = st.selectbox("Batch Size", [8, 16, 32], index=1)
    learning_rate = st.selectbox("Learning Rate", [0.0005, 0.001, 0.002], index=1)

run_forecast = st.sidebar.button("Run Forecast", type="primary")

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def adf_test(series: pd.Series):
    series = series.dropna()
    if len(series) < 10:
        return None, None
    stat, p, *_ = adfuller(series)
    return stat, p

def build_lstm(steps, lr):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(steps, 1)),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse")
    return model

def create_sequences(data, steps):
    X, y = [], []
    for i in range(len(data) - steps):
        X.append(data[i:i+steps])
        y.append(data[i+steps])
    return np.array(X), np.array(y)

# =========================================================
# DATA PREPARATION
# =========================================================
if not run_forecast:
    st.info("Configure parameters in the sidebar and click **Run Forecast**.")
    st.stop()

df_sku = df[df[sku_col].astype(str) == selected_sku].copy()
df_sku[date_col] = pd.to_datetime(df_sku[date_col], errors="coerce")
df_sku[qty_col] = pd.to_numeric(df_sku[qty_col], errors="coerce")
df_sku = df_sku.dropna(subset=[date_col, qty_col])

if df_sku.empty:
    st.error("No valid data after cleaning for this SKU.")
    st.stop()

ts = (
    df_sku
    .groupby(date_col)[qty_col]
    .sum()
    .sort_index()
    .resample(freq)
    .sum()
)

ts = ts.to_frame("demand")
ts["smoothed"] = ts["demand"].rolling(smoothing_window, min_periods=1).mean()

# =========================================================
# DATA QUALITY KPIs (EXECUTIVE)
# =========================================================
k1, k2, k3, k4 = st.columns(4)
k1.metric("Material", selected_sku)
k2.metric("Periods", len(ts))
k3.metric("Start Date", ts.index.min().strftime("%Y-%m-%d"))
k4.metric("End Date", ts.index.max().strftime("%Y-%m-%d"))


adf_stat, adf_p = adf_test(ts["smoothed"])

with st.expander("Data Diagnostics & Stationarity"):
    st.write(f"Aggregation: **{agg_label}** | Smoothing Window: **{smoothing_window}**")
    if adf_p is None:
        st.warning("ADF test not applicable (insufficient data).")
    else:
        st.write(f"ADF p-value: **{adf_p:.4f}**")
        st.write("Stationary:", "Yes" if adf_p <= 0.05 else "No (trend/seasonality present)")

st.markdown("---")

# =========================================================
# TABS – ENTERPRISE STRUCTURE
# =========================================================
tab1, tab2, tab3 = st.tabs(
    ["📊 Demand Overview", "🧠 Forecast Models", "📤 Export & PIR Output"]
)

# =========================================================
# TAB 1 – DEMAND OVERVIEW (SAP SD)
# =========================================================
with tab1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=ts["demand"], name="Actual Demand"))
    fig.add_trace(go.Scatter(x=ts.index, y=ts["smoothed"], name="Smoothed Demand"))
    fig.update_layout(
        title="Demand Signal (SAP SD)",
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title="Quantity"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "SAP SD View: This demand signal represents sales-order-driven consumption. "
        "High volatility impacts inventory buffers and production stability."
    )

# =========================================================
# TAB 2 – FORECASTING (SAP PP / PIR)
# =========================================================
with tab2:
    if len(ts) < lookback + 12:
        st.error("Not enough data points for LSTM. Use finer aggregation or reduce lookback.")
        st.stop()

    split = int(len(ts) * 0.8)
    train, test = ts.iloc[:split], ts.iloc[split:]

    # --- Baseline: Moving Average ---
    baseline_value = train["smoothed"].rolling(6).mean().iloc[-1]
    baseline_pred = pd.Series(
        [baseline_value] * len(test),
        index=test.index
    )
    baseline_mape = mean_absolute_percentage_error(test["smoothed"], baseline_pred)

    # --- LSTM ---
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(ts[["smoothed"]])

    X, y = create_sequences(scaled, lookback)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    X_train, X_test = X[:split-lookback], X[split-lookback:]
    y_train, y_test = y[:split-lookback], y[split-lookback:]

    model = build_lstm(lookback, learning_rate)
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    preds_scaled = model.predict(X_test, verbose=0)
    preds = scaler.inverse_transform(preds_scaled).flatten()

    pred_index = test.index[:len(preds)]
    lstm_mape = mean_absolute_percentage_error(test["smoothed"].iloc[:len(preds)], preds)

    # --- Future Forecast (PIR) ---
    last_seq = scaled[-lookback:].flatten()
    future_scaled = []

    for _ in range(forecast_horizon):
        x = last_seq.reshape(1, lookback, 1)
        p = model.predict(x, verbose=0)[0][0]
        future_scaled.append(p)
        last_seq = np.append(last_seq[1:], p)

    future_vals = scaler.inverse_transform(
        np.array(future_scaled).reshape(-1, 1)
    ).flatten()

    future_index = pd.date_range(ts.index.max(), periods=forecast_horizon + 1, freq=freq)[1:]
    future_series = pd.Series(future_vals, index=future_index)

    # KPIs
    m1, m2 = st.columns(2)
    m1.metric("LSTM MAPE", f"{lstm_mape*100:.2f}%")
    m2.metric("Baseline MAPE (MA)", f"{baseline_mape*100:.2f}%")

    # Plot
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=train.index, y=train["smoothed"], name="Train"))
    fig2.add_trace(go.Scatter(x=test.index, y=test["smoothed"], name="Test"))
    fig2.add_trace(go.Scatter(x=pred_index, y=preds, name="LSTM Fit"))
    fig2.add_trace(go.Scatter(x=future_series.index, y=future_series, name="Future Forecast"))
    fig2.update_layout(
        title="Forecast & Planned Independent Requirements (SAP PP)",
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title="Quantity"
    )
    st.plotly_chart(fig2, use_container_width=True)

# =========================================================
# TAB 3 – EXPORT (PIR OUTPUT)
# =========================================================
with tab3:
    pir = pd.DataFrame({
        "date": future_series.index,
        "planned_demand": future_series.values
    })

    st.subheader("Planned Independent Requirements (PIR)")
    st.dataframe(pir, use_container_width=True)

    st.download_button(
        "Download PIR Forecast",
        pir.to_csv(index=False),
        file_name=f"PIR_forecast_{selected_sku}.csv",
        mime="text/csv"
    )

    st.info(
        "SAP PP Usage: PIR values feed MRP to trigger procurement and production planning decisions."
    )
