import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# Page Configuration
st.set_page_config(
    page_title="Isolation Forest",
    page_icon="🌲",
    layout="wide"
)

st.title("Isolation Forest Anomaly Detection")
st.write("Detecting unusual customers in Mall Customers Dataset")

# Load Dataset
csv_file = Path(__file__).parent / "Mall_Customers.csv"
df = pd.read_csv(csv_file)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Select Features
features = ['Annual Income (k$)', 'Spending Score (1-100)']

X = df[features]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Sidebar
st.sidebar.header("Model Parameters")

contamination = st.sidebar.slider(
    "Anomaly Percentage",
    min_value=0.01,
    max_value=0.20,
    value=0.05,
    step=0.01
)

# Train Model
model = IsolationForest(
    contamination=contamination,
    random_state=42
)

model.fit(X_scaled)

# Predictions
predictions = model.predict(X_scaled)

# Convert labels
df["Anomaly"] = predictions

# Count anomalies
normal_count = (df["Anomaly"] == 1).sum()
anomaly_count = (df["Anomaly"] == -1).sum()

st.subheader("Detection Summary")

col1, col2 = st.columns(2)

with col1:
    st.metric("Normal Customers", normal_count)

with col2:
    st.metric("Anomalies", anomaly_count)

# Show Results
st.subheader("Dataset with Predictions")
st.dataframe(df)

# Visualization
st.subheader("Anomaly Visualization")

fig, ax = plt.subplots(figsize=(8,6))

normal = df[df["Anomaly"] == 1]
anomaly = df[df["Anomaly"] == -1]

ax.scatter(
    normal["Annual Income (k$)"],
    normal["Spending Score (1-100)"],
    label="Normal"
)

ax.scatter(
    anomaly["Annual Income (k$)"],
    anomaly["Spending Score (1-100)"],
    label="Anomaly"
)

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("Isolation Forest Anomaly Detection")
ax.legend()

st.pyplot(fig)

# Display Anomalies
st.subheader("Detected Anomalies")

st.dataframe(
    df[df["Anomaly"] == -1]
)

st.success("Isolation Forest Model Completed Successfully!")