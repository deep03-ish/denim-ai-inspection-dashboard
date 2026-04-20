import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Denim AI Inspection", layout="wide")

st.title("Denim AI Quality Inspection Dashboard")
st.caption("AI + Rule-Based + ML Prediction System")

# -------------------------------
# DATASET
# -------------------------------
data = [
    {"Garment": "DEN-001", "Zone": "A", "Stage": "Wash", "Delta_E": 0.8},
    {"Garment": "DEN-002", "Zone": "A", "Stage": "Wash", "Delta_E": 1.9},
    {"Garment": "DEN-003", "Zone": "B", "Stage": "Stitch", "Delta_E": 2.2},
    {"Garment": "DEN-004", "Zone": "C", "Stage": "Finish", "Delta_E": 0.5},
    {"Garment": "DEN-005", "Zone": "B", "Stage": "Stitch", "Delta_E": 1.7},
    {"Garment": "DEN-006", "Zone": "A", "Stage": "Wash", "Delta_E": 1.1},
    {"Garment": "DEN-007", "Zone": "C", "Stage": "Finish", "Delta_E": 2.8},
    {"Garment": "DEN-008", "Zone": "B", "Stage": "Stitch", "Delta_E": 0.9},
    {"Garment": "DEN-009", "Zone": "A", "Stage": "Wash", "Delta_E": 2.5},
    {"Garment": "DEN-010", "Zone": "C", "Stage": "Finish", "Delta_E": 1.3},
    {"Garment": "DEN-011", "Zone": "B", "Stage": "Stitch", "Delta_E": 1.6},
    {"Garment": "DEN-012", "Zone": "A", "Stage": "Wash", "Delta_E": 0.6},
]

df = pd.DataFrame(data)

# -------------------------------
# RULE-BASED LABEL (GROUND TRUTH)
# -------------------------------
df["Defect"] = df["Delta_E"].apply(lambda x: 1 if x > 1.5 else 0)

# -------------------------------
# ENCODE CATEGORICAL DATA
# -------------------------------
df_encoded = pd.get_dummies(df[["Zone", "Stage"]])
df_encoded["Delta_E"] = df["Delta_E"]

X = df_encoded
y = df["Defect"]

# -------------------------------
# TRAIN ML MODEL
# -------------------------------
model = LogisticRegression()
model.fit(X, y)

# -------------------------------
# SIDEBAR INPUT (WHAT-IF SIMULATION)
# -------------------------------
st.sidebar.header("What-if Simulation")

zone_input = st.sidebar.selectbox("Zone", ["A", "B", "C"])
stage_input = st.sidebar.selectbox("Stage", ["Wash", "Stitch", "Finish"])
delta_input = st.sidebar.slider("Delta E Value", 0.0, 3.0, 1.0)

# Convert input to model format
input_df = pd.DataFrame({
    "Zone_A": [1 if zone_input == "A" else 0],
    "Zone_B": [1 if zone_input == "B" else 0],
    "Zone_C": [1 if zone_input == "C" else 0],
    "Stage_Finish": [1 if stage_input == "Finish" else 0],
    "Stage_Stitch": [1 if stage_input == "Stitch" else 0],
    "Stage_Wash": [1 if stage_input == "Wash" else 0],
    "Delta_E": [delta_input]
})

# Align columns
input_df = input_df.reindex(columns=X.columns, fill_value=0)

# Prediction
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

# -------------------------------
# DISPLAY PREDICTION
# -------------------------------
st.subheader("AI Prediction Output")

col1, col2 = st.columns(2)

col1.metric("Predicted Defect", "YES" if prediction == 1 else "NO")
col2.metric("Defect Probability", f"{round(probability*100,2)} %")

# -------------------------------
# KPI SECTION
# -------------------------------
st.subheader("System Metrics")

c1, c2, c3 = st.columns(3)

c1.metric("Total Garments", len(df))
c2.metric("Defects", df[df["Defect"] == 1].shape[0])
c3.metric("Average Delta E", round(df["Delta_E"].mean(), 2))

# -------------------------------
# VISUAL ANALYSIS
# -------------------------------
st.subheader("Zone-wise Defect Distribution")

zone_defects = df.groupby("Zone")["Defect"].sum()
st.bar_chart(zone_defects)

# -------------------------------
# DELTA E DISTRIBUTION
# -------------------------------
st.subheader("Delta E Distribution")

fig, ax = plt.subplots()
ax.hist(df["Delta_E"], bins=5)
st.pyplot(fig)

# -------------------------------
# DATA TABLE
# -------------------------------
st.subheader("Inspection Data")

st.dataframe(df, use_container_width=True)

# -------------------------------
# FOOTER
# -------------------------------
st.write("---")
st.caption("ML + Rule-Based Hybrid Inspection System")