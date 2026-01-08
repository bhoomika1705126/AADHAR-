import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from joblib import dump
import os

print("🚀 Starting Aadhaar model training")

# ===============================
# LOAD DATA
# ===============================
enrol = pd.read_csv("data/raw/enrolment.csv")
demo = pd.read_csv("data/raw/demo-update.csv")
bio = pd.read_csv("data/raw/bio-update.csv")

print("✅ Files loaded")

# ===============================
# CLEAN COLUMNS
# ===============================
def clean_cols(df):
    df.columns = (
        df.columns.str.lower()
        .str.strip()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df

enrol = clean_cols(enrol)
demo = clean_cols(demo)
bio = clean_cols(bio)

# ===============================
# DATE PARSING (SAFE)
# ===============================
for df in [enrol, demo, bio]:
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

print("✅ Date parsed")

# ===============================
# MELT ENROLMENT
# ===============================
enrol_long = enrol.melt(
    id_vars=["date", "state", "district", "pincode"],
    value_vars=["age_0_5", "age_5_17", "age_18_greater"],
    var_name="age_group",
    value_name="enrolment_count"
)

enrol_long["age_group"] = enrol_long["age_group"].str.replace("age_", "")
print("✅ Enrolment reshaped")

# ===============================
# MELT DEMO
# ===============================
demo_cols = [c for c in demo.columns if c.startswith("demo_")]

demo_long = demo.melt(
    id_vars=["date", "state", "district", "pincode"],
    value_vars=demo_cols,
    var_name="age_group",
    value_name="demographic_update_count"
)

demo_long["age_group"] = demo_long["age_group"].str.replace("demo_age_", "")
print("✅ Demographic reshaped")

# ===============================
# BIO DATA
# ===============================
bio_val = [c for c in bio.columns if c not in ["date", "state", "district", "pincode"]][0]
bio = bio.rename(columns={bio_val: "biometric_update_count"})
bio = bio[["date", "district", "biometric_update_count"]]

# ===============================
# MERGE
# ===============================
df = enrol_long.merge(
    demo_long,
    on=["date", "state", "district", "pincode", "age_group"],
    how="left"
)

df = df.merge(
    bio,
    on=["date", "district"],
    how="left"
)

print("✅ Data merged, rows:", len(df))

# ===============================
# KEEP NUMERIC ONLY FOR FILLNA
# ===============================
num_cols = [
    "enrolment_count",
    "demographic_update_count",
    "biometric_update_count"
]

df[num_cols] = df[num_cols].fillna(0)

# ===============================
# SORT FOR TIME FEATURES
# ===============================
df = df.sort_values(["district", "age_group", "date"])

# ===============================
# FEATURE ENGINEERING (SAFE)
# ===============================
df["update_to_enrol_ratio"] = (
    (df["demographic_update_count"] + df["biometric_update_count"])
    / (df["enrolment_count"] + 1)
)

# 🚨 IMPORTANT FIX — use transform, NOT apply
df["enrolment_velocity"] = (
    df.groupby(["district", "age_group"])["enrolment_count"]
      .transform(lambda x: x.pct_change().fillna(0))
)

df["failure_proxy"] = (
    df["biometric_update_count"]
    / (df["demographic_update_count"] + 1)
)

# Replace infinities
df.replace([np.inf, -np.inf], 0, inplace=True)

# ===============================
# TARGET VARIABLE
# ===============================
df["risk_score"] = (
    0.4 * df["update_to_enrol_ratio"] +
    0.3 * df["failure_proxy"] +
    0.3 * (-df["enrolment_velocity"])
)

# ===============================
# HARD SAMPLING (CRITICAL)
# ===============================
df = df.sample(n=100000, random_state=42)

print("✅ Features ready, training rows:", len(df))

# ===============================
# MODEL TRAINING (FAST)
# ===============================
X = df[
    ["update_to_enrol_ratio", "failure_proxy", "enrolment_velocity"]
]
y = df["risk_score"]

model = RandomForestRegressor(
    n_estimators=50,
    max_depth=5,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("✅ Model trained")

# ===============================
# SAVE OUTPUTS
# ===============================
os.makedirs("model", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

dump(model, "model/risk_model.pkl")
df.to_csv("data/processed/master.csv", index=False)

print("🎉 Aadhaar Pulse training COMPLETE")
