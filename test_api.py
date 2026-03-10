"""Quick test script for the FastAPI endpoints."""
import pandas as pd
import json
import requests

BASE_URL = "http://127.0.0.1:8000"

# Load dataset
df = pd.read_csv("data/uci-secom.csv/uci-secom.csv")

# --- 1. Health ---
print("=" * 60)
print("GET /health")
r = requests.get(f"{BASE_URL}/health")
print(json.dumps(r.json(), indent=2))

# --- 2. Predict (Pass sample) ---
print("\n" + "=" * 60)
print("POST /predict — Pass sample (row 0, label=-1)")
row = df.iloc[0].drop(["Time", "Pass/Fail"]).to_dict()
row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
r = requests.post(f"{BASE_URL}/predict", json={"sensors": row})
print(json.dumps(r.json(), indent=2))

# --- 3. Predict (Fail sample) ---
print("\n" + "=" * 60)
fail_df = df[df["Pass/Fail"] == 1]
print(f"POST /predict — Fail sample (row {fail_df.index[0]}, label=1)")
row = fail_df.iloc[0].drop(["Time", "Pass/Fail"]).to_dict()
row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
r = requests.post(f"{BASE_URL}/predict", json={"sensors": row})
result = r.json()
print(json.dumps(result, indent=2))

# --- 4. Metrics ---
print("\n" + "=" * 60)
print("GET /metrics")
r = requests.get(f"{BASE_URL}/metrics")
print(json.dumps(r.json(), indent=2))

print("\n" + "=" * 60)
print("All endpoint tests completed successfully!")
