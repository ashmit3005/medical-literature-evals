"""
Run the full explanation engine on 3 test scenarios and dump all raw outputs.
This is the observability script for Phase 5 — inspect everything before tuning.
"""

import json
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

from src.explanation.engine import ExplanationEngine

DATA_DIR = Path("data/processed")
df = pd.read_parquet(DATA_DIR / "features.parquet")

with open(DATA_DIR / "phase2_config.json") as f:
    config = json.load(f)
feature_cols = config["feature_columns"]

engine = ExplanationEngine(model="gpt-4o-mini", temperature=0.2, n_papers=5)

# --- Test Case 1: Clear stress window ---
print("\n" + "=" * 70)
print("TEST CASE 1: Clear stress window")
print("=" * 70)
stress_row = df[df["label"] == 2].iloc[5]
stress_features = stress_row[feature_cols].to_dict()
result1 = engine.generate_explanation(stress_features)
print(engine.inspect())
print("\n--- FULL JSON RESPONSE ---")
print(json.dumps(json.loads(result1.model_dump_json()), indent=2))

# --- Test Case 2: Baseline window ---
print("\n" + "=" * 70)
print("TEST CASE 2: Baseline window")
print("=" * 70)
baseline_row = df[df["label"] == 1].iloc[5]
baseline_features = baseline_row[feature_cols].to_dict()
result2 = engine.generate_explanation(baseline_features)
print(engine.inspect())
print("\n--- FULL JSON RESPONSE ---")
print(json.dumps(json.loads(result2.model_dump_json()), indent=2))

# --- Test Case 3: Stress with escalation (consecutive windows) ---
print("\n" + "=" * 70)
print("TEST CASE 3: Stress with escalation risk")
print("=" * 70)
result3 = engine.generate_explanation(stress_features, consecutive_stress_count=4)
print(engine.inspect())
print("\n--- FULL JSON RESPONSE ---")
print(json.dumps(json.loads(result3.model_dump_json()), indent=2))
