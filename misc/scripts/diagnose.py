# ml_model/diagnose.py
# Run this to understand what the model actually learned.
# It shows the real feature values from training data
# and tells us exactly what inputs trigger "attack" vs "normal".

import joblib
import numpy as np
import pandas as pd

OUTPUT_PATH = "ml_model/outputs"

print("\n" + "="*65)
print("  LOADING MODEL FILES")
print("="*65)
model         = joblib.load(f"{OUTPUT_PATH}/best_model.pkl")
scaler        = joblib.load(f"{OUTPUT_PATH}/scaler.pkl")
feature_names = joblib.load(f"{OUTPUT_PATH}/feature_names.pkl")
X_test        = joblib.load(f"{OUTPUT_PATH}/X_test.pkl")
y_test        = joblib.load(f"{OUTPUT_PATH}/y_test.pkl")
print("✅ All files loaded")

# ── Step 1: Sanity check on raw test data ──────────────────────────
print("\n" + "="*65)
print("  STEP 1: Does the model work on its OWN test data?")
print("="*65)
y_pred = model.predict(X_test[:1000])
y_real = np.array(y_test[:1000])
correct = (y_pred == y_real).mean()
print(f"  Accuracy on first 1000 test rows: {correct*100:.2f}%")

# Check one real attack row
attack_indices = np.where(np.array(y_test) == 1)[0]
normal_indices = np.where(np.array(y_test) == 0)[0]

if len(attack_indices) > 0:
    real_attack = X_test[attack_indices[0]:attack_indices[0]+1]
    prob = model.predict_proba(real_attack)[0][1]
    pred = model.predict(real_attack)[0]
    print(f"\n  Real attack row from test set:")
    print(f"    prediction = {pred}  ({'✅ ATTACK' if pred==1 else '❌ NORMAL'})")
    print(f"    confidence = {prob:.4f}")

if len(normal_indices) > 0:
    real_normal = X_test[normal_indices[0]:normal_indices[0]+1]
    prob = model.predict_proba(real_normal)[0][1]
    pred = model.predict(real_normal)[0]
    print(f"\n  Real normal row from test set:")
    print(f"    prediction = {pred}  ({'❌ ATTACK' if pred==1 else '✅ NORMAL'})")
    print(f"    confidence = {prob:.4f}")

# ── Step 2: What do real attack/normal values look like? ───────────
print("\n" + "="*65)
print("  STEP 2: Actual feature values in training data")
print("  (These are the UNSCALED real values the model learned from)")
print("="*65)

X_unscaled = scaler.inverse_transform(X_test)
df = pd.DataFrame(X_unscaled, columns=feature_names)
df['label'] = np.array(y_test)

normal_df = df[df['label'] == 0]
attack_df = df[df['label'] == 1]

print(f"\n  {'Feature':<32} {'Normal Mean':>14} {'Attack Mean':>14}")
print("  " + "-"*62)
for feat in feature_names:
    n_val = normal_df[feat].mean()
    a_val = attack_df[feat].mean()
    marker = " <<<" if abs(n_val - a_val) > max(abs(n_val), 1) * 0.5 else ""
    print(f"  {feat:<32} {n_val:>14.1f} {a_val:>14.1f}{marker}")

# ── Step 3: What does the scaler expect? ───────────────────────────
print("\n" + "="*65)
print("  STEP 3: Scaler mean values (what '0' maps to after scaling)")
print("="*65)
print(f"\n  {'Feature':<32} {'Scaler Mean':>14}")
print("  " + "-"*48)
for feat, mean_val in zip(feature_names, scaler.mean_):
    print(f"  {feat:<32} {mean_val:>14.1f}")

# ── Step 4: Test a hand-crafted attack vector using REAL values ────
print("\n" + "="*65)
print("  STEP 4: Build a synthetic attack vector from real data means")
print("="*65)

synthetic_attack = {}
for feat in feature_names:
    synthetic_attack[feat] = attack_df[feat].mean()

attack_df_input = pd.DataFrame([synthetic_attack])
scaled = scaler.transform(attack_df_input)
pred   = model.predict(scaled)[0]
prob   = model.predict_proba(scaled)[0][1]
print(f"\n  Synthetic attack (using real attack means from dataset):")
print(f"    prediction = {pred}  ({'✅ ATTACK' if pred==1 else '❌ NORMAL'})")
print(f"    confidence = {prob:.4f}")

# ── Step 5: Key features that separate normal from attack ──────────
print("\n" + "="*65)
print("  STEP 5: TOP FEATURES for separating attack vs normal")
print("  (Use these to build better live mappings)")
print("="*65)

# Compute normalised difference for each feature
diffs = []
for feat in feature_names:
    n = normal_df[feat].mean()
    a = attack_df[feat].mean()
    scale = max(abs(n), abs(a), 1)
    diffs.append((feat, n, a, abs(n - a) / scale))

diffs.sort(key=lambda x: -x[3])

print(f"\n  {'Feature':<32} {'Normal':>12} {'Attack':>12} {'Diff%':>8}")
print("  " + "-"*68)
for feat, n, a, d in diffs[:10]:
    print(f"  {feat:<32} {n:>12.1f} {a:>12.1f} {d*100:>7.0f}%")

print("\n✅ Diagnosis complete. Share this output to fix the mapping.\n")
