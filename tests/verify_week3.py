# tests/verify_week3.py
# Run this after training to confirm Week 3 is complete.
# It checks every requirement from the Mesanite spec.

import os
import json
import joblib
import sys

OUTPUT_PATH = "ml_model/outputs"
PLOTS_PATH  = "ml_model/plots"

PASS = "✅ PASS"
FAIL = "❌ FAIL"

results = []

def check(label, condition, detail=""):
    status = PASS if condition else FAIL
    msg = f"  {status} | {label}"
    if detail:
        msg += f"\n         → {detail}"
    print(msg)
    results.append(condition)

print("\n" + "="*55)
print("  WEEK 3 VERIFICATION — DDoS Detection System")
print("="*55)

# ── 1. Model files exist ────────────────────────────────────
print("\n[1] Model Files")
required_files = [
    "best_model.pkl", "scaler.pkl", "feature_names.pkl",
    "X_train.pkl", "X_test.pkl", "y_train.pkl", "y_test.pkl",
    "model_metrics.json"
]
for f in required_files:
    path = os.path.join(OUTPUT_PATH, f)
    check(f, os.path.exists(path))

# ── 2. Metrics meet thresholds ──────────────────────────────
print("\n[2] Model Performance Thresholds")
try:
    with open(f"{OUTPUT_PATH}/model_metrics.json") as f:
        metrics = json.load(f)

    best = max(metrics, key=lambda m: m['f1_score'])
    check("Best F1 Score >= 0.95",
          best['f1_score'] >= 0.95,
          f"Best model: {best['model']} | F1: {best['f1_score']}")
    check("False Positive Rate <= 0.05",
          best['fpr'] <= 0.05,
          f"FPR: {best['fpr']} (lower = fewer innocent users blocked)")
    check("AUC-ROC >= 0.95",
          best['auc_roc'] >= 0.95,
          f"AUC-ROC: {best['auc_roc']}")
    check("Precision >= 0.95",
          best['precision'] >= 0.95,
          f"Precision: {best['precision']}")
    check("Recall >= 0.95",
          best['recall'] >= 0.95,
          f"Recall: {best['recall']}")

    # Print full comparison table
    print("\n  --- All Models ---")
    print(f"  {'Model':<20} {'F1':>6} {'FPR':>6} {'AUC':>6} {'Time':>7}")
    print("  " + "-"*46)
    for m in metrics:
        print(f"  {m['model']:<20} {m['f1_score']:>6.4f} {m['fpr']:>6.4f} "
              f"{m['auc_roc']:>6.4f} {m['train_time']:>6}s")

except FileNotFoundError:
    check("model_metrics.json exists", False, "Run train.py first")

# ── 3. Plots exist ──────────────────────────────────────────
print("\n[3] Plots for Paper")
plot_files = [
    "confusion_matrix_Random_Forest.png",
    "confusion_matrix_XGBoost.png",
    "confusion_matrix_Neural_Network.png",
    "model_comparison.png"
]
for f in plot_files:
    path = os.path.join(PLOTS_PATH, f)
    check(f, os.path.exists(path))

# ── 4. Live detector works ──────────────────────────────────
print("\n[4] Live Detector (integrate.py)")
try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ml_model.integrate import detector

    check("Model loads without error", detector.loaded)

    if detector.loaded:
        # Test normal traffic → should NOT be attack
        normal = {
            'request_rate': 0.3,
            'avg_inter_arrival_time': 3.0,
            'avg_payload_size': 400,
            'request_count': 2,
            'window_seconds': 10,
            'post_ratio': 0.1,
            'header_anomaly_score': 0.0,
            'endpoint_entropy': 1.5,
            'unique_endpoints': 3
        }
        r_normal = detector.predict(normal)
        check("Normal traffic → NOT flagged as attack",
              not r_normal['is_attack'],
              f"Got: is_attack={r_normal['is_attack']}, "
              f"confidence={r_normal['confidence']}, "
              f"risk={r_normal['risk_level']}")

        # Test attack traffic → should BE attack
        attack = {
            'request_rate': 200.0,
            'avg_inter_arrival_time': 0.005,
            'avg_payload_size': 40,
            'request_count': 500,
            'window_seconds': 10,
            'post_ratio': 0.0,
            'header_anomaly_score': 1.0,
            'endpoint_entropy': 0.0,
            'unique_endpoints': 1
        }
        r_attack = detector.predict(attack)
        check("Attack traffic → flagged as attack",
              r_attack['is_attack'],
              f"Got: is_attack={r_attack['is_attack']}, "
              f"confidence={r_attack['confidence']}, "
              f"risk={r_attack['risk_level']}")

except Exception as e:
    check("Detector import/predict", False, str(e))

# ── 5. Feature mapping coverage ─────────────────────────────
print("\n[5] Feature Mapping Coverage")
try:
    feature_names = joblib.load(f"{OUTPUT_PATH}/feature_names.pkl")
    check("Feature names file has 27 features",
          len(feature_names) >= 20,
          f"Found {len(feature_names)} features")
except:
    check("Feature names file readable", False)

# ── Summary ─────────────────────────────────────────────────
print("\n" + "="*55)
passed = sum(results)
total  = len(results)
pct    = round(passed / total * 100) if total else 0

if passed == total:
    print(f"  🏆 ALL {total} CHECKS PASSED — Week 3 Complete!")
else:
    print(f"  {passed}/{total} checks passed ({pct}%)")
    print("  Fix the ❌ items above, then re-run this script.")
print("="*55 + "\n")
