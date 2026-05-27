# ml_model/retrain.py
# False Positive Retraining Pipeline
#
# When an admin unblocks an IP from the dashboard (marking it as a false positive),
# the system saves that IP's feature vector with label=0 (normal traffic).
# This module retrains the XGBoost model by combining:
#   - Original training data (X_train, y_train pkl files)
#   - Accumulated false positive corrections (logs/false_positives.csv)
# The retrained model is saved as best_model.pkl and reloaded live.

import joblib
import pandas as pd
import numpy as np
import json
import time
import os
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

OUTPUT_PATH      = "ml_model/outputs"
FALSE_POS_PATH   = "logs/false_positives.csv"
RETRAIN_LOG_PATH = "logs/retrain_log.json"


def load_false_positives(feature_names: list) -> tuple:
    """
    Loads saved false positive feature vectors from CSV.
    Returns (X_fp, y_fp) arrays ready to merge with training data.
    Returns (None, None) if no false positives exist yet.
    """
    fp_path = Path(FALSE_POS_PATH)
    if not fp_path.exists() or fp_path.stat().st_size == 0:
        return None, None

    try:
        df = pd.read_csv(fp_path)
        if df.empty:
            return None, None

        # Keep only the columns that match the model's feature names
        available = [f for f in feature_names if f in df.columns]
        missing   = [f for f in feature_names if f not in df.columns]

        # Fill missing feature columns with 0
        for col in missing:
            df[col] = 0.0

        X_fp = df[feature_names].values.astype(float)
        y_fp = np.zeros(len(X_fp), dtype=int)  # label=0 (normal traffic)

        print(f"  Loaded {len(X_fp)} false positive corrections from {FALSE_POS_PATH}")
        return X_fp, y_fp

    except Exception as e:
        print(f"  Warning: Could not load false positives: {e}")
        return None, None


def retrain() -> dict:
    """
    Full retraining pipeline:
    1. Load original training data
    2. Load false positive corrections
    3. Combine and retrain XGBoost
    4. Save new model
    5. Return metrics dict

    Returns a dict with:
        success       : bool
        message       : str
        new_f1        : float
        new_fpr       : float
        fp_count      : int
        retrain_time  : float
        timestamp     : str
    """
    start = time.time()
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')

    try:
        # ── Step 1: Load original training data ──────────────────────────────
        print("Retrain: Loading original training data...")
        X_train = joblib.load(f"{OUTPUT_PATH}/X_train.pkl")
        X_test  = joblib.load(f"{OUTPUT_PATH}/X_test.pkl")
        y_train = joblib.load(f"{OUTPUT_PATH}/y_train.pkl")
        y_test  = joblib.load(f"{OUTPUT_PATH}/y_test.pkl")
        scaler  = joblib.load(f"{OUTPUT_PATH}/scaler.pkl")
        feature_names = joblib.load(f"{OUTPUT_PATH}/feature_names.pkl")
        print(f"  Original training set: {len(X_train):,} samples")

        # ── Step 2: Load false positive corrections ───────────────────────────
        X_fp, y_fp = load_false_positives(feature_names)
        fp_count = len(X_fp) if X_fp is not None else 0

        if X_fp is not None:
            # Scale false positive features using the existing scaler
            X_fp_scaled = scaler.transform(
                pd.DataFrame(X_fp, columns=feature_names)
            )
            # Combine: original training data + false positive corrections
            # False positives are added with higher weight (repeat 3x) so the
            # model learns not to block these traffic patterns
            X_combined = np.vstack([X_train] + [X_fp_scaled] * 3)
            y_combined = np.concatenate([y_train] + [y_fp] * 3)
            print(f"  Combined training set: {len(X_combined):,} samples "
                  f"({fp_count} FP corrections × 3 weight)")
        else:
            X_combined = X_train
            y_combined = y_train
            print("  No false positives found — retraining on original data only")

        # ── Step 3: Retrain XGBoost ───────────────────────────────────────────
        print("Retrain: Training XGBoost on combined dataset...")
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss',
            n_jobs=-1
        )
        model.fit(X_combined, y_combined)

        # ── Step 4: Evaluate on test set ──────────────────────────────────────
        y_pred = model.predict(X_test)
        f1  = round(float(f1_score(y_test, y_pred)), 4)
        prec = round(float(precision_score(y_test, y_pred)), 4)
        rec  = round(float(recall_score(y_test, y_pred)), 4)
        cm  = confusion_matrix(y_test, y_pred)
        TN, FP_count = cm[0][0], cm[0][1]
        fpr = round(FP_count / (FP_count + TN), 4) if (FP_count + TN) > 0 else 0.0

        print(f"  New F1 Score : {f1}")
        print(f"  New FPR      : {fpr}")

        # ── Step 5: Save retrained model ──────────────────────────────────────
        joblib.dump(model, f"{OUTPUT_PATH}/best_model.pkl")
        print(f"  Saved retrained model → {OUTPUT_PATH}/best_model.pkl")

        retrain_time = round(time.time() - start, 2)

        # ── Step 6: Log the retrain event ─────────────────────────────────────
        log_entry = {
            'timestamp'   : timestamp,
            'fp_count'    : fp_count,
            'new_f1'      : f1,
            'new_precision': prec,
            'new_recall'  : rec,
            'new_fpr'     : fpr,
            'retrain_time': retrain_time,
            'success'     : True
        }
        _append_retrain_log(log_entry)

        return {
            'success'     : True,
            'message'     : f"Model retrained successfully with {fp_count} false positive corrections.",
            'new_f1'      : f1,
            'new_precision': prec,
            'new_recall'  : rec,
            'new_fpr'     : fpr,
            'fp_count'    : fp_count,
            'retrain_time': retrain_time,
            'timestamp'   : timestamp
        }

    except Exception as e:
        retrain_time = round(time.time() - start, 2)
        error_msg = f"Retraining failed: {str(e)}"
        print(f"  ERROR: {error_msg}")

        log_entry = {
            'timestamp'   : timestamp,
            'fp_count'    : 0,
            'success'     : False,
            'error'       : error_msg,
            'retrain_time': retrain_time
        }
        _append_retrain_log(log_entry)

        return {
            'success'     : False,
            'message'     : error_msg,
            'retrain_time': retrain_time,
            'timestamp'   : timestamp
        }


def _append_retrain_log(entry: dict):
    """Appends a retrain event to the retrain log JSON file."""
    log_path = Path(RETRAIN_LOG_PATH)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    existing = []
    if log_path.exists():
        try:
            with open(log_path) as f:
                existing = json.load(f)
        except Exception:
            existing = []

    existing.append(entry)

    with open(log_path, 'w') as f:
        json.dump(existing, f, indent=2)


def get_retrain_history() -> list:
    """Returns the full retrain log history."""
    log_path = Path(RETRAIN_LOG_PATH)
    if not log_path.exists():
        return []
    try:
        with open(log_path) as f:
            return json.load(f)
    except Exception:
        return []


def get_false_positive_count() -> int:
    """Returns how many false positive corrections have been collected."""
    fp_path = Path(FALSE_POS_PATH)
    if not fp_path.exists():
        return 0
    try:
        df = pd.read_csv(fp_path)
        return len(df)
    except Exception:
        return 0
