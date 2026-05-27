# ml_model/capture_patterns.py
#
# Unknown Pattern Capture
# ─────────────────────────────────────────────────────────────────────────────
# Purpose:
#   When the ML model detects an attack that NO rule signature matched
#   (detection_method == 'ml_model'), the traffic pattern is "unknown" —
#   it wasn't seen during rule design.  We save these patterns to:
#       ml_model/dataset/new_patterns.csv
#
#   A separate auto_retrain.py watches this file.  When 50+ new patterns
#   accumulate, it appends them to training_data.csv and retrains the model
#   so the model learns from newly seen attack patterns over time.
#
# Called by:
#   middleware/proxy.py  —  after every ML-only HIGH/MEDIUM attack detection
#
# ─────────────────────────────────────────────────────────────────────────────

import csv
import os
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Path where new (unknown) patterns are staged before retraining
NEW_PATTERNS_CSV = Path("ml_model/dataset/new_patterns.csv")

# The 8 features the model was trained on (must match preprocess.py)
FEATURE_COLS = [
    'request_rate',
    'avg_inter_arrival_time',
    'avg_payload_size',
    'endpoint_entropy',
    'header_anomaly_score',
    'subnet_rate',
    'endpoint_global_rate',
    'post_ratio',
]

# How many new patterns to collect before triggering auto-retrain
RETRAIN_THRESHOLD = int(os.getenv("RETRAIN_THRESHOLD", "50"))


def save_unknown_pattern(features: dict, confidence: float, ip: str = "") -> bool:
    """
    Saves one unknown attack pattern to new_patterns.csv.

    Called by the middleware when:
      - detection_method == 'ml_model'  (no rule matched — truly unknown pattern)
      - is_attack == True
      - risk_level is HIGH or MEDIUM  (strong ML signal, not just borderline)

    Args:
        features:   The 8-feature dict extracted by the middleware for this IP.
        confidence: ML model's attack confidence (0.0 – 1.0).
        ip:         Client IP (stored for traceability, not used in training).

    Returns:
        True if the pattern was saved, False if skipped (missing features).
    """
    # Validate that we have meaningful feature values
    missing = [f for f in FEATURE_COLS if f not in features]
    if missing:
        logger.warning(f"CAPTURE | Skipping pattern from {ip} — missing features: {missing}")
        return False

    # Build the record
    record = {
        'timestamp'  : time.strftime('%Y-%m-%d %H:%M:%S'),
        'ip'         : ip,
        'confidence' : round(float(confidence), 4),
    }
    for col in FEATURE_COLS:
        record[col] = round(float(features.get(col, 0.0)), 4)
    record['label'] = 1   # attack

    # Append to CSV (create with header if new file)
    NEW_PATTERNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = NEW_PATTERNS_CSV.exists()

    all_cols = ['timestamp', 'ip', 'confidence'] + FEATURE_COLS + ['label']
    with open(NEW_PATTERNS_CSV, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_cols)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

    count = get_new_pattern_count()
    logger.info(
        f"CAPTURE | Unknown pattern saved from {ip} | "
        f"confidence={confidence:.3f} | "
        f"total new patterns: {count}/{RETRAIN_THRESHOLD}"
    )
    return True


def get_new_pattern_count() -> int:
    """Returns how many unknown patterns have been captured so far."""
    if not NEW_PATTERNS_CSV.exists():
        return 0
    try:
        with open(NEW_PATTERNS_CSV, 'r') as f:
            # Subtract 1 for header row
            return max(0, sum(1 for _ in f) - 1)
    except Exception:
        return 0


def should_retrain() -> bool:
    """Returns True when enough new patterns have accumulated for retraining."""
    return get_new_pattern_count() >= RETRAIN_THRESHOLD


def merge_new_patterns_into_training() -> int:
    """
    Appends all rows from new_patterns.csv into training_data.csv,
    keeping only the 8 model features + label.

    Called by auto_retrain.py after retraining completes.
    Returns the number of rows merged.
    """
    if not NEW_PATTERNS_CSV.exists():
        return 0

    training_csv = Path("ml_model/dataset/training_data.csv")
    if not training_csv.exists():
        logger.error("CAPTURE | training_data.csv not found — run preprocess_cce.py first")
        return 0

    merged = 0
    try:
        with open(NEW_PATTERNS_CSV, 'r') as src, \
             open(training_csv, 'a', newline='') as dst:

            reader = csv.DictReader(src)
            writer = csv.writer(dst)

            for row in reader:
                try:
                    values = [float(row[col]) for col in FEATURE_COLS]
                    values.append(int(row['label']))
                    writer.writerow(values)
                    merged += 1
                except (KeyError, ValueError):
                    continue  # skip malformed rows

        logger.info(f"CAPTURE | Merged {merged} new patterns into training_data.csv")
    except Exception as e:
        logger.error(f"CAPTURE | Merge failed: {e}")
        return 0

    return merged


def clear_new_patterns() -> None:
    """
    Deletes new_patterns.csv after a successful retrain.
    Starts fresh collection for the next retraining cycle.
    """
    if NEW_PATTERNS_CSV.exists():
        NEW_PATTERNS_CSV.unlink()
        logger.info("CAPTURE | new_patterns.csv cleared — ready for next collection cycle")


if __name__ == "__main__":
    # Quick smoke test
    print("Capture patterns smoke test")
    test_features = {
        'request_rate'          : 12.5,
        'avg_inter_arrival_time': 0.08,
        'avg_payload_size'      : 150.0,
        'endpoint_entropy'      : 0.1,
        'header_anomaly_score'  : 0.9,
        'subnet_rate'           : 6.0,
        'endpoint_global_rate'  : 20.0,
        'post_ratio'            : 0.0,
    }
    saved = save_unknown_pattern(test_features, confidence=0.94, ip="10.0.0.99")
    print(f"  Pattern saved: {saved}")
    print(f"  Total patterns: {get_new_pattern_count()}")
    print(f"  Should retrain: {should_retrain()}")
