# ml_model/capture_normal.py
#
# Captures real normal HTTP traffic features from the live middleware.
# When CAPTURE_NORMAL_TRAFFIC=true in .env, every request classified
# as genuinely normal (confidence < 0.3, not an attack) gets its 8
# features saved here with label=0.
#
# These samples become the "real normal traffic" component of the
# combined training dataset — measured from actual HTTP requests,
# not synthetically generated.

import csv
import os
import time
from pathlib import Path

NORMAL_CAPTURE_PATH = Path("ml_model/dataset/normal_traffic.csv")
CAPTURE_ENABLED     = os.getenv("CAPTURE_NORMAL_TRAFFIC", "false").lower() == "true"
MAX_NORMAL_SAMPLES  = int(os.getenv("MAX_NORMAL_SAMPLES", "500"))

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


def save_normal_sample(features: dict, ip: str = "") -> bool:
    """
    Saves one normal traffic sample to normal_traffic.csv.

    Only saves when:
      - CAPTURE_NORMAL_TRAFFIC=true in .env
      - request_count >= 3 (enough requests to compute meaningful features)
      - header_anomaly_score == 0.0 (full browser headers — genuine normal)
      - MAX_NORMAL_SAMPLES not yet reached

    Returns True if saved, False otherwise.
    """
    if not CAPTURE_ENABLED:
        return False

    # Only save when we have enough request history for meaningful features
    if int(features.get('request_count', 0)) < 3:
        return False

    # Only save genuinely normal traffic (full browser headers)
    # Anomaly > 0 means at least one header is missing — not a clean normal sample
    if float(features.get('header_anomaly_score', 1.0)) > 0.05:
        return False

    # Stop capturing once we have enough normal samples
    current_count = get_normal_sample_count()
    if current_count >= MAX_NORMAL_SAMPLES:
        return False

    NORMAL_CAPTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = NORMAL_CAPTURE_PATH.exists()

    try:
        with open(NORMAL_CAPTURE_PATH, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'ip'] + FEATURE_COLS + ['label'])
            if not file_exists:
                writer.writeheader()

            record = {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'ip'       : ip,
                'label'    : 0,   # normal traffic
            }
            for col in FEATURE_COLS:
                record[col] = round(float(features.get(col, 0.0)), 4)

            writer.writerow(record)
        return True

    except Exception:
        return False


def get_normal_sample_count() -> int:
    """Returns how many normal samples have been captured so far."""
    if not NORMAL_CAPTURE_PATH.exists():
        return 0
    try:
        with open(NORMAL_CAPTURE_PATH, 'r') as f:
            return max(0, sum(1 for _ in f) - 1)  # subtract header row
    except Exception:
        return 0


def is_capture_complete() -> bool:
    """Returns True when enough normal samples have been collected."""
    return get_normal_sample_count() >= MAX_NORMAL_SAMPLES


def clear_normal_captures():
    """Deletes normal_traffic.csv — use after combining into training dataset."""
    if NORMAL_CAPTURE_PATH.exists():
        NORMAL_CAPTURE_PATH.unlink()
