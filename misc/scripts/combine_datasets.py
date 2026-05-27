# ml_model/combine_datasets.py
#
# Combines all available data sources into one balanced training dataset.
#
# Sources combined:
#   1. CCE HTTP-GET Log Dataset  (attack samples  — label=1)
#      ml_model/dataset/training_data.csv  (original CCE attacks)
#
#   2. Captured Normal Traffic   (normal samples  — label=0)
#      ml_model/dataset/normal_traffic.csv  (recorded from live middleware)
#
#   3. Synthetic Normal Samples  (normal samples  — label=0)  [optional]
#      Generated if captured normal samples are fewer than MIN_NORMAL_SAMPLES
#
# Output:
#   ml_model/dataset/training_data.csv  (overwritten with combined dataset)
#
# Run from project root:
#   python ml_model/combine_datasets.py

import pandas as pd
import numpy as np
import os
from pathlib import Path

CCE_PATH        = Path("ml_model/dataset/training_data.csv")
NORMAL_PATH     = Path("ml_model/dataset/normal_traffic.csv")
MIN_NORMAL      = 200    # minimum normal samples — top up with synthetic if fewer
RANDOM_SEED     = 42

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


def generate_synthetic_normal(n: int) -> pd.DataFrame:
    """Generates synthetic normal browsing samples to top up if needed."""
    rng = np.random.default_rng(RANDOM_SEED)
    return pd.DataFrame({
        'request_rate'           : rng.uniform(0.1, 1.5, n),
        'avg_inter_arrival_time' : rng.uniform(1.5, 8.0, n),
        'avg_payload_size'       : rng.uniform(300, 2000, n),
        'endpoint_entropy'       : rng.uniform(1.2, 2.5, n),
        'header_anomaly_score'   : rng.uniform(0.0, 0.02, n),
        'subnet_rate'            : rng.uniform(0.1, 1.0, n),
        'endpoint_global_rate'   : rng.uniform(0.5, 3.0, n),
        'post_ratio'             : rng.uniform(0.0, 0.15, n),
        'label'                  : np.zeros(n, dtype=int),
    }).round(4)


def main():
    print("=" * 60)
    print("COMBINING DATASETS")
    print("=" * 60)

    # ── Load CCE attack samples ───────────────────────────────────────────────
    if not CCE_PATH.exists():
        print(f"ERROR: CCE dataset not found at {CCE_PATH}")
        print("Run ml_model/preprocess_cce.py first.")
        return

    df_cce = pd.read_csv(CCE_PATH)

    # Keep only attack samples from CCE (drop any existing normal samples)
    df_attacks = df_cce[df_cce['label'] == 1][FEATURE_COLS + ['label']].copy()
    print(f"\nCCE attack samples    : {len(df_attacks):,}")

    # ── Load captured normal traffic ──────────────────────────────────────────
    df_normal_parts = []

    if NORMAL_PATH.exists():
        df_captured = pd.read_csv(NORMAL_PATH)
        df_captured = df_captured[FEATURE_COLS + ['label']].copy()
        df_normal_parts.append(df_captured)
        print(f"Captured normal samples: {len(df_captured):,}  (from live middleware)")
    else:
        print("Captured normal samples: 0  (normal_traffic.csv not found)")
        print("  Run middleware with CAPTURE_NORMAL_TRAFFIC=true and Locust NormalUser first")

    # ── Top up with synthetic normal if not enough ────────────────────────────
    captured_count = sum(len(d) for d in df_normal_parts)
    if captured_count < MIN_NORMAL:
        needed = MIN_NORMAL - captured_count
        print(f"Synthetic normal samples: {needed}  (topping up to {MIN_NORMAL} minimum)")
        df_synthetic = generate_synthetic_normal(needed)
        df_normal_parts.append(df_synthetic)
    else:
        print(f"Synthetic normal samples: 0  (enough captured samples)")

    # ── Combine everything ────────────────────────────────────────────────────
    df_all_normal  = pd.concat(df_normal_parts, ignore_index=True) if df_normal_parts else pd.DataFrame()
    df_combined    = pd.concat([df_attacks, df_all_normal], ignore_index=True)

    # Shuffle so normal and attack samples are mixed throughout
    df_combined = df_combined.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # ── Save combined dataset ─────────────────────────────────────────────────
    df_combined.to_csv(CCE_PATH, index=False)

    total_normal = (df_combined['label'] == 0).sum()
    total_attack = (df_combined['label'] == 1).sum()

    print(f"\n{'─'*60}")
    print(f"COMBINED DATASET")
    print(f"{'─'*60}")
    print(f"  Attack samples : {total_attack:,}")
    print(f"  Normal samples : {total_normal:,}")
    print(f"  Total          : {len(df_combined):,}")
    print(f"  Saved to       : {CCE_PATH}")
    print(f"\nNext steps:")
    print(f"  python ml_model/preprocess.py")
    print(f"  python ml_model/train.py")
    print(f"  python ml_model/evaluate_models.py --save")
    print("=" * 60)


if __name__ == "__main__":
    main()
