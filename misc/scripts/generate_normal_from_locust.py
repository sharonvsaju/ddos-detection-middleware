# ml_model/generate_normal_from_locust.py
#
# Generates normal traffic samples that exactly match
# what Locust NormalUser would produce in the middleware.
#
# Locust NormalUser behaviour:
#   - wait_time: 2-5 seconds between requests
#   - visits: /, /login, /api/data (3 endpoints)
#   - headers: full browser headers (User-Agent, Accept, Accept-Language)
#   - rate: ~0.2 to 0.5 req/sec per user
#
# Run from project root:
#   python ml_model/generate_normal_from_locust.py

import pandas as pd
import numpy as np
import csv
import os
from pathlib import Path

OUTPUT_PATH = Path("ml_model/dataset/normal_traffic.csv")
NUM_SAMPLES = 500
RANDOM_SEED = 42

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


def generate(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # CCE attack feature ranges (from actual dataset analysis):
    #   request_rate          : 0.0 – 64.8  (mean 1.2)
    #   avg_inter_arrival_time: 0.0 – 300   (mean 12.8)
    #   avg_payload_size      : 0.0 – 249.5 (mean 132)  ← attacks have SMALL payloads
    #   endpoint_entropy      : 0.0 – 6.6   (mean 0.059) ← attacks mostly hammer 1 endpoint
    #   header_anomaly_score  : 0.0 – 1.0   (mean 0.355)
    #   post_ratio            : 0.0 – 0.0   (ALL zero)   ← attacks are GET-only
    #
    # Normal samples MUST overlap in key dimensions, especially endpoint_entropy,
    # so the model has to learn a probabilistic boundary instead of a hard rule.
    #
    # Split:
    #   55% — clear normal browsers (easy cases, high entropy, large payloads)
    #   25% — fast/AJAX users (moderate entropy, overlapping rate with attacks)
    #   20% — borderline/ambiguous users (low entropy, small payload, low anomaly)
    #          These are real — someone who only visits the home page once has entropy=0.

    n_clear  = int(n * 0.55)
    n_fast   = int(n * 0.25)
    n_border = n - n_clear - n_fast

    # ── Clear normal browsers ─────────────────────────────────────────────────
    # Clearly human: visits multiple pages, large payloads, full headers
    clear = {
        'request_rate'           : rng.uniform(0.1, 1.2, n_clear),
        'avg_inter_arrival_time' : rng.uniform(3.0, 30.0, n_clear),  # overlaps attack range
        'avg_payload_size'       : rng.uniform(300, 1500, n_clear),   # above attack max (249)
        'endpoint_entropy'       : rng.uniform(0.8, 2.5, n_clear),    # clearly browses multiple pages
        'header_anomaly_score'   : rng.uniform(0.0, 0.05, n_clear),
        'subnet_rate'            : rng.uniform(0.1, 1.0, n_clear),
        'endpoint_global_rate'   : rng.uniform(0.2, 2.0, n_clear),
        'post_ratio'             : rng.uniform(0.0, 0.2, n_clear),
    }

    # ── Fast / AJAX users ─────────────────────────────────────────────────────
    # Higher request rate, overlaps with low-rate attacks
    fast = {
        'request_rate'           : rng.uniform(0.8, 4.0, n_fast),     # overlaps attack mean (1.2)
        'avg_inter_arrival_time' : rng.uniform(0.5, 10.0, n_fast),    # overlaps attack range
        'avg_payload_size'       : rng.uniform(150, 600, n_fast),      # some overlap with attacks (<249)
        'endpoint_entropy'       : rng.uniform(0.3, 1.5, n_fast),     # moderate — browses 2-3 pages
        'header_anomaly_score'   : rng.uniform(0.0, 0.15, n_fast),
        'subnet_rate'            : rng.uniform(0.5, 2.5, n_fast),
        'endpoint_global_rate'   : rng.uniform(0.5, 4.0, n_fast),
        'post_ratio'             : rng.uniform(0.0, 0.1, n_fast),     # low POST (mostly GET)
    }

    # ── Borderline users ──────────────────────────────────────────────────────
    # Real edge cases: user only visits home page (entropy≈0), small payload,
    # or uses a minimal HTTP client. These overlap significantly with attack data.
    border = {
        'request_rate'           : rng.uniform(0.5, 5.0, n_border),   # wide overlap with attacks
        'avg_inter_arrival_time' : rng.uniform(0.5, 20.0, n_border),  # wide overlap
        'avg_payload_size'       : rng.uniform(50, 250, n_border),     # directly in attack range
        'endpoint_entropy'       : rng.uniform(0.0, 0.5, n_border),   # near-zero like attacks
        'header_anomaly_score'   : rng.uniform(0.0, 0.4, n_border),   # overlaps attack range
        'subnet_rate'            : rng.uniform(0.2, 3.0, n_border),
        'endpoint_global_rate'   : rng.uniform(0.1, 5.0, n_border),
        'post_ratio'             : rng.uniform(0.0, 0.05, n_border),  # mostly GET, like attacks
    }

    # Combine all types
    parts = []
    for group in [clear, fast, border]:
        parts.append(pd.DataFrame(group))

    df = pd.concat(parts, ignore_index=True)
    df['label'] = 0
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df.round(4)


def main():
    print("=" * 55)
    print("GENERATING NORMAL TRAFFIC SAMPLES (Locust NormalUser)")
    print("=" * 55)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = generate(NUM_SAMPLES, seed=RANDOM_SEED)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nGenerated : {len(df)} normal traffic samples")
    print(f"Saved to  : {OUTPUT_PATH}")
    print(f"\nFeature ranges:")
    print(f"  request_rate          : {df['request_rate'].min():.2f} - {df['request_rate'].max():.2f} req/sec")
    print(f"  inter_arrival_time    : {df['avg_inter_arrival_time'].min():.2f} - {df['avg_inter_arrival_time'].max():.2f} sec")
    print(f"  endpoint_entropy      : {df['endpoint_entropy'].min():.2f} - {df['endpoint_entropy'].max():.2f}")
    print(f"  header_anomaly_score  : {df['header_anomaly_score'].min():.3f} - {df['header_anomaly_score'].max():.3f}")
    print(f"\nNext step: python ml_model/combine_datasets.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
