# ml_model/add_normal_samples.py
#
# Adds realistic normal browsing samples to training_data.csv.
# This fixes the CCE dataset limitation (only 2 normal IPs).
#
# Normal traffic is modelled on real HTTP browsing behaviour:
#   - request_rate          : 0.1 – 1.5 req/sec (human pace)
#   - avg_inter_arrival_time: 1.5 – 8.0 sec (time between clicks)
#   - avg_payload_size      : 300 – 2000 bytes (normal page requests)
#   - endpoint_entropy      : 1.2 – 2.5 (users visit multiple pages)
#   - header_anomaly_score  : 0.0 (real browsers always send all headers)
#   - subnet_rate           : 0.1 – 1.0 (low combined subnet activity)
#   - endpoint_global_rate  : 0.5 – 3.0 (normal server load)
#   - post_ratio            : 0.0 – 0.2 (mostly GET requests)
#
# Run from project root:
#   python ml_model/add_normal_samples.py

import pandas as pd
import numpy as np
import os

DATASET_PATH = "ml_model/dataset/training_data.csv"
NUM_SAMPLES  = 500    # 500 normal samples — enough for meaningful TN/FPR
RANDOM_SEED  = 42

def generate_normal_samples(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Each feature sampled from a realistic distribution for normal browsing
    data = {
        # Human browsing: 0.1 to 1.5 req/sec (average ~0.5)
        'request_rate': rng.uniform(0.1, 1.5, n),

        # Time between clicks: 1.5 to 8 seconds
        'avg_inter_arrival_time': rng.uniform(1.5, 8.0, n),

        # Normal page size: 300 to 2000 bytes
        'avg_payload_size': rng.uniform(300, 2000, n),

        # Users visit multiple pages — entropy is naturally high
        'endpoint_entropy': rng.uniform(1.2, 2.5, n),

        # Real browsers ALWAYS send all headers — anomaly = 0
        # Small noise added (up to 0.05) to simulate slight variation
        'header_anomaly_score': rng.uniform(0.0, 0.05, n),

        # Low subnet activity — normal users are not part of a botnet
        'subnet_rate': rng.uniform(0.1, 1.0, n),

        # Normal server load — not being flooded
        'endpoint_global_rate': rng.uniform(0.5, 3.0, n),

        # Normal browsing is mostly GET requests
        'post_ratio': rng.uniform(0.0, 0.2, n),

        # Label 0 = normal
        'label': np.zeros(n, dtype=int),
    }

    return pd.DataFrame(data).round(4)


def main():
    print("=" * 55)
    print("ADDING NORMAL TRAFFIC SAMPLES TO DATASET")
    print("=" * 55)

    # Load existing dataset
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        print("Run ml_model/preprocess_cce.py first.")
        return

    df_existing = pd.read_csv(DATASET_PATH)
    existing_normal = (df_existing['label'] == 0).sum()
    existing_attack = (df_existing['label'] == 1).sum()

    print(f"\nCurrent dataset:")
    print(f"  Normal samples : {existing_normal}")
    print(f"  Attack samples : {existing_attack}")
    print(f"  Total          : {len(df_existing)}")

    # Generate new normal samples
    print(f"\nGenerating {NUM_SAMPLES} realistic normal browsing samples...")
    df_normal = generate_normal_samples(NUM_SAMPLES, seed=RANDOM_SEED)

    # Append to existing dataset
    df_updated = pd.concat([df_existing, df_normal], ignore_index=True)

    # Shuffle so normal samples are distributed throughout
    df_updated = df_updated.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Save
    df_updated.to_csv(DATASET_PATH, index=False)

    new_normal = (df_updated['label'] == 0).sum()
    new_attack = (df_updated['label'] == 1).sum()

    print(f"\nUpdated dataset:")
    print(f"  Normal samples : {new_normal}  (was {existing_normal})")
    print(f"  Attack samples : {new_attack}")
    print(f"  Total          : {len(df_updated)}")
    print(f"\nNormal samples added: {NUM_SAMPLES}")
    print(f"\nNext step: python ml_model/preprocess.py")
    print(f"Then     : python ml_model/train.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
