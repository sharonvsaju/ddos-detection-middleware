# ml_model/preprocess_cce.py
#
# Converts the CCE HTTP-GET Log Dataset (MDPI 2023) into the 8-feature format
# used by this project's DDoS detector.
#
# Dataset:
#   "Enhancing Cloud Computing Analysis: A CCE-Based HTTP-GET Log Dataset"
#   Karamath Ateeq, MDPI 2023.
#   File: sample_data_finalV8 Yes-No2 - Full V3 - BF.csv  (260,231 rows)
#   - 802   normal requests  (2 real human users, real browsers)
#   - ~199,198 attack requests (Goldeneye DDoS tool, 7 machines)
#
# Design (per-request rows):
#   Each row in the output = one HTTP request.
#   Features are computed using a sliding window of the last WINDOW_SIZE
#   requests from the same IP — matching the CCE paper's methodology
#   of keeping all rows (802 normal + ~199K attack).
#   This allows SMOTE to work on a diverse set of real samples.
#
# Run from project root:
#   python ml_model/preprocess_cce.py
#   python ml_model/preprocess.py
#   python ml_model/train.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
import pandas as pd
import numpy as np

random_seed = 42
np.random.seed(random_seed)

WINDOW_SIZE = 10   # sliding window: look at last N requests per IP

# ─── Path to CCE CSV ──────────────────────────────────────────────────────────
CCE_CSV_PATH = os.path.join("ml_model", "dataset", "cce_dataset.csv")

_FALLBACK_PATHS = [
    os.path.join(os.path.expanduser("~"), "Downloads",
                 "drive-download-20260515T045043Z-3-001", "V2",
                 "sample_data_finalV8 Yes-No2 - Full V3 - BF.csv"),
]

OUTPUT_CSV = os.path.join("ml_model", "dataset", "training_data.csv")

FEATURE_COLS = [
    'request_rate',
    'avg_inter_arrival_time',
    'avg_payload_size',
    'endpoint_entropy',
    'header_anomaly_score',
    'subnet_rate',
    'endpoint_global_rate',
    'post_ratio',
    'label',
]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def hhmmss_to_seconds(t_str):
    t = str(int(float(t_str))).zfill(6)
    return int(t[0:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6])


def shannon_entropy(values):
    """Shannon entropy of a list of values."""
    if len(values) <= 1:
        return 0.0
    counts = pd.Series(values).round(2).value_counts()
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs + 1e-12)).sum())


def find_csv():
    if os.path.exists(CCE_CSV_PATH):
        return CCE_CSV_PATH
    for p in _FALLBACK_PATHS:
        if os.path.exists(p):
            print(f"  Auto-detected: {p}")
            return p
    return None


def compute_per_request_features(ip_df, global_subnet_rate, global_ep_rate):
    """
    For each request row, compute features using a sliding window
    of the last WINDOW_SIZE requests from the same IP.
    Returns a list of feature dicts, one per request.
    """
    rows = ip_df.sort_values('abs_time').reset_index(drop=True)
    results = []

    for i in range(len(rows)):
        # Window: last WINDOW_SIZE requests up to and including current
        start = max(0, i - WINDOW_SIZE + 1)
        window = rows.iloc[start:i + 1]

        times     = window['abs_time'].values
        duration  = max(times[-1] - times[0], 1.0)
        n         = len(window)

        # request_rate: requests per second in window
        req_rate = n / duration

        # avg_inter_arrival_time: mean gap between consecutive requests
        if n > 1:
            diffs = np.diff(times)
            iat = float(np.mean(diffs))
        else:
            iat = float(duration)

        # avg_payload_size: URL length proxy for THIS request
        payload = float(rows.iloc[i]['Request']) * 200 + 50

        # endpoint_entropy: URL diversity in window
        entropy = shannon_entropy(window['Request'].tolist())

        # header_anomaly_score: fraction of requests with missing UA/Referrer
        ua_anom  = float((window['User_Agent'] < 0.35).mean())
        ref_anom = float((window['Referrer'] < 0.05).mean())
        hanom    = 0.70 * ua_anom + 0.30 * ref_anom

        # post_ratio: fraction of non-GET requests in window
        post = float((window['Method_type'] != 1).mean())

        # subnet_rate and endpoint_global_rate from global maps
        subnet_bucket = rows.iloc[i]['subnet_bucket']
        ep_bucket     = rows.iloc[i]['ep_bucket']
        sr = global_subnet_rate.get(subnet_bucket, 0.0)
        er = global_ep_rate.get(ep_bucket, 0.0)

        results.append({
            'request_rate'           : round(min(req_rate, 50.0), 4),
            'avg_inter_arrival_time' : round(min(iat, 300.0), 4),
            'avg_payload_size'       : round(min(payload, 3000.0), 4),
            'endpoint_entropy'       : round(min(entropy, 20.0), 4),
            'header_anomaly_score'   : round(min(hanom, 1.0), 4),
            'subnet_rate'            : round(min(sr, 100.0), 4),
            'endpoint_global_rate'   : round(min(er, 200.0), 4),
            'post_ratio'             : round(min(post, 1.0), 4),
            'label'                  : int(rows.iloc[i]['label']),
        })

    return results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("CCE DATASET → PROJECT FEATURE CONVERTER (per-request rows)")
    print("Methodology: one row per HTTP request — matches CCE paper")
    print("=" * 65)

    csv_path = find_csv()
    if csv_path is None:
        print(f"\nERROR: CCE dataset CSV not found.")
        print(f"  Place file at: {CCE_CSV_PATH}")
        print(f"  Expected: sample_data_finalV8 Yes-No2 - Full V3 - BF.csv")
        sys.exit(1)

    print(f"\nLoading: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Rows loaded : {len(df):,}")

    for col in ['Client_IP', 'Time', 'Request', 'Size_of_Response',
                'User_Agent', 'Referrer', 'Method_type']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['label'] = df['Class'].str.strip().str.lower().map({'yes': 1, 'no': 0})
    df = df.dropna(subset=['label', 'Client_IP', 'Time'])

    print(f"\nLabel distribution (raw rows):")
    print(f"  Normal  (label=0): {(df['label']==0).sum():,}  — 2 real human users")
    print(f"  Attack  (label=1): {(df['label']==1).sum():,}  — Goldeneye DDoS tool")

    # Convert timestamp
    if 'Date' in df.columns:
        df['Date'] = pd.to_numeric(df['Date'], errors='coerce').fillna(1)
        df['abs_time'] = (df['Time'].apply(hhmmss_to_seconds)
                         + (df['Date'] - df['Date'].min()) * 86400)
    else:
        df['abs_time'] = df['Time'].apply(hhmmss_to_seconds)

    df = df.sort_values(['Client_IP', 'abs_time']).reset_index(drop=True)

    # ── Global subnet rate and endpoint rate maps ─────────────────────────────
    print("\nComputing global rate maps...")
    df['subnet_bucket'] = (df['Client_IP'] / 0.05).round() * 0.05
    df['ep_bucket']     = (df['Request'] / 0.01).round() * 0.01

    sg = df.groupby('subnet_bucket')
    global_subnet_rate = (sg.size() / sg['abs_time'].agg(
        lambda x: max(x.max() - x.min(), 1)
    )).to_dict()

    eg = df.groupby('ep_bucket')
    global_ep_rate = (eg.size() / eg['abs_time'].agg(
        lambda x: max(x.max() - x.min(), 1)
    )).to_dict()

    # ── Per-request features using sliding window ─────────────────────────────
    print(f"\nComputing per-request features (window={WINDOW_SIZE})...")
    print("  This may take a few minutes for ~200K rows...")

    all_rows = []
    ip_groups = df.groupby('Client_IP')
    total_ips = len(ip_groups)

    for idx, (ip, ip_df) in enumerate(ip_groups):
        if idx % 1000 == 0:
            print(f"  Processing IP {idx:,}/{total_ips:,}...", end='\r')
        rows = compute_per_request_features(ip_df, global_subnet_rate, global_ep_rate)
        all_rows.extend(rows)

    print(f"\n  Done. Total rows computed: {len(all_rows):,}")

    # ── Build output dataframe ────────────────────────────────────────────────
    out_df = pd.DataFrame(all_rows, columns=FEATURE_COLS)
    out_df = out_df.dropna()

    # Shuffle
    out_df = out_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    n_normal = (out_df['label'] == 0).sum()
    n_attack = (out_df['label'] == 1).sum()

    print(f"\nFinal dataset (one row per HTTP request):")
    print(f"  Normal  (label=0): {n_normal:,}  — real human user requests")
    print(f"  Attack  (label=1): {n_attack:,}  — Goldeneye DDoS requests")
    print(f"  Total             : {len(out_df):,}")
    print(f"  Imbalance ratio   : 1 : {n_attack//max(n_normal,1)}")
    print(f"\n  NOTE: SMOTE will balance this during training.")
    print(f"  Test set will have ~{n_normal//5} normal rows → meaningful TN/FP metrics.")

    print("\nFeature ranges (normal vs attack):")
    feat_cols = FEATURE_COLS[:-1]
    for col in feat_cols:
        n_mean = out_df.loc[out_df['label'] == 0, col].mean()
        a_mean = out_df.loc[out_df['label'] == 1, col].mean()
        print(f"  {col:30s}  normal={n_mean:7.3f}  attack={a_mean:7.3f}")

    # ── Save ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    out_df[FEATURE_COLS].to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved: {OUTPUT_CSV}")
    print("\nNext steps:")
    print("  python ml_model/preprocess.py")
    print("  python ml_model/train.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
