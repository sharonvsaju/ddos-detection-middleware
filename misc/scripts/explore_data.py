# ml_model/explore_data.py
# Before training anything, we need to UNDERSTAND our data.
# This script loads all CSV files and tells us:
# - How many rows and columns
# - What the column names are
# - How many attack vs normal records
# - Any data quality issues

import pandas as pd
import os
import glob

# -------------------------------------------------------
# CHANGE THIS to your actual dataset folder path
# -------------------------------------------------------
DATASET_PATH = r"C:\Users\sharo\OneDrive\Desktop\CICIDS2017"

def explore_dataset():
    print("="*60)
    print("CIC-IDS 2017 DATASET EXPLORATION")
    print("="*60)
    
    # Find all CSV files in the folder
    csv_files = glob.glob(os.path.join(DATASET_PATH, "*.csv"))
    
    if not csv_files:
        print("ERROR: No CSV files found. Check your DATASET_PATH.")
        return
    
    print(f"\nFound {len(csv_files)} CSV files:")
    for f in csv_files:
        print(f"  - {os.path.basename(f)}")
    
    # Load all files together
    print("\n Loading all files... (this may take 1-2 minutes)")
    
    dfs = []
    for file in csv_files:
        print(f"  Reading: {os.path.basename(file)}")
        try:
            df = pd.read_csv(file, encoding='utf-8', low_memory=False)
            dfs.append(df)
            print(f"    → {len(df)} rows, {len(df.columns)} columns")
        except Exception as e:
            print(f"    → ERROR: {e}")
    
    # Combine all into one dataframe
    full_df = pd.concat(dfs, ignore_index=True)
    
    print(f"\n{'='*60}")
    print(f"COMBINED DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"Total rows    : {len(full_df):,}")
    print(f"Total columns : {len(full_df.columns)}")
    
    # Show all column names
    print(f"\nColumn Names:")
    for i, col in enumerate(full_df.columns):
        print(f"  {i+1:3}. {col}")
    
    # Show label distribution
    # The label column tells us: is each row an attack or normal?
    print(f"\n{'='*60}")
    print("LABEL DISTRIBUTION (Attack Types)")
    print("="*60)
    
    # Find the label column (it's usually called 'Label' or ' Label')
    label_col = None
    for col in full_df.columns:
        if 'label' in col.strip().lower():
            label_col = col
            break
    
    if label_col:
        print(f"Label column found: '{label_col}'")
        print(f"\nValue counts:")
        counts = full_df[label_col].value_counts()
        for label, count in counts.items():
            pct = (count / len(full_df)) * 100
            print(f"  {label:<40} : {count:>8,} ({pct:.1f}%)")
    else:
        print("WARNING: Could not find label column!")
    
    # Check for data quality issues
    print(f"\n{'='*60}")
    print("DATA QUALITY CHECK")
    print("="*60)
    
    # Count missing values
    missing = full_df.isnull().sum().sum()
    print(f"Missing values (NaN) : {missing:,}")
    
    # Count infinite values
    import numpy as np
    numeric_cols = full_df.select_dtypes(include=[np.number]).columns
    inf_count = np.isinf(full_df[numeric_cols]).sum().sum()
    print(f"Infinite values      : {inf_count:,}")
    
    print(f"\n✅ Exploration complete!")
    print(f"Next step: Run ml_model/preprocess.py")
    
    return full_df

if __name__ == "__main__":
    explore_dataset()