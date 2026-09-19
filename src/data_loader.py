"""
Data ingestion and caching module for the FreshRetailNet-50K dataset.
"""
import os
import pandas as pd
import numpy as np
from datasets import load_dataset
from src import config

def load_raw_dataset(n_series: int = 500, use_cache: bool = True):
    """
    Loads train and eval splits from Hugging Face FreshRetailNet-50K or local cache.
    
    Args:
        n_series: Number of store-product time series to load (each series has 90 days train + 7 days eval).
        use_cache: If True and cache file exists, loads directly from local parquet.
        
    Returns:
        train_df, eval_df: Pandas DataFrames containing the loaded splits.
    """
    train_cache = config.DATA_DIR / f"train_{n_series}.parquet"
    eval_cache = config.DATA_DIR / f"eval_{n_series}.parquet"

    if use_cache and train_cache.exists() and eval_cache.exists():
        print(f"[DataLoader] Loading cached datasets from {config.DATA_DIR} ({n_series} series)...")
        train_df = pd.read_parquet(train_cache)
        eval_df = pd.read_parquet(eval_cache)
        return train_df, eval_df

    print(f"[DataLoader] Fetching FreshRetailNet-50K from Hugging Face ({n_series} series)...")
    ds = load_dataset(config.HF_DATASET_NAME)
    
    train_rows = n_series * 90
    eval_rows = n_series * 7

    train_df = ds['train'].select(range(train_rows)).to_pandas()
    eval_df = ds['eval'].select(range(eval_rows)).to_pandas()

    # Ensure datetime format and chronological sorting
    for df in [train_df, eval_df]:
        df['dt'] = pd.to_datetime(df['dt'])
        df.sort_values(by=['store_id', 'product_id', 'dt'], inplace=True)
        df.reset_index(drop=True, inplace=True)

    # Save to local cache for instant reloading
    print(f"[DataLoader] Caching processed datasets to {config.DATA_DIR}...")
    train_df.to_parquet(train_cache, index=False)
    eval_df.to_parquet(eval_cache, index=False)

    print(f"[DataLoader] Successfully loaded {n_series} series (Train: {len(train_df):,} rows, Eval: {len(eval_df):,} rows).")
    return train_df, eval_df

if __name__ == "__main__":
    train_df, eval_df = load_raw_dataset(n_series=100)
    print("Train columns:", train_df.columns.tolist())
    print("Train shape:", train_df.shape)
    print("Eval shape:", eval_df.shape)
