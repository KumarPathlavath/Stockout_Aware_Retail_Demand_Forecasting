"""
Feature Engineering Module for Retail Time-Series Demand Forecasting.
Creates multi-step lags, rolling statistics, calendar seasonality, and exogenous features.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List
from src import config

def build_time_series_features(
    train_df: pd.DataFrame, 
    eval_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Constructs robust time-series features across combined train and eval periods.
    
    Returns:
        train_features_df, eval_features_df, sale_feature_cols, demand_feature_cols
    """
    combined_df = pd.concat([train_df, eval_df], ignore_index=True)
    combined_df['dt'] = pd.to_datetime(combined_df['dt'])
    combined_df.sort_values(by=['store_id', 'product_id', 'dt'], inplace=True)
    combined_df.reset_index(drop=True, inplace=True)

    # 1. Calendar & Temporal Features
    combined_df['day_of_week'] = combined_df['dt'].dt.dayofweek
    combined_df['is_weekend'] = combined_df['day_of_week'].isin([5, 6]).astype(int)
    combined_df['day_of_month'] = combined_df['dt'].dt.day
    combined_df['month'] = combined_df['dt'].dt.month

    # 2. Lag & Rolling Window Features (Direct 7-day Multi-Step Horizon)
    # Using lag >= 7 guarantees that all lag features are strictly known at forecast origin for 7-day horizon.
    sale_feature_cols = []
    demand_feature_cols = []

    # Censored Sales Features
    for lag in config.LAG_DAYS:
        col_name = f"sale_lag_{lag}"
        combined_df[col_name] = combined_df.groupby(['store_id', 'product_id'])[config.TARGET_OBSERVED].shift(lag)
        sale_feature_cols.append(col_name)

    combined_df['sale_roll_mean_7'] = combined_df.groupby(['store_id', 'product_id'])['sale_lag_7'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    combined_df['sale_roll_mean_14'] = combined_df.groupby(['store_id', 'product_id'])['sale_lag_7'].transform(
        lambda x: x.rolling(14, min_periods=1).mean()
    )
    combined_df['sale_roll_std_7'] = combined_df.groupby(['store_id', 'product_id'])['sale_lag_7'].transform(
        lambda x: x.rolling(7, min_periods=1).std()
    ).fillna(0.0)
    sale_feature_cols.extend(['sale_roll_mean_7', 'sale_roll_mean_14', 'sale_roll_std_7'])

    # Recovered Demand Features (Stockout-Aware)
    for lag in config.LAG_DAYS:
        col_name = f"demand_lag_{lag}"
        combined_df[col_name] = combined_df.groupby(['store_id', 'product_id'])[config.TARGET_RECOVERED].shift(lag)
        demand_feature_cols.append(col_name)

    combined_df['demand_roll_mean_7'] = combined_df.groupby(['store_id', 'product_id'])['demand_lag_7'].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    combined_df['demand_roll_mean_14'] = combined_df.groupby(['store_id', 'product_id'])['demand_lag_7'].transform(
        lambda x: x.rolling(14, min_periods=1).mean()
    )
    combined_df['demand_roll_std_7'] = combined_df.groupby(['store_id', 'product_id'])['demand_lag_7'].transform(
        lambda x: x.rolling(7, min_periods=1).std()
    ).fillna(0.0)
    demand_feature_cols.extend(['demand_roll_mean_7', 'demand_roll_mean_14', 'demand_roll_std_7'])

    # 3. Add Common Exogenous & Contextual Features
    for feat in config.EXOGENOUS_FEATURES:
        if feat in combined_df.columns:
            if feat not in sale_feature_cols:
                sale_feature_cols.append(feat)
            if feat not in demand_feature_cols:
                demand_feature_cols.append(feat)

    # 4. Fill NA in early lag periods using product-level averages
    for c in sale_feature_cols + demand_feature_cols:
        if c in combined_df.columns:
            combined_df[c] = combined_df[c].fillna(0.0)

    # Split back to train and eval sets chronologically
    train_features = combined_df[combined_df['dt'] <= config.TRAIN_END_DATE].copy()
    eval_features = combined_df[combined_df['dt'] >= config.EVAL_START_DATE].copy()

    # Drop warm-up period (first 28 days where lags are not fully formed)
    min_date = train_features['dt'].min() + pd.Timedelta(days=28)
    train_features = train_features[train_features['dt'] >= min_date].reset_index(drop=True)
    eval_features = eval_features.reset_index(drop=True)

    return train_features, eval_features, sale_feature_cols, demand_feature_cols

if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    from src.stockout_detector import compute_diurnal_profile
    from src.latent_demand_recovery import recover_latent_demand
    
    train_df, eval_df = load_raw_dataset(n_series=50)
    profile = compute_diurnal_profile(train_df)
    train_rec = recover_latent_demand(train_df, profile)
    eval_rec = recover_latent_demand(eval_df, profile)
    
    tr_feat, ev_feat, s_cols, d_cols = build_time_series_features(train_rec, eval_rec)
    print(f"Train features shape: {tr_feat.shape}, Eval features shape: {ev_feat.shape}")
    print(f"Sale features ({len(s_cols)}): {s_cols[:5]}...")
    print(f"Demand features ({len(d_cols)}): {d_cols[:5]}...")
