"""
Latent Demand Recovery Module.
Reconstructs unconstrained customer demand from stockout-censored retail sales.
"""
import numpy as np
import pandas as pd
from typing import Tuple
from src import config
from src.stockout_detector import compute_diurnal_profile, enrich_stockout_metadata

def recover_latent_demand(
    df: pd.DataFrame, 
    diurnal_profile: np.ndarray,
    min_active_threshold: float = 0.15
) -> pd.DataFrame:
    """
    Recovers unconstrained latent demand using diurnal profile scaling and historical in-stock baselines.
    
    Mathematical Formulation:
    For day t:
      - If stock_hour6_22_cnt == 0 (fully in-stock):
          D_hat(t) = Y(t)
      - If active_capacity >= min_active_threshold (partial stockout):
          D_hat(t) = Y_instock(t) / active_capacity(t)
      - If active_capacity < min_active_threshold (severe/full-day stockout):
          D_hat(t) = max(Y(t), Baseline_in_stock(product, day_of_week, promo))
          
    Args:
        df: Input DataFrame with 'hours_sale', 'hours_stock_status', and 'sale_amount'.
        diurnal_profile: 16-element normalized hourly sales weights.
        min_active_threshold: Minimum active capacity ratio required for direct scaling.
        
    Returns:
        DataFrame with new columns: 'recovered_demand', 'lost_sales_units', 'is_latent_demand_recovered'.
    """
    df = enrich_stockout_metadata(df, diurnal_profile)
    
    # Extract 16 operating hours
    hours_sale = np.array(df['hours_sale'].tolist())[:, config.OPERATING_HOUR_START:config.OPERATING_HOUR_END]
    hours_stock = np.array(df['hours_stock_status'].tolist())[:, config.OPERATING_HOUR_START:config.OPERATING_HOUR_END]
    
    in_stock_mask = (hours_stock == 0).astype(float)
    instock_sales = np.sum(hours_sale * in_stock_mask, axis=1)
    
    # Pre-calculate product-level in-stock benchmark by day-of-week & holiday
    df['day_of_week'] = df['dt'].dt.dayofweek
    in_stock_sub = df[df[config.STOCKOUT_HOUR_COL] == 0]
    
    # Product baseline on fully in-stock days
    prod_dow_bench = in_stock_sub.groupby(['product_id', 'day_of_week'])['sale_amount'].mean().to_dict()
    prod_overall_bench = in_stock_sub.groupby('product_id')['sale_amount'].mean().to_dict()
    global_mean = df['sale_amount'].mean()

    def get_baseline(row):
        key = (row['product_id'], row['day_of_week'])
        if key in prod_dow_bench:
            return prod_dow_bench[key]
        return prod_overall_bench.get(row['product_id'], global_mean)

    baseline_demand = df.apply(get_baseline, axis=1).values
    
    active_capacity = df['active_capacity_ratio'].values
    observed_sales = df[config.TARGET_OBSERVED].values
    stockout_cnt = df[config.STOCKOUT_HOUR_COL].values
    
    # Profile-scaled demand estimate
    scaled_demand = np.where(
        active_capacity >= min_active_threshold,
        instock_sales / np.maximum(active_capacity, min_active_threshold),
        np.maximum(observed_sales, baseline_demand)
    )
    
    # On fully in-stock days, demand equals observed sales exactly
    recovered = np.where(
        stockout_cnt == 0,
        observed_sales,
        scaled_demand
    )
    
    # Latent demand must be at least the observed sales and non-negative
    recovered = np.maximum(recovered, observed_sales)
    recovered = np.clip(recovered, 0.0, None)
    
    df[config.TARGET_RECOVERED] = np.round(recovered, 2)
    df['lost_sales_units'] = np.round(np.maximum(0.0, df[config.TARGET_RECOVERED] - df[config.TARGET_OBSERVED]), 2)
    df['uncaptured_demand_pct'] = np.round(
        df['lost_sales_units'] / np.maximum(df[config.TARGET_RECOVERED], 0.01) * 100, 2
    )

    return df

def get_demand_recovery_summary(df: pd.DataFrame) -> dict:
    """
    Summarizes the delta between censored sales and recovered latent demand.
    """
    total_observed_sales = float(df[config.TARGET_OBSERVED].sum())
    total_recovered_demand = float(df[config.TARGET_RECOVERED].sum())
    total_lost_sales = float(df['lost_sales_units'].sum())
    lost_sales_pct = (total_lost_sales / total_recovered_demand * 100) if total_recovered_demand > 0 else 0.0

    return {
        "total_observed_sales_units": round(total_observed_sales, 2),
        "total_recovered_demand_units": round(total_recovered_demand, 2),
        "total_lost_sales_units": round(total_lost_sales, 2),
        "demand_undercount_pct": round(lost_sales_pct, 2),
        "mean_daily_observed_sales": round(float(df[config.TARGET_OBSERVED].mean()), 2),
        "mean_daily_recovered_demand": round(float(df[config.TARGET_RECOVERED].mean()), 2),
    }

if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    train_df, eval_df = load_raw_dataset(n_series=50)
    profile = compute_diurnal_profile(train_df)
    train_rec = recover_latent_demand(train_df, profile)
    summary = get_demand_recovery_summary(train_rec)
    print("Demand recovery summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
