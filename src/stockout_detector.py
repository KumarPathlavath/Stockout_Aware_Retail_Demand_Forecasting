"""
Stockout Detection and Diurnal Operating Profile Extraction Module.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict
from src import config

def compute_diurnal_profile(train_df: pd.DataFrame) -> np.ndarray:
    """
    Computes the empirical hourly sales distribution across fully in-stock operating hours (6am-10pm).
    
    Returns:
        np.ndarray of shape (16,) representing the normalized sales proportion for each operating hour.
    """
    in_stock_days = train_df[train_df[config.STOCKOUT_HOUR_COL] == 0]
    
    if len(in_stock_days) == 0:
        # Fallback to uniform distribution if no fully in-stock days found
        return np.ones(config.TOTAL_OPERATING_HOURS) / config.TOTAL_OPERATING_HOURS

    # Extract operating hours 6:22 (16 hours total)
    hourly_sales_matrix = np.array(in_stock_days['hours_sale'].tolist())[:, config.OPERATING_HOUR_START:config.OPERATING_HOUR_END]
    
    hourly_sums = np.sum(hourly_sales_matrix, axis=0)
    total_sales = np.sum(hourly_sums)
    
    if total_sales > 0:
        diurnal_profile = hourly_sums / total_sales
    else:
        diurnal_profile = np.ones(config.TOTAL_OPERATING_HOURS) / config.TOTAL_OPERATING_HOURS
        
    return diurnal_profile

def enrich_stockout_metadata(df: pd.DataFrame, diurnal_profile: np.ndarray) -> pd.DataFrame:
    """
    Enriches dataset with stockout severity flags and active diurnal capacity fractions.
    
    Args:
        df: Input DataFrame with 'hours_sale' and 'hours_stock_status'.
        diurnal_profile: 16-element normalized hourly sales weights.
        
    Returns:
        Enriched DataFrame with stockout analytics columns.
    """
    df = df.copy()
    
    # Extract 16 operating hours (6:00 to 22:00)
    hours_stock = np.array(df['hours_stock_status'].tolist())[:, config.OPERATING_HOUR_START:config.OPERATING_HOUR_END]
    
    # 0 = In Stock, 1 = Stockout
    in_stock_mask = (hours_stock == 0).astype(float)
    
    # Active capacity: weighted sum of profile during in-stock hours
    # If in-stock all 16 hours, active_capacity = 1.0
    active_capacity = np.sum(in_stock_mask * diurnal_profile[None, :], axis=1)
    
    df['active_capacity_ratio'] = np.clip(active_capacity, 0.0, 1.0)
    df['is_stockout_day'] = (df[config.STOCKOUT_HOUR_COL] > 0).astype(int)
    
    # Severity categorization
    conditions = [
        df[config.STOCKOUT_HOUR_COL] == 0,
        (df[config.STOCKOUT_HOUR_COL] >= 1) & (df[config.STOCKOUT_HOUR_COL] <= 3),
        (df[config.STOCKOUT_HOUR_COL] >= 4) & (df[config.STOCKOUT_HOUR_COL] <= 7),
        df[config.STOCKOUT_HOUR_COL] >= 8
    ]
    choices = ['In-Stock (0h)', 'Mild (1-3h)', 'Moderate (4-7h)', 'Severe (8h+)']
    df['stockout_severity'] = np.select(conditions, choices, default='In-Stock (0h)')
    
    return df

def get_stockout_summary_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """
    Computes key stockout diagnostic statistics for reporting and dashboard.
    """
    total_records = len(df)
    stockout_records = int((df[config.STOCKOUT_HOUR_COL] > 0).sum())
    severe_stockouts = int((df[config.STOCKOUT_HOUR_COL] >= 8).sum())
    avg_stockout_hours = float(df[config.STOCKOUT_HOUR_COL].mean())
    stockout_incidence_rate = stockout_records / total_records if total_records > 0 else 0.0

    return {
        "total_store_product_days": total_records,
        "stockout_days_count": stockout_records,
        "stockout_incidence_pct": round(stockout_incidence_rate * 100, 2),
        "severe_stockouts_count": severe_stockouts,
        "severe_stockouts_pct": round(severe_stockouts / total_records * 100, 2) if total_records > 0 else 0.0,
        "avg_daily_stockout_hours": round(avg_stockout_hours, 2),
    }

if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    train_df, eval_df = load_raw_dataset(n_series=50)
    profile = compute_diurnal_profile(train_df)
    print("Diurnal profile (6am to 10pm):", np.round(profile, 4))
    enriched = enrich_stockout_metadata(train_df, profile)
    print("Stockout summary:", get_stockout_summary_metrics(enriched))
