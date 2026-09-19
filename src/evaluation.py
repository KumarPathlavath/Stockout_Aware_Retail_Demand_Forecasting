"""
Model Evaluation and Supply Chain Performance Metrics Module.
Calculates WAPE, WPE (Forecast Bias), MAE, and RMSE across customer demand cohorts.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src import config

def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes standard retail supply chain forecast metrics.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    sum_true = np.sum(y_true)
    sum_abs_err = np.sum(np.abs(y_true - y_pred))
    sum_signed_err = np.sum(y_pred - y_true)

    wape = float(sum_abs_err / sum_true) if sum_true > 0 else 0.0
    wpe_bias = float(sum_signed_err / sum_true) if sum_true > 0 else 0.0
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    return {
        "WAPE": round(wape, 4),
        "Bias (WPE)": round(wpe_bias, 4),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "Total Actual Units": round(float(sum_true), 2),
        "Total Predicted Units": round(float(np.sum(y_pred)), 2)
    }

def evaluate_models_comprehensive(
    eval_df: pd.DataFrame, 
    predictions_map: Dict[str, np.ndarray],
    target_col: str = config.TARGET_OBSERVED
) -> pd.DataFrame:
    """
    Performs stratified evaluation on in-stock ground truth days and product velocity cohorts.
    
    Cohorts:
      1. In-Stock Test Days (Ground Truth Unconstrained Demand)
      2. High-Velocity Items (PSD >= 1.0)
      3. Low-Velocity Items (PSD < 1.0)
      4. Overall All Eval Days
    """
    eval_df = eval_df.copy()
    
    # Calculate historical in-stock mean daily sales (PSD = Product Store Demand)
    psd_series = eval_df.groupby(['store_id', 'product_id'])[target_col].transform('mean')
    eval_df['psd'] = psd_series

    # Add predictions to DataFrame
    for model_name, preds in predictions_map.items():
        eval_df[f"pred_{model_name}"] = preds

    cohorts = {
        "In-Stock True Demand (stockout=0)": eval_df[config.STOCKOUT_HOUR_COL] == 0,
        "High Velocity (PSD >= 1.0, stockout=0)": (eval_df[config.STOCKOUT_HOUR_COL] == 0) & (eval_df['psd'] >= 1.0),
        "Low Velocity (PSD < 1.0, stockout=0)": (eval_df[config.STOCKOUT_HOUR_COL] == 0) & (eval_df['psd'] < 1.0),
        "All Evaluation Records": pd.Series(True, index=eval_df.index)
    }

    results = []
    for cohort_name, mask in cohorts.items():
        sub_df = eval_df[mask]
        if len(sub_df) == 0:
            continue
            
        y_true = sub_df[target_col].values
        
        for model_name in predictions_map.keys():
            y_pred = sub_df[f"pred_{model_name}"].values
            metrics = compute_metrics_dict(y_true, y_pred)
            metrics["Cohort"] = cohort_name
            metrics["Model"] = model_name
            metrics["Sample Count"] = len(sub_df)
            results.append(metrics)

    res_df = pd.DataFrame(results)
    # Reorder columns
    cols = ["Cohort", "Model", "WAPE", "Bias (WPE)", "MAE", "RMSE", "Sample Count"]
    return res_df[cols]

if __name__ == "__main__":
    y_true = np.array([10.0, 15.0, 8.0, 0.0, 20.0])
    y_pred_naive = np.array([8.0, 12.0, 6.0, 0.0, 15.0])
    y_pred_aware = np.array([10.5, 14.8, 8.2, 0.2, 19.5])
    
    print("Naive model metrics:", compute_metrics_dict(y_true, y_pred_naive))
    print("Stockout-aware model metrics:", compute_metrics_dict(y_true, y_pred_aware))
