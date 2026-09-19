"""
Business Impact and Retail ROI Simulation Module.
Translates technical forecast improvements into financial metrics (Revenue Lift, Lost Sales, Spoilage).
"""
import numpy as np
import pandas as pd
from typing import Dict, Any
from src import config

def calculate_financial_impact(
    eval_df: pd.DataFrame,
    pred_censored: np.ndarray,
    pred_stockout_aware: np.ndarray,
    unit_price: float = config.DEFAULT_UNIT_PRICE,
    gross_margin: float = config.DEFAULT_GROSS_MARGIN,
    holding_cost_rate: float = config.DEFAULT_HOLDING_COST_RATE,
    target_col: str = config.TARGET_OBSERVED
) -> Dict[str, Any]:
    """
    Computes comparative financial ROI between Censored and Stockout-Aware forecasting models.
    
    Evaluates on ground truth in-stock days to quantify the commercial cost of under-forecasting vs over-forecasting.
    """
    in_stock_mask = eval_df[config.STOCKOUT_HOUR_COL] == 0
    sub_df = eval_df[in_stock_mask]
    
    y_true = sub_df[target_col].values
    y_cens = pred_censored[in_stock_mask]
    y_aware = pred_stockout_aware[in_stock_mask]

    # Under-forecasting causes stockouts and lost revenue
    under_cens = np.maximum(0.0, y_true - y_cens)
    under_aware = np.maximum(0.0, y_true - y_aware)
    
    # Over-forecasting causes excess holding / fresh spoilage
    over_cens = np.maximum(0.0, y_cens - y_true)
    over_aware = np.maximum(0.0, y_aware - y_true)

    # Unit financial parameters
    unit_margin = unit_price * gross_margin
    unit_cost = unit_price * (1.0 - gross_margin)
    unit_holding_cost = unit_cost * holding_cost_rate

    # Lost margin calculations
    lost_margin_censored = np.sum(under_cens) * unit_margin
    lost_margin_aware = np.sum(under_aware) * unit_margin
    margin_recovered = max(0.0, lost_margin_censored - lost_margin_aware)

    # Spoilage / holding cost calculations
    holding_cost_censored = np.sum(over_cens) * unit_holding_cost
    holding_cost_aware = np.sum(over_aware) * unit_holding_cost
    holding_cost_delta = holding_cost_aware - holding_cost_censored

    # Net Economic Value Created
    net_economic_benefit = margin_recovered - holding_cost_delta
    
    # Under-forecast reduction (Lost Sales units saved)
    under_units_reduced = np.sum(under_cens) - np.sum(under_aware)
    pct_under_forecast_reduction = (under_units_reduced / np.sum(under_cens) * 100) if np.sum(under_cens) > 0 else 0.0

    return {
        "evaluation_cohort_items": len(y_true),
        "total_actual_demand_units": round(float(np.sum(y_true)), 2),
        "censored_under_forecast_units": round(float(np.sum(under_cens)), 2),
        "stockout_aware_under_forecast_units": round(float(np.sum(under_aware)), 2),
        "lost_sales_units_prevented": round(float(under_units_reduced), 2),
        "under_forecast_reduction_pct": round(float(pct_under_forecast_reduction), 2),
        "lost_margin_censored_dollars": round(float(lost_margin_censored), 2),
        "lost_margin_aware_dollars": round(float(lost_margin_aware), 2),
        "gross_margin_recovered_dollars": round(float(margin_recovered), 2),
        "holding_spoilage_cost_delta_dollars": round(float(holding_cost_delta), 2),
        "net_annualized_roi_value": round(float(net_economic_benefit), 2),
        "assumptions": {
            "unit_price": unit_price,
            "gross_margin_pct": round(gross_margin * 100, 1),
            "holding_cost_rate_pct": round(holding_cost_rate * 100, 1)
        }
    }

if __name__ == "__main__":
    dummy_df = pd.DataFrame({"stock_hour6_22_cnt": [0, 0, 0, 0], "sale_amount": [10.0, 20.0, 15.0, 30.0]})
    p_c = np.array([7.0, 16.0, 11.0, 24.0])
    p_a = np.array([9.5, 19.5, 14.8, 29.0])
    impact = calculate_financial_impact(dummy_df, p_c, p_a)
    print("Sample Financial Impact:", impact)
