"""
End-to-End Execution Pipeline for Stockout-Aware Retail Demand Forecasting.
Loads data, performs latent demand recovery, engineers features, trains models, evaluates metrics, and calculates business ROI.
"""
import sys
import os
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import time
import numpy as np
import pandas as pd
from src import config
from src.data_loader import load_raw_dataset
from src.stockout_detector import compute_diurnal_profile, enrich_stockout_metadata, get_stockout_summary_metrics
from src.latent_demand_recovery import recover_latent_demand, get_demand_recovery_summary
from src.feature_engineering import build_time_series_features
from src.models import HistGradientBoostingDemandModel, RidgeDemandModel, SeasonalNaiveBaseline
from src.evaluation import evaluate_models_comprehensive, compute_metrics_dict
from src.business_impact import calculate_financial_impact

def run_pipeline(n_series: int = 500, use_cache: bool = True):
    print("=" * 80)
    print("🚀 STARTING STOCKOUT-AWARE RETAIL DEMAND FORECASTING PIPELINE")
    print(f"   Series Count: {n_series} store-product time series")
    print(f"   Train Window: {config.TRAIN_START_DATE} to {config.TRAIN_END_DATE} (90 Days)")
    print(f"   Eval Horizon: {config.EVAL_START_DATE} to {config.EVAL_END_DATE} (7 Days)")
    print("=" * 80)

    start_time = time.time()

    # 1. Ingest Data
    print("\n[STEP 1/6] Ingesting & Partitioning FreshRetailNet-50K Data...")
    train_df, eval_df = load_raw_dataset(n_series=n_series, use_cache=use_cache)
    
    # 2. Stockout Detection & Diurnal Profiling
    print("\n[STEP 2/6] Detecting Stockouts & Profiling Diurnal Operating Velocity...")
    diurnal_profile = compute_diurnal_profile(train_df)
    stockout_stats = get_stockout_summary_metrics(train_df)
    print(f"   -> Diurnal peak operating hours: {np.argmax(diurnal_profile) + config.OPERATING_HOUR_START}:00 ({diurnal_profile.max()*100:.1f}% of daily volume)")
    print(f"   -> Stockout incidence rate: {stockout_stats['stockout_incidence_pct']}% of store-product days")
    print(f"   -> Severe stockouts (>=8h): {stockout_stats['severe_stockouts_pct']}% of records")

    # 3. Latent Demand Recovery (Uncensoring)
    print("\n[STEP 3/6] Recovering Latent Demand (Uncensoring Sales Truncation)...")
    train_recovered = recover_latent_demand(train_df, diurnal_profile)
    eval_recovered = recover_latent_demand(eval_df, diurnal_profile)
    recovery_summary = get_demand_recovery_summary(train_recovered)
    print(f"   -> Total Observed Sales:  {recovery_summary['total_observed_sales_units']:,} units")
    print(f"   -> Total Recovered Demand: {recovery_summary['total_recovered_demand_units']:,} units")
    print(f"   -> Latent Demand Undercount: {recovery_summary['demand_undercount_pct']}% lost to stockouts")
    # Release raw hourly arrays after recovery; the cached raw data remains intact.
    del train_df, eval_df
    for frame in (train_recovered, eval_recovered):
        frame.drop(columns=['hours_sale', 'hours_stock_status'], inplace=True)
    # 4. Feature Engineering
    print("\n[STEP 4/6] Engineering Time-Series Features (Lags, Rolling Stats, Exogenous)...")
    train_feat, eval_feat, sale_cols, demand_cols = build_time_series_features(train_recovered, eval_recovered)
    print(f"   -> Generated {len(sale_cols)} input features across {len(train_feat):,} training records.")
    del train_recovered, eval_recovered, frame
    # 5. Model Training
    print("\n[STEP 5/6] Training Demand Forecasting Models...")
    
    # Model 1: Baseline Seasonal Naive
    print("   -> Evaluating Seasonal Naive Benchmark (7-day lag)...")
    naive_model = SeasonalNaiveBaseline(lag_col="sale_lag_7")
    pred_naive = naive_model.predict(eval_feat)

    # Model 2: Censored Model (HistGBM trained on raw observed sales)
    print("   -> Fitting Model A: Censored Baseline (HistGBM on raw sales)...")
    model_censored = HistGradientBoostingDemandModel(max_iter=120, learning_rate=0.08, random_state=42)
    model_censored.fit(train_feat, train_feat[config.TARGET_OBSERVED], sale_cols)
    pred_censored = model_censored.predict(eval_feat)

    # Model 3: Stockout-Aware Model (HistGBM trained on recovered demand)
    print("   -> Fitting Model B: Stockout-Aware Model (HistGBM on recovered demand)...")
    model_aware = HistGradientBoostingDemandModel(max_iter=120, learning_rate=0.08, random_state=42)
    model_aware.fit(train_feat, train_feat[config.TARGET_RECOVERED], demand_cols)
    pred_aware = model_aware.predict(eval_feat)

    # Model 4: Ridge Regularized Linear Model on Recovered Demand
    print("   -> Fitting Model C: Regularized Ridge Linear Model (White-Box)...")
    model_ridge = RidgeDemandModel(alpha=10.0)
    model_ridge.fit(train_feat, train_feat[config.TARGET_RECOVERED], demand_cols)
    pred_ridge = model_ridge.predict(eval_feat)

    # Attach predictions
    eval_feat['pred_Seasonal_Naive'] = pred_naive
    eval_feat['pred_Censored_HistGBM'] = pred_censored
    eval_feat['pred_Stockout_Aware_HistGBM'] = pred_aware
    eval_feat['pred_Ridge_Recovered'] = pred_ridge

    # Feature Importance for Explainability
    feat_importance_df = model_aware.get_feature_importances(eval_feat, eval_feat[config.TARGET_RECOVERED])
    print("   -> Top 5 Feature Drivers:")
    for idx, row in feat_importance_df.head(5).iterrows():
        print(f"      {idx+1}. {row['feature']}: importance {row['importance_mean']:.4f}")

    # 6. Evaluation & Business Impact
    print("\n[STEP 6/6] Computing Supply Chain Evaluation Metrics & Financial ROI...")
    predictions_map = {
        "Seasonal_Naive": pred_naive,
        "Censored_HistGBM": pred_censored,
        "Stockout_Aware_HistGBM": pred_aware,
        "Ridge_Recovered": pred_ridge
    }
    
    eval_metrics_df = evaluate_models_comprehensive(eval_feat, predictions_map)
    financial_roi = calculate_financial_impact(eval_feat, pred_censored, pred_aware)

    print("\n" + "=" * 80)
    print("📊 MODEL EVALUATION RESULTS (GROUND TRUTH IN-STOCK TEST DAYS)")
    print("=" * 80)
    instock_results = eval_metrics_df[eval_metrics_df['Cohort'] == 'In-Stock True Demand (stockout=0)']
    print(instock_results.to_string(index=False))

    print("\n" + "=" * 80)
    print("💰 BUSINESS & FINANCIAL ROI IMPACT (SUPPLY CHAIN 'NOW WHAT?')")
    print("=" * 80)
    print(f"   -> Lost Sales Units Prevented:   {financial_roi['lost_sales_units_prevented']:,} units")
    print(f"   -> Under-Forecasting Reduction:  {financial_roi['under_forecast_reduction_pct']}%")
    print(f"   -> Gross Margin Recovered:       ${financial_roi['gross_margin_recovered_dollars']:,}")
    print(f"   -> Net Inventory Value Created:  ${financial_roi['net_annualized_roi_value']:,}")

    # Save artifacts for dashboard and reporting
    artifacts_payload = {
        "metadata": {
            "n_series": n_series,
            "train_shape": list(train_feat.shape),
            "eval_shape": list(eval_feat.shape),
            "run_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "execution_duration_sec": round(time.time() - start_time, 2)
        },
        "diurnal_profile": diurnal_profile.tolist(),
        "stockout_stats": stockout_stats,
        "recovery_summary": recovery_summary,
        "evaluation_metrics": eval_metrics_df.to_dict(orient="records"),
        "financial_roi": financial_roi,
        "feature_importances": feat_importance_df.to_dict(orient="records")
    }

    with open(config.METRICS_OUTPUT_PATH, "w") as f:
        json.dump(artifacts_payload, f, indent=2)

    # Save detailed evaluation DataFrame with all predictions
    eval_feat.to_parquet(config.ARTIFACTS_DIR / "eval_predictions.parquet", index=False)
    train_feat.to_parquet(config.ARTIFACTS_DIR / "train_processed.parquet", index=False)

    print(f"\n[Artifacts] Pipeline artifacts successfully saved to {config.ARTIFACTS_DIR}/")
    print(f"[Done] End-to-end execution completed in {time.time() - start_time:.2f} seconds.")
    return artifacts_payload

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Stockout-Aware Demand Forecasting Pipeline")
    parser.add_argument("--n_series", type=int, default=500, help="Number of store-product time series (default: 500)")
    parser.add_argument("--no_cache", action="store_true", help="Force re-download from Hugging Face")
    args = parser.parse_args()

    run_pipeline(n_series=args.n_series, use_cache=not args.no_cache)
