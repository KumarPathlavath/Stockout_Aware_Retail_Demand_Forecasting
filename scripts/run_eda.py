"""
Exploratory Data Analysis (EDA) Script.
Generates descriptive statistics, diurnal sales distributions, stockout correlations, and diagnostic plots.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from src import config
from src.data_loader import load_raw_dataset
from src.stockout_detector import compute_diurnal_profile, enrich_stockout_metadata, get_stockout_summary_metrics
from src.latent_demand_recovery import recover_latent_demand, get_demand_recovery_summary

# Styling for clean visuals
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def run_eda(n_series: int = 500):
    print("=" * 70)
    print("📈 RUNNING EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    
    train_df, eval_df = load_raw_dataset(n_series=n_series)
    diurnal_profile = compute_diurnal_profile(train_df)
    train_enriched = recover_latent_demand(train_df, diurnal_profile)

    print("\n--- 1. DATASET DIMENSIONS & COVERAGE ---")
    print(f"Total Stores in Sample:     {train_df['store_id'].nunique()}")
    print(f"Total Products in Sample:   {train_df['product_id'].nunique()}")
    print(f"Total Categories:           {train_df['first_category_id'].nunique()} (Level 1)")
    print(f"Training Date Range:        {train_df['dt'].min().strftime('%Y-%m-%d')} to {train_df['dt'].max().strftime('%Y-%m-%d')} ({train_df['dt'].nunique()} days)")
    print(f"Evaluation Date Range:      {eval_df['dt'].min().strftime('%Y-%m-%d')} to {eval_df['dt'].max().strftime('%Y-%m-%d')} ({eval_df['dt'].nunique()} days)")
    print(f"Total Observations (Train): {len(train_df):,} rows")

    print("\n--- 2. STOCKOUT & LATENT DEMAND STATISTICS ---")
    stockout_metrics = get_stockout_summary_metrics(train_enriched)
    for k, v in stockout_metrics.items():
        print(f"  {k:30s}: {v}")

    recovery_metrics = get_demand_recovery_summary(train_enriched)
    print("\n--- 3. DEMAND RECOVERY SUMMARY ---")
    for k, v in recovery_metrics.items():
        print(f"  {k:30s}: {v}")

    # --- Plot 1: Diurnal Operating Sales Profile ---
    fig, ax = plt.subplots(figsize=(10, 4.5))
    hours = [f"{h:02d}:00" for h in range(config.OPERATING_HOUR_START, config.OPERATING_HOUR_END)]
    bars = ax.bar(hours, diurnal_profile * 100, color="#1f77b4", edgecolor="#0e4b75", alpha=0.85, width=0.6)
    ax.set_title("Intraday Diurnal Sales Profile (Fully In-Stock Days)", fontsize=13, weight="bold", pad=12)
    ax.set_xlabel("Operating Hour", fontsize=11)
    ax.set_ylabel("Share of Daily Sales (%)", fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Highlight peak hour
    peak_idx = int(np.argmax(diurnal_profile))
    bars[peak_idx].set_color("#e65100")
    ax.annotate(f"Peak: {diurnal_profile[peak_idx]*100:.1f}%", 
                (peak_idx, diurnal_profile[peak_idx]*100 + 0.3),
                ha='center', fontsize=10, weight='bold', color="#e65100")
    
    plt.tight_layout()
    chart1_path = config.ARTIFACTS_DIR / "eda_diurnal_profile.png"
    plt.savefig(chart1_path, dpi=200)
    plt.close()
    print(f"\n[Visual] Saved diurnal profile chart to {chart1_path}")

    # --- Plot 2: Stockout Severity Distribution ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    severity_counts = train_enriched['stockout_severity'].value_counts()
    colors = ["#2ca02c", "#ffbb78", "#ff7f0e", "#d62728"]
    ax.pie(severity_counts, labels=severity_counts.index, autopct='%1.1f%%', 
           colors=colors, startangle=140, explode=(0.02, 0.04, 0.05, 0.08))
    ax.set_title("Stockout Severity Distribution Across Store-Product Days", fontsize=13, weight="bold")
    plt.tight_layout()
    chart2_path = config.ARTIFACTS_DIR / "eda_stockout_severity.png"
    plt.savefig(chart2_path, dpi=200)
    plt.close()
    print(f"[Visual] Saved stockout severity chart to {chart2_path}")

    # --- Plot 3: Censored Sales vs Recovered Demand Time-Series ---
    daily_agg = train_enriched.groupby('dt').agg({
        config.TARGET_OBSERVED: 'sum',
        config.TARGET_RECOVERED: 'sum',
        'lost_sales_units': 'sum'
    }).reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(daily_agg['dt'], daily_agg[config.TARGET_RECOVERED], label="Recovered Latent Demand", color="#1f77b4", lw=2.2)
    ax.plot(daily_agg['dt'], daily_agg[config.TARGET_OBSERVED], label="Observed Censored Sales", color="#d62728", lw=1.8, linestyle="--")
    ax.fill_between(daily_agg['dt'], daily_agg[config.TARGET_OBSERVED], daily_agg[config.TARGET_RECOVERED], color="#ff7f0e", alpha=0.25, label="Lost Demand Gap (Stockouts)")
    ax.set_title("Daily Aggregate: Observed Sales vs. Recovered Latent Demand (90 Days)", fontsize=13, weight="bold", pad=12)
    ax.set_ylabel("Total Units", fontsize=11)
    ax.legend(frameon=True, loc="upper left")
    plt.tight_layout()
    chart3_path = config.ARTIFACTS_DIR / "eda_sales_vs_recovered_trend.png"
    plt.savefig(chart3_path, dpi=200)
    plt.close()
    print(f"[Visual] Saved sales vs recovered demand trend to {chart3_path}")
    print("\n✅ EDA execution completed successfully.")

if __name__ == "__main__":
    run_eda(n_series=500)
