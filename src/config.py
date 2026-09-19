"""
Centralized Configuration and Hyperparameters for Stockout-Aware Retail Demand Forecasting.
"""
import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SQL_DIR = PROJECT_ROOT / "sql"

# Create required directories
DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
SQL_DIR.mkdir(parents=True, exist_ok=True)

# Dataset Config
HF_DATASET_NAME = "Dingdong-Inc/FreshRetailNet-50K"
TRAIN_CACHE_PATH = DATA_DIR / "train_processed.parquet"
EVAL_CACHE_PATH = DATA_DIR / "eval_processed.parquet"
METRICS_OUTPUT_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"

# Operational Hours
OPERATING_HOUR_START = 6   # 6:00 AM
OPERATING_HOUR_END = 22    # 10:00 PM (16 operating hours total)
TOTAL_OPERATING_HOURS = OPERATING_HOUR_END - OPERATING_HOUR_START

# Date Splits (FreshRetailNet-50K temporal split)
TRAIN_START_DATE = "2024-03-28"
TRAIN_END_DATE = "2024-06-25"  # 90 days train
EVAL_START_DATE = "2024-06-26"
EVAL_END_DATE = "2024-07-02"   # 7 days eval

# Target and Feature Names
TARGET_OBSERVED = "sale_amount"
TARGET_RECOVERED = "recovered_demand"
STOCKOUT_HOUR_COL = "stock_hour6_22_cnt"

# Modeling Features
LAG_DAYS = [7, 8, 9, 14, 21, 28]
ROLLING_WINDOWS = [7, 14]

EXOGENOUS_FEATURES = [
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "month",
    "first_category_id",
]

# Business & Financial Assumptions for ROI Simulation
DEFAULT_UNIT_PRICE = 4.50       # Average selling price per fresh unit ($ / ¥)
DEFAULT_GROSS_MARGIN = 0.35     # 35% gross margin
DEFAULT_HOLDING_COST_RATE = 0.08# 8% daily holding / fresh spoilage cost rate
DEFAULT_STOCKOUT_PENALTY = 0.40 # 40% customer churn / lost margin penalty
