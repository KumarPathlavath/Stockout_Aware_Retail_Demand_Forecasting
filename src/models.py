"""
Forecasting Models Module.
Implements interpretable, production-ready time-series forecasting models:
1. HistGradientBoostingDemandModel (Industry standard GBDT / LightGBM equivalent)
2. RidgeDemandModel (Regularized linear benchmark)
3. SeasonalNaiveBaseline (Statistical benchmark)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from src import config

class HistGradientBoostingDemandModel:
    """
    Histogram-based Gradient Boosted Decision Tree Regressor.
    High-performance, interpretable, handles non-linear retail interactions (weather x promotions).
    """
    def __init__(self, max_iter: int = 120, max_leaf_nodes: int = 31, learning_rate: float = 0.08, random_state: int = 42):
        self.model = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            learning_rate=learning_rate,
            random_state=random_state,
            loss='squared_error',
            min_samples_leaf=20
        )
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series, feature_cols: List[str]):
        self.feature_names = feature_cols
        X_mat = X[self.feature_names].values
        y_vec = y.values
        self.model.fit(X_mat, y_vec)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before predict.")
        X_mat = X[self.feature_names].values
        preds = self.model.predict(X_mat)
        # Retail demand cannot be negative
        return np.clip(preds, 0.0, None)

    def get_feature_importances(self, X_val: pd.DataFrame, y_val: pd.Series, n_repeats: int = 5) -> pd.DataFrame:
        """
        Computes permutation feature importance on validation data.
        """
        result = permutation_importance(
            self.model, 
            X_val[self.feature_names].values, 
            y_val.values, 
            n_repeats=n_repeats, 
            random_state=42
        )
        imp_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance_mean': result.importances_mean,
            'importance_std': result.importances_std
        }).sort_values(by='importance_mean', ascending=False).reset_index(drop=True)
        return imp_df


class RidgeDemandModel:
    """
    Regularized Ridge Linear Regression Baseline.
    Transparent, white-box linear model.
    """
    def __init__(self, alpha: float = 1.0):
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha)
        self.feature_names = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series, feature_cols: List[str]):
        self.feature_names = feature_cols
        X_scaled = self.scaler.fit_transform(X[self.feature_names].fillna(0.0))
        self.model.fit(X_scaled, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model must be fitted before predict.")
        X_scaled = self.scaler.transform(X[self.feature_names].fillna(0.0))
        preds = self.model.predict(X_scaled)
        return np.clip(preds, 0.0, None)


class SeasonalNaiveBaseline:
    """
    7-day Seasonal Naive baseline (predicts sales/demand from exactly 7 days prior).
    """
    def __init__(self, lag_col: str = "sale_lag_7"):
        self.lag_col = lag_col

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.lag_col in X.columns:
            return np.clip(X[self.lag_col].fillna(0.0).values, 0.0, None)
        return np.zeros(len(X))
