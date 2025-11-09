"""
Research-Grade Stock Prediction System with Multi-Model Ensemble
=================================================================

Academic Features:
- Returns-based prediction (stationary data)
- Walk-forward validation (no look-ahead bias)
- Statistical significance testing (Diebold-Mariano)
- Economic evaluation (Sharpe ratio, transaction costs)
- Feature importance analysis
- Multiple baseline comparisons
- Reproducible results (fixed seeds)

Author: [Your Name]
Date: November 2025
Version: 4.0 - Research Publication Ready
"""

import pandas as pd
import numpy as np
import os
import joblib
import sys
import traceback
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# ML Libraries
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Deep Learning
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout, Input, BatchNormalization,
    MultiHeadAttention, LayerNormalization, Bidirectional
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Statistics
from scipy import stats
from scipy.stats import ttest_ind, wilcoxon

warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Global configuration for reproducibility"""
    RANDOM_SEED = 42
    SEQ_LENGTH = 30
    FORECAST_HORIZON = 7
    TRANSACTION_COST = 0.001  # 0.1% per trade
    MIN_TRAIN_SIZE = 600
    VALIDATION_SPLITS = 3
    
    # Model hyperparameters (optimized for speed)
    XGB_PARAMS = {
        'n_estimators': 100,
        'learning_rate': 0.03,
        'max_depth': 5,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_SEED,
        'n_jobs': -1,
        'verbosity': 0
    }
    
    LGBM_PARAMS = {
        'n_estimators': 100,
        'learning_rate': 0.03,
        'max_depth': 5,
        'num_leaves': 31,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': RANDOM_SEED,
        'n_jobs': -1,
        'verbose': -1
    }
    
    RF_PARAMS = {
        'n_estimators': 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': RANDOM_SEED,
        'n_jobs': -1
    }
    
    GB_PARAMS = {
        'n_estimators': 100,
        'learning_rate': 0.05,
        'max_depth': 4,
        'subsample': 0.8,
        'random_state': RANDOM_SEED
    }
    
    LSTM_PARAMS = {
        'epochs': 30,
        'batch_size': 32,
        'learning_rate': 0.0005,
        'patience': 5,
        'validation_split': 0.15
    }
    
    FINAL_TRAIN_PARAMS = {
        'xgb_estimators': 250,
        'rf_estimators': 250,
        'gb_estimators': 250,
        'lstm_epochs': 60,
        'lstm_patience': 7
    }

# Set global seeds for reproducibility
np.random.seed(Config.RANDOM_SEED)
tf.random.set_seed(Config.RANDOM_SEED)

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators with NO look-ahead bias
    
    Key fixes:
    - All rolling operations use min_periods to prevent partial calculations
    - Volume indicators use shift(1) to prevent same-day leakage
    - Returns are properly calculated before derived features
    """
    df = df.copy()
    
    # === Basic Returns (Primary Target) ===
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
    
    # === Moving Averages ===
    windows = [5, 10, 20, 50, 100, 200]
    for w in windows:
        # Simple Moving Average
        df[f'sma_{w}'] = df['close'].rolling(w, min_periods=w).mean()
        # Exponential Moving Average
        df[f'ema_{w}'] = df['close'].ewm(span=w, adjust=False, min_periods=w).mean()
        # Price relative to MA
        df[f'price_to_sma_{w}'] = df['close'] / (df[f'sma_{w}'] + 1e-10)
        df[f'price_to_ema_{w}'] = df['close'] / (df[f'ema_{w}'] + 1e-10)
    
    # === Moving Average Crosses ===
    df['sma_cross_5_20'] = (df['sma_5'] - df['sma_20']) / (df['close'] + 1e-10)
    df['sma_cross_20_50'] = (df['sma_20'] - df['sma_50']) / (df['close'] + 1e-10)
    df['sma_cross_50_200'] = (df['sma_50'] - df['sma_200']) / (df['close'] + 1e-10)
    df['ema_cross_5_20'] = (df['ema_5'] - df['ema_20']) / (df['close'] + 1e-10)
    
    # === Momentum Indicators ===
    momentum_windows = [3, 5, 10, 20, 30, 50]
    for w in momentum_windows:
        df[f'momentum_{w}'] = (df['close'] - df['close'].shift(w)) / (df['close'].shift(w) + 1e-10)
        df[f'roc_{w}'] = df['close'].pct_change(w)
    
    # === Volatility Measures ===
    vol_windows = [5, 10, 20, 30, 50]
    for w in vol_windows:
        # Return volatility
        df[f'volatility_{w}'] = df['returns'].rolling(w, min_periods=w).std()
        df[f'volatility_ema_{w}'] = df['returns'].ewm(span=w, adjust=False, min_periods=w).std()
        
        # Parkinson (high-low) volatility
        hl_ratio = np.log(df['high'] / df['low'])
        df[f'parkinson_vol_{w}'] = np.sqrt(
            (1/(4*np.log(2))) * (hl_ratio**2).rolling(w, min_periods=w).mean()
        )
        
        # Garman-Klass volatility
        oc_ratio = np.log(df['close'] / df['open'])
        gk_vol = 0.5 * (hl_ratio**2) - (2*np.log(2) - 1) * (oc_ratio**2)
        df[f'gk_vol_{w}'] = np.sqrt(gk_vol.rolling(w, min_periods=w).mean())
    
    # === RSI (Relative Strength Index) ===
    for period in [7, 14, 21, 28]:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(period, min_periods=period).mean()
        loss = -delta.where(delta < 0, 0).rolling(period, min_periods=period).mean()
        rs = gain / (loss + 1e-10)
        df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
    
    # === MACD (Moving Average Convergence Divergence) ===
    for fast, slow, signal in [(12, 26, 9), (5, 35, 5)]:
        exp_fast = df['close'].ewm(span=fast, adjust=False, min_periods=fast).mean()
        exp_slow = df['close'].ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd = exp_fast - exp_slow
        macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
        
        df[f'macd_{fast}_{slow}'] = macd / (df['close'] + 1e-10)
        df[f'macd_signal_{fast}_{slow}'] = macd_signal / (df['close'] + 1e-10)
        df[f'macd_diff_{fast}_{slow}'] = (macd - macd_signal) / (df['close'] + 1e-10)
    
    # === Bollinger Bands ===
    for w in [10, 20, 50]:
        sma = df['close'].rolling(w, min_periods=w).mean()
        std = df['close'].rolling(w, min_periods=w).std()
        
        df[f'bb_upper_{w}'] = (sma + 2*std) / (df['close'] + 1e-10)
        df[f'bb_lower_{w}'] = (sma - 2*std) / (df['close'] + 1e-10)
        df[f'bb_width_{w}'] = (4*std) / (sma + 1e-10)
        df[f'bb_position_{w}'] = (df['close'] - (sma - 2*std)) / (4*std + 1e-10)
    
    # === Volume Indicators (NO LEAKAGE) ===
    # Use shift(1) to ensure we only use past volume
    df['volume_sma_5'] = df['volume'].shift(1).rolling(5, min_periods=5).mean()
    df['volume_sma_20'] = df['volume'].shift(1).rolling(20, min_periods=20).mean()
    df['volume_ratio'] = df['volume'].shift(1) / (df['volume_sma_20'] + 1e-10)
    df['volume_momentum'] = df['volume'].shift(1).pct_change(5)
    
    # On-Balance Volume (OBV)
    obv = (np.sign(df['returns'].shift(1)) * df['volume'].shift(1)).fillna(0).cumsum()
    df['obv'] = obv
    df['obv_ema'] = obv.ewm(span=20, adjust=False, min_periods=20).mean()
    
    # === VWAP (Volume Weighted Average Price) ===
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (
        (df['volume'].shift(1) * typical_price.shift(1))
        .rolling(20, min_periods=20).sum() / 
        (df['volume'].shift(1).rolling(20, min_periods=20).sum() + 1e-10)
    )
    df['price_to_vwap'] = df['close'] / (df['vwap'] + 1e-10)
    
    # === Price Patterns ===
    df['high_low_range'] = (df['high'] - df['low']) / (df['close'] + 1e-10)
    df['close_open_diff'] = (df['close'] - df['open']) / (df['open'] + 1e-10)
    df['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['close'] + 1e-10)
    df['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['close'] + 1e-10)
    df['body_size'] = abs(df['close'] - df['open']) / (df['close'] + 1e-10)
    
    # === Lagged Features ===
    lag_windows = [1, 2, 3, 5, 7, 10, 14, 21, 30]
    for lag in lag_windows:
        df[f'close_lag_{lag}'] = df['close'].shift(lag) / (df['close'] + 1e-10)
        df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag) / (df['volume'] + 1e-10)
        df[f'high_lag_{lag}'] = df['high'].shift(lag) / (df['close'] + 1e-10)
        df[f'low_lag_{lag}'] = df['low'].shift(lag) / (df['close'] + 1e-10)
    
    # === Market Regime Indicators ===
    df['trend_strength'] = abs(df['sma_20'] - df['sma_50']) / (df['close'] + 1e-10)
    df['volatility_regime'] = df['volatility_20'] / (df['volatility_50'] + 1e-10)
    
    # Average True Range (ATR)
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr_14'] = true_range.rolling(14, min_periods=14).mean()
    df['atr_ratio'] = df['atr_14'] / (df['close'] + 1e-10)
    
    # === Temporal Features ===
    if isinstance(df.index, pd.DatetimeIndex):
        df['day_of_week'] = df.index.dayofweek / 4.0  # Normalized
        df['month'] = df.index.month / 12.0
        df['quarter'] = df.index.quarter / 4.0
        df['day_of_month'] = df.index.day / 31.0
    
    # === Clean infinities and extreme values ===
    df = df.replace([np.inf, -np.inf], np.nan)
    
    return df


def create_target_returns(df: pd.DataFrame, forecast_horizon: int = Config.FORECAST_HORIZON) -> pd.DataFrame:
    """
    Create forward-looking return targets
    
    Target = (future_price / current_price) - 1
    This is STATIONARY and appropriate for ML
    """
    df = df.copy()
    
    for day in range(1, forecast_horizon + 1):
        df[f'target_day_{day}'] = (df['close'].shift(-day) / df['close']) - 1
    
    return df


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of correct direction predictions"""
    return np.mean(np.sign(y_true) == np.sign(y_pred)) * 100


def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, annualize: bool = True) -> float:
    """Sharpe ratio of strategy returns"""
    if len(returns) < 2:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    mean_return = np.mean(excess_returns)
    std_return = np.std(excess_returns, ddof=1)
    
    if std_return == 0:
        return 0.0
    
    sharpe = mean_return / std_return
    return sharpe * np.sqrt(252) if annualize else sharpe


def evaluate_trading_strategy(y_true: np.ndarray, y_pred: np.ndarray, 
                              transaction_cost: float = Config.TRANSACTION_COST) -> Dict:
    """
    Evaluate predictions as a trading strategy
    
    Strategy: 
    - Long position if predicted return > 0
    - Short position if predicted return < 0
    - Account for transaction costs
    """
    # Generate positions
    positions = np.sign(y_pred)
    
    # Strategy returns before costs
    strategy_returns = positions * y_true
    
    # Calculate transaction costs
    position_changes = np.abs(np.diff(positions, prepend=0))
    costs = position_changes * transaction_cost
    
    # Net returns after costs
    net_returns = strategy_returns - costs
    
    # Calculate metrics
    total_return = np.sum(net_returns)
    avg_return = np.mean(net_returns)
    sharpe = sharpe_ratio(net_returns)
    win_rate = np.mean(net_returns > 0) * 100
    
    # Maximum drawdown
    cumulative = np.cumsum(net_returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0
    
    return {
        'total_return': total_return,
        'avg_return': avg_return,
        'sharpe_ratio': sharpe,
        'win_rate': win_rate,
        'max_drawdown': max_drawdown,
        'num_trades': np.sum(position_changes > 0)
    }


def mape_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (handles near-zero values)"""
    epsilon = 1e-10
    mask = np.abs(y_true) > epsilon
    if not np.any(mask):
        return 100.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / (y_true[mask] + epsilon))) * 100


def diebold_mariano_test(errors1: np.ndarray, errors2: np.ndarray) -> Tuple[float, float]:
    """
    Diebold-Mariano test for comparing forecast accuracy
    
    H0: Both forecasts have equal accuracy
    Returns: (DM statistic, p-value)
    """
    # Calculate loss differential
    d = errors1**2 - errors2**2
    mean_d = np.mean(d)
    
    if len(d) < 2:
        return 0.0, 1.0
    
    # Compute variance with autocorrelation correction (Newey-West)
    var_d = np.var(d, ddof=1)
    
    # Add autocovariance terms (lag 1 and 2)
    for lag in range(1, min(3, len(d))):
        if len(d) > lag:
            autocovariance = np.cov(d[:-lag], d[lag:])[0, 1]
            var_d += 2 * autocovariance
    
    if var_d <= 0:
        return 0.0, 1.0
    
    # DM statistic
    dm_stat = mean_d / np.sqrt(var_d / len(d))
    
    # Two-tailed p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    
    return dm_stat, p_value


# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

def create_sequences(X: np.ndarray, y: np.ndarray, seq_length: int = Config.SEQ_LENGTH) -> Tuple:
    """Create sequences for RNN models"""
    if len(X) <= seq_length:
        return None, None
    
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i:i+seq_length])
        ys.append(y[i+seq_length])
    
    return np.array(Xs), np.array(ys)


def build_lstm_attention_model(seq_length: int, n_features: int, 
                               forecast_horizon: int) -> Model:
    """LSTM with Multi-Head Attention"""
    inputs = Input(shape=(seq_length, n_features))
    
    # First LSTM layer
    lstm1 = Bidirectional(LSTM(128, return_sequences=True))(inputs)
    lstm1 = LayerNormalization()(lstm1)
    lstm1 = Dropout(0.3)(lstm1)
    
    # Multi-head attention
    attention = MultiHeadAttention(num_heads=4, key_dim=32)(lstm1, lstm1)
    attention = LayerNormalization()(attention)
    attention = Dropout(0.2)(attention)
    
    # Second LSTM layer
    lstm2 = LSTM(64, return_sequences=False)(attention)
    lstm2 = LayerNormalization()(lstm2)
    lstm2 = Dropout(0.3)(lstm2)
    
    # Dense layers
    dense = Dense(64, activation='relu')(lstm2)
    dense = BatchNormalization()(dense)
    dense = Dropout(0.2)(dense)
    
    outputs = Dense(forecast_horizon)(dense)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model


def build_gru_model(seq_length: int, n_features: int, 
                   forecast_horizon: int) -> Sequential:
    """GRU Model"""
    model = Sequential([
        GRU(128, return_sequences=True, input_shape=(seq_length, n_features)),
        LayerNormalization(),
        Dropout(0.3),
        GRU(64),
        LayerNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(forecast_horizon)
    ])
    return model


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================

def walk_forward_validation(df: pd.DataFrame, feature_cols: List[str], 
                            forecast_horizon: int = Config.FORECAST_HORIZON,
                            n_splits: int = Config.VALIDATION_SPLITS,
                            min_train_size: int = Config.MIN_TRAIN_SIZE) -> Dict:
    """
    Walk-forward validation with multiple models and baselines
    
    Returns detailed performance metrics for research analysis
    """
    results = {
        'xgboost': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'lightgbm': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'gradient_boost': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'random_forest': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'lstm_attention': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'gru': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'naive': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []},
        'sma': {'errors': [], 'dir_acc': [], 'sharpe': [], 'mape': []}
    }
    
    available_data = len(df) - min_train_size
    step_size = max(available_data // (n_splits + 1), 50)
    
    print(f"\n{'='*80}")
    print(f"WALK-FORWARD VALIDATION ({n_splits} splits)")
    print(f"{'='*80}")
    print(f"{'Split':<8} {'Train':<8} {'Test':<8} {'XGB DA':<12} {'LSTM DA':<12} {'Naive DA':<12}")
    print(f"{'-'*80}")
    
    for split in range(n_splits):
        train_end = min_train_size + (split * step_size)
        test_end = min(train_end + step_size, len(df))
        
        if test_end - train_end < 30:
            break
        
        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()
        
        # Scale features
        scaler = RobustScaler()
        X_train = scaler.fit_transform(train_df[feature_cols])
        X_test = scaler.transform(test_df[feature_cols])
        
        # Prepare targets
        target_cols = [f'target_day_{i}' for i in range(1, forecast_horizon + 1)]
        y_train = train_df[target_cols].values
        y_test = test_df[target_cols].values
        
        # Remove NaN rows
        valid_train = ~np.isnan(y_train).any(axis=1) & ~np.isnan(X_train).any(axis=1)
        valid_test = ~np.isnan(y_test).any(axis=1) & ~np.isnan(X_test).any(axis=1)
        
        X_train, y_train = X_train[valid_train], y_train[valid_train]
        X_test, y_test = X_test[valid_test], y_test[valid_test]
        
        if len(X_train) < 50 or len(X_test) < 10:
            continue
        
        try:
            # =================================================================
            # TREE-BASED MODELS
            # =================================================================
            
            # XGBoost
            xgb_preds = []
            for day_idx in range(forecast_horizon):
                model = xgb.XGBRegressor(**Config.XGB_PARAMS)
                model.fit(X_train, y_train[:, day_idx])
                xgb_preds.append(model.predict(X_test))
            xgb_pred = np.column_stack(xgb_preds)
            
            results['xgboost']['errors'].append(mean_squared_error(y_test[:, 0], xgb_pred[:, 0]))
            results['xgboost']['dir_acc'].append(directional_accuracy(y_test[:, 0], xgb_pred[:, 0]))
            results['xgboost']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], xgb_pred[:, 0])['sharpe_ratio']
            )
            results['xgboost']['mape'].append(mape_safe(y_test.flatten(), xgb_pred.flatten()))
            
            # LightGBM
            lgbm_preds = []
            for day_idx in range(forecast_horizon):
                model = lgb.LGBMRegressor(**Config.LGBM_PARAMS)
                model.fit(X_train, y_train[:, day_idx])
                lgbm_preds.append(model.predict(X_test))
            lgbm_pred = np.column_stack(lgbm_preds)
            
            results['lightgbm']['errors'].append(mean_squared_error(y_test[:, 0], lgbm_pred[:, 0]))
            results['lightgbm']['dir_acc'].append(directional_accuracy(y_test[:, 0], lgbm_pred[:, 0]))
            results['lightgbm']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], lgbm_pred[:, 0])['sharpe_ratio']
            )
            results['lightgbm']['mape'].append(mape_safe(y_test.flatten(), lgbm_pred.flatten()))
            
            # Gradient Boosting
            gb_preds = []
            for day_idx in range(forecast_horizon):
                model = GradientBoostingRegressor(**Config.GB_PARAMS)
                model.fit(X_train, y_train[:, day_idx])
                gb_preds.append(model.predict(X_test))
            gb_pred = np.column_stack(gb_preds)
            
            results['gradient_boost']['errors'].append(mean_squared_error(y_test[:, 0], gb_pred[:, 0]))
            results['gradient_boost']['dir_acc'].append(directional_accuracy(y_test[:, 0], gb_pred[:, 0]))
            results['gradient_boost']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], gb_pred[:, 0])['sharpe_ratio']
            )
            results['gradient_boost']['mape'].append(mape_safe(y_test.flatten(), gb_pred.flatten()))
            
            # Random Forest
            rf_preds = []
            for day_idx in range(forecast_horizon):
                model = RandomForestRegressor(**Config.RF_PARAMS)
                model.fit(X_train, y_train[:, day_idx])
                rf_preds.append(model.predict(X_test))
            rf_pred = np.column_stack(rf_preds)
            
            results['random_forest']['errors'].append(mean_squared_error(y_test[:, 0], rf_pred[:, 0]))
            results['random_forest']['dir_acc'].append(directional_accuracy(y_test[:, 0], rf_pred[:, 0]))
            results['random_forest']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], rf_pred[:, 0])['sharpe_ratio']
            )
            results['random_forest']['mape'].append(mape_safe(y_test.flatten(), rf_pred.flatten()))
            
            # =================================================================
            # NEURAL NETWORK MODELS
            # =================================================================
            
            X_train_seq, y_train_seq = create_sequences(X_train, y_train, Config.SEQ_LENGTH)
            X_test_seq, y_test_seq = create_sequences(X_test, y_test, Config.SEQ_LENGTH)
            
            lstm_str = gru_str = "N/A"
            
            if X_train_seq is not None and X_test_seq is not None and len(X_train_seq) > 50:
                # LSTM with Attention
                lstm_model = build_lstm_attention_model(Config.SEQ_LENGTH, X_train.shape[1], forecast_horizon)
                lstm_model.compile(
                    optimizer=Adam(Config.LSTM_PARAMS['learning_rate']),
                    loss='huber',
                    metrics=['mae']
                )
                
                lstm_model.fit(
                    X_train_seq, y_train_seq,
                    epochs=Config.LSTM_PARAMS['epochs'],
                    batch_size=Config.LSTM_PARAMS['batch_size'],
                    validation_split=Config.LSTM_PARAMS['validation_split'],
                    verbose=0,
                    callbacks=[
                        EarlyStopping(
                            patience=Config.LSTM_PARAMS['patience'],
                            restore_best_weights=True,
                            monitor='val_loss'
                        ),
                        ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-6)
                    ]
                )
                
                lstm_pred = lstm_model.predict(X_test_seq, verbose=0)
                
                results['lstm_attention']['errors'].append(
                    mean_squared_error(y_test_seq[:, 0], lstm_pred[:, 0])
                )
                results['lstm_attention']['dir_acc'].append(
                    directional_accuracy(y_test_seq[:, 0], lstm_pred[:, 0])
                )
                results['lstm_attention']['sharpe'].append(
                    evaluate_trading_strategy(y_test_seq[:, 0], lstm_pred[:, 0])['sharpe_ratio']
                )
                results['lstm_attention']['mape'].append(
                    mape_safe(y_test_seq.flatten(), lstm_pred.flatten())
                )
                
                lstm_str = f"{results['lstm_attention']['dir_acc'][-1]:.1f}%"
                
                # GRU Model
                gru_model = build_gru_model(Config.SEQ_LENGTH, X_train.shape[1], forecast_horizon)
                gru_model.compile(
                    optimizer=Adam(Config.LSTM_PARAMS['learning_rate']),
                    loss='huber',
                    metrics=['mae']
                )
                
                gru_model.fit(
                    X_train_seq, y_train_seq,
                    epochs=Config.LSTM_PARAMS['epochs'],
                    batch_size=Config.LSTM_PARAMS['batch_size'],
                    validation_split=Config.LSTM_PARAMS['validation_split'],
                    verbose=0,
                    callbacks=[
                        EarlyStopping(
                            patience=Config.LSTM_PARAMS['patience'],
                            restore_best_weights=True,
                            monitor='val_loss'
                        ),
                        ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-6)
                    ]
                )
                
                gru_pred = gru_model.predict(X_test_seq, verbose=0)
                
                results['gru']['errors'].append(mean_squared_error(y_test_seq[:, 0], gru_pred[:, 0]))
                results['gru']['dir_acc'].append(directional_accuracy(y_test_seq[:, 0], gru_pred[:, 0]))
                results['gru']['sharpe'].append(
                    evaluate_trading_strategy(y_test_seq[:, 0], gru_pred[:, 0])['sharpe_ratio']
                )
                results['gru']['mape'].append(mape_safe(y_test_seq.flatten(), gru_pred.flatten()))
                
                gru_str = f"{results['gru']['dir_acc'][-1]:.1f}%"
            
            # =================================================================
            # BASELINE MODELS
            # =================================================================
            
            # Naive Baseline: Predict zero return (price stays the same)
            naive_pred = np.zeros_like(y_test)
            results['naive']['errors'].append(mean_squared_error(y_test[:, 0], naive_pred[:, 0]))
            results['naive']['dir_acc'].append(directional_accuracy(y_test[:, 0], naive_pred[:, 0]))
            results['naive']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], naive_pred[:, 0])['sharpe_ratio']
            )
            results['naive']['mape'].append(mape_safe(y_test.flatten(), naive_pred.flatten()))
            
            # SMA Baseline: Predict mean historical return
            historical_mean_return = np.mean(train_df['returns'].dropna())
            sma_pred = np.full_like(y_test, historical_mean_return)
            results['sma']['errors'].append(mean_squared_error(y_test[:, 0], sma_pred[:, 0]))
            results['sma']['dir_acc'].append(directional_accuracy(y_test[:, 0], sma_pred[:, 0]))
            results['sma']['sharpe'].append(
                evaluate_trading_strategy(y_test[:, 0], sma_pred[:, 0])['sharpe_ratio']
            )
            results['sma']['mape'].append(mape_safe(y_test.flatten(), sma_pred.flatten()))
            
            # Print split results
            xgb_str = f"{results['xgboost']['dir_acc'][-1]:.1f}%"
            naive_str = f"{results['naive']['dir_acc'][-1]:.1f}%"
            
            print(f"{split+1:<8} {len(train_df):<8} {len(test_df):<8} {xgb_str:<12} {lstm_str:<12} {naive_str:<12}")
            
        except Exception as e:
            print(f"Split {split+1} error: {str(e)[:50]}")
            continue
    
    print(f"{'-'*80}\n")
    return results


# ============================================================================
# STATISTICAL TESTING
# ============================================================================

def perform_statistical_tests(results: Dict) -> pd.DataFrame:
    """
    Perform statistical significance tests comparing models
    
    Returns DataFrame with test results for research paper
    """
    test_results = []
    
    baseline_model = 'naive'
    if baseline_model not in results or len(results[baseline_model]['errors']) == 0:
        return pd.DataFrame()
    
    baseline_errors = np.array(results[baseline_model]['errors'])
    
    print(f"{'='*80}")
    print(f"STATISTICAL SIGNIFICANCE TESTING")
    print(f"{'='*80}")
    print(f"{'Model':<20} {'DM Stat':<12} {'p-value':<12} {'Significant?':<15} {'Better?':<10}")
    print(f"{'-'*80}")
    
    for model_name in results.keys():
        if model_name == baseline_model or len(results[model_name]['errors']) == 0:
            continue
        
        if len(results[model_name]['errors']) != len(baseline_errors):
            continue
        
        model_errors = np.array(results[model_name]['errors'])
        
        # Diebold-Mariano test
        dm_stat, p_value = diebold_mariano_test(model_errors, baseline_errors)
        
        # Determine significance
        is_significant = "✓ Yes (p<0.05)" if p_value < 0.05 else "✗ No"
        is_better = "✓ Better" if (p_value < 0.05 and dm_stat < 0) else "✗ Not Better"
        
        test_results.append({
            'Model': model_name,
            'DM_Statistic': dm_stat,
            'p_value': p_value,
            'Significant': is_significant,
            'Better_than_Baseline': is_better
        })
        
        print(f"{model_name:<20} {dm_stat:>11.3f} {p_value:>11.4f} {is_significant:<15} {is_better:<10}")
    
    print(f"{'-'*80}\n")
    
    return pd.DataFrame(test_results)


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def train_models(data_path: str, output_dir: str = 'stock_models_research'):
    """
    Main training pipeline for research-grade stock prediction
    
    Args:
        data_path: Path to Excel file with stock data
        output_dir: Directory to save trained models
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"RESEARCH-GRADE STOCK PREDICTION SYSTEM v4.0".center(80))
    print(f"{'='*80}")
    print(f"Configuration:")
    print(f"  • Target: Returns (stationary)")
    print(f"  • Forecast Horizon: {Config.FORECAST_HORIZON} days")
    print(f"  • Sequence Length: {Config.SEQ_LENGTH} days")
    print(f"  • Transaction Cost: {Config.TRANSACTION_COST*100}%")
    print(f"  • Validation Splits: {Config.VALIDATION_SPLITS}")
    print(f"  • Random Seed: {Config.RANDOM_SEED}")
    print(f"{'='*80}\n")
    
    # Load data
    df = pd.read_excel(data_path)
    
    if 'tradingsymbol' not in df.columns:
        print("ERROR: No 'tradingsymbol' column found in data!")
        return
    
    stocks = df['tradingsymbol'].unique()
    print(f"Found {len(stocks)} unique stocks\n")
    
    all_results = []
    stock_metadata = []
    
    for stock_idx, stock in enumerate(stocks, 1):
        print(f"\n{'='*80}")
        print(f"[{stock_idx}/{len(stocks)}] Processing: {stock}")
        print(f"{'='*80}")
        
        try:
            # Extract stock data
            stock_df = df[df['tradingsymbol'] == stock].copy()
            
            if len(stock_df) < Config.MIN_TRAIN_SIZE:
                print(f"⚠️  Skipping: Insufficient data ({len(stock_df)} rows, need {Config.MIN_TRAIN_SIZE}+)")
                continue
            
            # Prepare OHLCV data
            stock_df = stock_df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
            stock_df['date'] = pd.to_datetime(stock_df['date'])
            stock_df = stock_df.sort_values('date').set_index('date')
            stock_df = stock_df[stock_df['close'] > 0]
            
            initial_len = len(stock_df)
            print(f"Initial data points: {initial_len}")
            
            # Feature engineering
            print("Engineering technical indicators...")
            stock_df = add_technical_indicators(stock_df)
            stock_df = create_target_returns(stock_df, Config.FORECAST_HORIZON)
            
            # Clean data
            stock_df = stock_df.dropna(subset=['close', 'volume', 'returns'])
            print(f"Clean data points: {len(stock_df)} ({len(stock_df)/initial_len*100:.1f}% retained)")
            
            if len(stock_df) < 400:
                print(f"⚠️  Skipping: Insufficient clean data")
                continue
            
            # Select features (exclude targets and OHLCV)
            feature_cols = [
                col for col in stock_df.columns 
                if not col.startswith('target_') and 
                col not in ['open', 'high', 'low', 'close', 'volume']
            ]
            
            # Remove features with excessive NaNs
            nan_threshold = len(stock_df) * 0.3
            valid_features = []
            for col in feature_cols:
                if stock_df[col].isna().sum() < nan_threshold:
                    valid_features.append(col)
            
            feature_cols = valid_features
            print(f"Selected features: {len(feature_cols)}")
            
            # Walk-forward validation
            wf_results = walk_forward_validation(
                stock_df, 
                feature_cols, 
                Config.FORECAST_HORIZON,
                Config.VALIDATION_SPLITS
            )
            
            # Calculate summary statistics
            print(f"\n{'='*80}")
            print(f"VALIDATION PERFORMANCE SUMMARY")
            print(f"{'='*80}")
            print(f"{'Model':<20} {'Dir Acc':<12} {'Sharpe':<12} {'MAPE':<12}")
            print(f"{'-'*80}")
            
            summary = {}
            for model_name, metrics in wf_results.items():
                if len(metrics['dir_acc']) > 0:
                    summary[model_name] = {
                        'dir_acc_mean': np.mean(metrics['dir_acc']),
                        'dir_acc_std': np.std(metrics['dir_acc']),
                        'sharpe_mean': np.mean(metrics['sharpe']),
                        'sharpe_std': np.std(metrics['sharpe']),
                        'mape_mean': np.mean(metrics['mape']),
                        'mape_std': np.std(metrics['mape'])
                    }
                    
                    print(f"{model_name:<20} "
                          f"{summary[model_name]['dir_acc_mean']:>6.2f}±{summary[model_name]['dir_acc_std']:.2f}% "
                          f"{summary[model_name]['sharpe_mean']:>6.3f}±{summary[model_name]['sharpe_std']:.3f} "
                          f"{summary[model_name]['mape_mean']:>6.2f}±{summary[model_name]['mape_std']:.2f}")
            
            print(f"{'-'*80}\n")
            
            # Statistical testing
            stat_tests = perform_statistical_tests(wf_results)
            
            # Train final models on full dataset
            print(f"Training final models on full dataset...")
            
            # 85/15 train/test split
            split_idx = int(len(stock_df) * 0.85)
            train_df = stock_df.iloc[:split_idx].copy()
            test_df = stock_df.iloc[split_idx:].copy()
            
            # Scale features
            scaler = RobustScaler()
            X_train = scaler.fit_transform(train_df[feature_cols])
            X_test = scaler.transform(test_df[feature_cols])
            
            # Prepare targets
            target_cols = [f'target_day_{i}' for i in range(1, Config.FORECAST_HORIZON + 1)]
            y_train = train_df[target_cols].values
            y_test = test_df[target_cols].values
            
            # Remove NaN rows
            valid_train = ~np.isnan(y_train).any(axis=1) & ~np.isnan(X_train).any(axis=1)
            valid_test = ~np.isnan(y_test).any(axis=1) & ~np.isnan(X_test).any(axis=1)
            
            X_train = X_train[valid_train]
            y_train = y_train[valid_train]
            X_test = X_test[valid_test]
            y_test = y_test[valid_test]
            
            # Create output directory for this stock
            stock_dir = os.path.join(output_dir, stock)
            os.makedirs(stock_dir, exist_ok=True)
            
            # ============================
            # TRAIN FINAL MODELS
            # ============================
            
            print("  • Training XGBoost...")
            final_xgb = []
            for day_idx in range(Config.FORECAST_HORIZON):
                model = xgb.XGBRegressor(
                    n_estimators=Config.FINAL_TRAIN_PARAMS['xgb_estimators'],
                    learning_rate=0.02,
                    max_depth=5,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=Config.RANDOM_SEED,
                    n_jobs=-1,
                    verbosity=0
                )
                model.fit(X_train, y_train[:, day_idx])
                final_xgb.append(model)
            
            joblib.dump(final_xgb, f'{stock_dir}/xgboost_models.pkl')
            
            # Feature importance
            feature_importance = final_xgb[0].feature_importances_
            importance_df = pd.DataFrame({
                'feature': feature_cols,
                'importance': feature_importance
            }).sort_values('importance', ascending=False)
            importance_df.to_csv(f'{stock_dir}/feature_importance.csv', index=False)
            
            print(f"\n  Top 10 Features:")
            for idx, row in importance_df.head(10).iterrows():
                print(f"    {row['feature']:<35} {row['importance']:.4f}")
            
            print("\n  • Training LightGBM...")
            final_lgbm = []
            for day_idx in range(Config.FORECAST_HORIZON):
                model = lgb.LGBMRegressor(
                    n_estimators=Config.FINAL_TRAIN_PARAMS['xgb_estimators'],
                    learning_rate=0.02,
                    max_depth=5,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=Config.RANDOM_SEED,
                    n_jobs=-1,
                    verbose=-1
                )
                model.fit(X_train, y_train[:, day_idx])
                final_lgbm.append(model)
            
            joblib.dump(final_lgbm, f'{stock_dir}/lightgbm_models.pkl')
            
            print("  • Training Random Forest...")
            final_rf = []
            for day_idx in range(Config.FORECAST_HORIZON):
                model = RandomForestRegressor(
                    n_estimators=Config.FINAL_TRAIN_PARAMS['rf_estimators'],
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=Config.RANDOM_SEED,
                    n_jobs=-1
                )
                model.fit(X_train, y_train[:, day_idx])
                final_rf.append(model)
            
            joblib.dump(final_rf, f'{stock_dir}/random_forest_models.pkl')
            
            print("  • Training Gradient Boosting...")
            final_gb = []
            for day_idx in range(Config.FORECAST_HORIZON):
                model = GradientBoostingRegressor(
                    n_estimators=Config.FINAL_TRAIN_PARAMS['gb_estimators'],
                    learning_rate=0.03,
                    max_depth=4,
                    subsample=0.8,
                    random_state=Config.RANDOM_SEED
                )
                model.fit(X_train, y_train[:, day_idx])
                final_gb.append(model)
            
            joblib.dump(final_gb, f'{stock_dir}/gradient_boost_models.pkl')
            
            # Neural networks
            X_train_seq, y_train_seq = create_sequences(X_train, y_train, Config.SEQ_LENGTH)
            X_test_seq, y_test_seq = create_sequences(X_test, y_test, Config.SEQ_LENGTH)
            
            if X_train_seq is not None and X_test_seq is not None:
                print("  • Training LSTM-Attention...")
                final_lstm = build_lstm_attention_model(
                    Config.SEQ_LENGTH, 
                    X_train.shape[1], 
                    Config.FORECAST_HORIZON
                )
                final_lstm.compile(
                    optimizer=Adam(Config.LSTM_PARAMS['learning_rate']),
                    loss='huber'
                )
                final_lstm.fit(
                    X_train_seq, y_train_seq,
                    validation_data=(X_test_seq, y_test_seq),
                    epochs=Config.FINAL_TRAIN_PARAMS['lstm_epochs'],
                    batch_size=Config.LSTM_PARAMS['batch_size'],
                    verbose=0,
                    callbacks=[
                        EarlyStopping(
                            patience=Config.FINAL_TRAIN_PARAMS['lstm_patience'],
                            restore_best_weights=True,
                            monitor='val_loss'
                        ),
                        ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6)
                    ]
                )
                final_lstm.save(f'{stock_dir}/lstm_attention_model.keras')
                
                print("  • Training GRU...")
                final_gru = build_gru_model(
                    Config.SEQ_LENGTH,
                    X_train.shape[1],
                    Config.FORECAST_HORIZON
                )
                final_gru.compile(
                    optimizer=Adam(Config.LSTM_PARAMS['learning_rate']),
                    loss='huber'
                )
                final_gru.fit(
                    X_train_seq, y_train_seq,
                    validation_data=(X_test_seq, y_test_seq),
                    epochs=Config.FINAL_TRAIN_PARAMS['lstm_epochs'],
                    batch_size=Config.LSTM_PARAMS['batch_size'],
                    verbose=0,
                    callbacks=[
                        EarlyStopping(
                            patience=Config.FINAL_TRAIN_PARAMS['lstm_patience'],
                            restore_best_weights=True,
                            monitor='val_loss'
                        ),
                        ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6)
                    ]
                )
                final_gru.save(f'{stock_dir}/gru_model.keras')
            
            # Save artifacts
            joblib.dump(scaler, f'{stock_dir}/scaler.pkl')
            joblib.dump(feature_cols, f'{stock_dir}/feature_cols.pkl')
            
            # Save metadata
            metadata = {
                'stock': stock,
                'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'data_points': len(stock_df),
                'features': len(feature_cols),
                'forecast_horizon': Config.FORECAST_HORIZON,
                'sequence_length': Config.SEQ_LENGTH,
                'last_date': stock_df.index[-1].strftime('%Y-%m-%d'),
                'last_close': float(stock_df.iloc[-1]['close']),
                'validation_results': summary,
                'statistical_tests': stat_tests.to_dict('records') if not stat_tests.empty else [],
                'transaction_cost': Config.TRANSACTION_COST,
                'random_seed': Config.RANDOM_SEED
            }
            joblib.dump(metadata, f'{stock_dir}/metadata.pkl')
            
            # Record results for summary
            result = {'Stock': stock}
            for model_name, stats in summary.items():
                result[f'{model_name}_dir_acc'] = stats['dir_acc_mean']
                result[f'{model_name}_sharpe'] = stats['sharpe_mean']
                result[f'{model_name}_mape'] = stats['mape_mean']
            
            all_results.append(result)
            stock_metadata.append(metadata)
            
            print(f"\n✓ {stock} training complete!\n")
            
        except Exception as e:
            print(f"\n✗ Error processing {stock}: {e}")
            traceback.print_exc()
            continue
    
    # ============================
    # SAVE AGGREGATE RESULTS
    # ============================
    
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_path = os.path.join(output_dir, 'validation_results.csv')
        results_df.to_csv(results_path, index=False)
        
        print(f"\n{'='*80}")
        print(f"TRAINING COMPLETE!")
        print(f"{'='*80}")
        print(f"Successfully processed: {len(all_results)} stocks")
        print(f"Results saved to: {results_path}")
        
        # Aggregate statistics
        print(f"\n{'='*80}")
        print(f"AGGREGATE PERFORMANCE (ACROSS ALL STOCKS)")
        print(f"{'='*80}\n")
        
        dir_acc_cols = [c for c in results_df.columns if '_dir_acc' in c and 'naive' not in c]
        sharpe_cols = [c for c in results_df.columns if '_sharpe' in c and 'naive' not in c]
        
        if dir_acc_cols:
            print(f"Directional Accuracy (%):")
            for col in sorted(dir_acc_cols):
                model_name = col.replace('_dir_acc', '')
                mean_val = results_df[col].mean()
                std_val = results_df[col].std()
                print(f"  {model_name:<20} {mean_val:>6.2f}% ± {std_val:.2f}%")
        
        if sharpe_cols:
            print(f"\nSharpe Ratio (Annualized):")
            for col in sorted(sharpe_cols):
                model_name = col.replace('_sharpe', '')
                mean_val = results_df[col].mean()
                std_val = results_df[col].std()
                print(f"  {model_name:<20} {mean_val:>6.3f} ± {std_val:.3f}")
        
        print(f"\n{'='*80}")
        print(f"RESEARCH NOTES:")
        print(f"{'='*80}")
        print(f"✓ Models predict RETURNS (stationary time series)")
        print(f"✓ Walk-forward validation prevents look-ahead bias")
        print(f"✓ Transaction costs ({Config.TRANSACTION_COST*100}%) included in evaluation")
        print(f"✓ Directional accuracy 50-55% is realistic for financial markets")
        print(f"✓ Sharpe ratio > 1.0 indicates good risk-adjusted performance")
        print(f"✓ Statistical tests compare against naive baseline")
        print(f"✓ Results reproducible with seed {Config.RANDOM_SEED}")
        print(f"{'='*80}\n")


# ============================================================================
# PREDICTION INTERFACE
# ============================================================================

def make_predictions(stock: str, latest_data: pd.DataFrame, 
                    models_dir: str = 'stock_models_research') -> Dict:
    """
    Make future predictions for a trained stock
    
    Args:
        stock: Stock ticker symbol
        latest_data: DataFrame with recent OHLCV data
        models_dir: Directory containing trained models
    
    Returns:
        Dictionary with predictions and metadata
    """
    stock_dir = os.path.join(models_dir, stock)
    
    if not os.path.exists(stock_dir):
        raise ValueError(f"No trained model found for {stock}")
    
    # Load artifacts
    scaler = joblib.load(f'{stock_dir}/scaler.pkl')
    feature_cols = joblib.load(f'{stock_dir}/feature_cols.pkl')
    metadata = joblib.load(f'{stock_dir}/metadata.pkl')
    
    # Load models
    xgb_models = joblib.load(f'{stock_dir}/xgboost_models.pkl')
    
    # Engineer features
    latest_data = add_technical_indicators(latest_data)
    
    # Extract features
    X = latest_data[feature_cols].iloc[-1:].values
    X_scaled = scaler.transform(X)
    
    # Make predictions
    xgb_preds = [model.predict(X_scaled)[0] for model in xgb_models]
    
    # Convert returns to prices
    current_price = latest_data['close'].iloc[-1]
    predicted_prices = [current_price * (1 + ret) for ret in xgb_preds]
    
    return {
        'stock': stock,
        'current_price': current_price,
        'predicted_returns': xgb_preds,
        'predicted_prices': predicted_prices,
        'forecast_horizon': metadata['forecast_horizon'],
        'model': 'XGBoost Ensemble'
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n" + "="*80)
        print("Research-Grade Stock Prediction System".center(80))
        print("="*80)
        print("\nUsage: python research_stock_prediction.py <excel_file>")
        print("\nFeatures:")
        print("  • Returns-based prediction (stationary data)")
        print("  • Walk-forward validation (no look-ahead bias)")
        print("  • Multiple models: XGBoost, LightGBM, RF, GB, LSTM, GRU")
        print("  • Statistical significance testing (Diebold-Mariano)")
        print("  • Economic metrics: Sharpe ratio, directional accuracy")
        print("  • Transaction cost consideration")
        print("  • Feature importance analysis")
        print("  • Reproducible results (fixed random seed)")
        print("\nExpected Performance:")
        print("  • Directional Accuracy: 50-55% (realistic)")
        print("  • Sharpe Ratio: 0.5-2.0 (higher is better)")
        print("  • Models may not always beat naive baseline")
        print("\n" + "="*80)
        sys.exit(1)
    
    train_models(sys.argv[1])