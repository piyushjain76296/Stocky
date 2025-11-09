"""
Train separate models for each stock with improved accuracy
Includes ensemble model combining best 4 models
"""

import pandas as pd
import numpy as np
import os
import joblib
from preprocessing import add_technical_indicators, scale_data, prepare_sequences
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def train_ml_model(model_type, X_train_flat, y_train, X_test_flat, y_test):
    """Train traditional ML models with optimized parameters"""
    if model_type == 'linear_regression':
        model = LinearRegression()
    elif model_type == 'random_forest':
        model = RandomForestRegressor(
            n_estimators=200,  # Increased from 50
            max_depth=15,      # Increased from 10
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
    elif model_type == 'xgboost':
        model = xgb.XGBRegressor(
            n_estimators=200,   # Increased from 100
            learning_rate=0.05, # Reduced for better learning
            max_depth=7,        # Increased from 5
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            random_state=42
        )
    
    model.fit(X_train_flat, y_train)
    
    train_pred = model.predict(X_train_flat)
    test_pred = model.predict(X_test_flat)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    test_r2 = r2_score(y_test, test_pred)
    
    return model, {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'test_r2': test_r2
    }

def train_dl_model(model_type, X_train, y_train, X_test, y_test, epochs=50):
    """Train deep learning models with improved architecture"""
    model = Sequential()
    
    if model_type == 'lstm':
        # Bidirectional LSTM for better pattern recognition
        model.add(Bidirectional(LSTM(128, return_sequences=True), 
                               input_shape=(X_train.shape[1], X_train.shape[2])))
        model.add(Dropout(0.3))
        model.add(Bidirectional(LSTM(64, return_sequences=True)))
        model.add(Dropout(0.3))
        model.add(LSTM(32))
        model.add(Dropout(0.2))
    else:  # GRU
        model.add(Bidirectional(GRU(128, return_sequences=True),
                               input_shape=(X_train.shape[1], X_train.shape[2])))
        model.add(Dropout(0.3))
        model.add(Bidirectional(GRU(64, return_sequences=True)))
        model.add(Dropout(0.3))
        model.add(GRU(32))
        model.add(Dropout(0.2))
    
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1))
    
    # Use Adam optimizer with custom learning rate
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-7)
    
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    
    train_pred = model.predict(X_train, verbose=0).flatten()
    test_pred = model.predict(X_test, verbose=0).flatten()
    
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    test_r2 = r2_score(y_test, test_pred)
    
    return model, {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'test_r2': test_r2
    }

def calculate_ensemble_weights(metrics_dict):
    """
    Calculate weighted average weights based on model performance
    Lower RMSE = higher weight
    """
    # Get RMSE values for the 4 models
    models = ['random_forest', 'xgboost', 'lstm', 'gru']
    rmse_values = {}
    
    for model in models:
        if model in metrics_dict:
            rmse_values[model] = metrics_dict[model]['test_rmse']
    
    # Convert RMSE to accuracy weights (inverse of RMSE)
    # Add small epsilon to avoid division by zero
    epsilon = 1e-10
    inverse_rmse = {k: 1.0 / (v + epsilon) for k, v in rmse_values.items()}
    
    # Normalize to get weights that sum to 1
    total = sum(inverse_rmse.values())
    weights = {k: v / total for k, v in inverse_rmse.items()}
    
    return weights

def train_stock_models(data_path, output_dir='stock_models'):
    """Train all models for each stock including ensemble"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_excel(data_path)
    
    if 'tradingsymbol' not in df.columns:
        print("Error: No 'tradingsymbol' column found!")
        return
    
    stocks = df['tradingsymbol'].unique()
    print(f"Found {len(stocks)} unique stocks: {list(stocks)}")
    
    results = {}
    
    for stock in stocks:
        print(f"\n{'='*70}")
        print(f"Training models for: {stock}")
        print('='*70)
        
        try:
            stock_df = df[df['tradingsymbol'] == stock].copy()
            
            if len(stock_df) < 150:  # Increased requirement for better training
                print(f"⚠️  Skipping {stock}: Only {len(stock_df)} rows (need at least 150)")
                continue
            
            # Prepare data
            stock_df = stock_df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
            stock_df['date'] = pd.to_datetime(stock_df['date'])
            stock_df = stock_df.sort_values('date')
            stock_df.set_index('date', inplace=True)
            
            print(f"  Adding technical indicators...")
            stock_df = add_technical_indicators(stock_df)
            stock_df = stock_df.dropna()
            
            if len(stock_df) < 80:
                print(f"⚠️  Skipping {stock}: After processing only {len(stock_df)} rows")
                continue
            
            feature_cols = list(stock_df.columns)
            
            # Split data (80-20)
            split_idx = int(len(stock_df) * 0.8)
            train_df = stock_df[:split_idx]
            test_df = stock_df[split_idx:]
            
            print(f"  Train: {len(train_df)} rows, Test: {len(test_df)} rows, Features: {len(feature_cols)}")
            
            # Scale data
            scaler = MinMaxScaler()
            train_scaled = scaler.fit_transform(train_df[feature_cols])
            test_scaled = scaler.transform(test_df[feature_cols])
            
            # Prepare sequences for DL
            seq_length = 60
            X_train, y_train = prepare_sequences(train_scaled, seq_length)
            X_test, y_test = prepare_sequences(test_scaled, seq_length)
            
            # Flatten for ML
            X_train_flat = X_train.reshape(X_train.shape[0], -1)
            X_test_flat = X_test.reshape(X_test.shape[0], -1)
            
            print(f"  Training all 5 models...")
            
            all_metrics = {}
            
            # Train ML Models
            print(f"    [1/5] Linear Regression...")
            lr_model, lr_metrics = train_ml_model('linear_regression', X_train_flat, y_train, X_test_flat, y_test)
            all_metrics['linear_regression'] = lr_metrics
            
            print(f"    [2/5] Random Forest...")
            rf_model, rf_metrics = train_ml_model('random_forest', X_train_flat, y_train, X_test_flat, y_test)
            all_metrics['random_forest'] = rf_metrics
            
            print(f"    [3/5] XGBoost...")
            xgb_model, xgb_metrics = train_ml_model('xgboost', X_train_flat, y_train, X_test_flat, y_test)
            all_metrics['xgboost'] = xgb_metrics
            
            # Train DL Models
            print(f"    [4/5] LSTM (Bidirectional)...")
            lstm_model, lstm_metrics = train_dl_model('lstm', X_train, y_train, X_test, y_test, epochs=50)
            all_metrics['lstm'] = lstm_metrics
            
            print(f"    [5/5] GRU (Bidirectional)...")
            gru_model, gru_metrics = train_dl_model('gru', X_train, y_train, X_test, y_test, epochs=50)
            all_metrics['gru'] = gru_metrics
            
            # Calculate ensemble weights
            print(f"  Calculating ensemble weights...")
            ensemble_weights = calculate_ensemble_weights(all_metrics)
            
            # Test ensemble on test set
            print(f"  Testing ensemble model...")
            # Get predictions from all 4 models
            rf_test_pred = rf_model.predict(X_test_flat)
            xgb_test_pred = xgb_model.predict(X_test_flat)
            lstm_test_pred = lstm_model.predict(X_test, verbose=0).flatten()
            gru_test_pred = gru_model.predict(X_test, verbose=0).flatten()
            
            # Weighted ensemble prediction
            ensemble_pred = (
                ensemble_weights['random_forest'] * rf_test_pred +
                ensemble_weights['xgboost'] * xgb_test_pred +
                ensemble_weights['lstm'] * lstm_test_pred +
                ensemble_weights['gru'] * gru_test_pred
            )
            
            ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
            ensemble_mae = mean_absolute_error(y_test, ensemble_pred)
            ensemble_r2 = r2_score(y_test, ensemble_pred)
            
            all_metrics['ensemble'] = {
                'test_rmse': ensemble_rmse,
                'test_mae': ensemble_mae,
                'test_r2': ensemble_r2,
                'weights': ensemble_weights
            }
            
            # Save all models
            stock_dir = os.path.join(output_dir, stock)
            os.makedirs(stock_dir, exist_ok=True)
            
            joblib.dump(lr_model, f'{stock_dir}/linear_regression_model.pkl')
            joblib.dump(rf_model, f'{stock_dir}/random_forest_model.pkl')
            joblib.dump(xgb_model, f'{stock_dir}/xgboost_model.pkl')
            lstm_model.save(f'{stock_dir}/lstm_model.keras')
            gru_model.save(f'{stock_dir}/gru_model.keras')
            
            joblib.dump(scaler, f'{stock_dir}/scaler.pkl')
            joblib.dump(feature_cols, f'{stock_dir}/feature_cols.pkl')
            joblib.dump(ensemble_weights, f'{stock_dir}/ensemble_weights.pkl')
            
            # Save metadata
            metadata = {
                'stock': stock,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'features': len(feature_cols),
                'metrics': all_metrics,
                'last_date': stock_df.index[-1].strftime('%Y-%m-%d'),
                'last_close': float(stock_df.iloc[-1]['close'])
            }
            joblib.dump(metadata, f'{stock_dir}/metadata.pkl')
            
            # Store results
            results[stock] = {
                'lr_rmse': lr_metrics['test_rmse'],
                'rf_rmse': rf_metrics['test_rmse'],
                'xgb_rmse': xgb_metrics['test_rmse'],
                'lstm_rmse': lstm_metrics['test_rmse'],
                'gru_rmse': gru_metrics['test_rmse'],
                'ensemble_rmse': ensemble_rmse
            }
            
            print(f"\n  ✓ {stock} - Training Complete!")
            print(f"    {'Model':<20} {'Test RMSE':<12} {'Test R²':<10}")
            print(f"    {'-'*45}")
            print(f"    {'Linear Regression':<20} {lr_metrics['test_rmse']:<12.4f} {lr_metrics['test_r2']:<10.4f}")
            print(f"    {'Random Forest':<20} {rf_metrics['test_rmse']:<12.4f} {rf_metrics['test_r2']:<10.4f}")
            print(f"    {'XGBoost':<20} {xgb_metrics['test_rmse']:<12.4f} {xgb_metrics['test_r2']:<10.4f}")
            print(f"    {'LSTM':<20} {lstm_metrics['test_rmse']:<12.4f} {lstm_metrics['test_r2']:<10.4f}")
            print(f"    {'GRU':<20} {gru_metrics['test_rmse']:<12.4f} {gru_metrics['test_r2']:<10.4f}")
            print(f"    {'─'*45}")
            print(f"    {'ENSEMBLE (Weighted)':<20} {ensemble_rmse:<12.4f} {ensemble_r2:<10.4f} ⭐")
            print(f"\n    Ensemble Weights:")
            for model, weight in ensemble_weights.items():
                print(f"      {model:<15}: {weight:.4f} ({weight*100:.1f}%)")
            
        except Exception as e:
            print(f"  ✗ Error training {stock}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"{'Stock':<15} {'Best Single':<12} {'Ensemble':<12} {'Improvement':<12}")
    print("-"*70)
    for stock, metrics in results.items():
        best_single = min(metrics['rf_rmse'], metrics['xgb_rmse'], 
                         metrics['lstm_rmse'], metrics['gru_rmse'])
        ensemble = metrics['ensemble_rmse']
        improvement = ((best_single - ensemble) / best_single) * 100
        print(f"{stock:<15} {best_single:<12.4f} {ensemble:<12.4f} {improvement:>10.2f}%")
    
    print(f"\n✓ Successfully trained models for {len(results)} stocks")
    print(f"✓ All models saved in: {output_dir}/")
    print(f"\n⭐ Ensemble model combines: Random Forest, XGBoost, LSTM, GRU")
    print(f"   Weighted by inverse RMSE for optimal predictions")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python train_individual_stocks.py <path_to_excel>")
        print("Example: python train_individual_stocks.py ../data/equity_day_2025-10-22.xlsx")
        sys.exit(1)
    
    train_stock_models(sys.argv[1])