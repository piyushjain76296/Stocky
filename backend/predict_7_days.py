"""
Generate 7-day price predictions for all trained stocks
Predicts from Oct 21-28, 2025
"""

import pandas as pd
import numpy as np
import os
import joblib
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocessing import add_technical_indicators
import warnings
warnings.filterwarnings('ignore')

def inverse_transform_predictions(predictions, scaler, feature_cols):
    """Inverse transform predictions back to original scale"""
    dummy = np.zeros((len(predictions), len(feature_cols)))
    close_idx = feature_cols.index('close')
    dummy[:, close_idx] = predictions
    inversed = scaler.inverse_transform(dummy)
    return inversed[:, close_idx]

def predict_7_days(data_path, models_dir='stock_models', output_file='predictions_oct21_28.csv'):
    """
    Generate 7-day predictions for each stock
    """
    
    print("Loading data...")
    df = pd.read_excel(data_path)
    
    if 'tradingsymbol' not in df.columns:
        print("Error: No 'tradingsymbol' column found!")
        return
    
    stocks = [d for d in os.listdir(models_dir) if os.path.isdir(os.path.join(models_dir, d))]
    print(f"Found {len(stocks)} trained stock models")
    
    all_predictions = []
    
    for stock in stocks:
        print(f"\n{'='*60}")
        print(f"Generating predictions for: {stock}")
        print('='*60)
        
        try:
            stock_dir = os.path.join(models_dir, stock)
            
            # Load models and metadata
            print(f"  Loading models...")
            lr_model = joblib.load(f'{stock_dir}/linear_regression_model.pkl')
            rf_model = joblib.load(f'{stock_dir}/random_forest_model.pkl')
            xgb_model = joblib.load(f'{stock_dir}/xgboost_model.pkl')
            lstm_model = keras.models.load_model(f'{stock_dir}/lstm_model.keras')
            gru_model = keras.models.load_model(f'{stock_dir}/gru_model.keras')
            
            scaler = joblib.load(f'{stock_dir}/scaler.pkl')
            feature_cols = joblib.load(f'{stock_dir}/feature_cols.pkl')
            ensemble_weights = joblib.load(f'{stock_dir}/ensemble_weights.pkl')
            metadata = joblib.load(f'{stock_dir}/metadata.pkl')
            
            # Prepare stock data
            stock_df = df[df['tradingsymbol'] == stock].copy()
            stock_df = stock_df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
            stock_df['date'] = pd.to_datetime(stock_df['date'])
            stock_df = stock_df.sort_values('date')
            stock_df.set_index('date', inplace=True)
            
            # Add technical indicators
            stock_df = add_technical_indicators(stock_df)
            stock_df = stock_df.dropna()
            
            # Use last 60 days for prediction
            seq_length = 60
            if len(stock_df) < seq_length:
                print(f"  ⚠️  Skipping {stock}: Not enough data")
                continue
            
            last_sequence = stock_df[feature_cols].iloc[-seq_length:].values
            
            # Scale the sequence
            last_sequence_scaled = scaler.transform(last_sequence)
            
            predictions_7days = []
            
            # Predict 7 days ahead
            current_sequence = last_sequence_scaled.copy()
            
            for day in range(7):
                # Prepare input
                X_input = current_sequence[-seq_length:].reshape(1, seq_length, len(feature_cols))
                X_input_flat = X_input.reshape(1, -1)
                
                # Get predictions from all models (in scaled space)
                lr_pred = lr_model.predict(X_input_flat)[0]
                rf_pred = rf_model.predict(X_input_flat)[0]
                xgb_pred = xgb_model.predict(X_input_flat)[0]
                lstm_pred = lstm_model.predict(X_input, verbose=0)[0][0]
                gru_pred = gru_model.predict(X_input, verbose=0)[0][0]
                
                # Weighted ensemble prediction (scaled)
                ensemble_pred_scaled = (
                    ensemble_weights['random_forest'] * rf_pred +
                    ensemble_weights['xgboost'] * xgb_pred +
                    ensemble_weights['lstm'] * lstm_pred +
                    ensemble_weights['gru'] * gru_pred
                )
                
                # Inverse transform all predictions
                lr_price = inverse_transform_predictions(np.array([lr_pred]), scaler, feature_cols)[0]
                rf_price = inverse_transform_predictions(np.array([rf_pred]), scaler, feature_cols)[0]
                xgb_price = inverse_transform_predictions(np.array([xgb_pred]), scaler, feature_cols)[0]
                lstm_price = inverse_transform_predictions(np.array([lstm_pred]), scaler, feature_cols)[0]
                gru_price = inverse_transform_predictions(np.array([gru_pred]), scaler, feature_cols)[0]
                ensemble_price = inverse_transform_predictions(np.array([ensemble_pred_scaled]), scaler, feature_cols)[0]
                
                # Store predictions
                predictions_7days.append({
                    'day': day + 1,
                    'lr': lr_price,
                    'rf': rf_price,
                    'xgb': xgb_price,
                    'lstm': lstm_price,
                    'gru': gru_price,
                    'ensemble': ensemble_price
                })
                
                # Update sequence for next prediction
                # Create new row with predicted close price
                new_row = current_sequence[-1].copy()
                close_idx = feature_cols.index('close')
                new_row[close_idx] = ensemble_pred_scaled
                
                # Append and slide window
                current_sequence = np.vstack([current_sequence, new_row])
            
            # Get dates for predictions (Oct 21-28, 2025)
            last_date = stock_df.index[-1]
            prediction_dates = pd.date_range(start='2025-10-21', periods=7, freq='D')
            
            # Create prediction records
            for i, (date, pred) in enumerate(zip(prediction_dates, predictions_7days)):
                all_predictions.append({
                    'Stock': stock,
                    'Date': date.strftime('%Y-%m-%d'),
                    'Day': f'Day {i+1}',
                    'Linear_Regression': round(pred['lr'], 2),
                    'Random_Forest': round(pred['rf'], 2),
                    'XGBoost': round(pred['xgb'], 2),
                    'LSTM': round(pred['lstm'], 2),
                    'GRU': round(pred['gru'], 2),
                    'Ensemble': round(pred['ensemble'], 2),
                    'Last_Known_Close': round(stock_df.iloc[-1]['close'], 2)
                })
            
            print(f"  ✓ Generated 7-day predictions for {stock}")
            print(f"    Last known close: ₹{stock_df.iloc[-1]['close']:.2f}")
            print(f"    Ensemble Day 1: ₹{predictions_7days[0]['ensemble']:.2f}")
            print(f"    Ensemble Day 7: ₹{predictions_7days[6]['ensemble']:.2f}")
            
        except Exception as e:
            print(f"  ✗ Error predicting {stock}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create DataFrame and save
    predictions_df = pd.DataFrame(all_predictions)
    predictions_df.to_csv(output_file, index=False)
    
    # Display summary
    print("\n" + "="*70)
    print("7-DAY PREDICTIONS SUMMARY (Oct 21-28, 2025)")
    print("="*70)
    
    # Group by stock and show day 1 and day 7
    for stock in predictions_df['Stock'].unique():
        stock_pred = predictions_df[predictions_df['Stock'] == stock]
        day1 = stock_pred[stock_pred['Day'] == 'Day 1'].iloc[0]
        day7 = stock_pred[stock_pred['Day'] == 'Day 7'].iloc[0]
        last_close = day1['Last_Known_Close']
        
        change_pct = ((day7['Ensemble'] - last_close) / last_close) * 100
        
        print(f"\n{stock}:")
        print(f"  Last Close: ₹{last_close:.2f}")
        print(f"  Day 1 (Oct 21): ₹{day1['Ensemble']:.2f}")
        print(f"  Day 7 (Oct 28): ₹{day7['Ensemble']:.2f}")
        print(f"  7-day change: {change_pct:+.2f}%")
    
    print(f"\n✓ All predictions saved to: {output_file}")
    
    # Create detailed table for each stock
    print("\n" + "="*70)
    print("DETAILED 7-DAY PREDICTIONS")
    print("="*70)
    
    for stock in predictions_df['Stock'].unique():
        stock_pred = predictions_df[predictions_df['Stock'] == stock]
        print(f"\n{stock}:")
        print(stock_pred[['Date', 'Day', 'LSTM', 'GRU', 'Random_Forest', 'XGBoost', 'Ensemble']].to_string(index=False))

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict_7_days.py <path_to_excel>")
        print("Example: python predict_7_days.py ../data/equity_day_2025-10-22.xlsx")
        sys.exit(1)
    
    predict_7_days(sys.argv[1])