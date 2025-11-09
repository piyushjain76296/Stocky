"""
Flask API for DREF Stock Price Prediction
Provides endpoints for predictions using trained models with proper file handling
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime, timedelta
import traceback
from tensorflow.keras.models import load_model
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

MODELS_DIR = Path("saved_models")
DATA_FILE = Path("equity_day_2025-10-22.xlsx")  # Default data file

class PredictionService:
    """Service for loading models and making predictions"""
    
    def __init__(self):
        self.loaded_models = {}
        self.stock_data_cache = {}
    
    def load_model_for_stock(self, stock_symbol):
        """Load model and metadata for a stock"""
        if stock_symbol in self.loaded_models:
            return self.loaded_models[stock_symbol]
        
        model_dir = MODELS_DIR / stock_symbol
        latest_file = model_dir / "latest.json"
        
        if not latest_file.exists():
            raise ValueError(f"No models found for {stock_symbol}")
        
        with open(latest_file, 'r') as f:
            latest_info = json.load(f)
            timestamp = latest_info['timestamp']
        
        # Load metadata
        with open(model_dir / f"metadata_{timestamp}.json", 'r') as f:
            metadata = json.load(f)
        
        # Load models
        models = {
            'lstm': load_model(model_dir / f"lstm_model_{timestamp}.h5"),
            'gru': load_model(model_dir / f"gru_model_{timestamp}.h5"),
            'rf': joblib.load(model_dir / f"rf_model_{timestamp}.pkl"),
            'gb': joblib.load(model_dir / f"gb_model_{timestamp}.pkl"),
            'xgb': joblib.load(model_dir / f"xgb_model_{timestamp}.pkl"),
            'scaler_X': joblib.load(model_dir / f"scaler_X_{timestamp}.pkl"),
            'metadata': metadata
        }
        
        self.loaded_models[stock_symbol] = models
        return models
    
    def load_stock_data(self, stock_symbol):
        """Load historical data for a stock"""
        if stock_symbol in self.stock_data_cache:
            return self.stock_data_cache[stock_symbol]
        
        if not DATA_FILE.exists():
            raise ValueError(f"Data file not found: {DATA_FILE}")
        
        df = pd.read_excel(DATA_FILE)
        df = df[df['tradingsymbol'] == stock_symbol].copy()
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        if len(df) < 100:
            raise ValueError(f"Insufficient data for {stock_symbol}")
        
        self.stock_data_cache[stock_symbol] = df
        return df
    
    def compute_indicators(self, df):
        """Compute technical indicators for a dataframe"""
        df = df.copy()
        
        # Price-based features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['high_low_pct'] = (df['high'] - df['low']) / df['close']
        df['open_close_pct'] = (df['close'] - df['open']) / df['open']
        
        # Moving averages
        for window in [5, 10, 20, 50]:
            sma = df['close'].rolling(window=window, min_periods=1).mean()
            df[f'price_to_sma_{window}'] = (df['close'] / sma) - 1
        
        # EMAs
        for span in [12, 26]:
            ema = df['close'].ewm(span=span, adjust=False, min_periods=1).mean()
            df[f'price_to_ema_{span}'] = (df['close'] / ema) - 1
        
        # RSI
        delta = df['close'].diff()
        gain = delta.clip(lower=0).rolling(window=14, min_periods=1).mean()
        loss = -delta.clip(upper=0).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        df['RSI'] = 100 - (100 / (1 + rs))
        df['RSI_normalized'] = (df['RSI'] - 50) / 50
        
        # MACD
        ema12 = df['close'].ewm(span=12, adjust=False, min_periods=1).mean()
        ema26 = df['close'].ewm(span=26, adjust=False, min_periods=1).mean()
        df['MACD'] = (ema12 - ema26) / df['close']
        df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False, min_periods=1).mean()
        df['MACD_diff'] = df['MACD'] - df['MACD_signal']
        
        # Bollinger Bands
        sma20 = df['close'].rolling(window=20, min_periods=1).mean()
        std20 = df['close'].rolling(window=20, min_periods=1).std()
        df['BB_upper'] = sma20 + (std20 * 2)
        df['BB_lower'] = sma20 - (std20 * 2)
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / sma20
        df['BB_position'] = (df['close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower'] + 1e-10)
        
        # Volume
        vol_sma20 = df['volume'].rolling(window=20, min_periods=1).mean()
        df['volume_ratio'] = df['volume'] / (vol_sma20 + 1e-10)
        df['volume_ratio_log'] = np.log1p(df['volume_ratio'])
        
        # Momentum
        df['momentum_5'] = df['close'].pct_change(5)
        df['momentum_10'] = df['close'].pct_change(10)
        df['momentum_20'] = df['close'].pct_change(20)
        
        # Volatility
        df['volatility_10'] = df['returns'].rolling(window=10, min_periods=1).std()
        df['volatility_20'] = df['returns'].rolling(window=20, min_periods=1).std()
        
        # Lag features
        for lag in [1, 2, 3, 5, 10]:
            df[f'return_lag_{lag}'] = df['returns'].shift(lag)
            df[f'volume_ratio_lag_{lag}'] = df['volume_ratio'].shift(lag)
        
        # Clean
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        return df
    
    def predict_next_days(self, stock_symbol, days=7):
        """Predict next N days iteratively"""
        models = self.load_model_for_stock(stock_symbol)
        df = self.load_stock_data(stock_symbol)
        
        # Compute indicators
        df = self.compute_indicators(df)
        
        # Feature columns (same as training)
        exclude_cols = ['date', 'tradingsymbol', 'instrument_token', 'segment', 
                       'time', 'timestamp', 'exchange', 'series',
                       'open', 'high', 'low', 'close', 'volume',
                       'RSI', 'BB_upper', 'BB_lower']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        predictions = []
        current_df = df.copy()
        last_date = current_df['date'].iloc[-1]
        last_price = current_df['close'].iloc[-1]
        
        for day in range(days):
            # Get latest features
            latest_features = current_df[feature_cols].iloc[-1:].values
            latest_features = models['scaler_X'].transform(latest_features)
            latest_features = np.nan_to_num(latest_features, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Predict with tree models
            pred_rf = models['rf'].predict(latest_features)[0]
            pred_gb = models['gb'].predict(latest_features)[0]
            pred_xgb = models['xgb'].predict(latest_features)[0]
            
            # LSTM/GRU predictions (need sequences)
            seq_length = 20
            if len(current_df) >= seq_length:
                seq_features = current_df[feature_cols].iloc[-seq_length:].values
                seq_features = models['scaler_X'].transform(seq_features)
                seq_features = np.nan_to_num(seq_features, nan=0.0, posinf=1.0, neginf=-1.0)
                seq_features = seq_features.reshape(1, seq_length, -1)
                
                pred_lstm = models['lstm'].predict(seq_features, verbose=0)[0][0]
                pred_gru = models['gru'].predict(seq_features, verbose=0)[0][0]
            else:
                pred_lstm = (pred_rf + pred_gb + pred_xgb) / 3
                pred_gru = (pred_rf + pred_gb + pred_xgb) / 3
            
            # Ensemble prediction (return)
            pred_return = (pred_rf + pred_gb + pred_xgb + pred_lstm + pred_gru) / 5.0
            
            # Convert to price
            pred_price = last_price * (1 + pred_return)
            
            # Confidence bounds
            pred_array = np.array([pred_rf, pred_gb, pred_xgb, pred_lstm, pred_gru])
            lower_return = np.min(pred_array)
            upper_return = np.max(pred_array)
            lower_price = last_price * (1 + lower_return)
            upper_price = last_price * (1 + upper_return)
            
            # Next date (skip weekends)
            next_date = last_date + timedelta(days=1)
            while next_date.weekday() >= 5:
                next_date += timedelta(days=1)
            
            # Calculate change
            price_change = pred_price - last_price
            change_percent = (price_change / last_price) * 100
            
            predictions.append({
                'date': next_date.strftime('%Y-%m-%d'),
                'predicted_price': round(float(pred_price), 2),
                'change': round(float(price_change), 2),
                'change_percent': round(float(change_percent), 2),
                'lower_bound': round(float(lower_price), 2),
                'upper_bound': round(float(upper_price), 2),
            })
            
            # Create synthetic next row for iterative prediction
            estimated_volatility = current_df['volatility_10'].iloc[-1]
            estimated_range = pred_price * estimated_volatility * 2
            
            new_row = {
                'date': next_date,
                'open': pred_price,
                'high': pred_price + estimated_range / 2,
                'low': pred_price - estimated_range / 2,
                'close': pred_price,
                'volume': current_df['volume'].iloc[-20:].mean()
            }
            
            new_df = pd.DataFrame([new_row])
            current_df = pd.concat([current_df, new_df], ignore_index=True)
            current_df = self.compute_indicators(current_df)
            
            last_date = next_date
            last_price = pred_price
        
        return predictions

# Initialize service
prediction_service = PredictionService()

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

@app.route('/api/stocks', methods=['GET'])
def get_available_stocks():
    """Get list of available stocks with trained models"""
    try:
        stocks = []
        if MODELS_DIR.exists():
            for stock_dir in MODELS_DIR.iterdir():
                if stock_dir.is_dir() and (stock_dir / "latest.json").exists():
                    stock_symbol = stock_dir.name
                    
                    # Try to get last price and date
                    try:
                        df = prediction_service.load_stock_data(stock_symbol)
                        last_close = float(df['close'].iloc[-1])
                        last_date = df['date'].iloc[-1].strftime('%Y-%m-%d')
                        train_samples = len(df)
                    except:
                        last_close = None
                        last_date = None
                        train_samples = None
                    
                    stocks.append({
                        'symbol': stock_symbol,
                        'last_close': last_close,
                        'last_date': last_date,
                        'train_samples': train_samples
                    })
        
        return jsonify({
            'success': True,
            'stocks': stocks,
            'count': len(stocks)
        })
    except Exception as e:
        print(f"Error in get_available_stocks: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict/<stock_symbol>', methods=['POST'])
def predict(stock_symbol):
    """
    Predict next N days for a stock
    
    Request body:
    {
        "days": 7  # Optional, default 3
    }
    """
    try:
        data = request.get_json() or {}
        days = data.get('days', 3)
        
        if days < 1 or days > 7:
            return jsonify({'success': False, 'error': 'days must be between 1 and 7'}), 400
        
        # Load stock data
        df = prediction_service.load_stock_data(stock_symbol)
        last_price = float(df['close'].iloc[-1])
        last_date = df['date'].iloc[-1].strftime('%Y-%m-%d')
        
        # Load model metadata for metrics
        models = prediction_service.load_model_for_stock(stock_symbol)
        metadata = models['metadata']
        
        # Make predictions
        predictions = prediction_service.predict_next_days(stock_symbol, days)
        
        # Calculate average predicted price
        avg_predicted_price = np.mean([p['predicted_price'] for p in predictions])
        avg_change_percent = ((avg_predicted_price - last_price) / last_price) * 100
        
        # Extract ensemble weights (equal weights for now)
        ensemble_weights = {
            'rf': 0.2,
            'gb': 0.2,
            'xgb': 0.2,
            'lstm': 0.2,
            'gru': 0.2
        }
        
        # Get model metrics (if available in metadata)
        model_metrics = {
            'test_rmse': 0.0,
            'test_mae': 0.0,
            'test_r2': 0.0
        }
        
        return jsonify({
            'success': True,
            'symbol': stock_symbol,
            'last_close': last_price,
            'last_date': last_date,
            'forecast_days': days,
            'predictions': predictions,
            'avg_predicted_price': round(float(avg_predicted_price), 2),
            'avg_change_percent': round(float(avg_change_percent), 2),
            'ensemble_weights': ensemble_weights,
            'model_metrics': model_metrics
        })
        
    except Exception as e:
        print(f"Error in predict: {str(e)}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/model/info/<stock_symbol>', methods=['GET'])
def get_model_info(stock_symbol):
    """Get information about a trained model"""
    try:
        model_dir = MODELS_DIR / stock_symbol
        latest_file = model_dir / "latest.json"
        
        if not latest_file.exists():
            return jsonify({'success': False, 'error': f'No model found for {stock_symbol}'}), 404
        
        with open(latest_file, 'r') as f:
            latest_info = json.load(f)
            timestamp = latest_info['timestamp']
        
        with open(model_dir / f"metadata_{timestamp}.json", 'r') as f:
            metadata = json.load(f)
        
        return jsonify({
            'success': True,
            'stock_symbol': stock_symbol,
            'timestamp': timestamp,
            'metadata': metadata
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    print("="*80)
    print("DREF Stock Prediction API")
    print("="*80)
    print(f"Models directory: {MODELS_DIR.absolute()}")
    print(f"Data file: {DATA_FILE.absolute()}")
    print(f"Starting Flask server on http://localhost:5000")
    print("="*80)
    print("\nAvailable endpoints:")
    print("  GET  /api/health                  - Health check")
    print("  GET  /api/stocks                  - List available stocks")
    print("  POST /api/predict/<symbol>        - Predict next N days")
    print("  GET  /api/model/info/<symbol>     - Get model information")
    print("="*80)
    
    app.run(debug=True, host='0.0.0.0', port=5000)