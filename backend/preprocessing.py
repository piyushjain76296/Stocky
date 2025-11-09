import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import ta

def load_and_preprocess_data(file_path):
    """Load and preprocess stock data from Excel"""
    df = pd.read_excel(file_path)
    
    # Drop unnecessary columns
    columns_to_drop = ['time', 'tradingsymbol']  # Drop time and symbol columns
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    
    # Convert date column to datetime
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df.set_index('date', inplace=True)
    
    # Keep only OHLCV columns
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    df = df[required_cols]
    
    # Remove any rows with missing values
    df = df.dropna()
    
    return df

def add_technical_indicators(df):
    """Add technical indicators as features"""
    # Make a copy to avoid warnings
    df = df.copy()
    
    # Simple Moving Averages
    df['SMA_10'] = df['close'].rolling(window=10).mean()
    df['SMA_20'] = df['close'].rolling(window=20).mean()
    df['SMA_50'] = df['close'].rolling(window=50).mean()
    
    # Exponential Moving Averages
    df['EMA_10'] = df['close'].ewm(span=10, adjust=False).mean()
    df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
    
    # RSI (Relative Strength Index)
    df['RSI'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    
    # MACD
    macd = ta.trend.MACD(df['close'])
    df['MACD'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_diff'] = macd.macd_diff()
    
    # Bollinger Bands
    bollinger = ta.volatility.BollingerBands(df['close'])
    df['BB_high'] = bollinger.bollinger_hband()
    df['BB_low'] = bollinger.bollinger_lband()
    df['BB_mid'] = bollinger.bollinger_mavg()
    
    # Average True Range (ATR)
    df['ATR'] = ta.volatility.AverageTrueRange(
        df['high'], df['low'], df['close']
    ).average_true_range()
    
    # Volume indicators
    df['Volume_SMA'] = df['volume'].rolling(window=20).mean()
    df['Volume_ratio'] = df['volume'] / df['Volume_SMA']
    
    # Price changes
    df['Price_change'] = df['close'].pct_change()
    df['High_low_ratio'] = df['high'] / df['low']
    
    # Lag features
    for i in [1, 2, 3, 5, 7]:
        df[f'Close_lag_{i}'] = df['close'].shift(i)
        df[f'Volume_lag_{i}'] = df['volume'].shift(i)
    
    # Drop rows with NaN values created by indicators
    df = df.dropna()
    
    return df

def prepare_sequences(data, seq_length=60):
    """Prepare sequences for LSTM/GRU models"""
    X, y = [], []
    
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i, 0])  # Predicting 'close' price
    
    return np.array(X), np.array(y)

def scale_data(df, feature_cols):
    """Scale features using MinMaxScaler"""
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[feature_cols])
    
    return scaled_data, scaler

def split_data(df, train_ratio=0.8):
    """Split data into train and test sets"""
    split_idx = int(len(df) * train_ratio)
    train_data = df[:split_idx]
    test_data = df[split_idx:]
    
    return train_data, test_data

# Main preprocessing pipeline
def preprocess_pipeline(file_path, seq_length=60):
    """Complete preprocessing pipeline"""
    # Load data
    df = load_and_preprocess_data(file_path)
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Define feature columns (exclude non-numeric and target column name conflicts)
    # We want all numeric columns for features
    feature_cols = [col for col in df.columns if col not in ['date', 'time', 'tradingsymbol']]
    
    # Ensure all feature columns are numeric
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    
    # Drop any rows with NaN after conversion
    df = df.dropna()
    
    # Split data
    train_df, test_df = split_data(df)
    
    # Scale data
    train_scaled, scaler = scale_data(train_df, feature_cols)
    test_scaled = scaler.transform(test_df[feature_cols])
    
    # Prepare sequences for deep learning
    X_train, y_train = prepare_sequences(train_scaled, seq_length)
    X_test, y_test = prepare_sequences(test_scaled, seq_length)
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'train_df': train_df,
        'test_df': test_df,
        'scaler': scaler,
        'feature_cols': feature_cols
    }