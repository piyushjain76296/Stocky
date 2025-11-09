import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import joblib

class StockPredictionModels:
    def __init__(self):
        self.models = {}
    
    # ===== Traditional ML Models =====
    def train_linear_regression(self, X_train, y_train, X_test, y_test):
        """Train Linear Regression model"""
        # Flatten sequences for traditional ML
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        model = LinearRegression()
        model.fit(X_train_flat, y_train)
        
        train_pred = model.predict(X_train_flat)
        test_pred = model.predict(X_test_flat)
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['linear_regression'] = model
        return model, metrics
    
    def train_random_forest(self, X_train, y_train, X_test, y_test):
        """Train Random Forest model"""
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_flat, y_train)
        
        train_pred = model.predict(X_train_flat)
        test_pred = model.predict(X_test_flat)
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['random_forest'] = model
        return model, metrics
    
    def train_xgboost(self, X_train, y_train, X_test, y_test):
        """Train XGBoost model"""
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        model = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        model.fit(X_train_flat, y_train)
        
        train_pred = model.predict(X_train_flat)
        test_pred = model.predict(X_test_flat)
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['xgboost'] = model
        return model, metrics
    
    # ===== Deep Learning Models =====
    def train_lstm(self, X_train, y_train, X_test, y_test, epochs=50):
        """Train LSTM model"""
        model = Sequential([
            LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dropout(0.2),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        train_pred = model.predict(X_train).flatten()
        test_pred = model.predict(X_test).flatten()
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['lstm'] = model
        return model, metrics, history
    
    def train_gru(self, X_train, y_train, X_test, y_test, epochs=50):
        """Train GRU model"""
        model = Sequential([
            GRU(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
            Dropout(0.2),
            GRU(64, return_sequences=True),
            Dropout(0.2),
            GRU(32),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        train_pred = model.predict(X_train).flatten()
        test_pred = model.predict(X_test).flatten()
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['gru'] = model
        return model, metrics, history
    
    # ===== Hybrid Model =====
    def train_hybrid_lstm_attention(self, X_train, y_train, X_test, y_test, epochs=50):
        """Train LSTM with Attention mechanism"""
        from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization
        
        inputs = keras.Input(shape=(X_train.shape[1], X_train.shape[2]))
        
        # LSTM layers
        lstm_out = LSTM(128, return_sequences=True)(inputs)
        lstm_out = Dropout(0.2)(lstm_out)
        
        # Multi-head attention
        attention_out = MultiHeadAttention(num_heads=4, key_dim=32)(lstm_out, lstm_out)
        attention_out = LayerNormalization()(attention_out + lstm_out)
        
        # More LSTM
        lstm_out2 = LSTM(64)(attention_out)
        lstm_out2 = Dropout(0.2)(lstm_out2)
        
        # Dense layers
        dense_out = Dense(32, activation='relu')(lstm_out2)
        output = Dense(1)(dense_out)
        
        model = keras.Model(inputs=inputs, outputs=output)
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        train_pred = model.predict(X_train).flatten()
        test_pred = model.predict(X_test).flatten()
        
        metrics = self.calculate_metrics(y_train, train_pred, y_test, test_pred)
        
        self.models['lstm_attention'] = model
        return model, metrics, history
    
    # ===== Metrics Calculation =====
    def calculate_metrics(self, y_train, train_pred, y_test, test_pred):
        """Calculate performance metrics"""
        metrics = {
            'train': {
                'rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
                'mae': mean_absolute_error(y_train, train_pred),
                'mape': np.mean(np.abs((y_train - train_pred) / y_train)) * 100,
                'r2': r2_score(y_train, train_pred)
            },
            'test': {
                'rmse': np.sqrt(mean_squared_error(y_test, test_pred)),
                'mae': mean_absolute_error(y_test, test_pred),
                'mape': np.mean(np.abs((y_test - test_pred) / y_test)) * 100,
                'r2': r2_score(y_test, test_pred)
            }
        }
        return metrics
    
    # ===== Save/Load Models =====
    def save_models(self, save_dir='models'):
        """Save all trained models"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for name, model in self.models.items():
            if 'lstm' in name or 'gru' in name:
                model.save(f'{save_dir}/{name}_model.h5')
            else:
                joblib.dump(model, f'{save_dir}/{name}_model.pkl')
    
    def load_models(self, save_dir='models'):
        """Load saved models"""
        import os
        
        for filename in os.listdir(save_dir):
            if filename.endswith('.h5'):
                name = filename.replace('_model.h5', '')
                self.models[name] = keras.models.load_model(f'{save_dir}/{filename}')
            elif filename.endswith('.pkl'):
                name = filename.replace('_model.pkl', '')
                self.models[name] = joblib.load(f'{save_dir}/{filename}')

# Main training function
def train_all_models(data_dict):
    """Train all models and return results"""
    trainer = StockPredictionModels()
    results = {}
    
    X_train = data_dict['X_train']
    y_train = data_dict['y_train']
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']
    
    print("Training Linear Regression...")
    lr_model, lr_metrics = trainer.train_linear_regression(X_train, y_train, X_test, y_test)
    results['linear_regression'] = lr_metrics
    
    print("\nTraining Random Forest...")
    rf_model, rf_metrics = trainer.train_random_forest(X_train, y_train, X_test, y_test)
    results['random_forest'] = rf_metrics
    
    print("\nTraining XGBoost...")
    xgb_model, xgb_metrics = trainer.train_xgboost(X_train, y_train, X_test, y_test)
    results['xgboost'] = xgb_metrics
    
    print("\nTraining LSTM...")
    lstm_model, lstm_metrics, lstm_history = trainer.train_lstm(X_train, y_train, X_test, y_test)
    results['lstm'] = lstm_metrics
    
    print("\nTraining GRU...")
    gru_model, gru_metrics, gru_history = trainer.train_gru(X_train, y_train, X_test, y_test)
    results['gru'] = gru_metrics
    
    # Save all models
    trainer.save_models()
    
    return trainer, results