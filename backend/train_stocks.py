"""
Research-Grade Stock Trainer (Stable Across XGBoost Versions)
-------------------------------------------------------------
✅ 5 Base Models: Linear, RF, XGB, LSTM, GRU
✅ Meta Ensemble: Ridge (learned stacking)
✅ Predicts smoothed next-day returns
✅ No data leakage (shifted indicators)
✅ Uses XGBoost core API for all versions
✅ Fast + Robust + Future-safe
✅ Now also reports & saves R²
"""

import os, sys, warnings, traceback
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
xgb.set_config(verbosity=0)

SEED = 42
np.random.seed(SEED)

# ===============================================================
# METRICS
# ===============================================================

def mase(y_true, y_pred, y_naive):
    denom = np.mean(np.abs(y_true - y_naive))
    denom = denom if denom > 1e-12 else 1e-12
    return np.mean(np.abs(y_true - y_pred)) / denom

def directional_accuracy(y_true, y_pred):
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))

def clip_outliers(x, p=0.005):
    lo, hi = np.nanpercentile(x, [100*p, 100*(1-p)])
    return np.clip(x, lo, hi)

# ===============================================================
# FEATURE ENGINEERING
# ===============================================================

def make_features(df):
    d = df.copy()
    d["ret1"] = d["close"].pct_change()

    for k in [1, 2, 3, 5, 10]:
        d[f"ret_lag_{k}"] = d["ret1"].shift(k)
        d[f"close_lag_{k}"] = d["close"].shift(k)

    for w in [5, 10, 20, 50]:
        d[f"sma_{w}"] = d["close"].rolling(w).mean().shift(1)
        d[f"ema_{w}"] = d["close"].ewm(span=w).mean().shift(1)
        d[f"vol_{w}"] = d["ret1"].rolling(w).std().shift(1)

    delta = d["close"].diff()
    gain = delta.mask(delta < 0, 0).rolling(14).mean().shift(1)
    loss = (-delta.mask(delta > 0, 0)).rolling(14).mean().shift(1)
    rs = gain / (loss + 1e-12)
    d["rsi"] = 100 - (100 / (1 + rs))

    ema12 = d["close"].ewm(span=12).mean().shift(1)
    ema26 = d["close"].ewm(span=26).mean().shift(1)
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9).mean().shift(1)
    d["macd_diff"] = d["macd"] - d["macd_signal"]

    sma20 = d["close"].rolling(20).mean().shift(1)
    std20 = d["close"].rolling(20).std().shift(1)
    d["bb_width"] = (2 * std20) / (np.abs(sma20) + 1e-12)
    d["bb_pos"] = (d["close"].shift(1) - (sma20 - 2 * std20)) / ((4 * std20) + 1e-12)

    d["vol_sma_5"] = d["volume"].rolling(5).mean().shift(1)
    d["vol_sma_20"] = d["volume"].rolling(20).mean().shift(1)
    d["vol_ratio"] = d["volume"].shift(1) / (d["vol_sma_20"] + 1e-12)
    d["hl_range"] = (d["high"].shift(1) - d["low"].shift(1)) / (d["low"].shift(1) + 1e-12)
    d["co_diff"] = (d["close"].shift(1) - d["open"].shift(1)) / (d["open"].shift(1) + 1e-12)

    # Target: smoothed next-day return (stationary + less noisy)
    d["target_raw"] = d["ret1"].shift(-1)
    d["target_smooth"] = d["ret1"].rolling(3).mean().shift(-1)
    d["target"] = 0.7 * d["target_raw"] + 0.3 * d["target_smooth"]
    d["naive"] = d["ret1"]

    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    d["target"] = clip_outliers(d["target"].values)

    X = d.drop(columns=["target", "target_raw", "target_smooth", "naive"])
    y = d["target"]
    naive = d["naive"]
    return X, y, naive

# Inference-time features (same indicators, no target columns)
def make_features_inference(df):
    d = df.copy()
    d["ret1"] = d["close"].pct_change()

    for k in [1, 2, 3, 5, 10]:
        d[f"ret_lag_{k}"] = d["ret1"].shift(k)
        d[f"close_lag_{k}"] = d["close"].shift(k)

    for w in [5, 10, 20, 50]:
        d[f"sma_{w}"] = d["close"].rolling(w).mean().shift(1)
        d[f"ema_{w}"] = d["close"].ewm(span=w).mean().shift(1)
        d[f"vol_{w}"] = d["ret1"].rolling(w).std().shift(1)

    delta = d["close"].diff()
    gain = delta.mask(delta < 0, 0).rolling(14).mean().shift(1)
    loss = (-delta.mask(delta > 0, 0)).rolling(14).mean().shift(1)
    rs = gain / (loss + 1e-12)
    d["rsi"] = 100 - (100 / (1 + rs))

    ema12 = d["close"].ewm(span=12).mean().shift(1)
    ema26 = d["close"].ewm(span=26).mean().shift(1)
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9).mean().shift(1)
    d["macd_diff"] = d["macd"] - d["macd_signal"]

    sma20 = d["close"].rolling(20).mean().shift(1)
    std20 = d["close"].rolling(20).std().shift(1)
    d["bb_width"] = (2 * std20) / (np.abs(sma20) + 1e-12)
    d["bb_pos"] = (d["close"].shift(1) - (sma20 - 2 * std20)) / ((4 * std20) + 1e-12)

    d["vol_sma_5"] = d["volume"].rolling(5).mean().shift(1)
    d["vol_sma_20"] = d["volume"].rolling(20).mean().shift(1)
    d["vol_ratio"] = d["volume"].shift(1) / (d["vol_sma_20"] + 1e-12)
    d["hl_range"] = (d["high"].shift(1) - d["low"].shift(1)) / (d["low"].shift(1) + 1e-12)
    d["co_diff"] = (d["close"].shift(1) - d["open"].shift(1)) / (d["open"].shift(1) + 1e-12)

    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    return d

# ===============================================================
# MODEL HELPERS
# ===============================================================

def build_lstm(input_shape):
    model = Sequential([
        Bidirectional(LSTM(96, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        Bidirectional(LSTM(48, return_sequences=False)),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.001), loss="mse")
    return model

def build_gru(input_shape):
    model = Sequential([
        Bidirectional(GRU(96, return_sequences=True), input_shape=input_shape),
        Dropout(0.2),
        Bidirectional(GRU(48, return_sequences=False)),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer=Adam(0.001), loss="mse")
    return model

def prepare_sequences(X_scaled, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X_scaled) - seq_len):
        Xs.append(X_scaled[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs), np.array(ys)

# ===============================================================
# TRAINING ONE STOCK
# ===============================================================

def fit_one_stock(symbol, sdf, out_dir):
    sdf = sdf.sort_values("date").copy()
    sdf.set_index(pd.to_datetime(sdf["date"]), inplace=True)
    sdf = sdf[["open", "high", "low", "close", "volume"]]

    if len(sdf) < 400:
        print(f"⚠️ Skipping {symbol}: insufficient data ({len(sdf)})")
        return None

    X, y, naive = make_features(sdf)
    n = len(X)
    t1, t2 = int(0.7 * n), int(0.85 * n)
    X_train, y_train = X.iloc[:t1], y.iloc[:t1]
    X_meta, y_meta = X.iloc[t1:t2], y.iloc[t1:t2]
    X_test, y_test = X.iloc[t2:], y.iloc[t2:]
    naive_test = naive.iloc[t2:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_meta_s = scaler.transform(X_meta)
    X_test_s = scaler.transform(X_test)

    seq_len = 60
    Xtr_seq, ytr_seq = prepare_sequences(X_train_s, y_train.values, seq_len)
    Xmv_seq, ymv_seq = prepare_sequences(X_meta_s, y_meta.values, seq_len)
    Xte_seq, yte_seq = prepare_sequences(X_test_s, y_test.values, seq_len)

    y_train_f = y_train.values[seq_len:]
    y_meta_f  = y_meta.values[seq_len:]
    y_test_f  = y_test.values[seq_len:]
    Xtr_flat  = Xtr_seq.reshape(Xtr_seq.shape[0], -1)
    Xmv_flat  = Xmv_seq.reshape(Xmv_seq.shape[0], -1)
    Xte_flat  = Xte_seq.reshape(Xte_seq.shape[0], -1)

    # ===============================================================
    # BASE MODELS
    # ===============================================================
    linear = LinearRegression().fit(Xtr_flat, y_train_f)
    rf = RandomForestRegressor(
        n_estimators=120, max_depth=10, random_state=SEED, n_jobs=-1
    ).fit(Xtr_flat, y_train_f)

    # Universal XGBoost training (core API)
    dtrain = xgb.DMatrix(Xtr_flat, label=y_train_f)
    dval   = xgb.DMatrix(Xmv_flat, label=y_meta_f)
    params = {
        "objective": "reg:squarederror",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": SEED,
        "tree_method": "hist",
        "eval_metric": "rmse"
    }
    watchlist = [(dtrain, "train"), (dval, "eval")]
    xgb_model = xgb.train(params, dtrain, num_boost_round=400,
                          evals=watchlist, early_stopping_rounds=30,
                          verbose_eval=False)

    # LSTM + GRU
    lstm = build_lstm((seq_len, X_train_s.shape[1]))
    gru  = build_gru((seq_len, X_train_s.shape[1]))
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    rl = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
    lstm.fit(Xtr_seq, ytr_seq, validation_data=(Xmv_seq, ymv_seq),
             epochs=20, batch_size=32, verbose=0, callbacks=[es, rl])
    gru.fit(Xtr_seq, ytr_seq, validation_data=(Xmv_seq, ymv_seq),
            epochs=20, batch_size=32, verbose=0, callbacks=[es, rl])

    # ===============================================================
    # META MODEL (Ridge on meta-val)
    # ===============================================================
    preds_meta = np.column_stack([
        linear.predict(Xmv_flat),
        rf.predict(Xmv_flat),
        xgb_model.predict(xgb.DMatrix(Xmv_flat)),
        lstm.predict(Xmv_seq, verbose=0).flatten(),
        gru.predict(Xmv_seq, verbose=0).flatten()
    ])
    preds_test = np.column_stack([
        linear.predict(Xte_flat),
        rf.predict(Xte_flat),
        xgb_model.predict(xgb.DMatrix(Xte_flat)),
        lstm.predict(Xte_seq, verbose=0).flatten(),
        gru.predict(Xte_seq, verbose=0).flatten()
    ])

    meta = Ridge(alpha=0.1, random_state=SEED)
    meta.fit(preds_meta, y_meta_f)
    ensemble_pred = meta.predict(preds_test)

    # ===============================================================
    # METRICS
    # ===============================================================
    mae  = mean_absolute_error(y_test_f, ensemble_pred)
    mse  = mean_squared_error(y_test_f, ensemble_pred)
    da   = directional_accuracy(y_test_f, ensemble_pred)
    mase_val = mase(y_test_f, ensemble_pred, naive_test.values[seq_len:])
    r2   = r2_score(y_test_f, ensemble_pred)  # <--- R² added

    print(f"✅ {symbol}: MASE={mase_val:.4f} | MAE={mae:.5f} | MSE={mse:.6f} | R²={r2:.4f} | DA={da:.3f}")

    # ===============================================================
    # SAVE
    # ===============================================================
    stock_dir = os.path.join(out_dir, symbol)
    os.makedirs(stock_dir, exist_ok=True)
    joblib.dump(scaler, f"{stock_dir}/scaler.pkl")
    joblib.dump(list(X.columns), f"{stock_dir}/features.pkl")
    joblib.dump(seq_len, f"{stock_dir}/seq_length.pkl")
    joblib.dump(linear, f"{stock_dir}/linear.pkl")
    joblib.dump(rf, f"{stock_dir}/rf.pkl")
    xgb_model.save_model(f"{stock_dir}/xgb_model.json")
    lstm.save(f"{stock_dir}/lstm.keras")
    gru.save(f"{stock_dir}/gru.keras")
    joblib.dump(meta, f"{stock_dir}/meta_ridge.pkl")

    metadata = {
        "stock": symbol,
        "last_date": str(X.index[-1].date()),
        "last_close": float(sdf["close"].iloc[-1]),
        "metrics": {"MASE": mase_val, "MAE": mae, "MSE": mse, "DA": da, "R2": r2}
    }
    joblib.dump(metadata, f"{stock_dir}/metadata.pkl")
    return metadata

# ===============================================================
# MAIN LOOP
# ===============================================================

def train_all(path, out_dir="stock_models_v3"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_excel(path)
    if "tradingsymbol" not in df.columns:
        raise ValueError("Excel missing 'tradingsymbol' column")

    stocks = df["tradingsymbol"].unique().tolist()
    print(f"Found {len(stocks)} stocks: {stocks}")

    results = []
    for s in stocks:
        try:
            sdf = df[df["tradingsymbol"] == s][["date", "open", "high", "low", "close", "volume"]].copy()
            res = fit_one_stock(s, sdf, out_dir)
            if res:
                results.append(res)
        except Exception as e:
            print(f"❌ Error {s}: {e}")
            traceback.print_exc()

    if results:
        print("\n" + "="*74)
        print("SUMMARY (Lower MASE better)".center(74))
        print("="*74)
        for r in results:
            m = r["metrics"]
            print(f"{r['stock']:<12} | MASE={m['MASE']:.4f} | MAE={m['MAE']:.5f} | MSE={m['MSE']:.6f} | R²={m['R2']:.4f} | DA={m['DA']:.3f}")
        print(f"\n✓ Saved all models to: {out_dir}/")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_stocks.py <excel_file>")
        sys.exit(1)
    train_all(sys.argv[1])
