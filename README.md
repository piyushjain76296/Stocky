# 📈 Stock Price Forecasting System

**AI-Powered Stock Market Prediction using Machine Learning & Deep Learning**

## 🎓 Project Information

- **Course:** Design Project - Autumn 2025-26
- **Institute:** Indian Institute of Information Technology, Vadodara
- **Team Members:**
  - Kavit Chugh (202352319)
  - Piyush Jain (202352324)
  - Sanchit Mittal (202352328)
  - Viwan Jain (202352338)
- **Supervisor:** Dr. Pooja Mishra

---

## 🚀 Features

- **Multiple ML Models**: Linear Regression, Random Forest, XGBoost
- **Deep Learning Models**: LSTM, GRU, LSTM with Attention
- **Technical Indicators**: RSI, MACD, Bollinger Bands, Moving Averages
- **Real-time Predictions**: Single-day and multi-day forecasting
- **Model Comparison**: Compare all models side-by-side
- **Interactive Dashboard**: Beautiful React-based UI
- **RESTful API**: Flask backend for model serving
- **Comprehensive Metrics**: RMSE, MAE, MAPE, R² Score

---

## 📁 Project Structure

```
stock-forecasting/
│
├── backend/
│   ├── preprocessing.py          # Data preprocessing & feature engineering
│   ├── model_training.py         # ML/DL model training
│   ├── flask_api.py              # Flask API server
│   ├── train.py                  # Main training script
│   └── requirements.txt          # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── App.js                # Main React component
│   │   ├── App.css               # Styling
│   │   └── index.js              # Entry point
│   ├── package.json              # React dependencies
│   └── public/
│
├── models/                        # Saved models (generated after training)
├── results/                       # Training results & plots
├── data/
│   └── equity_day_2025-10-22.xlsx # Your stock data
│
└── README.md                      # This file
```

---

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.10+
- Node.js 16+
- pip & npm

### Step 1: Clone/Setup Project

```bash
# Create project directory
mkdir stock-forecasting
cd stock-forecasting

# Create subdirectories
mkdir backend frontend models results data
```

### Step 2: Backend Setup

```bash
cd backend

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Note: If TA-Lib installation fails, install it separately:
# Windows: Download wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
# Linux: sudo apt-get install ta-lib
# Mac: brew install ta-lib
```

### Step 3: Frontend Setup

```bash
cd ../frontend

# Initialize React app
npx create-react-app .

# Install dependencies
npm install axios recharts

# Copy App.js and App.css to src/
```

### Step 4: Prepare Your Data

Place your Excel file (like `equity_day_2025-10-22.xlsx`) in the `data/` directory.

**Required columns:**
- `date`: Date of trading
- `open`: Opening price
- `high`: Highest price
- `low`: Lowest price
- `close`: Closing price
- `volume`: Trading volume

---

## 🎯 Usage

### Training Models

```bash
cd backend

# Train all models with your data
python train.py ../data/equity_day_2025-10-22.xlsx

# This will:
# 1. Preprocess data and add technical indicators
# 2. Train 5 different models (LR, RF, XGBoost, LSTM, GRU)
# 3. Save trained models to models/
# 4. Generate performance comparison plots in results/
# 5. Display results summary in terminal
```

**Expected Output:**
```
================================================================================
          STOCK PRICE FORECASTING - MODEL TRAINING PIPELINE
================================================================================

Step 1/4: Preprocessing data...
✓ Data preprocessed successfully!
  - Training samples: 1500
  - Testing samples: 375
  - Features: 35
  - Sequence length: 60 days

Step 2/4: Training models...
Training Linear Regression...
Training Random Forest...
Training XGBoost...
Training LSTM...
Training GRU...
✓ All models trained successfully!

Step 3/4: Saving models and artifacts...
✓ All artifacts saved!

Step 4/4: Generating performance reports...
================================================================================
                        MODEL PERFORMANCE SUMMARY
================================================================================
Model                Train RMSE      Test RMSE       Test R²        
--------------------------------------------------------------------------------
LINEAR_REGRESSION    2.3456          2.5678          0.8234         
RANDOM_FOREST        1.8234          2.1234          0.8756         
XGBOOST              1.6543          2.0123          0.8934         
LSTM                 1.2345          1.7891          0.9234         
GRU                  1.1987          1.7456          0.9289         
================================================================================

🏆 Best Model: GRU (Test RMSE: 1.7456)
```

### Starting the Backend Server

```bash
cd backend
python flask_api.py

# Server will start at http://localhost:5000
```

**Available Endpoints:**
- `GET /health` - Health check
- `GET /models` - List available models
- `POST /predict` - Single prediction
- `POST /predict_multiple` - Multi-day predictions
- `POST /compare_models` - Compare all models

### Starting the Frontend

```bash
cd frontend
npm start

# Dashboard will open at http://localhost:3000
```

---

## 🎨 Using the Dashboard

1. **Select Model**: Choose from Linear Regression, Random Forest, XGBoost, LSTM, or GRU
2. **Set Prediction Days**: Choose how many days ahead to predict (1-30)
3. **Upload Data** (Optional): Upload historical data in JSON format
4. **Predict Next Day**: Get single-day prediction
5. **Predict Multiple Days**: Get multi-day forecast
6. **Compare All Models**: See predictions from all models side-by-side

---

## 📊 API Examples

### Single Prediction

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "data": [...],  # Last 60 days of historical data
    "model": "lstm"
  }'
```

**Response:**
```json
{
  "prediction": 237.45,
  "model": "lstm",
  "timestamp": "2025-10-22T10:30:00"
}
```

### Multi-day Prediction

```bash
curl -X POST http://localhost:5000/predict_multiple \
  -H "Content-Type: application/json" \
  -d '{
    "data": [...],
    "days": 7,
    "model": "gru"
  }'
```

**Response:**
```json
{
  "predictions": [
    {"date": "2025-10-23", "predicted_close": 237.45},
    {"date": "2025-10-24", "predicted_close": 239.12},
    ...
  ],
  "model": "gru",
  "timestamp": "2025-10-22T10:30:00"
}
```

### Compare Models

```bash
curl -X POST http://localhost:5000/compare_models \
  -H "Content-Type: application/json" \
  -d '{"data": [...]}'
```

**Response:**
```json
{
  "predictions": {
    "linear_regression": 235.67,
    "random_forest": 237.89,
    "xgboost": 238.45,
    "lstm": 239.12,
    "gru": 239.34
  },
  "timestamp": "2025-10-22T10:30:00"
}
```

---

## 📈 Model Details

### Traditional ML Models

1. **Linear Regression**: Baseline model for comparison
2. **Random Forest**: Ensemble of decision trees (100 estimators)
3. **XGBoost**: Gradient boosting with optimized hyperparameters

### Deep Learning Models

1. **LSTM**: 3-layer LSTM with dropout (128→64→32 units)
2. **GRU**: 3-layer GRU with dropout (128→64→32 units)
3. **LSTM + Attention**: LSTM with multi-head attention mechanism

### Technical Indicators

- **Trend**: SMA (10, 20, 50), EMA (10, 20)
- **Momentum**: RSI (14)
- **Volatility**: Bollinger Bands, ATR
- **Volume**: Volume SMA, Volume ratio
- **Others**: MACD, Price changes, Lag features

---

## 🧪 Testing

### Test Backend API

```bash
# Test health endpoint
curl http://localhost:5000/health

# Test models endpoint
curl http://localhost:5000/models
```

### Test with Sample Data

Create a file `test_data.json`:
```json
[
  {
    "date": "2017-09-01",
    "open": 237.5,
    "high": 255,
    "low": 237.5,
    "close": 237.5,
    "volume": 6658997
  },
  ...
]
```

Then test:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @test_data.json
```

---

## 📊 Performance Metrics

The system evaluates models using:

- **RMSE** (Root Mean Square Error): Lower is better
- **MAE** (Mean Absolute Error): Lower is better
- **MAPE** (Mean Absolute Percentage Error): Lower is better
- **R² Score**: Higher is better (closer to 1)

---

## 🔧 Troubleshooting

### TA-Lib Installation Issues

**Windows:**
```bash
pip install TA-Lib‑0.4.28‑cp310‑cp310‑win_amd64.whl
```

**Linux:**
```bash
sudo apt-get install ta-lib
pip install ta-lib
```

**Mac:**
```bash
brew install ta-lib
pip install ta-lib
```

### TensorFlow GPU Support

If you have NVIDIA GPU and want to use GPU acceleration:
```bash
pip install tensorflow-gpu==2.13.0
```

### CORS Issues

If frontend can't connect to backend, ensure Flask-CORS is properly configured in `flask_api.py`.

---

## 🚀 Deployment

### Backend (Heroku/AWS)

```bash
# Create Procfile
echo "web: python flask_api.py" > Procfile

# Deploy to Heroku
heroku create stock-forecasting-api
git push heroku main
```

### Frontend (Vercel/Netlify)

```bash
cd frontend
npm run build

# Deploy build/ folder to Vercel or Netlify
```

---

## 📝 Future Enhancements

- [ ] Add sentiment analysis from news/Twitter
- [ ] Implement more advanced models (Transformers)
- [ ] Add real-time data fetching from APIs
- [ ] Implement backtesting with trading strategies
- [ ] Add user authentication
- [ ] Create mobile app version
- [ ] Add cryptocurrency support

---

## 📚 References

1. "Stock Market Prediction using LSTM" - IEEE
2. "XGBoost: A Scalable Tree Boosting System" - ACM
3. "Attention Is All You Need" - Google Research
4. Technical Analysis Library (TA-Lib) Documentation

---

## 📄 License

This project is created for academic purposes as part of the Design Project course at IIIT Vadodara.

---

## 👥 Contributors

- **Kavit Chugh** - Model Development & Training
- **Piyush Jain** - Backend API Development
- **Sanchit Mittal** - Frontend Development
- **Viwan Jain** - Data Processing & Visualization

**Supervisor:** Dr. Pooja Mishra

---

## 📧 Contact

For queries or issues, please contact:
- Email: [your-email@iiitv.ac.in]
- GitHub: [your-github-repo]

---

**⭐ If you find this project helpful, please star it!**