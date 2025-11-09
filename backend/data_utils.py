"""
Data Utilities for Stock Price Forecasting
Provides helper functions for data conversion and validation
"""

import pandas as pd
import json
import sys
from datetime import datetime

def excel_to_json(excel_path, output_path=None, rows=100):
    """
    Convert Excel stock data to JSON format
    
    Args:
        excel_path: Path to Excel file
        output_path: Output JSON file path (optional)
        rows: Number of rows to convert (default: last 100)
    """
    try:
        # Read Excel file
        df = pd.read_excel(excel_path)
        
        # Validate required columns
        required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"Error: Missing columns: {missing_cols}")
            return None
        
        # Get last N rows
        df = df.tail(rows)
        
        # Convert to JSON-serializable format
        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
        
        # Select only required columns
        df_clean = df[required_cols].copy()
        
        # Convert to list of dictionaries
        data = df_clean.to_dict('records')
        
        # Save to file if output path provided
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"✓ Converted {len(data)} rows to {output_path}")
        
        return data
    
    except Exception as e:
        print(f"Error converting Excel to JSON: {e}")
        return None

def validate_data(data):
    """
    Validate stock data format and values
    
    Args:
        data: List of dictionaries or DataFrame
    """
    if isinstance(data, pd.DataFrame):
        df = data
    else:
        df = pd.DataFrame(data)
    
    issues = []
    
    # Check required columns
    required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")
    
    # Check for missing values
    null_counts = df[required_cols].isnull().sum()
    if null_counts.sum() > 0:
        issues.append(f"Missing values detected: {null_counts.to_dict()}")
    
    # Check data types
    try:
        df['date'] = pd.to_datetime(df['date'])
    except:
        issues.append("Invalid date format")
    
    # Check numeric columns
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    for col in numeric_cols:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                issues.append(f"{col} is not numeric")
    
    # Check price logic (high >= low, etc.)
    if 'high' in df.columns and 'low' in df.columns:
        invalid_prices = df[df['high'] < df['low']]
        if len(invalid_prices) > 0:
            issues.append(f"High < Low in {len(invalid_prices)} rows")
    
    # Check for negative values
    for col in numeric_cols:
        if col in df.columns:
            negative_vals = df[df[col] < 0]
            if len(negative_vals) > 0:
                issues.append(f"Negative values in {col}: {len(negative_vals)} rows")
    
    # Report results
    if issues:
        print("⚠️  Data validation issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("✓ Data validation passed!")
        print(f"  - Rows: {len(df)}")
        print(f"  - Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"  - Columns: {list(df.columns)}")
        return True

def get_data_statistics(data_path):
    """
    Get comprehensive statistics about the dataset
    
    Args:
        data_path: Path to Excel file
    """
    try:
        df = pd.read_excel(data_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        print("\n" + "="*60)
        print("DATASET STATISTICS".center(60))
        print("="*60)
        
        # Basic info
        print(f"\n📊 Basic Information:")
        print(f"  Total Records: {len(df)}")
        print(f"  Date Range: {df['date'].min().date()} to {df['date'].max().date()}")
        print(f"  Trading Days: {len(df)}")
        print(f"  Columns: {list(df.columns)}")
        
        # Price statistics
        if 'close' in df.columns:
            print(f"\n💰 Price Statistics (Close):")
            print(f"  Min: ₹{df['close'].min():.2f}")
            print(f"  Max: ₹{df['close'].max():.2f}")
            print(f"  Mean: ₹{df['close'].mean():.2f}")
            print(f"  Median: ₹{df['close'].median():.2f}")
            print(f"  Std Dev: ₹{df['close'].std():.2f}")
            
            # Price changes
            df['daily_return'] = df['close'].pct_change() * 100
            print(f"\n📈 Daily Returns:")
            print(f"  Mean: {df['daily_return'].mean():.2f}%")
            print(f"  Max Gain: {df['daily_return'].max():.2f}%")
            print(f"  Max Loss: {df['daily_return'].min():.2f}%")
            print(f"  Volatility: {df['daily_return'].std():.2f}%")
        
        # Volume statistics
        if 'volume' in df.columns:
            print(f"\n📊 Volume Statistics:")
            print(f"  Mean: {df['volume'].mean():,.0f}")
            print(f"  Max: {df['volume'].max():,.0f}")
            print(f"  Min: {df['volume'].min():,.0f}")
        
        # Data quality
        print(f"\n✅ Data Quality:")
        print(f"  Missing Values: {df.isnull().sum().sum()}")
        print(f"  Duplicate Dates: {df['date'].duplicated().sum()}")
        
        print("\n" + "="*60 + "\n")
        
    except Exception as e:
        print(f"Error getting statistics: {e}")

def create_sample_data(output_path='sample_data.json', days=100):
    """
    Create sample stock data for testing
    
    Args:
        output_path: Output JSON file path
        days: Number of days to generate
    """
    import numpy as np
    from datetime import timedelta
    
    np.random.seed(42)
    
    # Generate dates
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Generate prices (random walk)
    initial_price = 200.0
    prices = [initial_price]
    
    for i in range(days - 1):
        change = np.random.normal(0, 2)  # Mean 0, StdDev 2
        new_price = max(prices[-1] + change, 10)  # Minimum price 10
        prices.append(new_price)
    
    # Generate OHLC data
    data = []
    for i, date in enumerate(dates):
        close_price = prices[i]
        high_price = close_price * (1 + abs(np.random.normal(0, 0.02)))
        low_price = close_price * (1 - abs(np.random.normal(0, 0.02)))
        open_price = np.random.uniform(low_price, high_price)
        volume = int(np.random.uniform(1000000, 10000000))
        
        data.append({
            'date': date.strftime('%Y-%m-%d'),
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2),
            'volume': volume
        })
    
    # Save to file
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"✓ Created sample data with {days} days")
    print(f"  Saved to: {output_path}")
    print(f"  Date range: {data[0]['date']} to {data[-1]['date']}")

def split_data_by_symbol(excel_path, output_dir='data/by_symbol'):
    """
    Split Excel data by trading symbol into separate files
    
    Args:
        excel_path: Path to Excel file with multiple symbols
        output_dir: Directory to save split files
    """
    import os
    
    try:
        df = pd.read_excel(excel_path)
        
        if 'tradingsymbol' not in df.columns:
            print("Error: No 'tradingsymbol' column found")
            return
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Split by symbol
        symbols = df['tradingsymbol'].unique()
        print(f"Found {len(symbols)} unique symbols")
        
        for symbol in symbols:
            symbol_df = df[df['tradingsymbol'] == symbol].copy()
            symbol_df = symbol_df.sort_values('date')
            
            # Save to Excel
            output_file = f"{output_dir}/{symbol}.xlsx"
            symbol_df.to_excel(output_file, index=False)
            
            print(f"  ✓ {symbol}: {len(symbol_df)} rows → {output_file}")
        
        print(f"\n✓ Split complete! Files saved to {output_dir}/")
        
    except Exception as e:
        print(f"Error splitting data: {e}")

def merge_predictions_with_actual(predictions_file, actual_data_file, output_file='merged_results.csv'):
    """
    Merge predictions with actual values for evaluation
    
    Args:
        predictions_file: JSON file with predictions
        actual_data_file: Excel file with actual data
        output_file: Output CSV file
    """
    try:
        # Load predictions
        with open(predictions_file, 'r') as f:
            predictions = json.load(f)
        pred_df = pd.DataFrame(predictions)
        pred_df['date'] = pd.to_datetime(pred_df['date'])
        
        # Load actual data
        actual_df = pd.read_excel(actual_data_file)
        actual_df['date'] = pd.to_datetime(actual_df['date'])
        
        # Merge
        merged = pd.merge(
            pred_df, 
            actual_df[['date', 'close']], 
            on='date', 
            how='left'
        )
        merged.columns = ['date', 'predicted', 'actual']
        
        # Calculate error
        merged['error'] = merged['actual'] - merged['predicted']
        merged['error_pct'] = (merged['error'] / merged['actual']) * 100
        
        # Save
        merged.to_csv(output_file, index=False)
        
        print(f"✓ Merged predictions with actual values")
        print(f"  Saved to: {output_file}")
        print(f"\n📊 Summary:")
        print(f"  Mean Error: {merged['error'].mean():.2f}")
        print(f"  Mean Error %: {merged['error_pct'].mean():.2f}%")
        print(f"  RMSE: {np.sqrt((merged['error']**2).mean()):.2f}")
        
    except Exception as e:
        print(f"Error merging data: {e}")

# Command-line interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Data utilities for stock forecasting')
    parser.add_argument('command', choices=['convert', 'validate', 'stats', 'sample', 'split'],
                        help='Command to run')
    parser.add_argument('--input', '-i', help='Input file path')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--rows', type=int, default=100, help='Number of rows (for convert)')
    parser.add_argument('--days', type=int, default=100, help='Number of days (for sample)')
    
    args = parser.parse_args()
    
    if args.command == 'convert':
        if not args.input:
            print("Error: --input required for convert")
            sys.exit(1)
        output = args.output or 'data.json'
        excel_to_json(args.input, output, args.rows)
    
    elif args.command == 'validate':
        if not args.input:
            print("Error: --input required for validate")
            sys.exit(1)
        df = pd.read_excel(args.input)
        validate_data(df)
    
    elif args.command == 'stats':
        if not args.input:
            print("Error: --input required for stats")
            sys.exit(1)
        get_data_statistics(args.input)
    
    elif args.command == 'sample':
        output = args.output or 'sample_data.json'
        create_sample_data(output, args.days)
    
    elif args.command == 'split':
        if not args.input:
            print("Error: --input required for split")
            sys.exit(1)
        output_dir = args.output or 'data/by_symbol'
        split_data_by_symbol(args.input, output_dir)
    
    print("\nUsage examples:")
    print("  python data_utils.py convert -i data.xlsx -o data.json")
    print("  python data_utils.py validate -i data.xlsx")
    print("  python data_utils.py stats -i data.xlsx")
    print("  python data_utils.py sample -o sample.json --days 100")
    print("  python data_utils.py split -i data.xlsx -o data/symbols")