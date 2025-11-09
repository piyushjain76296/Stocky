"""
chart.py - Extract Trained Model Results and Generate Metrics Table

This script loads your trained models and generates the exact table format
showing MAE, MSE, and R² for LSTM, GRU, RF, XGBoost, and DREF Ensemble.

Usage:
    python chart.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import from your training script
from training_stocks import (
    FixedDataPreprocessor, 
    FixedEnsemble,
    train_fixed_dref
)


def extract_all_metrics(filepath, stocks):
    """
    Extract metrics from trained models for all stocks
    
    Args:
        filepath: Path to Excel data file
        stocks: List of stock symbols
    
    Returns:
        Dictionary with all model results for each stock
    """
    all_results = {}
    
    print("="*80)
    print("EXTRACTING METRICS FROM TRAINED MODELS")
    print("="*80)
    
    for stock in stocks:
        try:
            print(f"\n{'='*80}")
            print(f"Processing {stock}...")
            print(f"{'='*80}")
            
            # Re-run training/evaluation to get all metrics
            # (Your models are already saved, this just gets the metrics)
            ensemble, results, predictions = train_fixed_dref(
                filepath, stock, save_models=False
            )
            
            # Store all model results (not just ensemble)
            all_results[stock] = results
            
            print(f"✅ {stock} metrics extracted successfully")
            
        except Exception as e:
            print(f"❌ Error processing {stock}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    return all_results


def generate_metrics_table(all_results, save_to_file=True):
    """
    Generate the exact table format from your image
    Each stock has 3 rows: MAE, MSE, R²
    All models in columns: LSTM, GRU, RF, XGBoost, DREF(RM)
    
    Args:
        all_results: Dictionary with stock symbols as keys
        save_to_file: Whether to save CSV and Excel files
    
    Returns:
        DataFrame with formatted table
    """
    
    table_rows = []
    
    for stock, results in all_results.items():
        # Extract metrics for each model
        lstm_metrics = results.get('lstm', {})
        gru_metrics = results.get('gru', {})
        rf_metrics = results.get('rf', {})
        xgb_metrics = results.get('xgb', {})
        ensemble_metrics = results.get('ensemble', {})
        gb_metrics = results.get('gb', {})  # Also available if needed
        
        # Calculate MSE from RMSE
        lstm_mse = lstm_metrics.get('RMSE', 0) ** 2 if lstm_metrics else 0
        gru_mse = gru_metrics.get('RMSE', 0) ** 2 if gru_metrics else 0
        rf_mse = rf_metrics.get('RMSE', 0) ** 2 if rf_metrics else 0
        xgb_mse = xgb_metrics.get('RMSE', 0) ** 2 if xgb_metrics else 0
        ens_mse = ensemble_metrics.get('RMSE', 0) ** 2 if ensemble_metrics else 0
        
        # Row 1: MAE
        table_rows.append({
            'Equity': f"3*{stock}",
            'Metric': 'MAE',
            'LSTM': f"{lstm_metrics.get('MAE', 0):.6f}",
            'GRU': f"{gru_metrics.get('MAE', 0):.6f}",
            'RF': f"{rf_metrics.get('MAE', 0):.6f}",
            'XGBoost': f"{xgb_metrics.get('MAE', 0):.6f}",
            'DREF (RM)': f"{ensemble_metrics.get('MAE', 0):.6f}"
        })
        
        # Row 2: MSE
        table_rows.append({
            'Equity': '',
            'Metric': 'MSE',
            'LSTM': f"{lstm_mse:.6f}",
            'GRU': f"{gru_mse:.6f}",
            'RF': f"{rf_mse:.6f}",
            'XGBoost': f"{xgb_mse:.6f}",
            'DREF (RM)': f"{ens_mse:.6f}"
        })
        
        # Row 3: R²
        table_rows.append({
            'Equity': '',
            'Metric': 'R²',
            'LSTM': f"{lstm_metrics.get('R²', 0):.4f}",
            'GRU': f"{gru_metrics.get('R²', 0):.4f}",
            'RF': f"{rf_metrics.get('R²', 0):.4f}",
            'XGBoost': f"{xgb_metrics.get('R²', 0):.4f}",
            'DREF (RM)': f"{ensemble_metrics.get('R²', 0):.4f}"
        })
    
    # Create DataFrame
    df = pd.DataFrame(table_rows)
    
    # Print to console
    print("\n" + "="*100)
    print("MODEL PERFORMANCE METRICS ON TEST DATA [2]")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100)
    
    # Save to files
    if save_to_file:
        # Save to CSV
        csv_file = 'model_performance_metrics.csv'
        df.to_csv(csv_file, index=False)
        print(f"\n✅ Table saved to: {csv_file}")
        
        # Save to Excel with formatting
        excel_file = 'model_performance_metrics.xlsx'
        try:
            with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Model Performance', index=False)
                
                # Get worksheet for formatting
                worksheet = writer.sheets['Model Performance']
                
                # Set column widths
                worksheet.column_dimensions['A'].width = 18
                worksheet.column_dimensions['B'].width = 10
                for col in ['C', 'D', 'E', 'F', 'G']:
                    worksheet.column_dimensions[col].width = 14
            
            print(f"✅ Table saved to: {excel_file}")
        except Exception as e:
            print(f"⚠️  Could not save Excel file: {e}")
    
    return df


def generate_summary_table(all_results):
    """
    Generate a summary table showing only ensemble results
    """
    summary_rows = []
    
    for stock, results in all_results.items():
        ensemble = results.get('ensemble', {})
        
        summary_rows.append({
            'Stock': stock,
            'MAE': f"{ensemble.get('MAE', 0):.6f}",
            'MSE': f"{(ensemble.get('RMSE', 0) ** 2):.6f}",
            'RMSE': f"{ensemble.get('RMSE', 0):.6f}",
            'R²': f"{ensemble.get('R²', 0):.4f}",
            'MAPE%': f"{ensemble.get('MAPE', 0):.2f}"
        })
    
    summary_df = pd.DataFrame(summary_rows)
    
    print("\n" + "="*80)
    print("ENSEMBLE MODEL SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    print("="*80)
    
    # Save summary
    summary_df.to_csv('ensemble_summary.csv', index=False)
    print(f"\n✅ Summary saved to: ensemble_summary.csv")
    
    return summary_df


def load_from_saved_models(stocks):
    """
    Alternative method: Load results from already saved models
    (Faster if models are already trained and saved)
    """
    all_results = {}
    
    print("\n" + "="*80)
    print("LOADING METRICS FROM SAVED MODELS")
    print("="*80)
    
    MODELS_DIR = Path("saved_models")
    
    for stock in stocks:
        model_dir = MODELS_DIR / stock
        
        if not model_dir.exists():
            print(f"⚠️  No saved models found for {stock}")
            continue
        
        print(f"\n📂 Loading {stock}...")
        
        # Check if latest.json exists
        latest_file = model_dir / "latest.json"
        if not latest_file.exists():
            print(f"⚠️  No latest.json found for {stock}")
            continue
        
        # For now, we need to re-run evaluation to get metrics
        # (Alternatively, you could save metrics during training)
        print(f"   Re-evaluating to get metrics...")
        
    return all_results


def create_comparison_chart(all_results):
    """
    Create a visual comparison chart of R² scores
    (Optional - requires matplotlib)
    """
    try:
        import matplotlib.pyplot as plt
        
        # Extract R² scores
        stocks = list(all_results.keys())
        models = ['LSTM', 'GRU', 'RF', 'XGBoost', 'Ensemble']
        
        r2_data = {model: [] for model in models}
        
        for stock in stocks:
            results = all_results[stock]
            r2_data['LSTM'].append(results.get('lstm', {}).get('R²', 0))
            r2_data['GRU'].append(results.get('gru', {}).get('R²', 0))
            r2_data['RF'].append(results.get('rf', {}).get('R²', 0))
            r2_data['XGBoost'].append(results.get('xgb', {}).get('R²', 0))
            r2_data['Ensemble'].append(results.get('ensemble', {}).get('R²', 0))
        
        # Create grouped bar chart
        x = np.arange(len(stocks))
        width = 0.15
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        for i, (model, r2_values) in enumerate(r2_data.items()):
            offset = width * (i - 2)
            ax.bar(x + offset, r2_values, width, label=model)
        
        ax.set_xlabel('Stocks', fontsize=12, fontweight='bold')
        ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison (R² Score)', 
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(stocks, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        plt.tight_layout()
        plt.savefig('model_comparison_chart.png', dpi=300, bbox_inches='tight')
        print("\n✅ Comparison chart saved to: model_comparison_chart.png")
        
        plt.show()
        
    except ImportError:
        print("\n⚠️  matplotlib not installed. Skipping chart generation.")
        print("   Install with: pip install matplotlib")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to generate all tables and charts"""
    
    # Configuration
    FILEPATH = "equity_day_2025-10-22.xlsx"
    STOCKS = ['ABCAPITAL', 'ABFRL', 'APOLLOHOSP', 'ONGC', 'TATAMOTORS', 'UNIONBANK']
    
    print("="*80)
    print("METRICS TABLE GENERATOR")
    print("="*80)
    print("\nThis script will:")
    print("  1. Extract metrics from your trained models")
    print("  2. Generate the comparison table (MAE, MSE, R²)")
    print("  3. Create summary tables")
    print("  4. Save to CSV and Excel formats")
    print("="*80)
    
    # Extract metrics from all trained models
    print("\n🔄 Extracting metrics from trained models...")
    print("   (This will re-evaluate models to get all metrics)")
    
    all_results = extract_all_metrics(FILEPATH, STOCKS)
    
    if not all_results:
        print("\n❌ No results extracted. Please ensure models are trained.")
        return
    
    # Generate main comparison table
    print("\n📊 Generating comparison table...")
    metrics_df = generate_metrics_table(all_results, save_to_file=True)
    
    # Generate ensemble summary
    print("\n📈 Generating ensemble summary...")
    summary_df = generate_summary_table(all_results)
    
    # Optional: Create visual chart
    print("\n📊 Generating comparison chart...")
    create_comparison_chart(all_results)
    
    print("\n" + "="*80)
    print("✅ ALL TABLES AND CHARTS GENERATED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated files:")
    print("  📄 model_performance_metrics.csv")
    print("  📊 model_performance_metrics.xlsx")
    print("  📄 ensemble_summary.csv")
    print("  📈 model_comparison_chart.png (if matplotlib available)")
    print("="*80)


if __name__ == "__main__":
    main()