"""
Main Training Script for Stock Price Forecasting
Run this script to train all models on your data
"""

import sys
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import preprocess_pipeline
from model_training import train_all_models

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def plot_results(results, save_path='results'):
    """Plot and save training results"""
    os.makedirs(save_path, exist_ok=True)
    
    # Prepare data for plotting
    models = list(results.keys())
    train_rmse = [results[m]['train']['rmse'] for m in models]
    test_rmse = [results[m]['test']['rmse'] for m in models]
    train_mae = [results[m]['train']['mae'] for m in models]
    test_mae = [results[m]['test']['mae'] for m in models]
    r2_scores = [results[m]['test']['r2'] for m in models]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # RMSE Comparison
    x = range(len(models))
    width = 0.35
    axes[0, 0].bar([i - width/2 for i in x], train_rmse, width, label='Train RMSE', alpha=0.8)
    axes[0, 0].bar([i + width/2 for i in x], test_rmse, width, label='Test RMSE', alpha=0.8)
    axes[0, 0].set_xlabel('Models')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].set_title('Root Mean Square Error')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([m.upper() for m in models], rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # MAE Comparison
    axes[0, 1].bar([i - width/2 for i in x], train_mae, width, label='Train MAE', alpha=0.8)
    axes[0, 1].bar([i + width/2 for i in x], test_mae, width, label='Test MAE', alpha=0.8)
    axes[0, 1].set_xlabel('Models')
    axes[0, 1].set_ylabel('MAE')
    axes[0, 1].set_title('Mean Absolute Error')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([m.upper() for m in models], rotation=45, ha='right')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # R² Score
    axes[1, 0].bar(x, r2_scores, alpha=0.8, color='green')
    axes[1, 0].set_xlabel('Models')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].set_title('R² Score (Higher is Better)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([m.upper() for m in models], rotation=45, ha='right')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # Performance Summary Table
    axes[1, 1].axis('off')
    table_data = []
    for model in models:
        table_data.append([
            model.upper(),
            f"{results[model]['test']['rmse']:.4f}",
            f"{results[model]['test']['mae']:.4f}",
            f"{results[model]['test']['r2']:.4f}"
        ])
    
    table = axes[1, 1].table(
        cellText=table_data,
        colLabels=['Model', 'RMSE', 'MAE', 'R²'],
        cellLoc='center',
        loc='center',
        colWidths=[0.3, 0.25, 0.25, 0.2]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the header
    for i in range(4):
        table[(0, i)].set_facecolor('#667eea')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved comparison plot to {save_path}/model_comparison.png")
    
    # Save detailed results to JSON
    with open(f'{save_path}/results.json', 'w') as f:
        json.dump(results, f, indent=4)
    print(f"✓ Saved detailed results to {save_path}/results.json")

def save_artifacts(data_dict, save_dir='models'):
    """Save scaler and feature columns"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save scaler
    joblib.dump(data_dict['scaler'], f'{save_dir}/scaler.pkl')
    print(f"✓ Saved scaler to {save_dir}/scaler.pkl")
    
    # Save feature columns
    with open(f'{save_dir}/feature_cols.json', 'w') as f:
        json.dump(data_dict['feature_cols'], f)
    print(f"✓ Saved feature columns to {save_dir}/feature_cols.json")

def print_results_table(results):
    """Print results in a formatted table"""
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY".center(80))
    print("="*80)
    print(f"{'Model':<20} {'Train RMSE':<15} {'Test RMSE':<15} {'Test R²':<15}")
    print("-"*80)
    
    for model, metrics in results.items():
        print(f"{model.upper():<20} "
              f"{metrics['train']['rmse']:<15.4f} "
              f"{metrics['test']['rmse']:<15.4f} "
              f"{metrics['test']['r2']:<15.4f}")
    
    print("="*80)
    
    # Find best model
    best_model = min(results.items(), key=lambda x: x[1]['test']['rmse'])
    print(f"\n🏆 Best Model: {best_model[0].upper()} "
          f"(Test RMSE: {best_model[1]['test']['rmse']:.4f})")
    print("="*80 + "\n")

def main(data_path):
    """Main training pipeline"""
    print("\n" + "="*80)
    print("STOCK PRICE FORECASTING - MODEL TRAINING PIPELINE".center(80))
    print("="*80 + "\n")
    
    # Step 1: Preprocess data
    print("Step 1/4: Preprocessing data...")
    print("-" * 40)
    try:
        data_dict = preprocess_pipeline(data_path, seq_length=60)
        print(f"✓ Data preprocessed successfully!")
        print(f"  - Training samples: {len(data_dict['X_train'])}")
        print(f"  - Testing samples: {len(data_dict['X_test'])}")
        print(f"  - Features: {len(data_dict['feature_cols'])}")
        print(f"  - Sequence length: 60 days")
    except Exception as e:
        print(f"✗ Error in preprocessing: {e}")
        return
    
    # Step 2: Train models
    print("\n\nStep 2/4: Training models...")
    print("-" * 40)
    try:
        trainer, results = train_all_models(data_dict)
        print("\n✓ All models trained successfully!")
    except Exception as e:
        print(f"✗ Error in training: {e}")
        return
    
    # Step 3: Save artifacts
    print("\n\nStep 3/4: Saving models and artifacts...")
    print("-" * 40)
    try:
        save_artifacts(data_dict)
        print("✓ All artifacts saved!")
    except Exception as e:
        print(f"✗ Error saving artifacts: {e}")
        return
    
    # Step 4: Generate reports
    print("\n\nStep 4/4: Generating performance reports...")
    print("-" * 40)
    try:
        print_results_table(results)
        plot_results(results)
        print("✓ Reports generated successfully!")
    except Exception as e:
        print(f"✗ Error generating reports: {e}")
        return
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!".center(80))
    print("="*80)
    print("\nNext steps:")
    print("1. Review the results in 'results/model_comparison.png'")
    print("2. Check detailed metrics in 'results/results.json'")
    print("3. Start the Flask API server: python flask_api.py")
    print("4. Start the React frontend: cd frontend && npm start")
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    # Check if data path is provided
    if len(sys.argv) < 2:
        print("\nUsage: python train.py <path_to_excel_file>")
        print("Example: python train.py equity_day_2025-10-22.xlsx")
        sys.exit(1)
    
    data_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(data_path):
        print(f"\nError: File '{data_path}' not found!")
        sys.exit(1)
    
    # Run training
    main(data_path)