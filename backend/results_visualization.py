"""
Comprehensive Results Analysis & Visualization
Generates charts, tables, and statistical reports
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import joblib
from datetime import datetime

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def analyze_results(models_dir='stock_models_research', output_dir='research_results'):
    """
    Generate comprehensive analysis of training results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("RESEARCH RESULTS ANALYSIS".center(80))
    print("="*80 + "\n")
    
    # Load all model metadata
    all_data = []
    
    for stock_dir in os.listdir(models_dir):
        stock_path = os.path.join(models_dir, stock_dir)
        
        if not os.path.isdir(stock_path):
            continue
        
        try:
            metadata = joblib.load(f'{stock_path}/metadata.pkl')
            
            wf_results = metadata.get('walk_forward_results', {})
            
            stock_summary = {
                'stock': stock_dir,
                'ensemble_mape': metadata['final_metrics']['ensemble']['mape'],
                'ensemble_rmse': metadata['final_metrics']['ensemble']['rmse'],
                'ensemble_r2': metadata['final_metrics']['ensemble']['r2']
            }
            
            # Add walk-forward results
            for model_name in ['xgboost', 'random_forest', 'lstm', 'gru']:
                if model_name in wf_results:
                    stock_summary[f'{model_name}_mean'] = wf_results[model_name]['mean']
                    stock_summary[f'{model_name}_std'] = wf_results[model_name]['std']
            
            # Add ensemble weights
            for model_name, weight in metadata['ensemble_weights'].items():
                stock_summary[f'weight_{model_name}'] = weight
            
            all_data.append(stock_summary)
            
        except Exception as e:
            print(f"Error loading {stock_dir}: {e}")
    
    if not all_data:
        print("No data found!")
        return
    
    df = pd.DataFrame(all_data)
    
    # ============================================================
    # 1. SUMMARY STATISTICS TABLE
    # ============================================================
    print("\n" + "="*80)
    print("1. SUMMARY STATISTICS")
    print("="*80)
    
    summary_stats = []
    
    for model in ['xgboost', 'random_forest', 'lstm', 'gru', 'ensemble']:
        if model == 'ensemble':
            col = 'ensemble_mape'
        else:
            col = f'{model}_mean'
        
        if col in df.columns:
            summary_stats.append({
                'Model': model.upper(),
                'Mean MAPE': df[col].mean(),
                'Std MAPE': df[col].std(),
                'Min MAPE': df[col].min(),
                'Max MAPE': df[col].max(),
                'Median MAPE': df[col].median()
            })
    
    summary_df = pd.DataFrame(summary_stats)
    print("\n" + summary_df.to_string(index=False))
    summary_df.to_csv(f'{output_dir}/summary_statistics.csv', index=False)
    
    # ============================================================
    # 2. MODEL COMPARISON CHART
    # ============================================================
    print(f"\n{'='*80}")
    print("2. Generating Model Comparison Chart...")
    print("="*80)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Research-Grade Model Performance Analysis', fontsize=16, fontweight='bold')
    
    # Chart 1: Average MAPE by Model
    ax1 = axes[0, 0]
    models = ['xgboost_mean', 'random_forest_mean', 'lstm_mean', 'gru_mean', 'ensemble_mape']
    model_labels = ['XGBoost', 'Random Forest', 'LSTM', 'GRU', 'Ensemble']
    
    valid_models = [m for m in models if m in df.columns]
    valid_labels = [model_labels[i] for i, m in enumerate(models) if m in df.columns]
    
    means = [df[m].mean() for m in valid_models]
    stds = [df[m].std() for m in valid_models]
    
    bars = ax1.bar(valid_labels, means, yerr=stds, capsize=5, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('MAPE (%)', fontweight='bold')
    ax1.set_title('Average MAPE by Model (with Std Dev)', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Color bars
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    # Add value labels
    for i, (m, s) in enumerate(zip(means, stds)):
        ax1.text(i, m + s + 0.5, f'{m:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Chart 2: Distribution of MAPE
    ax2 = axes[0, 1]
    
    box_data = [df[m].dropna() for m in valid_models]
    bp = ax2.boxplot(box_data, labels=valid_labels, patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('MAPE (%)', fontweight='bold')
    ax2.set_title('MAPE Distribution (Boxplot)', fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Chart 3: Ensemble Weights
    ax3 = axes[1, 0]
    
    weight_cols = [c for c in df.columns if c.startswith('weight_')]
    if weight_cols:
        avg_weights = {col.replace('weight_', '').upper(): df[col].mean() for col in weight_cols}
        
        wedges, texts, autotexts = ax3.pie(
            avg_weights.values(),
            labels=avg_weights.keys(),
            autopct='%1.1f%%',
            startangle=90,
            colors=colors
        )
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax3.set_title('Average Ensemble Weights', fontweight='bold')
    
    # Chart 4: R² Scores
    ax4 = axes[1, 1]
    
    if 'ensemble_r2' in df.columns:
        stocks = df['stock'].tolist()
        r2_scores = df['ensemble_r2'].tolist()
        
        bars = ax4.barh(stocks, r2_scores, alpha=0.7, edgecolor='black')
        ax4.set_xlabel('R² Score', fontweight='bold')
        ax4.set_title('Ensemble R² Score by Stock', fontweight='bold')
        ax4.grid(axis='x', alpha=0.3)
        
        # Color bars based on R² value
        for bar, r2 in zip(bars, r2_scores):
            if r2 > 0.9:
                bar.set_color('#2ecc71')
            elif r2 > 0.8:
                bar.set_color('#f39c12')
            else:
                bar.set_color('#e74c3c')
        
        # Add R² labels
        for i, (stock, r2) in enumerate(zip(stocks, r2_scores)):
            ax4.text(r2 + 0.01, i, f'{r2:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/model_comparison.png")
    
    # ============================================================
    # 3. STATISTICAL SIGNIFICANCE TESTS
    # ============================================================
    print(f"\n{'='*80}")
    print("3. STATISTICAL SIGNIFICANCE TESTS")
    print("="*80)
    
    if 'ensemble_mape' in df.columns:
        print("\nPaired t-tests (Ensemble vs Individual Models):")
        print("-" * 60)
        
        for model in ['xgboost_mean', 'random_forest_mean', 'lstm_mean', 'gru_mean']:
            if model in df.columns:
                ensemble_data = df['ensemble_mape'].dropna()
                model_data = df[model].dropna()
                
                # Align data
                min_len = min(len(ensemble_data), len(model_data))
                ensemble_data = ensemble_data.iloc[:min_len]
                model_data = model_data.iloc[:min_len]
                
                if len(ensemble_data) > 1:
                    t_stat, p_value = stats.ttest_rel(ensemble_data, model_data)
                    
                    model_name = model.replace('_mean', '').upper()
                    significance = "✓ YES" if p_value < 0.05 else "✗ NO"
                    
                    print(f"{model_name:<20} t={t_stat:>8.3f}, p={p_value:>8.4f}  {significance}")
    
    # ============================================================
    # 4. DETAILED STOCK REPORT
    # ============================================================
    print(f"\n{'='*80}")
    print("4. DETAILED STOCK REPORT")
    print("="*80)
    
    detailed_report = []
    
    for _, row in df.iterrows():
        stock_detail = {
            'Stock': row['stock'],
            'Ensemble_MAPE': row.get('ensemble_mape', None),
            'Ensemble_R2': row.get('ensemble_r2', None),
            'XGB_MAPE': row.get('xgboost_mean', None),
            'RF_MAPE': row.get('random_forest_mean', None),
            'LSTM_MAPE': row.get('lstm_mean', None),
            'GRU_MAPE': row.get('gru_mean', None),
            'XGB_Weight': row.get('weight_xgboost', None),
            'RF_Weight': row.get('weight_random_forest', None),
            'LSTM_Weight': row.get('weight_lstm', None),
            'GRU_Weight': row.get('weight_gru', None)
        }
        detailed_report.append(stock_detail)
    
    detailed_df = pd.DataFrame(detailed_report)
    detailed_df = detailed_df.round(4)
    
    print("\n" + detailed_df.to_string(index=False))
    detailed_df.to_csv(f'{output_dir}/detailed_stock_report.csv', index=False)
    
    # ============================================================
    # 5. PERFORMANCE RANKINGS
    # ============================================================
    print(f"\n{'='*80}")
    print("5. PERFORMANCE RANKINGS")
    print("="*80)
    
    if 'ensemble_mape' in df.columns:
        rankings = df[['stock', 'ensemble_mape', 'ensemble_r2']].copy()
        rankings = rankings.sort_values('ensemble_mape')
        rankings['rank'] = range(1, len(rankings) + 1)
        
        print("\nTop Performers (by Ensemble MAPE):")
        print("-" * 60)
        for _, row in rankings.head(10).iterrows():
            print(f"{row['rank']:>3}. {row['stock']:<15} MAPE: {row['ensemble_mape']:>6.2f}%  R²: {row['ensemble_r2']:>6.3f}")
    
    # ============================================================
    # 6. FINAL SUMMARY REPORT
    # ============================================================
    print(f"\n{'='*80}")
    print("6. GENERATING FINAL REPORT")
    print("="*80)
    
    report_lines = [
        "="*80,
        "RESEARCH-GRADE STOCK PREDICTION - FINAL REPORT".center(80),
        "="*80,
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Stocks: {len(df)}",
        "",
        "="*80,
        "OVERALL PERFORMANCE",
        "="*80,
        ""
    ]
    
    for model in ['XGBoost', 'Random Forest', 'LSTM', 'GRU', 'Ensemble']:
        col_map = {
            'XGBoost': 'xgboost_mean',
            'Random Forest': 'random_forest_mean',
            'LSTM': 'lstm_mean',
            'GRU': 'gru_mean',
            'Ensemble': 'ensemble_mape'
        }
        
        col = col_map[model]
        if col in df.columns:
            mean_mape = df[col].mean()
            std_mape = df[col].std()
            report_lines.append(f"{model:<20} Mean MAPE: {mean_mape:>6.2f}% ± {std_mape:>6.2f}%")
    
    report_lines.extend([
        "",
        "="*80,
        "KEY FINDINGS",
        "="*80,
        "",
        f"✓ Best Average MAPE: {df['ensemble_mape'].min():.2f}%",
        f"✓ Average R² Score: {df['ensemble_r2'].mean():.3f}",
        f"✓ Validation Method: Walk-Forward Cross-Validation",
        f"✓ Models Used: LSTM, GRU, XGBoost, Random Forest",
        "",
        "="*80,
        "FILES GENERATED",
        "="*80,
        "",
        f"✓ {output_dir}/model_comparison.png",
        f"✓ {output_dir}/summary_statistics.csv",
        f"✓ {output_dir}/detailed_stock_report.csv",
        f"✓ {output_dir}/final_report.txt",
        "",
        "="*80
    ])
    
    report_text = "\n".join(report_lines)
    
    with open(f'{output_dir}/final_report.txt', 'w') as f:
        f.write(report_text)
    
    print(report_text)
    
    print(f"\n✓ All results saved to: {output_dir}/")
    print("="*80 + "\n")

if __name__ == "__main__":
    analyze_results()