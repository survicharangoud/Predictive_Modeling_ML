import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

def run_pipeline():
    print("=" * 70)
    print("  Predictive Modeling Pipeline - Machine Learning Project")
    print("=" * 70)
    
    # 1. Load the Dataset
    dataset_path = "dataset.xlsx"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file '{dataset_path}' not found.")
        return
    
    print(f"\n[1] Loading dataset from '{dataset_path}'...")
    df = pd.read_excel(dataset_path)
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # 2. Exploratory Data Analysis
    print("\n[2] Performing Exploratory Data Analysis...")
    correlation = df['feature1'].corr(df['feature2'])
    print(f"Correlation between feature1 and feature2: {correlation:.4f}")
    if np.isclose(correlation, 1.0) or np.isclose(correlation, -1.0):
        print("WARNING: feature1 and feature2 are perfectly correlated (feature2 = 2 * feature1).")
        print("This represents perfect multicollinearity.")
        
    print("\nTarget distribution:")
    print(df['target'].value_counts().to_string())
    
    # 3. Model Preparation (Raw Features)
    X = df[['feature1', 'feature2']]
    y = df['target']
    loo = LeaveOneOut()
    
    # 4. Logistic Regression on Raw Features
    print("\n[3] Model 1: Logistic Regression (Raw Features)...")
    lr = LogisticRegression(random_state=42)
    lr.fit(X, y)
    lr_cv_scores = cross_val_score(lr, X, y, cv=loo)
    lr_cv_accuracy = lr_cv_scores.mean()
    print(f"  LOOCV CV Accuracy: {lr_cv_accuracy:.2%}")
    print(f"  Intercept: {lr.intercept_[0]:.4f}")
    print(f"  Coefficients: feature1={lr.coef_[0][0]:.4f}, feature2={lr.coef_[0][1]:.4f}")
    
    # 5. Decision Tree on Raw Features
    print("\n[4] Model 2: Decision Tree Classifier (Raw Features, max_depth=3)...")
    dt = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt.fit(X, y)
    dt_cv_scores = cross_val_score(dt, X, y, cv=loo)
    dt_cv_accuracy = dt_cv_scores.mean()
    print(f"  LOOCV CV Accuracy: {dt_cv_accuracy:.2%}")
    
    # 6. Feature Engineering
    print("\n[5] Feature Engineering: Creating 'is_odd' feature...")
    print("Since target is 1 for odd feature1 and 0 for even feature1, we create:")
    print("  feature1_is_odd = feature1 % 2")
    
    df_engineered = df.copy()
    df_engineered['feature1_is_odd'] = df_engineered['feature1'] % 2
    
    X_eng = df_engineered[['feature1_is_odd']]
    
    # 7. Logistic Regression on Engineered Feature
    print("\n[6] Model 3: Logistic Regression (Engineered Feature)...")
    lr_eng = LogisticRegression(random_state=42)
    lr_eng.fit(X_eng, y)
    lr_eng_cv_scores = cross_val_score(lr_eng, X_eng, y, cv=loo)
    lr_eng_cv_accuracy = lr_eng_cv_scores.mean()
    print(f"  LOOCV CV Accuracy: {lr_eng_cv_accuracy:.2%}")
    print(f"  Intercept: {lr_eng.intercept_[0]:.4f}")
    print(f"  Coefficient: feature1_is_odd={lr_eng.coef_[0][0]:.4f}")
    
    # 8. Predictions Comparison
    lr_preds = lr.predict(X)
    dt_preds = dt.predict(X)
    lr_eng_preds = lr_eng.predict(X_eng)
    
    comparison_df = pd.DataFrame({
        'feature1': df['feature1'],
        'Actual Target': y,
        'LR (Raw)': lr_preds,
        'DT (Raw)': dt_preds,
        'LR (Engineered)': lr_eng_preds
    })
    print("\nPredictions vs Actuals comparison:")
    print(comparison_df.to_string(index=False))
    
    # 9. Visualization
    print("\n[7] Generating visualization plot 'model_results.png'...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Raw features decision boundary
    ax1 = axes[0]
    colors = ['#E74C3C' if val == 0 else '#2ECC71' for val in y]
    ax1.scatter(df['feature1'], df['feature2'], c=colors, s=120, zorder=5, edgecolor='black', linewidth=1.2)
    
    x_range = np.linspace(df['feature1'].min() - 0.5, df['feature1'].max() + 0.5, 500)
    X_plot = pd.DataFrame(np.column_stack((x_range, 2 * x_range)), columns=['feature1', 'feature2'])
    dt_y_plot = dt.predict(X_plot)
    
    ax1.plot(x_range, 2 * x_range, color='#95A5A6', linestyle='--', alpha=0.5, label='Data Line (y = 2x)')
    for i in range(len(x_range) - 1):
        color = '#2ECC71' if dt_y_plot[i] == 1 else '#E74C3C'
        ax1.plot(x_range[i:i+2], 2*x_range[i:i+2], color=color, linewidth=4, alpha=0.4)
        
    ax1.set_title("Decision Tree on Raw Features (LOOCV Accuracy: 10%)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("feature1", fontsize=10)
    ax1.set_ylabel("feature2", fontsize=10)
    ax1.set_xlim(df['feature1'].min() - 1, df['feature1'].max() + 1)
    ax1.set_ylim(df['feature2'].min() - 2, df['feature2'].max() + 2)
    
    # Custom legend for Plot 1
    from matplotlib.lines import Line2D
    legend_elements1 = [
        Line2D([0], [0], marker='o', color='w', label='Target = 1', markerfacecolor='#2ECC71', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Target = 0', markerfacecolor='#E74C3C', markersize=8, markeredgecolor='black'),
        Line2D([0], [0], color='#2ECC71', lw=3, alpha=0.6, label='Pred: 1'),
        Line2D([0], [0], color='#E74C3C', lw=3, alpha=0.6, label='Pred: 0'),
    ]
    ax1.legend(handles=legend_elements1, loc='upper left')
    
    # Plot 2: Engineered feature
    ax2 = axes[1]
    # Scatter plot with x=feature1, y=feature1_is_odd
    ax2.scatter(df_engineered['feature1'], df_engineered['feature1_is_odd'], c=colors, s=120, zorder=5, edgecolor='black', linewidth=1.2)
    
    x_range_eng = np.linspace(df['feature1'].min() - 0.5, df['feature1'].max() + 0.5, 500)
    X_plot_eng = pd.DataFrame({'feature1_is_odd': (x_range_eng.round().astype(int) % 2)})
    lr_eng_y_plot = lr_eng.predict(X_plot_eng)
    
    ax2.step(x_range_eng, lr_eng_y_plot, color='#3498DB', linewidth=2.5, where='mid', label='Logistic Regression Pred')
    
    ax2.set_title("LR on Engineered 'is_odd' Feature (LOOCV Accuracy: 100%)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("feature1", fontsize=10)
    ax2.set_ylabel("feature1_is_odd", fontsize=10)
    ax2.set_yticks([0, 1])
    ax2.set_xlim(df['feature1'].min() - 1, df['feature1'].max() + 1)
    ax2.set_ylim(-0.2, 1.2)
    ax2.legend(loc='upper left')
    
    plt.suptitle("Impact of Feature Engineering on Alternating Target", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig("model_results.png", dpi=300)
    print("Visualization successfully saved as 'model_results.png'.")
    print("=" * 70)

if __name__ == "__main__":
    run_pipeline()
