import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')  

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score, precision_recall_curve)
from sklearn.decomposition import PCA
from pandas.plotting import scatter_matrix

def main():
    print("DIABETES CLASSIFICATION USING KNN")
    
    print("\n📂 Loading the dataset...")
    
    try:
        diabetes_data = pd.read_csv('diabetes.csv')
        print("✅ Dataset loaded successfully!")
    except FileNotFoundError:
        print("❌ Error: 'diabetes.csv' not found.")
        print("Creating sample dataset for demonstration...")
        np.random.seed(42)
        n_samples = 768
        data = {
            'Pregnancies': np.random.randint(0, 17, n_samples),
            'Glucose': np.random.randint(0, 200, n_samples),
            'BloodPressure': np.random.randint(0, 122, n_samples),
            'SkinThickness': np.random.randint(0, 100, n_samples),
            'Insulin': np.random.randint(0, 850, n_samples),
            'BMI': np.random.uniform(0, 67, n_samples),
            'DiabetesPedigreeFunction': np.random.uniform(0.08, 2.5, n_samples),
            'Age': np.random.randint(21, 81, n_samples),
            'Outcome': np.random.randint(0, 2, n_samples)
        }
        diabetes_data = pd.DataFrame(data)
        diabetes_data.to_csv('diabetes.csv', index=False)
        print("Sample dataset created and saved as 'diabetes.csv'")
    
    print("\nFirst 5 rows of the dataset:")
    print(diabetes_data.head())
    
    print("\nDataset Info:")
    diabetes_data.info(verbose=True)
    
    print("\nBasic Statistics:")
    print(diabetes_data.describe())

    print("\nTransposed Statistics:")
    print(diabetes_data.describe().T)
    
    print("DATA CLEANING")
    
    diabetes_data_copy = diabetes_data.copy(deep=True)
    
    zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    diabetes_data_copy[zero_columns] = diabetes_data_copy[zero_columns].replace(0, np.nan)
    
    print("Missing values after replacing zeros with NaN:")
    missing_counts = diabetes_data_copy.isnull().sum()
    print(missing_counts[missing_counts > 0])
    
    print("\nGenerating histograms...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    fig.suptitle('Feature Distributions: Original vs After Zero Replacement', fontsize=14, y=1.02)
    
    for i, col in enumerate(diabetes_data.columns[:-1]):
        ax = axes[i//3, i%3]
        diabetes_data[col].hist(ax=ax, bins=20, alpha=0.5, color='blue', label='Original')
        diabetes_data_copy[col].hist(ax=ax, bins=20, alpha=0.5, color='red', label='After NaN')
        ax.set_title(col)
        if i == 0:  
            ax.legend()
    
    plt.tight_layout()
    plt.savefig('feature_distributions_before_imputation.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'feature_distributions_before_imputation.png'")
    plt.close() 
    
    print("\nImputing missing values...")
    diabetes_data_copy['Glucose'].fillna(diabetes_data_copy['Glucose'].mean(), inplace=True)
    diabetes_data_copy['BloodPressure'].fillna(diabetes_data_copy['BloodPressure'].mean(), inplace=True)
    diabetes_data_copy['SkinThickness'].fillna(diabetes_data_copy['SkinThickness'].median(), inplace=True)
    diabetes_data_copy['Insulin'].fillna(diabetes_data_copy['Insulin'].median(), inplace=True)
    diabetes_data_copy['BMI'].fillna(diabetes_data_copy['BMI'].median(), inplace=True)
    
    print("Missing values imputed successfully!")
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    fig.suptitle('Feature Distributions After Imputation', fontsize=14, y=1.02)
    
    for i, col in enumerate(diabetes_data_copy.columns[:-1]):
        ax = axes[i//3, i%3]
        diabetes_data_copy[col].hist(ax=ax, bins=20, color='green', alpha=0.7)
        ax.set_title(col)
    
    plt.tight_layout()
    plt.savefig('feature_distributions_after_imputation.png', dpi=100, bbox_inches='tight')
    print("Saved: 'feature_distributions_after_imputation.png'")
    plt.close()
    
    print("Data Analysis")
    
    print(f"Dataset shape: {diabetes_data.shape}")

    print("\nClass Distribution:")
    outcome_counts = diabetes_data["Outcome"].value_counts()
    print(outcome_counts)
    
    plt.figure(figsize=(8, 5))
    colors = ['#0392cf', '#7bc043']
    bars = plt.bar(['No Diabetes (0)', 'Diabetes (1)'], 
                   outcome_counts.values, 
                   color=colors)
    plt.title("Diabetes Outcome Distribution")
    plt.ylabel("Count")
    
    for i, bar in enumerate(bars):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(outcome_counts.values[i]), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=100, bbox_inches='tight')
    print("Saved: 'class_distribution.png'")
    plt.close()
    
    print("\nGenerating correlation heatmaps...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    corr_original = diabetes_data.corr()
    sns.heatmap(corr_original, annot=True, cmap='RdYlGn', center=0, 
                square=True, fmt='.2f', cbar_kws={"shrink": 0.8}, ax=ax1)
    ax1.set_title('Original Data Correlation')
    
    corr_cleaned = diabetes_data_copy.corr()
    sns.heatmap(corr_cleaned, annot=True, cmap='RdYlGn', center=0,
                square=True, fmt='.2f', cbar_kws={"shrink": 0.8}, ax=ax2)
    ax2.set_title('Cleaned Data Correlation')
    
    plt.suptitle('Correlation Matrices Comparison', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('correlation_heatmaps.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'correlation_heatmaps.png'")
    plt.close()
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    features_to_plot = ['Glucose', 'BMI', 'Age', 'DiabetesPedigreeFunction']
    for idx, feature in enumerate(features_to_plot):
        ax = axes[idx//2, idx%2]
        diabetes_data_copy.boxplot(column=feature, by='Outcome', ax=ax)
        ax.set_title(f'{feature} by Diabetes Outcome')
        ax.set_xlabel('Outcome (0=No, 1=Yes)')
        ax.set_ylabel(feature)
        ax.get_figure().suptitle('')
    
    plt.suptitle('Feature Distributions by Diabetes Outcome', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('boxplots_by_outcome.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'boxplots_by_outcome.png'")
    plt.close()
    
    print("Data Preprocessing")
    
    print("Scaling features...")
    sc_X = StandardScaler()
    X = pd.DataFrame(sc_X.fit_transform(diabetes_data_copy.drop(["Outcome"], axis=1)),
                     columns=['Pregnancies', 'Glucose', 'BloodPressure', 
                             'SkinThickness', 'Insulin', 'BMI', 
                             'DiabetesPedigreeFunction', 'Age'])
    
    print("Features scaled successfully!")
    print("\nFeatures after scaling (first 3 rows):")
    print(X.head(3))
    
    y = diabetes_data_copy.Outcome
    print(f"\nTarget variable shape: {y.shape}")
    print(f"Class distribution:\n{y.value_counts()}")
    print(f"Positive class percentage: {y.mean():.1%}")
    
    print("\nSplitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1/3, 
                                                        random_state=42, stratify=y)
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    print(f"\nTraining class distribution:\n{y_train.value_counts()}")
    print(f"\nTesting class distribution:\n{y_test.value_counts()}")
    
    print("KNN classifier")
    
    print("\n🔍 Finding optimal k value...")
    test_scores = []
    train_scores = []
    
    for i in range(1, 15):
        knn = KNeighborsClassifier(i)
        knn.fit(X_train, y_train)
        train_scores.append(knn.score(X_train, y_train))
        test_scores.append(knn.score(X_test, y_test))
    
    max_train_score = max(train_scores)
    train_scores_ind = [i for i, v in enumerate(train_scores) if v == max_train_score]
    print('📈 Max train score {} % at k = {}'.format(max_train_score*100, 
          list(map(lambda x: x+1, train_scores_ind))))
    
    max_test_score = max(test_scores)
    test_scores_ind = [i for i, v in enumerate(test_scores) if v == max_test_score]
    print('📊 Max test score {} % at k = {}'.format(max_test_score*100, 
          list(map(lambda x: x+1, test_scores_ind))))
    
    plt.figure(figsize=(12, 5))
    plt.plot(range(1, 15), train_scores, marker='*', label='Train Score', linewidth=2)
    plt.plot(range(1, 15), test_scores, marker='o', label='Test Score', linewidth=2)
    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Accuracy')
    plt.title('KNN Model: Training vs Test Accuracy for Different k Values')
    plt.xticks(range(1, 15))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('knn_accuracy_vs_k.png', dpi=100, bbox_inches='tight')
    print("\n📊 Saved: 'knn_accuracy_vs_k.png'")
    plt.close()
    
    optimal_k = test_scores_ind[0] + 1 
    print(f"\n🚀 Training KNN model with k={optimal_k}...")
    knn = KNeighborsClassifier(optimal_k)
    knn.fit(X_train, y_train)
    knn_score = knn.score(X_test, y_test)
    print(f"✅ Model trained successfully!")
    print(f"📊 Test Accuracy: {knn_score:.3f}")
    
    print("\nVisualizing decision boundaries using PCA...")    
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
        X_pca, y, test_size=1/3, random_state=42, stratify=y
    )
    
    knn_pca = KNeighborsClassifier(n_neighbors=optimal_k)
    knn_pca.fit(X_train_pca, y_train_pca)
    
    h = 0.02 
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = knn_pca.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
    
    scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], 
                         c=y_train_pca, cmap='RdYlBu', 
                         edgecolor='black', s=50, alpha=0.7,
                         label='Training Data')
    
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(f'KNN Decision Boundary (k={optimal_k}) - PCA Reduced to 2D')
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.colorbar(scatter)
    plt.tight_layout()
    plt.savefig('decision_boundary.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'decision_boundary.png' (Alternative to mlxtend plot_decision_regions)")
    plt.close()

    print("EVALUATION METRICS")

    y_pred = knn.predict(X_test)
    y_pred_proba = knn.predict_proba(X_test)[:, 1]
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted 0', 'Predicted 1'],
                yticklabels=['Actual 0', 'Actual 1'])
    plt.title('Confusion Matrix Heatmap')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
    print("Saved: 'confusion_matrix.png'")
    plt.close()

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))
    
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.fill_between(fpr, tpr, alpha=0.3, color='orange')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'roc_curve.png'")
    plt.close()
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2)
    plt.fill_between(recall, precision, alpha=0.3, color='lightgreen')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('precision_recall_curve.png', dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"\nROC AUC Score: {roc_auc:.3f}")

    print("\nHYPERPARAMETER TUNING WITH GRID SEARCH")
    param_grid = {'n_neighbors': np.arange(1, 50)}
    knn_gs = KNeighborsClassifier()
    knn_cv = GridSearchCV(knn_gs, param_grid, cv=5, scoring='accuracy')
    knn_cv.fit(X_train, y_train)
    
    print("Grid Search completed!")
    print(f"Best Score: {knn_cv.best_score_:.3f}")
    print(f"Best Parameters: {knn_cv.best_params_}")
    
    cv_results = knn_cv.cv_results_
    mean_scores = cv_results['mean_test_score']
    k_values = param_grid['n_neighbors']
    
    plt.figure(figsize=(12, 5))
    plt.plot(k_values, mean_scores, marker='o', linewidth=2)
    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Cross-Validation Accuracy')
    plt.title('Grid Search CV Results for KNN')
    plt.xticks(np.arange(1, 50, 2))
    plt.grid(True, alpha=0.3)
    
    best_k = knn_cv.best_params_['n_neighbors']
    best_score = knn_cv.best_score_
    plt.axvline(x=best_k, color='red', linestyle='--', alpha=0.7, 
                label=f'Best k={best_k} (Score={best_score:.3f})')
    plt.legend()
    plt.tight_layout()
    plt.savefig('grid_search_results.png', dpi=100, bbox_inches='tight')
    print("📊 Saved: 'grid_search_results.png'")
    plt.close()
    
    final_k = knn_cv.best_params_['n_neighbors']
    print(f"🚀 Training final model with optimal k={final_k}...")
    
    final_knn = KNeighborsClassifier(n_neighbors=final_k)
    final_knn.fit(X_train, y_train)
    
    y_pred_final = final_knn.predict(X_test)
    final_accuracy = accuracy_score(y_test, y_pred_final)
    
    print(f"Final model trained successfully!")
    print(f"Test Accuracy: {final_accuracy:.3f}")
    
    print(f" Model Comparison:")
    print(f" Initial model (k={optimal_k}): {knn_score:.3f}")
    print(f" Tuned model (k={final_k}): {final_accuracy:.3f}")
    print(f" Improvement: {final_accuracy - knn_score:.3f}")

    print(f"\n📋 Final Classification Report:")
    print(classification_report(y_test, y_pred_final, target_names=['No Diabetes', 'Diabetes']))
    
    import joblib
    import os
    
    os.makedirs('models', exist_ok=True)
    
    joblib.dump(final_knn, 'models/diabetes_knn_model.pkl')
    joblib.dump(sc_X, 'models/scaler.pkl')
    
    print("Model saved as 'models/diabetes_knn_model.pkl'")
    print("Scaler saved as 'models/scaler.pkl'")
    
    print("sample prediction on a new patient data")
    
    sample_data = {
        'Pregnancies': [2],
        'Glucose': [138],
        'BloodPressure': [72],
        'SkinThickness': [35],
        'Insulin': [0],
        'BMI': [33.6],
        'DiabetesPedigreeFunction': [0.627],
        'Age': [50]
    }
    
    sample_df = pd.DataFrame(sample_data)
    
    sample_scaled = sc_X.transform(sample_df)
    
    sample_pred = final_knn.predict(sample_scaled)
    sample_prob = final_knn.predict_proba(sample_scaled)
    
    print(f"Sample Patient Data:")
    for col, val in sample_data.items():
        print(f"  {col}: {val[0]}")
    
    print(f"\Prediction Results:")
    print(f"  Predicted Class: {'Diabetes' if sample_pred[0] == 1 else 'No Diabetes'}")
    print(f"  Probability of No Diabetes: {sample_prob[0][0]:.1%}")
    print(f"  Probability of Diabetes: {sample_prob[0][1]:.1%}")
    
    risk_level = "High" if sample_prob[0][1] > 0.7 else "Medium" if sample_prob[0][1] > 0.4 else "Low"
    print(f"  Risk Level: {risk_level}")
    
    
if __name__ == "__main__":
    main()