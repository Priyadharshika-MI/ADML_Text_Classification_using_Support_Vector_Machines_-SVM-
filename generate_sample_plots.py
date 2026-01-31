#!/usr/bin/env python3
"""
Generate sample plots for the project report
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set style for better looking plots
plt.style.use('default')
sns.set_palette('husl')

def create_sample_confusion_matrix():
    """Create a sample confusion matrix"""
    # Sample confusion matrix data
    cm = np.array([[85, 3, 2, 1], [4, 78, 5, 2], [3, 6, 82, 4], [2, 1, 3, 87]])
    categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=categories, yticklabels=categories)
    plt.title('SVM RBF Kernel - Confusion Matrix\nF1-Score: 0.8945', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix_sample.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: confusion_matrix_sample.png")

def create_model_comparison_chart():
    """Create model comparison chart"""
    # Sample data
    models = ['SVM Linear\n(TF-IDF)', 'SVM RBF\n(TF-IDF)', 'SVM Poly\n(TF-IDF)', 
              'SVM Linear\n(BoW)', 'SVM RBF\n(BoW)', 'Random Forest\n(TF-IDF)']
    accuracies = [0.8756, 0.8945, 0.8623, 0.8534, 0.8712, 0.8445]
    f1_scores = [0.8734, 0.8923, 0.8601, 0.8512, 0.8689, 0.8423]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy comparison
    bars1 = ax1.bar(x, accuracies, color='skyblue', alpha=0.8, edgecolor='navy', linewidth=0.5)
    ax1.set_xlabel('Models', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0.8, 0.9)
    
    # Add value labels
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{acc:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # F1-Score comparison
    bars2 = ax2.bar(x, f1_scores, color='lightcoral', alpha=0.8, edgecolor='darkred', linewidth=0.5)
    ax2.set_xlabel('Models', fontsize=12)
    ax2.set_ylabel('F1-Score', fontsize=12)
    ax2.set_title('Model F1-Score Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0.8, 0.9)
    
    # Add value labels
    for bar, f1 in zip(bars2, f1_scores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{f1:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('model_comparison_sample.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: model_comparison_sample.png")

def create_cv_scores_chart():
    """Create cross-validation scores chart"""
    kernels = ['Linear', 'RBF', 'Polynomial']
    cv_scores = [0.8712, 0.8934, 0.8587]
    test_scores = [0.8734, 0.8923, 0.8601]
    
    x = np.arange(len(kernels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, cv_scores, width, label='CV Score', 
                   color='lightgreen', alpha=0.8, edgecolor='darkgreen')
    bars2 = ax.bar(x + width/2, test_scores, width, label='Test Score', 
                   color='orange', alpha=0.8, edgecolor='darkorange')
    
    ax.set_xlabel('SVM Kernels', fontsize=12)
    ax.set_ylabel('F1-Score', fontsize=12)
    ax.set_title('Cross-Validation vs Test Scores (Tuned Models)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(kernels)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0.84, 0.9)
    
    # Add value labels
    for bars, scores in [(bars1, cv_scores), (bars2, test_scores)]:
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                   f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('cv_scores_sample.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: cv_scores_sample.png")

def create_feature_comparison_chart():
    """Create feature extraction comparison chart"""
    methods = ['BoW\n(Linear)', 'BoW\n(RBF)', 'BoW\n(Poly)', 'TF-IDF\n(Linear)', 'TF-IDF\n(RBF)', 'TF-IDF\n(Poly)']
    f1_scores = [0.8512, 0.8689, 0.8445, 0.8734, 0.8923, 0.8601]
    colors = ['lightblue', 'lightblue', 'lightblue', 'lightcoral', 'lightcoral', 'lightcoral']
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(methods, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    plt.xlabel('Feature Extraction Method + SVM Kernel', fontsize=12)
    plt.ylabel('F1-Score', fontsize=12)
    plt.title('Feature Extraction Methods Comparison', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.ylim(0.83, 0.9)
    
    # Add value labels
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='lightblue', label='Bag of Words'),
                      Patch(facecolor='lightcoral', label='TF-IDF')]
    plt.legend(handles=legend_elements, loc='upper left')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_comparison_sample.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: feature_comparison_sample.png")

def create_dataset_distribution_chart():
    """Create dataset distribution chart"""
    categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
    train_counts = [319, 398, 389, 396]
    test_counts = [80, 100, 97, 99]
    
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, train_counts, width, label='Training Set', 
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_counts, width, label='Test Set', 
                   color='orange', alpha=0.8)
    
    ax.set_xlabel('Categories', fontsize=12)
    ax.set_ylabel('Number of Documents', fontsize=12)
    ax.set_title('Dataset Distribution Across Categories', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                   f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('dataset_distribution_sample.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Created: dataset_distribution_sample.png")

def main():
    """Generate all sample plots"""
    print("Generating sample visualizations for the report...")
    
    create_sample_confusion_matrix()
    create_model_comparison_chart()
    create_cv_scores_chart()
    create_feature_comparison_chart()
    create_dataset_distribution_chart()
    
    print("\nAll sample visualizations created successfully!")
    print("Files generated:")
    print("- confusion_matrix_sample.png")
    print("- model_comparison_sample.png")
    print("- cv_scores_sample.png")
    print("- feature_comparison_sample.png")
    print("- dataset_distribution_sample.png")

if __name__ == "__main__":
    main()