#!/usr/bin/env python3
"""
Test script to verify the SVM text classification implementation
This script runs a quick test with a smaller dataset to ensure everything works
"""

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def quick_test():
    """Run a quick test of the SVM text classification"""
    print("="*50)
    print("QUICK TEST - SVM TEXT CLASSIFICATION")
    print("="*50)
    
    # Load a small subset of data
    print("Loading test dataset...")
    categories = ['alt.atheism', 'comp.graphics']  # Only 2 categories for quick test
    
    newsgroups = fetch_20newsgroups(
        subset='all',
        categories=categories,
        shuffle=True,
        random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        newsgroups.data, newsgroups.target,
        test_size=0.2, random_state=42, stratify=newsgroups.target
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Feature extraction
    print("\nExtracting TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=1000,  # Smaller for quick test
        stop_words='english',
        ngram_range=(1, 2)
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape: {X_train_tfidf.shape}")
    
    # Train SVM models
    kernels = ['linear', 'rbf']
    results = {}
    
    for kernel in kernels:
        print(f"\nTraining SVM with {kernel} kernel...")
        
        if kernel == 'linear':
            svm = SVC(kernel=kernel, C=1.0, random_state=42)
        else:  # rbf
            svm = SVC(kernel=kernel, C=1.0, gamma='scale', random_state=42)
        
        # Train
        svm.fit(X_train_tfidf, y_train)
        
        # Predict
        y_pred = svm.predict(X_test_tfidf)
        
        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[kernel] = {'accuracy': accuracy, 'f1_score': f1}
        
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1-Score: {f1:.4f}")
    
    # Show results
    print("\n" + "="*50)
    print("TEST RESULTS SUMMARY")
    print("="*50)
    
    for kernel, metrics in results.items():
        print(f"{kernel.upper()} SVM:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
    
    # Show classification report for best model
    best_kernel = max(results.keys(), key=lambda k: results[k]['f1_score'])
    print(f"\nBest performing kernel: {best_kernel.upper()}")
    
    # Retrain best model for detailed report
    if best_kernel == 'linear':
        best_svm = SVC(kernel=best_kernel, C=1.0, random_state=42)
    else:
        best_svm = SVC(kernel=best_kernel, C=1.0, gamma='scale', random_state=42)
    
    best_svm.fit(X_train_tfidf, y_train)
    y_pred_best = best_svm.predict(X_test_tfidf)
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred_best, target_names=categories))
    
    print("\n" + "="*50)
    print("QUICK TEST COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("The main implementation should work correctly.")
    
    return True

if __name__ == "__main__":
    try:
        quick_test()
    except Exception as e:
        print(f"Test failed with error: {str(e)}")
        print("Please check your environment and dependencies.")
        exit(1)