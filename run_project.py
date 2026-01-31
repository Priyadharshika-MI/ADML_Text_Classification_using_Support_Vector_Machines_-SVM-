#!/usr/bin/env python3
"""
Quick runner script for the SVM Text Classification project
This script provides a simple interface to run the complete analysis
"""

import sys
import os
from svm_text_classification import TextClassificationSVM

def check_requirements():
    """Check if required packages are installed"""
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nPlease install missing packages using:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Main function to run the project"""
    print("="*60)
    print("SVM TEXT CLASSIFICATION PROJECT")
    print("="*60)
    
    # Check requirements
    if not check_requirements():
        sys.exit(1)
    
    print("All required packages are installed.")
    print("Starting text classification analysis...\n")
    
    try:
        # Create and run classifier
        classifier = TextClassificationSVM()
        results_df = classifier.run_complete_analysis()
        
        print("\n" + "="*60)
        print("PROJECT COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nGenerated files:")
        print("- model_comparison_results.csv")
        print("- confusion_matrices.png")
        print("- model_comparison.png")
        print("- cv_scores_comparison.png")
        print("- project_report.md")
        
        print("\nTop 3 performing models:")
        top_models = results_df.head(3)
        for idx, row in top_models.iterrows():
            print(f"{idx+1}. {row['Model']} - F1-Score: {row['F1-Score']:.4f}")
        
    except Exception as e:
        print(f"Error occurred during execution: {str(e)}")
        print("Please check the error message and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()