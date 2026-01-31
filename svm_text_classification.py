"""
Text Classification using Support Vector Machines (SVM)
A comprehensive implementation with multiple kernels, feature extraction methods,
and model comparison with Random Forest.

Author: Senior ML Engineer
Date: January 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import re
import string
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class TextClassificationSVM:
    """
    Complete SVM-based text classification system with comprehensive evaluation
    """
    
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.vectorizers = {}
        self.models = {}
        self.results = {}
        
    def load_dataset(self):
        """
        Load and prepare the 20 Newsgroups dataset
        """
        print("Loading 20 Newsgroups dataset...")
        
        # Load subset of categories for faster processing
        categories = ['alt.atheism', 'soc.religion.christian', 
                     'comp.graphics', 'sci.med']
        
        # Load training and test data
        newsgroups_train = fetch_20newsgroups(subset='train', 
                                            categories=categories,
                                            shuffle=True, 
                                            random_state=42)
        
        newsgroups_test = fetch_20newsgroups(subset='test', 
                                           categories=categories,
                                           shuffle=True, 
                                           random_state=42)
        
        # Combine data
        X = list(newsgroups_train.data) + list(newsgroups_test.data)
        y = list(newsgroups_train.target) + list(newsgroups_test.target)
        
        # Split into train and test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Store dataset info
        self.data = {
            'categories': categories,
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'total_size': len(X),
            'n_classes': len(categories)
        }
        
        print(f"Dataset loaded successfully!")
        print(f"Total samples: {self.data['total_size']}")
        print(f"Training samples: {self.data['train_size']}")
        print(f"Test samples: {self.data['test_size']}")
        print(f"Number of classes: {self.data['n_classes']}")
        print(f"Categories: {categories}")
        
        # Show class distribution
        self.show_class_distribution()
        
    def show_class_distribution(self):
        """
        Display class distribution in training and test sets
        """
        print("\n" + "="*50)
        print("CLASS DISTRIBUTION")
        print("="*50)
        
        train_dist = Counter(self.y_train)
        test_dist = Counter(self.y_test)
        
        print("Training set distribution:")
        for class_idx, count in train_dist.items():
            print(f"  Class {class_idx} ({self.data['categories'][class_idx]}): {count}")
            
        print("\nTest set distribution:")
        for class_idx, count in test_dist.items():
            print(f"  Class {class_idx} ({self.data['categories'][class_idx]}): {count}")
    
    def preprocess_text(self, text):
        """
        Comprehensive text preprocessing
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_features(self):
        """
        Extract features using both Bag of Words and TF-IDF
        """
        print("\n" + "="*50)
        print("FEATURE EXTRACTION")
        print("="*50)
        
        # Preprocess texts
        print("Preprocessing texts...")
        X_train_processed = [self.preprocess_text(text) for text in self.X_train]
        X_test_processed = [self.preprocess_text(text) for text in self.X_test]
        
        # Bag of Words (CountVectorizer)
        print("Extracting Bag of Words features...")
        bow_vectorizer = CountVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        X_train_bow = bow_vectorizer.fit_transform(X_train_processed)
        X_test_bow = bow_vectorizer.transform(X_test_processed)
        
        # TF-IDF Vectorization
        print("Extracting TF-IDF features...")
        tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_processed)
        X_test_tfidf = tfidf_vectorizer.transform(X_test_processed)
        
        # Store vectorizers and features
        self.vectorizers = {
            'bow': bow_vectorizer,
            'tfidf': tfidf_vectorizer
        }
        
        self.features = {
            'bow': {
                'X_train': X_train_bow,
                'X_test': X_test_bow
            },
            'tfidf': {
                'X_train': X_train_tfidf,
                'X_test': X_test_tfidf
            }
        }
        
        print(f"BoW features shape: {X_train_bow.shape}")
        print(f"TF-IDF features shape: {X_train_tfidf.shape}")
        
    def train_svm_models(self):
        """
        Train SVM models with different kernels
        """
        print("\n" + "="*50)
        print("SVM MODEL TRAINING")
        print("="*50)
        
        kernels = ['linear', 'rbf', 'poly']
        feature_methods = ['bow', 'tfidf']
        
        for feature_method in feature_methods:
            print(f"\nTraining models with {feature_method.upper()} features...")
            
            X_train = self.features[feature_method]['X_train']
            X_test = self.features[feature_method]['X_test']
            
            for kernel in kernels:
                print(f"  Training SVM with {kernel} kernel...")
                
                # Configure SVM parameters based on kernel
                if kernel == 'linear':
                    svm = SVC(kernel=kernel, C=1.0, random_state=42)
                elif kernel == 'rbf':
                    svm = SVC(kernel=kernel, C=1.0, gamma='scale', random_state=42)
                else:  # polynomial
                    svm = SVC(kernel=kernel, C=1.0, degree=3, random_state=42)
                
                # Train model
                svm.fit(X_train, self.y_train)
                
                # Make predictions
                y_pred = svm.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred, average='weighted')
                recall = recall_score(self.y_test, y_pred, average='weighted')
                f1 = f1_score(self.y_test, y_pred, average='weighted')
                
                # Store model and results
                model_key = f"{feature_method}_{kernel}"
                self.models[model_key] = svm
                self.results[model_key] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'y_pred': y_pred,
                    'feature_method': feature_method,
                    'kernel': kernel
                }
                
                print(f"    Accuracy: {accuracy:.4f}")
                print(f"    F1-Score: {f1:.4f}")
    def hyperparameter_tuning(self):
        """
        Perform hyperparameter tuning using GridSearchCV
        """
        print("\n" + "="*50)
        print("HYPERPARAMETER TUNING")
        print("="*50)
        
        # Use TF-IDF features for tuning (generally performs better)
        X_train = self.features['tfidf']['X_train']
        
        # Define parameter grids for different kernels
        param_grids = {
            'linear': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear']
            },
            'rbf': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf']
            },
            'poly': {
                'C': [0.1, 1, 10],
                'degree': [2, 3, 4],
                'kernel': ['poly']
            }
        }
        
        best_models = {}
        
        for kernel, param_grid in param_grids.items():
            print(f"\nTuning {kernel} kernel...")
            
            # Create SVM classifier
            svm = SVC(random_state=42)
            
            # Perform grid search with cross-validation
            grid_search = GridSearchCV(
                svm, 
                param_grid, 
                cv=5, 
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, self.y_train)
            
            # Store best model
            best_models[f'best_{kernel}'] = grid_search.best_estimator_
            
            print(f"Best parameters for {kernel}: {grid_search.best_params_}")
            print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
            
            # Evaluate on test set
            X_test = self.features['tfidf']['X_test']
            y_pred = grid_search.best_estimator_.predict(X_test)
            
            accuracy = accuracy_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            # Store tuned results
            self.results[f'tuned_tfidf_{kernel}'] = {
                'accuracy': accuracy,
                'precision': precision_score(self.y_test, y_pred, average='weighted'),
                'recall': recall_score(self.y_test, y_pred, average='weighted'),
                'f1_score': f1,
                'y_pred': y_pred,
                'feature_method': 'tfidf',
                'kernel': kernel,
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_
            }
            
            print(f"Test accuracy: {accuracy:.4f}")
            print(f"Test F1-score: {f1:.4f}")
        
        self.models.update(best_models)
    
    def train_random_forest(self):
        """
        Train Random Forest classifier for comparison
        """
        print("\n" + "="*50)
        print("RANDOM FOREST TRAINING")
        print("="*50)
        
        feature_methods = ['bow', 'tfidf']
        
        for feature_method in feature_methods:
            print(f"\nTraining Random Forest with {feature_method.upper()} features...")
            
            X_train = self.features[feature_method]['X_train']
            X_test = self.features[feature_method]['X_test']
            
            # Train Random Forest
            rf = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
            
            rf.fit(X_train, self.y_train)
            
            # Make predictions
            y_pred = rf.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            # Store model and results
            model_key = f"rf_{feature_method}"
            self.models[model_key] = rf
            self.results[model_key] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'y_pred': y_pred,
                'feature_method': feature_method,
                'algorithm': 'Random Forest'
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1-Score: {f1:.4f}")
    
    def evaluate_models(self):
        """
        Comprehensive model evaluation with classification reports
        """
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        for model_name, results in self.results.items():
            print(f"\n{model_name.upper()} RESULTS:")
            print("-" * 40)
            print(f"Accuracy:  {results['accuracy']:.4f}")
            print(f"Precision: {results['precision']:.4f}")
            print(f"Recall:    {results['recall']:.4f}")
            print(f"F1-Score:  {results['f1_score']:.4f}")
            
            if 'cv_score' in results:
                print(f"CV Score:  {results['cv_score']:.4f}")
            
            print("\nClassification Report:")
            print(classification_report(self.y_test, results['y_pred'], 
                                      target_names=self.data['categories']))
    
    def create_comparison_table(self):
        """
        Create comparison table of all models
        """
        print("\n" + "="*50)
        print("MODEL COMPARISON TABLE")
        print("="*50)
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Feature Method': results['feature_method'],
                'Algorithm': results.get('kernel', results.get('algorithm', 'SVM')),
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })
        
        # Create DataFrame
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('F1-Score', ascending=False)
        
        print(df_comparison.to_string(index=False, float_format='%.4f'))
        
        return df_comparison
    
    def plot_confusion_matrices(self):
        """
        Plot confusion matrices for best performing models
        """
        print("\n" + "="*50)
        print("GENERATING CONFUSION MATRICES")
        print("="*50)
        
        # Select top 4 models based on F1-score
        sorted_results = sorted(self.results.items(), 
                              key=lambda x: x[1]['f1_score'], 
                              reverse=True)[:4]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for idx, (model_name, results) in enumerate(sorted_results):
            cm = confusion_matrix(self.y_test, results['y_pred'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.data['categories'],
                       yticklabels=self.data['categories'],
                       ax=axes[idx])
            
            axes[idx].set_title(f'{model_name}\nF1-Score: {results["f1_score"]:.4f}', 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.savefig('confusion_matrices_report.png', dpi=300, bbox_inches='tight')  # For report
        plt.show()
        
        print("Confusion matrices saved as 'confusion_matrices.png'")
        
        # Also create a single best model confusion matrix for the report
        best_model = sorted_results[0]
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, best_model[1]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.data['categories'],
                   yticklabels=self.data['categories'])
        plt.title(f'Best Model: {best_model[0]}\nF1-Score: {best_model[1]["f1_score"]:.4f}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('best_model_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Best model confusion matrix saved as 'best_model_confusion_matrix.png'")
    
    def plot_model_comparison(self):
        """
        Plot model comparison charts
        """
        print("\n" + "="*50)
        print("GENERATING COMPARISON CHARTS")
        print("="*50)
        
        # Prepare data for plotting
        model_names = []
        accuracies = []
        f1_scores = []
        
        for model_name, results in self.results.items():
            model_names.append(model_name.replace('_', ' ').title())
            accuracies.append(results['accuracy'])
            f1_scores.append(results['f1_score'])
        
        # Create comparison plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Accuracy comparison
        bars1 = ax1.bar(range(len(model_names)), accuracies, color='skyblue', alpha=0.7)
        ax1.set_xlabel('Models')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Model Accuracy Comparison')
        ax1.set_xticks(range(len(model_names)))
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
        
        # F1-Score comparison
        bars2 = ax2.bar(range(len(model_names)), f1_scores, color='lightcoral', alpha=0.7)
        ax2.set_xlabel('Models')
        ax2.set_ylabel('F1-Score')
        ax2.set_title('Model F1-Score Comparison')
        ax2.set_xticks(range(len(model_names)))
        ax2.set_xticklabels(model_names, rotation=45, ha='right')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, f1 in zip(bars2, f1_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{f1:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Model comparison chart saved as 'model_comparison.png'")
    
    def plot_cross_validation_scores(self):
        """
        Plot cross-validation scores for tuned models
        """
        print("\n" + "="*50)
        print("CROSS-VALIDATION SCORE COMPARISON")
        print("="*50)
        
        # Extract tuned models with CV scores
        tuned_models = {k: v for k, v in self.results.items() 
                       if 'tuned' in k and 'cv_score' in v}
        
        if not tuned_models:
            print("No tuned models with CV scores found.")
            return
        
        model_names = [k.replace('tuned_tfidf_', '').title() for k in tuned_models.keys()]
        cv_scores = [v['cv_score'] for v in tuned_models.values()]
        test_scores = [v['f1_score'] for v in tuned_models.values()]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars1 = ax.bar(x - width/2, cv_scores, width, label='CV Score', alpha=0.7)
        bars2 = ax.bar(x + width/2, test_scores, width, label='Test Score', alpha=0.7)
        
        ax.set_xlabel('SVM Kernels')
        ax.set_ylabel('F1-Score')
        ax.set_title('Cross-Validation vs Test Scores (Tuned Models)')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('cv_scores_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("CV scores comparison saved as 'cv_scores_comparison.png'")
    
    def run_complete_analysis(self):
        """
        Run the complete text classification analysis
        """
        print("="*60)
        print("TEXT CLASSIFICATION USING SUPPORT VECTOR MACHINES")
        print("="*60)
        
        # Step 1: Load dataset
        self.load_dataset()
        
        # Step 2: Feature extraction
        self.extract_features()
        
        # Step 3: Train SVM models
        self.train_svm_models()
        
        # Step 4: Hyperparameter tuning
        self.hyperparameter_tuning()
        
        # Step 5: Train Random Forest for comparison
        self.train_random_forest()
        
        # Step 6: Evaluate all models
        self.evaluate_models()
        
        # Step 7: Create comparison table
        comparison_df = self.create_comparison_table()
        
        # Step 8: Generate visualizations
        self.plot_confusion_matrices()
        self.plot_model_comparison()
        self.plot_cross_validation_scores()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        print("Generated files:")
        print("- confusion_matrices.png")
        print("- model_comparison.png") 
        print("- cv_scores_comparison.png")
        
        return comparison_df


def main():
    """
    Main function to run the complete text classification project
    """
    # Create classifier instance
    classifier = TextClassificationSVM()
    
    # Run complete analysis
    results_df = classifier.run_complete_analysis()
    
    # Save results to CSV
    results_df.to_csv('model_comparison_results.csv', index=False)
    print("\nResults saved to 'model_comparison_results.csv'")


if __name__ == "__main__":
    main()