# Text Classification using Support Vector Machines (SVM)

A comprehensive machine learning project implementing text classification using Support Vector Machines with multiple kernels, feature extraction techniques, and model comparison.

## 🎯 Project Overview

This project implements a complete end-to-end text classification system that:
- Uses the 20 Newsgroups dataset for multi-class text classification
- Compares Bag of Words vs TF-IDF feature extraction
- Evaluates Linear, RBF, and Polynomial SVM kernels
- Performs hyperparameter tuning with GridSearchCV
- Includes Random Forest for performance comparison
- Generates comprehensive visualizations and analysis

## 📋 Requirements

- Python 3.7+
- Required packages (see `requirements.txt`):
  - numpy >= 1.21.0
  - pandas >= 1.3.0
  - scikit-learn >= 1.0.0
  - matplotlib >= 3.4.0
  - seaborn >= 0.11.0
  - scipy >= 1.7.0

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Analysis
```bash
python run_project.py
```

### 3. Run Individual Components
```bash
python svm_text_classification.py
```

## 📁 Project Structure

```
├── svm_text_classification.py       # Main implementation
├── run_project.py                   # Quick runner script
├── test_implementation.py           # Quick test script
├── generate_sample_plots.py         # Generate sample visualizations
├── generate_pdf_report.py           # Convert report to PDF
├── requirements.txt                 # Python dependencies
├── project_report.md               # Basic project report
├── project_report_with_images.md   # Enhanced report with images
├── README.md                       # This file
└── Generated Files:
    ├── model_comparison_results.csv
    ├── confusion_matrices.png
    ├── model_comparison.png
    ├── cv_scores_comparison.png
    ├── best_model_confusion_matrix.png
    ├── dataset_distribution_sample.png
    ├── feature_comparison_sample.png
    └── SVM_Text_Classification_Report.pdf (optional)
```

## 🔬 What the Project Does

### 1. Data Loading & Preprocessing
- Loads 20 Newsgroups dataset (4 categories)
- Performs comprehensive text preprocessing
- Shows dataset statistics and class distribution

### 2. Feature Extraction
- **Bag of Words (BoW)**: Token count vectors
- **TF-IDF**: Term frequency-inverse document frequency vectors
- Both with 5000 max features and bigrams

### 3. SVM Model Training
- **Linear Kernel**: Fast, interpretable
- **RBF Kernel**: Non-linear, flexible
- **Polynomial Kernel**: Captures polynomial relationships

### 4. Hyperparameter Tuning
- GridSearchCV with 5-fold cross-validation
- Optimizes C, gamma, and degree parameters
- Uses F1-weighted scoring for multi-class problems

### 5. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- Classification reports for detailed analysis
- Confusion matrices for error analysis

### 6. Comparison & Visualization
- Random Forest baseline comparison
- Performance comparison charts
- Cross-validation score analysis
- Confusion matrix heatmaps

## 🖼️ Report with Images

The project generates a comprehensive report with embedded visualizations:

### Generate Sample Visualizations:
```bash
python generate_sample_plots.py
```

### View Enhanced Report:
- **Markdown with Images:** `project_report_with_images.md`
- **Generate PDF Report:** `python generate_pdf_report.py` (requires pandoc)

### Generated Visualizations:
1. **Dataset Distribution Chart** - Shows class balance across categories
2. **Feature Extraction Comparison** - BoW vs TF-IDF performance
3. **Cross-Validation Analysis** - CV vs test score comparison
4. **Model Performance Comparison** - Accuracy and F1-score charts
5. **Confusion Matrix** - Best model classification accuracy

All images are automatically referenced in the report and saved as high-resolution PNG files suitable for academic/professional presentations.

## 📊 Expected Results

The project typically shows:
1. **TF-IDF outperforms Bag of Words** across all models
2. **RBF kernel achieves highest F1-scores** when tuned
3. **Linear kernel provides good speed-accuracy tradeoff**
4. **Hyperparameter tuning significantly improves performance**

## 📈 Generated Outputs

### Files Created:
- `model_comparison_results.csv`: Detailed results table
- `confusion_matrices.png`: Confusion matrix heatmaps (4 best models)
- `model_comparison.png`: Accuracy and F1-score charts
- `cv_scores_comparison.png`: Cross-validation analysis
- `best_model_confusion_matrix.png`: Single best model confusion matrix
- `dataset_distribution_sample.png`: Dataset distribution chart
- `feature_comparison_sample.png`: Feature extraction comparison
- `SVM_Text_Classification_Report.pdf`: Complete PDF report (if pandoc installed)

### Console Output:
- Dataset statistics and class distribution
- Training progress for each model
- Hyperparameter tuning results
- Comprehensive evaluation metrics
- Model comparison table

## 🎓 Educational Value

This project demonstrates:
- **Text preprocessing** techniques for NLP
- **Feature extraction** methods (BoW vs TF-IDF)
- **SVM theory** and kernel functions
- **Hyperparameter tuning** best practices
- **Model evaluation** and comparison
- **Scientific reporting** and visualization

## 🔧 Customization Options

### Dataset:
- Modify `load_dataset()` to use different text datasets
- Adjust categories or sample sizes

### Preprocessing:
- Add stemming/lemmatization in `preprocess_text()`
- Include additional cleaning steps

### Models:
- Add more SVM kernels or parameters
- Include other classifiers (Naive Bayes, Logistic Regression)

### Evaluation:
- Add more metrics or visualization types
- Include statistical significance testing

## 📚 Learning Outcomes

After running this project, you'll understand:
1. How to implement text classification pipelines
2. The differences between feature extraction methods
3. SVM kernel selection and tuning strategies
4. Proper model evaluation and comparison techniques
5. How to create professional ML project reports

## 🐛 Troubleshooting

### Common Issues:

1. **Memory Error**: Reduce `max_features` in vectorizers
2. **Slow Training**: Use smaller parameter grids or fewer CV folds
3. **Import Errors**: Ensure all packages are installed correctly
4. **Dataset Download**: Check internet connection for 20 Newsgroups

### Performance Tips:
- Use `n_jobs=-1` for parallel processing
- Reduce dataset size for faster experimentation
- Use `verbose=1` in GridSearchCV for progress tracking

## 📖 Further Reading

- [Scikit-learn SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- [Text Feature Extraction Guide](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Cross-validation Best Practices](https://scikit-learn.org/stable/modules/cross_validation.html)

## 📄 License

This project is for educational purposes. Feel free to modify and use for learning.

---

**Author**: Senior ML Engineer  
**Date**: January 2026  
**Version**: 1.0