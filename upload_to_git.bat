@echo off
echo ============================================================
echo UPLOADING SVM TEXT CLASSIFICATION PROJECT TO GITHUB
echo ============================================================
echo.

echo Step 1: Adding all files to git...
git add .

echo.
echo Step 2: Committing changes...
git commit -m "Complete SVM Text Classification Project with Visualizations

- Implemented comprehensive SVM text classification system
- Added Linear, RBF, and Polynomial kernel support  
- Included BoW and TF-IDF feature extraction comparison
- Added hyperparameter tuning with GridSearchCV
- Generated professional visualizations and reports
- Included Random Forest baseline comparison
- Created comprehensive documentation and user guides"

echo.
echo Step 3: Pushing to GitHub repository...
git push -u origin main

echo.
echo ============================================================
echo UPLOAD COMPLETE!
echo ============================================================
echo Your project is now available at:
echo https://github.com/Priyadharshika-MI/ADML_Text_Classification_using_Support_Vector_Machines_-SVM-
echo.
pause