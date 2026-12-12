# Loan Default Prediction – Credit Risk Classification System

## Project Overview

This project develops an end-to-end Machine Learning application to classify borrowers into good-credit and bad-credit categories using historical credit information.

The objective is to explore credit-risk classification, compare machine learning algorithms, optimize classification thresholds, and build an interactive prediction application using Streamlit.

## Dataset

- Dataset: German Credit Risk Dataset
- Source: OpenML – credit-g
- Observations: 1,000
- Original predictor variables: 20
- Target variable: `class`
- Good credit: 0
- Bad credit: 1

## Project Workflow

1. Data understanding and exploratory data analysis
2. Data preprocessing and feature engineering
3. Numerical feature scaling
4. Categorical feature encoding using One-Hot Encoding
5. Model development and comparison
6. Hyperparameter tuning using GridSearchCV
7. Classification threshold optimization
8. Model evaluation
9. SHAP explainability
10. Interactive Streamlit application

## Machine Learning Models

The following algorithms were explored:

- Logistic Regression
- Decision Tree
- Random Forest

Random Forest was selected for the final application following model comparison and hyperparameter tuning.

## Model Evaluation

The final classification model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

A classification threshold was selected using out-of-fold training predictions to balance precision and recall.

## Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) was used to interpret model predictions.

The analysis includes:

- Global feature importance
- SHAP Beeswarm Plot
- Individual borrower explanations
- SHAP Waterfall Plot

## Interactive Application

A Streamlit application allows users to:

- Enter borrower information
- Estimate bad-credit probability
- View the predicted credit category
- Explore individual SHAP explanations

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, SHAP, Plotly, Joblib, Streamlit and Jupyter Notebook.

## Project Structure

```text
Loan_Default_Prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
├── models/
├── notebooks/
├── reports/
└── src/
```

## Disclaimer

This is an educational machine learning project using a historical public dataset. The model output is an estimated classification probability, not a calibrated regulatory Probability of Default or an actual lending recommendation. The model is not validated for production lending decisions.

## Author

Developed as a portfolio project to demonstrate practical skills in Machine Learning, Credit Risk Analytics, Python and Explainable AI.