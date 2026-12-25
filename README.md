# Loan Default Prediction System

## Project Overview

The Loan Default Prediction System is a Machine Learning project designed to predict whether a borrower is likely to default on a loan.

The system uses applicant information such as income, age, loan amount, credit score, employment history, and other financial details.

## Problem Statement

Financial institutions face challenges when assessing loan applications and identifying borrowers who may fail to repay their loans.

This project uses Machine Learning to predict loan default risk based on applicant information.

## Project Objectives

- Explore and understand loan applicant data.
- Perform data cleaning and preprocessing.
- Train and compare Machine Learning models.
- Evaluate model performance.
- Deploy the selected model using Streamlit.

## Dataset Description

The dataset contains 255,347 records and 18 columns.

The target variable is `Default`:

- 0 = No Default
- 1 = Default

Note: The dataset is synthetically generated and is used for educational purposes.

## Data Preprocessing

1. Removed the LoanID column.
2. Checked missing values.
3. Converted categorical variables using One-Hot Encoding.
4. Separated features and target variables.
5. Split the dataset into training and testing sets using an 80:20 ratio.
6. Used stratified sampling.

## Machine Learning Models

Three classification algorithms were trained:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

## Model Evaluation

| Model | Accuracy | F1 Score |
|---|---:|---:|
| Logistic Regression | 67.56% | 32.69% |
| Random Forest | 72.96% | 35.29% |
| XGBoost | 70.36% | 34.37% |

### Selected Model

Random Forest Classifier was selected because it achieved the highest accuracy and F1 score among the three models tested.

## Application Features

- Enter applicant information.
- Provide financial and employment details.
- Predict loan default risk.
- Display the predicted result.
- Display estimated default probability.

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- XGBoost
- Joblib
- Streamlit
- GitHub
- Streamlit Community Cloud

## Project Files

```text
Loan-Default-Prediction-System/
|
|-- app.py
|-- loan_default_model.pkl
|-- model_columns.pkl
|-- requirements.txt
|-- README.md
|-- Loan_Default_Prediction_System.ipynb
