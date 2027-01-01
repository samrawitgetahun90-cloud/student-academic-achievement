# Regression-Based Prediction of Student Academic Achievement

## Project Overview

This project applies Data Mining and Machine Learning techniques to predict student academic achievement using academic, personal, and learning-related attributes.

The project was developed as part of the **Data Mining and Data Warehousing (INSC 4814)** course at the **University of Gondar, College of Informatics, Department of Information Science**, Academic Year 2026/2027.

The main objective is to analyze student-related data, identify important factors associated with academic achievement, and develop a regression-based predictive model.

## Project Objectives

- Explore and understand the student achievement dataset.
- Perform data cleaning and preprocessing.
- Apply feature engineering to improve the input features.
- Train and compare different regression algorithms.
- Select and evaluate the best-performing regression model.
- Analyze important features influencing model predictions.
- Develop an interactive Streamlit application for student achievement prediction.

## Dataset Description

The dataset contains student-related academic and learning information.

- Original records: 2,060
- Original attributes: 21
- Duplicate records removed: 56
- Final records: 2,004
- Target variable: `academic_achievement`

The dataset includes academic performance, attendance, motivation, study habits, and other student-related attributes.

## Data Preprocessing

The following preprocessing activities were performed:

1. Dataset inspection and exploratory data analysis.
2. Identification and handling of missing values.
3. Removal of duplicate records.
4. Numerical feature imputation using the median.
5. Categorical feature imputation using the most frequent value.
6. Standardization of numerical features.
7. One-hot encoding of categorical features.
8. Feature engineering.

An additional feature, `academic_assessment_average`, was created using assignment completion percentage, quiz average, and midterm score.

The dataset was divided into:
- Training set: 1,603 records (80%)
- Testing set: 401 records (20%)

## Machine Learning Algorithms

Six regression algorithms were evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Decision Tree Regression
5. Random Forest Regression
6. Gradient Boosting Regression

Model performance was compared using cross-validation and regression evaluation metrics.

## Best Performing Model

**Selected Algorithm: Ridge Regression**

The tuned Ridge Regression model was selected with:

- Alpha: 100
- Mean cross-validation RMSE: 0.577268

### Final Model Evaluation

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.4555 |
| MSE | 0.3268 |
| RMSE | 0.5717 |
| R² Score | 0.2035 |

The results indicate that the Ridge Regression model provides the best overall performance among the evaluated models, although its predictive performance remains moderate.

## Feature Importance and Explainability

Feature contribution was analyzed to understand which attributes were most influential in model predictions.

The leading features included:

- High School Average
- Entrance Exam Score
- Motivation Score
- Quiz Average
- Admission Score

SHAP analysis was used to interpret the contribution of features to model predictions.

## Streamlit Web Application

An interactive Streamlit application was developed to demonstrate the trained regression model.

### Application Features

- Dashboard and project overview
- Individual student achievement prediction
- Batch prediction using CSV files
- Model performance visualization
- Model explainability and feature importance

The application uses the trained Ridge Regression pipeline to process input data and generate predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Streamlit
- Joblib
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
DM project/
│
├── Dataset/
│   └── Student_achivement.csv
│
├── Documentation/
│
├── Models/
│   └── final_ridge_regression_pipeline.pkl
│
├── Presentation/
│
├── Results/
│
├── Visualizations/
│
├── app.py
├── requirements.txt
├── Student_Academic_Achievement_Regression.ipynb
├── Student_Academic_Achievement_Regression.html
└── README.md
```

## Project Deliverables

- Cleaned and analyzed student achievement dataset
- Jupyter Notebook containing the complete analysis and model development
- HTML version of the notebook
- Trained Ridge Regression pipeline
- Model evaluation results
- Data visualizations
- Interactive Streamlit prediction application

## Conclusion

This project demonstrates the application of data mining and regression techniques to student academic achievement prediction. Ridge Regression was selected as the final model based on the comparative evaluation results. The Streamlit application provides an interactive interface for exploring and demonstrating the prediction process.

---

**Course:** Data Mining and Data Warehousing (INSC 4814)  
**Institution:** University of Gondar  
**College:** College of Informatics  
**Department:** Information Science  
**Academic Year:** jan/2027