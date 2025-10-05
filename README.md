# Bank Marketing Prediction Project

**AI-Powered Client Subscription Prediction Using Machine Learning**

---

## Overview

This project focuses on predicting whether a client will subscribe to a term deposit (yes/no) based on **the Bank Marketing dataset**.

It uses **data preprocessing, feature engineering, outlier treatment, and Random Forest classification** to build a predictive model.

A **Dash web application** (`app.py`) is included to allow users to interactively test the trained model using a clean, professional interface.

---

## Project Structure

    │
    ├── Bank Marketing.ipynb      # Jupyter notebook with complete data preprocessing, EDA, model training, and evaluation
    ├── app.py                    # Interactive Dash web app for model deployment
    ├── rf_model.pkl              # Trained Random Forest model (exported from the notebook)
    └── model_columns.pkl         # Saved feature column names used in training

---

## Features and Workflow

### 1.  Exploratory Data Analysis (EDA)
- Visualized distributions, correlations, and outliers
- Analyzed relationships between features and the target variable

### 2.  Data Cleaning and Preprocessing
- Handled missing values and categorical encoding using `pd.get_dummies()`
- Treated outliers using both IQR and Z-Score methods
- Standardized and prepared data for training

### 3.  Model Training
- Trained a Random Forest Classifier to predict client subscription likelihood
- Evaluated performance using accuracy, precision, recall, and F1-score

### 4.  Model Saving
- Saved trained model (`rf_model.pkl`) and feature names (`model_columns.pkl`) for later use

### 5.  Interactive Web App (Dash)
- Provides user-friendly dropdowns, numeric fields, and clear feature explanations
- Displays prediction results and probabilities in real time

![App Interface](app.png)

---

## Setup Instructions

### 1. Clone the Repository
```bash
    git clone https://github.com/MSalahnaguib/Bank-Marketing-Prediction.git
    cd Bank-Marketing-Prediction
```
### 2. Install Required Libraries
- Make sure you have Python ≥ 3.8.
- Install all dependencies using:
```bash
    pip install pandas numpy scikit-learn dash dash-bootstrap-components joblib plotly
    pip install seaborn matplotlib imbalanced-learn
```

---


## ▶️ Running the Project
### Option 1: Explore the Notebook
- Open `Bank Marketing.ipynb` in **Jupyter Notebook, VSCode,** or **Kaggle**.
- Run all cells to reproduce preprocessing, training, and model export steps.

### Option 2: Launch the Web App
- Ensure `rf_model.pkl` and `model_columns.pkl` are in the same folder as `app.py`.
- Run:
```
    python app.py
```
- Open your browser and go to:
http://127.0.0.1:8050/

(If this port is in use, you can change it using `app.run(debug=True, port=8051)`.)

---

## Technologies Used
- **Python 3.9+**
- **Pandas / NumPy** – Data manipulation
- **Scikit-learn** – Machine learning
- **Dash / Plotly** – Interactive web app
- **Bootstrap Components** – Styling and layout
- **Joblib / Pickle** – Model serialization

---

## 📬 Contact

For questions or collaboration, feel free to reach out via [LinkedIn](www.linkedin.com/in/mohamedsalahibrahim) or open an issue.