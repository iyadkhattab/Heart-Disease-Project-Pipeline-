# Heart Disease Prediction ❤️

An end-to-end machine learning project for predicting heart disease using multiple machine learning algorithms and probabilistic modeling techniques.

The project covers the complete machine learning workflow, including data preprocessing, exploratory data analysis, feature selection, supervised learning, unsupervised learning, model evaluation, and Bayesian risk prediction using PyMC.

---

## 📌 Overview

Heart disease prediction is a classification problem where machine learning can be used to identify patterns in patient data and estimate the likelihood of cardiovascular disease.

This project explores multiple machine learning approaches rather than relying on a single model.

The workflow begins with data preprocessing and exploratory analysis, followed by feature selection and model development using several supervised and unsupervised algorithms.

The project was later extended with a probabilistic risk prediction component using **PyMC and NUTS sampling**.

---

## 🎯 Objectives

The main objectives of this project are to:

- Prepare and clean a real-world medical dataset
- Explore relationships between patient features
- Perform exploratory data analysis
- Select relevant features
- Train multiple machine learning models
- Compare different modeling approaches
- Visualize patterns in the data
- Investigate probabilistic risk prediction
- Apply Bayesian inference using PyMC

---

# 🔬 Machine Learning Pipeline

```text
                    Raw Dataset
                         │
                         ▼
                Data Preprocessing
                         │
                         ▼
             Exploratory Data Analysis
                         │
                         ▼
                 Feature Selection
                         │
                         ▼
                Data Preparation
                         │
             ┌───────────┴───────────┐
             │                       │
             ▼                       ▼
      Supervised Learning     Unsupervised Learning
             │                       │
     ┌───────┼────────┐              │
     │       │        │              ▼
     ▼       ▼        ▼           K-Means
 Logistic  Random    SVM
Regression Forest
     │       │        │
     └───────┼────────┘
             │
             ▼
       Model Evaluation
             │
             ▼
     Probabilistic Modeling
             │
             ▼
            PyMC
             │
             ▼
        NUTS Sampling
             │
             ▼
      Probabilistic Risk
          Prediction
