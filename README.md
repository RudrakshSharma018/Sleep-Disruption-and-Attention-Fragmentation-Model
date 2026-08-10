
# Predicting Sleep Disruption and Attention Fragmentation from Smartphone Usage Patterns

## 📌 Project Overview

This project explores how smartphone usage patterns and lifestyle factors are associated with **sleep disruption and attention fragmentation** using Machine Learning.

The system uses behavioral features such as screen time, notification frequency, sleep duration, caffeine intake, stress and fatigue indicators, and other usage-related attributes to model their impact on sleep quality and attention.

Two supervised learning approaches were developed:

- **Regression** to predict sleep quality / sleep disruption levels.
- **Classification** to categorize attention fragmentation into **Low, Moderate, and High** levels.

The project was developed as part of the **Supervised and Unsupervised Learning** course in the CSE AI&ML program at Chitkara University.

---

## 🎯 Objectives

- Analyze smartphone usage patterns and their relationship with sleep and attention.
- Perform data cleaning, preprocessing and exploratory data analysis.
- Identify important behavioral features affecting sleep and attention.
- Build regression models for sleep quality prediction.
- Build classification models for attention fragmentation.
- Compare different Machine Learning models using appropriate evaluation metrics.
- Identify the best-performing models and important predictive features.
- Understand potential issues such as data leakage and class imbalance.

---

## 📊 Dataset

The dataset was obtained from **Kaggle** and contains smartphone usage and lifestyle-related information.

### Dataset Information

| Property | Value |
|---|---:|
| Records | 15,000 |
| Features | 13 |
| Source | Kaggle |
| Train/Test Split | 80% / 20% |

The dataset includes behavioral attributes such as:

- Daily screen time
- Notification count
- Sleep duration
- Caffeine intake
- Sleep quality
- Stress and fatigue indicators
- Smartphone usage patterns

The dataset was cleaned and prepared before model training. Irrelevant columns such as timestamps were removed, missing values were handled, categorical variables were encoded, and relevant features were selected using correlation analysis and Random Forest feature importance.

---

## 🔬 Methodology

The overall workflow followed this pipeline:

```text
Kaggle Dataset
      ↓
Data Cleaning
      ↓
Missing Value Handling
      ↓
Data Type Conversion
      ↓
Categorical Encoding
      ↓
Exploratory Data Analysis
      ↓
Feature Selection
      ↓
Train/Test Split (80/20)
      ↓
┌─────────────────────┬────────────────────────┐
│     Regression      │      Classification    │
│                     │                        │
│ Sleep Quality       │ Attention Fragmentation│
│ Prediction          │ Prediction             │
└─────────────────────┴────────────────────────┘
      ↓
Model Evaluation
      ↓
Performance Comparison
