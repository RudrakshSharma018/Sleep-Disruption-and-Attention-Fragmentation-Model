# Predicting Sleep Disruption and Attention Fragmentation from Smartphone Usage Patterns

A machine learning project that analyzes smartphone usage behavior — screen time, notification frequency, and usage irregularities — to predict **sleep disruption levels** (regression) and classify **attention fragmentation** (classification) into Low / Moderate / High categories.

The project was developed as part of the **Supervised and Unsupervised Learning** course in the CSE AI&ML program at Chitkara University.

## Overview

With growing dependence on smartphones, excessive usage — especially late-night screen time and frequent notifications — has been linked to poor sleep quality and reduced attention span. This project builds a data-driven pipeline that:

- Uses **regression models** to predict a continuous sleep disruption / sleep quality score.
- Uses **classification models** to categorize attention fragmentation into **Low, Moderate, and High**.
- Identifies the key behavioral drivers behind these outcomes through feature importance analysis.

## Dataset

- **Source:** Kaggle
- **Size:** ~15,000 records, 13 base features (expanded to 16 for the improved feature set)
- **Features:** daily screen time, notification count, sleep duration, caffeine intake, physical activity, age, stress/fatigue levels, sleep quality, and related lifestyle attributes
- Note: The dataset appears to be **synthetically generated**, based on its uniform distributions and high predictability, so results may not fully capture real-world variability.

### Preprocessing Steps

- Removed irrelevant columns (e.g., Timestamp) and standardized column names
- Handled missing values via mean/mode imputation
- Converted features to consistent data types
- Encoded categorical variables (binary coding, one-hot encoding)
- Selected features using correlation analysis and Random Forest feature importance
- Split data into 80% training / 20% testing

# 🔬 Methodology

The project follows a structured Machine Learning pipeline.

```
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
Train-Test Split (80:20)
       ↓
 ┌───────────────────────┐
 │                       │
 ▼                       ▼
Regression          Classification
 │                       │
 ▼                       ▼
Sleep Quality       Attention
Prediction          Fragmentation
 │                       │
 └───────────┬───────────┘
             ↓
      Model Evaluation
             ↓
     Performance Comparison
```

**Regression models used:** Linear Regression, Ridge Regression, Random Forest, Support Vector Machine (SVM) Regression

**Classification models used:** Logistic Regression, Random Forest, Support Vector Machine (SVM), K-Nearest Neighbours (KNN)

Class imbalance in the classification task was addressed using **SMOTE** (Synthetic Minority Oversampling Technique), though it was found to not universally help distance-based models like KNN.

## Results

### Regression — Sleep Disruption Prediction

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression | 0.7685 | 0.6522 | 0.8216 |
| Ridge Regression | 0.7685 | 0.6522 | 0.8216 |
| Random Forest | 0.7604 | 0.6667 | 0.8357 |
| **SVM** | **0.7778** | **0.6397** | **0.8048** |

**Best model:** SVM Regression (RBF kernel), R² ≈ 0.786, explaining ~78.6% of variance in sleep quality with an average error of ~0.63 on a 1–10 scale.

### Classification — Attention Fragmentation

| Model | Accuracy | F1 | Precision | Recall | SMOTE |
|---|---|---|---|---|---|
| **Random Forest** | **0.9324** | **0.9329** | 0.9338 | 0.9324 | Yes |
| Logistic Regression | 0.9272 | 0.9280 | 0.9296 | 0.9272 | Yes |
| SVM | 0.9199 | 0.9206 | 0.9216 | 0.9199 | Yes |
| KNN | 0.8952 | 0.8958 | 0.8968 | 0.8952 | No |

**Best model:** Random Forest Classifier, 93.24% accuracy, F1-score of 0.9329, with strong and consistent performance across all three classes.

## Key Findings

- **Data leakage detected:** The feature `sleep_efficiency_score` was derived from the target variable, artificially inflating regression R² from ~0.77 to ~0.99. After removing it, model performance dropped to a more realistic and reliable ~0.77–0.78.
- **Dominant feature:** `stress_fatigue_index` was by far the most influential predictor in both regression (~75% importance) and classification (~51% importance) tasks, confirming that stress and mental fatigue — often driven by excessive smartphone use — are the primary drivers of poor sleep and attention fragmentation.
- Reintroducing features with low linear correlation (sleep duration, caffeine intake, physical activity, age) still improved model performance, suggesting they capture meaningful **non-linear** relationships.
- Simpler linear models (Linear/Ridge Regression) performed competitively with — and sometimes better than — more complex models, indicating largely linear relationships in the regression task.

## Project Advantages

- Large dataset (15,000 records) supporting reliable model generalization
- Dual modeling approach (regression + classification) for comprehensive analysis
- Feature importance analysis surfaces actionable insights (e.g., stress/fatigue as a key driver)
- Promotes awareness of digital well-being habits

## Limitations

- Model accuracy is dependent on data quality and may not capture real-world factors like environmental conditions or individual health variability
- Dataset may be synthetically generated, limiting real-world applicability
- Some features show weak linear correlation with target variables
- No real-time monitoring or adaptive feedback mechanism currently implemented

## Future Scope

- Incorporate real-world datasets with greater variability
- Add features such as emotional state, environmental factors, and physiological data
- Extend into a real-time monitoring application with personalized recommendations
- Integrate with wearable devices and build a user-friendly interface

## Tech Stack

- **Language:** Python
- **Libraries:** scikit-learn, pandas, NumPy, Matplotlib
- **Techniques:** Linear/Ridge Regression, Random Forest, SVM, KNN, Logistic Regression, SMOTE, correlation analysis, feature importance

## References

1. [Scikit-learn: Machine Learning in Python](https://scikit-learn.org/)
2. [Kaggle](https://www.kaggle.com/) — dataset source
3. [Pandas Documentation](https://pandas.pydata.org/)
4. [NumPy Documentation](https://numpy.org/)
5. [Matplotlib Documentation](https://matplotlib.org/)
