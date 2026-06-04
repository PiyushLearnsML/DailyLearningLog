# Machine Learning Journey 🚀

> A public documentation of my Machine Learning learning journey. This repository contains concepts, notes, formulas, code snippets, and practical implementations that I learn every day.

---

# Day 1: Machine Learning Workflow & Feature Scaling

## Overview

Today I learned the complete Machine Learning workflow, including:

- Data Preprocessing
- Train-Test Split
- Model Building
- Model Training
- Predictions
- Model Evaluation
- Feature Scaling
- Normalization
- Standardization

---

# 1. Machine Learning Pipeline

A typical Machine Learning project follows three major stages:

```text
Data Preprocessing
        ↓
     Modeling
        ↓
    Evaluation
```

---

# 2. Data Preprocessing

Data preprocessing is the process of preparing raw data before feeding it into a Machine Learning model.

Without proper preprocessing, even the best algorithms may produce poor results.

## Steps Involved

### Step 1: Import the Dataset

Load the dataset into the environment.

```python
import pandas as pd

dataset = pd.read_csv("data.csv")
```

### Step 2: Clean the Dataset

Data cleaning may include:

- Handling missing values
- Removing duplicates
- Correcting data types
- Detecting outliers

Example:

```python
dataset.dropna(inplace=True)
```

### Step 3: Split the Dataset

The dataset is divided into two parts:

| Dataset | Purpose |
|----------|----------|
| Training Set | Used to train the model |
| Test Set | Used to evaluate the model |

A commonly used split ratio is:

```text
80% Training Data
20% Test Data
```

Implementation:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Why Do We Split Data?

If we train and test on the same dataset, the model may memorize the data rather than learn patterns.

Using a separate test set helps evaluate how well the model performs on unseen data.

---

# 3. Model Building

Once the data is prepared, the next step is selecting a Machine Learning algorithm.

Common algorithms include:

- Linear Regression
- Logistic Regression
- Decision Trees
- Random Forest
- Support Vector Machines (SVM)

Example:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
```

---

# 4. Model Training

Training is the process where the model learns patterns from the training data.

```python
model.fit(X_train, y_train)
```

The model analyzes relationships between input features and output labels during training.

---

# 5. Making Predictions

After training, the model can predict outcomes for new data.

```python
predictions = model.predict(X_test)
```

For Linear Regression, predictions are generated using:

```math
ŷ = b₀ + b₁x₁ + b₂x₂ + ... + bₙxₙ
```

Where:

| Symbol | Meaning |
|----------|----------|
| ŷ | Predicted Value |
| b₀ | Intercept |
| b₁...bₙ | Feature Coefficients |
| x₁...xₙ | Input Features |

---

# 6. Model Evaluation

After generating predictions, we evaluate the model's performance.

## Regression Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

Example:

```python
from sklearn.metrics import r2_score

score = r2_score(y_test, predictions)

print(score)
```

## Classification Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

# 7. Training and Testing Visualization

```text
Entire Dataset (100%)

┌───────────────────────────┐
│                           │
│     Training Set (80%)    │
│                           │
├───────────────────────────┤
│                           │
│       Test Set (20%)      │
│                           │
└───────────────────────────┘
```

### Training Set

Used to teach the model patterns from historical data.

### Test Set

Used to evaluate how well the model performs on unseen data.

---

# 8. Feature Scaling

Feature Scaling is a preprocessing technique used to bring numerical features onto a similar scale.

### Important Note

Feature Scaling is applied to **columns (features)** and not rows.

### Why Is Feature Scaling Needed?

Consider the following features:

| Age | Salary |
|------|----------|
| 25 | 30000 |
| 35 | 90000 |

Salary values are much larger than age values.

Many Machine Learning algorithms will give more importance to larger-scale features.

Feature Scaling prevents this issue.

---

# 9. Normalization (Min-Max Scaling)

Normalization transforms values into a range between **0 and 1**.

## Formula

```math
x' = \frac{x - x_{min}}{x_{max} - x_{min}}
```

## Characteristics

- Values range between 0 and 1
- Useful when data does not follow a normal distribution
- Commonly used in Deep Learning

### Example

```text
Value = 50
Minimum = 0
Maximum = 100

Normalized Value

(50 - 0) / (100 - 0)
= 0.5
```

### Scikit-Learn Implementation

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

# 10. Standardization (Z-Score Scaling)

Standardization transforms data so that:

```text
Mean = 0
Standard Deviation = 1
```

## Formula

```math
x' = \frac{x - \mu}{\sigma}
```

Where:

| Symbol | Meaning |
|----------|----------|
| μ | Mean |
| σ | Standard Deviation |

## Characteristics

- Most values fall between -3 and +3
- Widely used in Machine Learning
- Works well with many algorithms

### Common Algorithms Using Standardization

- Linear Regression
- Logistic Regression
- Support Vector Machines (SVM)
- K-Means Clustering
- Principal Component Analysis (PCA)

### Scikit-Learn Implementation

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

---

# Normalization vs Standardization

| Normalization | Standardization |
|--------------|----------------|
| Scales data between 0 and 1 | Centers data around mean 0 |
| Uses minimum and maximum values | Uses mean and standard deviation |
| Sensitive to outliers | More robust for many ML algorithms |
| Often used in Deep Learning | Commonly used in Machine Learning |

---

# Key Takeaways

✅ Every ML project starts with data preprocessing.

✅ Data should be split into training and testing datasets.

✅ Models learn patterns during training.

✅ Predictions are generated using learned patterns.

✅ Evaluation metrics determine model quality.

✅ Feature scaling improves algorithm performance.

✅ Normalization scales values between 0 and 1.

✅ Standardization transforms data around a mean of 0 and standard deviation of 1.

---

# Learning Progress

## Day 1 Completed ✅

### Topics Covered

- Data Preprocessing
- Train-Test Split
- Model Building
- Model Training
- Predictions
- Model Evaluation
- Feature Scaling
- Normalization
- Standardization

### Next Topic

**Linear Regression — Theory, Mathematics, and Implementation**
