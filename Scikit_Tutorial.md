# Scikit-Learn Tutorial Study Guide

## Corresponding Notebook
- `Scikit_Tutorial.ipynb`

---

## Part 1: Linear Regression (California Housing)

### **Objective**
Predict continuous values (Housing Prices) using a linear model.

### **Connecting Code to Concepts**

#### **1. Data Loading & EDA**
*   **Concept:** "Load dataset and visualize feature correlations."
*   **Code:**
    ```python
    housing = fetch_california_housing()
    sns.heatmap(X.corr(), ...)
    ```
    *   **API:** `fetch_california_housing` returns a dictionary-like object. `X.corr()` computes the Pearson correlation matrix.
    *   **Why:** High correlation between features (multicollinearity) can make Linear Regression unstable.

#### **2. Preprocessing (Standardization)**
*   **Concept:** "Scale features to mean 0, variance 1."
*   **Code:**
    ```python
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    ```
    *   **API:** `StandardScaler`.
    *   **Crucial Detail:** Note that we `fit_transform` on **Train** but only `transform` on **Test**. This prevents "Data Leakage" (using test set statistics to train the model).

#### **3. Cross-Validation (Regression)**
*   **Concept:** "Evaluate model stability using K-Fold."
*   **Code:**
    ```python
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in cv.split(X, y):
        ...
    ```
    *   **API:** `KFold`.
    *   **Use Case:** Used for **Regression** problems where the target is continuous. It simply splits data into $k$ chunks.

---

## Part 2: Logistic Regression (Breast Cancer)

### **Objective**
Classify data into categories (Malignant vs Benign).

### **Connecting Code to Concepts**

#### **1. Stratified Split**
*   **Concept:** "Split data while maintaining class ratios."
*   **Code:**
    ```python
    X_train, X_test, y_train, y_test = train_test_split(
        ..., stratify=y
    )
    ```
    *   **API:** `stratify=y`.
    *   **Why:** If 90% of patients are healthy, a random split might put all cancer patients in the test set. `stratify` ensures both Train and Test have the same % of cancer patients.

#### **2. Evaluation Metrics (Classification)**
*   **Concept:** "Evaluate beyond accuracy."
*   **Code:**
    ```python
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    ```
    *   **API:** `classification_report` gives Precision, Recall, F1-Score. `confusion_matrix` shows False Positives vs False Negatives.
    *   **Why:** In medical diagnosis (Cancer), False Negatives are much worse than False Positives. Accuracy alone hides this.

#### **3. Cross-Validation (Classification)**
*   **Concept:** "Cross-validation for imbalanced classes."
*   **Code:**
    ```python
    cv = StratifiedKFold(n_splits=5, ...)
    ```
    *   **API:** `StratifiedKFold`.
    *   **Difference from KFold:** `KFold` is for Regression. `StratifiedKFold` is for Classification. It ensures every fold has the same class distribution.

---

## Summary of Key Differences

| Feature | Linear Regression | Logistic Regression |
| :--- | :--- | :--- |
| **Target** | Continuous (Price) | Categorical (Cancer/No Cancer) |
| **Model API** | `LinearRegression()` | `LogisticRegression()` |
| **Split API** | `train_test_split` | `train_test_split(stratify=y)` |
| **CV API** | `KFold` | `StratifiedKFold` |
| **Metric** | MSE, $R^2$ | Accuracy, F1, Confusion Matrix |
