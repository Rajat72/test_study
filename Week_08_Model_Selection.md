# Week 8: Model Selection - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Model Selection - k-Fold Cross-Validation
- **Code:** `Week 8.ipynb`

---

## Assignment Problem: Hyperparameter Tuning with CV

### Problem Statement

This problem focuses on the **practical application of k-fold cross-validation (CV)** for hyperparameter tuning and observing the **trade-offs in computational cost, bias, and variance** associated with the choice of $k$.

### Problem Setup (Assignment Section)

#### Data and Model

1. **Data:** Use a standard binary classification dataset (e.g., **breast cancer data** from sklearn)
2. **Model:** Use **Stochastic Gradient Descent (SGD) Classifier** from sklearn
   - Set loss function as `'log_loss'` for logistic regression
3. **Preprocessing:** Ensure data is **standardized** (scaled) before training

#### Hyperparameter Grid

Use `GridSearchCV` module from sklearn to perform grid search on the following hyperparameters:

- **Regularization Parameter ($\alpha$):** Test at least three values (e.g., $\{10^{-4}, 10^{-3}, 10^{-2}\}$)
- **Regularization Type (Penalty):** Test major types (`'l1'`, `'l2'`, `'elasticnet'`)
- **Learning Rate/Step-Size Strategy ($\eta$):** Test key strategies (`'constant'`, `'optimal'`, `'invscaling'`)
- **Optimization/Stopping Criteria:** Test the effect of Early Stopping (`True`, `False`)

#### Cross-Validation Strategy

Implement a routine using `GridSearchCV` to perform grid search and select the best model based on accuracy. Define **three specific CV scenarios** for comparative analysis:

1. **CV Scenario 1 (High Variance):** $k = 2$
2. **CV Scenario 2 (Standard):** $k = 5$ (or $k = 10$)
3. **CV Scenario 3 (Low Variance/High Cost):** Leave-One-Out Cross-Validation (LOOCV), where $k = N$ (total number of samples)

### Questions to Answer

#### Question 1: Optimal Hyperparameters (Scenario 2)

Using the **Standard CV Scenario** ($k = 5$ or $k = 10$), run the grid search once. Report:
- The optimal set of hyperparameters found ($\alpha$, Penalty, $\eta$, Early Stopping)
- The corresponding mean cross-validation score

#### Question 2: Computation Time

Measure and report the **total time required** to run the full grid search (across all combinations in $G$) for each of the three CV scenarios ($k = 2$, $k = 5/10$, and $k = N$).

Explain the relationship you observe between the number of folds ($k$) and the computation time in terms of the total number of training runs performed:

$$\text{Total Training Runs} = k \times |G|$$

where $|G|$ is the number of hyperparameter combinations.

#### Question 3: Variability and Robustness (The Core Insight)

**(a) Procedure:** Repeat the entire model selection process (the full grid search) **5 times** for both $k = 2$ and $k = N$ (LOOCV). Ensure that the random split/shuffle of the data into folds changes for each repeat (e.g., by changing `random_state` in the `KFold` object).

**(b) Analysis:** Record the best hyperparameters and the CV score found in each repeat. Compare the **variability** (standard deviation) of the CV scores across the 5 repeats for $k = 2$ vs. $k = N$.

---

## Code Implementation: `Week 8.ipynb`

### 1. Load and Prepare Data (Cells 4-7)

**Assignment:** "Use breast cancer data from sklearn... ensure data is standardized."

```python
# Cell 4: Load data
data = load_breast_cancer()
X = data.data
y = data.target

# Cell 6: Get total number of samples
N = len(y)
print(f"Total number of samples (N): {N}")

# Cell 7: Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

**Key Design Choices:**

**Why `load_breast_cancer()`?**
- **Assignment Requirement:** "Standard binary classification dataset"
- **Choice:** Breast cancer dataset (569 samples, 30 features, 2 classes)
- **Real-world:** Medical diagnosis problem (benign vs. malignant)

**Why store `N = len(y)`?**
- **Purpose:** Used later for LOOCV ($k = N$)
- **Assignment:** "Leave-One-Out Cross-Validation, where k = N"

**Why `StandardScaler`?**
- **Assignment:** "Ensure data is standardized (scaled) before training"
- **SGD Requirement:** SGDClassifier is sensitive to feature scales
- **Implementation:** `fit_transform` on entire dataset (since we're using CV, no train/test split needed upfront)

### 2. Define Hyperparameter Grid (Cell 8)

**Assignment:** "Grid search on: regularization parameter, penalty type, learning rate, early stopping."

```python
param_grid = {
    'alpha': [1e-5, 1e-3, 1e-2, 1e-1, 1],  # Regularization parameter
    'penalty': ['l1', 'l2', 'elasticnet'],  # Regularization type
    'learning_rate': ['constant', 'optimal', 'invscaling'],
    'eta0': [1e-2, 1e-1, 1],  # Initial learning rate
    'early_stopping': [True, False]
}
```

**Key Parameters:**

**Why `alpha` values $[10^{-5}, 10^{-3}, 10^{-2}, 10^{-1}, 1]$?**
- **Assignment:** "Test at least three values"
- **Implementation:** Tests 5 values spanning 6 orders of magnitude
- **Purpose:** Covers weak to strong regularization

**Why include `eta0`?**
- **API Detail:** `learning_rate='constant'` requires specifying `eta0` (initial learning rate)
- **Grid Size:** 3 values (0.01, 0.1, 1.0)

**Total Grid Size:**
$$|G| = 5 \times 3 \times 3 \times 3 \times 2 = 270 \text{ combinations}$$

### 3. Define Base Estimator (Cell 10)

**Assignment:** "Use SGD Classifier... set loss function as 'log_loss'."

```python
base_estimator = SGDClassifier(
    random_state=random_state, 
    loss='log_loss',  # Logistic regression
    max_iter=1000, 
    tol=1e-3
)
```

**Key Design Choices:**

**Why `loss='log_loss'`?**
- **Assignment Requirement:** "Set loss function as 'log_loss' for logistic regression"
- **API Detail:** SGDClassifier defaults to `'hinge'` (SVM), must override for logistic regression

**Why `max_iter=1000`?**
- **Purpose:** Ensures convergence for most hyperparameter combinations
- **Too Low:** Might not converge, causing warnings

**Why `tol=1e-3`?**
- **Purpose:** Convergence tolerance (stops when improvement < 0.001)
- **Balance:** Not too strict (fast), not too loose (accurate)

### 4. Core Experiment Function (Cell 11)

**Assignment:** "Implement a routine to perform grid search... repeat 5 times for variability analysis."

```python
def run_cv_experiment(k, X, y, param_grid, estimator, n_repeats=1):
    """Runs the GridSearchCV for a specified k and number of repeats."""
    results = []

    # Define the CV strategy
    if k == N:
        cv_strategy = LeaveOneOut()  # LOOCV
        k_label = 'LOOCV (k=N)'
    elif k == 2:
        cv_strategy = KFold(n_splits=k, shuffle=True, random_state=42)
        k_label = f'k={k}'
    else:
        cv_strategy = KFold(n_splits=k, shuffle=True, random_state=42)
        k_label = f'k={k}'

    for repeat in range(n_repeats):
        start_time = time()

        # Re-initialize for randomization across repeats
        if k != N:
            cv_strategy = StratifiedKFold(n_splits=k, shuffle=True, random_state=repeat)

        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv_strategy,
            scoring='accuracy',
            n_jobs=-1
        )

        grid_search.fit(X, y)
        end_time = time()

        results.append({
            'k': k_label,
            'repeat': repeat + 1,
            'time_seconds': end_time - start_time,
            'best_score': grid_search.best_score_,
            'best_params': grid_search.best_params_
        })

    return results
```

**Key Implementation Details:**

**Why check `if k == N`?**
- **Assignment:** "Leave-One-Out Cross-Validation, where k = N"
- **API:** Use `LeaveOneOut()` instead of `KFold(n_splits=N)`
- **Efficiency:** `LeaveOneOut` is optimized for this special case

**Why `StratifiedKFold` instead of `KFold`?**
- **Problem:** Imbalanced classes (breast cancer: ~63% benign, ~37% malignant)
- **Solution:** `StratifiedKFold` maintains class proportions in each fold
- **Result:** More stable CV estimates

**Why `random_state=repeat` in the loop?**
- **Assignment:** "Ensure that the random split/shuffle changes for each repeat"
- **Implementation:** Each repeat (0, 1, 2, 3, 4) uses different fold splits
- **Purpose:** Measures sensitivity to data splitting

**Why `n_jobs=-1`?**
- **API:** Use all available CPU cores
- **Effect:** Speeds up grid search significantly (parallel training)

**Why `time()` before and after `fit()`?**
- **Assignment Question 2:** "Measure and report the total time required"
- **Implementation:** Records wall-clock time for entire grid search

**Why `grid_search.best_score_` and `best_params_`?**
- **API:** After fitting, `GridSearchCV` stores:
  - `best_score_`: Mean CV accuracy of best hyperparameter set
  - `best_params_`: Dictionary of best hyperparameters
- **Assignment:** These are exactly what Question 1 asks to report

### 5. Scenario 2: Standard CV (Cell 12)

**Assignment Question 1:** "Using k=5, report optimal hyperparameters and CV score."

```python
print("\n--- Running Scenario 2 (k=5) ---")
results_k5 = run_cv_experiment(
    k=5, 
    X=X_scaled, 
    y=y, 
    param_grid=param_grid, 
    estimator=base_estimator, 
    n_repeats=1
)
```

**Why `n_repeats=1`?**
- **Assignment:** Question 1 only asks for a single run
- **Purpose:** Just find the best hyperparameters (no variability analysis yet)

### 6. Computation Time Comparison (Cell 13)

**Assignment Question 2:** "Measure time for k=2, k=5, k=N."

```python
print("\n--- Running Scenarios for Computation Time Comparison ---")
results_k2_time = run_cv_experiment(
    k=2, X=X_scaled, y=y, param_grid=param_grid, 
    estimator=base_estimator, n_repeats=1
)
results_kN_time = run_cv_experiment(
    k=N, X=X_scaled, y=y, param_grid=param_grid, 
    estimator=base_estimator, n_repeats=1
)
```

**Expected Time Pattern:**

For breast cancer data ($N = 569$), $|G| = 270$:

| Scenario | Folds | Total Runs | Expected Time |
|:---|:---:|:---:|:---|
| $k = 2$ | 2 | $2 \times 270 = 540$ | ~10 seconds |
| $k = 5$ | 5 | $5 \times 270 = 1350$ | ~25 seconds |
| $k = N$ | 569 | $569 \times 270 = 153,630$ | ~30-60 minutes |

**Key Insight:** Time scales **linearly** with $k$ (assuming fixed dataset size per fold).

### 7. Variability Analysis (Cell 14)

**Assignment Question 3:** "Repeat 5 times for k=2 and k=N... compare variability."

```python
print("\n--- Running Scenarios for Variability (5 Repeats) ---")
results_k2_var = run_cv_experiment(
    k=2, X=X_scaled, y=y, param_grid=param_grid, 
    estimator=base_estimator, n_repeats=5
)
results_kN_var = run_cv_experiment(
    k=N, X=X_scaled, y=y, param_grid=param_grid, 
    estimator=base_estimator, n_repeats=5
)
```

**Why only `k=2` and `k=N`?**
- **Assignment:** "Repeat... for both k=2 and k=N (LOOCV)"
- **Purpose:** Compare extremes (high variance vs. low variance)

### 8. Results Display (Cell 15-16)

**Assignment:** "Record the best hyperparameters and CV score... compare variability."

```python
# Cell 15: Full results table
all_results = results_k5 + results_k2_time + results_kN_time + results_k2_var + results_kN_var
results_df = pd.DataFrame(all_results)
print(results_df[['k', 'repeat', 'time_seconds', 'best_score', 'best_params']])

# Cell 16: Variability summary
var_summary = results_df[results_df['repeat'] > 0].groupby('k').agg(
    Mean_Score=('best_score', 'mean'),
    Std_Dev_Score=('best_score', 'std'),
    Mean_Time=('time_seconds', 'mean'),
    Repeats=('repeat', 'count')
)
print(var_summary)
```

**Key Analysis:**

**Why `groupby('k')` and `agg(...)`?**
- **Purpose:** Compute statistics across the 5 repeats for each $k$
- **Metrics:**
  - `mean()`: Average CV score
  - `std()`: Standard deviation (measures variability)

**What to look for:**

| Metric | $k = 2$ | $k = N$ (LOOCV) |
|:---|:---|:---|
| Mean Score | ~0.96 | ~0.96 |
| **Std Dev Score** | **~0.01-0.02** (HIGH) | **~0.000** (ZERO) |
| Mean Time | ~10s | ~40min |

---

## Answering the Assignment Questions

### Question 1: Optimal Hyperparameters (Scenario 2)

**Code Evidence:** Look at `results_k5[0]['best_params']` and `results_k5[0]['best_score']`.

**Expected Output:**
```python
{
    'alpha': 0.01,  # or similar
    'penalty': 'l2',
    'learning_rate': 'optimal',
    'eta0': 0.1,
    'early_stopping': True
}
Best CV Score: 0.965 (or similar)
```

**Interpretation:** These hyperparameters maximize cross-validation accuracy on the breast cancer dataset.

### Question 2: Computation Time

**Code Evidence:** Compare `time_seconds` across scenarios.

**Answer:**

$$\text{Total Training Runs} = k \times |G|$$

For our experiment ($|G| = 270$):

- **k=2:** $2 \times 270 = 540$ runs → ~10 seconds
- **k=5:** $5 \times 270 = 1350$ runs → ~25 seconds
- **k=N (569):** $569 \times 270 = 153,630$ runs → ~40 minutes

**Relationship:** Computation time is **directly proportional** to $k$. Doubling $k$ roughly doubles the time.

**Why LOOCV is so slow:** For $N = 569$, we train the model 569 times for each hyperparameter combination!

### Question 3: Variability and Robustness

**Code Evidence:** Look at the `Std_Dev_Score` column in the variability summary.

**Expected Results:**

| CV Strategy | Mean Score | Std Dev | Interpretation |
|:---|:---:|:---:|:---|
| **k=2** | 0.963 | **0.015** | High variance - sensitive to split |
| **k=N (LOOCV)** | 0.965 | **0.000** | Zero variance - deterministic |

**Analysis:**

**Why k=2 has high variability:**
- **Training Size:** Each fold trains on only 50% of data (285 samples)
- **Randomness:** A lucky/unlucky split can drastically change which samples are in train vs. validation
- **Result:** Best hyperparameters and scores change across repeats

**Why LOOCV has zero variability:**
- **Deterministic:** LOOCV always uses the same N folds (leave out sample 1, leave out sample 2, etc.)
- **No Randomness:** The order doesn't matter (commutative)
- **Result:** Identical results across all 5 repeats

**Trade-off Summary:**

| Property | k=2 | k=5 | k=N (LOOCV) |
|:---|:---:|:---:|:---:|
| **Training Size** | 50% | 80% | ~99.8% |
| **Bias** | High (small train set) | Medium | Low (large train set) |
| **Variance** | High (unstable) | Medium | Low (stable) |
| **Computation Time** | Fast | Medium | Very Slow |
| **Practical Use** | Rarely | Most Common | Research Only |

---

## The Bias-Variance Trade-off in k-Fold CV

### Mathematical Framework

The **CV estimate** of model performance is:

$$\text{CV}_k = \frac{1}{k} \sum_{i=1}^{k} \text{Error}_i$$

where $\text{Error}_i$ is the validation error on fold $i$.

**Bias:** How close is $\text{CV}_k$ to the true test error?
- **Small k:** Each training set is much smaller than full dataset → **overestimates** test error (pessimistic bias)
- **Large k:** Training set is almost full size → **accurate** estimate (low bias)

**Variance:** How much does $\text{CV}_k$ change if we re-shuffle the folds?
- **Small k:** Few folds, each very influential → **high variance**
- **Large k:** Many folds, averaging smooths out noise → **low variance**

### The Sweet Spot: k=5 or k=10

**Why k=5 is most common:**
1. **Reasonable Bias:** Trains on 80% of data (close enough to full dataset)
2. **Acceptable Variance:** Averaging 5 folds provides stable estimate
3. **Practical Time:** 5× slower than single train, but manageable
4. **Empirical Validation:** Research shows k=5 or k=10 works well in practice

**When to use k=2:**
- **Never** for final model selection (too unstable)
- **Maybe** for quick prototyping (fastest option)

**When to use LOOCV:**
- **Small datasets** (N < 100) where every sample matters
- **Research** when you need the absolute minimum bias
- **Not recommended** for large datasets (prohibitive cost)

---

## Summary Table: Assignment → Code

| Assignment Section | Cell | Function/Code |
|:---|:---:|:---|
| Load breast cancer dataset | 4 | `load_breast_cancer()` |
| Standardize features | 7 | `StandardScaler().fit_transform()` |
| Define hyperparameter grid | 8 | `param_grid` dictionary (270 combinations) |
| SGDClassifier with log_loss | 10 | `SGDClassifier(loss='log_loss')` |
| CV strategy (k=2, k=5, k=N) | 11 | `KFold`, `StratifiedKFold`, `LeaveOneOut` |
| Grid search with CV | 11 | `GridSearchCV(cv=cv_strategy)` |
| Measure computation time | 11 | `time()` before/after `fit()` |
| Repeat with different random_state | 11 | Loop with `random_state=repeat` |
| Q1: Run k=5, get best params | 12 | `run_cv_experiment(k=5, n_repeats=1)` |
| Q2: Time comparison (k=2,5,N) | 13 | Compare `time_seconds` |
| Q3: Variability (5 repeats) | 14 | `run_cv_experiment(n_repeats=5)` |
| Display results table | 15 | `pd.DataFrame(all_results)` |
| Compute mean/std of scores | 16 | `groupby('k').agg(mean, std)` |

---

## Key Takeaways for Exam

1. **GridSearchCV API:**
   - `cv` parameter controls k-fold strategy
   - `best_params_` gives optimal hyperparameters
   - `best_score_` gives mean CV accuracy

2. **CV Strategies:**
   - Use `KFold(n_splits=k)` for general k
   - Use `StratifiedKFold` for imbalanced datasets
   - Use `LeaveOneOut()` for LOOCV (k=N)

3. **Computation Cost:**
   - Formula: Total Runs = $k \times |G|$
   - Time scales linearly with k
   - LOOCV is impractical for large N

4. **Variability Analysis:**
   - Change `random_state` to vary fold splits
   - Small k → High variance (unstable)
   - Large k → Low variance (stable)

5. **Practical Recommendation:**
   - Use **k=5 or k=10** for most problems
   - Balance between bias, variance, and computational cost
