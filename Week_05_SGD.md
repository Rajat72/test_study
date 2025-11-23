# Week 5: Stochastic Gradient Descent - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Problem 7 - Empirical Comparison of Scikit-Learn Optimizers
- **Code:** `week5_sgd_analysis.ipynb`

---

## Assignment Problem 7: Empirical Comparison of Scikit-Learn Optimizers

### Overview

You are tasked with **evaluating and comparing four different optimization algorithms** available in scikit-learn for training a logistic regression model. The objective is to analyze their performance in terms of:
1. **Convergence speed** over epochs
2. **Scalability** with respect to number of samples ($n$)
3. **Final model accuracy**

### Dataset (Assignment Section)

**Use synthetic binary classification datasets** generated via `sklearn.datasets.make_classification`.
- Split: **80% training, 20% testing**
- Fixed random state for reproducibility

**1. For Scalability & Convergence Analysis:**
- Generate datasets with $p = 20$ features (10 informative)
- Varying number of samples: $n \in \{500, 5000, 20000\}$

**2. For Visualization:**
- Generate separate dataset with $n = 1000$ samples
- $p = 2$ features (both informative)
- Purpose: Visualize optimization paths

### Algorithms and Implementation (Assignment Section)

Compare **three solvers** using scikit-learn's `LogisticRegression` and `SGDClassifier`:
- **SGD** (Stochastic Gradient Descent)
- **SAG** (Stochastic Average Gradient)
- **SAGA** (SAGA variant)

### Experiments

#### Part 1: Convergence and Scalability Analysis

**For each sample size** $n \in \{500, 5000, 20000\}$:

1. Generate the dataset and split it
2. For each of the three algorithms, train the model for **total of 100 epochs**
3. **Track performance at each epoch** by training one epoch at a time:
   - For `LogisticRegression` solvers: Set `warm_start=True` and `max_iter=1`, call `fit` in a loop
   - For `SGDClassifier`: Use the `partial_fit` method
4. Record **training and test loss** after each epoch
5. Record **total training time** for the full 100 epochs
6. After 100 epochs, evaluate **final model's classification accuracy** on test set

#### Part 2: Optimization Path Visualization

**Using the 2D dataset** ($p = 2$):

1. Create a **contour plot** of the logistic loss surface
2. For each of the three optimizers, **trace the actual optimization path** of the weights ($\theta$) over 50 iterations
3. **Overlay these paths** on the contour plot to visualize their behavior

### Outputs Required (Assignment Section)

**Plots 1-3:** A separate plot for each value of $n \in \{500, 5000, 20000\}$
- Show Training Loss and Test Loss vs. Epochs for all three optimizers
- **y-axis must be on logarithmic scale**

**Plot 4:** A single plot of Training Time (s) vs. Number of Samples (n)
- For all three optimizers

**Plot 5:** The contour plot of the loss surface for the 2D dataset
- Showing the actual optimization path for all three optimizers

**Table 1:** A summary table presenting:
- Training Time (s)
- Final Test Loss
- Final Test Set Accuracy (%)
- For each optimizer on the **largest dataset** ($n = 20000$)

---

## Code Implementation: `week5_sgd_analysis.ipynb`

### 1. Data Generation Function (Cell 2)

**Assignment:** "Generate synthetic binary classification datasets with specific parameters."

```python
def generate_dataset(n_samples, n_features, n_informative, class_sep=1.0, flip_y=0.0):
    """Generate synthetic binary classification dataset"""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_features - n_informative,
        n_clusters_per_class=2,
        class_sep=class_sep,  
        flip_y=flip_y,        
        random_state=42
    )
    return train_test_split(X, y, test_size=0.2, random_state=42)
```

**Key Design Choices:**

**Why `n_redundant = n_features - n_informative`?**
- **Assignment:** Specifies "10 informative" features out of 20 total
- **Implementation:** Remaining 10 features are redundant (linear combinations of informative ones)

**Why `class_sep` parameter?**
- **Purpose:** Controls how separable the two classes are
- **Higher values:** Easier classification problem (classes are farther apart)
- **Used in 2D visualization:** Set to 0.4 to create interesting optimization paths

**Why `random_state=42` everywhere?**
- **Assignment Requirement:** "Fixed random state for reproducibility"
- **Result:** Same datasets across multiple runs

### 2. The Core Training Function (Cell 2, continued)

**Assignment:** "Track performance at each epoch... train one epoch at a time."

```python
def train_epoch_by_epoch(solver, X_train, y_train, X_test, y_test, 
                        n_epochs=100, track_weights=False, initial_weights=None):
    """Train model epoch by epoch and track metrics"""
    train_losses = []
    test_losses = []
    weights_history = []
    
    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    start_time = time.time()
    
    if solver == 'sgd':
        # Use SGDClassifier for SGD
        model = SGDClassifier(
            loss='log_loss',
            learning_rate='constant',
            eta0=0.01,
            max_iter=1,
            tol=None,
            random_state=42,
            warm_start=True,
            fit_intercept=True
        )
        
        classes = np.unique(y_train)
        
        for epoch in range(n_epochs):
            # Shuffle data for each epoch
            indices = np.random.permutation(len(X_train_scaled))
            X_shuffled = X_train_scaled[indices]
            y_shuffled = y_train[indices]
            
            model.partial_fit(X_shuffled, y_shuffled)
            
            # Calculate losses
            train_proba = model.predict_proba(X_train_scaled)
            test_proba = model.predict_proba(X_test_scaled)
            train_loss = log_loss(y_train, train_proba)
            test_loss = log_loss(y_test, test_proba)
            
            train_losses.append(train_loss)
            test_losses.append(test_loss)
```

**Key Implementation Details:**

**Why `StandardScaler`?**
- **Problem:** Features may have different scales
- **SGD Issue:** SGD is sensitive to feature scales (can slow convergence)
- **Solution:** Standardize to mean=0, std=1 for all features
- **Implementation:** `fit_transform` on train, `transform` on test (no data leakage)

**Why `loss='log_loss'` for SGDClassifier?**
- **Assignment:** Compare optimizers for **logistic regression**
- **API Detail:** `SGDClassifier` defaults to SVM loss (`'hinge'`)
- **Fix:** `loss='log_loss'` converts it to logistic regression

**Why `learning_rate='constant'` and `eta0=0.01`?**
- **Default Behavior:** SGDClassifier uses adaptive learning rate (decreases over time)
- **Problem:** Makes comparison harder (learning rate schedule varies)
- **Solution:** Use constant learning rate for fair comparison

**Why shuffle data each epoch?**
- **SGD Theory:** Requires random sampling from the dataset
- **Implementation:** `np.random.permutation(len(X_train_scaled))` creates random order
- **Result:** Each epoch sees the data in a different order (better convergence)

**Why `partial_fit` for SGD?**
- **Assignment:** "Use the partial_fit method" for SGDClassifier
- **API Behavior:** `partial_fit` performs **incremental learning** (doesn't reset weights)
- **Contrast:** Regular `fit()` would reset weights each time

### 3. SAG/SAGA Implementation (Same function, else branch)

```python
    else:  # SAG or SAGA
        model = LogisticRegression(
            solver=solver,
            max_iter=n_epochs,
            warm_start=True,  
            random_state=42,
            tol=1e-10,
            fit_intercept=True
        )
        
        model.fit(X_train_scaled, y_train)  # Initial fit
        
        for epoch in range(n_epochs):
            model.max_iter = epoch + 1
            model.fit(X_train_scaled, y_train)
            
            # Calculate losses
            train_proba = model.predict_proba(X_train_scaled)
            test_proba = model.predict_proba(X_test_scaled)
            train_loss = log_loss(y_train, train_proba)
            test_loss = log_loss(y_test, test_proba)
            
            train_losses.append(train_loss)
            test_losses.append(test_loss)
```

**Key Design Choices:**

**Why `warm_start=True`?**
- **Assignment:** "Set warm_start=True and max_iter=1, call fit in a loop"
- **Critical API:** Without this, `fit()` would **reset weights** each call
- **With warm_start:** Model continues from previous weights (allows epoch tracking)

**Why `tol=1e-10`?**
- **Problem:** Default tolerance might cause early stopping
- **Solution:** Set very small tolerance to ensure it runs for full epochs

**Why `model.max_iter = epoch + 1`?**
- **Assignment Trick:** "max_iter=1" to train one epoch at a time
- **Implementation:** Progressively increase max_iter (1, 2, 3, ..., 100)
- **Result:** Each `fit()` call does one additional epoch of optimization

**Why different approach than SGD?**
- **API Limitation:** `LogisticRegression` with SAG/SAGA solvers doesn't have `partial_fit`
- **Workaround:** Use `warm_start` + `max_iter` increment trick

### 4. Part 1 Experiments (Cell 3)

**Assignment:** "For each sample size... train for 100 epochs."

```python
sample_sizes = [500, 5000, 20000]
solvers = ['sgd', 'sag', 'saga']
solver_names = {'sgd': 'SGD', 'sag': 'SAG', 'saga': 'SAGA'}

results = {}

for n in sample_sizes:
    print(f"\nProcessing n={n} samples...")
    X_train, X_test, y_train, y_test = generate_dataset(
        n_samples=n, 
        n_features=20, 
        n_informative=10
    )
    
    results[n] = {}
    
    for solver in solvers:
        print(f"  Training with {solver_names[solver]}...")
        result = train_epoch_by_epoch(
            solver=solver,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_epochs=100
        )
        results[n][solver] = result
```

**Data Structure:**
```
results = {
    500: {
        'sgd': {'train_losses': [...], 'test_losses': [...], 'training_time': ...},
        'sag': {...},
        'saga': {...}
    },
    5000: {...},
    20000: {...}
}
```

### 5. Plots 1-3: Loss vs Epochs (Cell 4)

**Assignment:** "A separate plot for each value of n... y-axis on logarithmic scale."

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, n in enumerate(sample_sizes):
    ax = axes[idx]
    
    for solver in solvers:
        epochs = np.arange(1, len(results[n][solver]['train_losses']) + 1)
        train_losses = results[n][solver]['train_losses']
        test_losses = results[n][solver]['test_losses']
        
        ax.semilogy(epochs, train_losses, label=f'{solver_names[solver]} (Train)', 
                   linestyle='-', alpha=0.7)
        ax.semilogy(epochs, test_losses, label=f'{solver_names[solver]} (Test)', 
                   linestyle='--', alpha=0.7)
    
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss (log scale)')
    ax.set_title(f'Loss vs Epochs (n={n})')
    ax.legend()
    ax.grid(True, alpha=0.3)
```

**Key Visualization Choices:**

**Why `ax.semilogy()` instead of `ax.plot()`?**
- **Assignment:** "y-axis should be on a logarithmic scale"
- **API:** `semilogy()` = semi-log plot (log scale on y-axis, linear on x-axis)
- **Effect:** Shows exponential convergence as straight line

**Why 3 subplots instead of 1 plot?**
- **Assignment:** "A separate plot for each value of n"
- **Reason:** Different sample sizes have different loss scales (hard to compare on one plot)

**Why `linestyle='--'` for test loss?**
- **Clarity:** Distinguish training (solid) from testing (dashed) curves

### 6. Plot 4: Training Time vs Samples (Cell 5)

**Assignment:** "Single plot of Training Time vs Number of Samples for all three optimizers."

```python
fig, ax = plt.subplots(figsize=(10, 6))

for solver in solvers:
    times = [results[n][solver]['training_time'] for n in sample_sizes]
    ax.plot(sample_sizes, times, marker='o', label=solver_names[solver], linewidth=2)

ax.set_xlabel('Number of Samples (n)')
ax.set_ylabel('Training Time (seconds)')
ax.set_title('Training Time vs Number of Samples')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xscale('log')
```

**Why `ax.set_xscale('log')`?**
- **Data Range:** Sample sizes span 500 to 20,000 (40x difference)
- **Log Scale:** Makes the plot easier to read (equal visual spacing)

### 7. Part 2: Loss Surface Computation (Cell 6)

**Assignment:** "Create a contour plot of the logistic loss surface."

```python
def compute_loss_surface(X, y, w1_range, w2_range, scaler):
    """Compute logistic loss over a grid of weights"""
    X_scaled = scaler.transform(X)
    W1, W2 = np.meshgrid(w1_range, w2_range)
    Z = np.zeros_like(W1)
    
    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            w = np.array([W1[i, j], W2[i, j]])
            z = X_scaled @ w
            z = np.clip(z, -500, 500)  # Prevent overflow
            proba = 1 / (1 + np.exp(-z))
            proba = np.clip(proba, 1e-15, 1 - 1e-15)  # Prevent log(0)
            loss = -np.mean(y * np.log(proba) + (1 - y) * np.log(1 - proba))
            Z[i, j] = loss
    
    return W1, W2, Z
```

**Mathematical Background:**

**Logistic Loss:**
$$L(w) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

where $p_i = \sigma(w^T x_i) = \frac{1}{1 + e^{-w^T x_i}}$

**Why `np.clip(z, -500, 500)`?**
- **Problem:** When $w^T x$ is very large, $e^{-w^T x}$ causes overflow
- **Solution:** Clip to safe range (doesn't affect loss significantly for large values)

**Why `np.clip(proba, 1e-15, 1 - 1e-15)`?**
- **Problem:** If $p = 0$ or $p = 1$, then $\log(p)$ or $\log(1-p)$ is $-\infty$
- **Solution:** Clip to small epsilon away from 0 and 1

### 8. 2D Dataset and Optimization Paths (Cells 7-8)

**Assignment:** "Generate separate dataset with n=1000, p=2... trace optimization path."

```python
X_train_2d, X_test_2d, y_train_2d, y_test_2d = generate_dataset(
    n_samples=1000,
    n_features=2,
    n_informative=2,
    class_sep=0.4,  # Lower separation = more interesting paths
)

initial_weights = np.array([30, 0])  # Starting point

# Train models and track weights
results_2d = {}
for solver in solvers:
    result = train_epoch_by_epoch(
        solver=solver,
        X_train=X_train_2d,
        y_train=y_train_2d,
        X_test=X_test_2d,
        y_test=y_test_2d,
        n_epochs=50,
        track_weights=True,
        initial_weights=initial_weights
    )
    results_2d[solver] = result
```

**Why `class_sep=0.4` (low)?**
- **Purpose:** Creates a harder problem (classes overlap more)
- **Result:** More interesting optimization paths (not trivial straight line)

**Why `initial_weights = np.array([30, 0])`?**
- **Purpose:** Start from same point for all optimizers (fair comparison)
- **Choice:** Start far from optimal (makes paths visible on contour plot)

**Why `track_weights=True`?**
- **Triggers:** Code in `train_epoch_by_epoch` to save `model.coef_` at each epoch
- **Result:** `weights_history` contains trajectory $[(w_1^{(0)}, w_2^{(0)}), (w_1^{(1)}, w_2^{(1)}), ...]$

### 9. Plot 5: Contour with Paths (Cell 8, continued)

**Assignment:** "Overlay optimization paths on contour plot."

```python
# Plot contour
contour = ax.contour(W1, W2, Z, levels=15, alpha=0.6)
ax.clabel(contour, inline=True, fontsize=8)
contourf = ax.contourf(W1, W2, Z, levels=15, alpha=0.3, cmap='viridis')
plt.colorbar(contourf, ax=ax, label='Loss')

# Plot optimization paths
colors = {'sgd': 'red', 'sag': 'blue', 'saga': 'green'}
for solver in solvers:
    weights = np.array(results_2d[solver]['weights_history'])
    if len(weights) > 0:
        ax.plot(weights[:, 0], weights[:, 1], 
               color=colors[solver], 
               marker='o', 
               markersize=2,
               linewidth=1.5,
               label=solver_names[solver],
               alpha=0.7)
```

**Key Visualization APIs:**

**`ax.contour()` vs `ax.contourf()`?**
- `contour()`: Draws contour **lines** (like topographic map)
- `contourf()`: Fills regions with **colors** (shaded background)
- Both together: Lines for precise values, colors for visual gradient

**Why `weights[:, 0]` and `weights[:, 1]`?**
- **Data Structure:** `weights_history` is shape `(n_epochs, 2)`
- **Slicing:** `[:, 0]` = all $w_1$ values, `[:, 1]` = all $w_2$ values
- **Plot:** Creates path $(w_1^{(t)}, w_2^{(t)})$ for $t = 0, 1, 2, ...$

### 10. Summary Table (Cell 9)

**Assignment:** "Summary table for n=20000 with Training Time, Final Test Loss, Test Accuracy."

```python
summary_data = []
for solver in solvers:
    result = results[20000][solver]
    summary_data.append({
        'Optimizer': solver_names[solver],
        'Training Time (s)': f"{result['training_time']:.2f}",
        'Final Test Loss': f"{result['final_test_loss']:.4f}",
        'Test Accuracy (%)': f"{result['accuracy']*100:.2f}"
    })

df_summary = pd.DataFrame(summary_data)
print(df_summary.to_string(index=False))
```

**Why format with `.2f` and `.4f`?**
- **Readability:** Limits decimal places (e.g., `1.23` instead of `1.2345678`)
- **Standard:** 2 decimals for time/percentage, 4 for loss (more precision needed)

---

## Interpreting the Results

### What You Should See in Plots 1-3 (Loss vs Epochs)

**SGD Curve:**
- **Characteristic:** Noisy/jittery line (goes up and down)
- **Reason:** Uses mini-batch gradient (high variance estimator)
- **Long-term:** Still converges, but with oscillations

**SAG Curve:**
- **Characteristic:** Smoother than SGD
- **Reason:** Uses average of past gradients (variance reduction)
- **Convergence:** Usually faster than SGD for large n

**SAGA Curve:**
- **Characteristic:** Similar to SAG, often smoother
- **Reason:** Improved variance reduction technique
- **Convergence:** Often the fastest and smoothest

**Effect of Sample Size (n):**
- **Small n (500):** All methods converge quickly (simple problem)
- **Large n (20000):** Differences become clear (SGD much noisier, SAG/SAGA faster)

### What You Should See in Plot 4 (Training Time)

**Typical Pattern:**
- **SGD:** Fastest (lowest line) - simple per-iteration computation
- **SAG:** Slower than SGD - maintains gradient table (memory overhead)
- **SAGA:** Similar to SAG - also maintains gradient history

**Scaling:**
- All methods scale roughly **linearly** with n (line goes up on log-log plot)

### What You Should See in Plot 5 (Optimization Paths)

**Contour Plot:**
- **Center (dark):** Minimum of loss function (optimal weights)
- **Edges (light):** High loss regions

**SGD Path (Red):**
- **Characteristic:** Zigzag or wandering path
- **Reason:** Noisy gradient estimates cause random walk
- **Still converges:** Eventually reaches minimum despite noise

**SAG Path (Blue):**
- **Characteristic:** More direct path to minimum
- **Reason:** Averaged gradients point more consistently toward minimum

**SAGA Path (Green):**
- **Characteristic:** Often the most direct path
- **Reason:** Best variance reduction among the three

### Summary Table Interpretation

**Training Time:**
- SGD < SAG ≈ SAGA

**Final Test Loss:**
- All should be similar (all converge to roughly same solution)

**Test Accuracy:**
- All should be similar (all are logistic regression, just different optimizers)

**Key Insight:** For logistic regression, **all optimizers reach similar final performance**. The difference is in **convergence speed** and **training time**.

---

## Summary Table: Assignment → Code

| Assignment Section | Cell | Function/Code |
|:---|:---:|:---|
| Generate synthetic datasets | 2 | `make_classification()`, `generate_dataset()` |
| 80/20 train/test split | 2 | `train_test_split(X, y, test_size=0.2)` |
| SGD with partial_fit | 2 | `SGDClassifier()` + `model.partial_fit()` |
| SAG/SAGA with warm_start | 2 | `LogisticRegression(warm_start=True)` |
| Track loss each epoch | 2 | `train_losses.append(log_loss(...))` |
| Track training time | 2 | `time.time()` start/end |
| Track weight trajectory | 2 | `weights_history.append(model.coef_.copy())` |
| Run for n ∈ {500, 5000, 20000} | 3 | Loop over `sample_sizes` |
| Plots 1-3: Loss vs Epochs | 4 | `ax.semilogy()` with 3 subplots |
| Plot 4: Time vs Samples | 5 | `ax.plot()` with `xscale='log'` |
| Compute loss surface | 6 | `compute_loss_surface()` |
| Generate 2D dataset | 7 | `generate_dataset(n_features=2, n_informative=2)` |
| Plot 5: Contour + paths | 8 | `ax.contourf()` + `ax.plot(weights)` |
| Summary table | 9 | `pd.DataFrame()` |

---

## Key Takeaways for Exam

1. **SGD API:**
   - Use `SGDClassifier` with `loss='log_loss'` for logistic regression
   - `partial_fit()` for incremental training

2. **SAG/SAGA API:**
   - Use `LogisticRegression(solver='sag'/'saga')`
   - `warm_start=True` to preserve weights between `fit()` calls

3. **Epoch-by-Epoch Tracking:**
   - SGD: Loop with `partial_fit()`
   - SAG/SAGA: Loop with `max_iter` increment trick

4. **Visualization:**
   - Use `semilogy()` for loss plots (log scale)
   - Use `contourf()` for loss surface
   - Extract weights with `model.coef_`

5. **Performance Characteristics:**
   - SGD: Fast per-iteration, noisy convergence
   - SAG/SAGA: Slower per-iteration, smoother convergence
   - All converge to similar final accuracy for logistic regression
