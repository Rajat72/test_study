# Master Code Cheat Sheet for FOML Exam

**Quick Reference:** Essential code patterns with exam interpretation guide.

---

## 1. Essential Imports (Memorize Package Locations)

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz
from scipy.special import kv, gamma  # Matern kernel

# Data
from sklearn.datasets import make_classification, make_moons, fetch_california_housing
from sklearn.model_selection import train_test_split

# Preprocessing
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDClassifier, LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Model Selection
from sklearn.model_selection import KFold, StratifiedKFold, GridSearchCV

# Metrics
from sklearn.metrics import mean_squared_error, accuracy_score, log_loss
```

**Exam Tip:** If question mentions "cross-validation," import `KFold`. If "neural network," import `StandardScaler` + `MLPClassifier`.

---

## 2. Data Generation

### Correlated Features (Week 2)

```python
# Toeplitz covariance: Σ[i,j] = rho^|i-j|
cov = toeplitz(0.9 ** np.arange(d))
X = np.random.multivariate_normal(np.zeros(d), cov, size=n)
y = X @ true_w + np.random.normal(0, sigma, n)
```

**When to use:** "Features are correlated" or "multicollinearity"  
**Exam interpretation:** High ρ → features highly correlated → Ridge better than OLS

### Sampling from Unit Sphere (Week 11)

```python
# Uniform on sphere: sample Gaussian, then normalize
X = np.random.randn(n, d)
X /= np.linalg.norm(X, axis=1, keepdims=True)
```

**When to use:** "Sample uniformly from unit sphere" or "unit norm vectors"  
**Exam interpretation:** Each row has ||xi|| = 1

### Nonlinear Datasets

```python
# Not linearly separable
X, y = make_moons(n_samples=1000, noise=0.3, random_state=42)
```

**When to use:** "Non-linear classification" or "neural network experiment"  
**Exam interpretation:** Requires non-linear model (SVM with RBF, MLP)

---

## 3. Manual Gradient Descent (Week 4)

```python
w = np.zeros(d)
for epoch in range(max_iter):
    grad = (2/n) * X.T @ (X @ w - y)  # MSE gradient
    w -= eta * grad
    loss = np.mean((X @ w - y)**2)    # Track convergence
```

**When to use:** "Implement gradient descent from scratch"  
**Exam interpretation:**
- Large η → Fast but unstable (oscillates)
- Small η → Slow convergence
- Plot loss vs iterations to show convergence

---

## 4. Regression Models

### OLS vs Ridge vs Lasso

```python
# Ordinary Least Squares
lr = LinearRegression().fit(X_train, y_train)

# Ridge (L2): ||w||²
ridge = Ridge(alpha=1.0).fit(X_train, y_train)

# Lasso (L1): ||w||₁
lasso = Lasso(alpha=0.1).fit(X_train, y_train)
```

**When to use:**

| Model | Use Case | Exam Clue |
|-------|----------|-----------|
| OLS | d < n, uncorrelated features | "Standard regression" |
| Ridge | Multicollinearity, d > n | "Correlated features" or "more features than samples" |
| Lasso | Feature selection | "Identify important features" or "sparse solution" |

**Exam interpretation:**
- Ridge: All weights shrink but stay non-zero
- Lasso: Some weights → exactly 0 (automatic feature selection)
- Check `model.coef_` to see which features survived

---

## 5. SGD Optimizers (Week 5)

### Epoch-by-Epoch Loss Tracking

```python
# partial_fit = train for 1 epoch
clf = SGDClassifier(loss='log_loss', eta0=0.01)
losses = []

for epoch in range(100):
    clf.partial_fit(X_train, y_train, classes=np.unique(y))
    losses.append(log_loss(y_train, clf.predict_proba(X_train)))
```

**When to use:** "Compare SGD, SAG, SAGA convergence"  
**Exam interpretation:** Plot losses → SAG/SAGA converge faster than SGD

### Optimizer Comparison

```python
# SGD: Stochastic (one sample at a time)
sgd = SGDClassifier(loss='log_loss')

# SAG: Stochastic Average Gradient (stores gradients)
sag = LogisticRegression(solver='sag')

# SAGA: SAG + supports L1
saga = LogisticRegression(solver='saga', penalty='l1')
```

**Exam interpretation:**

| Optimizer | Speed | Memory | Best For |
|-----------|-------|--------|----------|
| SGD | Fast | Low | Large datasets, online learning |
| SAG | Faster | High | Smooth objectives, L2 regularization |
| SAGA | Fastest | High | L1 regularization, feature selection |

---

## 6. SVM & Kernels (Week 9)

### Kernel Selection

```python
# Linear: k(x,x') = x·x'
svc_linear = SVC(kernel='linear', C=1.0)

# RBF (Gaussian): k(x,x') = exp(-γ||x-x'||²)
svc_rbf = SVC(kernel='rbf', gamma='scale')

# Custom kernel (e.g., quadratic)
def quad_kernel(X, Y):
    return (X @ Y.T) ** 2
svc_custom = SVC(kernel=quad_kernel)
```

**When to use:**

| Kernel | Use Case | Exam Clue |
|--------|----------|-----------|
| Linear | Linearly separable | "Compare SVM vs Logistic Regression" |
| RBF | Complex non-linear | "Non-linear boundary" |
| Custom | Special problem structure | "Implement custom kernel function" |

**Exam interpretation:**
- C large → Hard margin (more overfitting)
- C small → Soft margin (more underfitting)
- gamma large → Complex boundary (high variance)

### Decision Boundary Visualization

```python
# Meshgrid for contour plot
xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
```

**When to use:** "Visualize decision boundary"  
**Exam interpretation:** Shows how model separates classes in 2D feature space

---

## 7. Cross-Validation (Week 8)

### Train-Test Split

```python
# Stratified (classification): maintains class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Regular (regression)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
```

**Exam interpretation:**
- `stratify=y` → Use for classification
- `test_size=0.3` → 70% train, 30% test
- `random_state=42` → Reproducible results

### K-Fold Cross-Validation

```python
# K-Fold (regression)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

scores = []
for train_idx, val_idx in kf.split(X):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    model.fit(X_train, y_train)
    scores.append(model.score(X_val, y_val))

print(f"Mean: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
```

**When to use:** "Use k-fold CV to select hyperparameters"  
**Exam interpretation:**
- k=5 → Each fold is 20% of data
- Mean score → Expected generalization
- Std score → Stability of model

### Grid Search (Automated)

```python
param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']}

grid = GridSearchCV(
    SVC(kernel='rbf'),
    param_grid,
    cv=5,
    scoring='accuracy'
)
grid.fit(X_train, y_train)

print(f"Best params: {grid.best_params_}")
print(f"Best CV score: {grid.best_score_:.3f}")
```

**When to use:** "Find optimal hyperparameters"  
**Exam interpretation:** Automatically tests all combinations with CV

---

## 8. Neural Networks (Week 10)

### Standard MLP Pipeline

```python
# ALWAYS scale for neural networks
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Network architecture
mlp = MLPClassifier(
    hidden_layer_sizes=(32, 32, 32),  # 3 layers, 32 neurons each
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)
mlp.fit(X_train_s, y_train)
```

**When to use:** "Train neural network" or "study network depth"  
**Exam interpretation:**
- `hidden_layer_sizes=(32,)` → 1 hidden layer (shallow)
- `hidden_layer_sizes=(32, 32, 32)` → 3 hidden layers (deep)
- Depth d → Use `tuple([32] * d)`

### Tracking Depth vs Accuracy

```python
depths = [1, 2, 3, 5, 10, 20]
train_accs, test_accs = [], []

for d in depths:
    mlp = MLPClassifier(hidden_layer_sizes=tuple([32]*d), ...)
    mlp.fit(X_train_s, y_train)
    train_accs.append(mlp.score(X_train_s, y_train))
    test_accs.append(mlp.score(X_test_s, y_test))

plt.plot(depths, train_accs, label='Train')
plt.plot(depths, test_accs, label='Test')
```

**Exam interpretation:**
- Train accuracy → 1.0 (deeper networks memorize)
- Test accuracy peaks then drops (overfitting at high depth)

---

## 9. Double Descent (Week 11)

### Random Features Model

```python
# Sample random directions from unit sphere
V = np.random.randn(m, d)
V /= np.linalg.norm(V, axis=1, keepdims=True)

# ReLU feature map: Φ(x) = ReLU(V·x)
Phi_train = np.maximum(X_train @ V.T, 0)
Phi_test = np.maximum(X_test @ V.T, 0)

# Train linear model on features (use Ridge for stability)
model = Ridge(alpha=1e-8).fit(Phi_train, y_train)
```

**When to use:** "Investigate double descent" or "random features"  
**Exam interpretation:**
- m < n → Underfitting (high train & test error)
- m ≈ n → Peak in test error (interpolation threshold)
- m >> n → Test error decreases again (implicit regularization)

### Observing Double Descent

```python
m_values = np.arange(10, 1500, 30)
train_mse, test_mse = [], []

for m in m_values:
    V = sample_sphere(m, d)
    Phi_train = np.maximum(X_train @ V.T, 0)
    Phi_test = np.maximum(X_test @ V.T, 0)
    model = Ridge(alpha=1e-8).fit(Phi_train, y_train)
    train_mse.append(mean_squared_error(y_train, model.predict(Phi_train)))
    test_mse.append(mean_squared_error(y_test, model.predict(Phi_test)))

plt.plot(m_values, test_mse, label='Test')
plt.plot(m_values, train_mse, '--', label='Train')
plt.axvline(n_train, ls=':', label='m=n')
```

**Exam interpretation:**
- Vertical line at m=n marks interpolation threshold
- Test error spikes at threshold, then descends
- Train error → 0 as m increases

---

## 10. Essential Plotting Patterns

### Log Scale for Convergence

```python
plt.plot(epochs, losses)
plt.yscale('log')  # Shows exponential convergence clearly
plt.xlabel('Epoch'); plt.ylabel('Loss (log scale)')
```

**When to use:** "Show convergence of gradient descent"  
**Exam interpretation:** Straight line on log plot = exponential convergence

### Train vs Test (Double Y-axis)

```python
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(depths, train_acc, 'b-', label='Train')
ax1.set_xlabel('Depth')
ax1.set_ylabel('Train Accuracy', color='b')

ax2 = ax1.twinx()
ax2.plot(depths, test_acc, 'r-', label='Test')
ax2.set_ylabel('Test Accuracy', color='r')
```

**When to use:** "Compare train and test on different scales"  
**Exam interpretation:** Visualizes overfitting gap

### Subplots for Comparison

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Model 1
axes[0].scatter(X[:, 0], X[:, 1], c=y)
axes[0].set_title('Linear SVM')

# Model 2
axes[1].scatter(X[:, 0], X[:, 1], c=y_pred_rbf)
axes[1].set_title('RBF SVM')

# Accuracy comparison
axes[2].bar(['Linear', 'RBF'], [acc_lin, acc_rbf])
axes[2].set_title('Accuracy')

plt.tight_layout()
```

**When to use:** "Compare multiple models side-by-side"

### Contour Plot with Labels

```python
xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Filled contour
plt.contourf(xx, yy, Z, alpha=0.3, levels=10, cmap='coolwarm')

# Contour lines with labels
CS = plt.contour(xx, yy, Z, levels=5, colors='k', linewidths=0.5)
plt.clabel(CS, inline=True, fontsize=8)  # Add labels on lines

plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
```

**When to use:** "Visualize decision boundary with confidence"  
**Exam interpretation:** `inline=True` puts labels ON contour lines

### Error Bars (CV Results)

```python
# Cross-validation scores per hyperparameter
means = [np.mean(scores) for scores in cv_scores]
stds = [np.std(scores) for scores in cv_scores]

plt.errorbar(param_values, means, yerr=stds, marker='o', capsize=5)
plt.xlabel('Hyperparameter')
plt.ylabel('CV Score')
```

**When to use:** "Show stability of hyperparameter selection"  
**Exam interpretation:** Small error bars = stable model

### Heatmap (Confusion Matrix)

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Class 0', 'Class 1'],
            yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
```

**When to use:** "Analyze classification errors"  
**Exam interpretation:**
- Diagonal = correct predictions
- Off-diagonal = misclassifications

---

## 11. Quick Reference Table

### Model Selection Guide

| Problem | Model | Key Parameter | Exam Clue |
|---------|-------|---------------|-----------|
| Linear regression + noise | Ridge | alpha | "Correlated features" |
| Feature selection | Lasso | alpha | "Identify important features" |
| Non-linear classification | SVC(rbf) | C, gamma | "Non-linear boundary" |
| Compare optimizers | SGD/SAG/SAGA | solver | "Convergence speed" |
| Network depth | MLPClassifier | hidden_layer_sizes | "Overfitting at depth" |
| Double descent | Random features | m (num features) | "Interpolation threshold" |

### Common Pitfalls

```python
# ❌ WRONG: Fit scaler on all data
scaler = StandardScaler().fit(X)  # Data leakage!

# ✓ CORRECT: Fit on train, transform test
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# ❌ WRONG: Forget to scale for neural networks
mlp.fit(X_train, y_train)  # Will not converge!

# ✓ CORRECT: Always scale
mlp.fit(X_train_scaled, y_train)

# ❌ WRONG: Use same random features twice
V1 = sample_sphere(m, d)
V2 = sample_sphere(m, d)  # Different features!

# ✓ CORRECT: Reuse same V for train and test
V = sample_sphere(m, d)
Phi_train = np.maximum(X_train @ V.T, 0)
Phi_test = np.maximum(X_test @ V.T, 0)  # Same V
```

---

## 12. Time-Saving Tricks

### One-Line Model Comparison

```python
# Compare multiple models quickly
models = {
    'Linear': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=0.1)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name}: {model.score(X_test, y_test):.3f}")
```

### Reusable Plotting Function

```python
def plot_decision_boundary(model, X, y):
    xx, yy = np.meshgrid(np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200),
                         np.linspace(X[:,1].min()-1, X[:,1].max()+1, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolors='k')
```

### Batch Accuracy Tracking

```python
# Track train and test accuracy in one loop
results = {'train': [], 'test': []}

for param in param_values:
    model = MyModel(param=param).fit(X_train, y_train)
    results['train'].append(model.score(X_train, y_train))
    results['test'].append(model.score(X_test, y_test))

# Plot both
plt.plot(param_values, results['train'], label='Train')
plt.plot(param_values, results['test'], label='Test')
plt.legend()
```

---

## 13. Exam Checklist

**Before writing code:**
- [ ] Identify problem type (regression/classification/visualization)
- [ ] Check if features need scaling (yes for MLP, SVM with RBF)
- [ ] Determine train-test split strategy (stratified for classification)
- [ ] Plan what to plot (train vs test, convergence, decision boundary)

**Common exam patterns:**
1. "Compare learning rates" → Loop over η values, plot loss curves
2. "Effect of regularization" → Loop over α values, plot train/test error
3. "Visualize decision boundary" → meshgrid + contourf + scatter
4. "Cross-validation" → KFold + loop over folds + mean ± std
5. "Network depth effect" → Loop over depths, track train/test accuracy

**Key APIs to memorize:**
- Data: `train_test_split`, `make_moons`, `toeplitz`
- Models: `Ridge(alpha=)`, `SVC(kernel=, C=)`, `MLPClassifier(hidden_layer_sizes=)`
- CV: `KFold(n_splits=)`, `GridSearchCV`
- Metrics: `mean_squared_error`, `accuracy_score`, `log_loss`
- Plot: `plt.contourf`, `plt.yscale('log')`, `plt.axvline`
