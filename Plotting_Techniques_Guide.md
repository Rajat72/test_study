# Complete Plotting Techniques Guide for FOML

**Quick Reference:** All visualization patterns used across assignments with exam tips.

---

## 1. Basic Line Plots

### Simple Line Plot

```python
plt.figure(figsize=(10, 6))
plt.plot(x_values, y_values, label='Data')
plt.xlabel('X Label')
plt.ylabel('Y Label')
plt.title('Title')
plt.legend()
plt.grid(True)
plt.show()
```

**When to use:** Basic trends, time series, convergence curves  
**Exam pattern:** "Plot metric vs parameter"

### Multiple Lines on Same Plot

```python
plt.figure(figsize=(10, 6))
plt.plot(x, y1, 'o-', label='Train', markersize=8)
plt.plot(x, y2, 's-', label='Test', markersize=8)
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Test Accuracy')
plt.legend()
plt.grid(True)
plt.show()
```

**When to use:** Compare train vs test, multiple models  
**Week examples:** Week 10 (depth vs accuracy), Week 4 (learning rates)

**Key markers:**
- `'o-'` → Circle markers with solid line
- `'s-'` → Square markers with solid line
- `'--'` → Dashed line (often used for test/validation)
- `'^-'` → Triangle markers

### Line Plot with Dashed Styles

```python
plt.plot(iterations, train_loss, label='Train', linestyle='-', linewidth=2)
plt.plot(iterations, test_loss, label='Test', linestyle='--', linewidth=2)
```

**Linestyle options:**
- `'-'` → Solid (default)
- `'--'` → Dashed
- `'-.'` → Dash-dot
- `':'` → Dotted

---

## 2. Logarithmic Scale

### Log Scale for Y-axis

```python
plt.plot(iterations, loss_history)
plt.yscale('log')  # CRITICAL for convergence plots
plt.xlabel('Iterations')
plt.ylabel('Loss (log scale)')
plt.title('Convergence of Gradient Descent')
plt.grid(True, which="both", ls="--")
plt.show()
```

**When to use:** 
- Gradient descent convergence
- Loss decreasing exponentially
- Values spanning multiple orders of magnitude

**Week examples:** Week 4 (gradient descent), Week 5 (SGD convergence)

**Exam interpretation:** 
- Straight line on log plot = exponential convergence
- Slope = convergence rate

### Log Scale for Both Axes

```python
plt.xscale('log')
plt.yscale('log')
```

**When to use:** Both variables span orders of magnitude (e.g., sample size vs error)

---

## 3. Subplots (Side-by-Side Comparison)

### Basic Subplots

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1
axes[0].plot(x1, y1)
axes[0].set_title('Model 1')
axes[0].set_xlabel('X')
axes[0].set_ylabel('Y')

# Plot 2
axes[1].plot(x2, y2)
axes[1].set_title('Model 2')

# Plot 3
axes[2].plot(x3, y3)
axes[2].set_title('Comparison')

plt.tight_layout()
plt.show()
```

**When to use:** Compare multiple experiments side-by-side  
**Week examples:** Week 5 (SGD vs SAG vs SAGA for different sample sizes)

### Subplots with Shared Axes

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
```

**Parameters:**
- `sharex=True` → All subplots share same x-axis scale
- `sharey=True` → All subplots share same y-axis scale
- Useful for comparing across different conditions

**Week examples:** Week 9 (Matern kernel with different ν and λ)

### Indexing 2D Subplots

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()  # Convert 2D array to 1D for easy iteration

for idx, param in enumerate(params):
    axes[idx].plot(x, y)
    axes[idx].set_title(f'Param = {param}')
```

**Alternative indexing:**
```python
# 2D indexing
axes[0, 0].plot(...)  # Top-left
axes[1, 2].plot(...)  # Bottom-right
```

---

## 4. Scatter Plots

### Basic Scatter Plot

```python
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k', s=50)
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.colorbar(label='Class')
plt.show()
```

**Parameters:**
- `c=y` → Color by class/value
- `cmap='coolwarm'` → Color map (coolwarm, viridis, Spectral)
- `edgecolors='k'` → Black edges around points
- `s=50` → Size of markers
- `alpha=0.6` → Transparency

**Week examples:** Week 9 (SVM decision boundaries with data points)

### Scatter with Custom Colors

```python
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, 
            edgecolors='k', s=30, zorder=3)
```

**`zorder` parameter:**
- Higher zorder = drawn on top
- Use for data points to appear over contour fills

### Scatter for Training Data Overlay

```python
ax.scatter(X_train, y_train, c='red', s=60, zorder=3, 
           label='Noisy Training Data')
```

**When to use:** Show training points on top of fitted curve  
**Week examples:** Week 9 (Matern kernel regression with noisy data)

---

## 5. Contour Plots (Decision Boundaries)

### Meshgrid Setup

```python
# Create dense grid over feature space
xx, yy = np.meshgrid(
    np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 200),
    np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 200)
)

# Predict on grid
grid_points = np.c_[xx.ravel(), yy.ravel()]
Z = model.predict(grid_points).reshape(xx.shape)
```

**Key steps:**
1. Create meshgrid (200x200 is standard for smooth boundaries)
2. Flatten to (n_points, 2) for prediction
3. Reshape back to grid shape

### Filled Contour (contourf)

```python
plt.contourf(xx, yy, Z, alpha=0.3, levels=10, cmap='coolwarm')
plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Decision Boundary')
plt.show()
```

**When to use:** Visualize classification decision regions  
**Week examples:** Week 9 (SVM vs Logistic Regression)

**Parameters:**
- `alpha=0.3` → Transparency (data points visible)
- `levels=10` → Number of contour levels
- `cmap='coolwarm'` → Color scheme

### Contour Lines (contour)

```python
contour = plt.contour(xx, yy, Z, levels=[0.5], colors='blue', 
                      linestyles='-', linewidths=2)
plt.clabel(contour, inline=True, fontsize=10)
```

**When to use:** Show decision boundary lines  
**Week examples:** Week 9 (multiple model boundaries on same plot)

**Parameters:**
- `levels=[0.5]` → Draw line at specific value (e.g., classification threshold)
- `colors='blue'` → Line color
- `linestyles='-'` → Solid line

### Contour with Custom Labels

```python
contour = ax.contour(xx, yy, Z, levels=[0.5], colors='red', linewidths=2)
fmt = {0.5: 'SVM'}  # Custom label for this level
ax.clabel(contour, inline=True, fmt=fmt, fontsize=12)
```

**When to use:** Label multiple model boundaries  
**Week examples:** Week 9 (SVM vs Logistic Regression comparison)

**`inline=True`:** Places labels ON the contour lines (not floating nearby)

### Contour with Colorbar

```python
contourf = ax.contourf(W1, W2, Z, levels=15, alpha=0.3, cmap='viridis')
plt.colorbar(contourf, ax=ax, label='Loss Value')
```

**When to use:** Show loss surface or probability distribution  
**Week examples:** Week 5 (optimization paths on loss surface)

---

## 6. Overlay Techniques

### Multiple Models on Same Plot

```python
fig, ax = plt.subplots(figsize=(10, 8))

# Plot data
ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, 
           edgecolors='k', zorder=3)

# Plot multiple decision boundaries
models = [svm_model, logreg_model]
colors = ['blue', 'red']
names = ['SVM', 'Logistic Regression']

for model, color, name in zip(models, colors, names):
    Z = model.predict(grid_points).reshape(xx.shape)
    contour = ax.contour(xx, yy, Z, levels=[0.5], colors=color, 
                         linestyles='-', linewidths=2)
    fmt = {0.5: name}
    ax.clabel(contour, inline=True, fmt=fmt, fontsize=12)

plt.title('Model Comparison')
plt.show()
```

**When to use:** Compare decision boundaries of different models  
**Week examples:** Week 9 (SVM vs Logistic Regression)

### True Function + Noisy Data + Fitted Curve

```python
# True function (dashed)
ax.plot(X_plot, y_true, 'k--', linewidth=2, label='True Function')

# Noisy training data (scatter)
ax.scatter(X_train, y_train, c='red', s=60, zorder=3, 
           label='Noisy Training Data')

# Fitted curve (solid)
ax.plot(X_plot, y_pred, 'b-', linewidth=2.5, label='Regularized Fit')

ax.legend()
ax.grid(True, alpha=0.3)
```

**When to use:** Show regression fit quality  
**Week examples:** Week 9 (Matern kernel regression)

---

## 7. Special Annotations

### Vertical/Horizontal Lines

```python
# Mark critical threshold
plt.axvline(n_train, color='gray', linestyle=':', 
            label='m = n (Interpolation threshold)')

# Horizontal line
plt.axhline(0, color='k', linestyle='-', linewidth=0.5)
```

**When to use:** Mark important values  
**Week examples:** Week 11 (double descent at m=n)

### Custom X-axis Ticks

```python
depths = [1, 2, 3, 5, 10, 20]
plt.xticks(depths)  # Show only these values on x-axis
```

**When to use:** Non-uniform parameter values  
**Week examples:** Week 10 (network depths), Week 11 (feature counts)

### Y-axis Limits

```python
plt.ylim(0.8, 1.01)  # Zoom to relevant range
```

**When to use:** Focus on differences between models  
**Week examples:** Week 10 (accuracy between 80-100%)

---

## 8. Optimization Path Visualization

### Plot Trajectory on Loss Surface

```python
# Loss surface
contourf = ax.contourf(W1, W2, Z, levels=15, alpha=0.3, cmap='viridis')
contour = ax.contour(W1, W2, Z, levels=15, alpha=0.6)
ax.clabel(contour, inline=True, fontsize=8)

# Optimization path
ax.plot(weight_history[:, 0], weight_history[:, 1], 
        'o-', markersize=8, linewidth=2, alpha=0.7, label='SGD Path')

# Start point (green)
ax.plot(weight_history[0, 0], weight_history[0, 1], 
        'go', markersize=12, label='Start')

# End point (red star)
ax.plot(weight_history[-1, 0], weight_history[-1, 1], 
        'r*', markersize=20, label='End')

ax.legend()
```

**When to use:** Visualize optimizer behavior  
**Week examples:** Week 5 (SGD vs SAG vs SAGA paths)

**Key components:**
- Contour shows loss landscape
- Line shows path taken
- Start/end markers show convergence

---

## 9. Performance Comparison Plots

### Bar Chart for Model Comparison

```python
models = ['Linear', 'Ridge', 'Lasso']
accuracies = [0.85, 0.90, 0.88]

plt.figure(figsize=(8, 6))
plt.bar(models, accuracies, color=['blue', 'green', 'red'], alpha=0.7)
plt.ylabel('Accuracy')
plt.title('Model Comparison')
plt.ylim(0, 1)
plt.grid(axis='y', alpha=0.3)
plt.show()
```

**When to use:** Compare final metrics across models

### Time Complexity Plot

```python
fig, ax = plt.subplots(figsize=(10, 6))

for solver, times in time_results.items():
    ax.plot(sample_sizes, times, marker='o', label=solver, linewidth=2)

ax.set_xlabel('Sample Size (n)')
ax.set_ylabel('Training Time (seconds)')
ax.set_title('Training Time Comparison')
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()
```

**When to use:** Compare computational efficiency  
**Week examples:** Week 5 (SGD vs SAG vs SAGA training time)

---

## 10. Advanced Layouts

### Suptitle for Grouped Plots

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ... create subplots ...

plt.suptitle('Training and Test Loss Convergence for Different Sample Sizes', 
             y=1.02, fontsize=16)
plt.tight_layout()
plt.show()
```

**Parameters:**
- `y=1.02` → Position above subplots
- Provides overall context for subplot group

### Tight Layout

```python
plt.tight_layout()  # Automatically adjusts spacing
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave room for suptitle
```

**When to use:** Always use to prevent label overlap  
**Essential for:** Subplots, long titles

---

## 11. Grid and Styling

### Grid Options

```python
# Basic grid
plt.grid(True)

# Styled grid
plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

# Grid for both major and minor ticks
plt.grid(True, which="both", ls="--")
```

**When to use:** Always for readability (especially in exams)

### Figure Size

```python
# Single plot
plt.figure(figsize=(10, 6))

# Subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
```

**Standard sizes:**
- Single plot: `(10, 6)`
- 1x2 subplots: `(12, 5)`
- 1x3 subplots: `(18, 5)`
- 2x3 subplots: `(18, 10)`

---

## 12. Color Maps and Styling

### Common Color Maps

```python
# Diverging (good for decision boundaries)
cmap='coolwarm'  # Blue → White → Red
cmap='RdBu'      # Red → Blue

# Sequential (good for heatmaps)
cmap='viridis'   # Purple → Yellow
cmap='plasma'    # Purple → Pink
cmap='Blues'     # White → Dark Blue

# Qualitative (good for categories)
cmap=plt.cm.Spectral
cmap='Set1'
```

**When to use:**
- **coolwarm**: Binary classification (class 0 vs class 1)
- **viridis**: Loss surfaces, continuous values
- **Spectral**: Multi-class classification

### Transparency (Alpha)

```python
plt.scatter(..., alpha=0.6)    # Points
plt.contourf(..., alpha=0.3)   # Filled contours
plt.plot(..., alpha=0.7)       # Lines
```

**Purpose:** Show overlapping elements, focus on data over background

---

## 13. Legend Positioning

### Basic Legend

```python
plt.legend()  # Automatic positioning
plt.legend(loc='best')  # Finds best location
plt.legend(loc='upper right')
plt.legend(loc='lower left')
```

### Custom Legend

```python
plt.legend(fontsize=12, framealpha=0.9, loc='upper left')
```

**Parameters:**
- `fontsize` → Text size
- `framealpha` → Background transparency
- `loc` → Position

---

## 14. Tables in Plots

### Display Results as DataFrame

```python
import pandas as pd

results = {
    'Network Depth': depths,
    'Training Accuracy': [f'{acc:.4f}' for acc in train_accs],
    'Test Accuracy': [f'{acc:.4f}' for acc in test_accs]
}

df = pd.DataFrame(results)
print("\n--- Summary Table ---")
print(df.to_string(index=False))
```

**When to use:** Present numerical results alongside plots  
**Week examples:** Week 10 (depth vs accuracy summary)

---

## 15. Common Patterns by Week

### Week 2: Sample Size vs Error

```python
plt.figure(figsize=(10, 6))
plt.plot(n_values, mse_values, marker='o', linestyle='-', label='MSE')
plt.xlabel('Number of Samples (n)')
plt.ylabel('Mean Squared Error')
plt.title('Sample Size Effect')
plt.legend()
plt.grid(True)
```

### Week 4: Learning Rate Comparison

```python
for eta in learning_rates:
    plt.plot(iterations, loss_history[eta], label=f'η={eta}')
plt.yscale('log')
plt.xlabel('Iterations')
plt.ylabel('Loss (log scale)')
plt.title('Convergence for Different Learning Rates')
plt.legend()
plt.grid(True, which="both", ls="--")
```

### Week 5: Optimizer Comparison (3 Subplots)

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, n in enumerate(sample_sizes):
    for solver in ['sgd', 'sag', 'saga']:
        axes[idx].plot(epochs, losses[solver][n], label=solver)
    axes[idx].set_title(f'n = {n}')
    axes[idx].set_xlabel('Epoch')
    axes[idx].set_ylabel('Loss')
    axes[idx].legend()
    axes[idx].grid(True)

plt.tight_layout()
```

### Week 8: Cross-Validation Results

```python
# Assuming cv_scores is a list of scores for each fold
means = [np.mean(scores) for scores in cv_scores]
stds = [np.std(scores) for scores in cv_scores]

plt.errorbar(param_values, means, yerr=stds, marker='o', capsize=5)
plt.xlabel('Hyperparameter')
plt.ylabel('CV Score')
plt.title('Cross-Validation Results')
plt.grid(True)
```

### Week 9: Decision Boundary Comparison

```python
fig, ax = plt.subplots(figsize=(10, 8))

# Data points
ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, 
           edgecolors='k', s=30, zorder=3)

# Multiple model boundaries
for model, color, name in zip(models, colors, names):
    Z = model.predict_proba(grid)[:, 1].reshape(xx.shape)
    contour = ax.contour(xx, yy, Z, levels=[0.5], colors=color, 
                         linewidths=2)
    ax.clabel(contour, inline=True, fmt={0.5: name}, fontsize=12)

ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_title('Model Comparison: Decision Boundaries')
```

### Week 9: Matern Kernel Grid

```python
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)

for idx, (nu, lam) in enumerate(param_combinations):
    ax = axes.flatten()[idx]
    
    # True function
    ax.plot(X_plot, y_true, 'k--', linewidth=2, label='True')
    
    # Training data
    ax.scatter(X_train, y_train, c='red', s=60, zorder=3, label='Data')
    
    # Fitted curve
    ax.plot(X_plot, y_pred, 'b-', linewidth=2.5, label='Fit')
    
    ax.set_title(f'ν={nu}, λ={lam}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
```

### Week 10: Train vs Test Accuracy

```python
plt.figure(figsize=(10, 6))
plt.plot(depths, train_accs, 'o-', label='Training Accuracy', markersize=8)
plt.plot(depths, test_accs, 's-', label='Test Accuracy', markersize=8)
plt.xlabel('Network Depth')
plt.ylabel('Accuracy')
plt.title('Impact of Network Depth')
plt.legend()
plt.grid(True, linestyle='--')
plt.xticks(depths)
plt.ylim(0.8, 1.01)
plt.show()
```

### Week 11: Double Descent

```python
plt.figure(figsize=(10, 6))
plt.plot(m_values, test_errors, label='Test MSE', linewidth=2)
plt.plot(m_values, train_errors, '--', label='Train MSE', linewidth=1.5)
plt.axvline(n_train, color='gray', linestyle=':', 
            label='m = n (Interpolation threshold)')
plt.xlabel('Number of Random Features (m)')
plt.ylabel('Mean Squared Error')
plt.title('Double Descent in Random Features Model')
plt.legend()
plt.grid(True)
plt.show()
```

---

## 16. Quick Reference Table

### Plot Type Selection

| Task | Plot Type | Key Code |
|------|-----------|----------|
| Show convergence | Line + log scale | `plt.yscale('log')` |
| Compare train/test | Two lines | `plt.plot(..., '--')` for test |
| Decision boundary | Contour + scatter | `plt.contourf(xx, yy, Z)` |
| Multiple experiments | Subplots | `plt.subplots(1, 3, ...)` |
| Model comparison | Bar chart | `plt.bar(models, scores)` |
| Loss surface | Contour + path | `contourf` + `plot` trajectory |
| Parameter sweep | Line plot | Multiple lines with legend |
| CV results | Error bars | `plt.errorbar(..., yerr=stds)` |

### Essential Parameters to Remember

```python
# Figure
figsize=(10, 6)           # Single plot
figsize=(18, 5)           # 1x3 subplots
figsize=(18, 10)          # 2x3 subplots

# Markers
'o-'                      # Circle + line
's-'                      # Square + line
'--'                      # Dashed (for test data)

# Colors
c='red'                   # Training data
c='blue'                  # Test/validation
c=y                       # Color by class

# Transparency
alpha=0.3                 # Contour fill
alpha=0.7                 # Lines/points

# Grid
np.linspace(-3, 3, 200)   # Meshgrid density
levels=15                 # Contour levels
```

---

## 17. Common Mistakes to Avoid

### ❌ Wrong: Forget to show plot

```python
plt.plot(x, y)
# Missing plt.show()!
```

### ✓ Correct: Always close with show()

```python
plt.plot(x, y)
plt.show()
```

### ❌ Wrong: Inconsistent marker usage

```python
plt.plot(x, train, 'o-', label='Train')
plt.plot(x, test, 'o-', label='Test')  # Same marker!
```

### ✓ Correct: Distinguish train/test

```python
plt.plot(x, train, 'o-', label='Train')
plt.plot(x, test, 's-', label='Test')   # Different marker
# OR
plt.plot(x, test, '--', label='Test')   # Dashed line
```

### ❌ Wrong: Forget tight_layout

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# ... plots ...
plt.show()  # Labels may overlap!
```

### ✓ Correct: Use tight_layout

```python
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
# ... plots ...
plt.tight_layout()
plt.show()
```

### ❌ Wrong: No labels

```python
plt.plot(x, y)
plt.show()
```

### ✓ Correct: Always label axes

```python
plt.plot(x, y)
plt.xlabel('X Description')
plt.ylabel('Y Description')
plt.title('What This Shows')
plt.show()
```

---

## 18. Exam Checklist

**Before plotting:**
- [ ] Identify plot type (line, scatter, contour, subplot)
- [ ] Determine if log scale needed (convergence plots)
- [ ] Plan train vs test comparison (different markers/styles)
- [ ] Check if multiple subplots needed (parameter sweep)

**While plotting:**
- [ ] Set appropriate `figsize`
- [ ] Label x-axis, y-axis, title
- [ ] Add legend if multiple lines/models
- [ ] Use grid for readability
- [ ] Set `alpha` for overlays
- [ ] Use `tight_layout()` for subplots

**Common exam patterns:**
1. "Plot loss vs iterations" → Line plot + log scale
2. "Compare models" → Multiple lines OR subplots OR bar chart
3. "Visualize decision boundary" → contourf + scatter
4. "Show effect of parameter" → Line plot with parameter on x-axis
5. "Display optimization path" → contour + trajectory

**Time-saving tips:**
- Reuse plotting functions for similar plots
- Use loop for multiple subplots
- Copy-paste template and modify labels
- Test with small data first, then full experiment

---

## 19. Complete Example (All Techniques)

```python
import numpy as np
import matplotlib.pyplot as plt

# Generate data
depths = [1, 2, 3, 5, 10, 20]
train_accs = [0.87, 0.92, 0.95, 0.98, 0.99, 1.0]
test_accs = [0.85, 0.89, 0.91, 0.90, 0.87, 0.84]

# Create figure
plt.figure(figsize=(10, 6))

# Plot both curves
plt.plot(depths, train_accs, 'o-', label='Training Accuracy', 
         markersize=8, linewidth=2, color='blue')
plt.plot(depths, test_accs, 's-', label='Test Accuracy', 
         markersize=8, linewidth=2, color='red', linestyle='--')

# Mark optimal point
optimal_idx = np.argmax(test_accs)
plt.plot(depths[optimal_idx], test_accs[optimal_idx], 
         '*', markersize=20, color='green', label='Optimal')

# Labels and styling
plt.xlabel('Network Depth (Number of Hidden Layers)', fontsize=12)
plt.ylabel('Classification Accuracy', fontsize=12)
plt.title('Impact of Network Depth on Model Performance', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.3)
plt.xticks(depths)
plt.ylim(0.8, 1.02)

# Show
plt.tight_layout()
plt.show()

# Print summary
print(f"Optimal depth: {depths[optimal_idx]}")
print(f"Best test accuracy: {test_accs[optimal_idx]:.4f}")
```

**This example includes:**
- Two line plots with different markers
- Custom colors and line styles
- Special marker for optimal point
- Proper labels and title
- Grid and tight_layout
- Custom x-ticks and y-limits
- Summary statistics

---

## 20. Final Tips

1. **Always use `plt.show()`** at the end (required in scripts, optional in notebooks)
2. **Log scale for convergence** → Straight line = exponential decay
3. **Dashed lines for test/validation** → Solid for train
4. **Different markers** for different metrics (circles, squares, triangles)
5. **`tight_layout()`** for subplots → Prevents label overlap
6. **`zorder=3`** for data points → Keeps them on top
7. **`alpha=0.3`** for contour fills → See data through background
8. **Grid always** → Makes reading values easier
9. **200x200 meshgrid** → Standard for smooth decision boundaries
10. **`inline=True` for clabel** → Labels ON contour lines

**Most common exam plots:**
1. Loss vs iterations (log scale)
2. Train vs test accuracy (two lines)
3. Decision boundary (contourf + scatter)
4. Parameter sweep (multiple subplots)
5. Model comparison (bar chart or overlaid lines)
