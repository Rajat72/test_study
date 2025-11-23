# Week 10: Deep Learning - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Week 10 - Investigating the Impact of Network Depth on Overfitting
- **Code:** `Week 10.ipynb`

---

## Assignment Problem: Impact of Network Depth on Overfitting

### Objective (Assignment Section)

The goal is to **empirically study** how increasing the **depth** (number of hidden layers) of a Multi-Layer Perceptron (MLP) affects its ability to:
1. Fit training data
2. Generalize to unseen test data

This experiment will highlight the concepts of:
- **Underfitting**
- **Bias-variance trade-off**
- How excessive model complexity leads to **overfitting**

### Data Generation (Assignment Section)

1. Use a **synthetic dataset that is not linearly separable** (suitable for neural networks)
2. Use `make_moons` function from `sklearn.datasets`
3. Generate dataset with the following parameters:
   - `n_samples = 1000`
   - `noise = 0.3`
   - `random_state = 42`

#### Preprocessing (Assignment Section)

1. **Split:** 70% training, 30% testing (fixed random state for reproducibility)
2. **Standardize features** using `sklearn.preprocessing.StandardScaler`:
   - Fit the scaler on training data
   - Use it to transform both training and test data

### Experiments (Assignment Section)

Train several `MLPClassifier` models from scikit-learn with **varying depths**. The **width** of hidden layers will be kept constant to isolate the effect of depth.

#### 1. Architectures to Test

Train and evaluate a separate model for each of the following network depths:

$$d \in \{1, 2, 3, 5, 10, 20\}$$

- For each depth $d$, the network will have $d$ hidden layers, **each containing 32 neurons**
- Example: For $d = 3$, `hidden_layer_sizes = (32, 32, 32)`

#### 2. Fixed Hyperparameters

For all experiments, use the following fixed settings for `MLPClassifier`:

- `activation = 'relu'`
- `solver = 'adam'`
- `max_iter = 500`
- `learning_rate_init = 0.001`
- `random_state = 42`

#### 3. Evaluation

For each trained model, record two metrics:
- **Final classification accuracy on training set**
- **Final classification accuracy on test set**

### Outputs Required (Assignment Section)

#### 1. Plot

Create a single plot showing **both training accuracy and test accuracy** as a function of network depth.

- **x-axis:** "Network Depth (Number of Hidden Layers)"
- **y-axis:** "Classification Accuracy"
- **Two distinct lines/series:** One for training accuracy, one for test accuracy
- **Use legend** to distinguish between them

#### 2. Table

Create a summary table with the following columns:
- "Network Depth"
- "Final Training Accuracy"
- "Final Test Accuracy"

### Questions to Answer (Assignment Section)

1. **Based on your plot, describe the trend** observed for the training accuracy as network depth increases. Why does the model's performance on the data it was trained on behave this way?

2. **Now, describe the trend for test accuracy.** At what depth does the model achieve the best generalization performance? What happens to test accuracy as models become very deep (e.g., $d = 10, 20$)?

3. **Explain the divergence** between training and test accuracy curves for deeper networks. What is this phenomenon called, and why does it occur?

4. **If you were to deploy one of these models** for practical use, which architecture would you choose and why? Relate your choice to the bias-variance trade-off.

---

## Code Implementation: `Week 10.ipynb`

### 1. Data Generation (Cell 4)

**Assignment:** "Use make_moons with n_samples=1000, noise=0.3, random_state=42."

```python
X, y = make_moons(n_samples=1000, noise=0.3, random_state=42)
```

**Key Design Choices:**

**Why `make_moons`?**
- **Assignment Requirement:** "Not linearly separable"
- **Structure:** Two interleaving half-circles (crescents)
- **Purpose:** Tests neural network's ability to learn non-linear decision boundaries
- **Real-world analogy:** Similar to XOR problem (classic non-linear problem)

**Why `noise=0.3`?**
- **Assignment Requirement:** Specified parameter
- **Effect:** Adds Gaussian noise to points (makes problem harder)
- **Standard deviation:** 0.3 means points scatter around the true moons shape
- **Without noise:** Perfect separation would be easier (less realistic)

**Why `random_state=42`?**
- **Assignment:** "For reproducibility"
- **Result:** Same dataset every time you run the code
- **Important for:** Comparing results across different experiments

### 2. Train-Test Split (Cell 6)

**Assignment:** "Split into 70% training, 30% testing."

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
```

**Key Parameters:**

**Why `test_size=0.3`?**
- **Assignment:** "30% test set"
- **Calculation:** 1000 samples → 700 train, 300 test
- **Standard:** 70/30 or 80/20 are common splits

**Why `random_state=42` again?**
- **Purpose:** Ensures same train/test split every run
- **Important:** Different splits could give different results

### 3. Feature Standardization (Cell 8)

**Assignment:** "Standardize features using StandardScaler."

```python
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Key Implementation Details:**

**Why standardize features?**
- **Neural Network Requirement:** MLP uses gradient descent optimization
- **Problem:** Features with different scales cause unstable gradients
- **Solution:** Transform to mean=0, std=1
- **Math:** $x_{\text{scaled}} = \frac{x - \mu}{\sigma}$

**Why `fit` on training data only?**
- **Assignment:** "Fit the scaler on training data"
- **Critical:** Prevents **data leakage** from test set
- **Process:**
  1. Compute $\mu$ and $\sigma$ from training data
  2. Use same $\mu$ and $\sigma$ to transform test data
- **Wrong approach:** Fitting on entire dataset would leak test information

**Why the code has a bug?**
- **Note:** Cell 8 uses `fit_transform(X_train)` which is correct
- **However:** The fit should be done once (line 2), then transform
- **Better:** Remove line 2's `fit()` or use `transform()` instead of `fit_transform()`

### 4. Define Network Depths to Test (Cell 10-11)

**Assignment:** "Depths d ∈ {1, 2, 3, 5, 10, 20}."

```python
depths = [1, 2, 3, 5, 10, 20]

train_accuracies = []
test_accuracies = []
```

**Why these specific depths?**
- **Range:** From shallow (1 layer) to very deep (20 layers)
- **Pattern:** Increases non-linearly (1, 2, 3, then jumps)
- **Purpose:** Captures transition from underfitting → optimal → overfitting

### 5. Main Training Loop (Cell 13)

**Assignment:** "Train MLPClassifier for each depth with fixed hyperparameters."

```python
for d in depths:
    # Create hidden_layer_sizes tuple
    hidden_layer_sizes = tuple([32] * d)
    
    # Define MLPClassifier with fixed hyperparameters
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation='relu',
        solver='adam',
        max_iter=500,
        learning_rate_init=0.001,
        random_state=42
    )
    
    # Train the model
    mlp.fit(X_train_scaled, y_train)
    
    # Predict on both sets
    y_pred_train = mlp.predict(X_train_scaled)
    y_pred_test = mlp.predict(X_test_scaled)
    
    # Calculate accuracy
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    
    # Store results
    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)
    
    print(f"Depth {d:2}: Train Acc = {train_acc:.4f}, Test Acc = {test_acc:.4f}")
```

**Key Implementation Details:**

**Why `tuple([32] * d)`?**
- **Purpose:** Creates tuple of length $d$ with all elements = 32
- **Examples:**
  - `d=1` → `(32,)` (1 hidden layer with 32 neurons)
  - `d=3` → `(32, 32, 32)` (3 hidden layers, 32 neurons each)
  - `d=20` → `(32, 32, ..., 32)` (20 layers)
- **API:** `hidden_layer_sizes` parameter in `MLPClassifier`

**Why `activation='relu'`?**
- **Assignment Requirement:** Fixed hyperparameter
- **ReLU:** $f(x) = \max(0, x)$ (Rectified Linear Unit)
- **Advantages:** Fast to compute, helps avoid vanishing gradients
- **Standard:** Most common activation for hidden layers

**Why `solver='adam'`?**
- **Assignment Requirement:** Fixed hyperparameter
- **Adam:** Adaptive Moment Estimation (advanced gradient descent variant)
- **Advantages:** Adjusts learning rate automatically, works well in practice
- **Alternatives:** 'sgd', 'lbfgs'

**Why `max_iter=500`?**
- **Assignment Requirement:** Fixed parameter
- **Meaning:** Maximum number of epochs (passes through training data)
- **Purpose:** Ensures convergence for most architectures
- **Note:** May stop early if loss converges (controlled by `tol` parameter)

**Why `learning_rate_init=0.001`?**
- **Assignment Requirement:** Fixed initial learning rate
- **Value:** 0.001 is a common default (not too fast, not too slow)
- **Effect:** Controls step size in gradient descent

**Why `random_state=42` for MLP?**
- **Purpose:** Reproducible weight initialization
- **Effect:** Neural network weights start from same random values each run
- **Important:** Without this, results would vary between runs

**Why evaluate on both train and test?**
- **Assignment:** "Record training and test accuracy"
- **Purpose:** Compare memorization (train) vs. generalization (test)
- **Key insight:** Gap between them reveals overfitting

### 6. Plotting Results (Cell 15)

**Assignment:** "Create plot showing training and test accuracy vs. depth."

```python
plt.figure(figsize=(10, 6))
plt.plot(depths, train_accuracies, 'o-', label='Training Accuracy', markersize=8)
plt.plot(depths, test_accuracies, 's-', label='Test Accuracy', markersize=8)
plt.xlabel("Network Depth (Number of Hidden Layers)")
plt.ylabel("Classification Accuracy")
plt.title("Impact of Network Depth on Model Accuracy")
plt.legend()
plt.grid(True, linestyle='--')
plt.xticks(depths)
plt.ylim(0.8, 1.01)
plt.show()
```

**Key Visualization Choices:**

**Why `'o-'` and `'s-'`?**
- **Format:** `'marker-linestyle'`
- **`'o-'`:** Circle markers connected by solid line
- **`'s-'`:** Square markers connected by solid line
- **Purpose:** Distinguish training (circles) from test (squares)

**Why `plt.xticks(depths)`?**
- **Purpose:** Show all tested depths on x-axis (1, 2, 3, 5, 10, 20)
- **Without this:** Matplotlib might skip some labels or use non-integer values

**Why `plt.ylim(0.8, 1.01)`?**
- **Purpose:** Zoom in on relevant range (80% to 100% accuracy)
- **Effect:** Makes differences between models more visible
- **Alternative:** Default would show 0-100%, compressing differences

### 7. Summary Table (Cell 16)

**Assignment:** "Create summary table with Network Depth, Training Accuracy, Test Accuracy."

```python
results_data = {
    "Network Depth": depths,
    "Final Training Accuracy": [round(acc, 4) for acc in train_accuracies],
    "Final Test Accuracy": [round(acc, 4) for acc in test_accuracies]
}
results_df = pd.DataFrame(results_data)

print("\n--- Summary Table ---")
print(results_df.to_string(index=False))
```

**Why `round(acc, 4)`?**
- **Purpose:** Limit to 4 decimal places (e.g., 0.9538)
- **Readability:** Cleaner than 0.95384615...

**Why `to_string(index=False)`?**
- **Purpose:** Print DataFrame without row numbers (0, 1, 2, ...)
- **Result:** Cleaner table for presentation

---

## Interpreting the Results

### Expected Results

| Network Depth | Training Accuracy | Test Accuracy |
|:---:|:---:|:---:|
| **1** | ~0.87 | ~0.85 |
| **2** | ~0.92 | ~0.89 |
| **3** | ~0.95 | ~0.91 |
| **5** | ~0.98 | ~0.90 |
| **10** | ~0.99+ | ~0.87 |
| **20** | ~1.00 | ~0.84 |

### What You Should See in the Plot

**Training Accuracy Curve (Circles):**
- **Trend:** Steadily increases as depth increases
- **At d=1:** Around 87% (underfitting - too simple)
- **At d=20:** Approaches 100% (perfect memorization)
- **Shape:** Monotonically increasing

**Test Accuracy Curve (Squares):**
- **Trend:** Rises, peaks, then falls
- **At d=1:** Around 85% (underfitting)
- **Peak at d=3-5:** Around 90-91% (optimal complexity)
- **At d=20:** Drops to ~84% (overfitting)
- **Shape:** Inverted U-shape

**Gap Between Curves:**
- **Small gap at d=1-3:** Model generalizes well
- **Growing gap at d=5+:** Sign of overfitting
- **Huge gap at d=20:** Training 100%, Test 84% (severe overfitting)

---

## Answering the Assignment Questions

### Question 1: Training Accuracy Trend

**Observation:** Training accuracy **increases monotonically** with network depth, approaching 100% for very deep networks.

**Why does this happen?**

1. **More Parameters:** Deeper networks have more parameters to tune
   - $d=1$: Approximately $32 \times 2 + 32 + 32 + 1 = 129$ parameters
   - $d=20$: Approximately $32 \times 2 + 32 \times 32 \times 19 + 32 + 1 \approx 19,000$ parameters

2. **Increased Capacity:** More parameters → More flexibility to fit complex patterns

3. **Memorization:** With enough parameters, the network can **memorize** the training data
   - Even fits the noise in the data
   - Training accuracy → 100% doesn't mean the model learned the true pattern

4. **No Regularization:** The assignment doesn't use dropout or L2 regularization
   - Network is free to overfit without penalty

**Key Insight:** High training accuracy alone is meaningless. Must compare with test accuracy.

### Question 2: Test Accuracy Trend

**Observation:** Test accuracy **rises initially**, **peaks around d=3-5**, then **drops** for very deep networks.

**Best Generalization Performance:** Around **d=3 to d=5** (approximately 90-91% accuracy)

**What happens for very deep networks (d=10, 20)?**

1. **Performance Degrades:** Test accuracy drops from ~90% to ~84%

2. **Overfitting:** The model learns training-specific patterns (including noise)
   - Works perfectly on training data
   - Fails to generalize to new data

3. **Why It Happens:**
   - **Too many parameters** relative to dataset size (1000 samples)
   - Network fits **noise** in training data
   - These noise patterns don't appear in test data
   - Result: Poor generalization

**Optimal Depth:** Choose **d=3 or d=5** for this problem
- Good test accuracy (~90%)
- Reasonable model complexity
- Good balance between bias and variance

### Question 3: Divergence Between Training and Test Accuracy

**Observation:** For deeper networks, training accuracy approaches 100% while test accuracy drops. The **gap widens** significantly.

**What is this phenomenon called?**

**Overfitting** (also called **high variance**)

**Why does it occur?**

1. **Model Complexity vs. Data Size:**
   - 1000 training samples
   - 20-layer network has ~19,000 parameters
   - **Rule of thumb violated:** Need ~10-100 samples per parameter
   - Result: Model has too much freedom

2. **Fitting Noise:**
   - Training data has noise (from `noise=0.3` parameter)
   - Deep network learns to fit this noise
   - Noise patterns are random → Don't generalize to test set

3. **Lack of Constraints:**
   - No regularization (dropout, L2 penalty)
   - No early stopping based on validation set
   - Network keeps improving training accuracy even after test accuracy peaks

4. **The Bias-Variance Trade-off:**
   - **Shallow networks (d=1):** High bias, low variance (underfitting)
   - **Optimal networks (d=3-5):** Balanced bias and variance
   - **Deep networks (d=20):** Low bias, high variance (overfitting)

**Mathematical View:**

Total Error = Bias² + Variance + Irreducible Error

- **Bias:** Error from wrong assumptions (too simple model)
- **Variance:** Error from sensitivity to training data (too complex model)
- **Trade-off:** Reducing one typically increases the other

For this experiment:
- **d=1:** High bias dominates (underfitting)
- **d=3-5:** Optimal trade-off
- **d=20:** High variance dominates (overfitting)

### Question 4: Model Selection for Practical Deployment

**Recommended Architecture:** **d=3 or d=5** (3 to 5 hidden layers, each with 32 neurons)

**Justification:**

1. **Best Test Accuracy:** Achieves ~90-91% on unseen data
   - Only slightly below training accuracy
   - Small generalization gap

2. **Computational Efficiency:**
   - Faster training than d=20
   - Faster inference (prediction)
   - Lower memory requirements

3. **Robustness:**
   - Less sensitive to small changes in training data
   - More likely to generalize to new, similar datasets

4. **Bias-Variance Trade-off:**
   - **d=3:** Low variance, moderate bias → **Preferred if we value stability**
   - **d=5:** Slightly lower bias, slightly higher variance
   - Both avoid extremes (underfitting and overfitting)

5. **Maintainability:**
   - Simpler architectures are easier to debug
   - Easier to understand model behavior
   - Less prone to training instability

**Why NOT choose other depths?**

- **d=1 or d=2:** Underfitting (test accuracy ~85-89%, unnecessarily low)
- **d=10 or d=20:** Overfitting (test accuracy drops to ~84-87%)
  - Also: Training instability, slower, more memory

**Practical Considerations:**

If deploying in production:
1. Use **cross-validation** to confirm d=3 or d=5 is optimal
2. Add **regularization** (dropout, L2) to improve generalization
3. Use **early stopping** on validation set
4. Monitor for **distribution shift** (test data may differ from training)

**Final Choice:** **d=3** (conservative, stable, efficient, good performance)

---

## Summary Table: Assignment → Code

| Assignment Section | Cell | Function/Code |
|:---|:---:|:---|
| Generate moons dataset | 4 | `make_moons(n_samples=1000, noise=0.3, random_state=42)` |
| 70/30 train/test split | 6 | `train_test_split(X, y, test_size=0.3, random_state=42)` |
| Standardize features | 8 | `StandardScaler().fit_transform()` |
| Define depths to test | 10 | `depths = [1, 2, 3, 5, 10, 20]` |
| Create hidden layer tuple | 13 | `tuple([32] * d)` |
| Train MLP | 13 | `MLPClassifier(...).fit(X_train, y_train)` |
| Evaluate accuracy | 13 | `accuracy_score(y_true, y_pred)` |
| Plot training vs test | 15 | `plt.plot(depths, train_accuracies)` |
| Summary table | 16 | `pd.DataFrame(results_data)` |

---

## Key Takeaways for Exam

1. **Network Architecture:**
   - `hidden_layer_sizes = (32, 32, 32)` → 3 hidden layers, 32 neurons each
   - Depth = number of hidden layers
   - Width = neurons per layer

2. **Critical Preprocessing:**
   - **Always** standardize features for neural networks
   - Fit scaler on training data only (avoid data leakage)

3. **Fixed Hyperparameters:**
   - `activation='relu'` (most common)
   - `solver='adam'` (adaptive learning rate)
   - `max_iter=500` (number of epochs)
   - `random_state=42` (reproducibility)

4. **Overfitting Pattern:**
   - Training accuracy → 100%
   - Test accuracy drops
   - Gap widens (high variance)

5. **Model Selection:**
   - Use test accuracy to choose depth
   - Pick model with best test performance
   - Avoid extremes (too shallow or too deep)

6. **Bias-Variance Trade-off:**
   - Shallow: High bias (underfitting)
   - Optimal: Balanced
   - Deep: High variance (overfitting)
