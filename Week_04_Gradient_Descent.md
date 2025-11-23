# Week 4: Gradient Descent - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Problem 1 - Playing with Step Size in Gradient Descent (Linear Regression)
- **Code:** `Week 4.ipynb`

---

## Assignment Problem 1: Playing with Step Size in Gradient Descent

### Problem Statement

You have a **black-box function** `gradient_descent(...)` that performs one gradient descent update. Your job is to **study how the step size (learning rate) affects the learning process** for linear regression.

### Data Generation (Assignment Section)

**Assignment Requirements:**
1. Generate $N = 2000$ samples from a $d$-dimensional multivariate Gaussian with **mean vector 0 and variance 1**.
2. Choose your own weight vector $w \in \mathbb{R}^d$ and bias $b \in \mathbb{R}$.
3. Generate corresponding predicted labels $y_i$ using:
   $$y = w^T x + b + \text{noise}$$
   where noise is additive Gaussian.

### Training (Assignment Section)

**Assignment Requirements:**
1. Split the $N = 2000$ samples into **80% training** and **20% testing**.
2. Use the provided gradient descent solver to fit a linear regression model (minimize MSE).
3. Run the solver **separately** for each of the following step sizes:
   $$\eta \in \{0.0001, 0.001, 0.01, 0.1\}$$
4. Fix maximum iterations (e.g., 500) for all runs.
5. Record **training loss** and **testing loss** at each iteration.

### Tasks (Assignment Section)

**Task 1:** For each of the four values of $\eta$, create a plot showing:
- x-axis: Iteration Number
- y-axis: Loss (Mean Squared Error)
- Both training and test loss curves (use legend)

**Task 2:** Provide detailed commentary addressing:
- **Convergence Speed:** Which $\eta$ converges to low error fastest?
- **Divergence:** Does any $\eta$ cause loss to increase (divergence)? How is this visible?
- **Underfitting/Slow Convergence:** Does any $\eta$ result in very slow convergence or suboptimal loss?

---

## Code Implementation: `Week 4.ipynb`

### 1. Data Generation (Cells 6-10)

**Assignment:** "Generate N = 2000 samples from d-dimensional multivariate Gaussian with mean 0 and variance 1."

```python
# Cell 6: Set parameters
N = 2000  # Number of samples
d = 10    # Number of features
np.random.seed(42)
```

```python
# Cell 7: Generate features
X = np.random.multivariate_normal(mean=np.zeros(d), cov=np.eye(d), size=N)
```

**Key Design Choices:**

**Why `np.zeros(d)` for mean?**
- **Assignment Says:** "mean vector 0"
- **Implementation:** `mean=np.zeros(d)` creates $\mu = [0, 0, ..., 0]^T \in \mathbb{R}^d$

**Why `cov=np.eye(d)` for covariance?**
- **Assignment Says:** "variance 1" (for each feature)
- **Implementation:** `np.eye(d)` creates identity matrix $I_d$ (diagonal = 1, off-diagonal = 0)
- **Math:** This means each feature has variance 1 and features are **uncorrelated**.

**Why `multivariate_normal` instead of `randn`?**
- **Flexibility:** Can easily change covariance structure if needed.
- **Clarity:** Explicitly shows we're sampling from $\mathcal{N}(\mu, \Sigma)$.
- **Alternative (simpler):** `X = np.random.randn(N, d)` would work for identity covariance.

```python
# Cell 8: Choose true parameters
w_true = np.random.randn(d, 1)
b_true = np.array([[-2.5]])
```

**Why `randn(d, 1)` with shape `(d, 1)` instead of `(d,)`?**
- **Reason:** Ensures matrix multiplication works: `X @ w_true` requires `w_true` to be a column vector.
- **Result:** `y` has shape `(N, 1)` instead of `(N,)` (cleaner for later operations).

```python
# Cell 9: Generate labels
noise = np.random.randn(N, 1) * 0.5
y = X @ w_true + b_true + noise
```

**Why `* 0.5` for noise?**
- **Choice:** Standard deviation = 0.5 (variance = 0.25).
- **Assignment:** "additive Gaussian noise" (magnitude not specified, so we choose).
- **Effect:** Controls signal-to-noise ratio in the problem.

### 2. Data Splitting (Cell 11)

**Assignment:** "Split into training set (80%) and testing set (20%)."

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

**Key Parameters:**
- `test_size=0.2` → 20% test, 80% train (exactly as assignment requires)
- `random_state=42` → Reproducibility

### 3. The Black Box Gradient Descent (Cell 5)

**Assignment:** "You have a black-box function `gradient_descent(...)`."

```python
def black_box_gd(X_train, y_train, weights, bias, learning_rate):
    n_samples = X_train.shape[0]
    
    # 1. Calculate predictions
    y_pred = X_train @ weights + bias
    
    # 2. Calculate error
    error = y_pred - y_train
    
    # 3. Calculate gradients
    gradient_weights = (2 / n_samples) * X_train.T @ error
    gradient_bias = (2 / n_samples) * np.sum(error)
    
    # 4. Update parameters
    new_weights = weights - learning_rate * gradient_weights
    new_bias = bias - learning_rate * gradient_bias
    
    return new_weights, new_bias
```

**Mathematical Derivation:**

Loss function (MSE):
$$L(w, b) = \frac{1}{n} \sum_{i=1}^{n} (y_i - (w^T x_i + b))^2$$

Gradient w.r.t. $w$:
$$\nabla_w L = \frac{2}{n} X^T (Xw + b - y)$$

Gradient w.r.t. $b$:
$$\nabla_b L = \frac{2}{n} \sum_{i=1}^{n} (Xw + b - y)_i$$

Update rules:
$$w_{t+1} = w_t - \eta \nabla_w L$$
$$b_{t+1} = b_t - \eta \nabla_b L$$

**Key Implementation Details:**

**Why `X_train.T @ error` for weight gradient?**
- **Math:** $\nabla_w L = \frac{2}{n} X^T e$ where $e = Xw - y$
- **Code:** `X_train.T @ error` computes $X^T e$ (matrix-vector multiplication)

**Why `(2 / n_samples)` factor?**
- **Math:** Derivative of $(a - b)^2$ is $2(a - b)$, average over $n$ samples gives $\frac{2}{n}$
- **Note:** Some implementations omit the 2 (absorbed into learning rate)

**Why `np.sum(error)` for bias gradient?**
- **Math:** $\nabla_b L = \frac{2}{n} \sum e_i$ (sum all errors, bias affects all predictions equally)
- **Code:** `np.sum(error)` sums all elements

### 4. The Solver Function (Cell 15)

**Assignment:** "Record training loss and testing loss at each iteration."

```python
def solver(X_train, y_train, X_test, y_test, eta, iterations):
    m, d = X_train.shape
    w = np.zeros((d, 1))  # Initialize weights to zero
    b = 0                  # Initialize bias to zero
    
    train_losses = []
    test_losses = []
    
    for i in range(iterations):
        # Update using gradient descent
        w, b = black_box_gd(X_train, y_train, w, b, eta)
        
        # Record losses
        train_losses.append(mean_squared_error(y_train, X_train @ w + b))
        test_losses.append(mean_squared_error(y_test, X_test @ w + b))
    
    return train_losses, test_losses
```

**Key Design Choices:**

**Why initialize `w = np.zeros((d, 1))`?**
- **Standard Practice:** Zero initialization is common for convex problems (MSE is convex).
- **Alternative:** Random initialization (not necessary for linear regression).

**Why record loss at EVERY iteration?**
- **Assignment:** "Record loss at each iteration" (not just final loss).
- **Purpose:** Create the plots showing convergence trajectory.

**Why compute test loss during training?**
- **Purpose:** Monitor generalization (detect overfitting if train loss << test loss).
- **Note:** In real scenarios, test set should not influence training decisions.

### 5. Experimentation (Cells 17-18)

**Assignment:** "Run the solver separately for each step size."

```python
# Cell 17: Define parameters
learning_rates = [0.0001, 0.001, 0.01, 0.1, 1]
max_iterations = 500
```

**Note:** Code includes $\eta = 1$ (not in assignment spec) to demonstrate **divergence**.

```python
# Cell 18: Run experiments and plot
for eta in learning_rates:
    train_loss_hist, test_loss_hist = solver(
        X_train, y_train, X_test, y_test, eta, max_iterations
    )
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(max_iterations), train_loss_hist, label='Training Loss')
    plt.plot(range(max_iterations), test_loss_hist, label='Test Loss', linestyle='--')
    
    plt.yscale('log')  # CRITICAL for visualization
    
    plt.title(f'Loss vs. Iterations for Learning Rate (η) = {eta}')
    plt.xlabel('Iteration Number')
    plt.ylabel('Mean Squared Error (Log Scale)')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()
```

**Key Visualization Choices:**

**Why `plt.yscale('log')`?**
- **Problem:** Loss values span many orders of magnitude (e.g., from 100 to 0.001).
- **Solution:** Log scale shows **relative** change (each unit drop on y-axis = 10x improvement).
- **Without Log Scale:** All converged curves look identical (flat line at bottom).

**Why separate plot for each $\eta$?**
- **Clarity:** Each learning rate has very different behavior (some converge fast, some diverge).
- **Alternative:** Could plot all on one figure, but overlapping curves are hard to read.

---

## Answering the Assignment Questions

### Question 1: Convergence Speed

**Code Evidence:** Compare the plots for different $\eta$ values.

| Learning Rate | Behavior |
|:---|:---|
| $\eta = 0.0001$ | Very slow decline (almost flat line) |
| $\eta = 0.001$ | Moderate convergence speed |
| $\eta = 0.01$ | Fast convergence |
| $\eta = 0.1$ | **Fastest convergence** (reaches low loss in ~50 iterations) |
| $\eta = 1$ | **Diverges** (loss increases) |

**Answer:** $\eta = 0.1$ converges to low error the fastest. The plot shows a steep downward slope in the first ~50 iterations, then flattens (convergence).

**Why?** Larger learning rate → Bigger steps toward minimum → Faster convergence (as long as we don't overshoot).

### Question 2: Divergence

**Code Evidence:** Look at the plot for $\eta = 1$.

**What You Should See:**
- Loss starts at some initial value (e.g., ~300).
- Instead of decreasing, loss **increases** exponentially.
- On log scale, the line goes **upward** (possibly reaching $10^{10}$ or higher).

**Answer:** $\eta = 1$ causes divergence. This is visible as an **upward-sloping line** in the plot.

**Why Does This Happen?**
- **Math:** The update step is $w_{t+1} = w_t - \eta \nabla L$.
- **Problem:** When $\eta$ is too large, the update **overshoots** the minimum.
- **Result:** Each iteration moves **further away** from the optimal solution.
- **Analogy:** Trying to walk down a valley, but your steps are so large you jump to the other side and climb up.

### Question 3: Underfitting / Slow Convergence

**Code Evidence:** Look at the plot for $\eta = 0.0001$.

**What You Should See:**
- Loss decreases very slowly (shallow downward slope).
- After 500 iterations, loss is still relatively high (e.g., ~1.0 instead of ~0.2).
- The curve hasn't flattened (still decreasing, but slowly).

**Answer:** $\eta = 0.0001$ results in very slow convergence. The plot shows the loss is still decreasing at iteration 500, meaning it hasn't reached the minimum yet.

**Why?**
- **Math:** Update step is $\Delta w = \eta \nabla L$.
- **Problem:** When $\eta$ is too small, each step is tiny.
- **Result:** Takes many more iterations to reach the minimum (might need 10,000+ iterations instead of 500).

---

## Summary Table: Assignment → Code

| Assignment Section | Cell | Function/Code |
|:---|:---:|:---|
| Data Generation (N=2000, d-dim Gaussian) | 7 | `np.random.multivariate_normal(np.zeros(d), np.eye(d), N)` |
| Choose w and b | 8 | `w_true = np.random.randn(d, 1)` |
| Generate labels with noise | 9 | `y = X @ w_true + b_true + noise` |
| Split 80/20 train/test | 11 | `train_test_split(X, y, test_size=0.2)` |
| Gradient descent black box | 5 | `black_box_gd(X, y, w, b, eta)` |
| Solver loop (record losses) | 15 | `solver(X_train, y_train, X_test, y_test, eta, iterations)` |
| Run for multiple η | 17-18 | Loop over `learning_rates = [0.0001, 0.001, 0.01, 0.1]` |
| Plot loss vs iteration | 18 | `plt.plot()` with `plt.yscale('log')` |

---

## Key Takeaways for Exam

1. **Matrix Operations:**
   - `X @ w` = Matrix-vector multiplication ($Xw$)
   - `X.T @ error` = Gradient computation ($X^T e$)

2. **Learning Rate Effects:**
   - Too small ($\eta = 0.0001$) → Slow convergence
   - Just right ($\eta = 0.01$ to $0.1$) → Fast convergence
   - Too large ($\eta = 1$) → Divergence

3. **Visualization:**
   - Always use `plt.yscale('log')` for loss plots
   - Log scale reveals convergence rate (slope = speed)

4. **Initialization:**
   - Zero initialization works for convex problems (linear regression)
   - Shape matters: `w` must be `(d, 1)` for matrix multiplication

5. **Gradient Descent Formula:**
   $$w_{t+1} = w_t - \eta \cdot \frac{2}{n} X^T (Xw_t - y)$$
