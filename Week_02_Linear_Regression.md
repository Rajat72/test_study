# Week 2: Linear Regression - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Section 2.1 (Planetary Weather) & 2.2 (Feature Correlation)
- **Code:** `q1.ipynb` and `q2.ipynb`

---

## Assignment 2.1: Planetary Weather Prediction Challenge

### Problem Statement
You are on planet Exo-7. Each day, you collect $d$ sensor readings. **Goal:** Predict tomorrow's temperature from today's sensor data.

### Mathematical Setup (Assignment Section 2.1.2)

**1. Feature Vectors (Sensor Readings):**
$$x \sim \mathcal{N}(\mu, \Sigma)$$
where $\mu \in \mathbb{R}^d$ and $\Sigma$ is positive-definite.

**2. True Climate Law:**
$$y \sim \mathcal{N}(\theta_{\text{climate}}^T x, \sigma^2)$$
where $\theta_{\text{climate}} \in \mathbb{R}^d$ is the "true" parameter.

**3. Dataset Split:** Generate $2m$ samples → Train ($m$) + Test ($m$).

### Learning Task (Assignment Section 2.1.3)

**Step 1: Bayes Optimal** (Assignment asks you to "show")
- Bayes optimal predictor: $\hat{y} = \theta_{\text{climate}}^T x$
- Why? Because $\mathbb{E}[y|x] = \theta_{\text{climate}}^T x$ minimizes MSE.

**Step 2: Parameter Estimation**
- Solve OLS: $\hat{\theta} = \arg\min \sum (y_i - \theta^T x_i)^2$
- Normal Equation: $\hat{\theta} = (X^T X)^{-1} X^T y$

**Step 3: Evaluation Metric**
- Explained Variance: $\text{EV}(T) = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$

### Experiments (Assignment Section 2.1.4)

**Experiment 1:** Fix $d=10$, vary $m \in \{15, 25, ...\}$. Plot EV vs $m$.

**Experiment 2:** Fix $m=200$, vary $d \in \{2, 5, ...\}$. Plot EV vs $d$.

---

## Code Implementation: `q1.ipynb`

### The Core Function: `generate_data`

This implements the exact data generation from Assignment 2.1.2.

```python
def generate_data(d, m, sigma_sq=1.0):
    np.random.seed(0)
    
    # ASSIGNMENT: "Generate μ and Σ"
    mu = np.random.randn(d)
    A = np.random.randn(d, d)
    Sigma = np.dot(A, A.T)  # Ensures Σ is PSD
    
    # ASSIGNMENT: "Let θ_climate be the true parameter"
    theta_climate = np.random.randn(d)
    
    # ASSIGNMENT: "x ~ N(μ, Σ)"
    X = np.random.multivariate_normal(mu, Sigma, 2 * m)
    
    # ASSIGNMENT: "y ~ N(θ^T x, σ²)"
    y = np.dot(X, theta_climate) + np.random.normal(0, np.sqrt(sigma_sq), 2 * m)
    
    # ASSIGNMENT: "Split into Train and Test"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)
    
    return X_train, y_train, X_test, y_test
```

**Key Design Choices:**

1. **Why `Sigma = A @ A.T`?**
   - **Math Fact:** Any matrix of form $AA^T$ is automatically positive semi-definite (PSD).
   - **Assignment Requires:** $\Sigma$ must be PSD (it's a covariance matrix).
   - **Alternative (Wrong):** `Sigma = np.random.randn(d, d)` is NOT guaranteed to be PSD.

2. **Why `multivariate_normal`?**
   - **Assignment Says:** Features must follow $\mathcal{N}(\mu, \Sigma)$ with specific correlations.
   - **Can't Use:** `np.random.randn(2*m, d)` generates independent features (identity covariance).
   - **Must Use:** `multivariate_normal(mu, Sigma)` to respect the covariance structure.

3. **Why `np.sqrt(sigma_sq)`?**
   - **NumPy API:** `np.random.normal(mean, std, size)` takes **standard deviation** (not variance).
   - **Assignment Gives:** $\sigma^2$ (variance).
   - **Fix:** Convert using $\sigma = \sqrt{\sigma^2}$.

### Experiment 1: Varying $m$ (Code Cell 4)

**Assignment Task:** "Keep $d=10$ fixed, vary $m$, plot EV vs $m$."

```python
d_fixed = 10
m_values = range(15, 100, 10)
ev_scores_m = []

for m in m_values:
    try:
        X_train, y_train, X_test, y_test = generate_data(d_fixed, m)
        
        # ASSIGNMENT: "Estimate θ using OLS"
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # ASSIGNMENT: "Compute EV(T)"
        ev_score = explained_variance_score(y_test, y_pred)
        ev_scores_m.append(ev_score)
    except np.linalg.LinAlgError:
        # ASSIGNMENT: "Report if solver fails"
        print(f"Solver failed for m = {m}")
        ev_scores_m.append(np.nan)

plt.plot(m_values, ev_scores_m, marker='o')
```

**What You Should See:**
- For small $m$ (e.g., 15), EV is **low** (maybe even negative!).
- As $m$ increases, EV approaches **1.0** (perfect prediction).
- **Why?** More data → Better estimate of $\theta_{\text{climate}}$ → Better predictions.

### Experiment 2: Varying $d$ (Code Cell 6)

**Assignment Task:** "Keep $m=200$ fixed, vary $d$, plot EV vs $d$."

```python
m_fixed = 200
d_values = range(2, 50, 5)

for d in d_values:
    X_train, y_train, X_test, y_test = generate_data(d, m_fixed)
    # ... same as Experiment 1
```

**What You Should See:**
- For small $d$ (e.g., 2), EV is **high** (problem is easy).
- As $d$ increases towards $m$, EV **drops**.
- **Critical Case:** When $d \approx m$, solver may **fail** (singular matrix).
- **Why?** When $d \geq m$, the matrix $(X^T X)$ is not invertible.

---

## Assignment 2.2: Effect of Correlation, Noise, and Sample Size

### Problem Statement (Assignment Section 2.2.1)

**Goal:** Investigate how $\rho$ (correlation), $\sigma^2$ (noise), and $n$ (sample size) jointly affect Linear Regression compared to the Bayes optimal predictor.

### Mathematical Setup (Assignment Section 2.2.2)

**Fixed Parameters:**
- Dimension: $d = 20$
- True parameter: $w^* = (1, 1, ..., 1)^T \in \mathbb{R}^{20}$

**Covariance Matrix:**
$$\Sigma_{ij} = \rho^{|i-j|}$$
where $\rho \in [0, 1)$ is the feature correlation.

**Labels:**
$$y_i = (w^*)^T x_i + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, \sigma^2)$$

**Bayes Optimal:**
- The best possible predictor is $f^*(x) = (w^*)^T x$.
- The minimum achievable MSE is $\text{MSE}_{\text{Bayes}} = \sigma^2$ (the irreducible noise).

### Experiments (Assignment Section 2.2.3)

Test all combinations of:
- $\rho \in \{0, 0.5, 0.9\}$
- $\sigma^2 \in \{0.01, 1.0, 5.0\}$
- $n \in \{50, 200, 1000\}$

For each combination:
1. Generate $n$ training samples.
2. Fit OLS Linear Regression.
3. Evaluate Test MSE on a large test set.
4. Repeat 25 times (to get average performance).
5. Record **Excess MSE** = $\text{MSE}_{\text{model}} - \sigma^2$.

---

## Code Implementation: `q2.ipynb`

### The Toeplitz Covariance (Code Cell 4)

**Assignment Requires:** $\Sigma_{ij} = \rho^{|i-j|}$.

```python
def create_covariance_matrix(d, rho):
    indices = np.arange(d)      # [0, 1, 2, ..., d-1]
    first_row = rho ** indices  # [1, ρ, ρ², ..., ρ^(d-1)]
    return toeplitz(first_row)
```

**Why `toeplitz`?**
- A **Toeplitz matrix** has constant diagonals.
- Given the first row `[1, ρ, ρ², ρ³, ...]`, it automatically fills:
  ```
  [1    ρ    ρ²   ρ³]
  [ρ    1    ρ    ρ²]
  [ρ²   ρ    1    ρ ]
  [ρ³   ρ²   ρ    1 ]
  ```
- This is **exactly** $\Sigma_{ij} = \rho^{|i-j|}$ without writing a double loop.

### The Simulation Loop (Code Cell 6)

**Assignment Structure:** "For each $(\rho, \sigma^2, n)$, perform 25 trials."

```python
D = 20  # Assignment: d = 20
W_STAR = np.ones((D, 1))  # Assignment: w* = (1, ..., 1)

N_VALUES = [50, 200, 1000]
RHO_VALUES = [0.0, 0.5, 0.9]
SIGMA_SQ_VALUES = [0.01, 1.0, 5.0]
NUM_TRIALS = 25
N_TEST = 10000  # Large test set for stable evaluation

results = {}

for rho in RHO_VALUES:
    cov_matrix = create_covariance_matrix(D, rho)
    mean_vec = np.zeros(D)
    
    # Generate FIXED test set for this ρ
    X_test = np.random.multivariate_normal(mean_vec, cov_matrix, size=N_TEST)
    
    for sigma_sq in SIGMA_SQ_VALUES:
        epsilon_test = np.random.normal(0, np.sqrt(sigma_sq), size=(N_TEST, 1))
        y_test = X_test @ W_STAR + epsilon_test
        
        # ASSIGNMENT: "Bayes MSE = σ²"
        bayes_mse = sigma_sq
        
        for n in N_VALUES:
            trial_mses = []
            
            for trial in range(NUM_TRIALS):
                # ASSIGNMENT: "Generate n samples"
                X_train = np.random.multivariate_normal(mean_vec, cov_matrix, size=n)
                epsilon_train = np.random.normal(0, np.sqrt(sigma_sq), size=(n, 1))
                y_train = X_train @ W_STAR + epsilon_train
                
                # ASSIGNMENT: "Fit OLS"
                model = LinearRegression(fit_intercept=False)
                model.fit(X_train, y_train)
                
                # ASSIGNMENT: "Evaluate Test MSE"
                y_pred = model.predict(X_test)
                model_mse = mean_squared_error(y_test, y_pred)
                trial_mses.append(model_mse)
            
            # ASSIGNMENT: "Gap between MSE and Bayes MSE"
            avg_mse = np.mean(trial_mses)
            excess_mse = avg_mse - bayes_mse
            results[rho][sigma_sq][n] = excess_mse
```

**Key Design Choices:**

1. **Why `fit_intercept=False`?**
   - **Assignment:** Data is generated with zero mean ($\mu = 0$).
   - **True Model:** $y = w^T x$ (no intercept).
   - **Fix:** Tell `LinearRegression` not to add a bias term.

2. **Why re-generate `X_train` 25 times but keep `X_test` fixed?**
   - **Purpose:** Measure **variability** of the estimator across different training sets.
   - **Efficiency:** Same test set ensures fair comparison.

3. **Why 10,000 test samples?**
   - **Reason:** Large test set → Stable MSE estimates (low evaluation noise).

### Plot 1: Excess MSE vs $n$ (Code Cell 8)

**Assignment:** "Plot Test MSE vs $m$ for each $\rho$."

```python
for i, sigma_sq in enumerate(SIGMA_SQ_VALUES):
    for rho in RHO_VALUES:
        n_vals = sorted(results[rho][sigma_sq].keys())
        mse_vals = [results[rho][sigma_sq][n] for n in n_vals]
        plt.plot(n_vals, mse_vals, marker='o', label=f'ρ={rho}')
    plt.xlabel('Sample Size (n)')
    plt.ylabel('Excess MSE')
    plt.title(f'σ² = {sigma_sq}')
```

### Plot 2: Excess MSE vs $\rho$ (Code Cell 10)

**Assignment:** "Plot Test MSE vs $\rho$ for each $m$."

```python
for i, sigma_sq in enumerate(SIGMA_SQ_VALUES):
    for n in N_VALUES:
        rho_vals = sorted(results.keys())
        mse_vals = [results[rho][sigma_sq][n] for rho in rho_vals]
        plt.plot(rho_vals, mse_vals, marker='o', label=f'n={n}')
    plt.xlabel('Feature Correlation (ρ)')
```

---

## Assignment Questions Answered (Section 2.2.5)

### Q1: How does high correlation ($\rho \approx 1$) affect error for small $n$?

**Code Evidence:** Look at the subplot for $\rho=0.9$ with $n=50$. The Excess MSE is **huge**.

**Explanation:**
- High $\rho$ → Features are nearly linearly dependent (multicollinearity).
- Small $n$ → Not enough data to "untangle" correlations.
- Result: $(X^T X)$ is nearly singular → Huge estimation variance → Large error.

### Q2: Does increasing $n$ always close the gap to Bayes MSE?

**Code Evidence:** Look at the $n$-axis (log scale). As $n \to 1000$, all curves approach 0.

**Answer:** Yes. Linear Regression is **consistent**:
$$\lim_{n \to \infty} \hat{w} = w^*$$

**Why?** The true model IS linear ($y = w^* x + \epsilon$), so there's no **model error**, only **estimation error**, which vanishes as $n \to \infty$.

### Q3: For fixed $n$, does increasing $\sigma^2$ make correlation more/less important?

**Code Evidence:** Compare the 3 subplots (different $\sigma^2$).
- When $\sigma^2 = 0.01$ (low noise), the gap between $\rho=0$ and $\rho=0.9$ is **large**.
- When $\sigma^2 = 5.0$ (high noise), the gap is **proportionally smaller**.

**Answer:** Correlation becomes **less important** (relatively) as noise increases.

**Why?** Total error = $\sigma^2 + \text{Estimation Error}$. When $\sigma^2$ dominates, the correlation-induced error is a tiny fraction.

### Q4: When do we achieve near-optimal performance?

**Code Evidence:** Excess MSE $\approx 0$ when $n=1000$ and $\rho=0$.

**Conclusion:** Best performance requires:
1. Large $n$ (reduces estimation variance).
2. Low $\rho$ (avoids multicollinearity).

---

## Summary Table: Assignment → Code

| Assignment Section | File | Cell | Function/Code |
|:---|:---|:---:|:---|
| 2.1.2 Data Generation | `q1.ipynb` | 2 | `generate_data(d, m)` |
| 2.1.3 OLS Estimation | `q1.ipynb` | 4-5 | `LinearRegression().fit()` |
| 2.1.3 EV Metric | `q1.ipynb` | 4-5 | `explained_variance_score()` |
| 2.1.4 Exp 1 (vary $m$) | `q1.ipynb` | 4 | Loop over `m_values` |
| 2.1.4 Exp 2 (vary $d$) | `q1.ipynb` | 6 | Loop over `d_values` |
| 2.2.2 Toeplitz | `q2.ipynb` | 4 | `create_covariance_matrix()` |
| 2.2.3 Simulation | `q2.ipynb` | 6 | Triple loop: `rho`, `σ²`, `n` |
| 2.2.4 Plot 1 | `q2.ipynb` | 8 | MSE vs $n$ |
| 2.2.4 Plot 2 | `q2.ipynb` | 10 | MSE vs $\rho$ |
| 2.2.4 Table | `q2.ipynb` | 12 | `pd.DataFrame().pivot_table()` |
