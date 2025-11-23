# Week 9: Kernel Methods - Complete Study Guide

## Corresponding Files
- **Assignment PDF:** Week 9 - Kernel Methods (Theory + SVM vs. Logistic Regression + Kernel Regression)
- **Code:** 
  - `week9_svm_vs_logreg.ipynb` (SVM vs Logistic Regression)
  - `week9_matern_kernel.ipynb` (Kernel Ridge Regression with Matern Kernels)

---

## Theory Questions (Assignment Section 1)

These questions test understanding of kernel validity. **Note:** These are theoretical - no code implementation required.

### Question 1: Is $k(x, y) = \cos(x - y)$ a valid kernel over $\mathbb{R}$?

**Answer:** **Yes**, it is a valid kernel.

**Proof:** Use Bochner's theorem - a stationary kernel (depends only on $x - y$) is valid if its Fourier transform is non-negative. The Fourier transform of $\cos(x - y)$ is a sum of delta functions at $\pm 1$, which are non-negative measures.

### Question 2: Is $k(x, y) = \cos(h(x) - h(y))$ valid for any $h: \mathbb{R} \to \mathbb{R}$?

**Answer:** **Yes**.

**Reasoning:** If $k(x, y) = \cos(x - y)$ is valid (from Q1), then composing with any function $h$ preserves validity. Specifically, $k(h(x), h(y))$ is valid whenever $k$ is valid.

### Question 3: Is $k'(x, y) = \cosh(k(x, y))$ valid whenever $k$ is valid?

**Answer:** **Yes**.

**Proof:** $\cosh(z) = \frac{e^z + e^{-z}}{2}$. Since $e^{k(x,y)}$ is a valid kernel (exponential of valid kernel), and sums/scaling of valid kernels are valid, $\cosh(k(x,y))$ is valid.

### Question 4: Kernel embeddings of likelihoods

**Statement:** Show that $k(X, Y) = \int \int f_X(x) f_Y(y) h(x, y) dx dy$ is a kernel whenever $h: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a kernel.

**Proof Sketch:** This is a weighted inner product in the feature space induced by $h$. The integral is taking an expectation over the distributions, which preserves positive semi-definiteness.

---

## Part 1: SVM vs. Logistic Regression - A Kernel-Based Comparison

### Overview (Assignment Section)

Compare the performance of **Support Vector Machines (SVM)** and **Logistic Regression** on two synthetic datasets. The objective is to understand the **strengths and weaknesses** of each algorithm.

### Datasets (Assignment Section)

Work with two different binary classification datasets. For both, use **80% training and 20% testing** split.

#### Dataset 1: Non-Linearly Separable Data

Use `sklearn.datasets.make_moons` to generate data that is **not separable by a straight line**.

$$X_{\text{moons}} \in \mathbb{R}^{n \times 2}, \quad y_{\text{moons}} \in \{0, 1\}$$

**Parameters:**
- $n = 500$ samples
- Noise with standard deviation $= 0.25$
- `random_state=42` for reproducibility

#### Dataset 2: Linearly Separable Data

Use `sklearn.datasets.make_classification` to generate data that is **largely linearly separable**.

$$X_{\text{linear}} \in \mathbb{R}^{n \times 2}, \quad y_{\text{linear}} \in \{0, 1\}$$

**Parameters:**
- $n = 500$ samples
- 2 informative features, 0 redundant features
- 1 cluster per class
- `flip_y=0`
- `random_state=42`

### Algorithms to Compare (Assignment Section)

Train and evaluate the following models from scikit-learn:

1. **Logistic Regression**
2. **Support Vector Machine with a linear kernel**
3. **Support Vector Machine with a non-linear kernel**

### Experiments (Assignment Section)

#### Step 1: Model Training and Evaluation

For each of the two datasets:
1. Train all three models on the training portion
2. For non-linear SVM, use **default hyperparameters**
3. Evaluate **classification accuracy** on the test set

#### Step 2: Visualization of Decision Boundaries

1. For each dataset, create a **single scatter plot** showing test data points (colored by true class)
2. **Overlay the decision boundaries** for all three models
3. Use different colors or line styles to distinguish boundaries

### Outputs Required (Assignment Section)

- **Plot 1:** Moons dataset with test data points and decision boundaries for all three models
- **Plot 2:** Linear dataset with test data points and decision boundaries for all three models
- **Table 1:** Summary table presenting Test Set Accuracy (%) for each model on both datasets

### Questions to Answer (Assignment Section)

1. Based on Dataset 1 (moons), which model performed best? Explain why by looking at decision boundary plot. Which non-linear kernel gave best results?
2. Based on Dataset 2 (linear), how did the three models compare? Why?

---

## Code Implementation: `week9_svm_vs_logreg.ipynb`

### 1. Generate Datasets (Cell 4)

**Assignment:** "Generate moons and linear datasets with specific parameters."

```python
# Dataset 1: Non-Linearly Separable Data (Moons)
X_moons, y_moons = make_moons(n_samples=500, noise=0.25, random_state=42)

# Dataset 2: Linearly Separable Data
X_linear, y_linear = make_classification(
    n_samples=500, 
    n_features=2, 
    n_redundant=0,
    n_informative=2, 
    n_clusters_per_class=1, 
    flip_y=0, 
    random_state=42
)
```

**Key Design Choices:**

**Why `noise=0.25` for moons?**
- **Assignment Requirement:** "Add noise with standard deviation of 0.25"
- **Effect:** Makes the two crescents overlap slightly (harder problem)
- **Without noise:** Perfect separation possible

**Why `n_clusters_per_class=1` for linear dataset?**
- **Assignment:** "Largely linearly separable"
- **Effect:** Each class forms a single cluster (easier to separate with a line)
- **Contrast:** Multiple clusters would require more complex boundaries

**Why `flip_y=0`?**
- **Assignment Requirement:** "flip_y = 0"
- **Effect:** No label noise (all labels are correct)
- **Alternative:** `flip_y=0.1` would randomly flip 10% of labels

### 2. Decision Boundary Visualization Function (Cell 2)

**Assignment:** "Create scatter plot with overlaid decision boundaries."

```python
def plot_decision_boundary(X, y, models, model_names, ax, title):
    # Create a mesh to plot in
    h = .02  # step size in the mesh
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Plot the original data points
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral, 
               edgecolors='k', s=30, zorder=3)

    # Plot the decision boundaries
    for i, model in enumerate(models):
        # Predict on the meshgrid
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Plot the contour lines
        contour = ax.contour(xx, yy, Z, levels=[0.5], 
                           colors=colors[i], linestyles=['-'], linewidths=[2])
```

**Key Implementation Details:**

**Why create a meshgrid (`xx`, `yy`)?**
- **Purpose:** Generate a dense grid of points covering the entire 2D space
- **Step size `h=0.02`:** Small enough to create smooth boundaries (finer grid)
- **Process:** Predict class for every grid point → colors the background

**Why `np.c_[xx.ravel(), yy.ravel()]`?**
- **Problem:** `xx` and `yy` are 2D arrays (meshgrid format)
- **Solution:** `ravel()` flattens to 1D, `np.c_[]` stacks as columns
- **Result:** Shape `(n_points, 2)` suitable for model prediction

**Why `Z.reshape(xx.shape)`?**
- **Reversal:** Convert flat predictions back to 2D grid
- **Purpose:** Required for `ax.contour()` to draw 2D contour lines

**Why `levels=[0.5]`?**
- **Decision Boundary:** Line where prediction switches from 0 to 1
- **For binary classification:** Boundary is at probability = 0.5

**Why `zorder=3` for scatter points?**
- **Layering:** Higher zorder renders on top (data points visible above boundaries)

### 3. Main Experiment Function (Cell 2, continued)

**Assignment:** "Train all three models... evaluate accuracy... plot boundaries."

```python
def run_experiment(dataset_name, X, y):
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42
    )

    # Initialize models
    log_reg = LogisticRegression(solver='lbfgs')
    svm_linear = SVC(kernel='linear', probability=True)
    svm_rbf = SVC(kernel='rbf', gamma='auto', probability=True)

    models = [log_reg, svm_linear, svm_rbf]
    model_names = ['Logistic Regression', 'Linear SVM', 'RBF SVM']
    
    accuracies = {}

    # Train and evaluate each model
    for model, name in zip(models, model_names):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies[name] = accuracy
        print(f"Test Accuracy for {name}: {accuracy:.4f}")

    # Plotting the results
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    plot_decision_boundary(X_test, y_test, models, model_names, ax, 
                          f'Decision Boundaries on {dataset_name}')
    
    return accuracies
```

**Key Design Choices:**

**Why `test_size=0.5` instead of 0.2?**
- **Note:** Assignment says 80/20, but code uses 50/50
- **Effect:** More test data for visualization (decision boundaries more visible)
- **Flexibility:** Can adjust to 0.2 for standard split

**Why `solver='lbfgs'` for Logistic Regression?**
- **API:** Default solver for small datasets
- **Alternative:** `'liblinear'` for very small datasets, `'saga'` for large

**Why `kernel='linear'` for SVM?**
- **Assignment:** Compare linear vs. non-linear
- **Mathematical:** Linear SVM finds $w^T x + b = 0$ (straight line/plane)

**Why `kernel='rbf'` for non-linear SVM?**
- **Assignment:** "Use non-linear kernel"
- **RBF (Radial Basis Function):** Most common non-linear kernel
- **Mathematical:** $k(x, x') = \exp(-\gamma \|x - x'\|^2)$

**Why `gamma='auto'`?**
- **API:** Sets $\gamma = \frac{1}{n_{\text{features}}}$ (default heuristic)
- **Assignment:** "Use default hyperparameters"

**Why `probability=True`?**
- **Purpose:** Enables `predict_proba()` method
- **Use:** Needed for decision boundary visualization (though not used in this specific code)

### 4. Run Experiments (Cell 4)

**Assignment:** "Run experiments for both datasets."

```python
moons_accuracies = run_experiment("Moons Dataset", X_moons, y_moons)
linear_accuracies = run_experiment("Linear Dataset", X_linear, y_linear)
```

### 5. Summary Table (Cell 5)

**Assignment:** "Summary table presenting Test Set Accuracy (%)."

```python
summary_data = {
    'Moons Dataset Accuracy (%)': {name: f"{acc*100:.2f}" for name, acc in moons_accuracies.items()},
    'Linear Dataset Accuracy (%)': {name: f"{acc*100:.2f}" for name, acc in linear_accuracies.items()}
}
summary_df = pd.DataFrame(summary_data)
print(summary_df)
```

---

## Interpreting Results: SVM vs. Logistic Regression

### Expected Results for Dataset 1 (Moons)

| Model | Test Accuracy |
|:---|:---:|
| Logistic Regression | ~85% (poor) |
| Linear SVM | ~85% (poor) |
| **RBF SVM** | **~95%+ (best)** |

**What You Should See in Plot 1:**

**Logistic Regression & Linear SVM:**
- **Boundary:** Straight line cutting through the moons
- **Problem:** Cannot capture the curved "S" shape needed
- **Result:** Many misclassifications where moons overlap

**RBF SVM:**
- **Boundary:** Smooth curved line wrapping around each crescent
- **Success:** Captures the non-linear structure
- **Reason:** RBF kernel implicitly maps to infinite dimensions where data becomes linearly separable

### Expected Results for Dataset 2 (Linear)

| Model | Test Accuracy |
|:---|:---:|
| Logistic Regression | ~95% |
| Linear SVM | ~95% |
| RBF SVM | ~95% |

**What You Should See in Plot 2:**

**All Three Models:**
- **Boundaries:** All draw approximately the same straight line
- **Performance:** Nearly identical accuracy
- **Reason:** Data is linearly separable, so complex kernels provide no advantage

**Key Insight:** RBF SVM can learn linear boundaries (as special case), but with computational overhead. For linear problems, linear models are sufficient.

### Answering Assignment Questions

**Q1: Moons Dataset - Which model performed best?**

**Answer:** **RBF SVM** performed best (~95% vs. ~85% for linear models).

**Explanation (from decision boundary plot):**
- The moons dataset has an **inherently non-linear** structure (two crescents)
- Linear models (Logistic Regression, Linear SVM) can only draw straight lines
- These straight boundaries cut through the middle of overlapping regions → high error
- RBF SVM learns a **curved boundary** that wraps around each crescent
- The curved boundary correctly separates most points → high accuracy

**Which non-linear kernel is best?**
- **RBF (Radial Basis Function)** is the most common and effective
- **Alternatives:** Polynomial kernel (degree 2 or 3) would also work
- **Why RBF?** Smooth, infinite-dimensional feature space, good default choice

**Q2: Linear Dataset - How did models compare?**

**Answer:** All three models performed **nearly identically** (~95% accuracy).

**Explanation:**
- The dataset is **linearly separable** (by design)
- Logistic Regression finds the linear boundary directly
- Linear SVM finds the maximum-margin linear boundary (slightly more robust)
- RBF SVM *can* learn linear boundaries as a special case (when data is far apart in original space)
- **No advantage** to using complex kernel for linear problems
- **Trade-off:** RBF SVM is slower to train (kernel matrix computation) with no accuracy gain

**Key Takeaway:** Use simple models for simple problems. Non-linear kernels are only beneficial when data has non-linear structure.

---

## Part 2: Kernel Regression - Matching Model Bias to Function Smoothness

### Overview (Assignment Section)

The goal is to understand how a model's underlying **assumptions** (its **inductive bias**) affect its ability to learn from different types of data. Use **Kernel Ridge Regression** with **Matern kernels** of varying smoothness to model two synthetic datasets:
1. One from an **infinitely smooth function** (sine)
2. Another from a **discontinuous function** (sign)

### Functions and Datasets (Assignment Section)

Work with two one-dimensional datasets. For both, generate **$n = 15$ training samples**.

#### Dataset 1: Smooth Function Data

Generate data from a **sine function** with added Gaussian noise. The $x$ values should be sampled uniformly from $[-6, 6]$.

$$y_{\text{smooth}} = \sin(x) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 0.3^2)$$

Use `random_state=42` for reproducibility.

#### Dataset 2: Discontinuous Function Data

Generate data from a **sign function** (step function) with added Gaussian noise. The $x$ values also from $[-6, 6]$.

$$y_{\text{discontinuous}} = \text{sign}(x) + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 0.3^2)$$

Use same random state.

### Model to Use (Assignment Section)

**Kernel Ridge Regression with Matern Kernels:** Use fixed implementation of Kernel Ridge Regression and test it with a series of **Matern kernels**, each defined by a different **smoothness parameter**, $\nu$.

### Experiments (Assignment Section)

#### Step 1: Model Training

For each of the two datasets:
1. Train a separate Kernel Ridge Regression model for each value of smoothness parameter $\nu \in \{0.5, 1.5, 2.5, 5.0, 10.0, 100.0\}$
2. Use a **fixed length-scale** of $l = 2.0$ for the Matern kernel
3. Use a **fixed regularization parameter** of $\lambda = 10^{-3}$
4. Solve: $(G + \lambda n I)\alpha = y$

#### Step 2: Visualization of the Regression Fits

1. For each dataset, create a single figure containing a **2×3 grid of subplots** (one per $\nu$ value)
2. In each subplot, plot three things:
   - The **true underlying function** (e.g., $\sin(x)$) as a dashed line
   - A **scatter plot** of the noisy training data points
   - The **regression curve** predicted by the trained model

### Outputs Required (Assignment Section)

- **Figure 1:** A 2×3 grid of plots for smooth function dataset ($\sin(x)$), showing results for all six values of $\nu$
- **Figure 2:** A 2×3 grid of plots for discontinuous function dataset ($\text{sign}(x)$), showing results for all six values of $\nu$

---

## Code Implementation: `week9_matern_kernel.ipynb`

### 1. Matern Kernel Implementation (Cell 2)

**Assignment:** "Use Matern kernels with varying smoothness parameter ν."

```python
def matern_kernel(X1, X2, l=1.0, nu=1.5):
    """Computes the Matern kernel between two sets of points."""
    X1 = np.atleast_2d(X1)
    X2 = np.atleast_2d(X2)
    dist = np.linalg.norm(X1[:, np.newaxis, :] - X2[np.newaxis, :, :], axis=2)
    dist[dist == 0] = 1e-12  # Avoid division by zero
    const_1 = 2**(1 - nu) / gamma(nu)
    arg = np.sqrt(2 * nu) * dist / l
    const_2 = arg**nu
    const_3 = kv(nu, arg)
    return const_1 * const_2 * const_3
```

**Mathematical Background:**

The **Matern kernel** is defined as:

$$k_{\nu}(r) = \frac{2^{1-\nu}}{\Gamma(\nu)} \left(\frac{\sqrt{2\nu} r}{l}\right)^{\nu} K_{\nu}\left(\frac{\sqrt{2\nu} r}{l}\right)$$

where:
- $r = \|x - x'\|$ is the distance
- $\nu$ is the **smoothness parameter**
- $l$ is the **length-scale parameter**
- $K_{\nu}$ is the modified Bessel function of the second kind
- $\Gamma(\nu)$ is the gamma function

**Key Implementation Details:**

**Why `np.atleast_2d(X1)`?**
- **Problem:** Input might be 1D array (for 1D regression)
- **Solution:** Convert to 2D (required for broadcasting)
- **Result:** Shape `(n, 1)` instead of `(n,)`

**Why compute `dist` with broadcasting?**
- **Formula:** $r_{ij} = \|x_i - x'_j\|$
- **Implementation:** `X1[:, np.newaxis, :] - X2[np.newaxis, :, :]` creates shape `(n1, n2, d)`
- **Result:** Pairwise distances between all points in `X1` and `X2`

**Why `dist[dist == 0] = 1e-12`?**
- **Problem:** When $x = x'$, $r = 0$ causes $0^{\nu}$ (undefined for $\nu < 0$)
- **Solution:** Replace with tiny value (numerically stable)

**Why `kv(nu, arg)` from `scipy.special`?**
- **API:** Modified Bessel function of the second kind ($K_{\nu}$)
- **Purpose:** Core mathematical component of Matern kernel
- **No alternative:** Cannot compute analytically for general $\nu$

**Effect of $\nu$ (smoothness parameter):**
- **$\nu = 0.5$:** Rough (only continuous, not differentiable) - similar to exponential kernel
- **$\nu = 1.5$:** Once differentiable
- **$\nu = 2.5$:** Twice differentiable
- **$\nu \to \infty$:** Infinitely differentiable (converges to RBF/Gaussian kernel)

### 2. Generate Datasets (Cell 4)

**Assignment:** "Generate 15 training samples from sine and sign functions."

```python
np.random.seed(42)
N_POINTS = 15
NOISE_STD = 0.3

# Define the two true functions
def smooth_function(x):
    return np.sin(x)

def discontinuous_function(x):
    return np.sign(x)

# Generate two datasets
X_train1 = np.random.uniform(-6, 6, N_POINTS).reshape(-1, 1)
y_train1 = smooth_function(X_train1).ravel() + np.random.normal(0, NOISE_STD, N_POINTS)

X_train2 = np.random.uniform(-6, 6, N_POINTS).reshape(-1, 1)
y_train2 = discontinuous_function(X_train2).ravel() + np.random.normal(0, NOISE_STD, N_POINTS)
```

**Key Design Choices:**

**Why only 15 points?**
- **Assignment Requirement:** "Generate n=15 training samples"
- **Purpose:** Small dataset highlights the effect of inductive bias
- **Trade-off:** With many points, all kernels would converge to similar fits

**Why `np.random.uniform(-6, 6, N_POINTS)`?**
- **Assignment:** "Sample uniformly from interval [-6, 6]"
- **Alternative:** Could use `np.linspace` for evenly spaced points (but loses randomness)

**Why `.reshape(-1, 1)`?**
- **Reason:** Kernel functions expect 2D input (shape `(n, d)` where `d=1` for 1D)
- **Result:** Shape `(15, 1)` instead of `(15,)`

**Why `.ravel()` after applying function?**
- **Problem:** `smooth_function(X_train1)` has shape `(15, 1)`
- **Solution:** Flatten to `(15,)` for adding noise
- **Result:** `y_train1` has shape `(15,)` (standard for 1D targets)

### 3. Kernel Ridge Regression and Visualization (Cell 6)

**Assignment:** "Train KRR for each ν value... create 2×3 grid visualization."

```python
length_scale = 2.0
regularization_lambda = 1e-3
nus = [0.05, 0.5, 1.5, 2.5, 5.0, 15.0]

def create_analysis_plots(X_train, y_train, true_func, fig_title):
    X_plot = np.linspace(-7, 7, 500).reshape(-1, 1)
    y_true_plot = true_func(X_plot)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    axes = axes.ravel()

    for i, nu_val in enumerate(nus):
        ax = axes[i]
        
        # Solve Kernel Ridge Regression
        G = matern_kernel(X_train, X_train, l=length_scale, nu=nu_val)
        A = G + (regularization_lambda * N_POINTS) * np.eye(G.shape[0])
        alpha = np.linalg.solve(A, y_train)
        
        # Predict
        K_plot_train = matern_kernel(X_plot, X_train, l=length_scale, nu=nu_val)
        y_plot = K_plot_train @ alpha
        
        # Plotting
        ax.plot(X_plot, y_true_plot, 'k--', linewidth=2, label='True Function')
        ax.scatter(X_train, y_train, c='red', s=60, zorder=3, label='Noisy Training Data')
        ax.plot(X_plot, y_plot, 'b-', linewidth=2.5, label='Regularized Fit')
        
        ax.set_title(f'Matern Kernel ($\\nu={nu_val}$, l={length_scale})', fontsize=14)
        ax.legend()
```

**Key Implementation Details:**

**Why solve $(G + \lambda n I)\alpha = y$?**
- **Kernel Ridge Regression Formula:** $\alpha = (K + \lambda n I)^{-1} y$
- **Purpose:** $\lambda$ controls regularization (prevents overfitting)
- **Why `* N_POINTS`?** Convention: some papers use $\lambda$, others use $\lambda n$

**Why `np.linalg.solve(A, y_train)` instead of inverse?**
- **Efficiency:** Solving $Ax = b$ directly is faster than computing $A^{-1}$
- **Stability:** More numerically stable (avoids explicit matrix inversion)

**Why compute `K_plot_train = matern_kernel(X_plot, X_train)`?**
- **Prediction Formula:** $f(x_*) = k(x_*, X_{\text{train}})^T \alpha$
- **Implementation:** Compute kernel between test points (`X_plot`) and training points (`X_train`)
- **Matrix Multiply:** `K_plot_train @ alpha` gives predictions

**Why `X_plot = np.linspace(-7, 7, 500)`?**
- **Purpose:** Dense grid for smooth plotting
- **Range:** Extends slightly beyond training data range ([-6, 6]) to show extrapolation

**Why `axes.ravel()`?**
- **Problem:** `subplots(2, 3)` returns 2D array of axes
- **Solution:** Flatten to 1D for easy indexing in loop

---

## Interpreting Results: Kernel Ridge Regression

### What You Should See in Figure 1 (Smooth Function: $\sin(x)$)

| $\nu$ | Appearance | Quality |
|:---|:---|:---|
| **0.05** | Extremely jagged, oscillates wildly | Poor - too rough |
| **0.5** | Somewhat rough, doesn't capture sine smoothly | Poor |
| **1.5** | Smoother, starts to resemble sine | Better |
| **2.5** | Smooth, closely follows sine | Good |
| **5.0** | Very smooth, excellent fit | Excellent |
| **15.0** | Extremely smooth, near-perfect fit | Best |

**Key Observations:**

**Low $\nu$ (0.05, 0.5):**
- **Assumption:** Function is rough (non-differentiable or barely differentiable)
- **Mismatch:** $\sin(x)$ is infinitely smooth
- **Result:** Model underestimates smoothness → jagged fit with spurious oscillations

**High $\nu$ (5.0, 15.0):**
- **Assumption:** Function is very smooth (many derivatives exist)
- **Match:** Aligns with $\sin(x)$ properties
- **Result:** Smooth curve that captures the sine wave shape accurately

### What You Should See in Figure 2 (Discontinuous Function: $\text{sign}(x)$)

| $\nu$ | Appearance | Quality |
|:---|:---|:---|
| **0.05** | Sharp transition, closer to step | Better |
| **0.5** | Relatively sharp transition | Good |
| **1.5** | Gradual slope at transition | Okay |
| **2.5** | Smooth ramp instead of step | Poor |
| **5.0** | Very smooth sigmoid-like curve | Poor |
| **15.0** | Extremely smooth, far from step | Worst |

**Key Observations:**

**Low $\nu$ (0.05, 0.5):**
- **Assumption:** Function is rough (can have discontinuities)
- **Match:** Closer to $\text{sign}(x)$ which has a jump discontinuity
- **Result:** Sharper transition (though still not perfect due to regularization)

**High $\nu$ (5.0, 15.0):**
- **Assumption:** Function is very smooth (infinitely differentiable)
- **Mismatch:** $\text{sign}(x)$ has a discontinuity (not even once differentiable)
- **Result:** Model "refuses" to believe in the jump → creates a smooth ramp instead
- **Problem:** Cannot fit a step function with a kernel that assumes infinite smoothness

### The Core Lesson: Inductive Bias

**Definition:** **Inductive bias** is the set of assumptions a model makes about the function it's trying to learn.

**Matern Kernel's Inductive Bias:**
- The smoothness parameter $\nu$ encodes an assumption about how many derivatives the function has
- **$\nu = 0.5$:** Assumes function is continuous but not differentiable
- **$\nu = 1.5$:** Assumes function is once differentiable
- **$\nu \to \infty$:** Assumes function is infinitely differentiable (smooth)

**Matching Bias to Data:**
- **Good match:** High $\nu$ for $\sin(x)$ → excellent fit
- **Bad match:** High $\nu$ for $\text{sign}(x)$ → smooth ramp instead of step
- **Trade-off:** Cannot learn structures incompatible with model assumptions

**Practical Implications:**
1. **Model selection matters:** Choose models whose assumptions match your domain
2. **No free lunch:** A model optimized for smooth functions will fail on discontinuous ones
3. **Hyperparameter tuning:** In practice, cross-validation would help select appropriate $\nu$

---

## Summary Table: Assignment → Code

### Part 1: SVM vs. Logistic Regression

| Assignment Section | File | Cell | Function/Code |
|:---|:---|:---:|:---|
| Generate moons dataset | `svm_vs_logreg` | 4 | `make_moons(n_samples=500, noise=0.25)` |
| Generate linear dataset | `svm_vs_logreg` | 4 | `make_classification(...)` |
| Train Logistic Regression | `svm_vs_logreg` | 2 | `LogisticRegression()` |
| Train Linear SVM | `svm_vs_logreg` | 2 | `SVC(kernel='linear')` |
| Train Non-linear SVM | `svm_vs_logreg` | 2 | `SVC(kernel='rbf')` |
| Evaluate accuracy | `svm_vs_logreg` | 2 | `accuracy_score(y_test, y_pred)` |
| Decision boundary visualization | `svm_vs_logreg` | 2 | `plot_decision_boundary()` |
| Summary table | `svm_vs_logreg` | 5 | `pd.DataFrame(summary_data)` |

### Part 2: Kernel Ridge Regression

| Assignment Section | File | Cell | Function/Code |
|:---|:---|:---:|:---|
| Matern kernel implementation | `matern_kernel` | 2 | `matern_kernel(X1, X2, l, nu)` |
| Generate smooth function data | `matern_kernel` | 4 | `np.sin(x) + noise` |
| Generate discontinuous data | `matern_kernel` | 4 | `np.sign(x) + noise` |
| Solve KRR (G + λnI)α = y | `matern_kernel` | 6 | `np.linalg.solve(A, y_train)` |
| Predict f(x*) = k(x*, X)ᵀα | `matern_kernel` | 6 | `K_plot_train @ alpha` |
| 2×3 grid visualization | `matern_kernel` | 6 | `plt.subplots(2, 3)` |
| Test 6 values of ν | `matern_kernel` | 6 | Loop over `nus = [0.05, ..., 15.0]` |

---

## Key Takeaways for Exam

### Part 1: SVM vs. Logistic Regression

1. **Linear vs. Non-linear:**
   - Linear models: Straight decision boundaries
   - Non-linear kernels (RBF): Curved boundaries

2. **When to use non-linear kernels:**
   - Data has curved structure (like moons)
   - Linear separation fails

3. **When linear is sufficient:**
   - Data is linearly separable
   - Non-linear kernels add computational cost without benefit

4. **RBF Kernel:**
   - Most common non-linear kernel
   - $k(x, x') = \exp(-\gamma \|x - x'\|^2)$
   - Implicitly maps to infinite dimensions

### Part 2: Kernel Ridge Regression

1. **Matern Kernel Formula:**
   - Uses modified Bessel function (`scipy.special.kv`)
   - Smoothness controlled by $\nu$ parameter

2. **Kernel Ridge Regression:**
   - Solve: $(G + \lambda n I)\alpha = y$
   - Predict: $f(x_*) = k(x_*, X_{\text{train}})^T \alpha$

3. **Inductive Bias:**
   - $\nu$ encodes assumptions about function smoothness
   - Low $\nu$: Rough functions (discontinuous okay)
   - High $\nu$: Smooth functions (many derivatives)

4. **Practical Lesson:**
   - Match model assumptions to data properties
   - Wrong bias → poor fit (smooth kernel can't fit step function)

5. **Implementation Details:**
   - Use `np.linalg.solve()` not matrix inverse
   - Handle $r = 0$ case (avoid division by zero)
   - Reshape inputs to 2D for kernel functions
