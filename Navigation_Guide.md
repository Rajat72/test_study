# FOML Study Guide Navigation - Quick Finder

**Purpose:** Find the right file instantly for any exam topic, code snippet, or concept.

---

## 🎯 Quick Start by Task

### "I need to understand an assignment problem..."

| Assignment | Go To | What You'll Find |
|------------|-------|------------------|
| Week 2: Linear Regression | `Week_02_Linear_Regression.md` | Toeplitz covariance, feature correlation, noise variance effects |
| Week 4: Gradient Descent | `Week_04_Gradient_Descent.md` | Learning rate experiments, convergence analysis |
| Week 5: SGD Optimizers | `Week_05_SGD.md` | SGD vs SAG vs SAGA comparison, convergence speed |
| Week 8: Model Selection | `Week_08_Model_Selection.md` | K-fold CV, GridSearchCV, hyperparameter tuning |
| Week 9: Kernel Methods | `Week_09_Kernel_Methods.md` | SVM vs Logistic Regression, Matern kernel regression |
| Week 10: Deep Learning | `Week_10_Deep_Learning.md` | Network depth, overfitting, bias-variance tradeoff |
| Week 11: Double Descent | `Week_11_Double_Descent.md` | Interpolation threshold, implicit regularization |

### "I need a code snippet for..."

| Need | Go To | Specific Section |
|------|-------|-----------------|
| Import statements | `Master_Code_Cheat_Sheet.md` → Section 1 | All common imports |
| Gradient descent loop | `Master_Code_Cheat_Sheet.md` → Section 3 | Manual GD implementation |
| Train-test split | `Master_Code_Cheat_Sheet.md` → Section 7 | Stratified vs regular split |
| StandardScaler | `Master_Code_Cheat_Sheet.md` → Section 8 | Neural network preprocessing |
| Ridge/Lasso | `Master_Code_Cheat_Sheet.md` → Section 4 | Regularization comparison |
| SVM kernels | `Master_Code_Cheat_Sheet.md` → Section 6 | Linear, RBF, custom kernels |
| K-fold CV | `Master_Code_Cheat_Sheet.md` → Section 7 | Cross-validation loop |
| GridSearchCV | `Master_Code_Cheat_Sheet.md` → Section 7 | Automated hyperparameter search |
| MLPClassifier | `Master_Code_Cheat_Sheet.md` → Section 8 | Network depth implementation |
| Random features | `Master_Code_Cheat_Sheet.md` → Section 9 | Double descent experiment |

### "I need to make a plot showing..."

| Plot Type | Go To | Specific Section |
|-----------|-------|-----------------|
| Basic line plot | `Plotting_Techniques_Guide.md` → Section 1 | Simple and multiple lines |
| Log scale convergence | `Plotting_Techniques_Guide.md` → Section 2 | GD convergence |
| Side-by-side comparison | `Plotting_Techniques_Guide.md` → Section 3 | Subplots |
| Decision boundary | `Plotting_Techniques_Guide.md` → Section 5 | Contour plots |
| Train vs test curves | `Plotting_Techniques_Guide.md` → Section 15 | Week-specific examples |
| Loss surface with path | `Plotting_Techniques_Guide.md` → Section 8 | Optimization trajectory |
| Error bars (CV) | `Plotting_Techniques_Guide.md` → Section 15 | Cross-validation results |
| Overlaid model boundaries | `Plotting_Techniques_Guide.md` → Section 6 | Multiple models |

### "I'm confused about an API..."

| Topic | Go To | What You'll Learn |
|-------|-------|-------------------|
| Scikit-Learn basics | `Scikit_Tutorial.md` | Complete walkthrough |
| Model.fit() vs transform() | `Scikit_Tutorial.md` → Preprocessing | Fit on train only! |
| predict() vs predict_proba() | `Scikit_Tutorial.md` → Models | Class vs probability |
| Cross-validation APIs | `Scikit_Tutorial.md` → Model Selection | KFold, StratifiedKFold |
| Common mistakes | `Master_Code_Cheat_Sheet.md` → Section 11 | Wrong vs correct |

---

## 📚 File Purposes at a Glance

### Week-Specific Guides (Assignment → Code Mapping)

**When to use:** You're working on a specific assignment or preparing for questions about that week.

| File | Week | Core Topics | Key Exam Focus |
|------|------|-------------|----------------|
| `Week_02_Linear_Regression.md` | 2 | Correlated features, sample size effects | How ρ and σ² affect MSE |
| `Week_04_Gradient_Descent.md` | 4 | Learning rates, convergence | Why log scale shows convergence |
| `Week_05_SGD.md` | 5 | Optimizer comparison | SGD vs SAG vs SAGA speed |
| `Week_08_Model_Selection.md` | 8 | Cross-validation, GridSearch | How to select k and hyperparameters |
| `Week_09_Kernel_Methods.md` | 9 | SVM kernels, Matern regression | When to use RBF vs linear |
| `Week_10_Deep_Learning.md` | 10 | Network depth, overfitting | Why deeper networks overfit |
| `Week_11_Double_Descent.md` | 11 | Overparameterization | Why m > n can improve generalization |

### Reference Guides (Quick Lookup)

**When to use:** You need a specific code pattern or plotting technique fast.

| File | Purpose | Best For |
|------|---------|----------|
| `Master_Code_Cheat_Sheet.md` | All code snippets | Writing code during exam |
| `Plotting_Techniques_Guide.md` | All plotting patterns | Creating visualizations |
| `Scikit_Tutorial.md` | Scikit-Learn API reference | Understanding library usage |
| `Exam_Variations_and_API_Tweaks.md` | Edge cases and alternatives | Handling unexpected questions |

---

## 🔍 Find by Concept

### Linear Models

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| OLS regression | `Week_02_Linear_Regression.md` | Implementation | `Master_Code_Cheat_Sheet.md` §4 |
| Ridge regression | `Week_02_Linear_Regression.md` | Regularization | `Master_Code_Cheat_Sheet.md` §4 |
| Multicollinearity | `Week_02_Linear_Regression.md` | Q1 Answer | `Exam_Variations_and_API_Tweaks.md` |
| Feature correlation | `Week_02_Linear_Regression.md` | Toeplitz covariance | - |
| Sample size effect | `Week_02_Linear_Regression.md` | Q2 Answer | - |

### Optimization

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| Gradient descent | `Week_04_Gradient_Descent.md` | Manual implementation | `Master_Code_Cheat_Sheet.md` §3 |
| Learning rate | `Week_04_Gradient_Descent.md` | η experiments | - |
| SGD vs SAG vs SAGA | `Week_05_SGD.md` | Complete comparison | `Master_Code_Cheat_Sheet.md` §5 |
| Convergence plots | `Week_04_Gradient_Descent.md` | Visualization | `Plotting_Techniques_Guide.md` §2 |
| Loss surface | `Week_05_SGD.md` | Optimization paths | `Plotting_Techniques_Guide.md` §8 |

### Model Selection

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| Train-test split | `Week_08_Model_Selection.md` | Data splitting | `Master_Code_Cheat_Sheet.md` §7 |
| K-fold CV | `Week_08_Model_Selection.md` | Cross-validation | `Master_Code_Cheat_Sheet.md` §7 |
| GridSearchCV | `Week_08_Model_Selection.md` | Hyperparameter tuning | `Master_Code_Cheat_Sheet.md` §7 |
| Stratified sampling | `Week_08_Model_Selection.md` | Classification splits | `Scikit_Tutorial.md` |

### Kernel Methods

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| SVM | `Week_09_Kernel_Methods.md` | Part 1 | `Master_Code_Cheat_Sheet.md` §6 |
| Linear kernel | `Week_09_Kernel_Methods.md` | Kernel selection | - |
| RBF kernel | `Week_09_Kernel_Methods.md` | Non-linear boundaries | - |
| Decision boundaries | `Week_09_Kernel_Methods.md` | Visualization | `Plotting_Techniques_Guide.md` §5 |
| Matern kernel | `Week_09_Kernel_Methods.md` | Part 2 | - |
| Custom kernels | `Week_09_Kernel_Methods.md` | Implementation | `Master_Code_Cheat_Sheet.md` §6 |

### Neural Networks

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| MLPClassifier | `Week_10_Deep_Learning.md` | Implementation | `Master_Code_Cheat_Sheet.md` §8 |
| Network depth | `Week_10_Deep_Learning.md` | Depth experiments | - |
| Overfitting | `Week_10_Deep_Learning.md` | Q3 Answer | - |
| StandardScaler | `Week_10_Deep_Learning.md` | Preprocessing | `Master_Code_Cheat_Sheet.md` §8 |
| Bias-variance tradeoff | `Week_10_Deep_Learning.md` | Q3-Q4 Answers | - |

### Advanced Topics

| Concept | Primary File | Section | Also See |
|---------|-------------|---------|----------|
| Double descent | `Week_11_Double_Descent.md` | Complete explanation | `Master_Code_Cheat_Sheet.md` §9 |
| Random features | `Week_11_Double_Descent.md` | Implementation | - |
| Interpolation threshold | `Week_11_Double_Descent.md` | Q1 Answer | - |
| Implicit regularization | `Week_11_Double_Descent.md` | Q2 Answer | - |
| Overparameterization | `Week_11_Double_Descent.md` | Theory | - |

---

## 🎨 Find by Plotting Technique

### Basic Plots

| Need to Plot | Go To File | Section | Quick Code |
|--------------|------------|---------|------------|
| Single line | `Plotting_Techniques_Guide.md` | §1 | `plt.plot(x, y)` |
| Multiple lines | `Plotting_Techniques_Guide.md` | §1 | Different markers |
| Train vs test | `Plotting_Techniques_Guide.md` | §15 Week 10 | `'o-'` vs `'s-'` |
| Log scale | `Plotting_Techniques_Guide.md` | §2 | `plt.yscale('log')` |
| Scatter plot | `Plotting_Techniques_Guide.md` | §4 | `plt.scatter(X[:, 0], X[:, 1], c=y)` |

### Advanced Plots

| Need to Plot | Go To File | Section | Quick Code |
|--------------|------------|---------|------------|
| Subplots (1x3) | `Plotting_Techniques_Guide.md` | §3 | `plt.subplots(1, 3, figsize=(18, 5))` |
| Subplots (2x3) | `Plotting_Techniques_Guide.md` | §3 | `sharex=True, sharey=True` |
| Decision boundary | `Plotting_Techniques_Guide.md` | §5 | `meshgrid` → `contourf` |
| Contour lines | `Plotting_Techniques_Guide.md` | §5 | `plt.contour(..., levels=[0.5])` |
| Labeled contours | `Plotting_Techniques_Guide.md` | §5 | `ax.clabel(contour, inline=True)` |

### Special Techniques

| Need to Plot | Go To File | Section | Quick Code |
|--------------|------------|---------|------------|
| Optimization path | `Plotting_Techniques_Guide.md` | §8 | Contour + trajectory |
| Error bars | `Plotting_Techniques_Guide.md` | §15 Week 8 | `plt.errorbar(..., yerr=stds)` |
| Vertical line | `Plotting_Techniques_Guide.md` | §7 | `plt.axvline(value)` |
| Custom ticks | `Plotting_Techniques_Guide.md` | §7 | `plt.xticks(values)` |
| Loss surface | `Plotting_Techniques_Guide.md` | §8 | `contourf` + `plot` path |

### Week-Specific Examples

| Week | Plot Type | Go To File | Section |
|------|-----------|------------|---------|
| Week 2 | Sample size vs MSE | `Plotting_Techniques_Guide.md` | §15 Week 2 |
| Week 4 | Learning rate comparison | `Plotting_Techniques_Guide.md` | §15 Week 4 |
| Week 5 | Optimizer comparison (3 subplots) | `Plotting_Techniques_Guide.md` | §15 Week 5 |
| Week 8 | CV results with error bars | `Plotting_Techniques_Guide.md` | §15 Week 8 |
| Week 9 | Decision boundary comparison | `Plotting_Techniques_Guide.md` | §15 Week 9 |
| Week 9 | Matern kernel grid (2x3) | `Plotting_Techniques_Guide.md` | §15 Week 9 |
| Week 10 | Depth vs accuracy | `Plotting_Techniques_Guide.md` | §15 Week 10 |
| Week 11 | Double descent curve | `Plotting_Techniques_Guide.md` | §15 Week 11 |

---

## 💻 Find by Code Pattern

### Data Generation

| Pattern | Go To File | Section | Use Case |
|---------|------------|---------|----------|
| Correlated features | `Master_Code_Cheat_Sheet.md` | §2 | `toeplitz(rho ** np.arange(d))` |
| Unit sphere sampling | `Master_Code_Cheat_Sheet.md` | §2 | Random features, Week 11 |
| make_moons | `Master_Code_Cheat_Sheet.md` | §2 | Non-linear classification |
| Train-test split | `Master_Code_Cheat_Sheet.md` | §7 | `train_test_split(..., stratify=y)` |

### Model Training

| Pattern | Go To File | Section | Use Case |
|---------|------------|---------|----------|
| Manual gradient descent | `Master_Code_Cheat_Sheet.md` | §3 | Week 4 implementation |
| Ridge regression | `Master_Code_Cheat_Sheet.md` | §4 | Regularization |
| Lasso regression | `Master_Code_Cheat_Sheet.md` | §4 | Feature selection |
| SGD optimizer | `Master_Code_Cheat_Sheet.md` | §5 | `partial_fit` for epochs |
| SVM with RBF | `Master_Code_Cheat_Sheet.md` | §6 | Non-linear boundaries |
| MLPClassifier | `Master_Code_Cheat_Sheet.md` | §8 | Neural networks |

### Evaluation

| Pattern | Go To File | Section | Use Case |
|---------|------------|---------|----------|
| K-fold CV | `Master_Code_Cheat_Sheet.md` | §7 | Manual loop |
| GridSearchCV | `Master_Code_Cheat_Sheet.md` | §7 | Automated search |
| Accuracy score | `Master_Code_Cheat_Sheet.md` | Throughout | Classification metric |
| MSE | `Master_Code_Cheat_Sheet.md` | Throughout | Regression metric |

### Common Pitfalls

| Pitfall | Go To File | Section | Solution |
|---------|------------|---------|----------|
| Scaling data leakage | `Master_Code_Cheat_Sheet.md` | §11 | Fit on train only |
| Forget to scale for MLP | `Master_Code_Cheat_Sheet.md` | §11 | Always StandardScaler |
| Reuse random features | `Master_Code_Cheat_Sheet.md` | §11 | Same V for train/test |
| Missing plt.show() | `Plotting_Techniques_Guide.md` | §17 | Always close with show() |

---

## 📖 Suggested Reading Order

### First Time Studying

1. **Start:** `Scikit_Tutorial.md` (understand the library)
2. **Then:** Week files in order (2 → 4 → 5 → 8 → 9 → 10 → 11)
3. **Reference:** `Master_Code_Cheat_Sheet.md` (bookmark for quick lookup)
4. **Plotting:** `Plotting_Techniques_Guide.md` (when you need visualizations)

### Exam Preparation

1. **Review:** All week files (focus on "Answering Assignment Questions" sections)
2. **Memorize:** `Master_Code_Cheat_Sheet.md` sections 1-9
3. **Practice:** `Plotting_Techniques_Guide.md` common patterns
4. **Edge cases:** `Exam_Variations_and_API_Tweaks.md`

### Quick Lookup During Exam

1. **Code snippet needed?** → `Master_Code_Cheat_Sheet.md` (Ctrl+F for topic)
2. **Plot needed?** → `Plotting_Techniques_Guide.md` §15 (week-specific examples)
3. **Concept unclear?** → Relevant week file (read "Exam interpretation" sections)

---

## 🚀 Common Exam Scenarios

### Scenario 1: "Implement gradient descent for different learning rates"

**Path:**
1. `Week_04_Gradient_Descent.md` → Read assignment and approach
2. `Master_Code_Cheat_Sheet.md` §3 → Copy gradient descent loop
3. `Plotting_Techniques_Guide.md` §15 Week 4 → Plot template

### Scenario 2: "Compare SGD, SAG, SAGA convergence"

**Path:**
1. `Week_05_SGD.md` → Understand optimizer differences
2. `Master_Code_Cheat_Sheet.md` §5 → Copy epoch tracking code
3. `Plotting_Techniques_Guide.md` §15 Week 5 → 3-subplot template

### Scenario 3: "Use GridSearchCV to find optimal SVM parameters"

**Path:**
1. `Week_08_Model_Selection.md` → Understand CV methodology
2. `Master_Code_Cheat_Sheet.md` §7 → Copy GridSearchCV template
3. `Plotting_Techniques_Guide.md` §15 Week 8 → Error bar plot

### Scenario 4: "Visualize SVM vs Logistic Regression decision boundaries"

**Path:**
1. `Week_09_Kernel_Methods.md` → Understand model differences
2. `Master_Code_Cheat_Sheet.md` §6 → Copy SVM code
3. `Plotting_Techniques_Guide.md` §5 → Contour overlay template

### Scenario 5: "Study effect of network depth on overfitting"

**Path:**
1. `Week_10_Deep_Learning.md` → Understand depth effect
2. `Master_Code_Cheat_Sheet.md` §8 → Copy MLP loop code
3. `Plotting_Techniques_Guide.md` §15 Week 10 → Train vs test plot

### Scenario 6: "Implement random features and observe double descent"

**Path:**
1. `Week_11_Double_Descent.md` → Understand phenomenon
2. `Master_Code_Cheat_Sheet.md` §9 → Copy random features code
3. `Plotting_Techniques_Guide.md` §15 Week 11 → Double descent plot

---

## 🔧 Troubleshooting Guide

### "My code doesn't work..."

| Problem | Check File | Section | Common Fix |
|---------|-----------|---------|------------|
| Import error | `Master_Code_Cheat_Sheet.md` | §1 | Check import statement |
| Scaler error | `Master_Code_Cheat_Sheet.md` | §11 | Fit on train only |
| Shape mismatch | `Master_Code_Cheat_Sheet.md` | §11 | Check dimensions |
| No convergence | `Week_04_Gradient_Descent.md` | Learning rate | Try smaller η |
| MLP not training | `Week_10_Deep_Learning.md` | Preprocessing | Did you scale? |

### "I don't understand the theory..."

| Concept | Read File | Section | Key Insight |
|---------|-----------|---------|-------------|
| Why Ridge helps | `Week_02_Linear_Regression.md` | Q1 Answer | Reduces variance |
| Why log scale | `Week_04_Gradient_Descent.md` | Plotting | Shows exponential decay |
| Why SAG faster | `Week_05_SGD.md` | Q1 Answer | Stores gradients |
| Why k-fold | `Week_08_Model_Selection.md` | Q1 Answer | Better estimate |
| Why RBF > linear | `Week_09_Kernel_Methods.md` | Q2 Answer | Non-linear boundaries |
| Why deep overfits | `Week_10_Deep_Learning.md` | Q3 Answer | Too many parameters |
| Why double descent | `Week_11_Double_Descent.md` | Q1 Answer | Implicit regularization |

### "My plot looks wrong..."

| Problem | Check File | Section | Common Fix |
|---------|-----------|---------|------------|
| No convergence shown | `Plotting_Techniques_Guide.md` | §2 | Use log scale |
| Can't see boundary | `Plotting_Techniques_Guide.md` | §5 | Increase meshgrid density |
| Overlapping labels | `Plotting_Techniques_Guide.md` | §10 | Use `tight_layout()` |
| Can't distinguish lines | `Plotting_Techniques_Guide.md` | §1 | Different markers |
| Missing data points | `Plotting_Techniques_Guide.md` | §4 | Set `zorder=3` |

---

## 📋 Checklists

### Before Exam

- [ ] Read all 7 week files
- [ ] Memorize imports from `Master_Code_Cheat_Sheet.md` §1
- [ ] Practice 3 code patterns from each section of cheat sheet
- [ ] Review all plotting templates in `Plotting_Techniques_Guide.md` §15
- [ ] Understand "why" answers in each week file

### During Exam

- [ ] Read question carefully, identify which week/topic
- [ ] Check navigation guide for relevant files
- [ ] Copy code template from `Master_Code_Cheat_Sheet.md`
- [ ] Modify with specific parameters from question
- [ ] Add plot using template from `Plotting_Techniques_Guide.md`
- [ ] Check common mistakes in §11 of cheat sheet

### After Implementation

- [ ] Labels on all axes?
- [ ] Legend included?
- [ ] Grid enabled?
- [ ] Used log scale if convergence plot?
- [ ] Used tight_layout() if subplots?
- [ ] Checked shape of arrays?
- [ ] Scaled data for MLP?

---

## 🎓 Quick Concept Lookup

### When to Use What

| Question Contains | Use Model | See File |
|-------------------|-----------|----------|
| "correlated features" | Ridge | `Week_02_Linear_Regression.md` |
| "feature selection" | Lasso | `Master_Code_Cheat_Sheet.md` §4 |
| "learning rate" | Manual GD | `Week_04_Gradient_Descent.md` |
| "compare optimizers" | SGD/SAG/SAGA | `Week_05_SGD.md` |
| "cross-validation" | K-fold CV | `Week_08_Model_Selection.md` |
| "non-linear boundary" | SVM RBF | `Week_09_Kernel_Methods.md` |
| "network depth" | MLPClassifier | `Week_10_Deep_Learning.md` |
| "interpolation threshold" | Random features | `Week_11_Double_Descent.md` |

### Key Formulas

| Formula | Where to Find | Context |
|---------|---------------|---------|
| MSE gradient | `Week_04_Gradient_Descent.md` | Manual GD |
| Toeplitz covariance | `Week_02_Linear_Regression.md` | Correlated features |
| Excess MSE | `Week_02_Linear_Regression.md` | Beyond Bayes error |
| ReLU activation | `Week_11_Double_Descent.md` | Random features |
| Matern kernel | `Week_09_Kernel_Methods.md` | Custom kernel |

---

## 💡 Pro Tips

### Time-Saving Shortcuts

1. **Ctrl+F in cheat sheet** → Fastest way to find code snippet
2. **§15 of plotting guide** → Copy week-specific plot directly
3. **"Exam interpretation" in week files** → Quick concept review
4. **Summary tables in week files** → Assignment-to-code mapping

### Most Important Sections

**Must memorize:**
- `Master_Code_Cheat_Sheet.md` §1 (imports)
- `Master_Code_Cheat_Sheet.md` §7 (train-test split)
- `Master_Code_Cheat_Sheet.md` §11 (common mistakes)
- `Plotting_Techniques_Guide.md` §20 (final tips)

**Most used in exams:**
- `Master_Code_Cheat_Sheet.md` §3 (gradient descent)
- `Master_Code_Cheat_Sheet.md` §6 (SVM)
- `Master_Code_Cheat_Sheet.md` §8 (MLP)
- `Plotting_Techniques_Guide.md` §2 (log scale)
- `Plotting_Techniques_Guide.md` §5 (contours)

### When You're Stuck

1. **Can't write code?** → `Master_Code_Cheat_Sheet.md` + Ctrl+F
2. **Don't understand theory?** → Week file → "Answering Assignment Questions"
3. **Plot looks wrong?** → `Plotting_Techniques_Guide.md` §17 (common mistakes)
4. **Out of time?** → Focus on week files' "Key Takeaways" sections

---

## 📊 File Comparison Matrix

| Feature | Week Files | Cheat Sheet | Plotting Guide | Scikit Tutorial |
|---------|-----------|-------------|----------------|-----------------|
| Theory explanations | ✓✓✓ | ✗ | ✗ | ✓ |
| Code snippets | ✓✓ | ✓✓✓ | ✓✓ | ✓✓ |
| Plotting examples | ✓ | ✓ | ✓✓✓ | ✗ |
| API reference | ✓ | ✓✓ | ✓ | ✓✓✓ |
| Assignment mapping | ✓✓✓ | ✗ | ✗ | ✗ |
| Quick lookup | ✓ | ✓✓✓ | ✓✓✓ | ✓ |
| Exam interpretation | ✓✓✓ | ✓✓ | ✓✓ | ✓ |

**Legend:** ✓✓✓ = Primary purpose, ✓✓ = Strong coverage, ✓ = Basic coverage, ✗ = Not covered

---

## 🏁 Final Recommendations

### For Maximum Efficiency

**Before exam:**
- Print/bookmark `Master_Code_Cheat_Sheet.md` and `Plotting_Techniques_Guide.md`
- Keep this `Navigation_Guide.md` open for quick file lookups

**During exam:**
1. Read question → Identify week/topic → Open relevant week file
2. Understand approach → Go to cheat sheet for code
3. Need plot → Go to plotting guide §15 for that week
4. Stuck → Check "Common Mistakes" sections

**Most efficient workflow:**
```
Question → Navigation Guide → Week File (theory) 
         → Cheat Sheet (code) → Plotting Guide (viz)
```

### Files by Frequency of Use

**Every exam question:**
- `Master_Code_Cheat_Sheet.md` (code snippets)
- `Plotting_Techniques_Guide.md` (visualization)

**Topic-specific:**
- Week files (when question mentions that week's topic)

**Background reference:**
- `Scikit_Tutorial.md` (API clarification)
- `Exam_Variations_and_API_Tweaks.md` (edge cases)

---

**Remember:** This navigation guide is your starting point. Every arrow points you to exactly what you need. Don't waste time searching—use the tables above to jump directly to the right section of the right file!
