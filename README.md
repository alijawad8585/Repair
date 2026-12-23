<div align="center">

# Polynomial Logistic Regression

### From Straight Lines to Curved Decisions ? a visual, beginner-to-advanced ML project

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

</div>

---

## 1. Overview

What do you do when a straight line cannot separate your classes? This project starts with **logistic regression** ? the classic linear classifier ? and gives it the power to draw curves by adding **polynomial features**.

The notebook is a complete, visual walkthrough: it generates two noisy concentric rings, fits a linear baseline, engineers polynomial features, builds a leak-free scikit-learn `Pipeline`, selects degree and regularization with cross-validation, evaluates once on a held-out test set, interprets the fitted model, and finally rebuilds polynomial logistic regression from scratch with NumPy gradient descent.

**By the end you will be able to:**

- explain why a linear model underfits a nonlinear pattern;
- engineer polynomial features and understand what they add;
- wrap preprocessing and a classifier in a leak-free `Pipeline`;
- use cross-validation to diagnose underfitting and overfitting;
- tune polynomial degree and L2 regularization (`C`) with `GridSearchCV`;
- evaluate with accuracy, precision/recall/F1, ROC AUC, log loss, Brier score, confusion matrix, and calibration;
- interpret coefficients, odds ratios, and permutation importance;
- implement polynomial logistic regression from scratch with NumPy.

---

## 2. Project at a glance

| Item | Detail |
| --- | --- |
| Dataset | Synthetic two concentric rings (`make_circles`), 600 samples, 2 features (`signal_1`, `signal_2`) |
| Label noise | ~5% of labels deliberately flipped (`random_state=42`) |
| Split | Stratified 75% / 25% ? 450 train / 150 test |
| Models | Linear logistic baseline vs polynomial logistic pipelines |
| Tuning | 5-fold `StratifiedKFold` + `GridSearchCV` over degree and `C`, refit by log loss |
| Selected model | `PolynomialFeatures(degree=2)` ? `StandardScaler` ? `LogisticRegression(C=1.0)` |
| From-scratch model | NumPy gradient descent on the same polynomial features + L2 penalty |
| Notebook | [`Polynomial_Logistic_Regression_Project.ipynb`](Polynomial_Logistic_Regression_Project.ipynb) ? 46 cells |

### Final scoreboard (reported in the notebook)

| Model | Train accuracy | Test accuracy | Test log loss | Test ROC AUC | Test Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline ? degree 1 (linear) | 0.6111 | 0.5733 | 0.6966 | 0.4637 | 0.2517 |
| **Polynomial ? degree 2, C = 1** (selected by CV) | 0.8778 | **0.9200** | **0.2139** | **0.9870** | **0.0593** |
| Complex ? degree 10, C = 100 (overfit) | 0.8911 | 0.8867 | 0.2566 | 0.9756 | 0.0716 |

---

## 3. Learning roadmap

| Step | Difficulty | Topic | What you see |
|:--:|:--:|---|---|
| 0 | Beginner | Setup and visual toolkit | Library versions and plotting helpers |
| 1 | Beginner | Meet the data | Scatter plot of concentric rings with flipped labels highlighted |
| 2 | Beginner | Linear baseline | Straight decision boundary and metrics table showing underfitting |
| 3 | Beginner ? Intermediate | Polynomial features | Expanded feature table and $r^2$ distribution |
| 4 | Intermediate | First polynomial pipeline | Curved ring-shaped boundary and model comparison |
| 5 | Intermediate | Degree sweep with CV | Train vs CV accuracy/log-loss curves and boundary panels |
| 6 | Intermediate ? Advanced | GridSearchCV tuning | CV accuracy and log-loss heatmaps; best degree/C selected |
| 7 | Intermediate | Final test evaluation | Metrics dashboard, confusion matrix, ROC, calibration |
| 8 | Advanced | Model interpretation | Coefficients, odds ratios, permutation importance |
| 9 | Advanced | From-scratch NumPy model | Loss curve, gradient-descent boundary, comparison with sklearn |
| 10 | All levels | Wrap-up and practice | Final scoreboard, inference example, challenges |

---

## 4. Components and how each one works

### 4.1 Data generation — `build_dataset()`

**What it does**

- Uses `sklearn.datasets.make_circles(...)` to create two concentric rings.
- Uses NumPy's random generator with seed `42` to flip about 5% of labels.
- Returns:
  - `X`: the two input features
  - `y`: the class labels (`0` or `1`)
  - `flipped`: a boolean mask showing which labels were flipped

**How it works**

`make_circles` creates points on an inner ring and an outer ring. Then labels of a small random subset are changed from `0 → 1` or `1 → 0`.

> In a real project, we would not know which labels are wrong. We know here only because the data is synthetic. The notebook uses `flipped` only to highlight noisy points in plots and to analyze errors.

---

### 4.2 Train/test split — `train_test_split(...)`

**What it does**

Splits the 600 samples into:

- **Training set:** 450 samples, used to fit models and run cross-validation
- **Test set:** 150 samples, used only at the end as a final exam

**How it works**

```python
train_test_split(
    indices,
    test_size=0.25,
    stratify=y,
    random_state=42,
)
```

- `test_size=0.25` reserves 25% of data for testing.
- `stratify=y` keeps the class balance similar in train and test:
  - Train: 221 Class 0, 229 Class 1
  - Test: 74 Class 0, 76 Class 1
- `random_state=42` makes the split reproducible.

**Why it matters**

The test set must not influence model choices. All degree and `C` selection happens using cross-validation on the training set only.

---

### 4.3 Polynomial features — `PolynomialFeatures`

**What it does**

Converts the original two features into polynomial features up to a chosen degree.

```python
PolynomialFeatures(degree=d, include_bias=False)
```

For degree 2, the five outputs are:

| Original inputs | Expanded features |
|---|---|
| `signal_1`, `signal_2` | `signal_1`, `signal_2`, `signal_1²`, `signal_1 × signal_2`, `signal_2²` |

**Why `include_bias=False`?**

`LogisticRegression` already learns an intercept (bias) term. Setting `include_bias=False` prevents a duplicate constant column.

**Why this creates curves**

The sum of the squared terms is the squared distance from the center:

$$r^2 = x_1^2 + x_2^2$$

The model can learn a threshold on $r^2$ (plus other terms). A linear threshold in $r^2$ is a **ring** in the original 2-D space.

**Important limitation**

The number of polynomial features grows quickly with degree and number of inputs. High degree can be slow, memory-heavy, and easy to overfit. That is why we tune the degree instead of making it as large as possible.

---

### 4.4 Standardization — `StandardScaler`

**What it does**

Transforms every feature so that it has approximately:

- mean = 0
- standard deviation = 1

**Where it is used**

1. In the **baseline**: raw `signal_1`, `signal_2` are scaled before logistic regression.
2. In the **polynomial pipeline**: polynomial features are created first, then standardized, then passed to logistic regression.

**Why scale after polynomial expansion?**

Terms like $x_1$, $x_1^2$, and $x_1x_2$ can have very different scales. Standardizing makes them comparable, so the L2 regularization penalty is fair across features and the optimizer converges more reliably.

---

### 4.5 Logistic regression — `LogisticRegression`

**What it does**

Predicts the probability of belonging to Class 1:

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$$

where

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

- If predicted probability ≥ 0.5, predict **Class 1**.
- Otherwise, predict **Class 0**.

**Key settings used**

```python
LogisticRegression(C=C, max_iter=5000, random_state=42)
```

- `max_iter=5000` gives the optimizer enough iterations to converge.
- `random_state=42` keeps results reproducible.
- `C` is the **inverse regularization strength**:

| `C` value | L2 penalty | Effect |
|---|---|---|
| Small `C` (e.g. `0.01`) | Strong | Simpler, smoother boundary; prevents overfitting |
| Large `C` (e.g. `1000`) | Weak | More flexible boundary; can overfit |

**Training loss**

The model minimizes binary cross-entropy (log loss) plus an L2 penalty on the coefficients. For the `C = 1` pipeline, the from-scratch step writes the exact objective as:

$$J(\mathbf{w}) = \frac{1}{n}\sum_{i=1}^{n}\left[\log(1 + e^{z_i}) - y_i z_i\right] + \frac{1}{2Cn}\sum_{j=1}^{d} w_j^2$$

---

### 4.6 Pipeline — `Pipeline`

**What it does**

Connects preprocessing and the model into a single object:

```python
Pipeline([
    ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=C, max_iter=5000)),
])
```

The project defines a helper function for this:

```python
make_poly_pipeline(degree, C=1.0)
```

**How it works**

| Step name | Component | Job |
|---|---|---|
| `poly` | `PolynomialFeatures` | Expand inputs into polynomial terms |
| `scaler` | `StandardScaler` | Standardize transformed features |
| `clf` | `LogisticRegression` | Learn classification probabilities |

When `.fit(...)` is called on the pipeline, each step is fitted in order. When `.predict_proba(...)` is called, the input passes through all steps in order.

**Why the pipeline matters**

During cross-validation, each fold gets its own fresh copy of the whole pipeline:

1. Fit the polynomial expansion, scaler, and classifier on that fold's training data.
2. Transform and evaluate on that fold's validation data.

This prevents **data leakage**: information from validation data or test data never influences the scaler or model.

---

### 4.7 Cross-validation — `StratifiedKFold` and `cross_validate`

**What it does**

Tests how well a model generalizes **without touching the test set**.

The project uses:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

**How it works**

The 450 training samples are split into 5 folds. The model is trained 5 times:

| Round | Train on | Validate on |
|---|---|---|
| 1 | Folds 2–5 | Fold 1 |
| 2 | Folds 1, 3–5 | Fold 2 |
| 3 | Folds 1, 2, 4, 5 | Fold 3 |
| 4 | Folds 1–3, 5 | Fold 4 |
| 5 | Folds 1–4 | Fold 5 |

Scores are averaged across the 5 rounds. `Stratified` means each fold keeps roughly the same class proportions.

**Metrics collected**

- Training accuracy
- CV accuracy (mean and standard deviation)
- Training log loss
- CV log loss

**What the sweep showed (fixed `C = 100`)**

| Degree | CV accuracy | CV log loss | Meaning |
|:--:|:--:|:--:|---|
| 1 | 0.567 | 0.697 | Underfitting: straight line cannot separate rings |
| 2 | 0.876 | 0.344 | Best: ring boundary, lowest CV log loss |
| 3 | 0.873 | 0.373 | Similar to degree 2 |
| 5 | 0.860 | 0.594 | Overfitting starts |
| 8 | 0.844 | 0.720 | More noise chasing |
| 12 | 0.831 | 0.790 | Clearly overfitting |

---

### 4.8 Hyperparameter tuning — `GridSearchCV`

**What it does**

Tries every combination of:

- Polynomial degree: `1, 2, 3, 4, 5, 6, 8, 10`
- Regularization `C`: `0.01, 0.1, 1, 10, 100, 1000`

That is **8 × 6 = 48 candidate pipelines**, each evaluated with 5-fold cross-validation.

**Parameter names**

Inside a pipeline, parameters use the format `step_name__parameter_name`:

- `poly__degree` → degree of `PolynomialFeatures`
- `clf__C` → `C` of `LogisticRegression`

**How the winner is selected**

```python
GridSearchCV(
    estimator=make_poly_pipeline(degree=2, C=1.0),
    param_grid=param_grid,
    scoring={"accuracy": "accuracy", "log_loss": "neg_log_loss"},
    refit="log_loss",
    cv=cv,
    return_train_score=True,
)
```

- Accuracy and log loss are both recorded for every candidate.
- `refit="log_loss"` selects the model with the **lowest cross-validation log loss**.
- After finding the winner, `GridSearchCV` refits it on the full training set and stores it as `best_estimator_`.

**Why use log loss instead of accuracy to pick the winner?**

Many candidates tie around the same accuracy (about 87.8%). Accuracy only checks whether the hard prediction is correct, not whether the predicted probability is trustworthy. Log loss punishes confident wrong probabilities and breaks those ties in favor of better-calibrated models.

**Selected model**

- **Degree = 2**
- **C = 1**
- Best CV log loss = **0.3430**
- CV accuracy = **0.8778**

---

### 4.9 Final evaluation on the test set

The selected model is evaluated once on the 150 held-out test samples.

**Metrics explained**

| Metric | What it measures | Better |
|---|---|---|
| Accuracy | Fraction of predictions that are correct | Higher |
| Precision (Class 1) | Of samples predicted as Class 1, how many really are Class 1 | Higher |
| Recall (Class 1) | Of real Class 1 samples, how many were found | Higher |
| F1-score | Harmonic mean of precision and recall | Higher |
| Log loss | Penalty for confident wrong probabilities | Lower |
| ROC AUC | How well the model ranks Class 1 above Class 0 across all thresholds | Higher |
| Brier score | Mean squared error of predicted probabilities | Lower |
| Confusion matrix | Counts of correct and incorrect predictions by class | Read directly |

**Final test results**

| Metric | Value |
|---|---:|
| Accuracy | **0.9200** (138 / 150) |
| Test log loss | **0.2139** |
| ROC AUC | **0.9870** |
| Brier score | **0.0593** |
| Precision (Class 1) | **0.9848** |
| Recall (Class 1) | **0.8553** |
| F1-score (Class 1) | **0.9155** |

**Confusion matrix**

|  | Predicted Class 0 | Predicted Class 1 |
|---|---:|---:|
| **Actual Class 0** | 73 (True negative) | 1 (False positive) |
| **Actual Class 1** | 11 (False negative) | 65 (True positive) |

- 73 of 74 outer-ring test points are correct.
- 65 of 76 inner-ring test points are correct.
- 12 total errors; 5 of them are deliberately flipped labels, so 7 are clean points near the boundary.

**Calibration curve**

Shows whether predicted probabilities match real observed frequencies. In this project:

- Tail probabilities near 0 and 1 are reliable.
- Middle bins have only 25 samples each and are noisy.
- Brier score is low because most test predictions are in the tails.

---

### 4.10 Model interpretation

**Standardized coefficients**

For each polynomial feature, the model learns a coefficient `w`. Because features are standardized, coefficient magnitudes can be compared.

- Positive coefficient → larger feature values push prediction toward Class 1.
- Negative coefficient → larger feature values push prediction toward Class 0.
- Odds ratio = `exp(coefficient)`.

Final coefficients (degree 2, C = 1):

| Feature | Coefficient | Odds ratio | Effect |
|---|---:|---:|---|
| `signal_1` | -0.063 | 0.939 | Slightly decreases Class 1 odds |
| `signal_2` | 0.259 | 1.295 | Slightly increases Class 1 odds |
| `signal_1²` | **-1.860** | **0.156** | Strongly decreases Class 1 odds |
| `signal_1 × signal_2` | 0.097 | 1.102 | Nearly zero |
| `signal_2²` | **-2.230** | **0.107** | Strongly decreases Class 1 odds |
| Intercept | -0.352 | — | Baseline log-odds |

The two squared terms dominate: as squared distance from the center increases, the model lowers the probability of the inner class. This is exactly how it builds the ring boundary.

**Permutation importance**

Each original input feature is shuffled many times, and the increase in test log loss is measured:

| Feature | Increase in log loss |
|---|---:|
| `signal_1` | 0.57 ± 0.07 |
| `signal_2` | 0.65 ± 0.07 |

Both signals matter roughly equally.

> Coefficients and permutation importance describe **what the model uses**, not causal real-world effects. Polynomial terms are correlated, so do not read individual weights as independent causes.

---

### 4.11 From-scratch model with NumPy

The advanced section rebuilds the selected model without scikit-learn's estimator.

**Steps implemented**

1. Expand inputs to degree-2 polynomial features.
2. Standardize using training mean and standard deviation.
3. Add a bias column of ones.
4. Compute predictions with a numerically stable sigmoid.
5. Compute binary cross-entropy plus L2 penalty.
6. Compute the gradient.
7. Run gradient descent for 3,000 iterations with learning rate 0.5.

**Loss**

$$\text{BCE} = \frac{1}{n}\sum_{i=1}^n \left[\log(1+e^{z_i}) - y_i z_i\right]$$

**Gradient used**

$$\nabla J(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{p}}-\mathbf{y}) + \frac{1}{Cn}\begin{bmatrix}0 \\ w_1 \\ \vdots \\ w_d\end{bmatrix}$$

**Result**

| Check | Value |
|---|---:|
| Initial loss | 0.6931 |
| Final from-scratch loss | 0.342160 |
| scikit-learn loss on same objective | 0.342160 |
| Max coefficient difference | 0.000169 |
| Max probability difference on grid | 0.00006 |
| From-scratch test accuracy | 0.9200 |

The from-scratch implementation matches scikit-learn, proving that polynomial logistic regression is still ordinary logistic regression applied to an expanded feature space, optimized with gradient descent.

---

## 5. How all components work together

```text
Raw data: signal_1, signal_2
        │
        ▼
Train/test split (75% / 25%, stratified)
        │
        ├── Training set (450) ──► 5-fold cross-validation & GridSearchCV
        │                              │
        │                              ▼
        │                    Selected pipeline:
        │                    degree = 2, C = 1
        │                              │
        │                              ▼
        │                    Refit on full training set
        │                              │
        └── Test set (150) ───────────►│
                                       ▼
                         Final evaluation (once)
```

Inside one prediction call:

```text
raw inputs
   │
   ▼
PolynomialFeatures(degree=2)  →  5 polynomial features
   │
   ▼
StandardScaler                →  mean 0, std 1
   │
   ▼
LogisticRegression(C=1)       →  predicted probabilities
   │
   ▼
threshold at 0.5              →  Class 0 or Class 1
```

---

## 6. Notebook step-by-step map

| Notebook step | Difficulty | Main component(s) | What you see |
|---|---|---|---|
| Step 0 | Beginner | Imports, plot helpers | Version table |
| Step 1 | Beginner | `make_circles`, label noise | Scatter plot of rings and noisy labels |
| Step 2 | Beginner | `LogisticRegression` baseline | Straight boundary and metrics table |
| Step 3 | Beginner → Intermediate | `PolynomialFeatures` | Expanded feature table and $r^2$ histogram |
| Step 4 | Intermediate | `Pipeline`: poly → scaler → logistic | Ring-shaped boundary and model comparison |
| Step 5 | Intermediate | `StratifiedKFold`, `cross_validate` | Degree sweep curves and six boundary panels |
| Step 6 | Intermediate → Advanced | `GridSearchCV` | CV accuracy and log-loss heatmaps |
| Step 7 | Intermediate | Evaluation metrics, calibration | Four-panel test dashboard |
| Step 8 | Advanced | Coefficients, odds ratios, permutation importance | Coefficient and importance charts |
| Step 9 | Advanced | NumPy gradient descent | Loss curve, from-scratch boundary, difference map |
| Step 10 | All levels | Scoreboard, inference example, review | Final comparison tables and example predictions |

---

## 7. Final model comparison

| Model | Train accuracy | Test accuracy | Test log loss | Test ROC AUC | Test Brier score |
|---|---:|---:|---:|---:|---:|
| Baseline — degree 1 (linear) | 0.6111 | 0.5733 | 0.6966 | 0.4637 | 0.2517 |
| **Polynomial — degree 2, C = 1** (selected by CV) | 0.8778 | **0.9200** | **0.2139** | **0.9870** | **0.0593** |
| Complex — degree 10, C = 100 | **0.8911** | 0.8867 | 0.2566 | 0.9756 | 0.0716 |

**What this table teaches**

- The linear baseline underfits: low training and test accuracy.
- The degree-2 model generalizes best: best test accuracy, log loss, ROC AUC, and Brier score.
- The degree-10 model has higher **training** accuracy but worse test performance and worse probabilities: it is overfitting.

---

## 8. How to run the project

### Requirements

- Python 3.10+ (notebook tested with Python 3.12.3)
- Jupyter Notebook / JupyterLab / VS Code Jupyter
- Libraries:
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `scikit-learn`
  - `ipykernel`

Tested versions: NumPy 1.26.4, pandas 2.2.2, Matplotlib 3.9.1, scikit-learn 1.5.0.

### Run

1. Open `Polynomial_Logistic_Regression_Project.ipynb` in Jupyter.
2. Select a Python 3 kernel.
3. Click **Kernel → Restart & Run All**.
4. Read the markdown explanations and inspect each output/plot in order.

No data download is required; the dataset is generated inside the notebook. Typical runtime is under a couple of minutes.

### Core code pattern

If you only want the central idea, it is this pipeline:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(C=1.0, max_iter=5000, random_state=42)),
])

model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)
```

The notebook contains the full workflow: data exploration, cross-validation, tuning, evaluation, interpretation, and the from-scratch implementation.

---

## 9. How to read the plots

| Visual element | Meaning |
|---|---|
| **Blue points** | Class 0 — outer ring |
| **Red points** | Class 1 — inner ring |
| **Background color** | Model's predicted probability of Class 1 (red = high, blue = low; lighter near 0.5) |
| **Black contour line** | Decision boundary where predicted probability = 0.5 |
| **Amber rings** | Noisy/deliberately flipped labels (in data plots) or misclassified points (in evaluation plots) |
| **Yellow/orange heatmap cells** | Worse log-loss values in tuning maps |
| **Blue/green heatmap cells** | Better accuracy or lower loss, depending on the panel |
| **White-outlined cell** | The candidate selected by `GridSearchCV` |

---

## 10. Important design decisions

- **Why keep the test set separate?** Model selection on the test set would give an overly optimistic score. Cross-validation is for choosing; the test set is for the final report.
- **Why use a `Pipeline`?** It ensures preprocessing is fitted inside each CV fold, so no data leakage occurs.
- **Why tune degree and `C` together?** More polynomial terms need appropriate regularization. A small `C` can rescue a flexible model; a large `C` lets it overfit.
- **Why use log loss for selection?** Accuracy hides overconfidence. Log loss rewards good probabilities, not just correct hard labels.
- **Why not chase 100%?** Some labels are flipped. Memorizing them lowers validation/test performance. The 92% result is near the practical limit for this noisy data.
- **Why did CV choose degree 2 when the true geometry is circular?** A circle is a quadratic shape. Higher degrees add wiggles that fit noise rather than the underlying rings.

---

## 11. Simple Hinglish / Roman Urdu summary

Agar aap jaldi mein samajhna chahte hain ke har component kya kar raha hai:

| Component | Simple kaam |
|---|---|
| **Data (`make_circles`)** | Do rings banata hai: bahar wali ring Class 0, andar wali ring Class 1. Kuch labels jan-boojh kar ulta kar diye jaate hain taake noise realistic lage. |
| **Train/test split** | 75% data practice ke liye (training), 25% final exam ke liye (test). |
| **PolynomialFeatures** | Naye features banata hai: `signal_1²`, `signal_2²`, aur `signal_1 × signal_2`. Isi wajah se model seedhi line ki jagah **ring/curve** bana paata hai. |
| **StandardScaler** | Sab features ko barabar scale par laata hai, taake model na kisi aik feature ko zyada importance de aur training fast ho. |
| **LogisticRegression** | Har point ke liye Class 1 ki probability predict karta hai. Probability 0.5 se zyada ho to Class 1. |
| **`C` parameter** | Chhota `C` = strong regularization = smooth/simple boundary. Bara `C` = weak regularization = model zyada flexible, overfit ka risk. |
| **Pipeline** | `poly → scaler → classifier` sab ko aik saath jodta hai. Is se data leakage nahi hota, khaas kar cross-validation ke andar. |
| **Cross-validation** | Training data ko 5 hisson mein baant kar model ko 5 baar test karta hai. Is se pata chalta hai model naye data par kaisa chalega. |
| **GridSearchCV** | 48 combinations (8 degrees × 6 `C` values) check karta hai aur **degree = 2, C = 1** select karta hai. |
| **Test evaluation** | Final selected model ko 150 unseen test samples par evaluate karta hai: **92% accuracy**, **0.987 ROC AUC**. |
| **Coefficients / Odds ratio** | Batate hain model kis feature par kitna bharosa karta hai. `signal_1²` aur `signal_2²` ke coefficients sab se bare negative hain — yani door jaate hi Class 1 ki probability girti hai. |
| **Permutation importance** | Kisi feature ki values ko shuffle kar ke dekhta hai ke test log loss kitna bigadta hai. Dono signals lagbhag barabar important nikle. |
| **From-scratch model** | Wahi polynomial logistic regression NumPy mein gradient descent se dobara banaya gaya hai. Iska result scikit-learn se match karta hai (coefficient difference sirf 0.000169). |

**One-line summary:** polynomial features model ko curve/ring banane ki power dete hain, pipeline aur cross-validation sahi tareeqe se model choose karte hain, aur test set sirf final result batane ke liye use hota hai.

---

## 12. Mini glossary

| Term | Meaning |
|---|---|
| **Feature** | Input variable used for prediction (`signal_1`, `signal_2`) |
| **Target / label** | Value to predict (`class`: 0 or 1) |
| **Logistic regression** | Linear model that outputs a probability using the sigmoid function |
| **Decision boundary** | Line or curve where predicted probability is 0.5 |
| **Polynomial degree** | Highest power of input features created by the expansion |
| **Underfitting** | Model is too simple; performs poorly on both train and validation data |
| **Overfitting** | Model memorizes noise; great on train data, worse on validation/test data |
| **Regularization** | Penalty that discourages large coefficients; controlled by `C` (smaller `C` = stronger) |
| **Cross-validation** | Repeated train/validate splits on training data to estimate generalization |
| **Data leakage** | Information from validation/test data accidentally influencing training |
| **Log loss** | Probability-quality metric; lower is better |
| **Calibration** | Whether predicted probabilities match observed frequencies |
| **Permutation importance** | Drop in performance when one feature's values are shuffled |

---

## 13. Practice ideas and next steps

The notebook's final section contains full practice challenges. Some quick ideas:

1. Change label noise to 0% and 15%, then rerun to see how scores change.
2. Replace `make_circles` with `make_moons` and notice which degree CV selects.
3. Lower the classification threshold to 0.2 and observe precision/recall changes.
4. Try L1 regularization and see which polynomial terms survive.
5. Try the same workflow on a real binary dataset such as breast cancer or digits.
6. In the from-scratch model, try learning rates `0.01`, `0.5`, and `30.0` and compare loss curves.

### Where to go next

- RBF SVM and kernel methods
- Random forests and gradient boosting
- Small neural networks
- Probability calibration and cost-sensitive thresholds
- Nested cross-validation for more rigorous model selection
