---
title: "Resampling Methods"
description: "Refit the model on parts of the data to learn what one fit cannot tell you: the validation set, leave-one-out and k-fold cross-validation (and the bias–variance trade-off in k), cross-validation for classifiers, the leakage trap of selecting before validating, and the bootstrap for standard errors of anything."
islp: "Ch 5"
concepts: [valset, loocv, kfold, cvbv, cverr, leakage, bootstrap]
related:
  - { id: evals, why: "Held-out evaluation, leakage and contamination in modern model evaluation." }
  - { id: metrics, why: "Which score to cross-validate for which task." }
  - { id: code, why: "scikit-learn pipelines that keep preprocessing inside the folds." }
---

[← Back to Contents](./README.md)

# Resampling Methods

> **The one-sentence version:** When there is no separate test set, make one — repeatedly — by holding out part of the data, fitting on the rest and measuring the error on what was held out; and when there is no formula for an estimate’s uncertainty, resample the data with replacement and watch how much the estimate moves.

Chapter 2 established that test error is what matters and training error misleads. In practice, a large untouched test set is a luxury. Resampling methods refit a model many times on subsets of the training data to estimate quantities that a single fit cannot reveal: its test error (cross-validation) and the variability of its estimates (the bootstrap). Both became routine only when computers made thousands of refits cheap, and both are now in every analysis on this map.

The running example is the Auto data: fuel economy (`mpg`) against `horsepower` for 392 cars. The relationship curves, so the question is which polynomial degree to use.

## The validation set approach

{% include spec.html id="valset" %}

Randomly split the observations into a **training set** and a **validation set** (often half and half), fit each candidate on the training half, and compute its MSE on the validation half.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from ISLP import load_data
Auto = load_data('Auto')
X, y = Auto[['horsepower']].to_numpy(), Auto['mpg'].to_numpy()
poly = lambda d: make_pipeline(StandardScaler(), PolynomialFeatures(d), LinearRegression())
print("split   degree 1   2       3       4       5      10")
for seed in range(5):
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.5, random_state=seed)
    mses = [((poly(d).fit(Xtr, ytr).predict(Xva) - yva) ** 2).mean() for d in [1, 2, 3, 4, 5, 10]]
    print(f"{seed:5d}   " + "  ".join(f"{m:6.2f}" for m in mses))
```

```text
split   degree 1   2       3       4       5      10
    0    23.62   18.76   18.80   18.78   18.45   18.53
    1    24.80   18.85   18.81   18.71   18.32   18.95
    2    23.44   18.55   18.60   18.59   18.31   19.26
    3    20.76   16.95   16.97   16.90   16.74   18.19
    4    25.31   20.64   20.70   20.65   20.03   27.68
```

Every split agrees on the big picture — a quadratic is much better than a line, and higher degrees add little — but the quadratic’s estimated error wanders from 17.0 to 20.6 from split to split, and one split makes degree 10 look disastrous (27.7) while the others call it harmless. Two problems are visible: the estimate is **variable** (it depends on which cars landed in which half) and **pessimistic** (each model sees only 196 cars, so it is worse than the model we will actually use, fitted on all 392).

<figure class="plate"><div class="fig" data-fig="cvsplits"></div><figcaption>Three ways to hold data out. The validation set fits once on half the data; LOOCV fits n times on n − 1 points; k-fold fits k times on (k − 1)/k of the data.</figcaption></figure>

## Leave-one-out cross-validation

{% include spec.html id="loocv" %}

LOOCV holds out a single observation, fits on the other $$n - 1$$, records the squared error on the one left out, and repeats for every observation:

$$\mathrm{CV}_{(n)} = \frac1n\sum_{i=1}^n \mathrm{MSE}_i.$$

Each model is fitted on almost all the data, so the estimate is nearly unbiased, and there is no randomness in the splits. It looks expensive — $$n$$ fits — but for least squares (and any linear smoother) one fit suffices:

<div class="eqbox"><span class="ek">The LOOCV shortcut</span>

$$\mathrm{CV}_{(n)} = \frac1n\sum_{i=1}^n\left(\frac{y_i - \hat y_i}{1 - h_i}\right)^2,$$

<p>where ŷᵢ is the fit using all the data and hᵢ the leverage (Chapter 3). High-leverage points pull the fit toward themselves, so their residuals are inflated accordingly.</p></div>

```python
import numpy as np
from ISLP import load_data
Auto = load_data('Auto')
x = (Auto['horsepower'] - Auto['horsepower'].mean()) / Auto['horsepower'].std()
y = Auto['mpg'].to_numpy()
for d in [1, 2, 3, 4, 5]:
    X = np.vander(x, d + 1, increasing=True)
    H = X @ np.linalg.solve(X.T @ X, X.T)                 # hat matrix
    e = y - H @ y
    shortcut = np.mean((e / (1 - np.diag(H))) ** 2)
    brute = np.mean([(y[i] - X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0]) ** 2 for i in range(len(y))])
    print(f"degree {d}: LOOCV shortcut {shortcut:.4f}   392 refits {brute:.4f}")
```

```text
degree 1: LOOCV shortcut 24.2315   392 refits 24.2315
degree 2: LOOCV shortcut 19.2482   392 refits 19.2482
degree 3: LOOCV shortcut 19.3350   392 refits 19.3350
degree 4: LOOCV shortcut 19.4244   392 refits 19.4244
degree 5: LOOCV shortcut 19.0332   392 refits 19.0332
```

The two columns agree to every printed digit: one fit does the work of 392. LOOCV picks out the quadratic (19.25, against 24.23 for the line) and shows little to gain beyond it — degree 5’s 19.03 is within noise.

## k-fold cross-validation

<details class="walk" id="walk-cv" data-walk="ml/cv"><summary>Cross-validation: every point is a test point once</summary></details>

{% include spec.html id="kfold" %}

**k-fold CV** splits the data into $$k$$ folds of roughly equal size, holds out each fold in turn, and averages the $$k$$ test errors:

$$\mathrm{CV}_{(k)} = \frac1k\sum_{j=1}^k \mathrm{MSE}_j.$$

LOOCV is the special case $$k = n$$. In practice $$k = 5$$ or $$10$$ is the default: it needs only 5 or 10 fits whatever the method, and — less obviously — it often estimates test error *better* than LOOCV.

<figure class="algo" data-fig="kfold" data-intro="k-fold cross-validation with k = 5. Every observation is held out exactly once.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">k-fold cross-validation</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>data (xᵢ, yᵢ), a fitting procedure (including any selection or scaling), k</div>
<ol class="algo-lines">
<li data-s="0" data-note="Shuffle first: data are often sorted (by date, by class), and contiguous folds would then be unrepresentative. For classification, stratify so each fold holds the class proportions.">shuffle; split indices into k folds F₁ … F<sub>k</sub></li>
<li data-s="1" data-note="The whole procedure — standardization, variable selection, tuning of inner parameters — is run on the training folds only. Anything that sees the held-out fold leaks.">for j = 1 … k:</li>
<li class="i1" data-s="2" data-note="Fit on the other k − 1 folds: (k − 1)/k of the data, 80 % for k = 5.">f̂<sup>(−j)</sup> ← fit on all folds except F<sub>j</sub></li>
<li class="i1" data-s="3" data-note="Score on the held-out fold with the loss you care about: squared error, error rate, log-loss, AUC.">MSE<sub>j</sub> ← mean of (yᵢ − f̂<sup>(−j)</sup>(xᵢ))² over i ∈ F<sub>j</sub></li>
<li data-s="6" data-note="The average is the CV estimate; the standard deviation of the k values divided by √k is its (rough) standard error — the basis of the one-SE rule.">CV ← (1/k) Σ MSE<sub>j</sub> ;  SE ← sd(MSE<sub>j</sub>)/√k</li>
</ol>
<div class="algo-sig"><b>out</b>an estimate of test error for the procedure, and its standard error</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from ISLP import load_data
Auto = load_data('Auto')
X, y = Auto[['horsepower']].to_numpy(), Auto['mpg'].to_numpy()
poly = lambda d: make_pipeline(StandardScaler(), PolynomialFeatures(d), LinearRegression())
print("10-fold CV, five different random fold assignments")
for seed in range(5):
    cv = KFold(10, shuffle=True, random_state=seed)
    print("  " + "  ".join(f"{-cross_val_score(poly(d), X, y, cv=cv, scoring='neg_mean_squared_error').mean():6.2f}" for d in [1, 2, 3, 4, 5, 10]))
```

```text
10-fold CV, five different random fold assignments
   24.21   19.19   19.28   19.48   19.14   19.89
   24.10   19.18   19.21   19.21   18.76   19.04
   24.21   19.15   19.20   19.24   18.83   19.34
   24.03   19.17   19.24   19.32   18.97   19.93
   24.33   19.19   19.17   19.30   18.97   19.20
```

Compare the spread with the validation-set table above: k-fold estimates barely move when the folds are reshuffled. The lab draws both kinds of curve on simulated data where the true test error is known.

<div class="lab" data-lab="cv" id="lab-cv"><noscript>Interactive cross-validation lab: validation-set curves against k-fold and LOOCV curves for polynomial degrees 1–10.</noscript></div>

{% include spec.html id="cvbv" %}

Why not always use LOOCV? Each of its $$n$$ models is trained on nearly identical data, so their errors are highly correlated, and the average of highly correlated quantities has high variance. With $$k = 10$$ the training sets overlap less, the errors are less correlated, and the average is more stable — at the cost of a little upward bias, since each model sees 90 % of the data rather than all but one point. Kohavi’s large comparison (1995) found 10-fold, stratified, to be the best general-purpose choice.

## Cross-validation for classification

{% include spec.html id="cverr" %}

For a classifier, cross-validate the error rate — or better, a smoother score such as log-loss or AUC — exactly as MSE above, with folds stratified by class. Here it chooses K for KNN on the Default data, balance and income standardized inside each fold:

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from ISLP import load_data
Default = load_data('Default')
X, y = Default[['balance', 'income']].to_numpy(), (Default['default'] == 'Yes').to_numpy()
cv = StratifiedKFold(10, shuffle=True, random_state=0)
for K in [1, 5, 25, 100, 400]:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(K))
    err = 1 - cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print(f"K = {K:3d}: CV error {err.mean():.4f} ± {err.std() / np.sqrt(10):.4f}")
```

```text
K =   1: CV error 0.0434 ± 0.0016
K =   5: CV error 0.0305 ± 0.0014
K =  25: CV error 0.0276 ± 0.0015
K = 100: CV error 0.0293 ± 0.0009
K = 400: CV error 0.0333 ± 0.0001
```

K = 1 misclassifies 4.3 % — worse than predicting “no default” for everyone (3.3 %). The curve bottoms out around K = 25 at 2.8 %, and by K = 400 every neighbourhood is dominated by non-defaulters and KNN collapses to the null rule. The standard errors beside each estimate (sd of the ten fold errors over √10) say the differences between K = 25 and K = 100 are within noise — the setting for the one-standard-error rule of Chapter 6.

## Cross-validation done right: leakage

{% include spec.html id="leakage" %}

Cross-validation estimates the test error of a *procedure*. If part of the procedure looked at all the data before the folds were made, the held-out folds are no longer held out. The classic trap: with thousands of predictors, first keep the 50 most correlated with the response, then cross-validate a classifier on those 50.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
rng = np.random.default_rng(1)
n, p = 50, 5000
X = rng.standard_normal((n, p))
y = np.repeat([0, 1], n // 2)                             # labels are independent of X
cv = StratifiedKFold(5, shuffle=True, random_state=0)
keep = SelectKBest(f_classif, k=50).fit(X, y).get_support()
wrong = cross_val_score(LogisticRegression(max_iter=1000), X[:, keep], y, cv=cv).mean()
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=50), LogisticRegression(max_iter=1000)), X, y, cv=cv).mean()
print(f"screen on all data, then CV : accuracy {wrong:.2f}")
print(f"screen inside each fold     : accuracy {right:.2f}   (the truth is 0.50)")
```

```text
screen on all data, then CV : accuracy 1.00
screen inside each fold     : accuracy 0.40   (the truth is 0.50)
```

The labels are pure noise, yet the wrong procedure reports a classifier that is right every time: out of 5000 noise predictors, 50 are bound to correlate with these particular labels, and those 50 remain correlated with the held-out labels because they were chosen *using* them. Putting the screening step inside the pipeline makes each fold choose its own 50 without seeing its test labels, and the honest accuracy is a coin flip (0.40 here — with only 50 observations, chance alone moves it ten points either way).

<div class="callout pitfall"><span class="ct">Everything inside the folds</span>
<p>Scaling, imputation, feature screening, choosing a subset size, tuning hyperparameters — any step that uses the data must be refitted inside each training fold. In scikit-learn, put the steps in a <code>Pipeline</code> and cross-validate the pipeline. When a tuning parameter is itself chosen by CV, use a second, outer loop (nested CV) to estimate the error of the whole procedure.</p>
</div>

## The bootstrap

<details class="walk" id="walk-bootstrap" data-walk="ml/bootstrap"><summary>The bootstrap: how sure is this number?</summary></details>

{% include spec.html id="bootstrap" %}

Cross-validation estimates error; the bootstrap estimates uncertainty. The idea is audacious: if we could draw new samples from the population, the spread of an estimate across them would be its standard error. We cannot, so we draw new samples from the *data* — $$n$$ observations with replacement — treating the sample as a stand-in for the population.

<figure class="algo" data-fig="bootstrap" data-intro="The nonparametric bootstrap for the standard error of any statistic α̂. Each bootstrap sample has the same size as the data and contains some observations several times and others not at all.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Bootstrap standard error</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>data Z = (z₁, …, zₙ), a statistic α̂ = s(Z), B (≈ 1000)</div>
<ol class="algo-lines">
<li data-s="0" data-note="The original sample. Each zᵢ is a whole observation (a row), so relationships between variables are preserved when rows are resampled.">compute α̂ = s(Z) on the data</li>
<li data-s="1" data-note="Draw n row indices uniformly with replacement. On average 63.2 % of the distinct rows appear; the rest are left out (the basis of out-of-bag error in Chapter 8).">for r = 1 … B: Z<sup>*r</sup> ← n rows drawn from Z with replacement</li>
<li class="i1" data-s="2" data-note="Recompute exactly the same statistic — however complicated: a median, a ratio, a fitted curve at a point, a coefficient after variable selection.">α̂<sup>*r</sup> ← s(Z<sup>*r</sup>)</li>
<li data-s="3" data-note="The standard deviation of the B replicates estimates the standard error of α̂. Their percentiles give a simple confidence interval.">SE<sub>B</sub>(α̂) ← sd(α̂<sup>*1</sup>, …, α̂<sup>*B</sup>)</li>
</ol>
<div class="algo-sig"><b>out</b>a standard error (and percentile interval) for α̂</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

ISLP’s example is a portfolio: invest a fraction $$\alpha$$ in asset $$X$$ and $$1 - \alpha$$ in $$Y$$. The variance of the return is minimised by

$$\alpha = \frac{\sigma_Y^2 - \sigma_{XY}}{\sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY}},$$

estimated by plugging in sample variances and covariance. There is no simple formula for the standard error of that ratio. The bootstrap does not need one:

```python
import numpy as np
from ISLP import load_data
Portfolio = load_data('Portfolio')
def alpha(X, Y):
    c = np.cov(X, Y)
    return (c[1, 1] - c[0, 1]) / (c[0, 0] + c[1, 1] - 2 * c[0, 1])
X, Y = Portfolio['X'].to_numpy(), Portfolio['Y'].to_numpy()
rng = np.random.default_rng(0)
reps = []
for _ in range(1000):
    i = rng.integers(0, len(X), len(X))
    reps.append(alpha(X[i], Y[i]))
lo, hi = np.percentile(reps, [2.5, 97.5])
print(f"alpha-hat = {alpha(X, Y):.4f}   bootstrap SE = {np.std(reps, ddof=1):.4f}   95% percentile interval [{lo:.3f}, {hi:.3f}]")
```

```text
alpha-hat = 0.5758   bootstrap SE = 0.0912   95% percentile interval [0.413, 0.770]
```

<div class="lab" data-lab="boot" id="lab-boot"><noscript>Interactive bootstrap lab: build the bootstrap distribution of a statistic and compare its spread with the true sampling distribution.</noscript></div>

The bootstrap also checks formulas. Chapter 3’s standard errors for least squares assume the model is right, including constant error variance. For mpg on horsepower — a curved, funnel-shaped relationship — the bootstrap disagrees:

```python
import numpy as np
import statsmodels.formula.api as smf
from ISLP import load_data
Auto = load_data('Auto')
rng = np.random.default_rng(0)
for formula in ['mpg ~ horsepower', 'mpg ~ horsepower + I(horsepower**2)']:
    fit = smf.ols(formula, data=Auto).fit()
    boot = np.array([smf.ols(formula, data=Auto.iloc[rng.integers(0, len(Auto), len(Auto))]).fit().params.values for _ in range(500)])
    print(formula)
    for name, se_f, se_b in zip(fit.params.index, fit.bse, boot.std(0, ddof=1)):
        print(f"   {name:22s} formula SE {se_f:.5f}   bootstrap SE {se_b:.5f}")
```

```text
mpg ~ horsepower
   Intercept              formula SE 0.71750   bootstrap SE 0.83219
   horsepower             formula SE 0.00645   bootstrap SE 0.00721
mpg ~ horsepower + I(horsepower**2)
   Intercept              formula SE 1.80043   bootstrap SE 2.06054
   horsepower             formula SE 0.03112   bootstrap SE 0.03289
   I(horsepower ** 2)     formula SE 0.00012   bootstrap SE 0.00012
```

For the straight line, the bootstrap standard errors are 12–16 % larger than the formula’s: the model is wrong (it misses the curve) and the residual variance is not constant, so the formula’s assumptions fail, and the bootstrap, which makes neither assumption, is the better guide. The quadratic fixes the curve and the two agree on its squared term exactly, but the intercept and linear term still differ by 6–14 % — the funnel of non-constant variance is still there.

<div class="callout note"><span class="ct">When the bootstrap fails</span>
<p>Resample the right unit: whole time blocks for time series, whole clusters for grouped data. And beware statistics that depend on extremes — the bootstrap distribution of a sample maximum can never exceed the observed maximum — or on very small samples, where the data are a poor stand-in for the population.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Cross-validation estimates the error of a procedure averaged over training sets of size (k − 1)n/k, not the error of the particular model you fitted on this training set. Bates, Hastie and Tibshirani (2024) showed that naive CV confidence intervals undercover for exactly this reason. What would you report to a decision-maker who wants “the accuracy of this model”?</p>
</div>

## Key Takeaways

- The validation-set approach is simple but variable and pessimistic: each model sees only part of the data.
- LOOCV is nearly unbiased and deterministic; for least squares it costs one fit via the leverage shortcut.
- k-fold CV with k = 5 or 10 is the default: cheap, and lower variance than LOOCV because its fits overlap less.
- For classifiers, stratify the folds and cross-validate the error rate, log-loss or AUC.
- Every data-dependent step must happen inside the folds; screening predictors before CV can make noise look perfect.
- The bootstrap estimates the standard error of any statistic by recomputing it on resamples drawn with replacement.

## Check Yourself

<details class="check"><summary>Why does the validation-set estimate tend to overestimate the test error of the final model?</summary>
<p>Each candidate is fitted on half the data, so it is noisier than the same model fitted on all of it — and the final model is fitted on all of it. Fewer training observations means higher variance and higher error.</p></details>
<details class="check"><summary>LOOCV uses n − 1 points per fit, 10-fold uses 0.9n. Why can 10-fold have lower overall error as an estimate?</summary>
<p>LOOCV’s n fits are nearly identical, so the n held-out errors are highly correlated and their average has high variance. 10-fold’s fits differ more, so averaging reduces variance more; its small upward bias is usually the smaller price.</p></details>
<details class="check"><summary>In the leakage example, why does screening on all the data give 100 % accuracy on pure noise?</summary>
<p>The 50 predictors were chosen because they correlate with these labels — including the labels later held out. The held-out fold is no longer independent of the procedure, so its error no longer estimates the error on genuinely new data.</p></details>
<details class="check"><summary>What fraction of the distinct observations appears in a bootstrap sample of size n, for large n?</summary>
<p>Each observation is missed with probability (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368, so about 63.2 % appear at least once. The left-out 36.8 % is what out-of-bag error uses (Chapter 8).</p></details>
<details class="check"><summary>The formula SE and bootstrap SE of a regression slope disagree. Which do you trust?</summary>
<p>Usually the bootstrap, if n is reasonable: the formula assumes a correct linear model with constant, uncorrelated errors, and disagreement is a sign those assumptions fail. Investigate the residuals too — the disagreement is diagnostic.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 5 structure; Auto and Portfolio examples |
| Cross-Validatory Choice and Assessment of Statistical Predictions | Stone, 1974 | [doi:10.1111/j.2517-6161.1974.tb00994.x](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x) | LOOCV and cross-validation |
| The Predictive Sample Reuse Method | Geisser, 1975 | [doi:10.1080/01621459.1975.10479865](https://doi.org/10.1080/01621459.1975.10479865) | k-fold cross-validation |
| A Study of Cross-Validation and Bootstrap for Accuracy Estimation | Kohavi, 1995 | [IJCAI](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf) | Stratified 10-fold as the default |
| Selection Bias in Gene Extraction on the Basis of Microarray Data | Ambroise & McLachlan, 2002 | [doi:10.1073/pnas.102102699](https://doi.org/10.1073/pnas.102102699) | Leakage from selection before CV |
| Bootstrap Methods: Another Look at the Jackknife | Efron, 1979 | [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552) | The bootstrap |
| Cross-Validation: What Does It Estimate and How Well Does It Do It? | Bates, Hastie & Tibshirani, 2024 | [doi:10.1080/01621459.2023.2197686](https://doi.org/10.1080/01621459.2023.2197686) | What CV estimates; nested CV intervals |

---

**Next:** [Chapter 6 — Model Selection & Regularization](06_model_selection.md) — using these estimates of test error to choose predictors and to shrink coefficients.

[← Back to Contents](./README.md)
