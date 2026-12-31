---
title: "Model Selection & Regularization"
description: "Better linear models by choosing fewer predictors or shrinking their coefficients: best subset and stepwise selection, Cp, AIC, BIC, adjusted R² and the one-standard-error rule; ridge, the lasso and the elastic net, their geometry, Bayesian reading and coordinate-descent paths; principal components regression and partial least squares; and what changes when p ≥ n."
islp: "Ch 6"
concepts: [bestsub, forward, backward, cp, bic, adjr2, onese, standardize, ridge, lasso, enet, lampath, softthr, bayesprior, dimred, pcr, pls, highdim]
related:
  - { id: math, why: "Norms, eigen-decompositions and the SVD behind ridge, PCR and the lasso." }
  - { id: model-opt, why: "Sparsity and low-rank ideas at the scale of neural networks." }
  - { id: code, why: "Pipelines and cross-validated estimators in scikit-learn." }
---

[← Back to Contents](./README.md)

# Model Selection & Regularization

> **The one-sentence version:** Least squares with every predictor is unbiased but can have enormous variance — and is impossible when p ≥ n — so we trade a little bias for a lot of variance by using fewer predictors (subset selection), smaller coefficients (ridge, lasso) or fewer directions (PCR, PLS), with the amount chosen by estimated test error.

The linear model of Chapter 3 is hard to beat when $$n$$ is much larger than $$p$$. Two things go wrong otherwise. **Prediction accuracy**: when $$n$$ is not much larger than $$p$$, least squares has high variance; when $$p \ge n$$ it has no unique solution at all. **Interpretability**: many predictors are irrelevant, and a model that includes them is harder to read than it needs to be. This chapter offers three remedies, all still fitting a linear model, all with a dial that sets how far to move from least squares — and all needing Chapter 5 to set the dial.

The running example is the Hitters data: the 1987 salary (in thousands of dollars) of 263 major-league baseball players with 19 predictors — career and 1986 statistics, league and division.

## Best subset selection

{% include spec.html id="bestsub" %}

The most direct idea is to try every combination of predictors. For each size $$k = 0, 1, \dots, p$$, fit all $$\binom{p}{k}$$ models and keep the one with the smallest RSS, $$\mathcal M_k$$. Then choose among $$\mathcal M_0, \dots, \mathcal M_p$$ — not by RSS or $$R^2$$, which always prefer the largest model, but by an estimate of test error.

The catch is $$2^p$$: about a million models for $$p = 20$$, a trillion for $$p = 40$$. Branch-and-bound algorithms push the limit to about 40, and modern mixed-integer solvers further. The deeper problem is statistical: searching a huge space finds models that fit the training data well by chance — overfitting through the search itself.

## Stepwise selection

{% include spec.html id="forward" %}

**Forward stepwise selection** builds a nested sequence greedily: start from the intercept, add the single predictor that most reduces RSS, then the one that most reduces it given the first, and so on. It fits $$1 + p(p + 1)/2$$ models instead of $$2^p$$ — 211 instead of 1 048 576 for $$p = 20$$ — and it can run when $$p > n$$, stopping before the model has $$n$$ terms.

<figure class="algo" data-fig="forward" data-intro="Forward stepwise selection on Credit-like data. Each step keeps everything chosen so far and adds the best remaining predictor.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Forward stepwise selection</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>y, predictors X₁ … X<sub>p</sub></div>
<ol class="algo-lines">
<li data-s="0" data-note="The null model predicts ȳ for everyone.">ℳ₀ ← intercept only</li>
<li data-s="1" data-note="Try each of the p − k remaining predictors added to the current model; keep the one with the lowest RSS (equivalently highest R²). Within a fixed size, RSS is a fair criterion.">for k = 0 … p − 1:</li>
<li class="i1" data-s="2" data-note="This is the greedy step: the predictor chosen at step 1 is never removed, even if a better pair exists that does not include it.">ℳ<sub>k+1</sub> ← ℳ<sub>k</sub> + argmin<sub>j ∉ ℳk</sub> RSS(ℳ<sub>k</sub> ∪ {j})</li>
<li class="i1" data-s="4" data-note="Total fits: p + (p − 1) + … + 1 = p(p + 1)/2, plus the null model.">⋯</li>
<li data-s="5" data-note="Across sizes RSS is useless — it always falls. Use Cp, BIC, adjusted R², or cross-validation, with the selection repeated inside each fold.">choose among ℳ₀ … ℳ<sub>p</sub> by Cp, BIC or CV</li>
</ol>
<div class="algo-sig"><b>out</b>a nested sequence of models and one chosen size</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

{% include spec.html id="backward" %}

**Backward stepwise** starts from the full model and removes the least useful predictor at each step; it needs $$n > p$$. Hybrid methods add and remove. None is guaranteed to find the best model of each size: on the Credit data, the best two-variable model is not the best one-variable model plus another.

## Choosing the size: Cp, AIC, BIC and adjusted R²

Training RSS falls with every predictor added, so comparing models of different sizes needs either a correction for that optimism or a direct estimate of test error.

{% include spec.html id="cp" %}

{% include spec.html id="bic" %}

{% include spec.html id="adjr2" %}

<div class="eqbox"><span class="ek">Three corrections for d predictors</span>

$$C_p = \tfrac1n\big(\mathrm{RSS} + 2d\hat\sigma^2\big), \qquad \mathrm{BIC} = \tfrac1n\big(\mathrm{RSS} + \log(n)\,d\,\hat\sigma^2\big), \qquad \text{adj. } R^2 = 1 - \frac{\mathrm{RSS}/(n - d - 1)}{\mathrm{TSS}/(n-1)}.$$

<p>σ̂² comes from the full model. Cp (equivalent to AIC for Gaussian least squares) is an unbiased estimate of test MSE if σ̂² is; BIC’s log n penalty exceeds Cp’s 2 whenever n > 7, so it chooses smaller models.</p></div>

<figure class="plate"><div class="fig" data-fig="criteria"></div><figcaption>The three criteria against model size on Credit-like data. Cp and BIC are minimised, adjusted R² maximised; BIC’s heavier penalty stops it earlier.</figcaption></figure>

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
y = Hitters['Salary'].to_numpy()
X = pd.get_dummies(Hitters.drop(columns='Salary'), drop_first=True).astype(float)
n = len(y)
s2 = sm.OLS(y, sm.add_constant(X)).fit().scale                     # sigma² from the full model
chosen, rest, rows = [], list(X.columns), []
while rest:
    best = min(rest, key=lambda c: sm.OLS(y, sm.add_constant(X[chosen + [c]])).fit().ssr)
    chosen.append(best); rest.remove(best)
    f = sm.OLS(y, sm.add_constant(X[chosen])).fit(); d = len(chosen)
    rows.append((d, best, (f.ssr + 2 * d * s2) / n, (f.ssr + np.log(n) * d * s2) / n, f.rsquared_adj))
for d, var, cp, bic, adj in rows[:11]:
    print(f"{d:2d}  + {var:11s}  Cp {cp:8.0f}  BIC {bic:8.0f}  adj R² {adj:.4f}")
print("size chosen by  Cp:", min(rows, key=lambda r: r[2])[0], "  BIC:", min(rows, key=lambda r: r[3])[0], "  adj R²:", max(rows, key=lambda r: r[4])[0])
```

```text
 1  + CRBI         Cp   138323  BIC   139675  adj R² 0.3189
 2  + Hits         Cp   118042  BIC   120747  adj R² 0.4208
 3  + PutOuts      Cp   113486  BIC   117544  adj R² 0.4451
 4  + Division_W   Cp   109382  BIC   114793  adj R² 0.4673
 5  + AtBat        Cp   107018  BIC   113782  adj R² 0.4809
 6  + Walks        Cp   104144  BIC   112261  adj R² 0.4972
 7  + CWalks       Cp   103987  BIC   113455  adj R² 0.4999
 8  + CRuns        Cp   101721  BIC   112543  adj R² 0.5133
 9  + CAtBat       Cp   101166  BIC   113340  adj R² 0.5181
10  + Assists      Cp   100731  BIC   114258  adj R² 0.5223
11  + League_N     Cp   101058  BIC   115938  adj R² 0.5226
size chosen by  Cp: 10   BIC: 6   adj R²: 11
```

Forward selection adds career runs batted in (CRBI) first, then 1986 hits, put-outs and division. The criteria disagree, as they usually do: BIC wants 6 predictors, Cp 10 and adjusted R² 11 — and beyond about eight predictors all three curves are nearly flat, so the exact choice is noise. All three rest on assumptions — a correct model family and a good $$\hat\sigma^2$$, which requires $$n > p$$. Cross-validation needs neither, as long as the selection is repeated inside each fold:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
y = Hitters['Salary'].to_numpy()
X = pd.get_dummies(Hitters.drop(columns='Salary'), drop_first=True).astype(float).to_numpy()
def forward_path(X, y):                                   # columns added in order, refitted from scratch
    chosen, rest = [], list(range(X.shape[1]))
    while rest:
        rss = lambda j: ((y - LinearRegression().fit(X[:, chosen + [j]], y).predict(X[:, chosen + [j]])) ** 2).sum()
        best = min(rest, key=rss); chosen.append(best); rest.remove(best)
        yield list(chosen)
errs = np.zeros((10, X.shape[1]))
for f, (tr, te) in enumerate(KFold(10, shuffle=True, random_state=1).split(X)):
    for k, cols in enumerate(forward_path(X[tr], y[tr])):      # selection repeated inside the fold
        m = LinearRegression().fit(X[tr][:, cols], y[tr])
        errs[f, k] = ((y[te] - m.predict(X[te][:, cols])) ** 2).mean()
cv, se = errs.mean(0), errs.std(0) / np.sqrt(10)
best = cv.argmin()
one_se = np.flatnonzero(cv <= cv[best] + se[best])[0]
print("CV MSE by size:", " ".join(f"{v / 1000:.0f}k" for v in cv))
print(f"minimum at {best + 1} predictors (CV MSE {cv[best]:.0f}); one-SE rule picks {one_se + 1}")
```

```text
CV MSE by size: 146k 128k 129k 124k 119k 113k 116k 113k 108k 110k 108k 108k 110k 113k 115k 115k 117k 117k 117k
minimum at 11 predictors (CV MSE 107889); one-SE rule picks 4
```

Cross-validation agrees with adjusted R² on 11 predictors, but its curve is flat from 9 to 13 and the error of the 4-predictor model (CRBI, Hits, PutOuts, Division on the full data) is within one standard error of the best. A model a scout can read costs almost nothing in accuracy.

{% include spec.html id="onese" %}

The cross-validation curve is typically flat near its minimum, and the minimum’s location is noisy. The **one-standard-error rule** takes the smallest model whose CV error is within one standard error of the best: almost as accurate, much easier to read, and more stable from sample to sample.

## Shrinkage: ridge regression

Subset selection is a discrete process — a predictor is in or out — and discrete processes have high variance. Shrinkage keeps all $$p$$ predictors but pulls their coefficients toward zero.

<details class="walk" id="walk-ols" data-walk="ml/ols"><summary>Least squares and ridge: solve for the best line at once</summary></details>

{% include spec.html id="ridge" %}

Ridge regression minimises

<div class="eqbox"><span class="ek">Ridge</span>

$$\sum_{i=1}^n\Big(y_i - \beta_0 - \sum_{j=1}^p\beta_jx_{ij}\Big)^2 + \lambda\sum_{j=1}^p\beta_j^2 \;=\; \mathrm{RSS} + \lambda\lVert\beta\rVert_2^2.$$

<p>λ = 0 gives least squares; λ → ∞ shrinks every slope to zero. The intercept is not penalized. The solution is (XᵀX + λI)⁻¹Xᵀy — it exists even when p > n.</p></div>

Why does biasing the coefficients help? Because least-squares variance explodes when predictors are correlated or $$p$$ approaches $$n$$, and a modest $$\lambda$$ removes much of that variance for a little bias. In terms of the singular value decomposition $$\mathbf X = \mathbf U\mathbf D\mathbf V^\top$$, ridge shrinks the component of the fit along each principal direction by $$d_j^2/(d_j^2 + \lambda)$$: directions in which the predictors barely vary — where least squares is least reliable — are shrunk the most.

{% include spec.html id="standardize" %}

Least-squares coefficients scale inversely with their predictor: measure income in thousands rather than dollars and its coefficient is multiplied by 1000, the fit unchanged. The ridge penalty does not have this property — a coefficient in small units is penalized more. So standardize every predictor to standard deviation one before fitting, and do it inside each cross-validation fold.

## The lasso

<details class="walk" id="walk-lasso" data-walk="ml/lasso"><summary>The lasso: coefficients that become exactly zero</summary></details>

{% include spec.html id="lasso" %}

Ridge never sets a coefficient exactly to zero, so it never simplifies the model. The **lasso** changes the penalty from squares to absolute values:

<div class="eqbox"><span class="ek">The lasso</span>

$$\mathrm{RSS} + \lambda\sum_{j=1}^p\lvert\beta_j\rvert \;=\; \mathrm{RSS} + \lambda\lVert\beta\rVert_1.$$

<p>For large enough λ some coefficients are exactly zero: the lasso performs variable selection as it shrinks.</p></div>

Both problems can be written with a budget instead of a penalty: minimise RSS subject to $$\sum_j \beta_j^2 \le s$$ (ridge) or $$\sum_j |\beta_j| \le s$$ (lasso). The ℓ₂ constraint region is a disc, the ℓ₁ region a diamond with corners on the axes. The solution is where the expanding RSS ellipse first touches the region — and on a diamond that is often a corner, where some coordinates are zero.

<div class="lab" data-lab="shrink" id="lab-shrink"><noscript>Interactive lab: RSS contours meet the lasso diamond and the ridge disc; the lasso solution lands on a corner.</noscript></div>

{% include spec.html id="softthr" %}

The difference is exact in the simplest case: $$n = p$$, $$\mathbf X = \mathbf I$$, no intercept. Then least squares gives $$\hat\beta_j = y_j$$, and

$$\hat\beta_j^R = \frac{y_j}{1 + \lambda}, \qquad \hat\beta_j^L = \begin{cases} y_j - \lambda/2 & y_j > \lambda/2 \\ y_j + \lambda/2 & y_j < -\lambda/2 \\ 0 & |y_j| \le \lambda/2.\end{cases}$$

Ridge shrinks every coefficient by the same proportion; the lasso shrinks every coefficient by the same *amount* and sets the small ones to zero — **soft-thresholding**. In general there is no closed form, but **coordinate descent** applies exactly this update to one coefficient at a time, cycling until nothing changes. It is fast enough to fit the whole path of 100 λ values in milliseconds, which is how glmnet and scikit-learn do it.

<figure class="algo" data-fig="coord" data-intro="Cyclic coordinate descent for the lasso on standardized predictors: each update is a one-dimensional soft-threshold of a partial-residual correlation.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Coordinate descent for the lasso</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>standardized X, centred y, penalty λ (objective (1/2n)‖y − Xβ‖² + λ‖β‖₁)</div>
<ol class="algo-lines">
<li data-s="0" data-note="Warm starts: when fitting a path, start from the solution at the previous, slightly larger λ — most coefficients barely change.">β ← 0 (or the solution at the previous λ) ;  r ← y − Xβ</li>
<li data-s="1" data-note="The partial residual removes every predictor’s contribution except j’s. Its correlation with xⱼ is what xⱼ could explain on its own.">repeat for j = 1 … p:  zⱼ ← (1/n) xⱼᵀ(r + xⱼβⱼ)</li>
<li class="i1" data-s="2" data-note="The soft-threshold S(z, λ) = sign(z)(|z| − λ)₊: correlations smaller than λ give exactly zero.">βⱼ ← S(zⱼ, λ)</li>
<li class="i1" data-s="3" data-note="Update the residual incrementally — O(n) per coordinate, O(np) per sweep.">r ← r − xⱼ(βⱼ<sup>new</sup> − βⱼ<sup>old</sup>)</li>
<li data-s="4" data-note="The objective is convex, so cycling converges to the global minimum.">until no βⱼ changes by more than a tolerance</li>
</ol>
<div class="algo-sig"><b>out</b>the lasso solution β̂(λ); repeat down a grid of λ for the whole path</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge
y = np.array([3.0, -1.5, 0.8, 0.3, -0.2])
X = np.eye(5)                                             # the orthonormal case
lam = 1.0
lasso = Lasso(alpha=lam / 2 / 5, fit_intercept=False).fit(X, y).coef_      # sklearn scales RSS by 1/(2n)
ridge = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
soft = np.sign(y) * np.maximum(np.abs(y) - lam / 2, 0)
print("least squares :", y)
print("ridge         :", ridge.round(3), "  = y / (1 + λ)")
print("lasso         :", lasso.round(3), "  soft-threshold:", soft.round(3))
```

```text
least squares : [ 3.  -1.5  0.8  0.3 -0.2]
ridge         : [ 1.5  -0.75  0.4   0.15 -0.1 ]   = y / (1 + λ)
lasso         : [ 2.5 -1.   0.3  0.  -0. ]   soft-threshold: [ 2.5 -1.   0.3  0.  -0. ]
```

With λ = 1, ridge halves every coefficient; the lasso subtracts 0.5 from every magnitude and zeros the two that were smaller than 0.5 — exactly the soft-threshold formula. (scikit-learn scales the lasso’s RSS by 1/(2n), hence the conversion of λ in the code.)

{% include spec.html id="bayesprior" %}

Both methods also have a Bayesian reading. Give each coefficient an independent prior centred at zero and compute the most probable coefficients given the data (the posterior mode). With a Gaussian prior that is ridge; with a Laplace (double-exponential) prior, whose density has a sharp peak at zero, it is the lasso. The choice of penalty is a statement about the truth: many small effects (ridge) or a few large ones (lasso).

## Choosing λ, and the regularization path

{% include spec.html id="lampath" %}

Fit the model over a grid of λ from large (all coefficients zero) to small (nearly least squares), and choose λ by cross-validation — the CV error is computed for every λ on the grid at the cost of $$k$$ path fits.

<div class="lab" data-lab="path" id="lab-path"><noscript>Interactive lab: ridge and lasso coefficient paths on simulated data with three real predictors, and the 10-fold CV curve with the one-SE choice.</noscript></div>

On Hitters, with standardization inside each fold:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV, Lasso
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
y = Hitters['Salary'].to_numpy()
X = pd.get_dummies(Hitters.drop(columns='Salary'), drop_first=True).astype(float)
outer = KFold(10, shuffle=True, random_state=1)
inner = KFold(5, shuffle=True, random_state=2)
grid = np.logspace(-2, 4, 100)
models = {'least squares': LinearRegression(),
          'ridge': RidgeCV(alphas=grid * 10, cv=inner),
          'lasso': LassoCV(alphas=grid / 10, cv=inner, max_iter=50000),
          'elastic net': ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], alphas=grid / 10, cv=inner, max_iter=50000)}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m)
    mse = -cross_val_score(pipe, X, y, cv=outer, scoring='neg_mean_squared_error').mean()
    print(f"{name:14s} nested-CV MSE {mse:8.0f}")
lasso = make_pipeline(StandardScaler(), LassoCV(alphas=grid / 10, cv=outer, max_iter=50000)).fit(X, y)[-1]
cv, se = lasso.mse_path_.mean(1), lasso.mse_path_.std(1) / np.sqrt(10)
i_min = cv.argmin(); i_1se = np.flatnonzero(cv <= cv[i_min] + se[i_min])[0]
nz = lambda a: int((make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=50000)).fit(X, y)[-1].coef_ != 0).sum())
print(f"lasso: λ_min keeps {nz(lasso.alphas_[i_min])} of 19 predictors; the one-SE λ keeps {nz(lasso.alphas_[i_1se])}")
```

```text
least squares  nested-CV MSE   117027
ridge          nested-CV MSE   119164
lasso          nested-CV MSE   118344
elastic net    nested-CV MSE   119340
lasso: λ_min keeps 13 of 19 predictors; the one-SE λ keeps 6
```

An honest negative result: on Hitters, no shrinkage method beats least squares by more than noise (each MSE here is estimated by an outer 10-fold loop around the inner CV that chooses λ). With n = 263 and p = 19, least squares is not in variance trouble, and the salaries’ heavy right tail dominates every method’s error. What the lasso buys is **simplicity**: at the λ with the lowest CV error it keeps 13 of 19 predictors, and the one-standard-error λ keeps 6, for essentially the same accuracy. Shrinkage pays off when p is closer to n — as the simulation in the last section shows.

{% include spec.html id="enet" %}

The **elastic net** mixes the two penalties, $$\lambda[\alpha\lVert\beta\rVert_1 + \tfrac{1-\alpha}{2}\lVert\beta\rVert_2^2]$$. Its ℓ₂ part makes groups of correlated predictors enter together rather than one arbitrarily — valuable with genes or words, which come in correlated families. (Beware the naming: scikit-learn calls the overall strength `alpha` and the mix `l1_ratio`.)

<div class="callout practice"><span class="ct">Which shrinkage?</span>
<p>Neither ridge nor the lasso dominates. The lasso wins when a few predictors have large effects and the rest none; ridge wins when many predictors have small effects. Cross-validate both — or the elastic net, which includes both as special cases. If interpretation matters, the lasso’s sparsity is worth a little accuracy.</p>
</div>

## Dimension reduction

{% include spec.html id="dimred" %}

The third approach transforms the predictors first. Construct $$M < p$$ linear combinations $$Z_m = \sum_j \phi_{jm}X_j$$, then fit least squares on $$Z_1, \dots, Z_M$$. The fitted model is still linear in the original $$X$$s, with coefficients $$\beta_j = \sum_m \theta_m\phi_{jm}$$ constrained to a lower-dimensional space — a different way of trading bias for variance.

{% include spec.html id="pcr" %}

**Principal components regression** uses the first $$M$$ principal components of $$\mathbf X$$ (Chapter 12): the directions of greatest variance. It assumes the directions in which the predictors vary most are the ones associated with $$Y$$ — not guaranteed, since the components are chosen without looking at the response. PCR is closely related to ridge: ridge shrinks every principal direction smoothly by $$d_j^2/(d_j^2 + \lambda)$$; PCR keeps the first $$M$$ fully and drops the rest.

{% include spec.html id="pls" %}

**Partial least squares** chooses directions using $$Y$$. The first direction weights each standardized predictor by its simple-regression coefficient on $$Y$$; later directions repeat this on residuals. It can reduce bias relative to PCR but adds variance, and in practice it rarely beats ridge or PCR.

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
y = Hitters['Salary'].to_numpy()
X = pd.get_dummies(Hitters.drop(columns='Salary'), drop_first=True).astype(float)
cv = KFold(10, shuffle=True, random_state=1)
pve = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_.cumsum()
print("cumulative variance of X explained by the first 1, 2, 5, 7 components:", pve[[0, 1, 4, 6]].round(3))
for name, make in [('PCR', lambda M: make_pipeline(StandardScaler(), PCA(M), LinearRegression())),
                   ('PLS', lambda M: make_pipeline(StandardScaler(), PLSRegression(M)))]:
    mse = [-cross_val_score(make(M), X, y, cv=cv, scoring='neg_mean_squared_error').mean() for M in range(1, 20)]
    print(f"{name}: CV MSE minimised at M = {int(np.argmin(mse)) + 1} ({min(mse):.0f}); M = 1: {mse[0]:.0f}, M = 19 (= least squares): {mse[-1]:.0f}")
```

```text
cumulative variance of X explained by the first 1, 2, 5, 7 components: [0.383 0.602 0.843 0.923]
PCR: CV MSE minimised at M = 18 (114199); M = 1: 122542, M = 19 (= least squares): 117027
PLS: CV MSE minimised at M = 11 (113921); M = 1: 119906, M = 19 (= least squares): 117027
```

The first principal component carries 38 % of the variance of the standardized predictors, and seven carry 92 % — the career statistics are heavily correlated. But that variance is not where the salary signal lives: PCR’s CV error is lowest at M = 18, barely a reduction at all, and PLS’s at M = 11, about 3 % below least squares. On these data dimension reduction is neither a large win nor a loss; on spectra or gene expression, where hundreds of predictors measure a few underlying factors, it can be both.

## High dimensions: p ≥ n

{% include spec.html id="highdim" %}

Genomics measures 20 000 genes on 100 patients; text has more words than documents; a retailer has more products than customers. When $$p \ge n$$, least squares interpolates the training data whatever the truth. Watch $$R^2$$ climb to one as **pure-noise** predictors are added to 20 observations:

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LassoCV
rng = np.random.default_rng(0)
n = 20
x1 = rng.standard_normal(n); y = 2 * x1 + rng.standard_normal(n)
x1t = rng.standard_normal(1000); yt = 2 * x1t + rng.standard_normal(1000)
print(" p   training R²   training MSE   test MSE (least squares)   test MSE (lasso)")
for p in [1, 2, 5, 10, 15, 19, 30]:
    noise, noise_t = rng.standard_normal((n, p - 1)), rng.standard_normal((1000, p - 1))
    X, Xt = np.column_stack([x1, noise]), np.column_stack([x1t, noise_t])
    ls = LinearRegression().fit(X, y)
    r2 = ls.score(X, y); tr = ((ls.predict(X) - y) ** 2).mean(); te = ((ls.predict(Xt) - yt) ** 2).mean()
    la = LassoCV(cv=5).fit(X, y); tl = ((la.predict(Xt) - yt) ** 2).mean()
    print(f"{p:2d}   {r2:11.3f}   {tr:12.3f}   {te:24.2f}   {tl:16.2f}")
```

```text
 p   training R²   training MSE   test MSE (least squares)   test MSE (lasso)
 1         0.857          0.485                       1.07               1.08
 2         0.865          0.458                       1.17               1.14
 5         0.940          0.204                       2.09               1.86
10         0.962          0.128                       1.65               1.51
15         0.973          0.093                      11.29               1.22
19         1.000          0.000                    1427.15               1.49
30         1.000          0.000                       3.41               1.30
```

Training $$R^2$$ climbs from 0.86 to exactly 1 as noise predictors are added, while the least-squares test MSE — 1.07 with the one real predictor — reaches 11 at $$p = 15$$ and 1427 at $$p = 19$$, where twenty parameters must pass through twenty points. Beyond that, least squares picks one of infinitely many perfect fits (scikit-learn returns the one of minimum norm, and at $$p = 30$$ its error has fallen back to 3.4 — a first glimpse of the double descent of §10.8). The lasso, tuned by 5-fold CV, stays between 1.1 and 1.9 throughout; the irreducible error is 1. Training $$R^2$$, training MSE, p-values and $$C_p$$ (whose $$\hat\sigma^2$$ is zero) all lose their meaning. Regularized methods still work, if tuned by honest validation, but two cautions remain. **Curse of dimensionality**: every added noise predictor dilutes the signal, so test error rises even for the lasso. **Interpretation**: with highly correlated predictors, the set the lasso selects is one of many nearly equally good sets — report it as *a* predictive model, never as *the* causes.

<div class="callout ponder"><span class="ct">Open question</span>
<p>The lasso’s selected set changes from one bootstrap sample to the next. Stability selection (Meinshausen &amp; Bühlmann, 2010) keeps only predictors chosen in most resamples, and the knockoff filter (Barber &amp; Candès, 2015) controls the false discovery rate of selected variables (Chapter 13). When would you pay their price in power for a guarantee about which predictors are real?</p>
</div>

## Key Takeaways

- With n not much larger than p, least squares has high variance; with p ≥ n it fails. Trade bias for variance.
- Best subset is exhaustive (2ᵖ fits) and overfits through its search; forward and backward stepwise are greedy and cheap.
- Choose model size by Cp, AIC, BIC or adjusted R², or better by cross-validation with selection inside the folds; the one-SE rule favours simpler models.
- Ridge (ℓ₂) shrinks all coefficients and never zeros them; the lasso (ℓ₁) shrinks and selects; the elastic net mixes both. Standardize first.
- Coordinate descent with soft-thresholding fits the whole lasso path quickly; choose λ by CV.
- PCR and PLS regress on M < p constructed directions; PCR is a discrete cousin of ridge.
- In high dimensions, training statistics are meaningless and selected variables are not unique.

## Check Yourself

<details class="check"><summary>Why does training RSS always prefer the largest model, and what do Cp and BIC do about it?</summary>
<p>Adding a predictor can only lower the minimum RSS (least squares could set its coefficient to zero). Cp and BIC add a penalty proportional to the number of parameters, estimating how much the training error understates the test error.</p></details>
<details class="check"><summary>Why must variables be standardized before ridge or the lasso but not before least squares?</summary>
<p>Least squares is scale-equivariant: rescaling a predictor rescales its coefficient and leaves the fit unchanged. The penalty λΣβⱼ² or λΣ|βⱼ| treats every coefficient on the same scale, so a predictor measured in small units (needing a large coefficient) is penalized more unless all are standardized.</p></details>
<details class="check"><summary>Geometrically, why does the lasso produce exact zeros while ridge does not?</summary>
<p>The lasso’s constraint region |β₁| + |β₂| ≤ s is a diamond with corners on the axes; elliptical RSS contours typically first touch it at a corner, where one coefficient is zero. The ridge region is a disc with no corners, so contact is almost never exactly on an axis.</p></details>
<details class="check"><summary>When would you expect ridge to beat the lasso in test error?</summary>
<p>When the response depends on many predictors, each with a small effect. The lasso’s sparsity assumption is then wrong: it zeros real effects (bias), while ridge keeps them all shrunk.</p></details>
<details class="check"><summary>PCR chooses its directions without looking at Y. When can that hurt?</summary>
<p>When the response is associated with a direction of small variance in X. The first M principal components then miss it, and only including nearly all components — i.e. least squares — recovers it.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 6 structure; Hitters and Credit |
| Ridge Regression: Biased Estimation for Nonorthogonal Problems | Hoerl & Kennard, 1970 | [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634) | Ridge |
| Regression Shrinkage and Selection via the Lasso | Tibshirani, 1996 | [doi:10.1111/j.2517-6161.1996.tb02080.x](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x) | The lasso |
| Regularization and Variable Selection via the Elastic Net | Zou & Hastie, 2005 | [doi:10.1111/j.1467-9868.2005.00503.x](https://doi.org/10.1111/j.1467-9868.2005.00503.x) | Elastic net |
| Regularization Paths for GLMs via Coordinate Descent | Friedman, Hastie & Tibshirani, 2010 | [doi:10.18637/jss.v033.i01](https://doi.org/10.18637/jss.v033.i01) | Coordinate descent, paths |
| Some Comments on Cp | Mallows, 1973 | [doi:10.1080/00401706.1973.10489103](https://doi.org/10.1080/00401706.1973.10489103) | Cp |
| Estimating the Dimension of a Model | Schwarz, 1978 | [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136) | BIC |
| Statistical Learning with Sparsity | Hastie, Tibshirani & Wainwright, 2015 | [hastie.su.domains/StatLearnSparsity](https://hastie.su.domains/StatLearnSparsity/) | High-dimensional inference, stability |

---

**Next:** [Chapter 7 — Moving Beyond Linearity](07_beyond_linearity.md) — keep the linear-model machinery, change the predictors: polynomials, steps, splines and additive models.

[← Back to Contents](./README.md)
