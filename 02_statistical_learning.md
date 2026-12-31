---
title: "Statistical Learning"
description: "What statistical learning estimates and why: the model Y = f(X) + ε, prediction versus inference, parametric versus non-parametric fits, the flexibility–interpretability trade-off, training versus test error, the bias–variance decomposition, the Bayes classifier and K-nearest neighbours — with exact, interactive bias–variance curves."
islp: "Ch 2"
concepts: [fmodel, predinf, param, flexint, supuns, regcls, mse, biasvar, bayes, knn]
related:
  - { id: math, why: "Expectation, variance and the algebra behind the bias–variance decomposition." }
  - { id: metrics, why: "Every error measure used to compare models, beyond MSE and error rate." }
  - { id: evals, why: "How test-error thinking scales up to evaluating large models." }
---

[← Back to Contents](./README.md)

# Statistical Learning

> **The one-sentence version:** There is an unknown function $$f$$ linking the predictors to the response, every method on this map is a different way of estimating it, and the only honest measure of how well one has done is its error on data it has not seen — which falls, then rises, as the method is made more flexible.

Suppose you advise a company on how to set its advertising budget, a hospital on which patients are at risk, or a bank on which customers will default. In each case you have measurements — predictors $$X_1, \dots, X_p$$ — and an outcome you care about, the response $$Y$$. Statistical learning is the set of tools for working out how the response depends on the predictors, either to predict it or to understand it. This chapter sets up the vocabulary every later chapter uses and introduces the single most important idea on the map: the **bias–variance trade-off**.

## What statistical learning estimates

{% include spec.html id="fmodel" %}

We assume the response is a fixed but unknown function of the predictors plus noise:

<div class="eqbox"><span class="ek">The model</span>

$$Y = f(X) + \varepsilon, \qquad \mathbb{E}[\varepsilon] = 0, \quad \varepsilon \text{ independent of } X.$$

<p>f is the systematic part — what X tells us about Y. ε collects everything else: unmeasured variables, measurement error, genuine randomness.</p></div>

Given an estimate $$\hat f$$, the expected squared error of a prediction $$\hat Y = \hat f(X)$$ splits into two pieces:

$$\mathbb{E}\big[(Y - \hat Y)^2\big] = \underbrace{\big[f(X) - \hat f(X)\big]^2}_{\text{reducible}} + \underbrace{\mathrm{Var}(\varepsilon)}_{\text{irreducible}}.$$

The first term shrinks as $$\hat f$$ improves. The second does not: even a perfect estimate of $$f$$ cannot predict the part of $$Y$$ that $$X$$ does not determine. Every method in the following chapters is an attempt to make the reducible error small; none can touch the irreducible part.

<aside class="side"><span class="sk">notation</span>n observations, p predictors. $$x_{ij}$$ is predictor j for observation i; $$x_i$$ is the whole row; bold or capital X is the n × p matrix. Chapter 1 has the full table.</aside>

## Why estimate f: prediction and inference

{% include spec.html id="predinf" %}

There are two reasons to want $$\hat f$$, and they pull in different directions.

<div class="compare">
<div><h4>Prediction</h4><ul><li>X is cheap, Y is expensive or in the future (a blood test now, disease later).</li><li>We care that $$\hat Y$$ is accurate; $$\hat f$$ can be a black box.</li><li>Judge by test error.</li></ul></div>
<div><h4>Inference</h4><ul><li>Which predictors are associated with Y? Positively or negatively? Linearly?</li><li>We need to read $$\hat f$$: its coefficients, their uncertainty.</li><li>Judge by whether the conclusions are right.</li></ul></div>
</div>

A direct-marketing team wants to know *who* will respond to a mailing — prediction. A product team wants to know *how much* an extra dollar of TV advertising raises sales — inference. Many projects need both, and the choice of method should follow from the question, not the other way round.

## How to estimate f: parametric and non-parametric

{% include spec.html id="param" %}

All methods use **training data** $$\lbrace(x_1, y_1), \dots, (x_n, y_n)\rbrace$$. They differ in how much structure they assume.

A **parametric** method makes an assumption about the form of $$f$$ — most often that it is linear, $$f(X) = \beta_0 + \beta_1 X_1 + \cdots + \beta_p X_p$$ — and then estimates the few parameters $$\beta$$ from the data. Estimating $$p + 1$$ numbers is far easier than estimating an arbitrary function, but if the true $$f$$ is far from linear, no amount of data rescues the estimate.

A **non-parametric** method makes no explicit assumption about the form of $$f$$; it looks for an estimate that gets close to the data points without being too rough. That avoids the risk of a wrong form, at the price of needing many more observations — and of overfitting if the roughness is not controlled.

Here are both on the Wage data: wage against age for 3000 men, fitted on half and tested on the other half.

```python
import numpy as np
from ISLP import load_data
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

Wage = load_data('Wage')
X, y = Wage[['age']].to_numpy(), Wage['wage'].to_numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
models = [('linear, 2 parameters', LinearRegression()),
          ('KNN, K = 1', KNeighborsRegressor(1)),
          ('KNN, K = 50', KNeighborsRegressor(50)),
          ('KNN, K = 1000', KNeighborsRegressor(1000))]
for name, model in models:
    model.fit(Xtr, ytr)
    tr = mean_squared_error(ytr, model.predict(Xtr))
    te = mean_squared_error(yte, model.predict(Xte))
    print(f"{name:22s} train MSE {tr:7.1f}   test MSE {te:7.1f}")
```

```text
linear, 2 parameters   train MSE  1635.3   test MSE  1713.7
KNN, K = 1             train MSE  3135.4   test MSE  3380.8
KNN, K = 50            train MSE  1509.7   test MSE  1679.6
KNN, K = 1000          train MSE  1654.4   test MSE  1748.7
```

Wage rises with age, levels off and falls — a curve the straight line cannot follow, so a moderately flexible KNN fit (K = 50, an average of the 50 men closest in age) beats it on new data, 1680 against 1714. The extremes both lose. K = 1 predicts each test man’s wage from a single, arbitrary colleague of the same age and doubles the error; K = 1000 averages over a third of the sample and is nearly flat. (K = 1 does not reach zero training error only because many men share each integer age.) The trade-off between these extremes is the subject of the rest of the chapter.

## Flexibility and interpretability

{% include spec.html id="flexint" %}

Methods can be placed on a line from **rigid** to **flexible**. Least squares fits one shape — a plane. The lasso is even more restrictive, setting some coefficients to zero. Generalized additive models allow a curve per predictor. Trees, KNN, boosting, SVMs and neural networks can fit almost anything. As flexibility rises, interpretability usually falls: a lasso fit is a short list of coefficients; a boosted ensemble of 5000 trees is not something anyone reads.

<figure class="plate"><div class="fig" data-fig="flexmap"></div><figcaption>The methods on this map, placed by flexibility and interpretability. The band is a tendency, not a law — a small tree is flexible and readable, a ridge fit with 10 000 predictors rigid and opaque.</figcaption></figure>

It is tempting to always pick the most flexible method. That is a mistake, and not only when interpretation matters: flexible methods fit the noise in the training data as eagerly as the signal. Even for pure prediction, the most accurate model is often a moderately flexible one.

## Supervised and unsupervised; regression and classification

{% include spec.html id="supuns" %}

{% include spec.html id="regcls" %}

In **supervised** learning, every $$x_i$$ comes with a response $$y_i$$ — most of this map. In **unsupervised** learning (Chapter 12), there is no response: we look for groups (clustering) or low-dimensional summaries (principal components). Semi-supervised problems have responses for only some observations.

Responses are **quantitative** (wage, price, survival time) or **qualitative** (default yes/no, cancer type). We call the first kind regression problems and the second classification, but the boundary is soft: logistic regression is a *regression* for a probability and then a classifier; KNN and trees do both. What matters more is the loss — squared error for numbers, error rate or log-loss for classes.

## Measuring the quality of fit

{% include spec.html id="mse" %}

In regression, the usual measure is the mean squared error. Computed on the training data,

$$\mathrm{MSE}_{\text{train}} = \frac1n\sum_{i=1}^n\big(y_i - \hat f(x_i)\big)^2,$$

it rewards a fit for being close to the points it was fitted to — which a flexible enough method can always do. What we want is the error on a **new** observation $$(x_0, y_0)$$ that played no part in fitting:

$$\mathrm{MSE}_{\text{test}} = \mathrm{Ave}\big(y_0 - \hat f(x_0)\big)^2.$$

The two behave very differently as flexibility grows. Training error falls monotonically, to zero for a method that can interpolate. Test error falls at first, as the fit captures real structure, then rises as it starts fitting noise. When a method has small training error and large test error, it is **overfitting**.

<div class="callout pitfall"><span class="ct">The most common mistake</span>
<p>Reporting training error — or R² on the training data — as if it measured performance. With enough flexibility (or enough predictors, Chapter 6) the training error can be made zero for any data set, including pure noise. Chapter 5 is about estimating test error when no test set is available.</p>
</div>

## The bias–variance trade-off

{% include spec.html id="biasvar" %}

The U shape of test error has a precise explanation. Imagine repeating the whole study many times: new training sets, new fits $$\hat f$$. At a fixed test point $$x_0$$, the expected squared error decomposes into three non-negative pieces:

<div class="eqbox"><span class="ek">Bias–variance decomposition</span>

$$\mathbb{E}\big(y_0 - \hat f(x_0)\big)^2 = \mathrm{Var}\big(\hat f(x_0)\big) + \big[\mathrm{Bias}\big(\hat f(x_0)\big)\big]^2 + \mathrm{Var}(\varepsilon).$$

<p>Variance: how much the fit would change with a different training set. Bias: how far its average is from the truth. Var(ε): the floor.</p></div>

Rigid methods have **low variance** (they barely move when the data change) but **high bias** when the truth is more complicated than they can represent. Flexible methods have **low bias** but **high variance**. Adding flexibility trades one for the other, and test error is lowest where the sum is smallest. Every tuning parameter on the map — K, λ, tree size, degrees of freedom, the number of boosting steps — is a dial on this trade-off.

The numbers can be computed exactly by simulation: 2000 training sets of 50 points from a known $$f$$, fitted with polynomials of increasing degree.

```python
import numpy as np
from numpy.polynomial import legendre as L
rng = np.random.default_rng(0)
f = lambda x: 2 + 1.4 * np.sin(2 * np.pi * x) * np.exp(-0.6 * x) - 0.8 * x   # the lab's 'smooth curve'
n, sigma, reps = 50, 0.5, 2000
x = np.linspace(0, 1, n)
Y = f(x) + sigma * rng.standard_normal((reps, n))          # 2000 training sets, same x
print("degree  train MSE  test MSE  =  bias²  + variance + Var(ε)")
for d in [1, 2, 3, 4, 5, 6, 8, 10, 14]:
    V = L.legvander(2 * x - 1, d)                           # orthogonal polynomial basis
    H = V @ np.linalg.pinv(V)                               # hat matrix: fitted values = H y
    fits = Y @ H.T
    train = ((Y - fits) ** 2).mean()
    bias2 = ((fits.mean(0) - f(x)) ** 2).mean()
    var = fits.var(0).mean()
    print(f"{d:6d}  {train:9.3f}  {bias2 + var + sigma**2:8.3f}  =  {bias2:.3f}  +  {var:.3f}  +  {sigma**2:.2f}")
```

```text
degree  train MSE  test MSE  =  bias²  + variance + Var(ε)
     1      0.471     0.493  =  0.233  +  0.010  +  0.25
     2      0.466     0.498  =  0.233  +  0.015  +  0.25
     3      0.239     0.279  =  0.009  +  0.020  +  0.25
     4      0.230     0.280  =  0.005  +  0.025  +  0.25
     5      0.221     0.280  =  0.000  +  0.029  +  0.25
     6      0.216     0.284  =  0.000  +  0.034  +  0.25
     8      0.205     0.295  =  0.000  +  0.045  +  0.25
    10      0.196     0.304  =  0.000  +  0.054  +  0.25
    14      0.176     0.325  =  0.000  +  0.074  +  0.25
```

Bias collapses between degree 2 and 3 — the cubic can follow the curve — and from then on each extra degree adds about $$\sigma^2/n = 0.005$$ of variance and buys almost nothing. Training error keeps falling the whole time; test error is lowest at degree 3 and creeps up from degree 6. A straight line and a quadratic are equally bad here: the curve’s main feature is a wave that only an odd degree can follow. The lab below makes the same decomposition interactive, for a smoothing spline whose flexibility is measured in effective degrees of freedom.

<div class="lab" data-lab="biasvar" id="lab-biasvar"><noscript>Interactive bias–variance lab: training error falls with flexibility while test error is U-shaped; bias² falls and variance rises.</noscript></div>

<aside class="side"><span class="sk">why exact?</span>A smoothing spline is a <b>linear smoother</b>: ŷ = S y for a matrix S that depends on λ but not on y. Bias is then (S − I)f and the variance of each fitted value is σ² times a row norm of S — no simulation needed.</aside>

## The classification setting

{% include spec.html id="bayes" %}

With a qualitative response, accuracy is measured by the **error rate**, the fraction of observations misclassified:

$$\frac1n\sum_{i=1}^n I(y_i \neq \hat y_i),$$

again on test data for the version that matters. It can be shown that the test error rate is minimised, on average, by a very simple rule: assign each observation to the class that is most probable given its predictors. This is the **Bayes classifier**; in two classes it predicts class 1 when $$\Pr(Y = 1 \mid X = x_0) > 0.5$$, and the set of points where the probability is exactly 0.5 is the **Bayes decision boundary**. Its error rate, the **Bayes error rate**,

$$1 - \mathbb{E}\Big[\max_j \Pr(Y = j \mid X)\Big],$$

plays the role of irreducible error. We can only compute it in simulations, where we know the distribution that generated the data — but it is the target every classifier is aiming at.

## K-nearest neighbours

<details class="walk" id="walk-knn" data-walk="ml/knn"><summary>K-nearest neighbours: ask those who are most alike</summary></details>

{% include spec.html id="knn" %}

Real data do not come with conditional probabilities attached, so classifiers must estimate them. The simplest way is to look at what happened to similar observations. **K-nearest neighbours** finds the K training points closest to $$x_0$$ — the neighbourhood $$\mathcal N_0$$ — and estimates each class probability by the fraction of neighbours in that class:

$$\Pr(Y = j \mid X = x_0) \approx \frac1K\sum_{i \in \mathcal N_0} I(y_i = j).$$

<figure class="algo" data-fig="knn" data-intro="KNN classification of a single new point. There is no training step: the training data are the model.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">K-nearest-neighbour classification</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>training data (xᵢ, yᵢ), i = 1…n; a new point x₀; K</div>
<ol class="algo-lines">
<li data-s="0" data-note="The whole training set is kept. KNN is <b>memory-based</b>: fitting costs nothing, prediction costs a pass over the data.">store the training data</li>
<li data-s="1" data-note="A new observation arrives. Its predictors should be on comparable scales to the training data’s — standardize first, or one predictor’s units will dominate the distance.">receive x₀</li>
<li data-s="2" data-note="Euclidean distance is the default. With many predictors every point is nearly equally far away — the curse of dimensionality (§3.5).">dᵢ ← ‖xᵢ − x₀‖ <i>for every i</i></li>
<li data-s="3" data-note="K controls flexibility: K = 1 follows every point (low bias, high variance); K = n predicts the majority class everywhere (high bias, zero variance).">𝒩₀ ← indices of the K smallest dᵢ</li>
<li data-s="4" data-note="The vote fraction is an estimate of the conditional probability; the predicted class is the majority. Ties are broken at random.">p̂ⱼ ← (1/K) Σ<sub>i∈𝒩₀</sub> I(yᵢ = j) ;  ŷ₀ ← argmaxⱼ p̂ⱼ</li>
</ol>
<div class="algo-sig"><b>out</b>estimated class probabilities and a predicted class for x₀</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

Despite its simplicity, KNN can come strikingly close to the Bayes classifier when there are few predictors and enough data. The choice of K is everything: the lab shows the boundary for any K next to the Bayes boundary, which we can draw because the two classes were simulated from known Gaussian mixtures.

<div class="lab" data-lab="knn" id="lab-knn"><noscript>Interactive KNN lab: decision regions for K from 1 to 100 against the Bayes boundary, with training and test error.</noscript></div>

The same experiment in Python, with the Bayes error estimated from the true posterior:

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
rng = np.random.default_rng(3)
centres = [rng.normal([-0.6, 0.4], 1.1, size=(6, 2)), rng.normal([0.6, -0.3], 1.1, size=(6, 2))]
s = 0.45
def sample(n):
    y = np.arange(n) % 2
    X = np.array([centres[c][rng.integers(6)] for c in y]) + s * rng.standard_normal((n, 2))
    return X, y
def posterior1(X):                                   # Pr(Y = 1 | x) under the true mixture
    d = [np.exp(-((X[:, None, :] - centres[c][None]) ** 2).sum(-1) / (2 * s * s)).sum(1) for c in (0, 1)]
    return d[1] / (d[0] + d[1])
Xtr, ytr = sample(200)
Xte, yte = sample(5000)
p = posterior1(Xte)
print(f"Bayes error rate: {np.minimum(p, 1 - p).mean():.3f}")
for K in [1, 3, 10, 30, 100]:
    knn = KNeighborsClassifier(K).fit(Xtr, ytr)
    print(f"K = {K:3d}: training error {1 - knn.score(Xtr, ytr):.3f}, test error {1 - knn.score(Xte, yte):.3f}")
```

```text
Bayes error rate: 0.095
K =   1: training error 0.000, test error 0.131
K =   3: training error 0.060, test error 0.106
K =  10: training error 0.105, test error 0.109
K =  30: training error 0.100, test error 0.105
K = 100: training error 0.270, test error 0.260
```

K = 1 fits the training data perfectly and is worse on test data than K = 3 to 30, which all come within one to one and a half points of the Bayes error of 0.095. K = 100 — half the training set in every neighbourhood — is far too smooth and misclassifies a quarter of the test points. The gap between the best KNN and the Bayes rule is what better use of the same 200 observations might close; the rest of the map is, in a sense, a catalogue of ways to spend $$n$$ observations well.

<div class="callout ponder"><span class="ct">Open question</span>
<p>The bias–variance decomposition says that past some point, extra flexibility only adds variance. Yet the most accurate models in 2026 — deep networks, large boosted ensembles — have far more parameters than observations and fit the training data perfectly. Chapter 10 (§10.8, double descent) shows one way the two pictures fit together. Is "flexibility" really the number of parameters?</p>
</div>

## Key Takeaways

- Supervised learning estimates an unknown f in Y = f(X) + ε; the irreducible error Var(ε) is a floor no method can beat.
- Prediction tolerates black boxes; inference needs a readable f̂. Decide which you need before choosing a method.
- Parametric methods assume a form and need little data; non-parametric methods need more data but cannot be wrong about the form.
- Training error always falls with flexibility; test error falls then rises. Only test error measures performance.
- Expected test error = variance + bias² + irreducible error. Flexibility lowers bias and raises variance; the best model sits in between.
- The Bayes classifier is the classification optimum; KNN approximates it, with K setting the bias–variance trade-off.

## Check Yourself

<details class="check"><summary>Why can a model have lower training error and higher test error than another?</summary>
<p>Because the extra flexibility that lowers training error is partly used to fit the noise ε in the training data. That noise does not recur in new data, so the fitted wiggles add variance at test points without reducing bias.</p></details>
<details class="check"><summary>A method’s bias is zero at every point. Can its test MSE be larger than a biased method’s?</summary>
<p>Yes. Test MSE is variance + bias² + Var(ε). An unbiased but very variable estimator (KNN with K = 1, a degree-20 polynomial) can lose to a slightly biased, much more stable one — the reason shrinkage methods (Chapter 6) work.</p></details>
<details class="check"><summary>What happens to the Bayes error rate if you add a predictor that is pure noise? And to KNN’s test error?</summary>
<p>The Bayes error is unchanged — the true conditional probabilities do not depend on the noise variable. KNN’s test error typically rises: distances now include an irrelevant coordinate, so the “nearest” neighbours are less relevant.</p></details>
<details class="check"><summary>In the polynomial simulation, variance grows by about 0.005 per extra degree. Where does that number come from?</summary>
<p>For least squares with d + 1 coefficients the average variance of the fitted values at the design points is σ²(d + 1)/n. With σ² = 0.25 and n = 50, each extra coefficient adds 0.25/50 = 0.005.</p></details>
<details class="check"><summary>Is a classifier with test error equal to the Bayes error rate perfect?</summary>
<p>It is optimal, not perfect: no classifier can do better on average, but it still errs whenever the classes overlap — whenever the most probable class at x is not the one that occurred.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James, Witten, Hastie, Tibshirani & Taylor, 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 2: the structure and the Wage example |
| The Elements of Statistical Learning (2nd ed.) | Hastie, Tibshirani & Friedman, 2009 | [hastie.su.domains/ElemStatLearn](https://hastie.su.domains/ElemStatLearn/) | Mixture simulation for KNN vs Bayes; §7.3 bias–variance |
| Neural Networks and the Bias/Variance Dilemma | Geman, Bienenstock & Doursat, 1992 | [doi:10.1162/neco.1992.4.1.1](https://doi.org/10.1162/neco.1992.4.1.1) | The decomposition as a design principle |
| Statistical Modeling: The Two Cultures | Breiman, 2001 | [doi:10.1214/ss/1009213726](https://doi.org/10.1214/ss/1009213726) | Prediction versus inference |
| Nearest Neighbor Pattern Classification | Cover & Hart, 1967 | [doi:10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964) | KNN’s asymptotic error is at most twice the Bayes error |

---

**Next:** [Chapter 3 — Linear Regression](03_linear_regression.md) — the simplest parametric fit, everything we can say about its coefficients, and every way it can go wrong.

[← Back to Contents](./README.md)
