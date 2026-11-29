---
title: "Introduction & Notation"
description: "How to read this map of statistical learning: what ISLP covers and how its chapters connect, two centuries of methods on one timeline, the notation used everywhere (n, p, X, y, f, ε), the sixteen data sets the chapters work on, and the seven stages of an analysis."
islp: "Ch 1"
related:
  - { id: math, why: "Vectors, matrices and probability — the language of the notation table." }
  - { id: code, why: "Python and NumPy habits for the code in every chapter." }
---

[← Back to Contents](./README.md)

# Introduction & Notation

> **The one-sentence version:** Statistical learning is a toolkit for understanding data — predict a response, explain it, or find structure without one — and this site lays the toolkit out as a map of 134 concepts, ordered by the chapters of *An Introduction to Statistical Learning*, each with a card, a picture and code that runs.

*An Introduction to Statistical Learning* (ISLP in its Python edition) by James, Witten, Hastie, Tibshirani and Taylor is one of the most widely read introductions to the field, and it is free to download. Its index — a few hundred terms from “additive” to “z-statistic” — is a map of the subject in disguise: every term names a method, a diagnostic, a metric or an idea, and most of them connect to several others. This site takes that index seriously. It keeps the book’s chapter numbers so you can read the two side by side, and redraws its ideas as a connected map: a tile for each concept, a spec card that says what it is for and what it works with, an interactive figure or lab for most of them, and Python that has been run.

Nothing here is copied from the book. The prose is new, every figure is generated in your browser from seeded random numbers, and every number in a `Output` block was produced by the code above it.

## How to read the map

<figure class="plate"><div class="fig" data-fig="chapters"></div><figcaption>The twelve chapters after this one. Colours match the families on the Map: foundations and assessment (ochre), linear models (blue), regularization (teal), flexible models (accent), and survival, structure and testing (rose).</figcaption></figure>

The chapters build on each other in a deliberate order. Chapter 2 sets up the one idea that runs through everything — the trade-off between a model’s **bias** and its **variance**. Chapters 3 and 4 develop the linear workhorses for regression and classification, with all the inference that comes with them. Chapter 5 shows how to estimate test error when no test set exists, and Chapter 6 uses that to choose among models and to shrink them. Chapters 7 to 10 relax linearity in four different ways: basis functions, trees, kernels and networks. Chapters 11 to 13 handle settings where the usual response is missing or special: censored survival times, no response at all, and thousands of simultaneous hypotheses.

There are five ways into the same material:

<div class="cards">
<div class="card c1"><span class="k">read</span><h4>The chapters</h4><p>Thirteen chapters, each with spec cards, figures, step-through algorithm plates, labs, run code, takeaways and self-checks. Your progress is tracked in this browser as you scroll.</p></div>
<div class="card c2"><span class="k">look up</span><h4><a href="map.html">The Map</a></h4><p>All 134 concepts as tiles in sixteen families. Filter by task, goal or data regime; open any tile for its card.</p></div>
<div class="card c4"><span class="k">ask</span><h4><a href="finder.html">The Method Finder</a></h4><p>Five questions about your response, goal, data and expected shape; a workflow, a ranked shortlist and the traps to avoid.</p></div>
<div class="card c5"><span class="k">plan</span><h4><a href="workflows.html">The Workflow Builder</a></h4><p>Put concepts in order, from framing to inference, and get warnings: no test-error estimate, unscaled predictors, untested multiplicity.</p></div>
<div class="card c6"><span class="k">play</span><h4><a href="labs.html">The Bench</a></h4><p>All 21 labs in one place — bias–variance, KNN, leverage, ROC, CV, bootstrap, lasso, splines, trees, SVMs, networks, Kaplan–Meier, PCA, clustering, FDR.</p></div>
</div>

<aside class="side"><span class="sk">the index</span>The <a href="glossary.html">Index A–Z</a> lists over 300 terms, each defined in a line and linked to the concept card or section that develops it — the book’s index, turned into a glossary.</aside>

## Two centuries on one timeline

Most of the methods on the map are older than they look, and the new ones are refinements of old ideas. A selection, with the concept each introduced:

| Year | Idea | Who | On the map |
|---|---|---|---|
| 1805 | Least squares | Legendre; Gauss (1809) | [Least squares](03_linear_regression.html#c-ols) |
| 1886 | Regression to the mean | Galton | [Y = f(X) + ε](02_statistical_learning.html#c-fmodel) |
| 1901 | Principal components | Pearson; Hotelling (1933) | [PCA](12_unsupervised_learning.html#c-pca) |
| 1908 | The t-test | Student (Gosset) | [t-statistic](03_linear_regression.html#c-ttest) |
| 1936 | Linear discriminant analysis | Fisher | [LDA](04_classification.html#c-lda) |
| 1951 | Nearest neighbours; stochastic approximation | Fix & Hodges; Robbins & Monro | [KNN](02_statistical_learning.html#c-knn), [SGD](10_deep_learning.html#c-sgd) |
| 1958 | Logistic regression; Kaplan–Meier; the perceptron | Cox; Kaplan & Meier; Rosenblatt | [Logistic](04_classification.html#c-logit), [KM](11_survival_analysis.html#c-km) |
| 1970 | Ridge regression | Hoerl & Kennard | [Ridge](06_model_selection.html#c-ridge) |
| 1972 | Generalized linear models; proportional hazards | Nelder & Wedderburn; Cox | [GLMs](04_classification.html#c-glm), [Cox](11_survival_analysis.html#c-cox) |
| 1974–79 | Cross-validation; the bootstrap | Stone, Geisser; Efron | [k-fold CV](05_resampling.html#c-kfold), [Bootstrap](05_resampling.html#c-bootstrap) |
| 1984 | Classification and regression trees | Breiman, Friedman, Olshen & Stone | [Trees](08_tree_based_methods.html#c-regtree) |
| 1986 | Backpropagation; generalized additive models | Rumelhart, Hinton & Williams; Hastie & Tibshirani | [Backprop](10_deep_learning.html#c-backprop), [GAMs](07_beyond_linearity.html#c-gam) |
| 1995 | Support vector machines; false discovery rate | Cortes & Vapnik; Benjamini & Hochberg | [SVM](09_support_vector_machines.html#c-svm), [FDR](13_multiple_testing.html#c-fdr) |
| 1996 | The lasso; bagging | Tibshirani; Breiman | [Lasso](06_model_selection.html#c-lasso), [Bagging](08_tree_based_methods.html#c-bagging) |
| 2001 | Random forests; gradient boosting | Breiman; Friedman | [RF](08_tree_based_methods.html#c-rf), [Boosting](08_tree_based_methods.html#c-boosting) |
| 2010 | Bayesian additive regression trees; soft-impute | Chipman, George & McCulloch; Mazumder, Hastie & Tibshirani | [BART](08_tree_based_methods.html#c-bart), [Matrix completion](12_unsupervised_learning.html#c-mcomplete) |
| 2012–17 | Deep CNNs on ImageNet; attention | Krizhevsky et al.; Vaswani et al. | [CNN](10_deep_learning.html#c-cnn), [Attention](10_deep_learning.html#c-attention) |
| 2019 | Double descent | Belkin, Hsu, Ma & Mandal | [Double descent](10_deep_learning.html#c-ddescent) |

The pattern is worth noticing. Linear models came first because they could be fitted by hand; the bootstrap, cross-validation and trees arrived when computers made it cheap to refit a model many times; neural networks waited for data sets and hardware large enough to feed them. What has not changed is the question each method answers — how should we spend a finite number of observations?

## Notation

Every chapter uses the same symbols.

<figure class="plate"><div class="fig" data-fig="design"></div><figcaption>The data as a matrix: n rows (observations), p columns (predictors), and a response vector y. Unsupervised learning has the matrix but not the vector.</figcaption></figure>

| Symbol | Meaning |
|---|---|
| $$n$$ | number of observations (rows) |
| $$p$$ | number of predictors (columns) — “features”, “variables”, “inputs” |
| $$x_{ij}$$ | value of predictor $$j$$ for observation $$i$$ |
| $$x_i$$ | the vector of all $$p$$ predictors for observation $$i$$ (a row, written as a column vector) |
| $$\mathbf{x}_j$$ | the vector of predictor $$j$$ across all $$n$$ observations (a column) |
| $$\mathbf{X}$$ | the $$n \times p$$ design matrix |
| $$y_i$$, $$\mathbf y$$ | the response for observation $$i$$; the vector of all $$n$$ responses |
| $$f$$, $$\hat f$$ | the true regression function and its estimate |
| $$\varepsilon$$ | irreducible error, mean zero |
| $$\beta_j$$, $$\hat\beta_j$$ | a coefficient and its estimate |
| $$\lambda$$ | a tuning parameter (penalty, smoothness) |
| $$\mathrm{RSS}$$, $$\mathrm{TSS}$$ | residual and total sums of squares |
| $$K$$ | number of classes, neighbours, folds or clusters — the context says which |

A hat always means “estimated from data”. Vectors are columns. When a formula needs the predictors as a matrix with a leading column of ones for the intercept, we still call it $$\mathbf X$$.

## The data sets

Each chapter works on real data, most of it shipped with the ISLP Python package. The sixteen used most are below; each is also a tile in the substrate row under the [Map](map.html).

<div class="cards">
<div class="card c4" id="ds-wage"><span class="k">Wage · 3000 × 11</span><h4>Income and age</h4><p>Wages of men in the US Mid-Atlantic region against age, year, education and more. The curved wage–age relationship drives Chapters 2 and 7.</p></div>
<div class="card c1" id="ds-smarket"><span class="k">Smarket · 1250 × 9</span><h4>Stock market direction</h4><p>Daily S&amp;P 500 returns 2001–2005 with five lags. Can yesterday predict today? (Mostly no — Chapter 4.)</p></div>
<div class="card c6" id="ds-nci60"><span class="k">NCI60 · 64 × 6830</span><h4>Cancer cell lines</h4><p>Gene-expression profiles of 64 cell lines: far more variables than observations. PCA and clustering, Chapter 12.</p></div>
<div class="card c1" id="ds-auto"><span class="k">Auto · 392 × 8</span><h4>Fuel economy</h4><p>mpg against horsepower, weight, year and origin — the canonical curved relationship for polynomial fits and cross-validation.</p></div>
<div class="card c1" id="ds-boston"><span class="k">Boston · 506 × 13</span><h4>House values</h4><p>Median value of homes in census tracts against crime, rooms, lower-status share and more. Regression and trees.</p></div>
<div class="card c2" id="ds-carseats"><span class="k">Carseats · 400 × 11</span><h4>Child car-seat sales</h4><p>Sales against price, shelf location, advertising and urban/US flags — qualitative predictors and interactions.</p></div>
<div class="card c2" id="ds-credit"><span class="k">Credit · 400 × 12</span><h4>Card balances</h4><p>Balance against income, limit, rating, cards, age, student status and region. Dummy variables and shrinkage.</p></div>
<div class="card c5" id="ds-default"><span class="k">Default · 10 000 × 4</span><h4>Credit-card default</h4><p>Who defaulted (3.3 %) given balance, income and student status. Logistic regression, LDA and the ROC curve.</p></div>
<div class="card c2" id="ds-hitters"><span class="k">Hitters · 322 × 20</span><h4>Baseball salaries</h4><p>Salary against 19 career and season statistics — subset selection, ridge, lasso, trees and a neural network.</p></div>
<div class="card c4" id="ds-bikeshare"><span class="k">Bikeshare · 8645 × 15</span><h4>Hourly rentals</h4><p>Bike rentals per hour in Washington, D.C.: a count response for Poisson regression.</p></div>
<div class="card c5" id="ds-braincancer"><span class="k">BrainCancer · 88 × 8</span><h4>Survival after treatment</h4><p>88 patients, 35 deaths observed, the rest censored. Kaplan–Meier, log-rank and Cox models.</p></div>
<div class="card c6" id="ds-khan"><span class="k">Khan · 83 × 2308</span><h4>Tumour types</h4><p>Gene expression for four types of small round blue-cell tumours: multi-class SVMs and two-sample tests.</p></div>
<div class="card c4" id="ds-nyse"><span class="k">NYSE · 6051 × 5</span><h4>Trading volume</h4><p>Daily log volume, returns and volatility 1962–1986: forecasting with autoregression and RNNs.</p></div>
<div class="card c5" id="ds-fund"><span class="k">Fund · 50 × 2000</span><h4>Fund managers</h4><p>Monthly excess returns for 2000 managers: 2000 hypothesis tests at once, Chapter 13.</p></div>
<div class="card c2" id="ds-oj"><span class="k">OJ · 1070 × 18</span><h4>Orange juice brands</h4><p>Which of two brands each customer bought, given prices and loyalty — classification trees and SVMs.</p></div>
<div class="card c5" id="ds-publication"><span class="k">Publication · 244 × 9</span><h4>Time to publication</h4><p>Clinical trials followed from funding to publication, many censored — Cox models with several predictors.</p></div>
</div>

```python
from ISLP import load_data
for name in ['Wage', 'Smarket', 'Auto', 'Boston', 'Carseats', 'Credit', 'Default', 'Hitters',
             'Bikeshare', 'BrainCancer', 'NYSE', 'Fund', 'OJ', 'Publication']:
    df = load_data(name)
    print(f"{name:12s} n = {df.shape[0]:5d}   p = {df.shape[1]:4d}   first columns: {', '.join(map(str, df.columns[:4]))}")
for name in ['NCI60', 'Khan']:
    d = load_data(name)
    print(f"{name:12s} " + ", ".join(f"{k}: {v.shape}" for k, v in d.items()))
```

```text
Wage         n =  3000   p =   11   first columns: year, age, maritl, race
Smarket      n =  1250   p =    9   first columns: Year, Lag1, Lag2, Lag3
Auto         n =   392   p =    8   first columns: mpg, cylinders, displacement, horsepower
Boston       n =   506   p =   13   first columns: crim, zn, indus, chas
Carseats     n =   400   p =   11   first columns: Sales, CompPrice, Income, Advertising
Credit       n =   400   p =   12   first columns: ID, Income, Limit, Rating
Default      n = 10000   p =    4   first columns: default, student, balance, income
Hitters      n =   322   p =   20   first columns: AtBat, Hits, HmRun, Runs
Bikeshare    n =  8645   p =   15   first columns: season, mnth, day, hr
BrainCancer  n =    88   p =    8   first columns: sex, diagnosis, loc, ki
NYSE         n =  6051   p =    5   first columns: day_of_week, DJ_return, log_volume, log_volatility
Fund         n =    50   p = 2000   first columns: Manager1, Manager2, Manager3, Manager4
OJ           n =  1070   p =   18   first columns: Purchase, WeekofPurchase, StoreID, PriceCH
Publication  n =   244   p =    9   first columns: posres, multi, clinend, mech
NCI60        data: (64, 6830), labels: (64, 1)
Khan         xtest: (20, 2308), xtrain: (63, 2308), ytest: (20,), ytrain: (63,)
```

<div class="callout practice"><span class="ct">Running the code</span>
<p>Every Python block on this site runs as printed with <code>numpy</code>, <code>pandas</code>, <code>scipy</code>, <code>scikit-learn</code>, <code>statsmodels</code> and the <code>ISLP</code> package for the data (<code>pip install ISLP</code>). Blocks that need PyTorch say so in their first line and are not run by the site’s checker.</p>
</div>

## The stages of an analysis

Concepts on the map are not only methods. Some prepare data, some reduce it, some fit, some tune, some assess and some interpret. Every spec card names its **stage**, and the [Workflow Builder](workflows.html) uses the stages to put a plan in order.

<figure class="plate"><div class="fig" data-fig="workflow"></div><figcaption>The seven stages. A typical supervised analysis touches all of them: frame the question, prepare the predictors, look at the data, fit candidate models, tune each by cross-validation, assess the winner on untouched data, then interpret it — with uncertainty.</figcaption></figure>

Two rules recur in every chapter. First, **decide the goal before the method**: if you need to explain, a model you cannot read is the wrong tool however accurate it is. Second, **never judge a model on the data it was fitted to**: the error that matters is on new data, and Chapter 5 shows how to estimate it honestly.

## Key Takeaways

- Statistical learning predicts a response, explains it, or finds structure without one; the method should follow from which.
- Chapter numbers here match ISLP; each concept has a card with its ISLP section, so the book and the map read side by side.
- n observations, p predictors, design matrix X, response y; a hat means estimated.
- Sixteen data sets carry the chapters, from Wage (3000 × 11) to NCI60 (64 × 6830).
- Every concept belongs to a stage — frame, prepare, explore, fit, tune, assess, interpret — and good analyses visit them in that order.

## Check Yourself

<details class="check"><summary>NCI60 has n = 64 and p = 6830. Which methods from the timeline could you fit by least squares, and which need something else?</summary>
<p>None by plain least squares: with p ≥ n the normal equations have infinitely many solutions and the fit is perfect on the training data. You need regularization (ridge, lasso), dimension reduction (PCR, PCA) or unsupervised methods — Chapters 6 and 12.</p></details>
<details class="check"><summary>Is predicting tomorrow’s S&amp;P 500 direction from today’s return a regression or a classification problem?</summary>
<p>Classification if the response is the direction (Up/Down), regression if it is the return itself. The same data support both; the choice of response decides the loss and the methods.</p></details>
<details class="check"><summary>Why do the cross-validation and bootstrap entries on the timeline cluster in the 1970s?</summary>
<p>Both require refitting a model many times. They became practical when computers made thousands of refits cheap — the same reason tree ensembles and neural networks came later still.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James, Witten, Hastie, Tibshirani & Taylor, Springer 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter structure, data sets, the index as a map |
| ISLP Python package | Taylor et al., 2023 | [pypi.org/project/ISLP](https://pypi.org/project/ISLP/) | `load_data` for every data set |
| The Elements of Statistical Learning (2nd ed.) | Hastie, Tibshirani & Friedman, 2009 | [hastie.su.domains/ElemStatLearn](https://hastie.su.domains/ElemStatLearn/) | Historical and technical background |
| Statistical Modeling: The Two Cultures | Breiman, 2001 | [doi:10.1214/ss/1009213726](https://doi.org/10.1214/ss/1009213726) | Prediction versus understanding |

---

**Next:** [Chapter 2 — Statistical Learning](02_statistical_learning.md) — what f is, why we estimate it, and why the best model is never the most flexible one.

[← Back to Contents](./README.md)
