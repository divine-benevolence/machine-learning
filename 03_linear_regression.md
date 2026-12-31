---
title: "Linear Regression"
description: "Least squares from one predictor to many: estimating coefficients, their standard errors, confidence and prediction intervals, t and F tests, R² and RSE; dummy variables, interactions and transformations; the six things that go wrong — non-linearity, correlated errors, heteroscedasticity, outliers, leverage and collinearity — and why KNN regression and the curse of dimensionality keep least squares relevant."
islp: "Ch 3"
concepts: [ols, se, ttest, r2, mlr, ftest, predint, dummy, interact, resid, corrErr, leverage, vif, knnreg, curse]
related:
  - { id: math, why: "Projections, the normal equations and the hat matrix in linear-algebra terms." }
  - { id: metrics, why: "R², RSE and the other regression metrics side by side." }
---

[← Back to Contents](./README.md)

# Linear Regression

> **The one-sentence version:** Least squares fits the hyperplane that minimises the squared residuals, and because the fit is so simple we can say almost everything about it — how uncertain each coefficient is, whether any predictor matters, how wide a prediction should be, and, from its residuals, exactly where the linear assumption breaks.

Linear regression is old, rigid and, by the standards of later chapters, unglamorous. It is also the method every other one is measured against, the one whose output a decision-maker can read, and the source of most of the vocabulary — coefficients, residuals, leverage, standard errors — that the map uses. Many of the flexible methods of Chapters 6–10 are generalizations of it. Learn it thoroughly once.

The running example is the Boston data: the median value of owner-occupied homes (`medv`, in thousands of dollars) in 506 census tracts, with twelve neighbourhood predictors. `lstat` is the percentage of households of lower socio-economic status.

## Simple linear regression

{% include spec.html id="ols" %}

With one predictor we assume $$Y \approx \beta_0 + \beta_1 X$$. Given estimates, the prediction for observation $$i$$ is $$\hat y_i = \hat\beta_0 + \hat\beta_1 x_i$$ and its **residual** is $$e_i = y_i - \hat y_i$$. Least squares chooses the coefficients that minimise the **residual sum of squares**,

$$\mathrm{RSS} = e_1^2 + e_2^2 + \cdots + e_n^2 = \sum_{i=1}^n (y_i - \beta_0 - \beta_1 x_i)^2,$$

and calculus gives the closed form

<div class="eqbox"><span class="ek">Least-squares estimates</span>

$$\hat\beta_1 = \frac{\sum_{i=1}^n (x_i - \bar x)(y_i - \bar y)}{\sum_{i=1}^n (x_i - \bar x)^2}, \qquad \hat\beta_0 = \bar y - \hat\beta_1 \bar x.$$

<p>The slope is the sample covariance of x and y divided by the sample variance of x; the line always passes through (x̄, ȳ).</p></div>

```python
import numpy as np
import statsmodels.formula.api as smf
from ISLP import load_data

Boston = load_data('Boston')
x, y = Boston['lstat'].to_numpy(), Boston['medv'].to_numpy()
b1 = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
b0 = y.mean() - b1 * x.mean()
print(f"by the formula : b0 = {b0:.4f}, b1 = {b1:.4f}")
fit = smf.ols('medv ~ lstat', data=Boston).fit()
print(f"by statsmodels : b0 = {fit.params['Intercept']:.4f}, b1 = {fit.params['lstat']:.4f}")
```

```text
by the formula : b0 = 34.5538, b1 = -0.9500
by statsmodels : b0 = 34.5538, b1 = -0.9500
```

Each extra percentage point of lower-status households is associated with a median home value about $950 lower. (Associated, not caused: the data are observational.)

## How accurate are the coefficients?

{% include spec.html id="se" %}

The least-squares line is an estimate of the unknown **population regression line** $$\beta_0 + \beta_1 X$$. A different sample of tracts would give a different line. The **standard error** measures how much $$\hat\beta_1$$ would vary across such samples:

$$\mathrm{SE}(\hat\beta_1)^2 = \frac{\sigma^2}{\sum_{i}(x_i - \bar x)^2}, \qquad \mathrm{SE}(\hat\beta_0)^2 = \sigma^2\Big[\frac1n + \frac{\bar x^2}{\sum_i (x_i - \bar x)^2}\Big],$$

where $$\sigma^2 = \mathrm{Var}(\varepsilon)$$ is estimated by $$\mathrm{RSE}^2 = \mathrm{RSS}/(n-2)$$. Spread-out $$x_i$$ give a smaller standard error — more leverage to pin down the slope. A 95 % **confidence interval** is approximately $$\hat\beta_1 \pm 2\,\mathrm{SE}(\hat\beta_1)$$; precisely, the 2 is the 97.5 % quantile of a $$t_{n-2}$$ distribution.

{% include spec.html id="ttest" %}

To test $$H_0: \beta_1 = 0$$ (no relationship) against $$H_a: \beta_1 \neq 0$$, measure how many standard errors the estimate is from zero, $$t = \hat\beta_1 / \mathrm{SE}(\hat\beta_1)$$. Under $$H_0$$ and normal errors $$t$$ has a $$t_{n-2}$$ distribution, and the **p-value** is the probability of a $$|t|$$ at least this large if $$H_0$$ were true.

```python
import statsmodels.formula.api as smf
from ISLP import load_data
fit = smf.ols('medv ~ lstat', data=load_data('Boston')).fit()
table = fit.summary2().tables[1][['Coef.', 'Std.Err.', 't', 'P>|t|', '[0.025', '0.975]']]
print(table.round(4).to_string())
```

```text
             Coef.  Std.Err.        t  P>|t|   [0.025   0.975]
Intercept  34.5538    0.5626  61.4151    0.0  33.4485  35.6592
lstat      -0.9500    0.0387 -24.5279    0.0  -1.0261  -0.8740
```

A t-statistic of −24.5 is overwhelming: the p-value is zero to every printed digit. The 95 % interval for the slope, −1.03 to −0.87, excludes zero by a wide margin.

## How accurate is the model?

{% include spec.html id="r2" %}

Two summaries describe how well the line fits. The **residual standard error**

$$\mathrm{RSE} = \sqrt{\frac{\mathrm{RSS}}{n - 2}}$$

is the typical size of a residual, in the units of $$Y$$: for medv on lstat it is 6.2, so predictions are typically off by about $6200 on homes worth around $22 500 on average. **R²** is the proportion of variance explained,

$$R^2 = \frac{\mathrm{TSS} - \mathrm{RSS}}{\mathrm{TSS}} = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}, \qquad \mathrm{TSS} = \sum_i (y_i - \bar y)^2,$$

which is 0.544 here. In simple regression $$R^2$$ equals the squared correlation between $$X$$ and $$Y$$. What counts as a good value depends entirely on the field: 0.544 would be poor in a physics experiment and remarkable in a study of human behaviour.

## Multiple linear regression

<details class="walk" id="walk-ols" data-walk="ml/ols"><summary>Least squares and ridge: solve for the best line at once</summary></details>

{% include spec.html id="mlr" %}

With $$p$$ predictors, $$Y = \beta_0 + \beta_1 X_1 + \cdots + \beta_p X_p + \varepsilon$$, and each $$\beta_j$$ is the average change in $$Y$$ for a one-unit increase in $$X_j$$ **holding all other predictors fixed**. Least squares still minimises RSS; in matrix form the solution is

$$\hat\beta = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \mathbf y, \qquad \hat{\mathbf y} = \mathbf X\hat\beta = \mathbf H\mathbf y, \quad \mathbf H = \mathbf X(\mathbf X^\top\mathbf X)^{-1}\mathbf X^\top.$$

The **hat matrix** $$\mathbf H$$ projects $$\mathbf y$$ onto the column space of $$\mathbf X$$ — a fact that will reappear as leverage, as the LOOCV shortcut (Chapter 5) and as degrees of freedom (Chapter 7).

A coefficient in a multiple regression can differ sharply from its simple-regression counterpart. In the Advertising example of the book, newspaper spending looks useful on its own but irrelevant once radio is included, because markets that spend on radio also spend on newspapers. The simple regression answers a different question.

{% include spec.html id="ftest" %}

The first question to ask of a multiple regression is whether *any* predictor is related to the response: $$H_0: \beta_1 = \cdots = \beta_p = 0$$. Scanning the individual p-values is the wrong way to answer it — with 100 useless predictors about five would fall below 0.05 by chance. The **F-statistic** asks it in one test:

$$F = \frac{(\mathrm{TSS} - \mathrm{RSS})/p}{\mathrm{RSS}/(n - p - 1)}.$$

When $$H_0$$ is true the numerator and denominator both estimate $$\sigma^2$$ and $$F \approx 1$$; when it is false the numerator is larger.

```python
import numpy as np
import statsmodels.formula.api as smf
from ISLP import load_data
Boston = load_data('Boston')
preds = Boston.columns.drop('medv')
full = smf.ols('medv ~ ' + ' + '.join(preds), data=Boston).fit()
print(f"R² = {full.rsquared:.3f}   RSE = {np.sqrt(full.scale):.3f}   F = {full.fvalue:.1f} on ({int(full.df_model)}, {int(full.df_resid)}) df,  p = {full.f_pvalue:.1e}")
print("predictors with p > 0.05:", [c for c in preds if full.pvalues[c] > 0.05])
small = smf.ols('medv ~ ' + ' + '.join(c for c in preds if c not in ('indus', 'age')), data=Boston).fit()
print(f"drop indus and age: R² = {small.rsquared:.3f}, adjusted R² {full.rsquared_adj:.4f} -> {small.rsquared_adj:.4f}")
```

```text
R² = 0.734   RSE = 4.798   F = 113.5 on (12, 493) df,  p = 2.2e-133
predictors with p > 0.05: ['indus', 'age']
drop indus and age: R² = 0.734, adjusted R² 0.7278 -> 0.7289
```

With all twelve predictors R² rises from 0.544 to 0.734 and the typical error falls from 6.2 to 4.8. Two predictors — the share of industrial land and the share of old houses — add nothing given the others: dropping them leaves R² unchanged and *raises* adjusted R² slightly. Choosing which predictors to keep, systematically, is the subject of Chapter 6.

## Confidence and prediction intervals

{% include spec.html id="predint" %}

Once a model is fitted there are two different questions about a new point $$x_0$$. What is the *average* response at $$x_0$$? And what will *this* response be? The first has only the uncertainty in $$\hat\beta$$; the second adds the irreducible error $$\varepsilon$$, so its interval is always wider.

```python
import pandas as pd
import statsmodels.formula.api as smf
from ISLP import load_data
fit = smf.ols('medv ~ lstat', data=load_data('Boston')).fit()
new = pd.DataFrame({'lstat': [5, 10, 15]})
f = fit.get_prediction(new).summary_frame(alpha=0.05)
for x0, r in zip(new.lstat, f.itertuples()):
    print(f"lstat = {x0:2d}: fit {r.mean:5.2f}   95% CI for the mean [{r.mean_ci_lower:5.2f}, {r.mean_ci_upper:5.2f}]   "
          f"95% prediction interval [{r.obs_ci_lower:5.2f}, {r.obs_ci_upper:5.2f}]")
```

```text
lstat =  5: fit 29.80   95% CI for the mean [29.01, 30.60]   95% prediction interval [17.57, 42.04]
lstat = 10: fit 25.05   95% CI for the mean [24.47, 25.63]   95% prediction interval [12.83, 37.28]
lstat = 15: fit 20.30   95% CI for the mean [19.73, 20.87]   95% prediction interval [ 8.08, 32.53]
```

The confidence interval for the mean at lstat = 10 is about ±$600; the prediction interval for a single tract is about ±$12 200 — twenty times wider. Both assume the linear model is right; as the next sections show, for medv on lstat it is not quite.

## Qualitative predictors

{% include spec.html id="dummy" %}

A predictor with two levels — student or not — enters as one **dummy variable**, $$x_i = 1$$ for students and 0 otherwise. The intercept becomes the mean for non-students and the coefficient the difference for students. A factor with $$K$$ levels needs $$K - 1$$ dummies; the level without one is the **baseline**, and each coefficient is a difference from it.

```python
import statsmodels.formula.api as smf
from ISLP import load_data
Credit = load_data('Credit')
f1 = smf.ols('Balance ~ Student', data=Credit).fit()
print(f1.params.round(2).to_string())
f3 = smf.ols('Balance ~ Ethnicity', data=Credit).fit()
print(f3.params.round(2).to_string())
print(f"t-test p-values of the two dummies: {f3.pvalues.iloc[1]:.2f}, {f3.pvalues.iloc[2]:.2f};  F-test for Ethnicity as a whole: p = {f3.f_pvalue:.2f}")
```

```text
Intercept         480.37
Student[T.Yes]    396.46
Intercept                 531.00
Ethnicity[T.Asian]        -18.69
Ethnicity[T.Caucasian]    -12.50
t-test p-values of the two dummies: 0.77, 0.83;  F-test for Ethnicity as a whole: p = 0.96
```

Students carry balances about $396 higher on average. Ethnicity (three levels, two dummies) shows nothing — and the right way to say so is the F-test of both dummies together, whose answer does not depend on which level was chosen as the baseline.

## Interactions and non-linear terms

{% include spec.html id="interact" %}

The linear model is **additive**: the effect of $$X_1$$ on $$Y$$ does not depend on $$X_2$$. When it does — advertising on TV makes radio advertising more effective — add a product term:

$$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \beta_3 X_1 X_2 + \varepsilon,$$

so the slope in $$X_1$$ becomes $$\beta_1 + \beta_3 X_2$$. With a qualitative $$X_2$$ this gives each group its own slope, rather than parallel lines.

<figure class="plate"><div class="fig" data-fig="interact"></div><figcaption>Balance against income for students and non-students. Left: an additive model forces parallel lines. Right: an income × student interaction lets the slopes differ.</figcaption></figure>

The **hierarchical principle**: if an interaction is in the model, keep both main effects, even if their p-values are large — without them the interaction’s meaning changes with the coding of the variables.

The linear model is linear in the *coefficients*, not in the predictors. Adding $$X^2$$ fits a curve by ordinary least squares:

```python
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from ISLP import load_data
Boston = load_data('Boston')
lin = smf.ols('medv ~ lstat', data=Boston).fit()
quad = smf.ols('medv ~ lstat + I(lstat**2)', data=Boston).fit()
print(f"R²: linear {lin.rsquared:.3f}, quadratic {quad.rsquared:.3f}")
print(anova_lm(lin, quad).round(3).to_string())
```

```text
R²: linear 0.544, quadratic 0.641
   df_resid        ssr  df_diff   ss_diff      F  Pr(>F)
0     504.0  19472.381      0.0       NaN    NaN     NaN
1     503.0  15347.243      1.0  4125.138  135.2     0.0
```

The squared term lifts R² from 0.544 to 0.641 and its F-statistic of 135 is decisive: the relationship curves. Chapter 7 develops this idea into splines and generalized additive models.

## What goes wrong: the residuals tell you

{% include spec.html id="resid" %}

Most problems with a linear fit show up in a plot of residuals against fitted values. With a good fit it is a structureless band around zero. A curve says the true relationship is non-linear; a funnel says the error variance grows with the mean (**heteroscedasticity**) — common for incomes, prices and counts, and often cured by modelling $$\log Y$$ or $$\sqrt Y$$.

<figure class="plate"><div class="fig" data-fig="resid"></div><figcaption>Three residual plots. Left: what a good fit looks like. Centre: a missed curve, fixed by a transformation or a spline. Right: variance growing with the mean, fixed by transforming Y or by weighted least squares.</figcaption></figure>

{% include spec.html id="corrErr" %}

Standard errors assume the errors are uncorrelated. In time series, adjacent errors tend to be similar; in clustered data (patients within hospitals, siblings within families) so are errors within a cluster. Then the data carry less information than n independent points, the computed standard errors are too small, and intervals and p-values are overconfident. Plotting residuals in time order shows the tracking; the remedy is a model for the correlation.

{% include spec.html id="leverage" %}

An **outlier** has an unusual response for its predictors — a large residual. Dividing each residual by its estimated standard error gives a **studentized residual**; beyond about ±3 is suspicious. A **high-leverage** point has unusual predictor values. In simple regression its leverage is

$$h_i = \frac1n + \frac{(x_i - \bar x)^2}{\sum_{i'} (x_{i'} - \bar x)^2},$$

between $$1/n$$ and 1 with average $$(p+1)/n$$. In general, leverages are the diagonal of the hat matrix. A point needs both an unusual $$x$$ and a large residual to be **influential** — to move the fit — and Cook’s distance combines the two.

<figure class="plate"><div class="fig" data-fig="leverage"></div><figcaption>Three kinds of unusual point (rose) and their effect on the fit (accent) compared with the fit without them (dashed). Only the right-hand point — unusual in both x and y — moves the line much. h: leverage, t: studentized residual, D: Cook’s distance.</figcaption></figure>

<div class="lab" data-lab="ols" id="lab-ols"><noscript>Interactive leverage lab: drag one point and watch the least-squares line, leverage, studentized residual and Cook’s distance.</noscript></div>

{% include spec.html id="vif" %}

**Collinearity** — two or more predictors closely related — makes their separate effects impossible to estimate precisely. In the Credit data, a customer’s credit *limit* and *rating* are almost the same number:

```python
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from ISLP import load_data
Credit = load_data('Credit')
print(f"correlation of Limit and Rating: {np.corrcoef(Credit.Limit, Credit.Rating)[0, 1]:.4f}")
for formula in ['Balance ~ Age + Limit', 'Balance ~ Rating + Limit']:
    f = smf.ols(formula, data=Credit).fit()
    print(f"{formula:26s} SE(Limit) = {f.bse['Limit']:.4f}   p(Limit) = {f.pvalues['Limit']:.3g}")
X = Credit[['Age', 'Rating', 'Limit']].assign(const=1.0).to_numpy()
print("VIF of Age, Rating, Limit:", [round(float(variance_inflation_factor(X, j)), 1) for j in range(3)])
```

```text
correlation of Limit and Rating: 0.9969
Balance ~ Age + Limit      SE(Limit) = 0.0050   p(Limit) = 1.63e-121
Balance ~ Rating + Limit   SE(Limit) = 0.0638   p(Limit) = 0.701
VIF of Age, Rating, Limit: [1.0, 160.7, 160.6]
```

Adding Rating multiplies the standard error of Limit’s coefficient by thirteen and its p-value goes from overwhelming to 0.70; the VIFs of the pair are about 160. Neither variable is unimportant — together they explain most of the balance — but the data cannot say how to divide the credit between them. The **variance inflation factor** of a predictor is $$1/(1 - R^2_{X_j|X_{-j}})$$, where the $$R^2$$ comes from regressing it on all the others; values above 5–10 are a warning. Collinearity barely affects predictions; it ruins interpretation. Drop one of the pair, combine them, or use ridge regression (Chapter 6).

<div class="callout note"><span class="ct">Six problems, six plots</span>
<p>Non-linearity (residuals vs fitted: curve) · correlated errors (residuals vs time: tracking) · non-constant variance (residuals vs fitted: funnel) · outliers (studentized residuals beyond ±3) · high leverage (h far above (p + 1)/n) · collinearity (VIF above 5–10). Check all six before believing a coefficient.</p>
</div>

## Linear regression versus KNN — and the curse of dimensionality

{% include spec.html id="knnreg" %}

Least squares is parametric; its non-parametric counterpart averages the responses of the K nearest training points. If the true $$f$$ is close to linear, least squares wins easily — it uses the right shape and has very low variance. If $$f$$ is strongly non-linear and there is one predictor, KNN can win. What happens as predictors are added?

{% include spec.html id="curse" %}

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV
rng = np.random.default_rng(0)
n, nt = 100, 2000
f = lambda X: X[:, 0] + 0.6 * np.sin(2 * X[:, 0])               # non-linear in X1; the rest are noise
print("  p   least squares   KNN (K by 5-fold CV)")
for p in [1, 2, 3, 5, 10, 20]:
    X, Xt = rng.uniform(-2, 2, (n, p)), rng.uniform(-2, 2, (nt, p))
    y, yt = f(X) + 0.5 * rng.standard_normal(n), f(Xt) + 0.5 * rng.standard_normal(nt)
    ls = LinearRegression().fit(X, y)
    knn = GridSearchCV(KNeighborsRegressor(), {'n_neighbors': [1, 3, 5, 9, 15, 25]}, cv=5).fit(X, y)
    print(f"{p:3d}   {((ls.predict(Xt) - yt) ** 2).mean():13.3f}   {((knn.predict(Xt) - yt) ** 2).mean():8.3f}")
```

```text
  p   least squares   KNN (K by 5-fold CV)
  1           0.402      0.262
  2           0.413      0.322
  3           0.408      0.411
  5           0.393      0.571
 10           0.511      1.095
 20           0.568      1.242
```

With one predictor and a curved $$f$$, KNN wins clearly; with two it still edges ahead; at three they tie; from five on least squares wins, and by twenty predictors KNN’s error is more than twice as large. Each added predictor is pure noise for $$f$$ — but KNN cannot know that, and its neighbourhoods fill with points that are close in irrelevant directions and far in the one that matters. Least squares pays a constant bias for missing the curve, estimates a near-zero coefficient for each noise variable, and degrades only slowly. This is the **curse of dimensionality**: in $$p$$ dimensions, a neighbourhood containing 10 % of uniformly spread data must span $$0.1^{1/p}$$ of each axis — 79 % when $$p = 10$$. Local methods need either few predictors or astronomically many observations; structure (linearity, additivity) is what lets a method use 100 points in 20 dimensions.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Least squares beat KNN here because the noise predictors entered linearly and the method could ignore them. If the 19 extra predictors were not noise but each had a small, curved effect, neither method would be right. Which of Chapter 7’s ideas — additivity, smoothness penalties — would you combine to get KNN’s flexibility with least squares’ resistance to dimension?</p>
</div>

## Key Takeaways

- Least squares minimises RSS; with one predictor the slope is cov(x, y)/var(x) and the line passes through the means.
- Standard errors, confidence intervals and t-tests quantify each coefficient’s uncertainty; the F-test asks whether any predictor matters at all.
- Multiple-regression coefficients are effects holding the others fixed and can differ from simple-regression slopes, even in sign.
- Prediction intervals add the irreducible error and are far wider than confidence intervals for the mean.
- Dummies encode factors (K − 1 columns); interactions relax additivity; polynomial terms relax linearity — all still least squares.
- Check residuals for curvature and funnels, look for outliers, leverage and correlated errors, and compute VIFs before interpreting coefficients.
- KNN beats least squares only with few predictors and a non-linear f; the curse of dimensionality makes structure valuable.

## Check Yourself

<details class="check"><summary>Why does the standard error of the slope shrink when the xᵢ are more spread out?</summary>
<p>SE(β̂₁)² = σ²/Σ(xᵢ − x̄)². Widely spread x values give a long lever arm: the same amount of noise in y tilts the line less. Designed experiments place x at the extremes for exactly this reason.</p></details>
<details class="check"><summary>A model has twelve predictors, F = 113 with a tiny p-value, yet two predictors have p-values above 0.7. Contradiction?</summary>
<p>No. The F-test says at least one coefficient is non-zero; the t-tests ask about each one given all the others. Here ten predictors carry the signal and two add nothing once the rest are in the model.</p></details>
<details class="check"><summary>The 95 % prediction interval at lstat = 10 is twenty times wider than the confidence interval. Which would you give a home buyer?</summary>
<p>The prediction interval: the buyer cares about one tract’s value, which includes the irreducible scatter around the regression line. The confidence interval describes the average over many tracts with lstat = 10.</p></details>
<details class="check"><summary>A point has leverage 0.4 in a regression with n = 50 and p = 1. Is it a problem?</summary>
<p>Average leverage is (p + 1)/n = 0.04, so it is ten times the average — high leverage. It is only a problem if it is also an outlier: a high-leverage point on the line improves precision; one off the line drags the line toward itself (large Cook’s distance).</p></details>
<details class="check"><summary>Collinearity between Limit and Rating ruined the p-value of Limit. Does it ruin predictions of Balance?</summary>
<p>No. Predictions depend on the combined effect, which is estimated precisely; only the split between the two coefficients is uncertain. Predictions at combinations of Limit and Rating unlike the training data would be unreliable, though.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 3 structure; Boston and Credit examples |
| Nouvelles méthodes pour la détermination des orbites des comètes | Legendre, 1805 | [archive.org](https://archive.org/details/nouvellesmthode00legegoog) | Least squares |
| Detection of Influential Observation in Linear Regression | Cook, 1977 | [doi:10.1080/00401706.1977.10489493](https://doi.org/10.1080/00401706.1977.10489493) | Cook’s distance |
| Generalized Inverses, Ridge Regression, Biased Linear Estimation | Marquardt, 1970 | [doi:10.1080/00401706.1970.10488699](https://doi.org/10.1080/00401706.1970.10488699) | Variance inflation factor |
| Graphs in Statistical Analysis | Anscombe, 1973 | [doi:10.2307/2682899](https://doi.org/10.2307/2682899) | Why residual plots beat summary statistics |
| Adaptive Control Processes | Bellman, 1961 | [doi:10.1515/9781400874668](https://doi.org/10.1515/9781400874668) | The curse of dimensionality |

---

**Next:** [Chapter 4 — Classification](04_classification.md) — when the response is a category: logistic regression, discriminant analysis, naive Bayes, and how to judge a classifier.

[← Back to Contents](./README.md)
