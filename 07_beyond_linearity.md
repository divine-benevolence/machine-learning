---
title: "Moving Beyond Linearity"
description: "Non-linear fits that keep the linear-model machinery: polynomial regression, step functions, basis functions, regression and natural splines, smoothing splines and effective degrees of freedom, local regression, and generalized additive models fitted by backfitting — on the Wage data."
islp: "Ch 7"
concepts: [poly, stepfn, basis, regspline, natspline, smspline, dof, loess, gam, backfit]
related:
  - { id: math, why: "Piecewise polynomials, derivatives and penalized least squares." }
  - { id: metrics, why: "Comparing nested fits with F-tests and cross-validated error." }
---

[← Back to Contents](./README.md)

# Moving Beyond Linearity

> **The one-sentence version:** Replace each predictor by a handful of fixed functions of it — powers, steps, piecewise cubics — and fit by least squares, or penalize roughness instead of counting terms, and you get smooth non-linear fits that keep the inference, the speed and, in additive models, the readability of linear regression.

Linear models are easy to fit, explain and test, but the truth is rarely linear. Chapter 6 improved linear models by reducing their complexity. This chapter goes the other way — relaxing linearity while keeping as much interpretability as possible. The methods form a ladder of flexibility: polynomials and step functions, then splines (piecewise polynomials joined smoothly), then smoothing splines and local regression (where flexibility is a continuous dial), then generalized additive models, which combine any of them across many predictors.

The running example is the Wage data: hourly wage (in thousands of dollars per year, as recorded) of 3000 men against age, year and education.

## Polynomial regression

{% include spec.html id="poly" %}

Replace $$\beta_1 x_i$$ by a polynomial,

$$y_i = \beta_0 + \beta_1 x_i + \beta_2 x_i^2 + \cdots + \beta_d x_i^d + \varepsilon_i,$$

and fit by least squares: it is still a linear model, in the coefficients. Degrees beyond 3 or 4 are rarely used — a high-degree polynomial is wildly flexible near the edges of the data. Because the models are nested, the degree can be chosen by F-tests (or by cross-validation):

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from ISLP import load_data
Wage = load_data('Wage')
Wage['a'] = (Wage['age'] - Wage['age'].mean()) / Wage['age'].std()          # centre and scale for stability
fits = [smf.ols('wage ~ ' + ' + '.join(f'I(a**{k})' for k in range(1, d + 1)), data=Wage).fit() for d in range(1, 6)]
table = anova_lm(*fits)
for d, (F, p) in enumerate(zip(table['F'], table['Pr(>F)']), start=1):
    print(f"degree {d}" + ("" if d == 1 else f": F = {F:6.2f}, p = {p:.4f}  (vs degree {d - 1})"))
pred = fits[3].get_prediction(pd.DataFrame({'a': (np.array([20, 40, 60, 80]) - Wage['age'].mean()) / Wage['age'].std()})).summary_frame()
for age, r in zip([20, 40, 60, 80], pred.itertuples()):
    print(f"age {age}: fitted wage {r.mean:6.1f}, 95% CI [{r.mean_ci_lower:6.1f}, {r.mean_ci_upper:6.1f}]  (width {r.mean_ci_upper - r.mean_ci_lower:4.1f})")
```

```text
degree 1
degree 2: F = 143.59, p = 0.0000  (vs degree 1)
degree 3: F =   9.89, p = 0.0017  (vs degree 2)
degree 4: F =   3.81, p = 0.0510  (vs degree 3)
degree 5: F =   0.80, p = 0.3697  (vs degree 4)
age 20: fitted wage   64.6, 95% CI [  57.5,   71.6]  (width 14.1)
age 40: fitted wage  117.4, 95% CI [ 115.3,  119.4]  (width  4.1)
age 60: fitted wage  116.6, 95% CI [ 113.0,  120.2]  (width  7.2)
age 80: fitted wage   81.6, 95% CI [  54.8,  108.3]  (width 53.4)
```

The quadratic is a large improvement on the line and the cubic a significant one; the quartic is borderline (p = 0.051) and the quintic adds nothing — so degree 3 or 4. Look at the interval widths: ±2 thousand dollars at age 40, where data are dense, but ±27 at age 80, where there are a handful of men. That edge variance is the polynomial’s weakness.

## Step functions

{% include spec.html id="stepfn" %}

A polynomial imposes one global shape. **Step functions** cut the range of $$X$$ into bins at cut-points $$c_1 < \cdots < c_K$$ and fit a constant in each — dummy variables for intervals. The fit is local, but the jumps are arbitrary unless the cut-points are natural (tax brackets, age bands), and the fit misses any trend within a bin.

```python
import pandas as pd
import statsmodels.formula.api as smf
from ISLP import load_data
Wage = load_data('Wage')
Wage['band'] = pd.cut(Wage['age'], [17, 33.5, 49, 64.5, 81])
fit = smf.ols('wage ~ band', data=Wage).fit()
print(fit.params.round(2).to_string())
print(f"R² = {fit.rsquared:.4f}")
```

```text
Intercept                                       94.16
band[T.Interval(33.5, 49.0, closed='right')]    24.05
band[T.Interval(49.0, 64.5, closed='right')]    23.66
band[T.Interval(64.5, 81.0, closed='right')]     7.64
R² = 0.0625
```

Each coefficient is the mean difference from the youngest band: men aged 34–49 earn about 24 thousand more than those under 34, and so do those 50–64; the oldest band falls back. Four numbers, easy to read, but the fit is flat within each band and jumps between them.

## Basis functions

{% include spec.html id="basis" %}

Polynomials and steps are both special cases of one idea: choose fixed functions $$b_1(X), \dots, b_K(X)$$ in advance and fit

$$y_i = \beta_0 + \beta_1 b_1(x_i) + \beta_2 b_2(x_i) + \cdots + \beta_K b_K(x_i) + \varepsilon_i$$

by least squares. Every tool of Chapter 3 — standard errors, F-tests, prediction intervals — applies unchanged. The art is in choosing the basis; the best general-purpose choice is splines.

## Regression splines

{% include spec.html id="regspline" %}

Fit a separate low-degree polynomial in each region between **knots**, and constrain the pieces to join smoothly. A cubic spline with $$K$$ knots is a cubic in each of $$K + 1$$ regions with continuous value, first and second derivative at every knot. Each constraint removes one degree of freedom, so the spline uses $$4(K+1) - 3K = K + 4$$ parameters — and the joins are invisible to the eye.

<figure class="plate"><div class="fig" data-fig="knots"></div><figcaption>One knot (dashed) and three levels of constraint. Unconstrained cubics jump at the knot; requiring continuity removes the jump but leaves a kink; requiring continuous first and second derivatives gives a cubic spline.</figcaption></figure>

A convenient basis: $$x, x^2, x^3$$ plus one **truncated power function** per knot,

$$h(x, \xi) = (x - \xi)_+^3 = \begin{cases}(x - \xi)^3 & x > \xi \\ 0 & \text{otherwise.}\end{cases}$$

In practice software uses the numerically better B-spline basis, which spans the same space. Knots are usually placed at quantiles of $$X$$, and their number — equivalently the degrees of freedom — is chosen by cross-validation.

{% include spec.html id="natspline" %}

Splines have high variance at the boundaries, where data are sparse and nothing ties the cubic down. A **natural spline** adds the constraint that the function be linear beyond the outermost knots. That frees four degrees of freedom and narrows the confidence bands at the edges; it is the default spline basis for predictors in regression models.

<figure class="plate"><div class="fig" data-fig="basis"></div><figcaption>Left: the truncated-power basis for a cubic spline with three knots (x, x², x³ grey; one (x − ξₖ)³₊ per knot in colour). Right: a natural-spline basis — every function is linear beyond the boundary knots.</figcaption></figure>

```python
import numpy as np
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold
from ISLP import load_data
Wage = load_data('Wage')
cv = KFold(10, shuffle=True, random_state=0)
def cv_mse(formula):
    errs = []
    for tr, te in cv.split(Wage):
        f = smf.ols(formula, data=Wage.iloc[tr]).fit()
        errs.append(((Wage['wage'].iloc[te] - f.predict(Wage.iloc[te])) ** 2).mean())
    return np.mean(errs)
print("df   cubic spline bs()   natural spline cr()   polynomial")
for df in [3, 4, 5, 6, 8, 10, 15]:
    poly = ' + '.join(f'I(((age - 42.4) / 11.5)**{k})' for k in range(1, df + 1))
    print(f"{df:2d}   {cv_mse(f'wage ~ bs(age, df={max(df, 3)})'):17.1f}   {cv_mse(f'wage ~ cr(age, df={df})'):19.1f}   {cv_mse('wage ~ ' + poly):10.1f}")
```

```text
df   cubic spline bs()   natural spline cr()   polynomial
 3              1596.7                1605.5       1596.7
 4              1596.2                1598.9       1596.0
 5              1596.1                1594.7       1597.1
 6              1596.8                1596.2       1596.2
 8              1597.7                1595.2       1597.2
10              1597.9                1598.3       1597.3
15              1602.4                1604.0       1603.3
```

All three bases reach the same cross-validated error, about 1595 — the age curve is simple enough that four or five degrees of freedom capture it whatever the basis. Differences of one or two units are well within noise. Where the bases differ is at the edges and in how they extrapolate: on data with sparse tails (the lab), the natural spline’s linear tails are much steadier than the polynomial’s.

<div class="lab" data-lab="spline" id="lab-spline"><noscript>Interactive spline lab: polynomial, step, cubic spline, natural spline and smoothing spline fits on the same data.</noscript></div>

## Smoothing splines

{% include spec.html id="smspline" %}

Regression splines require choosing knots. **Smoothing splines** remove the choice by putting a knot everywhere and controlling roughness with a penalty instead:

<div class="eqbox"><span class="ek">Smoothing spline</span>

$$\hat g_\lambda = \arg\min_g \sum_{i=1}^n\big(y_i - g(x_i)\big)^2 + \lambda\int g''(t)^2\,dt.$$

<p>“Loss + penalty”: the first term wants g close to the data, the second penalizes curvature. λ = 0 interpolates; λ → ∞ gives the least-squares line (whose second derivative is zero).</p></div>

Remarkably, the minimizer over *all* functions is a natural cubic spline with a knot at every distinct $$x_i$$ — but a shrunken one, the penalty doing for its coefficients what ridge did for regression coefficients.

{% include spec.html id="dof" %}

With $$n$$ knots, “number of parameters” is meaningless. But a smoothing spline is a **linear smoother**: $$\hat{\mathbf g}_\lambda = \mathbf S_\lambda\mathbf y$$ for an $$n \times n$$ matrix depending only on λ and the $$x_i$$. Its **effective degrees of freedom** $$df_\lambda = \mathrm{tr}(\mathbf S_\lambda)$$ runs from 2 (a line) to $$n$$ (interpolation), and lets us specify flexibility in units comparable to a regression spline’s. Being a linear smoother also gives LOOCV for free, by the same leverage shortcut as Chapter 5 with $$h_i = \{\mathbf S_\lambda\}_{ii}$$:

$$\mathrm{CV}_{(n)} = \frac1n\sum_{i=1}^n\left(\frac{y_i - \hat g_\lambda(x_i)}{1 - \{\mathbf S_\lambda\}_{ii}}\right)^2.$$

```python
import numpy as np
from scipy.interpolate import make_smoothing_spline
from ISLP import load_data
Wage = load_data('Wage')
g = Wage.groupby('age')['wage'].agg(['mean', 'count'])      # tied ages -> weighted means
x, y, w = g.index.to_numpy(float), g['mean'].to_numpy(), g['count'].to_numpy(float)
def smoother_matrix(lam):                                  # S such that fitted = S @ y (it is linear in y)
    return np.column_stack([make_smoothing_spline(x, e, w=w, lam=lam)(x) for e in np.eye(len(x))])
for lam in [1e1, 1e3, 1e5]:
    S = smoother_matrix(lam)
    print(f"lambda = {lam:8.0e}: effective df = {np.trace(S):5.2f}")
auto = make_smoothing_spline(x, y, w=w)                    # lam chosen by generalized cross-validation
print("GCV-chosen fit at ages 20, 40, 60, 80:", auto([20, 40, 60, 80]).round(1))
```

```text
lambda =    1e+01: effective df = 30.45
lambda =    1e+03: effective df = 10.46
lambda =    1e+05: effective df =  3.81
GCV-chosen fit at ages 20, 40, 60, 80: [ 66.3 117.7 121.6  88.5]
```

λ maps smoothly onto effective degrees of freedom: λ = 10 gives a wiggly 30-df curve, λ = 10⁵ almost a quadratic. Generalized cross-validation — a close relative of the LOOCV shortcut — picks λ automatically; its curve peaks in the forties and falls to about 88 at age 80, in line with the polynomial fit but without choosing a degree.

## Local regression

{% include spec.html id="loess" %}

**Local regression** fits a separate weighted least-squares line (or quadratic) at each target point $$x_0$$, using only the fraction $$s$$ of training points closest to $$x_0$$, weighted by a kernel that falls to zero at the edge of the neighbourhood. The **span** $$s$$ plays the role of λ: small spans are wiggly, large spans smooth. Local regression is memory-based like KNN and suffers the same curse of dimensionality beyond three or four predictors — but it is an excellent one-dimensional smoother and the basis of many scatter-plot smoothers.

```python
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from ISLP import load_data
Wage = load_data('Wage')
for frac in [0.1, 0.3, 0.7]:
    fit = lowess(Wage['wage'], Wage['age'], frac=frac, return_sorted=True)
    at = np.interp([20, 30, 40, 50, 60, 70, 80], fit[:, 0], fit[:, 1])
    print(f"span {frac:.1f}: fitted wage at 20…80 by decade = {at.round(1)}")
```

```text
span 0.1: fitted wage at 20…80 by decade = [ 66.3 101.9 109.3 109.8 111.   96.6  82. ]
span 0.3: fitted wage at 20…80 by decade = [ 67.5  99.  110.7 111.  109.7  99.1  87.2]
span 0.7: fitted wage at 20…80 by decade = [ 75.8  95.6 109.3 111.3 108.5 103.6  98.1]
```

A span of 0.1 uses the nearest 10 % of men at each age and follows local bumps; 0.7 averages over most of the sample and flattens the curve at both ends — 76 instead of 66 at age 20, 98 instead of 82 at 80. The bias–variance trade-off again, with the span as the dial.

## Generalized additive models

{% include spec.html id="gam" %}

All the methods so far smooth one predictor. A **generalized additive model** replaces each linear term $$\beta_jx_{ij}$$ of a multiple regression by a smooth function:

<div class="eqbox"><span class="ek">GAM</span>

$$y_i = \beta_0 + f_1(x_{i1}) + f_2(x_{i2}) + \cdots + f_p(x_{ip}) + \varepsilon_i, \qquad \text{or}\qquad \eta\big(\mathbb E[Y\mid X]\big) = \beta_0 + \sum_j f_j(X_j).$$

<p>Each fⱼ can be a natural spline, a smoothing spline, a step function or linear; qualitative predictors enter as dummies. Additivity means each fⱼ can be plotted and read on its own, holding the others fixed.</p></div>

With natural-spline terms a GAM is just a big least-squares fit — which also makes it easy to test whether a term needs to be non-linear at all:

```python
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from ISLP import load_data
Wage = load_data('Wage')
m1 = smf.ols('wage ~ cr(age, df=5) + education', data=Wage).fit()
m2 = smf.ols('wage ~ year + cr(age, df=5) + education', data=Wage).fit()
m3 = smf.ols('wage ~ cr(year, df=4) + cr(age, df=5) + education', data=Wage).fit()
print(anova_lm(m1, m2, m3)[['df_resid', 'F', 'Pr(>F)']].round(4).to_string())
print(f"education effect (vs < HS grad), linear-year GAM: {m2.params.filter(like='education').round(1).to_dict()}")
```

```text
   df_resid        F  Pr(>F)
0    2991.0      NaN     NaN
1    2990.0  13.4953  0.0002
2    2988.0   0.6586  0.5176
education effect (vs < HS grad), linear-year GAM: {'education[T.2. HS Grad]': 10.9, 'education[T.3. Some College]': 23.3, 'education[T.4. College Grad]': 37.9, 'education[T.5. Advanced Degree]': 62.4}
```

Adding a linear year term to the model with age and education is clearly worthwhile (F = 13.5, p = 0.0002); making it a spline adds nothing (p = 0.52). So wages drift up linearly by year, rise and fall with age, and step up sharply with education — about 62 thousand more for an advanced degree than for no high-school diploma, holding age and year fixed.

{% include spec.html id="backfit" %}

When a term is fitted by a smoother that is not a basis expansion — a smoothing spline or loess — the model is fitted by **backfitting**: update each $$f_j$$ in turn by smoothing the partial residual that the other terms leave, and cycle until nothing changes.

<figure class="algo" data-fig="backfit" data-intro="Backfitting for an additive model with three terms. Each step smooths what the other terms have not explained.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Backfitting</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>y, predictors X₁ … X<sub>p</sub>, a smoother 𝒮ⱼ for each</div>
<ol class="algo-lines">
<li data-s="0" data-note="Start from the constant fit. Each fⱼ is centred to have mean zero so that β₀ stays identifiable.">β₀ ← ȳ ;  fⱼ ← 0 for all j</li>
<li data-s="1" data-note="The partial residual for term 1 is what the other terms leave unexplained. Smoothing it against X₁ updates f₁.">repeat: for j = 1 … p:</li>
<li class="i1" data-s="1" data-note="Partial residual: remove the intercept and every other term.">rᵢ ← yᵢ − β₀ − Σ<sub>k≠j</sub> f<sub>k</sub>(x<sub>ik</sub>)</li>
<li class="i1" data-s="2" data-note="Any smoother works: spline, loess, step function, even a linear fit (which makes that term ordinary least squares).">fⱼ ← 𝒮ⱼ[ r against Xⱼ ] ;  fⱼ ← fⱼ − mean(fⱼ)</li>
<li data-s="4" data-note="Converges for linear smoothers; slowly if predictors are strongly correlated. A GAM with only basis-expansion terms needs no backfitting — it is a single least-squares fit.">until the fⱼ stop changing</li>
</ol>
<div class="algo-sig"><b>out</b>fitted additive functions f₁ … f<sub>p</sub></div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess
from ISLP import load_data
Wage = load_data('Wage')
y, age, year = Wage['wage'].to_numpy(), Wage['age'].to_numpy(float), Wage['year'].to_numpy(float)
b0, f_age, f_year = y.mean(), np.zeros(len(y)), np.zeros(len(y))
smooth = lambda r, x, frac: lowess(r, x, frac=frac, return_sorted=False)
for sweep in range(1, 9):
    old = f_age.copy()
    f_age = smooth(y - b0 - f_year, age, 0.4); f_age -= f_age.mean()
    f_year = smooth(y - b0 - f_age, year, 0.8); f_year -= f_year.mean()
    change = np.abs(f_age - old).max()
    if sweep in (1, 2, 4, 8):
        print(f"sweep {sweep}: max change in f_age = {change:.4f}   residual MSE = {((y - b0 - f_age - f_year) ** 2).mean():.2f}")
print(f"f_year rises {f_year[year == 2009].mean() - f_year[year == 2003].mean():.2f} from 2003 to 2009, holding age fixed")
```

```text
sweep 1: max change in f_age = 41.4684   residual MSE = 1587.47
sweep 2: max change in f_age = 0.2982   residual MSE = 1587.30
sweep 4: max change in f_age = 0.0000   residual MSE = 1587.30
sweep 8: max change in f_age = 0.0000   residual MSE = 1587.30
f_year rises 7.14 from 2003 to 2009, holding age fixed
```

Backfitting with two loess smoothers converges within four sweeps here: after the first pass f_age barely moves. The year effect — about 7 thousand dollars over six years, holding age fixed — matches the linear year term above, a useful consistency check between two very different fitting methods.

GAMs extend to classification exactly as linear models do: a logistic GAM puts the smooth terms on the log-odds scale. Their limitation is the one in the name: **additivity**. Interactions are missed unless added by hand as low-dimensional terms $$f_{jk}(X_j, X_k)$$ — the bridge to the fully flexible tree ensembles of Chapter 8, and boosting with depth-1 trees is itself a way to fit a GAM.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Explainable boosting machines (Lou, Caruana and colleagues) fit GAMs with boosted shallow trees and add a few pairwise interactions, often matching black-box accuracy on tabular data. If an additive model with a handful of interaction terms is nearly as accurate as a forest, what is left for the forest to do — and how would you find out for your data?</p>
</div>

## Key Takeaways

- Polynomials, step functions and splines are basis expansions: fixed functions of X fitted by least squares, with all of Chapter 3’s inference intact.
- High-degree polynomials are unstable at the edges; step functions are local but jumpy.
- Cubic splines join cubics smoothly at K knots (K + 4 df); natural splines are linear beyond the boundary knots and steadier there.
- Smoothing splines put a knot everywhere and penalize roughness with λ; effective df = tr(S_λ), and LOOCV is one fit.
- Local regression fits weighted lines in sliding neighbourhoods; its span controls smoothness.
- GAMs add smooth functions of each predictor; they are fitted by least squares (splines) or backfitting (other smoothers), and miss interactions unless added.

## Check Yourself

<details class="check"><summary>A cubic spline has K knots. Why does it have K + 4 degrees of freedom rather than 4(K + 1)?</summary>
<p>Each of the K + 1 cubic pieces has 4 coefficients, but at each knot three constraints (continuity of the function and its first two derivatives) remove three: 4(K + 1) − 3K = K + 4.</p></details>
<details class="check"><summary>Why is a natural spline preferred to a cubic spline for a predictor with sparse data at the extremes?</summary>
<p>Beyond the outermost knots a cubic spline is an unconstrained cubic fitted to few points — high variance and wild extrapolation. The natural spline forces a line there, reducing variance at the boundaries and freeing degrees of freedom for interior knots.</p></details>
<details class="check"><summary>What happens to a smoothing spline as λ → 0 and as λ → ∞?</summary>
<p>λ → 0: the penalty vanishes and the spline interpolates the data (df → n). λ → ∞: any curvature is infinitely costly, so g″ = 0 and the fit is the least-squares line (df = 2).</p></details>
<details class="check"><summary>Why can a GAM with only spline terms be fitted without backfitting?</summary>
<p>Spline terms are basis expansions, so the whole model is linear in its coefficients — a single least-squares (or IRLS) fit on the combined basis. Backfitting is needed for smoothers that are not basis expansions, such as loess or smoothing splines with their own λ.</p></details>
<details class="check"><summary>A GAM finds that wage rises with age until about 45, then falls. Does that mean an individual’s wage falls after 45?</summary>
<p>No: it describes the cross-section of different men of different ages in the same years, holding year and education fixed. A falling curve may reflect cohort differences rather than individual careers — an interpretation question no smoother can settle.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 7 structure; Wage example |
| A Practical Guide to Splines | de Boor, 1978 | [doi:10.1007/978-1-4612-6333-3](https://doi.org/10.1007/978-1-4612-6333-3) | B-splines, regression splines |
| Smoothing by Spline Functions | Reinsch, 1967 | [doi:10.1007/BF02162161](https://doi.org/10.1007/BF02162161) | Smoothing splines |
| Robust Locally Weighted Regression and Smoothing Scatterplots | Cleveland, 1979 | [doi:10.1080/01621459.1979.10481038](https://doi.org/10.1080/01621459.1979.10481038) | Loess |
| Generalized Additive Models | Hastie & Tibshirani, 1986 | [doi:10.1214/ss/1177013604](https://doi.org/10.1214/ss/1177013604) | GAMs, backfitting |
| Generalized Additive Models: An Introduction with R (2nd ed.) | Wood, 2017 | [doi:10.1201/9781315370279](https://doi.org/10.1201/9781315370279) | Penalized regression splines in practice |

---

**Next:** [Chapter 8 — Tree-Based Methods](08_tree_based_methods.md) — non-linearity and interactions found automatically, one split at a time, and the ensembles that make trees accurate.

[← Back to Contents](./README.md)
