---
title: "Classification"
description: "Predicting a category: why not linear regression, logistic regression fitted by maximum likelihood, confounding, multinomial logistic, generative classifiers (LDA, QDA, naive Bayes), confusion matrices, sensitivity and specificity, thresholds and ROC curves, how the methods compare, and generalized linear models with Poisson regression for counts."
islp: "Ch 4"
concepts: [logit, mle, confound, multinom, lda, qda, nbayes, confmat, roc, thresh, gendisc, poisson, glm]
related:
  - { id: metrics, why: "Precision, recall, F1, log-loss and calibration beyond the confusion matrix." }
  - { id: math, why: "Bayes’ theorem, the multivariate normal and Newton’s method." }
  - { id: evals, why: "Choosing and reading classification metrics in practice." }
---

[← Back to Contents](./README.md)

# Classification

> **The one-sentence version:** Classifiers estimate the probability of each class and then decide — logistic regression models those probabilities directly, discriminant analysis and naive Bayes model how the predictors look within each class and invert with Bayes’ theorem — and judging them takes more than an error rate, because the two kinds of mistake rarely cost the same.

A response that is a category — default or not, which of three tumour types, which brand — calls for different tools. Most classifiers work in two steps: estimate $$\Pr(Y = k \mid X = x)$$ for each class, then turn those probabilities into a decision. This chapter covers the two great families of probability estimators, the vocabulary for judging the decision, and the framework — generalized linear models — that also handles counts.

The running example is the Default data: whether each of 10 000 credit-card customers defaulted, with their monthly balance, income and student status. Only 333 defaulted (3.3 %).

## Why not linear regression?

With a binary response coded 0/1, least squares does estimate $$\Pr(Y = 1 \mid X)$$ — but crudely. A straight line must eventually leave the interval [0, 1], so some predicted probabilities are negative or exceed one. With more than two classes, coding them 1, 2, 3 imposes an order and equal spacing that usually do not exist: a different coding gives a different fit and different predictions.

<figure class="plate"><div class="fig" data-fig="sigmoid"></div><figcaption>Default against balance (ticks at 0 and 1). Left: least squares on the 0/1 response predicts negative probabilities for small balances. Right: the logistic function stays between 0 and 1.</figcaption></figure>

## Logistic regression

<details class="walk" id="walk-logistic" data-walk="ml/logistic"><summary>Logistic regression: one step of learning a probability</summary></details>

{% include spec.html id="logit" %}

Logistic regression models the probability with the logistic function, which maps any real number into (0, 1):

<div class="eqbox"><span class="ek">The logistic model</span>

$$p(X) = \Pr(Y = 1 \mid X) = \frac{e^{\beta_0 + \beta_1 X}}{1 + e^{\beta_0 + \beta_1 X}} \quad\Longleftrightarrow\quad \log\frac{p(X)}{1 - p(X)} = \beta_0 + \beta_1 X.$$

<p>The left side of the second form is the log-odds or logit. Increasing X by one unit adds β₁ to the log-odds — multiplies the odds by e^β₁ — but changes the probability by an amount that depends on where you start.</p></div>

{% include spec.html id="mle" %}

There is no closed form for the coefficients. They are chosen by **maximum likelihood**: the values that make the observed pattern of defaults and non-defaults most probable,

$$\ell(\beta_0, \beta_1) = \prod_{i:\,y_i = 1} p(x_i) \prod_{i':\,y_{i'} = 0} \big(1 - p(x_{i'})\big).$$

The log-likelihood is concave, and Newton’s method — which for this model is a sequence of weighted least-squares fits, **iteratively reweighted least squares** — finds the maximum in a handful of steps.

<figure class="algo" data-fig="irls" data-intro="Newton–Raphson for logistic regression: each step solves a weighted least-squares problem whose weights are the current p(1 − p). The log-likelihood rises at every step.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Iteratively reweighted least squares (IRLS)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>X (n × (p+1), with a column of ones), y ∈ {0, 1}ⁿ</div>
<ol class="algo-lines">
<li data-s="0" data-note="Starting at zero gives p̂ = 0.5 for everyone: a flat curve. Any start works for this concave problem.">β ← 0</li>
<li data-s="1" data-note="Current fitted probabilities.">repeat: pᵢ ← 1 / (1 + exp(−xᵢᵀβ))</li>
<li class="i1" data-s="1" data-note="Weights pᵢ(1 − pᵢ) are largest for observations near 0.5 — the uncertain ones carry the most information about the boundary.">W ← diag(pᵢ(1 − pᵢ))</li>
<li class="i1" data-s="2" data-note="Gradient of the log-likelihood is Xᵀ(y − p); its Hessian is −XᵀWX. A Newton step solves the 2×2 (here) linear system.">β ← β + (XᵀWX)⁻¹ Xᵀ(y − p)</li>
<li class="i1" data-s="3" data-note="Equivalently: regress the working response z = Xβ + W⁻¹(y − p) on X with weights W — hence ‘reweighted least squares’.">⟺ weighted least squares of z on X</li>
<li data-s="5" data-note="Convergence is quadratic near the optimum: five or six steps usually reach machine precision. The inverse Hessian at the end gives the standard errors.">until β stops changing ;  SE(β̂) ← √diag((XᵀWX)⁻¹)</li>
</ol>
<div class="algo-sig"><b>out</b>maximum-likelihood β̂ and its standard errors</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
import statsmodels.formula.api as smf
from ISLP import load_data
Default = load_data('Default')
Default['y'] = (Default['default'] == 'Yes').astype(int)
fit = smf.logit('y ~ balance', data=Default).fit(disp=0)
b0, b1 = fit.params
print(f"b0 = {b0:.4f} (SE {fit.bse.iloc[0]:.4f}),  b1 = {b1:.5f} (SE {fit.bse.iloc[1]:.5f}),  z = {fit.tvalues.iloc[1]:.1f}")
for bal in [1000, 1500, 2000]:
    print(f"balance ${bal}: Pr(default) = {1 / (1 + np.exp(-(b0 + b1 * bal))):.4f}")
print(f"each extra $100 of balance multiplies the odds of default by {np.exp(100 * b1):.3f}")
```

```text
b0 = -10.6513 (SE 0.3612),  b1 = 0.00550 (SE 0.00022),  z = 25.0
balance $1000: Pr(default) = 0.0058
balance $1500: Pr(default) = 0.0829
balance $2000: Pr(default) = 0.5858
each extra $100 of balance multiplies the odds of default by 1.733
```

The same $500 increase in balance raises the probability of default by about 8 points between $1000 and $1500 and by about 50 points between $1500 and $2000 — the logistic curve is steepest in the middle. The odds ratio per $100, 1.73, is the same everywhere.

<div class="lab" data-lab="logistic" id="lab-logistic"><noscript>Interactive logistic regression lab: set the coefficients by hand or fit them by Newton’s method, and compare with a least-squares line.</noscript></div>

## Several predictors, and confounding

{% include spec.html id="confound" %}

Multiple logistic regression puts any number of predictors on the log-odds scale, $$\log\frac{p(X)}{1 - p(X)} = \beta_0 + \beta_1 X_1 + \cdots + \beta_p X_p$$, and each coefficient is a change in log-odds holding the others fixed. Holding the others fixed can reverse a conclusion:

```python
import statsmodels.formula.api as smf
from ISLP import load_data
Default = load_data('Default')
Default['y'] = (Default['default'] == 'Yes').astype(int)
alone = smf.logit('y ~ student', data=Default).fit(disp=0)
both = smf.logit('y ~ balance + income + student', data=Default).fit(disp=0)
print(f"student coefficient alone       : {alone.params['student[T.Yes]']:+.4f}  (p = {alone.pvalues['student[T.Yes]']:.4f})")
print(f"student coefficient with balance: {both.params['student[T.Yes]']:+.4f}  (p = {both.pvalues['student[T.Yes]']:.4f})")
print(Default.groupby('student')[['balance', 'y']].mean().round(3).rename(columns={'y': 'default rate'}).to_string())
```

```text
student coefficient alone       : +0.4049  (p = 0.0004)
student coefficient with balance: -0.6468  (p = 0.0062)
         balance  default rate
student                       
No       771.770         0.029
Yes      987.818         0.043
```

On their own, students default *more* often (4.3 % against 2.9 %). At any given balance they default *less* often. Both statements are true: students carry larger balances, and balance drives default. A credit-card company deciding whether to lend to a student with no other information should use the first; one that knows the balance should use the second. This is **confounding**, and it is why “holding the others fixed” is not a technicality.

## More than two classes

{% include spec.html id="multinom" %}

With $$K$$ classes, multinomial logistic regression gives each class its own linear score and turns the scores into probabilities with the **softmax**:

$$\Pr(Y = k \mid X = x) = \frac{e^{\beta_{k0} + \beta_k^\top x}}{\sum_{l=1}^K e^{\beta_{l0} + \beta_l^\top x}}.$$

Only differences between classes are identified: adding the same vector to every $$\beta_k$$ changes nothing. Statistics software fixes one class as the baseline (its coefficients are zero); machine-learning software keeps all $$K$$ and adds a penalty. Either way, the log-odds between classes $$k$$ and $$k'$$ is linear in $$x$$ with coefficients $$\beta_k - \beta_{k'}$$. The same softmax is the output layer of every classification network (Chapter 10).

## Generative models: discriminant analysis and naive Bayes

<details class="walk" id="walk-bayes" data-walk="ml/bayes"><summary>Bayes: how one piece of evidence changes a belief</summary></details>

{% include spec.html id="gendisc" %}

Logistic regression models $$\Pr(Y \mid X)$$ directly. The alternative is to model the distribution of the predictors within each class, $$f_k(x)$$, and the prior probability of each class, $$\pi_k$$, and then flip them with **Bayes’ theorem**:

<div class="eqbox"><span class="ek">Bayes’ theorem for classification</span>

$$\Pr(Y = k \mid X = x) = \frac{\pi_k f_k(x)}{\sum_{l=1}^K \pi_l f_l(x)}.$$

<p>Estimate πₖ by the class proportions; the methods differ in what they assume about fₖ.</p></div>

{% include spec.html id="lda" %}

**Linear discriminant analysis** assumes each $$f_k$$ is a multivariate normal density with its own mean $$\mu_k$$ and a covariance matrix $$\Sigma$$ shared by all classes. Taking logs, the class with the largest posterior is the one with the largest **discriminant function**

$$\delta_k(x) = x^\top\Sigma^{-1}\mu_k - \tfrac12\mu_k^\top\Sigma^{-1}\mu_k + \log\pi_k,$$

which is linear in $$x$$. With one predictor and equal priors, the boundary is simply the midpoint between the two class means.

<figure class="plate"><div class="fig" data-fig="lda1d"></div><figcaption>LDA with one predictor. Solid: the two class densities; the boundary for equal priors is halfway between the means. Dashed: densities weighted by unequal priors (π₂ = 0.7); the boundary moves toward the rarer class.</figcaption></figure>

{% include spec.html id="qda" %}

**Quadratic discriminant analysis** lets each class have its own covariance $$\Sigma_k$$. The $$x^\top\Sigma_k^{-1}x$$ term no longer cancels, so the discriminants are quadratic and the boundaries curve. The price is $$Kp(p+1)/2$$ covariance parameters instead of $$p(p+1)/2$$ — with 50 predictors and 3 classes, 3825 instead of 1275.

<div class="lab" data-lab="discrim" id="lab-discrim"><noscript>Interactive LDA vs QDA lab with equal and unequal class covariances.</noscript></div>

{% include spec.html id="nbayes" %}

**Naive Bayes** makes a different simplification: within each class, the predictors are independent, so $$f_k(x)$$ is a product of $$p$$ one-dimensional densities. Each can be a normal, a kernel density estimate or, for a qualitative predictor, a table of proportions. The assumption is almost never true, but it removes all covariance parameters: the bias it adds is often smaller than the variance it saves, especially when $$p$$ is large relative to $$n$$.

## Judging a classifier

<details class="walk" id="walk-confusion" data-walk="ml/confusion"><summary>From four counts to every classification score</summary></details>

<details class="walk" id="walk-roc" data-walk="ml/roc"><summary>ROC and AUC: grade the ranking, not the threshold</summary></details>

{% include spec.html id="confmat" %}

An overall error rate hides what matters. LDA on Default with balance and student status:

```python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from ISLP import load_data
Default = load_data('Default')
X = np.column_stack([Default['balance'], Default['student'] == 'Yes'])
y = (Default['default'] == 'Yes').to_numpy().astype(int)
p = LinearDiscriminantAnalysis().fit(X, y).predict_proba(X)[:, 1]
print(f"always predicting 'no default' would be wrong {y.mean():.2%} of the time")
for t in [0.5, 0.2]:
    yhat = (p > t).astype(int)
    tp, fn = ((yhat == 1) & (y == 1)).sum(), ((yhat == 0) & (y == 1)).sum()
    fp, tn = ((yhat == 1) & (y == 0)).sum(), ((yhat == 0) & (y == 0)).sum()
    print(f"threshold {t}: error {(yhat != y).mean():.2%} | TP {tp:3d} FN {fn:3d} FP {fp:3d} TN {tn:4d} | "
          f"sensitivity {tp / (tp + fn):.3f}, specificity {tn / (tn + fp):.3f}")
```

```text
always predicting 'no default' would be wrong 3.33% of the time
threshold 0.5: error 2.75% | TP  81 FN 252 FP  23 TN 9644 | sensitivity 0.243, specificity 0.998
threshold 0.2: error 3.74% | TP 195 FN 138 FP 236 TN 9431 | sensitivity 0.586, specificity 0.976
```

A training error of 2.75 % sounds excellent until you notice that the trivial rule “nobody defaults” scores 3.33 %, and that LDA catches only 81 of the 333 defaulters — a **sensitivity** of 24 %. It is very good at the class that does not matter (**specificity** 99.8 %). The **confusion matrix** — predicted class against true class — is the minimum report for any classifier.

{% include spec.html id="thresh" %}

Lowering the threshold from 0.5 to 0.2 catches 195 defaulters instead of 81, at the cost of 236 false alarms instead of 23. The total error rises, but if a missed default costs the bank ten times a false alarm, the lower threshold is much the better decision. The probabilities did not change; only the decision rule did. With costs $$c_{FN}$$ and $$c_{FP}$$, predict default when $$\hat p > c_{FP}/(c_{FP} + c_{FN})$$.

{% include spec.html id="roc" %}

The **ROC curve** plots the true-positive rate against the false-positive rate as the threshold sweeps from 1 to 0. A useless classifier follows the diagonal; a perfect one hugs the top-left corner. The **area under the curve** (AUC) summarises it in one threshold-free number: the probability that a randomly chosen positive gets a higher score than a randomly chosen negative.

<div class="lab" data-lab="roc" id="lab-roc"><noscript>Interactive ROC lab: two score distributions, a threshold, the confusion matrix and the ROC curve.</noscript></div>

```python
import numpy as np
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, roc_curve
from ISLP import load_data
Default = load_data('Default')
Default['y'] = (Default['default'] == 'Yes').astype(int)
for formula in ['y ~ income', 'y ~ student', 'y ~ balance', 'y ~ balance + student']:
    p = smf.logit(formula, data=Default).fit(disp=0).predict(Default)
    print(f"{formula:22s} AUC = {roc_auc_score(Default['y'], p):.3f}")
fpr, tpr, thr = roc_curve(Default['y'], smf.logit('y ~ balance + student', data=Default).fit(disp=0).predict(Default))
k = np.argmin(np.abs(fpr - 0.10))
print(f"at a 10% false-positive rate the model catches {tpr[k]:.1%} of defaulters (threshold {thr[k]:.3f})")
```

```text
y ~ income             AUC = 0.533
y ~ student            AUC = 0.545
y ~ balance            AUC = 0.948
y ~ balance + student  AUC = 0.950
at a 10% false-positive rate the model catches 84.4% of defaulters (threshold 0.050)
```

Income alone (AUC 0.53) and student status alone (0.55) are barely better than a coin; balance alone reaches 0.948 and student status adds almost nothing once balance is known. Reading off the curve at an operating point is often more useful than any single error rate: accepting false alarms on 10 % of good customers catches 84 % of defaulters, at a threshold of just 0.05.

## Comparing the methods

LDA and logistic regression both produce linear boundaries; they differ only in how the coefficients are estimated. LDA assumes Gaussian predictors and uses that assumption to gain efficiency; logistic regression conditions on $$X$$ and assumes nothing about its distribution. QDA and naive Bayes are generative methods with different trade-offs, and KNN is the fully non-parametric end of the range. A few rules of thumb survive most comparisons:

<div class="cards">
<div class="card c1"><span class="k">linear boundary</span><h4>LDA or logistic</h4><p>LDA if the predictors look Gaussian or n is small; logistic otherwise. They usually agree. LDA is stable when classes are well separated, where logistic coefficients can diverge.</p></div>
<div class="card c2"><span class="k">moderately curved</span><h4>QDA or naive Bayes</h4><p>QDA when classes have different spreads and there is enough data per class; naive Bayes when p is large or predictors are mixed types.</p></div>
<div class="card c5"><span class="k">very curved</span><h4>KNN (or Chapters 8–10)</h4><p>Non-parametric methods win when the boundary is far from linear and n is large relative to p — with K chosen by cross-validation.</p></div>
</div>

Stock-market direction is a good reminder that no method beats a signal that is not there:

```python
import statsmodels.formula.api as smf
from ISLP import load_data
S = load_data('Smarket')
S['up'] = (S['Direction'] == 'Up').astype(int)
train, test = S[S.Year < 2005], S[S.Year == 2005]
fit = smf.logit('up ~ Lag1 + Lag2', data=train).fit(disp=0)
pred = (fit.predict(test) > 0.5).astype(int)
print(f"test accuracy {(pred == test.up).mean():.3f};  'always Up' would score {test.up.mean():.3f}")
print(f"p-values of Lag1, Lag2 on 2001–04: {fit.pvalues['Lag1']:.2f}, {fit.pvalues['Lag2']:.2f}")
```

```text
test accuracy 0.560;  'always Up' would score 0.560
p-values of Lag1, Lag2 on 2001–04: 0.28, 0.39
```

Trained on 2001–2004 and tested on 2005, logistic regression on the two previous days’ returns gets 56.0 % right — exactly the score of always predicting “Up” in a year when the market rose on 56 % of days. Neither lag is significant. Efficient markets leave little for a classifier to find, and a test-set accuracy above 50 % means nothing until it is compared with the right baseline.

## Generalized linear models and Poisson regression

{% include spec.html id="poisson" %}

Bikeshare records the number of bike rentals in each hour of 2011–2012 in Washington, D.C. The response is a **count**: non-negative, often small, and more variable when its mean is larger. Least squares ignores all three facts. Poisson regression models the log of the mean,

$$Y \mid X \sim \mathrm{Poisson}\big(\lambda(X)\big), \qquad \log\lambda(X) = \beta_0 + \beta_1 X_1 + \cdots + \beta_p X_p,$$

so predictions are positive, effects are multiplicative, and the variance equals the mean.

```python
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from ISLP import load_data
Bike = load_data('Bikeshare')
formula = 'bikers ~ C(mnth) + C(hr) + workingday + temp + C(weathersit)'
ls = smf.ols(formula, data=Bike).fit()
po = smf.glm(formula, data=Bike, family=sm.families.Poisson()).fit()
print(f"least squares: {(ls.fittedvalues < 0).sum()} hours with a negative predicted count (min {ls.fittedvalues.min():.1f})")
print(f"Poisson      : min fitted count {po.fittedvalues.min():.2f}")
print(f"Poisson: a 'light rain/snow' hour has {np.exp(po.params['C(weathersit)[T.light rain/snow]']):.2f}x the riders of a clear hour")
print(f"Pearson chi² / df = {po.pearson_chi2 / po.df_resid:.1f}  (1 for a true Poisson; larger = overdispersion)")
```

```text
least squares: 833 hours with a negative predicted count (min -143.7)
Poisson      : min fitted count 1.20
Poisson: a 'light rain/snow' hour has 0.56x the riders of a clear hour
Pearson chi² / df = 25.6  (1 for a true Poisson; larger = overdispersion)
```

Least squares predicts a negative number of riders in 833 of the 8645 hours — as low as −144. The Poisson model cannot: its smallest fitted count is 1.2. Its coefficients read as multipliers — light rain or snow cuts ridership to 56 % of a clear hour, other things equal. But the variance of the counts is 26 times what a Poisson distribution allows (Pearson χ²/df = 25.6), so the Poisson standard errors are far too small; a quasi-Poisson or negative-binomial model keeps the same mean structure with honest uncertainty.

{% include spec.html id="glm" %}

Linear, logistic and Poisson regression are three members of one family. Each takes a response from an exponential-family distribution (Gaussian, Bernoulli, Poisson; also Gamma, negative binomial …), a **link function** $$\eta$$ that maps the mean to the real line (identity, logit, log), and a linear predictor:

$$\eta\big(\mathbb E[Y \mid X]\big) = \beta_0 + \beta_1 X_1 + \cdots + \beta_p X_p.$$

All are fitted by the same IRLS algorithm, compared by **deviance** (twice the log-likelihood gap to a saturated model), and tested with the same machinery. Choosing the family is choosing what kind of noise the response has.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Logistic regression and LDA fit the same linear form, and ISLP’s comparisons find each winning in different simulations. With modern compute, would you ever choose by assumption rather than by cross-validated performance — and is calibration (do 30 % predictions come true 30 % of the time?) a better tiebreaker than error rate?</p>
</div>

## Key Takeaways

- Linear regression on a 0/1 response predicts impossible probabilities; with several classes its coding is arbitrary.
- Logistic regression models log-odds linearly, is fitted by maximum likelihood (IRLS), and reports odds ratios with standard errors.
- Coefficients hold other predictors fixed: students default more overall but less at a given balance — confounding.
- LDA, QDA and naive Bayes model each class’s predictor distribution and invert with Bayes’ theorem; their assumptions trade bias for variance.
- Report a confusion matrix, sensitivity and specificity; choose the threshold from the costs of errors; compare classifiers by ROC/AUC.
- GLMs unify linear, logistic and Poisson regression through a family and a link; counts need Poisson (or overdispersed) models.

## Check Yourself

<details class="check"><summary>Logistic regression gives β₁ = 0.0055 for balance. By how much does a $100 increase change the probability of default?</summary>
<p>It depends on the starting balance — the effect on probability is not constant. What is constant is the effect on the odds: they are multiplied by e^0.55 ≈ 1.73. Near p = 0.5 a $100 increase adds about 14 percentage points; near p = 0.01 about half a point.</p></details>
<details class="check"><summary>LDA has a training error of 2.75 % on Default. Why is that unimpressive?</summary>
<p>The null classifier that always predicts “no default” has 3.33 % error, and LDA catches only 24 % of actual defaulters. With 3 % positives, error rate is dominated by the negatives; sensitivity and specificity tell the real story.</p></details>
<details class="check"><summary>When would you prefer QDA to LDA, and when LDA to QDA, even if the classes really do have different covariances?</summary>
<p>QDA when n per class is large relative to p², so its extra parameters are well estimated. LDA when n is small: the bias from assuming a common covariance is smaller than the variance of estimating K separate ones.</p></details>
<details class="check"><summary>Why is naive Bayes often competitive even though its independence assumption is false?</summary>
<p>Classification needs only the right ranking of class posteriors near the boundary, not accurate densities. Removing all covariance parameters cuts variance enormously; the bias from ignored correlation often matters less, especially with many predictors.</p></details>
<details class="check"><summary>The Poisson model of Bikeshare has Pearson χ²/df far above 1. What does that mean for its standard errors?</summary>
<p>The counts are overdispersed: their variance exceeds their mean, so the Poisson standard errors are too small. Inflate them (quasi-Poisson, multiply by √(χ²/df)) or fit a negative-binomial model.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 4 structure; Default, Smarket, Bikeshare |
| The Regression Analysis of Binary Sequences | Cox, 1958 | [doi:10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x) | Logistic regression |
| The Use of Multiple Measurements in Taxonomic Problems | Fisher, 1936 | [doi:10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x) | Linear discriminant analysis |
| Generalized Linear Models | Nelder & Wedderburn, 1972 | [doi:10.2307/2344614](https://doi.org/10.2307/2344614) | GLMs, IRLS, deviance |
| On Discriminative vs. Generative Classifiers | Ng & Jordan, 2001 | [NeurIPS](https://papers.nips.cc/paper/2020-on-discriminative-vs-generative-classifiers-a-comparison-of-logistic-regression-and-naive-bayes) | When generative models win |
| The Meaning and Use of the Area under a ROC Curve | Hanley & McNeil, 1982 | [doi:10.1148/radiology.143.1.7063747](https://doi.org/10.1148/radiology.143.1.7063747) | AUC as a ranking probability |

---

**Next:** [Chapter 5 — Resampling Methods](05_resampling.md) — estimating test error and uncertainty by refitting the model on parts of the data.

[← Back to Contents](./README.md)
