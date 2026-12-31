---
title: "Survival Analysis & Censored Data"
description: "When the response is a time to an event and some times are only known to exceed the follow-up: censoring and its assumptions, the Kaplan–Meier estimator, the log-rank test, hazard functions, Cox proportional hazards and its partial likelihood, penalized Cox models, the C-index, checking proportional hazards, and survival trees — on the BrainCancer and Publication data."
islp: "Ch 11"
concepts: [censor, km, logrank, hazard, cox, coxpen, cindex, phcheck, survtree]
related:
  - { id: math, why: "Hazards, survival functions and the product-limit idea in probability terms." }
  - { id: metrics, why: "Concordance and other ranking metrics." }
---

[← Back to Contents](./README.md)

# Survival Analysis & Censored Data

> **The one-sentence version:** When the response is the time until an event and some subjects leave the study before it happens, their incomplete times are information, not missing data — the Kaplan–Meier curve and the log-rank test use them to describe and compare survival, and the Cox model regresses the hazard on covariates without ever specifying how risk changes with time.

A clinical trial follows 88 patients after treatment for a brain tumour. When the study closes, 35 have died; the other 53 are alive, and for them we know only that they survived *at least* as long as they were followed. Dropping those 53 would discard most of the data and bias the result toward early deaths; treating their follow-up time as their survival time would bias it the other way. **Survival analysis** handles such **censored** responses correctly. The ideas reach far beyond medicine: time until a customer cancels, a machine fails, a loan defaults, or a paper is published.

## Survival and censoring times

{% include spec.html id="censor" %}

For each subject there is a true **survival time** $$T$$ and a **censoring time** $$C$$ — when they drop out, are lost to follow-up, or the study ends. We observe whichever comes first, and which one it was:

<div class="eqbox"><span class="ek">The observed data</span>

$$Y = \min(T, C), \qquad \delta = \begin{cases}1 & \text{if } T \le C \text{ (event observed)}\\ 0 & \text{if } T > C \text{ (censored)}.\end{cases}$$

<p>The data are n triples (yᵢ, δᵢ, xᵢ). Everything in this chapter assumes censoring is independent of the survival time given the covariates — non-informative.</p></div>

<figure class="plate"><div class="fig" data-fig="censoring"></div><figcaption>Seven patients entering a study at different times. Some die during follow-up (●); others are alive when the study ends or when they leave it (×). For the censored ones we know only that T exceeds the time we watched them.</figcaption></figure>

The independence assumption matters. If sicker patients drop out because they are too ill to attend, the patients who remain are healthier than the population, and survival will be overestimated. No method can detect this from the data; it must be argued from how the data were collected.

```python
import numpy as np
from ISLP import load_data
B = load_data('BrainCancer')
print(f"{len(B)} patients, {B.status.sum()} deaths observed, {(B.status == 0).sum()} censored")
print(f"mean of observed times, deaths only    : {B.time[B.status == 1].mean():5.1f} months  (drops the censored: too pessimistic)")
print(f"mean of observed times, all as deaths  : {B.time.mean():5.1f} months  (censoring times as deaths: still too pessimistic)")
print(f"longest follow-up {B.time.max():.1f} months; {(B.time[B.status == 0] > 40).sum()} censored patients were followed beyond 40 months")
```

```text
88 patients, 35 deaths observed, 53 censored
mean of observed times, deaths only    :  17.6 months  (drops the censored: too pessimistic)
mean of observed times, all as deaths  :  27.5 months  (censoring times as deaths: still too pessimistic)
longest follow-up 82.6 months; 20 censored patients were followed beyond 40 months
```

Sixty per cent of the patients are censored, many after long follow-up — exactly the patients who did best. Averaging only the observed deaths gives 17.6 months; averaging every time as if it were a death gives 27.5. Both are biased downward, and neither is an estimate of anything well defined. The survival curve is.

## The Kaplan–Meier survival curve

<details class="walk" id="walk-km" data-walk="ml/km"><summary>Kaplan–Meier: survival when some leave the study</summary></details>

{% include spec.html id="km" %}

The **survival function** $$S(t) = \Pr(T > t)$$ is the probability of surviving beyond time $$t$$. Order the distinct death times $$d_1 < d_2 < \cdots < d_K$$; let $$q_k$$ be the number of deaths at $$d_k$$ and $$r_k$$ the number **at risk** — alive and still in the study — just before it. Surviving past $$d_k$$ requires surviving each earlier death time, so by the law of total probability

<div class="eqbox"><span class="ek">Kaplan–Meier estimator</span>

$$\hat S(d_k) = \prod_{j=1}^k\frac{r_j - q_j}{r_j}.$$

<p>A censored subject counts in the risk set up to their censoring time and then leaves it, without causing a step. Ŝ is a step function, flat between death times.</p></div>

<figure class="algo" data-fig="km" data-intro="Kaplan–Meier on eight patients: the curve steps down at each death by the fraction of the risk set that died; censored patients (×) shrink the risk set without a step.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Kaplan–Meier product-limit estimate</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>observed times yᵢ and event indicators δᵢ</div>
<ol class="algo-lines">
<li data-s="0" data-note="Sort by time. At tied times, deaths are processed before censorings: a patient censored at the same time as a death is considered at risk for it.">sort subjects by yᵢ ;  Ŝ ← 1 ;  r ← n</li>
<li data-s="1" data-note="At each distinct time: q deaths among r at risk. The conditional probability of surviving this time is (r − q)/r.">for each distinct death time d<sub>k</sub>:  Ŝ ← Ŝ · (r<sub>k</sub> − q<sub>k</sub>) / r<sub>k</sub></li>
<li class="i1" data-s="2" data-note="The risk set shrinks by the deaths and by anyone censored since the last death.">r ← r − q<sub>k</sub> − (censored before d<sub>k+1</sub>)</li>
<li data-s="4" data-note="The curve is flat between deaths and undefined beyond the last observed time if that was a censoring. Greenwood’s formula gives its standard error.">repeat to the last time</li>
<li data-s="5" data-note="The estimated median survival is the first time Ŝ falls to 0.5 or below.">median ← min{t : Ŝ(t) ≤ 0.5}</li>
</ol>
<div class="algo-sig"><b>out</b>Ŝ(t), a step function, with Greenwood standard errors</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from statsmodels.duration.survfunc import SurvfuncRight
from ISLP import load_data
B = load_data('BrainCancer')
def km(t, d):
    t, d = np.asarray(t), np.asarray(d)
    S, out = 1.0, []
    for u in np.unique(t[d == 1]):
        r, q = (t >= u).sum(), ((t == u) & (d == 1)).sum()
        S *= (r - q) / r; out.append((u, S))
    return out
mine = km(B.time, B.status)
sm = SurvfuncRight(B.time, B.status)
print("by hand    :", [round(float(s), 4) for u, s in mine[:4]], "at months", [round(float(u), 2) for u, s in mine[:4]])
print("statsmodels:", sm.surv_prob[:4].round(4).tolist())
for sex in ['Female', 'Male']:
    g = B[B.sex == sex]; f = SurvfuncRight(g.time, g.status)
    at = lambda t: f.surv_prob[f.surv_times <= t][-1] if (f.surv_times <= t).any() else 1.0
    print(f"{sex:6s} (n = {len(g)}): S(20) = {at(20):.3f}, S(40) = {at(40):.3f}, S(60) = {at(60):.3f}")
```

```text
by hand    : [0.9886, 0.9771, 0.9654, 0.9536] at months [0.07, 1.41, 3.38, 4.16]
statsmodels: [0.9886, 0.9771, 0.9654, 0.9536]
Female (n = 45): S(20) = 0.777, S(40) = 0.655, S(60) = 0.454
Male   (n = 43): S(20) = 0.649, S(40) = 0.451, S(60) = 0.451
```

The hand-written product-limit estimate matches statsmodels exactly. By sex, women’s estimated survival is higher at 20 and 40 months (0.78 and 0.66 against 0.65 and 0.45), and the curves meet again by 60 months — where only a handful of patients remain at risk and the estimates are very uncertain.

<div class="lab" data-lab="survival" id="lab-survival"><noscript>Interactive survival lab: simulate two groups with a hazard ratio and censoring, and compare Kaplan–Meier curves with the truth and the log-rank test.</noscript></div>

## The log-rank test

{% include spec.html id="logrank" %}

Do men and women survive differently? Comparing mean survival times is wrong with censored data. The **log-rank test** works at each death time instead: given the $$r_{1k}$$ at risk in group 1, the $$r_k$$ at risk overall and the $$q_k$$ deaths, the number of group-1 deaths would, under $$H_0$$ of no difference, follow a hypergeometric distribution with mean $$\mu_k = q_k r_{1k}/r_k$$. Summing observed minus expected over all death times and standardizing gives

$$W = \frac{\sum_{k=1}^K\big(q_{1k} - \mu_k\big)}{\sqrt{\sum_{k=1}^K\mathrm{Var}(q_{1k})}}, \qquad \mathrm{Var}(q_{1k}) = \frac{q_k(r_{1k}/r_k)(1 - r_{1k}/r_k)(r_k - q_k)}{r_k - 1},$$

approximately standard normal under $$H_0$$.

```python
import numpy as np
from statsmodels.duration.survfunc import survdiff
from ISLP import load_data
B = load_data('BrainCancer')
t, d, g = B.time.to_numpy(), B.status.to_numpy(), (B.sex == 'Male').to_numpy()
num = var = 0.0
for u in np.unique(t[d == 1]):
    r, r1 = (t >= u).sum(), ((t >= u) & g).sum()
    q, q1 = ((t == u) & (d == 1)).sum(), ((t == u) & (d == 1) & g).sum()
    num += q1 - q * r1 / r
    if r > 1: var += q * (r1 / r) * (1 - r1 / r) * (r - q) / (r - 1)
W = num / np.sqrt(var)
chi2, p = survdiff(t, d, B.sex)
print(f"by hand: W = {W:.3f}, W² = {W ** 2:.3f}     statsmodels: chi² = {chi2:.3f}, p = {p:.3f}")
```

```text
by hand: W = 1.200, W² = 1.440     statsmodels: chi² = 1.440, p = 0.230
```

The hand computation reproduces statsmodels’ χ² = W² exactly. A p-value of 0.23 means the difference between the sexes could easily be chance with 35 deaths — the visible gap in the curves is not evidence.

## Hazards and the Cox proportional hazards model

{% include spec.html id="hazard" %}

To regress survival on covariates, model the **hazard function** — the death rate at time $$t$$ among those still alive:

$$h(t) = \lim_{\Delta t \to 0}\frac{\Pr(t < T \le t + \Delta t \mid T > t)}{\Delta t} = \frac{f(t)}{S(t)}.$$

The hazard, the density $$f$$ and the survival function $$S$$ each determine the others: $$S(t) = \exp\big(-\int_0^t h(u)\,du\big)$$. A hazard can rise (ageing machines), fall (risk just after surgery) or do both; it is the natural object to make depend on covariates.

{% include spec.html id="cox" %}

The **proportional hazards** assumption is that covariates multiply a common, unspecified **baseline hazard** $$h_0(t)$$:

<div class="eqbox"><span class="ek">Cox proportional hazards</span>

$$h(t \mid x_i) = h_0(t)\exp\Big(\sum_{j=1}^p x_{ij}\beta_j\Big).$$

<p>A one-unit increase in xⱼ multiplies the hazard by e^βⱼ — at every time t. There is no intercept: it is absorbed into h₀(t), which can have any shape.</p></div>

<figure class="plate"><div class="fig" data-fig="hazards"></div><figcaption>Proportional hazards. Left: a baseline hazard that falls then rises, and the same hazard multiplied by e^β = 2.2 at every time. Right: the implied survival curves, which never cross.</figcaption></figure>

Cox’s insight was that β can be estimated without knowing $$h_0$$. At the $$i$$th death time, the probability that it was subject $$i$$ who died, given that someone in the risk set did, is

$$\frac{h_0(y_i)\exp(x_i^\top\beta)}{\sum_{i':\,y_{i'} \ge y_i}h_0(y_i)\exp(x_{i'}^\top\beta)} = \frac{\exp(x_i^\top\beta)}{\sum_{i':\,y_{i'} \ge y_i}\exp(x_{i'}^\top\beta)},$$

and $$h_0$$ cancels. The product over all deaths is the **partial likelihood**, maximised by Newton’s method much like logistic regression; its curvature gives standard errors and the usual Wald, score and likelihood-ratio tests. With one binary covariate, the score test *is* the log-rank test.

```python
import numpy as np
from statsmodels.duration.hazard_regression import PHReg
from ISLP import load_data
B = load_data('BrainCancer').dropna()
fit = PHReg.from_formula('time ~ sex + diagnosis + loc + ki + gtv + stereo', B, status=B.status).fit()
for name, b, se, p in zip(fit.model.exog_names, fit.params, fit.bse, fit.pvalues):
    print(f"{name:24s} hazard ratio {np.exp(b):6.3f}   95% CI [{np.exp(b - 1.96 * se):5.3f}, {np.exp(b + 1.96 * se):6.3f}]   p = {p:.4f}")
```

```text
sex[T.Male]              hazard ratio  1.202   95% CI [0.593,  2.435]   p = 0.6101
diagnosis[T.LG glioma]   hazard ratio  0.290   95% CI [0.093,  0.902]   p = 0.0325
diagnosis[T.Meningioma]  hazard ratio  0.116   95% CI [0.048,  0.280]   p = 0.0000
diagnosis[T.Other]       hazard ratio  0.281   95% CI [0.084,  0.943]   p = 0.0399
loc[T.Supratentorial]    hazard ratio  1.555   95% CI [0.391,  6.174]   p = 0.5307
stereo[T.SRT]            hazard ratio  1.195   95% CI [0.367,  3.884]   p = 0.7676
ki                       hazard ratio  0.947   95% CI [0.913,  0.981]   p = 0.0027
gtv                      hazard ratio  1.035   95% CI [0.991,  1.081]   p = 0.1247
```

Adjusting for everything at once, the type of tumour dominates: a meningioma carries about one-ninth the hazard of a high-grade glioma, low-grade gliomas and other types about 0.3. Each extra point on the Karnofsky performance index lowers the hazard by about 5 % (0.947), so 10 points lowers it by about 42 %. Sex, once diagnosis and functional status are accounted for, has a hazard ratio of 1.2 with an interval from 0.6 to 2.4 — no evidence either way.

## Checking proportional hazards; time-dependent covariates

{% include spec.html id="phcheck" %}

Proportional hazards is a strong assumption. Two checks are standard. Plot $$\log(-\log\hat S(t))$$ for each group: under proportional hazards the curves are parallel, separated by β. And test whether the **Schoenfeld residuals** — for each death, the covariate of the subject who died minus its risk-set-weighted average — trend with time: a trend means the covariate’s effect changes over follow-up.

```python
import numpy as np
from scipy.stats import spearmanr
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight
from ISLP import load_data
B = load_data('BrainCancer').dropna()
curves = {s: SurvfuncRight(B.time[B.sex == s], B.status[B.sex == s]) for s in ['Female', 'Male']}
loglog = lambda f, t: np.log(-np.log(f.surv_prob[f.surv_times <= t][-1]))
print("log(-log S): male minus female at 10, 20, 30 months:", [round(float(loglog(curves['Male'], t) - loglog(curves['Female'], t)), 2) for t in (10, 20, 30)])
fit = PHReg.from_formula('time ~ sex + diagnosis + ki', B, status=B.status).fit()
sch = fit.schoenfeld_residuals
times = B.time.to_numpy()[B.status.to_numpy() == 1]
for j, name in enumerate(fit.model.exog_names):
    r = sch[B.status.to_numpy() == 1, j]
    rho, p = spearmanr(times, r)
    print(f"{name:24s} Schoenfeld residuals vs time: rank correlation {rho:+.2f}, p = {p:.2f}")
```

```text
log(-log S): male minus female at 10, 20, 30 months: [0.5, 0.57, 0.75]
sex[T.Male]              Schoenfeld residuals vs time: rank correlation -0.19, p = 0.26
diagnosis[T.LG glioma]   Schoenfeld residuals vs time: rank correlation -0.63, p = 0.00
diagnosis[T.Meningioma]  Schoenfeld residuals vs time: rank correlation -0.37, p = 0.03
diagnosis[T.Other]       Schoenfeld residuals vs time: rank correlation +0.27, p = 0.11
ki                       Schoenfeld residuals vs time: rank correlation -0.28, p = 0.10
```

The log(−log S) gap between men and women widens from 0.50 to 0.75 over 30 months — roughly parallel given the noise, and the Schoenfeld test for sex finds no trend (p = 0.26). The diagnosis dummies are another matter: the residuals for low-grade glioma trend strongly with time (rank correlation −0.63), so its hazard ratio is not constant over follow-up — a reason to stratify on diagnosis, or to model its effect as time-varying, before quoting a single number.

When a covariate changes during follow-up — a patient receives a transplant, a customer changes plan — it should enter as a **time-dependent covariate**, its value at each death time used in the risk set. Treating the eventual value as if known from the start creates **immortal-time bias**: transplant recipients look long-lived partly because they had to survive long enough to receive one. Violations of proportional hazards can be handled by stratifying on the offending variable (a separate baseline hazard per level) or by letting its coefficient vary with time.

## Shrinkage and assessment

{% include spec.html id="coxpen" %}

With many covariates — gene-expression signatures, or the Publication data’s study characteristics — add a lasso or ridge penalty to minus the log partial likelihood, exactly as in Chapter 6:

$$-\log\Big(\prod_{i:\,\delta_i = 1}\frac{\exp(x_i^\top\beta)}{\sum_{i':\,y_{i'} \ge y_i}\exp(x_{i'}^\top\beta)}\Big) + \lambda P(\beta).$$

{% include spec.html id="cindex" %}

Assessing a survival model on test data needs a censoring-aware score. The model’s **risk score** $$\hat\eta_i = x_i^\top\hat\beta$$ ranks subjects; **Harrell’s concordance index** is the fraction of comparable pairs it orders correctly — pairs where the earlier time is an observed death, and the subject who died first has the higher risk. 0.5 is chance, 1 is perfect ranking: the survival analogue of the AUC.

```python
import numpy as np
from statsmodels.duration.hazard_regression import PHReg
from ISLP import load_data
P = load_data('Publication')
X = P[['posres', 'multi', 'clinend', 'sampsize', 'budget', 'impact']].astype(float)
X['mech_R01'] = (P['mech'] == 'R01').astype(float)          # funding mechanism: R01 grant or not
covs = list(X.columns)
rng = np.random.default_rng(0)
test = rng.random(len(P)) < 1 / 3
X = (X - X[~test].mean()) / X[~test].std()                  # standardize with training statistics only
def cindex(t, d, risk):
    num = den = 0
    for i in range(len(t)):
        if d[i] != 1: continue
        later = t > t[i]
        den += later.sum(); num += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return num / den
t, d = P['time'].to_numpy(), P['status'].to_numpy()
model = PHReg(t[~test], X[~test].to_numpy(), status=d[~test])
for name, alpha in [('Cox, no penalty', 0.0), ('lasso Cox, λ = 0.05', 0.05), ('lasso Cox, λ = 0.15', 0.15)]:
    beta = model.fit(method='bfgs').params if alpha == 0 else model.fit_regularized(alpha=alpha, L1_wt=1.0).params
    kept = [c for c, b in zip(covs, beta) if abs(b) > 1e-8]
    print(f"{name:20s} test C-index {cindex(t[test], d[test], X[test].to_numpy() @ beta):.3f}   keeps {kept}")
```

```text
Cox, no penalty      test C-index 0.768   keeps ['posres', 'multi', 'clinend', 'sampsize', 'budget', 'impact', 'mech_R01']
lasso Cox, λ = 0.05  test C-index 0.779   keeps ['posres', 'clinend', 'budget', 'impact']
lasso Cox, λ = 0.15  test C-index 0.804   keeps ['budget', 'impact']
```

On a third of the trials held out, the unpenalized Cox model ranks publication times correctly for 77 % of comparable pairs. The lasso keeps four predictors at λ = 0.05 and only two — budget and the impact of the eventual journal — at λ = 0.15, and its test C-index *rises* to 0.80: on 160 training trials, the other five coefficients were mostly noise. With so few training trials, a different random split would keep a slightly different set — the instability of Chapter 6 applies to survival models too.

{% include spec.html id="survtree" %}

Trees and forests extend to censored data too: **survival trees** choose splits that maximise the log-rank statistic between daughter nodes, and **random survival forests** average many of them, estimating a survival curve for every subject without assuming proportional hazards. Other directions from ISLP’s §11.7: the choice of time scale (time since diagnosis, age, calendar time) changes which comparisons the model makes; and time-dependent AUCs ask how well the risk score separates those who die by time $$t$$ from those who survive past it.

<div class="callout ponder"><span class="ct">Open question</span>
<p>The Cox model’s hazard ratios are often read causally — “treatment halves the hazard”. But a hazard ratio is computed among those still at risk, and if treatment saves the frailest patients early, the later risk sets differ in composition between arms. Hernán (2010) argued hazard ratios are built-in selection bias. Would you report differences in survival curves, or in restricted mean survival time, instead?</p>
</div>

## Key Takeaways

- A survival response is (Y = min(T, C), δ): censored subjects carry information about survival up to their censoring time.
- Methods assume censoring is independent of survival given covariates — an assumption about data collection, not testable from the data.
- Kaplan–Meier multiplies conditional survival fractions at each death time; censored subjects leave the risk set without a step.
- The log-rank test compares observed and expected deaths across death times; it is the Cox score test for one binary covariate.
- Cox regression multiplies an unspecified baseline hazard by exp(xᵀβ); the partial likelihood estimates β without h₀. e^β is a hazard ratio.
- Check proportional hazards with log(−log Ŝ) plots and Schoenfeld residuals; use time-dependent covariates for things that change during follow-up.
- Penalize Cox models when p is large, and validate risk scores with the C-index on held-out data.

## Check Yourself

<details class="check"><summary>Why are both “drop censored patients” and “treat censoring times as death times” biased?</summary>
<p>Dropping them removes the longest survivors (those still alive at the end), so survival looks worse. Treating censoring times as deaths shortens their survival to the follow-up time, so survival also looks worse. Kaplan–Meier uses exactly what is known: alive until the censoring time.</p></details>
<details class="check"><summary>A Kaplan–Meier curve is flat at 0.62 from month 45 to month 80. What does that say?</summary>
<p>No deaths were observed in that interval among those still at risk; censored subjects may have left the risk set during it. With few subjects at risk late in follow-up, the flat stretch is very uncertain.</p></details>
<details class="check"><summary>Why does the Cox model have no intercept?</summary>
<p>Any constant multiplier of the hazard is indistinguishable from a change in the baseline hazard h₀(t), which the model leaves unspecified. The intercept is absorbed into h₀ and cancels from the partial likelihood.</p></details>
<details class="check"><summary>The hazard ratio for a Karnofsky index increase of 10 points is e^(10 × −0.055). What does that mean?</summary>
<p>e^−0.55 ≈ 0.58: a patient whose Karnofsky score is 10 points higher (better functional status) has about 42 % lower hazard of death at every time, holding diagnosis and the other covariates fixed.</p></details>
<details class="check"><summary>Two survival curves cross. What does that say about proportional hazards and the log-rank test?</summary>
<p>Crossing survival curves are impossible under proportional hazards, so the assumption fails. The log-rank test, which sums differences over time, can miss the difference because early and late discrepancies of opposite sign cancel.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 11 structure; BrainCancer and Publication |
| Nonparametric Estimation from Incomplete Observations | Kaplan & Meier, 1958 | [doi:10.1080/01621459.1958.10501452](https://doi.org/10.1080/01621459.1958.10501452) | Kaplan–Meier |
| Evaluation of Survival Data and Two New Rank Order Statistics | Mantel, 1966 | [PubMed 5910392](https://pubmed.ncbi.nlm.nih.gov/5910392/) | The log-rank test |
| Regression Models and Life-Tables | Cox, 1972 | [doi:10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x) | Proportional hazards, partial likelihood |
| The Lasso Method for Variable Selection in the Cox Model | Tibshirani, 1997 | [doi:10.1002/(SICI)1097-0258(19970228)16:4](https://doi.org/10.1002/(SICI)1097-0258(19970228)16:4%3C385::AID-SIM380%3E3.0.CO;2-3) | Penalized Cox |
| Proportional Hazards Tests and Diagnostics Based on Weighted Residuals | Grambsch & Therneau, 1994 | [doi:10.1093/biomet/81.3.515](https://doi.org/10.1093/biomet/81.3.515) | Schoenfeld-residual checks |
| Random Survival Forests | Ishwaran, Kogalur, Blackstone & Lauer, 2008 | [doi:10.1214/08-AOAS169](https://doi.org/10.1214/08-AOAS169) | Survival trees and forests |
| The Hazards of Hazard Ratios | Hernán, 2010 | [doi:10.1097/EDE.0b013e3181c1ea43](https://doi.org/10.1097/EDE.0b013e3181c1ea43) | Interpreting hazard ratios |

---

**Next:** [Chapter 12 — Unsupervised Learning](12_unsupervised_learning.md) — no response at all: principal components, matrix completion and clustering.

[← Back to Contents](./README.md)
