---
title: "Multiple Testing"
description: "What changes when you test many hypotheses at once: p-values and the two kinds of error, why testing m nulls at α guarantees false positives, the family-wise error rate with Bonferroni, Holm, Tukey and Scheffé, the false discovery rate and the Benjamini–Hochberg procedure, and permutation approaches to p-values and FDR — on the Fund and Khan data."
islp: "Ch 13"
concepts: [hyptest, errtypes, fwer, holm, tukey, fdr, permtest]
related:
  - { id: math, why: "Probability, the uniform distribution of p-values and the union bound." }
  - { id: evals, why: "Comparing many models or prompts without fooling yourself." }
  - { id: metrics, why: "Error rates and their trade-offs." }
---

[← Back to Contents](./README.md)

# Multiple Testing

> **The one-sentence version:** A single test at level 0.05 makes a false discovery one time in twenty when nothing is there, so testing thousands of hypotheses makes false discoveries a certainty — unless you control the chance of any false rejection (FWER: Bonferroni, Holm) or, when you test at scale, the expected proportion of rejections that are false (FDR: Benjamini–Hochberg).

Modern data invite testing many hypotheses at once: which of 20 000 genes are expressed differently in tumours, which of 2000 fund managers beat the market, which of 100 product changes moved revenue. The tools of Chapter 3 — a t-statistic and a p-value for one hypothesis — were designed for a world of one test. This chapter is about what to do instead, and it is the place where the “inference” half of statistical learning meets the scale of modern data.

## A quick review of hypothesis testing

{% include spec.html id="hyptest" %}

A test has four steps: state a **null hypothesis** $$H_0$$ (the default, no effect) and an alternative $$H_a$$; compute a **test statistic** that would be extreme if $$H_a$$ were true; compute the **p-value**, the probability under $$H_0$$ of a statistic at least as extreme as the one observed; and reject $$H_0$$ if the p-value is below a threshold α. Under $$H_0$$ a valid p-value is uniformly distributed on [0, 1] — a fact the rest of the chapter depends on.

The Fund data give the monthly excess returns of 2000 fund managers over 50 months. Did manager 1 beat the market? Test $$H_0: \mu_1 = 0$$ with a one-sample t-test:

```python
import numpy as np
from scipy import stats
from ISLP import load_data
Fund = load_data('Fund')
x = Fund['Manager1'].to_numpy()
t, p = stats.ttest_1samp(x, 0)
print(f"manager 1: mean excess return {x.mean():.2f}% per month over {len(x)} months, t = {t:.2f}, p = {p:.4f}")
```

```text
manager 1: mean excess return 3.00% per month over 50 months, t = 2.86, p = 0.0062
```

On its own, manager 1’s record looks convincing: an average excess return of 3 % a month, p = 0.006. Whether it is convincing depends on how many managers were examined to find it.

{% include spec.html id="errtypes" %}

Two errors are possible. A **Type I error** rejects a true null — a false positive — and happens with probability α. A **Type II error** fails to reject a false null. **Power**, one minus the Type II error rate, is the probability of detecting a real effect; it grows with the effect size and the sample size. Lowering α to avoid false positives always costs power. The four outcomes of $$m$$ tests are counted in a table:

| | $$H_0$$ true | $$H_0$$ false | total |
|---|---|---|---|
| reject $$H_0$$ | $$V$$ (false positives) | $$S$$ (true positives) | $$R$$ |
| do not reject | $$U$$ | $$W$$ (false negatives) | $$m - R$$ |
| total | $$m_0$$ | $$m - m_0$$ | $$m$$ |

Only $$R$$ is observed; the methods of this chapter control functions of the unobserved $$V$$.

## The challenge of multiple testing

Test $$m$$ hypotheses, all of them true nulls, each at level α = 0.05. Each has a 5 % chance of a false rejection, so we expect $$0.05m$$ of them — 50 out of 1000 — and if the tests are independent, the chance of *at least one* is $$1 - 0.95^m$$, already 64 % for $$m = 20$$ and essentially certain for $$m = 100$$. A fund manager who “beat the market at p < 0.05” among 2000 managers tells you nothing until you know how many were tested.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
m, n, sims = 100, 10, 2000
any_false = 0; total_false = 0
for _ in range(sims):
    X = rng.standard_normal((m, n))                         # m true nulls: every mean really is 0
    p = stats.ttest_1samp(X, 0, axis=1).pvalue
    any_false += (p < 0.05).any(); total_false += (p < 0.05).sum()
print(f"average false positives among {m} true nulls: {total_false / sims:.2f}   (expected {0.05 * m:.1f})")
print(f"P(at least one false positive): simulated {any_false / sims:.3f}, formula 1 − 0.95^{m} = {1 - 0.95 ** m:.3f}")
```

```text
average false positives among 100 true nulls: 4.97   (expected 5.0)
P(at least one false positive): simulated 0.993, formula 1 − 0.95^100 = 0.994
```

Every one of the 100 hypotheses is true, yet each simulated study rejects five of them on average, and 99.3 % of studies reject at least one — matching the formula for independent tests.

<div class="lab" data-lab="fdr" id="lab-fdr"><noscript>Interactive multiple-testing lab: sorted p-values against the Bonferroni, Holm and Benjamini–Hochberg thresholds, with false discoveries and power.</noscript></div>

## The family-wise error rate

{% include spec.html id="fwer" %}

The **family-wise error rate** is the probability of making at least one Type I error, $$\mathrm{FWER} = \Pr(V \ge 1)$$. The simplest way to control it is the **Bonferroni** correction: test each hypothesis at level $$\alpha/m$$. By the union bound,

$$\mathrm{FWER} = \Pr\Big(\bigcup_{j=1}^{m_0}\lbrace\text{reject }H_{0j}\rbrace\Big) \le \sum_{j=1}^{m_0}\Pr(\text{reject }H_{0j}) \le m\cdot\frac{\alpha}{m} = \alpha,$$

whatever the dependence between the tests. The price is power: with $$m = 2000$$, each test must reach $$p < 0.000025$$.

{% include spec.html id="holm" %}

**Holm’s method** controls the FWER under the same conditions and always rejects at least as many hypotheses. Sort the p-values $$p_{(1)} \le \cdots \le p_{(m)}$$; compare the smallest with $$\alpha/m$$, the next with $$\alpha/(m-1)$$, and so on; stop at the first that fails, and reject everything before it. It is a free improvement — there is no reason to use plain Bonferroni.

```python
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from ISLP import load_data
Fund = load_data('Fund')
p = np.array([stats.ttest_1samp(Fund[f'Manager{j}'], 0).pvalue for j in range(1, 6)])
print("p-values of managers 1–5:", p.round(4))
for method in ['bonferroni', 'holm']:
    reject, adj, _, _ = multipletests(p, alpha=0.05, method=method)
    print(f"{method:10s} adjusted p-values {adj.round(4)}  -> reject managers {[int(j) + 1 for j in np.flatnonzero(reject)]}")
print(f"unadjusted, at 0.05      -> reject managers {[int(j) + 1 for j in np.flatnonzero(p < 0.05)]}")
```

```text
p-values of managers 1–5: [0.0062 0.9183 0.0116 0.6005 0.7558]
bonferroni adjusted p-values [0.031 1.    0.058 1.    1.   ]  -> reject managers [1]
holm       adjusted p-values [0.031  1.     0.0464 1.     1.    ]  -> reject managers [1, 3]
unadjusted, at 0.05      -> reject managers [1, 3]
```

Testing five managers, Bonferroni multiplies each p-value by five and keeps only manager 1 (adjusted p = 0.031). Holm compares manager 1 with 0.05/5, then manager 3 with 0.05/4 = 0.0125 — and 0.0116 passes — so it also rejects manager 3, with the same FWER guarantee.

{% include spec.html id="tukey" %}

Some families of tests have more structure, and special methods exploit it. **Tukey’s method** controls the FWER for all $$\binom{G}{2}$$ pairwise comparisons of $$G$$ group means, using the distribution of the largest difference (the studentized range); it is less conservative than Bonferroni for that family. **Scheffé’s method** allows any linear contrast of the means — even one chosen *after* looking at the data — while still controlling the FWER.

```python
import numpy as np
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from ISLP import load_data
Fund = load_data('Fund')
long = pd.DataFrame({'ret': np.concatenate([Fund[f'Manager{j}'].to_numpy() for j in range(1, 6)]),
                     'mgr': np.repeat([f'M{j}' for j in range(1, 6)], len(Fund))})
res = pairwise_tukeyhsd(long['ret'], long['mgr'], alpha=0.05)
tab = pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])
print(tab[['group1', 'group2', 'meandiff', 'p-adj', 'reject']].to_string(index=False))
```

```text
group1 group2  meandiff  p-adj  reject
    M1     M2      -3.1 0.1862   False
    M1     M3      -0.2 0.9999   False
    M1     M4      -2.5 0.3948   False
    M1     M5      -2.7 0.3152   False
    M2     M3       2.9 0.2453   False
    M2     M4       0.6 0.9932   False
    M2     M5       0.4 0.9986   False
    M3     M4      -2.3 0.4820   False
    M3     M5      -2.5 0.3948   False
    M4     M5      -0.2 0.9999   False
```

Comparing the five managers with each other is a different family — ten pairwise differences — and Tukey’s method finds none of them significant: with 50 months of noisy returns, a three-point difference in average monthly return is well within chance. Being better than zero (manager 1 against the market) and being better than another manager are different questions with different answers.

## The false discovery rate

<details class="walk" id="walk-bh" data-walk="ml/bh"><summary>Benjamini–Hochberg: many tests, few false alarms</summary></details>

{% include spec.html id="fdr" %}

When $$m$$ is in the thousands, controlling the FWER is too strict: it asks that *no* false positive occur, so it rejects almost nothing. Often we can tolerate some false positives as long as most discoveries are real — a list of genes for a lab to follow up, managers for an analyst to examine. The **false discovery rate** is the expected proportion of rejections that are false,

$$\mathrm{FDR} = \mathbb E\Big[\frac{V}{\max(R, 1)}\Big].$$

The **Benjamini–Hochberg** procedure controls it at level $$q$$ when the p-values are independent (or positively dependent):

<figure class="algo" data-fig="bh" data-intro="Benjamini–Hochberg with m = 20 and q = 0.2. The procedure rejects every hypothesis up to the last sorted p-value below the line qj/m — including some above the line before it.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Benjamini–Hochberg procedure</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>p-values p₁ … pₘ, target FDR q</div>
<ol class="algo-lines">
<li data-s="0" data-note="One p-value per hypothesis, computed in the usual way (t-tests, permutation tests…).">compute p₁, …, pₘ</li>
<li data-s="1" data-note="Order them from smallest to largest.">sort: p₍₁₎ ≤ p₍₂₎ ≤ … ≤ p₍ₘ₎</li>
<li data-s="2" data-note="The threshold for the j-th smallest p-value grows linearly with j: qj/m. Bonferroni’s threshold would be the flat line q/m.">draw the line qj/m</li>
<li data-s="3" data-note="Find the LARGEST j whose p-value lies below the line — a step-up procedure. Earlier p-values may lie above the line and still be rejected.">L ← max{ j : p₍ⱼ₎ ≤ qj/m }</li>
<li data-s="4" data-note="Reject every hypothesis with p-value at most p₍L₎. Guarantee: FDR ≤ q·m₀/m ≤ q.">reject H₀ for all p ≤ p₍L₎</li>
</ol>
<div class="algo-sig"><b>out</b>a set of discoveries whose expected false proportion is at most q</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

```python
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from ISLP import load_data
Fund = load_data('Fund')
p = stats.ttest_1samp(Fund.to_numpy(), 0).pvalue            # one test per manager: 2000 p-values
print(f"{len(p)} managers; {np.sum(p < 0.05)} have p < 0.05 (we would expect about {0.05 * len(p):.0f} by chance alone if no manager had skill)")
for method, label in [('bonferroni', 'Bonferroni, FWER 0.05'), ('holm', 'Holm, FWER 0.05'), ('fdr_bh', 'Benjamini–Hochberg, FDR 0.10')]:
    level = 0.1 if method == 'fdr_bh' else 0.05
    print(f"{label:30s} rejects {multipletests(p, alpha=level, method=method)[0].sum():4d}")
q = 0.1
order = np.sort(p); L = np.max(np.flatnonzero(order <= q * np.arange(1, len(p) + 1) / len(p))) + 1
print(f"by hand: the largest j with p(j) ≤ {q}·j/m is j = {L}; its p-value {order[L - 1]:.5f}")
```

```text
2000 managers; 289 have p < 0.05 (we would expect about 100 by chance alone if no manager had skill)
Bonferroni, FWER 0.05          rejects    0
Holm, FWER 0.05                rejects    0
Benjamini–Hochberg, FDR 0.10   rejects  146
by hand: the largest j with p(j) ≤ 0.1·j/m is j = 146; its p-value 0.00720
```

289 of the 2000 managers have p < 0.05, against about 100 expected if none had any skill — so some probably do. FWER control finds none of them: with m = 2000, Bonferroni and Holm need p below 0.000025. Benjamini–Hochberg at q = 0.1 rejects 146: on average, at most about 15 of them are false discoveries. Every manager on that list has p ≤ 0.0072, the cut-off found by hand as the last sorted p-value under the line.

## A re-sampling approach to p-values and the FDR

{% include spec.html id="permtest" %}

Every p-value so far relied on a theoretical null distribution — a $$t$$ distribution for a mean, which assumes roughly normal data. When that assumption is doubtful, or the statistic has no known distribution, **build the null distribution by resampling**. To compare two groups, shuffle the group labels: if $$H_0$$ (no difference) is true, the labels are exchangeable, and the statistics computed on shuffled data are draws from the null. The p-value is the fraction of shuffled statistics at least as extreme as the observed one.

```python
import numpy as np
from scipy import stats
from ISLP import load_data
Khan = load_data('Khan')
X = np.vstack([Khan['xtrain'], Khan['xtest']]); y = np.concatenate([Khan['ytrain'], Khan['ytest']])
A, B = X[y == 2], X[y == 4]                                   # two tumour types: 54 samples
rng = np.random.default_rng(0)
pooled, nA = np.vstack([A, B]), len(A)
t_all = stats.ttest_ind(A, B).statistic
for gene in [11, 877, int(np.argmax(np.abs(t_all)))]:
    t_obs = stats.ttest_ind(A[:, gene], B[:, gene]).statistic
    t_perm = []
    for _ in range(10000):
        idx = rng.permutation(len(pooled))
        t_perm.append(stats.ttest_ind(pooled[idx[:nA], gene], pooled[idx[nA:], gene]).statistic)
    p_perm = np.mean(np.abs(t_perm) >= abs(t_obs))
    p_theory = stats.ttest_ind(A[:, gene], B[:, gene]).pvalue
    shown = f"{p_perm:.4f}" if p_perm > 0 else "< 0.0001 (no shuffle as extreme)"
    print(f"gene {gene:4d}: t = {t_obs:6.2f}   theoretical p = {p_theory:.2g}   permutation p = {shown}")
```

```text
gene   11: t =  -1.38   theoretical p = 0.17   permutation p = 0.1742
gene  877: t =  -0.90   theoretical p = 0.37   permutation p = 0.3737
gene 1954: t = -13.06   theoretical p = 4.8e-18   permutation p = < 0.0001 (no shuffle as extreme)
```

For genes 11 and 877, ten thousand label shuffles give permutation p-values within 0.004 of the t-test’s theoretical ones: with 54 samples and roughly normal expression values, the theory is accurate. For gene 1954, the most different between the two tumour types, no shuffle in 10 000 comes close (t = −13); a permutation p-value can never be smaller than 1/B, so tiny p-values need many permutations — or the theory.

The same shuffles give an estimate of the FDR for any threshold: pool the shuffled statistics of all $$m$$ genes as a null distribution, estimate how many of the observed $$|T_j|$$ above a cut-off would be exceeded by chance, and divide by the number actually above it. When the theoretical null is accurate, resampling and theory agree; when the data are skewed, heavy-tailed or the sample small, resampling is the safer guide — at the cost of computation and of the exchangeability assumption.

<div class="callout practice"><span class="ct">FWER or FDR?</span>
<p>Use FWER control (Holm) when any single false positive is costly — a confirmatory clinical trial, a safety claim — or m is small. Use FDR control (Benjamini–Hochberg) when m is large and the goal is a list worth following up — genes, candidate managers, A/B tests to re-run. Decide before looking at the p-values, and report which you used.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Every model on this map involves choices — which predictors, which transformations, which tuning parameter — made after looking at the data. Each choice is an implicit test, and the reported p-values of the final model ignore them (“the garden of forking paths”). Selective inference and sample splitting are two remedies. How many of the p-values in Chapters 3 and 4 of this site would survive them?</p>
</div>

## Key Takeaways

- A p-value is the probability, under H₀, of a statistic at least as extreme as observed; under H₀ it is uniform on [0, 1].
- Testing m true nulls at α gives about αm false positives and, for large m, near-certainty of at least one.
- The FWER (any false positive) is controlled by Bonferroni (α/m) and, more powerfully, by Holm; Tukey and Scheffé handle structured families.
- The FDR (expected false proportion among rejections) suits large m; Benjamini–Hochberg rejects up to the largest p₍ⱼ₎ ≤ qj/m.
- Permutation tests build the null distribution by shuffling labels, giving p-values and FDR estimates without distributional assumptions.

## Check Yourself

<details class="check"><summary>Under H₀, why is a p-value uniformly distributed?</summary>
<p>For a continuous statistic, the p-value is one minus its own null CDF evaluated at the statistic; applying a variable’s CDF to itself gives a Uniform(0, 1) variable. So Pr(p ≤ α) = α under H₀ — exactly the Type I error rate.</p></details>
<details class="check"><summary>Bonferroni controls the FWER “whatever the dependence”. Why?</summary>
<p>It uses only the union bound: the probability that at least one of several events happens is at most the sum of their probabilities. That inequality holds for any dependence structure, so no independence assumption is needed.</p></details>
<details class="check"><summary>Why is Holm never less powerful than Bonferroni?</summary>
<p>Its first threshold, α/m, equals Bonferroni’s, and its later thresholds α/(m − 1), α/(m − 2), … are larger. Every hypothesis Bonferroni rejects, Holm rejects too, and possibly more.</p></details>
<details class="check"><summary>Benjamini–Hochberg rejects a hypothesis whose p-value lies above the line qj/m. How?</summary>
<p>It is a step-up procedure: it finds the largest j with p₍ⱼ₎ ≤ qj/m and rejects all hypotheses with smaller p-values, even those that individually sit above the line at their own rank.</p></details>
<details class="check"><summary>When is a permutation p-value invalid?</summary>
<p>When the labels are not exchangeable under H₀ — for example, if the groups differ in variance but H₀ concerns only the means, or observations are paired or clustered and shuffling breaks that structure.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 13 structure; Fund and Khan |
| On the Problem of the Most Efficient Tests of Statistical Hypotheses | Neyman & Pearson, 1933 | [doi:10.1098/rsta.1933.0009](https://doi.org/10.1098/rsta.1933.0009) | Type I and II errors, power |
| Multiple Comparisons among Means | Dunn, 1961 | [doi:10.1080/01621459.1961.10482090](https://doi.org/10.1080/01621459.1961.10482090) | The Bonferroni correction |
| A Simple Sequentially Rejective Multiple Test Procedure | Holm, 1979 | [JSTOR 4615733](https://www.jstor.org/stable/4615733) | Holm’s method |
| Controlling the False Discovery Rate | Benjamini & Hochberg, 1995 | [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) | FDR and the BH procedure |
| Statistical Significance for Genomewide Studies | Storey & Tibshirani, 2003 | [doi:10.1073/pnas.1530509100](https://doi.org/10.1073/pnas.1530509100) | Resampling-based FDR, q-values |
| The Garden of Forking Paths | Gelman & Loken, 2013 | [stat.columbia.edu](http://www.stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf) | Implicit multiplicity |

---

**Back to the start:** [Contents](./README.md) · [The Map of 134 Concepts](map.md) · [Method Finder](finder.md)

[← Back to Contents](./README.md)
