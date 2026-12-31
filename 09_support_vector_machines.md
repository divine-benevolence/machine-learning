---
title: "Support Vector Machines"
description: "Classification by margins: hyperplanes, the maximal margin classifier, the support vector classifier with its budget for violations, kernels that enlarge the feature space implicitly, the support vector machine, one-versus-one and one-versus-all for many classes, the hinge loss that ties SVMs to logistic regression, and support vector regression."
islp: "Ch 9"
concepts: [hyperplane, mmc, svc, kernel, svm, ovo, hinge, svr]
related:
  - { id: math, why: "Inner products, convex optimization and Lagrange duality behind the SVM." }
  - { id: vectorization, why: "Why kernel matrices and inner products are fast on modern hardware." }
---

[← Back to Contents](./README.md)

# Support Vector Machines

> **The one-sentence version:** Separate two classes by the flat boundary that leaves the widest possible margin, allow a budget of points to violate it, and — because the solution depends on the data only through inner products — replace those inner products by a kernel to get curved boundaries at the cost of a linear method.

Support vector machines came from computer science in the 1990s and for a decade were the best off-the-shelf classifiers available. They approach classification geometrically rather than probabilistically: instead of modelling $$\Pr(Y \mid X)$$, they look for a boundary with room to spare. The chapter builds them in three steps — a perfect margin, a soft margin, a curved boundary — and then shows that the result is, after all, a close relative of logistic regression.

## Hyperplanes

{% include spec.html id="hyperplane" %}

In $$p$$ dimensions a **hyperplane** is a flat affine subspace of dimension $$p - 1$$ — a line in two dimensions, a plane in three — defined by

$$\beta_0 + \beta_1X_1 + \beta_2X_2 + \cdots + \beta_pX_p = 0.$$

Points with $$f(x) = \beta_0 + \beta^\top x > 0$$ lie on one side, $$f(x) < 0$$ on the other. Code the classes as $$y_i \in \lbrace-1, +1\rbrace$$; a **separating hyperplane** satisfies $$y_i f(x_i) > 0$$ for every training point, and the sign of $$f(x^*)$$ classifies a new point. The magnitude $$|f(x^*)|$$ measures how far it is from the boundary — how confident the classification is.

## The maximal margin classifier

{% include spec.html id="mmc" %}

If the classes can be separated, infinitely many hyperplanes do it. The natural choice is the one farthest from the training data: the **maximal margin hyperplane**, which maximises the smallest distance $$M$$ from any training point to the boundary.

<div class="eqbox"><span class="ek">Maximal margin classifier</span>

$$\max_{\beta_0, \dots, \beta_p, M} M \quad\text{subject to}\quad \sum_{j=1}^p\beta_j^2 = 1, \qquad y_i\Big(\beta_0 + \sum_{j=1}^p\beta_jx_{ij}\Big) \ge M \;\;\forall i.$$

<p>With ‖β‖ = 1, yᵢf(xᵢ) is the signed distance of point i from the hyperplane, so every point is at least M away on its correct side.</p></div>

<figure class="plate"><div class="fig" data-fig="margin"></div><figcaption>The maximal margin hyperplane (solid) and its margins (dashed) for two separable classes. The ringed points touching the margin are the support vectors: the boundary depends on them alone.</figcaption></figure>

The solution depends only on the few points that lie exactly on the margin — the **support vectors**. Move any other observation (without crossing the margin) and the boundary does not change. That is both elegant and fragile: one new point near the boundary can swing it dramatically, and if the classes overlap at all, no separating hyperplane exists.

## The support vector classifier

<details class="walk" id="walk-svm" data-walk="ml/svm"><summary>Support vector machine: only the points near the border count</summary></details>

{% include spec.html id="svc" %}

The **support vector classifier**, or soft-margin classifier, allows some observations to be on the wrong side of the margin, or even of the hyperplane, in exchange for a wider, more robust margin:

$$\max M \quad\text{s.t.}\quad \lVert\beta\rVert = 1,\quad y_i f(x_i) \ge M(1 - \epsilon_i),\quad \epsilon_i \ge 0,\quad \sum_{i=1}^n\epsilon_i \le C.$$

The **slack variables** $$\epsilon_i$$ say where each point sits: $$\epsilon_i = 0$$ outside the margin, $$0 < \epsilon_i \le 1$$ inside it, $$\epsilon_i > 1$$ on the wrong side. The **budget** $$C$$ bounds the total violation. Large $$C$$ gives a wide margin with many support vectors — many points determine the boundary, so it has low variance and potentially high bias. Small $$C$$ gives a narrow margin determined by few points. $$C$$ is chosen by cross-validation.

<div class="callout pitfall"><span class="ct">Two conventions for C</span>
<p>ISLP’s C is a budget: larger C, softer margin. Most software, including scikit-learn, uses C as the <b>cost</b> of a violation in the equivalent “loss + penalty” form: larger C, harder margin. They point in opposite directions. The lab and the code below use the software convention.</p>
</div>

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
rng = np.random.default_rng(1)
n = 100
y = np.repeat([-1, 1], n // 2)
X = rng.standard_normal((n, 2)) + np.outer(y, [1.0, 0.8])          # two overlapping clouds
Xt = rng.standard_normal((2000, 2)); yt = np.repeat([-1, 1], 1000); Xt += np.outer(yt, [1.0, 0.8])
for C in [0.01, 0.1, 1, 10, 100]:
    m = SVC(kernel='linear', C=C).fit(X, y)
    width = 2 / np.linalg.norm(m.coef_)
    print(f"cost C = {C:6}: {m.n_support_.sum():3d} support vectors, margin width {width:5.2f}, "
          f"training error {1 - m.score(X, y):.2f}, test error {1 - m.score(Xt, yt):.3f}")
best = GridSearchCV(SVC(kernel='linear'), {'C': [0.001, 0.01, 0.1, 1, 10, 100]}, cv=5).fit(X, y)
print("C chosen by 5-fold CV:", best.best_params_['C'])
```

```text
cost C =   0.01:  72 support vectors, margin width  3.25, training error 0.03, test error 0.096
cost C =    0.1:  34 support vectors, margin width  1.64, training error 0.05, test error 0.094
cost C =      1:  19 support vectors, margin width  0.86, training error 0.05, test error 0.092
cost C =     10:  14 support vectors, margin width  0.64, training error 0.05, test error 0.094
cost C =    100:  13 support vectors, margin width  0.58, training error 0.05, test error 0.094
C chosen by 5-fold CV: 0.01
```

As the cost of a violation falls from 100 to 0.01, the margin widens fivefold and the number of support vectors rises from 13 to 72 — most of the data now shape the boundary. Test error barely moves (0.092–0.096): with two overlapping Gaussian clouds, any reasonable linear boundary is close to the Bayes boundary. Cross-validation picks the softest margin; the most stable boundary is the one that listens to the most points.

## Non-linear boundaries: kernels

{% include spec.html id="kernel" %}

A linear boundary fails when the classes are arranged in a ring or interleaved. One remedy, familiar from Chapter 7, is to enlarge the feature space — add $$X_1^2, X_2^2, X_1X_2$$ and fit a linear boundary there, which is curved in the original space.

<figure class="plate"><div class="fig" data-fig="kernelmap"></div><figcaption>One predictor, two classes: the outer points are rose, the inner blue, and no single cut separates them. Add x² as a second feature and a horizontal line does.</figcaption></figure>

Support vector classifiers allow this enlargement at almost no cost, because of a fact about their solution: the fitted function can be written as

$$f(x) = \beta_0 + \sum_{i \in \mathcal S}\alpha_i\langle x, x_i\rangle,$$

where $$\mathcal S$$ is the set of support vectors and $$\langle\cdot,\cdot\rangle$$ the inner product. The data enter only through inner products between pairs of observations. Replace the inner product by a **kernel** $$K(x_i, x_{i'})$$ — a function that computes an inner product in some enlarged feature space without ever constructing it:

<div class="eqbox"><span class="ek">Two common kernels</span>

$$K(x_i, x_{i'}) = \Big(1 + \sum_{j=1}^p x_{ij}x_{i'j}\Big)^d \;\;\text{(polynomial)}, \qquad K(x_i, x_{i'}) = \exp\Big(-\gamma\sum_{j=1}^p(x_{ij} - x_{i'j})^2\Big) \;\;\text{(radial)}.$$

<p>The polynomial kernel’s feature space contains all products of up to d predictors; the radial kernel’s is infinite-dimensional. Its γ sets how local each support vector’s influence is.</p></div>

{% include spec.html id="svm" %}

A support vector classifier with a non-linear kernel is a **support vector machine**. Its prediction is a weighted sum of kernels centred on the support vectors. With the radial kernel, a test point far from every support vector gets $$f(x) \approx \beta_0$$; nearby support vectors dominate — a local behaviour reminiscent of KNN, but with the weights learned by the margin optimization.

<div class="lab" data-lab="svm" id="lab-svm"><noscript>Interactive SVM lab: linear, polynomial and radial kernels with adjustable cost and γ, fitted by SMO, showing margins and support vectors.</noscript></div>

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_circles
X, y = make_circles(200, noise=0.12, factor=0.45, random_state=0)
Xt, yt = make_circles(2000, noise=0.12, factor=0.45, random_state=1)
for name, est, grid in [('linear', SVC(kernel='linear'), {'C': [0.1, 1, 10]}),
                        ('polynomial, d = 2', SVC(kernel='poly', degree=2, coef0=1), {'C': [0.1, 1, 10]}),
                        ('radial', SVC(kernel='rbf'), {'C': [0.1, 1, 10, 100], 'gamma': [0.1, 1, 10, 100]})]:
    g = GridSearchCV(est, grid, cv=5).fit(X, y)
    print(f"{name:18s} CV accuracy {g.best_score_:.3f}  test accuracy {g.score(Xt, yt):.3f}  {g.best_params_}  "
          f"{g.best_estimator_.n_support_.sum()} support vectors")
over = SVC(kernel='rbf', C=100, gamma=100).fit(X, y)
print(f"radial, γ = 100, C = 100 (too local): training accuracy {over.score(X, y):.3f}, test accuracy {over.score(Xt, yt):.3f}")
```

```text
linear             CV accuracy 0.525  test accuracy 0.590  {'C': 1}  200 support vectors
polynomial, d = 2  CV accuracy 0.985  test accuracy 0.991  {'C': 10}  15 support vectors
radial             CV accuracy 0.995  test accuracy 0.987  {'C': 1, 'gamma': 1}  53 support vectors
radial, γ = 100, C = 100 (too local): training accuracy 1.000, test accuracy 0.967
```

On two concentric rings, a linear boundary is no better than guessing (test accuracy 0.59, with every point a support vector). A degree-2 polynomial kernel is exactly the right enlargement — circles are quadratic — and gets 99.1 % with 15 support vectors; the radial kernel, tuned by CV, matches it. Push γ to 100 and each support vector influences only its immediate neighbourhood: perfect training accuracy, lower test accuracy.

## More than two classes

{% include spec.html id="ovo" %}

The margin idea is inherently binary. Two wrappers extend it to $$K$$ classes. **One-versus-one** fits all $$\binom{K}{2}$$ pairwise classifiers and assigns a test point to the class that wins most pairwise votes. **One-versus-all** fits $$K$$ classifiers, each separating one class from the rest, and assigns the class whose classifier gives the largest $$f(x)$$. scikit-learn’s `SVC` uses one-versus-one internally.

The Khan data — gene expression for 2308 genes in 83 tissue samples of four tumour types — are a natural fit: $$p \gg n$$, where a linear kernel is usually enough, since with so many dimensions the classes are almost always linearly separable.

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from ISLP import load_data
Khan = load_data('Khan')
Xtr, ytr, Xte, yte = Khan['xtrain'], Khan['ytrain'], Khan['xtest'], Khan['ytest']
svm = SVC(kernel='linear', C=10).fit(Xtr, ytr)
print(f"{Xtr.shape[0]} training samples, {Xtr.shape[1]} genes, classes {sorted(set(ytr))}")
print(f"training errors {(svm.predict(Xtr) != ytr).sum()}, test errors {(svm.predict(Xte) != yte).sum()} of {len(yte)}")
print(f"pairwise classifiers fitted (one-vs-one): {len(svm.intercept_)}")
print(confusion_matrix(yte, svm.predict(Xte)))
```

```text
63 training samples, 2308 genes, classes [1, 2, 3, 4]
training errors 0, test errors 2 of 20
pairwise classifiers fitted (one-vs-one): 6
[[3 0 0 0]
 [0 6 0 0]
 [0 2 4 0]
 [0 0 0 5]]
```

Four classes need six pairwise classifiers. On 63 training samples in 2308 dimensions the linear SVM separates the classes perfectly — as almost any linear method would — and still makes only 2 errors on 20 test samples, both confusing class 3 with class 2. The margin is doing the regularization that the dimensions would otherwise defeat.

## The relationship to logistic regression

{% include spec.html id="hinge" %}

The support vector classifier can be rewritten in the “loss + penalty” form that runs through this map:

<div class="eqbox"><span class="ek">Hinge loss + ridge penalty</span>

$$\min_{\beta_0, \beta}\;\sum_{i=1}^n\max\big[0,\; 1 - y_if(x_i)\big] + \lambda\sum_{j=1}^p\beta_j^2.$$

<p>The hinge loss is exactly zero for points beyond the margin — which is why only support vectors matter — and grows linearly for points inside it. Large λ corresponds to a large budget (wide margin).</p></div>

Compare the logistic regression loss, $$\log(1 + e^{-y_if(x_i)})$$: it is never exactly zero but becomes tiny for points far on the right side, and it has nearly the same shape. So the two methods usually give similar boundaries. SVMs do a little better when the classes are well separated; logistic regression when they overlap, and it supplies probabilities directly. The kernel trick is not special to SVMs either — kernel logistic regression exists — but SVMs’ sparse solutions made kernels computationally practical first.

```python
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
y = np.repeat([-1, 1], 200)
X = rng.standard_normal((400, 2)) + np.outer(y, [1.2, 0.6])
svc = LinearSVC(C=0.5, loss='hinge', dual=True, max_iter=20000).fit(X, y)
lr = LogisticRegression(C=0.5).fit(X, y)
unit = lambda c: c.ravel() / np.linalg.norm(c)
print("boundary direction  SVC:", unit(svc.coef_).round(3), "  logistic:", unit(lr.coef_).round(3))
print(f"cosine between them: {unit(svc.coef_) @ unit(lr.coef_):.4f};  predictions agree on {np.mean(svc.predict(X) == lr.predict(X)):.1%} of points")
```

```text
boundary direction  SVC: [0.889 0.458]   logistic: [0.878 0.479]
cosine between them: 0.9997;  predictions agree on 99.2% of points
```

Fitted with hinge loss and logistic loss on the same data, the two boundaries point in almost exactly the same direction (cosine 0.9997) and agree on 99 % of training predictions. The differences live in the few points near the boundary — which is where the two losses differ.

{% include spec.html id="svr" %}

**Support vector regression** carries the idea to a quantitative response: residuals smaller than ε cost nothing, larger ones cost linearly — an ε-insensitive hinge — again with a ridge penalty and, optionally, a kernel. Only observations outside the ε-tube become support vectors.

<div class="callout ponder"><span class="ct">Open question</span>
<p>Kernel methods need an n × n kernel matrix, and training scales roughly as n² to n³ — fine for thousands of points, prohibitive for millions. Random Fourier features (Rahimi &amp; Recht, 2007) approximate the radial kernel with a few thousand explicit features, turning the SVM back into a linear model you can fit by SGD. Is a network’s learned first layer just a better set of random features?</p>
</div>

## Key Takeaways

- A hyperplane β₀ + βᵀx = 0 classifies by the sign of f(x); |f(x)| measures confidence.
- The maximal margin classifier picks the separating hyperplane farthest from the data; only the support vectors matter.
- The support vector classifier allows a budget of violations: a wider, softer margin trades variance for bias; tune C by CV (and check the convention).
- The solution depends on inner products only, so a kernel — polynomial or radial — gives non-linear boundaries implicitly: the SVM.
- One-versus-one and one-versus-all extend binary SVMs to K classes.
- SVM = hinge loss + ridge penalty; hinge and logistic losses are close, so SVMs and logistic regression often agree.

## Check Yourself

<details class="check"><summary>You remove a training point that is not a support vector and refit the maximal margin classifier. What changes?</summary>
<p>Nothing. The solution depends only on the support vectors; any point strictly outside the margin has αᵢ = 0 and does not affect the hyperplane.</p></details>
<details class="check"><summary>In ISLP’s formulation, what happens to the number of support vectors as the budget C grows?</summary>
<p>It grows: a larger budget allows more violations, widening the margin, so more points lie on or inside it and become support vectors. The boundary is then determined by many points — lower variance, possibly higher bias.</p></details>
<details class="check"><summary>Why is a radial kernel with very large γ prone to overfitting?</summary>
<p>exp(−γ‖x − xᵢ‖²) decays very quickly, so each support vector influences only its immediate neighbourhood; the boundary can wrap around individual training points, like KNN with K = 1.</p></details>
<details class="check"><summary>Why does a linear SVM often suffice on gene-expression data with p = 2308 and n = 63?</summary>
<p>With far more dimensions than points, the classes are almost always linearly separable (there are many separating hyperplanes). A non-linear kernel adds flexibility that cannot be estimated from 63 points; the margin itself is the regularization.</p></details>
<details class="check"><summary>Logistic regression and the support vector classifier give nearly the same boundary. When would you still prefer logistic regression?</summary>
<p>When you need calibrated probabilities (for thresholds, costs, risk scores) or inference on coefficients, or when the classes overlap heavily. SVM scores are not probabilities without extra calibration.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 9 structure; Khan example |
| Support-Vector Networks | Cortes & Vapnik, 1995 | [doi:10.1007/BF00994018](https://doi.org/10.1007/BF00994018) | Soft margins, support vector classifier |
| A Training Algorithm for Optimal Margin Classifiers | Boser, Guyon & Vapnik, 1992 | [doi:10.1145/130385.130401](https://doi.org/10.1145/130385.130401) | The kernel trick for SVMs |
| Sequential Minimal Optimization | Platt, 1998 | [Microsoft Research TR-98-14](https://www.microsoft.com/en-us/research/publication/sequential-minimal-optimization-a-fast-algorithm-for-training-support-vector-machines/) | SMO, used by the lab |
| In Defense of One-Vs-All Classification | Rifkin & Klautau, 2004 | [JMLR 5](https://www.jmlr.org/papers/v5/rifkin04a.html) | Multi-class strategies |
| Random Features for Large-Scale Kernel Machines | Rahimi & Recht, 2007 | [NeurIPS](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines) | Scaling kernels |

---

**Next:** [Chapter 10 — Deep Learning](10_deep_learning.md) — learned features, stacked: from one hidden layer to convolutional and recurrent networks.

[← Back to Contents](./README.md)
