---
title: "Tree-Based Methods"
description: "Decision trees for regression and classification — recursive binary splitting, cost-complexity pruning, Gini and entropy — and the ensembles that make them accurate: bagging and out-of-bag error, random forests and variable importance, boosting, and Bayesian additive regression trees."
islp: "Ch 8"
concepts: [regtree, rbs, ccprune, clstree, treevlin, bagging, oob, varimp, rf, boosting, bart]
related:
  - { id: model-opt, why: "Ensembles at serving time: distillation and pruning of large models." }
  - { id: metrics, why: "Impurity, importance and the scores used to compare ensembles." }
  - { id: code, why: "Gradient-boosting libraries (XGBoost, LightGBM) in practice." }
---

[← Back to Contents](./README.md)

# Tree-Based Methods

> **The one-sentence version:** A decision tree cuts the predictor space into boxes with a sequence of yes/no questions and predicts a constant in each box — readable, interaction-friendly and high-variance — and averaging many trees grown on resampled data (bagging, random forests) or adding many small trees fitted to residuals (boosting) turns that weakness into the most accurate off-the-shelf method for tabular data.

Trees are the most human of the methods on this map: their output is a flowchart that mirrors how people make decisions — “if the player has fewer than 4.5 years in the league, predict a low salary; otherwise ask about hits.” They handle qualitative predictors without dummies, need no scaling, and find interactions automatically. A single tree is rarely the most accurate model. But trees are the building blocks of bagging, random forests, boosting and BART, and those ensembles routinely win on tabular data.

## Regression trees

{% include spec.html id="regtree" %}

A regression tree divides the predictor space into $$J$$ non-overlapping boxes $$R_1, \dots, R_J$$ and predicts, for any observation falling in $$R_j$$, the mean response of the training observations in $$R_j$$. The boxes are chosen to minimise

$$\sum_{j=1}^J\sum_{i \in R_j}\big(y_i - \hat y_{R_j}\big)^2.$$

<figure class="plate"><div class="fig" data-fig="treepart"></div><figcaption>A three-leaf tree for log(salary) of baseball players and the partition it defines. The first split, on years in the league, is the most important; among experienced players, hits in the previous season matter. Leaf values are mean log salaries.</figcaption></figure>

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
tree = DecisionTreeRegressor(max_leaf_nodes=3).fit(Hitters[['Years', 'Hits']], np.log(Hitters['Salary']))
print(export_text(tree, feature_names=['Years', 'Hits'], decimals=2))
for leaf, v in zip(['Years < 4.5', 'Years ≥ 4.5, Hits < 117.5', 'Years ≥ 4.5, Hits ≥ 117.5'], [5.11, 6.00, 6.74]):
    print(f"{leaf:28s} predicted salary ≈ ${1000 * np.exp(v):,.0f}")
```

```text
|--- Years <= 4.50
|   |--- value: [5.11]
|--- Years >  4.50
|   |--- Hits <= 117.50
|   |   |--- value: [6.00]
|   |--- Hits >  117.50
|   |   |--- value: [6.74]

Years < 4.5                  predicted salary ≈ $165,670
Years ≥ 4.5, Hits < 117.5    predicted salary ≈ $403,429
Years ≥ 4.5, Hits ≥ 117.5    predicted salary ≈ $845,561
```

The tree says what every baseball fan knows — experience matters most, and among experienced players, performance — in a form a fan can read. It also says it crudely: three salary levels for 263 players.

{% include spec.html id="rbs" %}

Finding the best partition into $$J$$ boxes is computationally infeasible, so trees are grown **greedily, top-down**. At each node, consider every predictor $$X_j$$ and every cut-point $$s$$, and choose the pair whose split into $$\lbrace X_j < s\rbrace$$ and $$\lbrace X_j \ge s\rbrace$$ most reduces the RSS. Then repeat within each half, until a stopping rule (say, fewer than five observations in a node) is reached.

<figure class="algo" data-fig="rbs" data-intro="Recursive binary splitting on two predictors: each step makes the single best cut among all current regions.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Recursive binary splitting</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>training data, minimum node size</div>
<ol class="algo-lines">
<li data-s="0" data-note="The root is one region containing everything; its prediction is the overall mean (or majority class).">start with one region: the whole predictor space</li>
<li data-s="1" data-note="For a continuous predictor, the candidate cut-points are the midpoints between consecutive sorted values — n − 1 of them. After sorting once, each candidate’s RSS is an O(1) update.">for each region, each predictor j, each cut-point s:</li>
<li class="i1" data-s="1" data-note="The quantity to minimise: RSS (regression) or Gini / entropy (classification) of the two daughters.">score(j, s) ← RSS(R₁) + RSS(R₂)</li>
<li data-s="2" data-note="Greedy: the best split now, with no look-ahead. A split that looks useless (XOR patterns) may enable great splits below, and greedy search will miss it.">split the region at the best (j, s)</li>
<li data-s="4" data-note="Grow deep — the tree will be pruned. Stopping early when no split helps much is short-sighted for the same reason greedy search is.">repeat until every region has fewer than the minimum observations</li>
</ol>
<div class="algo-sig"><b>out</b>a large tree T₀</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

{% include spec.html id="ccprune" %}

A large tree overfits. Stopping early is short-sighted — a worthless split may be followed by a very good one — so instead grow a large tree $$T_0$$ and **prune** it. **Cost-complexity pruning** considers, for each $$\alpha \ge 0$$, the subtree $$T \subset T_0$$ minimising

$$\sum_{m=1}^{|T|}\sum_{i:\,x_i\in R_m}\big(y_i - \hat y_{R_m}\big)^2 + \alpha|T|,$$

where $$|T|$$ is the number of leaves. As α increases, branches are snipped in a nested sequence, so the whole family of subtrees is cheap to compute; α is chosen by cross-validation, much like λ for the lasso.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold, cross_val_score
from ISLP import load_data
Boston = load_data('Boston')
X, y = Boston.drop(columns='medv'), Boston['medv']
big = DecisionTreeRegressor(min_samples_leaf=5, random_state=0).fit(X, y)
alphas = big.cost_complexity_pruning_path(X, y).ccp_alphas
cv = KFold(10, shuffle=True, random_state=0)
rows = []
for a in alphas[::max(1, len(alphas) // 25)]:
    t = DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=a, random_state=0)
    s = -cross_val_score(t, X, y, cv=cv, scoring='neg_mean_squared_error')
    rows.append((a, t.fit(X, y).get_n_leaves(), s.mean(), s.std() / np.sqrt(10)))
best = min(rows, key=lambda r: r[2])
simple = max((r for r in rows if r[2] <= best[2] + best[3]), key=lambda r: r[0])
print(f"unpruned tree: {big.get_n_leaves()} leaves")
print(f"lowest CV MSE: {best[1]} leaves, CV MSE {best[2]:.1f}")
print(f"one-SE rule  : {simple[1]} leaves, CV MSE {simple[2]:.1f}")
```

```text
unpruned tree: 82 leaves
lowest CV MSE: 50 leaves, CV MSE 18.0
one-SE rule  : 12 leaves, CV MSE 20.6
```

Grown until leaves hold five houses, the tree has 82 leaves. Cross-validation prefers a pruned tree of about 50 leaves, but the one-standard-error rule accepts a 12-leaf tree whose CV error is only slightly higher — a tree small enough to print and discuss.

## Classification trees

<details class="walk" id="walk-tree" data-walk="ml/tree"><summary>A decision tree: find the best question</summary></details>

{% include spec.html id="clstree" %}

For a qualitative response, predict the most common class in each leaf. Growing the tree needs a criterion more sensitive than the classification error rate, which barely changes for most splits. Two are standard, both small when a node is dominated by one class:

<div class="eqbox"><span class="ek">Node impurity</span>

$$G = \sum_{k=1}^K\hat p_{mk}(1 - \hat p_{mk}) \;\;\text{(Gini index)}, \qquad D = -\sum_{k=1}^K\hat p_{mk}\log\hat p_{mk} \;\;\text{(entropy)}.$$

<p>p̂ₘₖ is the proportion of class k in node m. A split can be worth making even when both daughters predict the same class: it makes them purer, which helps later splits and gives better probabilities.</p></div>

<div class="lab" data-lab="tree" id="lab-tree"><noscript>Interactive tree lab: grow a classification tree split by split on two predictors, with the partition, the tree and training and test error.</noscript></div>

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
from ISLP import load_data
Carseats = load_data('Carseats')
y = (Carseats['Sales'] > 8).map({True: 'High', False: 'Low'})
X = pd.get_dummies(Carseats.drop(columns='Sales'), drop_first=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
for depth in [1, 2, 3, 5, 8, None]:
    t = DecisionTreeClassifier(max_depth=depth, criterion='gini', random_state=0).fit(Xtr, ytr)
    print(f"max depth {str(depth):4s}: {t.get_n_leaves():3d} leaves, training error {1 - t.score(Xtr, ytr):.3f}, test error {1 - t.score(Xte, yte):.3f}")
root = DecisionTreeClassifier(max_depth=1).fit(X, y)
print("the root split uses:", X.columns[root.tree_.feature[0]], "at", round(root.tree_.threshold[0], 2))
```

```text
max depth 1   :   2 leaves, training error 0.300, test error 0.355
max depth 2   :   4 leaves, training error 0.260, test error 0.310
max depth 3   :   8 leaves, training error 0.225, test error 0.310
max depth 5   :  22 leaves, training error 0.125, test error 0.345
max depth 8   :  37 leaves, training error 0.015, test error 0.300
max depth None:  40 leaves, training error 0.000, test error 0.280
the root split uses: ShelveLoc_Good at 0.5
```

The first split is on shelf location — whether the car seat sits on a “Good” shelf — the single most informative fact about sales. Beyond that the depth sequence is noisy: test error does not fall smoothly with depth, and the fully grown tree happens to do best on this split of 400 stores. That instability — a different random split of the data would tell a different story — is the variance problem the ensembles below solve.

## Trees versus linear models

{% include spec.html id="treevlin" %}

Which is better depends on the shape of the truth. If the relationship between predictors and response is close to linear, a linear model will beat a tree, which can only approximate a sloping plane with a staircase. If the relationship is highly non-linear and full of interactions, a tree may win. Either way the comparison is an empirical question for cross-validation. Trees’ advantages are practical: they explain themselves, handle qualitative predictors and missing values naturally, and need no scaling. Their great weakness is **variance**: split the data in two and the two trees may look completely different. The rest of the chapter fixes that.

## Bagging

{% include spec.html id="bagging" %}

Averaging reduces variance: the mean of $$B$$ independent quantities with variance $$\sigma^2$$ has variance $$\sigma^2/B$$. We do not have $$B$$ training sets — but the bootstrap (Chapter 5) manufactures them. **Bagging** grows a deep, unpruned tree on each of $$B$$ bootstrap samples and averages their predictions (or takes a majority vote):

$$\hat f_{\text{bag}}(x) = \frac1B\sum_{b=1}^B\hat f^{*b}(x).$$

Each tree has low bias and high variance; the average keeps the low bias and loses much of the variance. $$B$$ is not a tuning parameter in the usual sense — more trees never overfit; they only stop helping.

{% include spec.html id="oob" %}

Each bootstrap sample leaves out about a third of the observations. Predicting each observation using only the trees that did not see it gives the **out-of-bag** prediction, and the OOB error is a valid estimate of test error — essentially LOOCV for free.

## Random forests

{% include spec.html id="rf" %}

Bagged trees are correlated: if one predictor is strong, almost every tree splits on it first and the trees look alike. Averaging correlated quantities reduces variance less — with pairwise correlation ρ, the variance of the average tends to $$\rho\sigma^2$$, not zero. **Random forests** decorrelate the trees with one change: at each split, only a random sample of $$m$$ of the $$p$$ predictors may be considered, typically $$m \approx \sqrt p$$ for classification and $$p/3$$ for regression. Other predictors get their chance, the trees differ more, and the average improves. With $$m = p$$ a random forest is bagging.

<div class="lab" data-lab="ensemble" id="lab-ensemble"><noscript>Interactive ensemble lab: test error against the number of trees for bagging, a random forest and boosting, with a single tree for reference.</noscript></div>

## Boosting

<details class="walk" id="walk-boosting" data-walk="ml/boosting"><summary>Gradient boosting: each small tree repairs what is still wrong</summary></details>

{% include spec.html id="boosting" %}

Bagging grows independent trees in parallel. **Boosting** grows them sequentially: each new, small tree is fitted to the residuals of the model so far, and added with a small weight. The model **learns slowly**, correcting a little of what it gets wrong at each step.

<figure class="algo" data-fig="boost" data-intro="Boosting regression trees with squared-error loss. Shown: stumps (d = 1) with λ = 0.5 for visibility; in practice λ is 0.01–0.1 and B in the hundreds or thousands.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Boosting for regression trees</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>training data, number of trees B, shrinkage λ, tree depth d</div>
<ol class="algo-lines">
<li data-s="0" data-note="Start from nothing: every residual is the response itself.">f̂(x) ← 0 ;  rᵢ ← yᵢ for all i</li>
<li data-s="1" data-note="d is the number of splits per tree. d = 1 (stumps) gives an additive model; d = 2 allows two-way interactions.">for b = 1 … B:</li>
<li class="i1" data-s="2" data-note="Fit a small tree to the current residuals — not to y. It captures some of the structure the model has missed so far.">f̂ᵇ ← tree with d splits fitted to (X, r)</li>
<li class="i1" data-s="3" data-note="Add a shrunken version: λ slows the learning, which generalizes better and needs more trees.">f̂(x) ← f̂(x) + λ f̂ᵇ(x)</li>
<li class="i1" data-s="4" data-note="Update the residuals so the next tree works on what is left.">rᵢ ← rᵢ − λ f̂ᵇ(xᵢ)</li>
<li data-s="6" data-note="Unlike bagging, boosting can overfit if B is too large (slowly). Choose B by cross-validation or early stopping on a validation set.">output f̂(x) = Σ<sub>b</sub> λ f̂ᵇ(x)</li>
</ol>
<div class="algo-sig"><b>out</b>the boosted model, a sum of B small trees</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

Boosting has three tuning parameters: the number of trees $$B$$ (it *can* overfit, so choose by CV), the shrinkage λ (smaller needs more trees), and the depth $$d$$, which sets the order of interactions the model can represent. Gradient boosting generalizes the recipe to any differentiable loss — log-loss for classification, Poisson deviance for counts, partial likelihood for survival — by fitting each tree to the negative gradient of the loss rather than the residual. XGBoost, LightGBM and scikit-learn’s HistGradientBoosting add second-order steps, histogram splits and regularization, and dominate tabular benchmarks.

## Bayesian additive regression trees

{% include spec.html id="bart" %}

BART is also a sum of $$K$$ small trees, but fitted by a Markov-chain Monte Carlo sampler. At each iteration, each tree in turn is **perturbed** — a leaf split, a split removed, a cut-point changed, leaf values redrawn — to better fit the partial residual left by the other $$K - 1$$ trees, with priors that keep every tree small. After a burn-in period, the average of the sampled ensembles is the prediction, and their spread gives credible intervals. BART resembles bagging and boosting at once — random perturbation like a forest, residual fitting like boosting — and works well with almost no tuning.

## All four on Boston

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance
from ISLP import load_data
Boston = load_data('Boston')
X, y = Boston.drop(columns='medv'), Boston['medv']
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
models = {
    'least squares': LinearRegression(),
    'single tree (pruned)': DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=0.5, random_state=0),
    'bagging (m = 12)': RandomForestRegressor(500, max_features=None, oob_score=True, random_state=0),
    'random forest (m = 4)': RandomForestRegressor(500, max_features=4, oob_score=True, random_state=0),
    'boosting (λ=0.01, d=3)': GradientBoostingRegressor(n_estimators=1000, learning_rate=0.01, max_depth=3, random_state=0)}
for name, m in models.items():
    m.fit(Xtr, ytr)
    oob = f"   OOB MSE {((m.oob_prediction_ - ytr) ** 2).mean():5.2f}" if hasattr(m, 'oob_prediction_') else ''
    print(f"{name:24s} test MSE {((m.predict(Xte) - yte) ** 2).mean():6.2f}{oob}")
rf = models['random forest (m = 4)']
imp = permutation_importance(rf, Xte, yte, n_repeats=20, random_state=0)
order = np.argsort(imp.importances_mean)[::-1][:4]
print("most important (permutation, test set):", ", ".join(f"{X.columns[i]} {imp.importances_mean[i]:.2f}" for i in order))
```

```text
least squares            test MSE  26.11
single tree (pruned)     test MSE  25.73
bagging (m = 12)         test MSE  16.22   OOB MSE  9.84
random forest (m = 4)    test MSE  16.45   OOB MSE  9.12
boosting (λ=0.01, d=3)   test MSE  14.91
most important (permutation, test set): lstat 0.36, rm 0.25, nox 0.02, dis 0.02
```

On this split, a single tree is no better than least squares (about 26), while every ensemble cuts the error by roughly 40 %: bagging 16.2, the random forest 16.5, boosting 14.9. With only 12 predictors, two of them dominant, decorrelating with m = 4 buys nothing over bagging here; boosting, tuned slowly with 1000 depth-3 trees, wins. The out-of-bag errors (about 9–10) are lower than the test errors because they estimate error on the training half, and with 253 tracts per half the two halves differ — a reminder that every error estimate has its own sampling variability. Permutation importance names the same two predictors a single tree would: lower-status share (lstat) and rooms per dwelling (rm).

{% include spec.html id="varimp" %}

An ensemble of 500 trees cannot be read like one tree. **Variable importance** summarises it: either the total decrease in RSS (or Gini) from splits on each predictor, averaged over trees, or — more reliably — how much the test error rises when a predictor’s values are randomly shuffled, breaking its link with the response.

```python
import numpy as np
from sklearn.model_selection import train_test_split
from ISLP import load_data
from ISLP.bart import BART
Boston = load_data('Boston')
X, y = Boston.drop(columns='medv').to_numpy(), Boston['medv'].to_numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0)
bart = BART(random_state=0, burnin=100, ndraw=200).fit(Xtr, ytr)
print(f"BART test MSE {((bart.predict(Xte) - yte) ** 2).mean():.2f}")
```

```text
BART test MSE 16.09
```

BART, with default priors and a short chain of 200 draws after 100 burn-in iterations, lands between bagging and boosting with no tuning at all.

<div class="callout practice"><span class="ct">Choosing among tree ensembles</span>
<p>Random forests are the safest default: hard to tune badly, OOB error for free, robust to noise. Boosting usually wins on accuracy once B, λ and depth are tuned — use early stopping. BART is competitive out of the box and gives uncertainty, at a higher computational cost. Any of them beats a single tree on accuracy; a single pruned tree beats all of them at being explained in a meeting.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>On large tabular benchmarks in 2022–2025 (Grinsztajn et al.; McElfresh et al.), tuned gradient-boosted trees still matched or beat deep networks, though tabular foundation models such as TabPFN now win on small data sets. What property of tabular data — irregular functions, uninformative features, rotation-dependence — gives trees their edge, and what would a network need to have it too?</p>
</div>

## Key Takeaways

- A tree partitions the predictor space by yes/no splits and predicts the mean (regression) or majority class (classification) in each box.
- Trees are grown greedily by recursive binary splitting, then pruned by cost-complexity with α chosen by cross-validation.
- Classification trees grow with Gini or entropy, which reward purity better than the error rate.
- Trees are readable and handle interactions and qualitative predictors, but have high variance.
- Bagging averages deep trees on bootstrap samples; OOB error validates it for free. Random forests decorrelate the trees by sampling m ≈ √p predictors per split.
- Boosting adds small trees fitted to residuals with shrinkage λ; tune B, λ and depth, since it can overfit. BART samples ensembles of small trees by MCMC.
- Variable importance (preferably permutation-based) summarises an ensemble.

## Check Yourself

<details class="check"><summary>Why grow a large tree and prune it, rather than stop when no split reduces RSS by much?</summary>
<p>Greedy growth is short-sighted: a split that barely helps may make possible a much better split below it. Growing large then pruning by cost complexity considers the subtree as a whole.</p></details>
<details class="check"><summary>Why does a random forest with m = √p usually beat bagging (m = p)?</summary>
<p>With m = p, a few strong predictors dominate the top splits of every tree, so the trees are highly correlated and averaging them removes less variance. Restricting each split to a random subset of predictors decorrelates the trees; the variance of their average falls further.</p></details>
<details class="check"><summary>Adding more trees never hurts bagging. Why can it hurt boosting?</summary>
<p>Bagged trees are identically distributed and averaged, so more of them only reduces variance. Boosted trees are added sequentially to fit residuals; with enough of them the model fits the noise in the training data. λ slows this down but does not stop it — hence CV or early stopping for B.</p></details>
<details class="check"><summary>Boosting with depth-1 trees is an additive model. Why?</summary>
<p>Each stump depends on one predictor, so a sum of stumps is a sum of functions of single predictors: f(x) = Σⱼ fⱼ(xⱼ), a GAM. Depth d allows interactions among up to d predictors.</p></details>
<details class="check"><summary>Impurity-based importance ranks a random ID column highly. Why, and what should you use instead?</summary>
<p>A high-cardinality or continuous predictor offers many cut-points, so it can always find splits that reduce impurity in the training data by chance. Permutation importance on held-out data measures the actual loss in accuracy when the predictor is scrambled, and a random ID scores near zero.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 8 structure; Hitters, Carseats, Boston |
| Classification and Regression Trees | Breiman, Friedman, Olshen & Stone, 1984 | [doi:10.1201/9781315139470](https://doi.org/10.1201/9781315139470) | CART, cost-complexity pruning |
| Bagging Predictors | Breiman, 1996 | [doi:10.1007/BF00058655](https://doi.org/10.1007/BF00058655) | Bagging |
| Random Forests | Breiman, 2001 | [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324) | Random forests, OOB, permutation importance |
| Greedy Function Approximation: A Gradient Boosting Machine | Friedman, 2001 | [doi:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451) | Gradient boosting; the Friedman benchmark used in the lab |
| BART: Bayesian Additive Regression Trees | Chipman, George & McCulloch, 2010 | [doi:10.1214/09-AOAS285](https://doi.org/10.1214/09-AOAS285) | BART |
| Why Do Tree-Based Models Still Outperform Deep Learning on Tabular Data? | Grinsztajn, Oyallon & Varoquaux, 2022 | [arXiv:2207.08815](https://arxiv.org/abs/2207.08815) | Trees vs networks on tabular data |

---

**Next:** [Chapter 9 — Support Vector Machines](09_support_vector_machines.md) — a different route to flexible boundaries: margins, slack and kernels.

[← Back to Contents](./README.md)
