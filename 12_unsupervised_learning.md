---
title: "Unsupervised Learning"
description: "Learning without a response: principal components analysis — loadings, scores, biplots, proportion of variance explained, PCA as the best low-rank approximation — matrix completion for missing values, and clustering by K-means and hierarchical methods with their choices of K, linkage, dissimilarity and scaling, on the College and NCI60 data."
islp: "Ch 12"
concepts: [pca, loadings, pve, lowrank, mcomplete, kmeans, hclust, linkage, dissim, clustprac]
related:
  - { id: math, why: "Eigenvectors, the SVD and the Eckart–Young theorem." }
  - { id: vectorization, why: "Distance matrices and the SVD as vectorized linear algebra." }
---

[← Back to Contents](./README.md)

# Unsupervised Learning

> **The one-sentence version:** With no response to predict, we look for structure in the predictors themselves — a few directions that capture most of their variation (principal components, which also fill in missing entries) and groups of similar observations (clustering) — knowing that, without an answer key, every result is a hypothesis to check rather than a fit to validate.

Everything so far has been supervised: there was a response, and the goal was to predict or explain it. Often there is no response, only a matrix of measurements — gene expression for cancer cell lines, purchase histories for shoppers, statistics for colleges — and the questions are exploratory. Is there an informative way to visualize the data? Are there subgroups among the observations or the variables? Unsupervised learning is harder in one specific way: there is no test error. A supervised model that predicts poorly is found out by cross-validation; an unsupervised analysis that finds meaningless structure is not.

## Principal components analysis

<details class="walk" id="walk-pca" data-walk="ml/pca"><summary>Principal components: the direction with the most variation</summary></details>

{% include spec.html id="pca" %}

With $$p$$ variables there are $$\binom p2$$ scatter plots — 153 for the 18 variables in the College data — and none of them shows the whole picture. **Principal components analysis** finds a small number of dimensions that are as interesting as possible, where interesting means *variable*. The first principal component is the normalized linear combination of the (centred) variables with the largest variance:

<div class="eqbox"><span class="ek">First principal component</span>

$$Z_1 = \phi_{11}X_1 + \phi_{21}X_2 + \cdots + \phi_{p1}X_p, \qquad \max_{\phi_{11}, \dots, \phi_{p1}}\;\frac1n\sum_{i=1}^n\Big(\sum_{j=1}^p\phi_{j1}x_{ij}\Big)^2 \;\;\text{s.t.}\;\; \sum_{j=1}^p\phi_{j1}^2 = 1.$$

<p>The second component maximises variance among combinations uncorrelated with the first, and so on. The loading vectors φ are the eigenvectors of the sample covariance matrix, or equivalently the right singular vectors of the centred data matrix.</p></div>

{% include spec.html id="loadings" %}

The **loadings** $$\phi_{jm}$$ say how much each variable contributes to component $$m$$; the **scores** $$z_{im}$$ place each observation on it. A **biplot** shows both: points for observations, arrows for variables, on the first two components. Loading vectors are unique only up to sign — flip one and the component is the same.

<div class="lab" data-lab="pca" id="lab-pca"><noscript>Interactive PCA lab: rotate a line through a two-dimensional cloud and watch the variance of the projections peak at the first principal component.</noscript></div>

```python
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ISLP import load_data
College = load_data('College')
X = College.drop(columns='Private')
Z = StandardScaler().fit_transform(X)
pca = PCA().fit(Z)
load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=['PC1', 'PC2'])
print("largest loadings on PC1:", load['PC1'].abs().sort_values(ascending=False).index[:5].tolist())
print("largest loadings on PC2:", load['PC2'].abs().sort_values(ascending=False).index[:5].tolist())
print(load.loc[['Apps', 'Enroll', 'F.Undergrad', 'Top10perc', 'Outstate', 'Expend', 'Grad.Rate']].round(2).to_string())
scores = pca.transform(Z)[:, :2]
for pc in range(2):
    r = {c: np.corrcoef(scores[:, pc], X[c])[0, 1] for c in ['Outstate', 'Grad.Rate', 'F.Undergrad', 'Apps']}
    print(f"PC{pc + 1} score correlates with: " + ", ".join(f"{c} {v:+.2f}" for c, v in r.items()))
print("private colleges, mean PC2 score:", round(float(scores[College.Private == 'Yes', 1].mean()), 2), " public:", round(float(scores[College.Private == 'No', 1].mean()), 2))
```

```text
largest loadings on PC1: ['Top10perc', 'Top25perc', 'Expend', 'PhD', 'Terminal']
largest loadings on PC2: ['F.Undergrad', 'Enroll', 'Accept', 'Apps', 'P.Undergrad']
              PC1   PC2
Apps         0.25  0.33
Enroll       0.18  0.40
F.Undergrad  0.15  0.42
Top10perc    0.35 -0.08
Outstate     0.29 -0.25
Expend       0.32 -0.13
Grad.Rate    0.25 -0.17
PC1 score correlates with: Outstate +0.69, Grad.Rate +0.59, F.Undergrad +0.36, Apps +0.58
PC2 score correlates with: Outstate -0.53, Grad.Rate -0.36, F.Undergrad +0.88, Apps +0.70
private colleges, mean PC2 score: -0.95  public: 2.52
```

The first component weights the measures of selectivity and spending — top-10 % and top-25 % students, expenditure per student, faculty with doctorates — so a high PC1 score means a selective, well-funded college, and it correlates 0.69 with out-of-state tuition. The second weights **size** — full-time undergraduates, enrolment, acceptances, applications — against tuition: large public universities score high, small private colleges low (mean PC2 of 2.5 for public against −0.95 for private). Two numbers per college summarise most of what the 17 variables say.

## How much variance is explained?

{% include spec.html id="pve" %}

How much information is lost by projecting onto the first few components? The **proportion of variance explained** by component $$m$$ is its variance over the total:

$$\mathrm{PVE}_m = \frac{\sum_{i=1}^n z_{im}^2}{\sum_{j=1}^p\sum_{i=1}^n x_{ij}^2}.$$

The PVEs sum to one. A **scree plot** shows them against $$m$$; one looks for an elbow, after which components add little.

<figure class="plate"><div class="fig" data-fig="scree"></div><figcaption>A scree plot (left) and the cumulative PVE (right) for a four-variable data set where the first two components carry 87 % of the variance.</figcaption></figure>

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from ISLP import load_data
College = load_data('College')
X = College.drop(columns='Private')
for label, data in [('standardized', StandardScaler().fit_transform(X)), ('raw units', X - X.mean())]:
    pve = PCA().fit(data).explained_variance_ratio_
    print(f"{label:12s} PVE of PC1–PC5: {np.round(pve[:5], 3)}   cumulative at 5: {pve[:5].sum():.3f}")
print("variances in raw units (largest three):", X.var().sort_values(ascending=False).round(0).head(3).to_dict())
```

```text
standardized PVE of PC1–PC5: [0.32  0.263 0.069 0.059 0.055]   cumulative at 5: 0.767
raw units    PVE of PC1–PC5: [0.464 0.407 0.067 0.031 0.016]   cumulative at 5: 0.985
variances in raw units (largest three): {'Expend': 27266866.0, 'F.Undergrad': 23526579.0, 'Outstate': 16184662.0}
```

Standardized, the first two components explain 58 % of the variance and the elbow comes after the second; five components reach 77 %. In raw units the first two appear to explain 87 % — but only because expenditure, full-time undergraduates and out-of-state tuition have variances in the tens of millions, so those three variables are the components. The numbers look better and mean less.

**Scaling matters.** In raw units, PC1 is essentially whichever variables have the largest variances — applications and undergraduate numbers, measured in thousands — whatever their meaning. Standardize unless all variables share the same units. Deciding how many components to keep has no objective answer when PCA is used for exploration; if the components feed a supervised method (PCR, Chapter 6), choose their number by cross-validation.

## PCA as low-rank approximation

<details class="walk" id="walk-svd" data-walk="prune/svd"><summary>Truncated SVD: one large matrix becomes two thin ones</summary></details>

{% include spec.html id="lowrank" %}

There is a second, equally useful reading. The first $$M$$ score and loading vectors give the best $$M$$-dimensional approximation of the data in squared error:

$$\min_{\mathbf A \in \mathbb R^{n\times M},\, \mathbf B \in \mathbb R^{p\times M}}\;\sum_{j=1}^p\sum_{i=1}^n\Big(x_{ij} - \sum_{m=1}^M a_{im}b_{jm}\Big)^2$$

is solved by the scores and loadings (the Eckart–Young theorem). With $$M = \min(n-1, p)$$ the approximation is exact. The first component is the line closest to the data; the first two span the closest plane — which is why maximising variance and minimising distance to the subspace are the same problem, as the lab shows.

## Missing values and matrix completion

{% include spec.html id="mcomplete" %}

Real data matrices have holes. Dropping incomplete rows wastes data; filling each hole with its column mean ignores the correlations that make the other columns informative. **Matrix completion** uses those correlations: fit a low-rank approximation to the *observed* entries only,

$$\min_{\mathbf A, \mathbf B}\;\sum_{(i,j)\in\mathcal O}\Big(x_{ij} - \sum_{m=1}^M a_{im}b_{jm}\Big)^2,$$

and predict each missing $$x_{ij}$$ by $$\sum_m \hat a_{im}\hat b_{jm}$$. A simple iterative algorithm does it: fill the holes with column means, compute a rank-$$M$$ SVD, replace the missing entries by the approximation, repeat. The same idea, at the scale of millions of users and films, drove the Netflix Prize.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from ISLP import load_data
College = load_data('College')
X = StandardScaler().fit_transform(College.drop(columns='Private'))
rng = np.random.default_rng(1)
miss = rng.random(X.shape) < 0.2                            # hide 20% of the entries at random
Xm = np.where(miss, np.nan, X)
def complete(Xm, M, iters=100):
    Xhat = np.where(np.isnan(Xm), np.nanmean(Xm, axis=0), Xm)
    for _ in range(iters):
        U, d, Vt = np.linalg.svd(Xhat - Xhat.mean(0), full_matrices=False)
        approx = Xhat.mean(0) + (U[:, :M] * d[:M]) @ Vt[:M]
        Xhat = np.where(np.isnan(Xm), approx, Xm)
    return Xhat
mean_fill = np.where(miss, np.nanmean(Xm, axis=0), Xm)
print(f"mean imputation         : correlation with the hidden truth {np.corrcoef(mean_fill[miss], X[miss])[0, 1]:.3f}")
for M in [1, 2, 4, 8]:
    est = complete(Xm, M)
    print(f"matrix completion, M = {M} : correlation with the hidden truth {np.corrcoef(est[miss], X[miss])[0, 1]:.3f}")
```

```text
mean imputation         : correlation with the hidden truth -0.062
matrix completion, M = 1 : correlation with the hidden truth 0.465
matrix completion, M = 2 : correlation with the hidden truth 0.693
matrix completion, M = 4 : correlation with the hidden truth 0.496
matrix completion, M = 8 : correlation with the hidden truth 0.338
```

Mean imputation carries no information about the hidden entries — its correlation with them is essentially zero. A rank-2 completion recovers them with correlation 0.69, using the correlations among the other 16 variables. More components fit the observed entries better but start fitting their noise: rank 4 and rank 8 are worse. The rank is a tuning parameter, and holding out a few observed entries to choose it is cross-validation again.

## Clustering

Clustering looks for subgroups — clusters — of observations that are similar to each other and different from the rest. PCA finds a low-dimensional representation that explains variance; clustering finds homogeneous groups. Both are useful for the same data: cancer subtypes among tumour samples, market segments among customers.

<details class="walk" id="walk-kmeans" data-walk="ml/kmeans"><summary>K-means: move the centres until nothing changes</summary></details>

### K-means clustering

{% include spec.html id="kmeans" %}

K-means partitions the observations into a pre-specified number $$K$$ of non-overlapping clusters, chosen to make the total **within-cluster variation** as small as possible:

$$\min_{C_1, \dots, C_K}\;\sum_{k=1}^K\frac{1}{|C_k|}\sum_{i, i' \in C_k}\sum_{j=1}^p(x_{ij} - x_{i'j})^2.$$

There are almost $$K^n$$ partitions, so the global optimum is out of reach. **Lloyd’s algorithm** finds a local one by alternating two steps, each of which can only decrease the objective.

<figure class="algo" data-fig="kmeans" data-intro="K-means with K = 3. The objective falls at every step, so the algorithm converges — to a local optimum that depends on the start.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">K-means (Lloyd’s algorithm)</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>data x₁ … xₙ (scaled), number of clusters K</div>
<ol class="algo-lines">
<li data-s="0" data-note="Random initial labels (or random initial centroids, or k-means++ seeding, which spreads them out).">assign each observation a random cluster in 1 … K</li>
<li data-s="1" data-note="The centroid of cluster k is the vector of p feature means of its observations. Moving to the mean minimises the within-cluster sum of squares for fixed labels.">repeat: for each cluster, compute its centroid</li>
<li class="i1" data-s="2" data-note="Each observation joins the cluster with the nearest centroid (Euclidean distance) — the best label for fixed centroids.">assign each observation to its nearest centroid</li>
<li data-s="5" data-note="Neither step can increase the objective, and there are finitely many partitions, so the algorithm stops. The result depends on the start — run it from many (20–50) and keep the best.">until the labels stop changing</li>
</ol>
<div class="algo-sig"><b>out</b>K clusters and their centroids — a local optimum</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

<div class="lab" data-lab="kmeans" id="lab-kmeans"><noscript>Interactive K-means lab: step through Lloyd’s algorithm and compare random starts.</noscript></div>

### Hierarchical clustering

{% include spec.html id="hclust" %}

K-means needs $$K$$ in advance. **Hierarchical clustering** does not: it builds a tree of nested clusters, the **dendrogram**, from which any number of clusters can be read by cutting at a height. The agglomerative (bottom-up) version starts with each observation as its own cluster and repeatedly fuses the two most similar clusters. The height of each fusion records how dissimilar the merged groups were. Observations that fuse near the bottom are similar; two leaves drawn next to each other are not necessarily close — the horizontal order is arbitrary within each fusion.

<figure class="algo" data-fig="hclust" data-intro="Agglomerative clustering of nine points with complete linkage: each step fuses the two closest clusters and draws the fusion in the dendrogram at the height where it happened.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Agglomerative hierarchical clustering</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>n observations, a dissimilarity, a linkage</div>
<ol class="algo-lines">
<li data-s="0" data-note="n clusters of one; compute all n(n − 1)/2 pairwise dissimilarities.">start with n singleton clusters</li>
<li data-s="1" data-note="The pair with the smallest dissimilarity — between clusters, as defined by the linkage — fuses first.">for i = n, n − 1, …, 2:</li>
<li class="i1" data-s="2" data-note="Record the fusion height: the dendrogram’s vertical axis.">fuse the two least dissimilar clusters ;  record the height</li>
<li class="i1" data-s="4" data-note="Update the dissimilarities between the new cluster and the rest using the linkage rule (max, min, mean or centroid distance).">recompute cluster–cluster dissimilarities by the linkage</li>
<li data-s="6" data-note="One tree gives every number of clusters: cut it horizontally at the height that gives the grouping you want.">cut the dendrogram at a chosen height</li>
</ol>
<div class="algo-sig"><b>out</b>a dendrogram; clusters for any cut height</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

{% include spec.html id="linkage" %}

<figure class="plate"><div class="fig" data-fig="linkages"></div><figcaption>Four ways to measure the dissimilarity between two groups of points: the largest pairwise distance (complete), the smallest (single), the mean of all pairs (average), or the distance between centroids.</figcaption></figure>

Complete and average linkage tend to give balanced, compact clusters; single linkage chains, producing one large cluster with stragglers; centroid linkage can produce **inversions**, fusions lower than earlier ones, which make the dendrogram hard to read.

<div class="lab" data-lab="hclust" id="lab-hclust"><noscript>Interactive hierarchical-clustering lab: four linkages and a movable cut height on a dendrogram of sixteen points.</noscript></div>

{% include spec.html id="dissim" %}

The choice of dissimilarity matters as much as the algorithm. Euclidean distance groups observations with similar *values*; **correlation-based distance** groups those with similar *profiles* across the variables, regardless of their overall level — shoppers who buy the same kinds of items, whether they buy few or many.

### Clustering the NCI60 cell lines

The NCI60 data hold expression measurements for 6830 genes on 64 cancer cell lines of 14 types. The types are known, but we cluster without them and then ask whether the clusters recover them.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
from ISLP import load_data
nci = load_data('NCI60')
X = StandardScaler().fit_transform(nci['data'])
labels = nci['labels'].iloc[:, 0].to_numpy()
pve = PCA().fit(X).explained_variance_ratio_
print(f"PVE of the first 7 components: {pve[:7].sum():.3f};  PC1 alone: {pve[0]:.3f}")
for method in ['complete', 'average', 'single']:
    cl = fcluster(linkage(X, method=method), t=4, criterion='maxclust')
    print(f"{method:8s} linkage, cut at 4 clusters: sizes {sorted(np.bincount(cl)[1:].tolist(), reverse=True)}")
hc = fcluster(linkage(X, method='complete'), t=4, criterion='maxclust')
print(pd.crosstab(hc, labels).loc[:, ['BREAST', 'CNS', 'COLON', 'LEUKEMIA', 'MELANOMA', 'NSCLC', 'OVARIAN', 'RENAL']].to_string())
km = KMeans(4, n_init=50, random_state=0).fit(X)
print("K-means (K = 4) vs complete-linkage clusters:")
print(pd.crosstab(km.labels_, hc).to_string())
```

```text
PVE of the first 7 components: 0.385;  PC1 alone: 0.114
complete linkage, cut at 4 clusters: sizes [40, 9, 8, 7]
average  linkage, cut at 4 clusters: sizes [54, 8, 1, 1]
single   linkage, cut at 4 clusters: sizes [61, 1, 1, 1]
col_0  BREAST  CNS  COLON  LEUKEMIA  MELANOMA  NSCLC  OVARIAN  RENAL
row_0                                                               
1           3    2      0         0         0      1        0      1
2           2    3      2         0         8      8        6      8
3           2    0      5         0         0      0        0      0
4           0    0      0         6         0      0        0      0
K-means (K = 4) vs complete-linkage clusters:
col_0  1   2  3  4
row_0             
0      0  13  9  1
1      7  18  0  0
2      0   0  0  7
3      0   9  0  0
```

The first seven components capture only 39 % of the variance — 6830 genes do not reduce to a few directions — yet the clusters are informative. Complete linkage gives four groups of reasonable size; average linkage puts 54 of 64 lines in one cluster, and single linkage chains 61 together, exactly the behaviour described above. In the complete-linkage clusters, all six leukaemia lines form a cluster of their own and five of the seven colon lines another, while melanoma, renal, ovarian and lung lines mix in the largest cluster. K-means with K = 4 agrees on the leukaemia cluster but splits the large group differently — two reasonable methods, two partially different answers.

{% include spec.html id="clustprac" %}

<div class="callout pitfall"><span class="ct">Small decisions, big consequences</span>
<p>Should the variables be scaled? Euclidean or correlation distance? Which linkage? Where to cut? What K? Each choice changes the answer, and there is no test error to arbitrate. Clustering also forces every observation into a cluster, so outliers distort the groups. Cluster subsets of the data and see whether the groups persist; try several choices and report the structure that survives them; treat the clusters as a starting point for scientific hypotheses, not as the truth.</p>
</div>

<div class="callout ponder"><span class="ct">Open question</span>
<p>Clustering will find clusters in data drawn from a single Gaussian. The gap statistic, the silhouette, consensus clustering and significance tests for hierarchical clusters (SigClust) all try to say whether the found structure is real. Given that the NCI60 types are known here, how would you decide which of these tools you trust on a new data set where they are not?</p>
</div>

## Key Takeaways

- Unsupervised learning finds structure in X without a response; with no test error, results must be checked for stability rather than accuracy.
- PCA finds orthogonal directions of maximal variance; loadings describe variables, scores describe observations; a biplot shows both.
- The proportion of variance explained and the scree plot guide how many components to look at; standardize variables unless they share units.
- The first M components give the best rank-M approximation of the data; iterating that approximation on observed entries completes a matrix with missing values.
- K-means minimises within-cluster variation by alternating assignment and centroid steps; run many starts.
- Hierarchical clustering builds a dendrogram; linkage (complete, average, single, centroid) and dissimilarity (Euclidean, correlation) shape the result.
- Scaling, dissimilarity, linkage, K and cut height all matter; validate clusters by robustness.

## Check Yourself

<details class="check"><summary>Why are principal component loading vectors only defined up to sign?</summary>
<p>Flipping φ to −φ flips every score but leaves the variance of the projection — the quantity maximised — unchanged. Both describe the same direction in feature space.</p></details>
<details class="check"><summary>Applications are measured in thousands and graduation rate in percent. What happens to PCA without standardization?</summary>
<p>The variance of applications is millions of times larger, so PC1 essentially becomes the applications axis (and other large-unit variables) — a statement about units, not structure. Standardizing gives every variable equal initial weight.</p></details>
<details class="check"><summary>Why can K-means not increase its objective from one step to the next?</summary>
<p>For fixed labels, the cluster means minimise the within-cluster sum of squares; for fixed means, assigning each point to its nearest mean minimises it. Each step solves its half of the problem exactly, so the objective is non-increasing.</p></details>
<details class="check"><summary>Two leaves are adjacent at the bottom of a dendrogram. Are they similar?</summary>
<p>Not necessarily. Similarity is read from the height at which their branches fuse. Adjacent leaves may fuse only at the top of the tree; the left-to-right order is arbitrary within each fusion.</p></details>
<details class="check"><summary>Why might complete and single linkage give very different clusterings of the same data?</summary>
<p>Single linkage merges groups if any pair of points is close, so clusters grow by chaining through nearby points and can become elongated; complete linkage requires all pairs to be close, favouring compact, similarly sized clusters.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 12 structure; NCI60 |
| On Lines and Planes of Closest Fit to Systems of Points in Space | Pearson, 1901 | [doi:10.1080/14786440109462720](https://doi.org/10.1080/14786440109462720) | Principal components |
| The Approximation of One Matrix by Another of Lower Rank | Eckart & Young, 1936 | [doi:10.1007/BF02288367](https://doi.org/10.1007/BF02288367) | Low-rank approximation |
| Spectral Regularization Algorithms for Learning Large Incomplete Matrices | Mazumder, Hastie & Tibshirani, 2010 | [JMLR 11](https://jmlr.org/papers/v11/mazumder10a.html) | Matrix completion (soft-impute) |
| Least Squares Quantization in PCM | Lloyd, 1982 (written 1957) | [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489) | K-means algorithm |
| Hierarchical Clustering Schemes | Johnson, 1967 | [doi:10.1007/BF02289588](https://doi.org/10.1007/BF02289588) | Agglomerative clustering |
| Estimating the Number of Clusters via the Gap Statistic | Tibshirani, Walther & Hastie, 2001 | [doi:10.1111/1467-9868.00293](https://doi.org/10.1111/1467-9868.00293) | Choosing K |

---

**Next:** [Chapter 13 — Multiple Testing](13_multiple_testing.md) — what changes when you test not one hypothesis but thousands.

[← Back to Contents](./README.md)
