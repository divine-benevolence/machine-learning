---
title: "Deep Learning"
description: "Neural networks from one hidden layer to many: activations, softmax outputs, convolutional networks with pooling, augmentation and pretrained models, bag-of-words and embeddings, recurrent networks and autoregressive forecasting, fitting by backpropagation and stochastic gradient descent, dropout and early stopping, when deep learning is the right tool, and interpolation with double descent."
islp: "Ch 10"
concepts: [snn, activation, mlp, cnn, pool, augment, pretrain, bow, rnn, arts, attention, backprop, sgd, dropout, earlystop, ddescent]
related:
  - { id: pytorch, why: "Writing, training and debugging the networks of this chapter in PyTorch." }
  - { id: langmod, why: "Where attention and RNNs led: how language models are built." }
  - { id: vision, why: "Convolutional networks and their successors for images." }
  - { id: model-opt, why: "Making trained networks smaller and faster." }
---

[← Back to Contents](./README.md)

# Deep Learning

> **The one-sentence version:** A neural network is a regression on features it learns for itself — each hidden unit a non-linear function of a linear combination of the inputs, layers stacked so later features are built from earlier ones — fitted by gradient descent with gradients from backpropagation, regularized hard, and shaped (convolutions for images, recurrence for sequences) to the structure of the data.

Neural networks rose in the late 1980s, fell out of fashion as SVMs, boosting and random forests proved more reliable, and returned after 2010 as **deep learning**, when large labelled data sets, GPUs and a few key ideas made them the best methods for images, speech and text. This chapter builds them from the regression models of earlier chapters and keeps the statistician’s questions in view: how many parameters, how much data, how is overfitting controlled, and when is a simpler method just as good.

## A single-layer network

{% include spec.html id="snn" %}

A network with one hidden layer of $$K$$ units takes the $$p$$ inputs, forms $$K$$ linear combinations, passes each through a non-linear **activation function** $$g$$, and combines the results linearly:

<div class="eqbox"><span class="ek">Single hidden layer</span>

$$f(X) = \beta_0 + \sum_{k=1}^K\beta_kA_k, \qquad A_k = g\Big(w_{k0} + \sum_{j=1}^pw_{kj}X_j\Big).$$

<p>The Aₖ are learned features — basis functions, as in Chapter 7, but with their shapes fitted to the data rather than chosen in advance. The model has K(p + 1) + K + 1 parameters.</p></div>

<figure class="plate"><div class="fig" data-fig="nnarch"></div><figcaption>A single-layer network with p = 4 inputs and K = 5 hidden units: 31 parameters. Every arrow is a weight.</figcaption></figure>

{% include spec.html id="activation" %}

Without the non-linearity $$g$$ the model collapses to a linear model, however many units it has. Early networks used the sigmoid $$g(z) = 1/(1 + e^{-z})$$; modern ones use the **rectified linear unit**, $$g(z) = \max(0, z)$$, which is cheap and whose gradient does not vanish for positive $$z$$. A ReLU network is a piecewise-linear function — each unit adds a hinge along a hyperplane — and with enough units it can approximate any continuous function.

<div class="lab" data-lab="nn" id="lab-nn"><noscript>Interactive neural-network lab: a one-hidden-layer network learning a curved boundary by gradient descent.</noscript></div>

On a small tabular problem, the comparison with simpler methods is sobering. Hitters again, predicting salary from 19 statistics:

```python
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from ISLP import load_data
Hitters = load_data('Hitters').dropna()
y = Hitters['Salary'].to_numpy()
X = pd.get_dummies(Hitters.drop(columns='Salary'), drop_first=True).astype(float).to_numpy()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=1/3, random_state=1)
models = {'least squares': LinearRegression(),
          'lasso (CV)': LassoCV(cv=5, max_iter=50000),
          'network, 50 ReLU units': MLPRegressor(hidden_layer_sizes=(50,), alpha=1.0, learning_rate_init=0.01, max_iter=5000,
                                                 early_stopping=True, validation_fraction=0.2, n_iter_no_change=50, random_state=0)}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(Xtr, ytr)
    print(f"{name:24s} test mean absolute error {np.abs(pipe.predict(Xte) - yte).mean():6.1f}")
print(f"parameters in the network: {19 * 50 + 50 + 50 + 1}  vs  observations used to fit it: {len(ytr)}")
```

```text
least squares            test mean absolute error  259.7
lasso (CV)               test mean absolute error  247.9
network, 50 ReLU units   test mean absolute error  264.1
parameters in the network: 1051  vs  observations used to fit it: 175
```

On a third of the players held out, the network’s mean absolute error (264 thousand dollars) is no better than least squares (260) and worse than the lasso (248). With 1051 parameters fitted to 175 salaries — heavily regularized, with early stopping — it has nothing to offer over a linear model on this problem. ISLP reports the same ranking.

## Multilayer networks and softmax outputs

{% include spec.html id="mlp" %}

Modern networks stack several hidden layers, each computing features of the previous layer’s features. For a $$K$$-class problem the output layer has $$K$$ units, $$Z_1, \dots, Z_K$$, turned into probabilities by the **softmax** of multinomial logistic regression (Chapter 4), and the network is fitted by minimising the **cross-entropy**

$$-\sum_{i=1}^n\sum_{m=1}^K y_{im}\log f_m(x_i), \qquad f_m(X) = \frac{e^{Z_m}}{\sum_l e^{Z_l}}.$$

Depth is not strictly necessary — one wide layer can approximate anything — but in practice depth lets a network build hierarchical features far more economically. The canonical example is handwritten digits:

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
X, y = load_digits(return_X_y=True)                         # 1797 images, 8 x 8 pixels, 10 classes
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
models = {'multinomial logistic': LogisticRegression(max_iter=5000, C=0.1),
          '1 hidden layer (64)': MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=2000, random_state=0),
          '2 hidden layers (128, 64)': MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=2000, random_state=0)}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(Xtr, ytr)
    n_par = sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_) if hasattr(m, 'coefs_') else m.coef_.size + m.intercept_.size
    print(f"{name:26s} {n_par:6d} parameters   test error {1 - pipe.score(Xte, yte):.3f}")
```

```text
multinomial logistic          650 parameters   test error 0.037
1 hidden layer (64)          4810 parameters   test error 0.034
2 hidden layers (128, 64)   17226 parameters   test error 0.027
```

On 900 training digits of 8 × 8 pixels, multinomial logistic regression already makes only 3.7 % test errors; one hidden layer of 64 units gets 3.4 %, two layers 2.7 %. The gains are real but modest at this scale. On 28 × 28 MNIST with 60 000 training images the gap is larger — ISLP reports about 7 % for multinomial logistic regression against about 2 % for a regularized two-layer network — because the network has the data to learn its features.

## Convolutional neural networks

<details class="walk" id="walk-conv2d" data-walk="vision/conv2d"><summary>Convolution: one small window, moved over the image</summary></details>

{% include spec.html id="cnn" %}

Images have structure a fully connected network ignores: nearby pixels are related, and a pattern means the same thing wherever it appears. **Convolutional neural networks** build that in. A **convolution layer** slides small filters over the image; a **pooling layer** condenses the result; stacks of the two turn pixels into edges, edges into textures, textures into object parts, and a final fully connected layer with a softmax classifies.

{% include spec.html id="pool" %}

<figure class="plate"><div class="fig" data-fig="conv"></div><figcaption>A 3 × 3 vertical-edge filter applied at every position of an 8 × 8 image produces a 6 × 6 feature map (rose for positive response, blue for negative); 2 × 2 max pooling keeps the strongest response in each block. In a CNN the filter weights are learned, and each layer has dozens to hundreds of filters.</figcaption></figure>

The economy is the point: a 3 × 3 filter has 9 weights however large the image, shared across all positions, where a fully connected layer from a 32 × 32 × 3 image to 1000 units has three million. Convolution in a few lines of NumPy, on a real digit:

```python
import numpy as np
from sklearn.datasets import load_digits
img = load_digits().images[0]                                  # an 8 x 8 image of a zero
filters = {'vertical edges': np.array([[-1, 0, 1]] * 3), 'horizontal edges': np.array([[-1, 0, 1]] * 3).T}
def conv2d(x, w):                                              # 'valid' convolution (cross-correlation, as in CNNs)
    h, k = x.shape[0] - w.shape[0] + 1, w.shape[0]
    return np.array([[np.sum(x[i:i + k, j:j + k] * w) for j in range(h)] for i in range(h)])
def maxpool(x):
    return x[:x.shape[0] // 2 * 2, :x.shape[1] // 2 * 2].reshape(x.shape[0] // 2, 2, -1, 2).max(axis=(1, 3))
for name, w in filters.items():
    fm = np.maximum(conv2d(img, w), 0)                          # ReLU after the convolution
    print(f"{name}: feature map {fm.shape}, pooled {maxpool(fm).shape}, strongest response {fm.max():.0f} at {tuple(int(i) for i in np.unravel_index(fm.argmax(), fm.shape))}")
print("pooled vertical-edge map:\n", maxpool(np.maximum(conv2d(img, filters['vertical edges']), 0)).astype(int))
```

```text
vertical edges: feature map (6, 6), pooled (3, 3), strongest response 40 at (1, 0)
horizontal edges: feature map (6, 6), pooled (3, 3), strongest response 21 at (4, 2)
pooled vertical-edge map:
 [[40 17 11]
 [35 29 24]
 [33 28  4]]
```

The filter responds most strongly at the left edge of the zero, where dark pixels meet the light background; pooling reduces the 6 × 6 map to 3 × 3 while keeping those responses. A CNN learns dozens of such filters per layer instead of being handed them.

{% include spec.html id="augment" %}

{% include spec.html id="pretrain" %}

Two practical ideas make CNNs work on modest data. **Data augmentation** multiplies each training image by random label-preserving distortions — crops, shifts, flips, small rotations, colour changes — so the network learns which variations do not matter. **Pretraining** goes further: networks trained on ImageNet’s 1.2 million images learn general-purpose filters, and their layers can be reused, retraining only the final layer (or fine-tuning everything gently) on a few hundred images of your own.

```python
# no-run — needs PyTorch and torchvision (pip install torch torchvision)
import torch, torch.nn as nn
from torchvision import models, transforms
augment = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                              transforms.ColorJitter(0.2, 0.2), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
net = models.resnet50(weights='IMAGENET1K_V2')              # 25.6M parameters learned on ImageNet
for p in net.parameters():
    p.requires_grad = False                                 # freeze the pretrained feature extractor
net.fc = nn.Linear(net.fc.in_features, 5)                   # new head for your 5 classes: 10 245 parameters to train
opt = torch.optim.AdamW(net.fc.parameters(), lr=1e-3, weight_decay=1e-4)
```

## Document classification

{% include spec.html id="bow" %}

Text must become numbers. The simplest featurization is the **bag of words**: fix a dictionary of the $$D$$ most frequent words (say 10 000) and represent each document by a binary (or count) vector of length $$D$$ recording which words appear. Order is lost — “not good” and “good, not” look the same — but on tasks like sentiment classification a lasso-penalized logistic regression on this sparse matrix is a strong, fast baseline, often within a point or two of a network. Richer representations map each word to a dense **embedding** vector learned so that words used in similar contexts are close.

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
docs = ["a gripping, beautiful film", "dull, slow and far too long", "beautiful performances, gripping plot",
        "too long and dull", "a slow start but a beautiful ending", "far too dull to recommend",
        "gripping from start to end", "slow, long, dull plot"]
y = np.array([1, 0, 1, 0, 1, 0, 1, 0])                      # 1 = positive review
vec = CountVectorizer(binary=True)
X = vec.fit_transform(docs)
print(f"{X.shape[0]} documents x {X.shape[1]}-word dictionary; matrix is {100 * (1 - X.nnz / np.prod(X.shape)):.0f}% zeros")
clf = LogisticRegression(l1_ratio=1, C=10, solver='liblinear', random_state=0).fit(X, y)
w = dict(zip(vec.get_feature_names_out(), clf.coef_.ravel()))
print("non-zero lasso weights:", {k: round(float(v), 2) for k, v in sorted(w.items(), key=lambda kv: kv[1]) if v != 0})
```

```text
8 documents x 18-word dictionary; matrix is 75% zeros
non-zero lasso weights: {'dull': -3.66, 'start': 1.11, 'beautiful': 1.83, 'gripping': 1.83}
```

Eighteen distinct words already make a matrix that is three-quarters zeros; a real 10 000-word dictionary on movie reviews is over 99 % zeros, which is why sparse-matrix storage and the lasso suit it. Even on eight toy reviews the lasso keeps only four words, with the signs you would expect — “dull” strongly negative, “beautiful” and “gripping” positive.

## Recurrent neural networks

{% include spec.html id="rnn" %}

A document, a sentence, a time series and a recording are **sequences**, and order matters. A **recurrent neural network** processes a sequence $$X_1, X_2, \dots, X_L$$ one element at a time, carrying a hidden state that summarises everything seen so far:

$$A_\ell = g\big(w_0 + \mathbf WX_\ell + \mathbf UA_{\ell-1}\big), \qquad O_\ell = \beta_0 + \beta^\top A_\ell.$$

The same weights $$\mathbf W$$, $$\mathbf U$$, $$\beta$$ are used at every step — weight sharing again, this time across time. For document classification only the last output $$O_L$$ matters. Plain RNNs struggle to carry information across long gaps (the gradient through many multiplications by $$\mathbf U$$ vanishes or explodes); **LSTM** cells add gates that decide what to keep, forget and output.

<figure class="plate"><div class="fig" data-fig="rnn"></div><figcaption>An RNN unrolled over a sequence of length five. Each step combines the new input (through W) with the previous state (through U); one set of weights serves every step.</figcaption></figure>

{% include spec.html id="arts" %}

ISLP’s time-series example forecasts daily trading volume on the New York Stock Exchange from the previous days’ volume, returns and volatility. The baseline every network must beat is a linear **autoregression** on $$L$$ lags:

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from ISLP import load_data
NYSE = load_data('NYSE')
cols = ['DJ_return', 'log_volume', 'log_volatility']
lagged = pd.concat({f'{c}_lag{l}': NYSE[c].shift(l) for c in cols for l in range(1, 6)}, axis=1)
X = pd.concat([lagged, pd.get_dummies(NYSE['day_of_week'], drop_first=True).astype(float)], axis=1).iloc[5:]
y = NYSE['log_volume'].iloc[5:]
train = NYSE['train'].iloc[5:].to_numpy()                   # 1962–1980 train, 1980–1986 test: never shuffle time
fit = LinearRegression().fit(X[train], y[train])
r2 = lambda yt, yp: 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
print(f"AR(5) with returns, volatility and day of week: test R² = {r2(y[~train], fit.predict(X[~train])):.3f}")
naive = r2(y[~train].to_numpy(), X.loc[~train, 'log_volume_lag1'].to_numpy())
print(f"'tomorrow = today' naive forecast:               test R² = {naive:.3f}")
```

```text
AR(5) with returns, volatility and day of week: test R² = 0.460
'tomorrow = today' naive forecast:               test R² = 0.180
```

A linear model on five lags of volume, returns and volatility, plus the day of the week, explains 46 % of the variance of next-day log volume in the test years — far better than simply repeating today’s value (18 %). The test period was never seen during fitting, and observations stay in time order.

ISLP reports that an RNN on the same five lags reaches about the same test R² as this linear model, and adding the day of the week helps both. The lesson generalizes: on short, noisy financial series a linear autoregression is very hard to beat, and the network’s cost is only worth paying when the data are long and rich.

{% include spec.html id="attention" %}

Since 2017, sequence modelling has been dominated by **attention**: rather than pass a hidden state from step to step, each position computes a weighted average of every other position, with weights given by learned query–key similarities. Transformers stack attention layers, process all positions in parallel, and — pretrained on vast text corpora — underlie modern language models. They are beyond ISLP’s core coverage; the [Language Modelling](https://divine-benevolence.github.io/language-modelling/) guide takes the story on.

## When to use deep learning

Networks shine when the signal-to-noise ratio is high, the data are large, and the inputs have structure a convolution or recurrence can exploit — images, audio, text. On tabular data with modest $$n$$, a lasso, a GAM or a boosted ensemble is usually as accurate, far cheaper and easier to explain. ISLP’s advice, which the Hitters comparison above illustrates, is Occam’s razor: if a simpler method performs as well, use it.

## Fitting a network

<details class="walk" id="walk-backprop" data-walk="train/backprop"><summary>Backpropagation through two layers, number by number</summary></details>

{% include spec.html id="backprop" %}

Fitting minimises a loss $$R(\theta) = \frac12\sum_i(y_i - f_\theta(x_i))^2$$ (or the cross-entropy) over all the weights θ. The objective is **non-convex** — there are many local minima — and has thousands to billions of parameters, so it is minimised by gradient descent from a random start. **Backpropagation** computes the gradient efficiently: a forward pass computes every unit’s activation, then the chain rule propagates the error backward, layer by layer, reusing the stored activations.

<figure class="algo" data-fig="backprop" data-intro="One gradient step for a network with one hidden layer and squared-error loss. Backpropagation costs about twice a forward pass, however many weights there are.">
<figcaption><span class="algo-no">Algorithm</span><span class="algo-title">Backpropagation and a gradient step</span></figcaption>
<div class="algo-body">
<div class="algo-code">
<div class="algo-sig"><b>in</b>weights w, β; a minibatch of (xᵢ, yᵢ); learning rate ρ</div>
<ol class="algo-lines">
<li data-s="0" data-note="Random initialization, small and symmetric-breaking: if every weight started equal, every hidden unit would compute the same thing forever.">initialise weights at small random values</li>
<li data-s="1" data-note="Forward pass: store every zₖ and Aₖ — the backward pass needs them.">forward: zᵢₖ = wₖ₀ + Σⱼ wₖⱼxᵢⱼ ;  Aᵢₖ = g(zᵢₖ) ;  f(xᵢ) = β₀ + Σₖ βₖAᵢₖ</li>
<li data-s="2" data-note="The loss for this minibatch.">loss: R = ½ Σᵢ (yᵢ − f(xᵢ))²</li>
<li data-s="3" data-note="Output layer: ∂R/∂βₖ = −Σᵢ (yᵢ − f(xᵢ)) Aᵢₖ — the residual times the feature, as in least squares.">backward: δᵢ = −(yᵢ − f(xᵢ)) ;  ∂R/∂βₖ = Σᵢ δᵢAᵢₖ</li>
<li data-s="3" data-note="Hidden layer, by the chain rule: the error δᵢ is passed back through βₖ and the slope of the activation g′(zᵢₖ). For ReLU, g′ is 0 or 1.">∂R/∂wₖⱼ = Σᵢ δᵢ βₖ g′(zᵢₖ) xᵢⱼ</li>
<li data-s="4" data-note="Gradient descent step. With SGD the sums run over a random minibatch rather than all n observations.">update: θ ← θ − ρ ∇R(θ)</li>
</ol>
<div class="algo-sig"><b>out</b>updated weights; repeat over minibatches and epochs</div>
</div>
<div class="algo-note"><div class="algo-fig"></div></div>
</div>
</figure>

{% include spec.html id="sgd" %}

With large $$n$$, computing the full gradient at every step is wasteful. **Stochastic gradient descent** uses a small random **minibatch** (say 128 observations) for each step; one pass through the data is an **epoch**. Each step is noisy but cheap, and the noise itself acts as a regularizer. Here is the whole algorithm in NumPy, with the backpropagated gradient checked against finite differences:

```python
import numpy as np
rng = np.random.default_rng(0)
n, p, K = 400, 2, 16
X = rng.uniform(-2, 2, (n, p))
y = np.sin(X[:, 0]) * np.cos(X[:, 1]) + 0.1 * rng.standard_normal(n)
W, w0 = rng.normal(0, 1, (K, p)), np.zeros(K)
beta, b0 = rng.normal(0, 1 / np.sqrt(K), K), 0.0
def forward(Xb):
    Z = Xb @ W.T + w0; A = np.maximum(Z, 0); return Z, A, A @ beta + b0
def grads(Xb, yb):
    Z, A, f = forward(Xb); d = -(yb - f)                    # dR/df for R = ½ Σ (y − f)²
    dA = np.outer(d, beta) * (Z > 0)                        # back through beta and the ReLU
    return dA.T @ Xb, dA.sum(0), A.T @ d, d.sum()
gW = grads(X, y)[0]
eps, (k, j) = 1e-6, (3, 1)
loss = lambda: 0.5 * ((y - forward(X)[2]) ** 2).sum()
W[k, j] += eps; up = loss(); W[k, j] -= 2 * eps; down = loss(); W[k, j] += eps
print(f"backprop dR/dW[3,1] = {gW[k, j]:.6f}   finite difference = {(up - down) / (2 * eps):.6f}")
rho, batch = 0.01, 32
for epoch in range(1, 201):
    for idx in np.array_split(rng.permutation(n), n // batch):     # one epoch = n/batch minibatch steps
        gW, gw0, gb, gb0 = grads(X[idx], y[idx])
        W -= rho * gW / len(idx); w0 -= rho * gw0 / len(idx); beta -= rho * gb / len(idx); b0 -= rho * gb0 / len(idx)
    if epoch in (1, 10, 50, 200):
        print(f"epoch {epoch:3d}: training MSE {np.mean((y - forward(X)[2]) ** 2):.4f}")
```

```text
backprop dR/dW[3,1] = 9.943721   finite difference = 9.943721
epoch   1: training MSE 0.4380
epoch  10: training MSE 0.1530
epoch  50: training MSE 0.1254
epoch 200: training MSE 0.1002
```

The backpropagated gradient matches the finite-difference approximation to six decimal places — the standard way to debug a hand-written gradient. Minibatch SGD then drives the training error from 0.44 to 0.10 — still well above the noise variance of 0.01: at this learning rate, 200 epochs have not finished fitting the surface, and the curve is still falling.

{% include spec.html id="dropout" %}

{% include spec.html id="earlystop" %}

A network with more parameters than observations will overfit unless restrained. Three tools are standard. **Weight decay** adds a ridge penalty $$\lambda\sum w^2$$ to the loss. **Dropout** randomly sets a fraction φ of the hidden units to zero at each training step (scaling the rest by $$1/(1-\phi)$$), so no unit can depend on particular partners — like training an ensemble of thinned networks that share weights. **Early stopping** monitors error on a validation set and stops when it stops improving; for linear models trained by gradient descent it acts much like a ridge penalty that weakens as training continues.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=300, random_state=0, stratify=y)   # deliberately small
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
for alpha in [0, 1e-2, 1, 10]:
    m = MLPClassifier(hidden_layer_sizes=(256, 256), alpha=alpha, max_iter=3000, random_state=0).fit(Xtr, ytr)
    print(f"weight decay {alpha:5}: training error {1 - m.score(Xtr, ytr):.3f}, test error {1 - m.score(Xte, yte):.3f}")
es = MLPClassifier(hidden_layer_sizes=(256, 256), early_stopping=True, validation_fraction=0.2, n_iter_no_change=20, max_iter=3000, random_state=0).fit(Xtr, ytr)
print(f"early stopping after {es.n_iter_} epochs: test error {1 - es.score(Xte, yte):.3f}")
```

```text
weight decay     0: training error 0.000, test error 0.061
weight decay  0.01: training error 0.000, test error 0.061
weight decay     1: training error 0.000, test error 0.060
weight decay    10: training error 0.023, test error 0.082
early stopping after 37 epochs: test error 0.089
```

With only 300 training images and 133 000 weights, the network fits the training set perfectly at every penalty up to λ = 1, and test error sits around 6 %. Strong weight decay (λ = 10) costs training fit and test accuracy alike. Early stopping here is worse (8.9 %) because it sets aside a fifth of the 300 images for validation — on small data, the validation set is a real cost. The best regularizer is a matter for cross-validation, not a fixed rule.

## Interpolation and double descent

{% include spec.html id="ddescent" %}

Chapter 2’s bias–variance trade-off says that test error is U-shaped in flexibility. Yet deep networks are routinely trained until they fit the training data exactly — they **interpolate** — and still predict well. **Double descent** reconciles the two. As the number of parameters approaches the number of observations, test error rises to a peak at the interpolation threshold, where the fit is forced through every point with no freedom to spare. Beyond it, infinitely many parameter vectors interpolate, and the one gradient descent (or the minimum-norm solution) finds is the smoothest — so test error falls again.

<div class="lab" data-lab="ddescent" id="lab-ddescent"><noscript>Interactive double-descent lab: minimum-norm least squares on 1–60 features with 20 observations.</noscript></div>

```python
import numpy as np
rng = np.random.default_rng(1)
n, D, sigma, reps = 20, 60, 0.25, 200
beta = np.arange(1, D + 1) ** -0.5; beta /= np.linalg.norm(beta)       # many small effects, slowly decaying
def test_mse(p, lam=0.0):
    errs = []
    for _ in range(reps):
        X = rng.standard_normal((n, D)); y = X @ beta + sigma * rng.standard_normal(n)
        Xp = X[:, :p]
        b = np.linalg.pinv(Xp) @ y if lam == 0 else np.linalg.solve(Xp.T @ Xp + lam * n * np.eye(p), Xp.T @ y)
        errs.append(sigma ** 2 + np.sum((np.r_[b, np.zeros(D - p)] - beta) ** 2))   # exact for isotropic X
    return np.median(errs)
print("  p    min-norm LS   ridge λ = 0.05")
for p in [2, 5, 10, 15, 18, 20, 22, 25, 30, 40, 60]:
    print(f"{p:3d}   {test_mse(p):11.3f}   {test_mse(p, 0.05):13.3f}")
```

```text
  p    min-norm LS   ridge λ = 0.05
  2         0.802           0.798
  5         0.741           0.720
 10         0.814           0.714
 15         1.354           0.766
 18         2.329           0.878
 20        12.524           0.897
 22         2.537           0.811
 25         1.356           0.828
 30         0.917           0.767
 40         0.755           0.724
 60         0.751           0.763
```

Up to p = 10 the minimum-norm fit traces the classical U; then the error climbs to 12.5 at p = n = 20 — sixteen times the best value — and falls again to 0.75 at p = 60, slightly *below* the best under-parameterized fit (0.74 at p = 5). Ridge with a small fixed λ never spikes and is better than or close to the minimum-norm fit at every p.

Double descent does not overturn the bias–variance trade-off; it shows that the number of parameters is a poor measure of flexibility. The minimum-norm interpolant is a heavily regularized fit in disguise — and an explicit ridge penalty removes the spike entirely, usually with lower error throughout. Most of the methods in this book do best with some regularization and do not interpolate.

<div class="callout ponder"><span class="ct">Open question</span>
<p>For a ReLU network trained by SGD, which interpolating solution is found depends on the initialization, the learning rate and the batch size — “implicit regularization”. If the optimizer is part of the model, should the learning rate be tuned like λ, by cross-validation — and what does that do to the claim that a network “has no assumptions”?</p>
</div>

## Key Takeaways

- A single-layer network is a linear model on K learned features Aₖ = g(wₖᵀx); without the non-linearity g it is just linear regression.
- Multilayer networks build features of features; K softmax outputs and cross-entropy handle K classes.
- CNNs share small convolution filters across an image and pool their responses; augmentation and pretraining make them work on modest data.
- Text becomes features by bag-of-words or embeddings; RNNs (and LSTMs) process sequences with shared weights; a linear autoregression is the baseline to beat.
- Backpropagation computes all gradients by the chain rule in one backward pass; SGD steps on minibatches.
- Weight decay, dropout and early stopping control overfitting; on small tabular data, simpler methods usually match a network.
- Past the interpolation threshold, test error can fall again — double descent — but explicit regularization usually does as well or better.

## Check Yourself

<details class="check"><summary>How many parameters does a network with 19 inputs and one hidden layer of 50 units with a single output have?</summary>
<p>Hidden layer: 50 × (19 + 1) = 1000. Output: 50 + 1 = 51. Total 1051 — far more than the 175 training salaries in the Hitters comparison, which is why it needs heavy regularization.</p></details>
<details class="check"><summary>Why would a network with linear activations g(z) = z be no better than linear regression?</summary>
<p>A composition of linear maps is linear: f(X) = β₀ + Σₖ βₖ(wₖ₀ + wₖᵀX) is just another linear function of X, however many units or layers there are.</p></details>
<details class="check"><summary>Why does a convolution layer have far fewer parameters than a fully connected layer on the same image?</summary>
<p>Each filter is a small array (e.g. 3 × 3 × channels) whose weights are shared across every position in the image, rather than one weight per input pixel per output unit.</p></details>
<details class="check"><summary>The NYSE model is evaluated on 1980–1986 after training on 1962–1980. Why not use random 10-fold CV?</summary>
<p>Random folds would train on the future to predict the past and let adjacent, correlated days sit in both training and test sets, giving optimistic errors. Time-ordered validation mimics real forecasting.</p></details>
<details class="check"><summary>In the double-descent simulation, why is the error largest at p = n?</summary>
<p>With exactly as many parameters as observations the least-squares solution is unique and must interpolate; the design matrix is nearly singular, so the coefficients absorb the noise with huge variance. With fewer parameters there is averaging; with more, the minimum-norm choice among many interpolants damps the variance.</p></details>

## References

| Source | Author / Org, Year | Link | What this chapter takes from it |
|---|---|---|---|
| An Introduction to Statistical Learning, with Applications in Python | James et al., 2023 | [statlearning.com](https://www.statlearning.com/) | Chapter 10 structure; Hitters, NYSE |
| Learning Representations by Back-Propagating Errors | Rumelhart, Hinton & Williams, 1986 | [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0) | Backpropagation |
| Gradient-Based Learning Applied to Document Recognition | LeCun, Bottou, Bengio & Haffner, 1998 | [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791) | Convolutional networks |
| ImageNet Classification with Deep Convolutional Neural Networks | Krizhevsky, Sutskever & Hinton, 2012 | [doi:10.1145/3065386](https://doi.org/10.1145/3065386) | Deep CNNs, augmentation, dropout |
| Dropout: A Simple Way to Prevent Neural Networks from Overfitting | Srivastava et al., 2014 | [JMLR 15](https://jmlr.org/papers/v15/srivastava14a.html) | Dropout |
| Long Short-Term Memory | Hochreiter & Schmidhuber, 1997 | [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735) | LSTM |
| Attention Is All You Need | Vaswani et al., 2017 | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | Attention and transformers |
| Reconciling Modern Machine-Learning Practice and the Bias–Variance Trade-Off | Belkin, Hsu, Ma & Mandal, 2019 | [doi:10.1073/pnas.1903070116](https://doi.org/10.1073/pnas.1903070116) | Double descent |
| Surprises in High-Dimensional Ridgeless Least Squares Interpolation | Hastie, Montanari, Rosset & Tibshirani, 2022 | [doi:10.1214/21-AOS2133](https://doi.org/10.1214/21-AOS2133) | The linear double-descent model used here |

---

**Next:** [Chapter 11 — Survival Analysis & Censored Data](11_survival_analysis.md) — when the response is a time, and for some subjects we only know it is longer than we waited.

[← Back to Contents](./README.md)
