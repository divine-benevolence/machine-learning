---
title: "Home"
description: "The ideas of An Introduction to Statistical Learning (ISLP), redrawn as a map: 134 concepts from least squares to Benjamini–Hochberg, each with a spec card, an interactive figure or lab, and Python that has been run. Chapter numbers follow the book. Edition of November 2026."
---

# Machine Learning — A Map of Statistical Learning

<div class="home-hero">
<div class="hh-left">
<div class="hh-kicker">A map of statistical learning · <b>after ISLP</b> · edition of November 2026</div>
<h1 class="hh-title">Machine<br>Learnin<span class="hl">g</span></h1>
<p class="hh-dek">The index of <em>An Introduction to Statistical Learning</em> is a map of the field in disguise. Here it is drawn out: 134 concepts — methods, diagnostics, metrics and ideas, from least squares to the false discovery rate — each on a spec card that says what it is for, what it assumes and what it works with, most of them with an interactive figure or a lab, and every number computed by code that has been run.</p>
<div class="hh-cta">
<a class="primary" href="big_picture.html">See the big picture →</a>
<a href="01_introduction.html">Start with chapter 1</a>
<a href="map.html">The Map of 134</a>
<a href="finder.html">Find a method</a>
</div>
<div class="hh-stats">
<div class="hh-stat"><b>134</b><span>concepts</span></div>
<div class="hh-stat"><b>13</b><span>chapters, as in ISLP</span></div>
<div class="hh-stat"><b>21</b><span>live labs</span></div>
<div class="hh-stat"><b>15</b><span>analysis workflows</span></div>
</div>
</div>
<div class="hero-q" id="heroQ">
<div class="hq-top"><span>fig 0 · fitting f from noisy data</span><b id="heroDf">6.0 df</b></div>
<div class="hq-fig" id="heroFig"><noscript>Fifty noisy points around a smooth curve (dashed) and a smoothing-spline fit. Enable JavaScript to change its flexibility.</noscript></div>
<div class="hq-ctl"><label for="heroRange">flexibility</label><input type="range" id="heroRange" min="0" max="100" value="33" step="1" aria-label="Flexibility in degrees of freedom"><span id="heroVal">6.0</span></div>
<div class="hq-read"><span>training MSE <b id="heroTr">–</b></span><span>expected test MSE <b id="heroTe">–</b></span><span>verdict <b id="heroMsg">–</b></span></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="three-ways-in">Three ways in</h2><p>read it as a course, ask it a question, or look a concept up</p></div>
<div class="ways">
<a class="way" href="01_introduction.html"><span class="wk">Read</span><b>A course in 13 chapters</b>Chapter numbers match ISLP, so you can read the book and the map side by side. Each chapter tracks your reading on this device — the contents is a design matrix whose cells fill as you read, and you can reset it any time.<span class="wgo">Chapter 1 — Introduction &amp; Notation →</span></a>
<a class="way" href="finder.html"><span class="wk">Ask</span><b>The Method Finder</b>Say what your response is, what you need, how much data you have and what shape you expect. It answers with an ordered workflow, a ranked shortlist of methods and the traps to avoid.<span class="wgo">Open the finder →</span></a>
<a class="way" href="map.html"><span class="wk">Look up</span><b>The Map of 134 Concepts</b>Every concept as a tile in sixteen families: what it is for, what it is tuned by, how flexible and how readable it is, what it works with and what it is usually compared to.<span class="wgo">Open the Map →</span></a>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-map">The Map</h2><p>columns are families in chapter order · colour is the kind of tool · click a tile to read its section · ■ marks chapters you have read</p></div>
{% include map.html %}
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-course">The course</h2><p>four cells per chapter fill as you read · reset from the contents or the Aa menu</p></div>
<div class="curr">
{%- assign open = false -%}
{%- for item in site.navigation -%}
{%- if item.url == "" -%}
{%- if open %}</ol></div>{% endif -%}{%- assign open = true %}
<div class="cpart"><div class="cpart-h"><b>{{ item.title | split: " · " | first }}</b><span>{{ item.title | split: " · " | last }}</span></div><ol>
{%- elsif item.url != "/" -%}
{%- assign inum = item.n | plus: 0 -%}
<li><a href="{{ item.url | relative_url }}" data-path="{{ item.url }}"><span class="rf-addr">{{ item.n }}</span><span class="ct-t">{{ item.title }}</span>{% if inum > 0 %}<span class="rf-meter" aria-hidden="true"><i></i><i></i><i></i><i></i></span>{% endif %}</a></li>
{%- endif -%}
{%- endfor %}
</ol></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="ideas-that-recur">Six ideas that recur everywhere</h2><p>the threads that tie the 134 concepts together</p></div>
<div class="cards">
<div class="card c4"><span class="k">bias–variance</span><h4>Every knob is the same knob</h4><p>K in KNN, λ in the lasso, the degrees of freedom of a spline, the depth of a tree, the cost C of an SVM, the number of boosting steps: each trades bias for variance, and test error is lowest in between. <a href="02_statistical_learning.html#the-biasvariance-trade-off">Ch 2</a></p></div>
<div class="card c1"><span class="k">test error</span><h4>Never judge a model on its training data</h4><p>Cross-validation estimates test error honestly — if every data-dependent step happens inside the folds. Screening 5000 noise predictors before CV produced a “perfect” classifier of pure noise. <a href="05_resampling.html#cross-validation-done-right-leakage">Ch 5</a></p></div>
<div class="card c2"><span class="k">loss + penalty</span><h4>One template, many methods</h4><p>Ridge and the lasso, smoothing splines, SVMs (hinge loss + ridge), penalized Cox models, weight decay in networks: fit the data, pay for complexity, tune the price by CV. <a href="06_model_selection.html#the-lasso">Ch 6</a></p></div>
<div class="card c6"><span class="k">basis functions</span><h4>Linear in the coefficients</h4><p>Polynomials, steps, splines and dummies are fixed features; kernels are implicit ones; neural networks learn theirs. All feed the same linear machinery. <a href="07_beyond_linearity.html#basis-functions">Ch 7</a></p></div>
<div class="card c3"><span class="k">averaging</span><h4>Many noisy fits beat one</h4><p>Bagging and random forests average deep trees on bootstrap samples; boosting adds small trees fitted to residuals. On tabular data, they are usually the most accurate tools on the map. <a href="08_tree_based_methods.html#random-forests">Ch 8</a></p></div>
<div class="card c5"><span class="k">honest inference</span><h4>Count every test</h4><p>Coefficients hold others fixed; censored times are information; 2000 p-values at 0.05 make 100 false discoveries. Holm, Benjamini–Hochberg and the bootstrap keep the conclusions honest. <a href="13_multiple_testing.html#the-false-discovery-rate">Ch 13</a></p></div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="for-agents">For agents and tools</h2><p>the same knowledge, machine-readable</p></div>
<div class="agentbox">
<div>
<p>If you are an agent choosing a method for a data set, start at <a href="llms.txt"><code>llms.txt</code></a>: it lists every chapter and concept and gives a five-step procedure for choosing. The full catalogue is <a href="assets/data/concepts.json"><code>assets/data/concepts.json</code></a> — 134 records with the tasks each concept serves, its flexibility and interpretability, tuning parameters, assumptions, strengths, pitfalls, the regimes where it works or fails, what it works with and contrasts with, Python entry points, its ISLP section and a link to the section with figures and code. The fifteen ordered workflows are in the same file.</p>
<p>Records are hand-curated and dated to the edition. Every number printed in a chapter was computed by the code above it, on the data sets of the ISLP package.</p>
</div>
<div markdown="1">

```python
import json, urllib.request
url = "https://divine-benevolence.github.io/machine-learning/assets/data/concepts.json"
cat = json.load(urllib.request.urlopen(url))
# interpretable regression models that still work when p >= n
pick = [c for c in cat["concepts"]
        if "reg" in c["tasks"] and c["stage"] == 3
        and "highdim" in c["regimes"] and (c["interpretability"] or 0) >= 2]
for c in pick:
    print(c["name"], "· ISLP §" + c["islp_section"], "·", c["tuned_by"])
```

</div>
</div>
</div>

<div class="hs">
<div class="hs-head"><h2 id="companions">Companion guides</h2><p>chapters link to these where they go deeper</p></div>
<div class="rel-grid">
{%- assign picks = "math,metrics,evals,code,pytorch,langmod,model-opt,vision" | split: "," -%}
{%- for p in picks -%}{%- assign g = site.data.related[p] %}
<a class="rel-card" href="{{ g.url }}" rel="noopener"><span class="rel-k">{% if g.site %}guide{% else %}repository{% endif %}</span><span class="rel-n">{{ g.name }}</span><span class="rel-d">{{ g.about }}</span><span class="rel-u">{{ g.url | remove: "https://" }} ↗</span></a>
{%- endfor %}
</div>
</div>

<p class="lab-note">An independent companion to <em>An Introduction to Statistical Learning, with Applications in Python</em> by Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani and Jonathan Taylor (Springer, 2023), which is free to read at <a href="https://www.statlearning.com/">statlearning.com</a>. Not affiliated with the authors or the publisher. Chapter numbers and data sets follow the book; the prose, figures, labs and code here are original.</p>
