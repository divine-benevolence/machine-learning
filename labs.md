---
title: "The Bench (labs)"
description: "All twenty-one interactive labs in one place: bias–variance, KNN vs Bayes, leverage, logistic likelihood, LDA vs QDA, ROC, cross-validation, the bootstrap, lasso geometry, regularization paths, splines, trees, ensembles, SVMs, a tiny network, double descent, Kaplan–Meier, PCA, K-means, hierarchical clustering and multiple testing."
wide: true
---

[← Back to Contents](./README.md)

# The Bench

<p class="hh-dek">Twenty-one instruments, each a small, exact model of one idea on the map. Their arithmetic lives in pure functions in <code>assets/js/ml-labs.js</code> — least squares, IRLS, coordinate descent, SMO, backpropagation, Kaplan–Meier, the log-rank test, Lloyd’s algorithm — and is checked by <code>tools/test_labs.js</code>. Every lab uses seeded random numbers, so it shows the same data each time; every lab also appears in its chapter, next to the text that explains it.</p>

<div class="cards">
{%- for lab in site.data.labs %}
<a class="card way" href="#lab-{{ lab.name }}"><span class="wk">{{ lab.kind }}</span><b>{{ lab.title }}</b>{{ lab.desc }}<span class="wgo">from Chapter {{ lab.ch | split: "_" | first | plus: 0 }} ↓</span></a>
{%- endfor %}
</div>

{% for lab in site.data.labs %}
<div class="lab" data-lab="{{ lab.name }}" id="lab-{{ lab.name }}"><noscript>{{ lab.desc }}</noscript></div>
{% endfor %}
