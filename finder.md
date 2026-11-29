---
title: "Method Finder"
description: "Answer five questions — the response, the goal, how much data, what kind of data, the expected shape — and get an ordered analysis workflow, a ranked shortlist of methods with reasons, the pitfalls specific to your setting, and the methods to avoid."
wide: true
---

[← Back to Contents](./README.md)

# Method Finder

<p class="hh-dek">Five questions. The finder filters the 134 concepts to the models and methods that fit your response, ranks them by how well they match your goal, data regime, data type and the shape you expect, proposes the closest of the fifteen ordered workflows, and lists the traps specific to your setting. Your answers are remembered in this browser. The logic is in the open: <code>assets/js/ml-atlas.js</code>, using the fields of <a href="assets/data/concepts.json">concepts.json</a>.</p>

<div id="finder" class="wide"><noscript>The finder needs JavaScript. The same workflows are listed on the Workflow Builder page, and the concept catalogue is in assets/data/concepts.json.</noscript></div>

<div class="callout note"><span class="ct">How the ranking works</span>
<p>A concept is a candidate if it is a model or method at the fitting stage (or, for unsupervised data and many hypotheses, the exploration and testing tools) and serves your kind of response. Candidates score +2 if built for your goal, up to +1.8 for interpretability when you need inference, up to +0.75 for flexibility when you need prediction, +1.5 if they work in your data regime, ±2.5 for matching or missing your data type, and ±1.2–1.4 for matching your expected shape. Methods dedicated to your kind of response or data (a Cox model for survival, a CNN for images) get +1, tree ensembles +0.8 for prediction on tables, and fitted models +0.2 over procedures. Methods that fail in your regime — least squares or best subset when p ≥ n, KNN in high dimensions, deep networks with small n — are listed separately under “Avoid here”. Workflows are proposed when every condition they declare matches your answers.</p>
</div>

<div class="callout pitfall"><span class="ct">A finder is a starting point</span>
<p>No ranking replaces cross-validation on your own data. Use the shortlist to decide what to compare, then compare it honestly — with every data-dependent step inside the folds (Chapter 5).</p>
</div>
