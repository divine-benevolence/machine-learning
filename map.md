---
title: "The Map of 134 Concepts"
description: "Every concept of statistical learning in ISLP as one tile — filter by task, goal, data regime and kind; open any tile for its spec card, formula, chapter link and source; add models to the workflow builder."
wide: true
---

[← Back to Contents](./README.md)

# The Map of {{ site.data.concepts | size }} Concepts

<p class="hh-dek">Sixteen families in five colours — foundations &amp; assessment, linear &amp; generalized linear models, regularization &amp; reduction, flexible models, and survival, structure &amp; testing. Columns follow the chapters of ISLP from left to right. Each tile carries its number, a two-letter symbol and the ISLP section that develops it. Filter by what you need to do; click a tile for its spec card, then read the section or add it to a workflow. Below the Map sit its substrate: the data sets the chapters use and the losses every method minimises.</p>

<div class="pt-tools" id="ptTools">
<input type="search" placeholder="search the Map: lasso, leverage, kernel, censoring…" aria-label="Search the Map">
<button class="pill" type="button" data-f="task:reg" aria-pressed="false">regression</button>
<button class="pill" type="button" data-f="task:cls" aria-pressed="false">classification</button>
<button class="pill" type="button" data-f="task:surv" aria-pressed="false">survival</button>
<button class="pill" type="button" data-f="task:uns" aria-pressed="false">unsupervised</button>
<button class="pill" type="button" data-f="task:test" aria-pressed="false">testing</button>
<button class="pill" type="button" data-f="goal:infer" aria-pressed="false">for inference</button>
<button class="pill" type="button" data-f="goal:pred" aria-pressed="false">for prediction</button>
<button class="pill" type="button" data-f="regime:highdim" aria-pressed="false">works when p ≥ n</button>
<button class="pill" type="button" data-f="interp:2" aria-pressed="false">interpretable</button>
<button class="pill" type="button" data-f="flex:2" aria-pressed="false">flexible</button>
<button class="pill" type="button" data-f="kind:model" aria-pressed="false">models</button>
<button class="pill" type="button" data-f="kind:diagnostic" aria-pressed="false">diagnostics</button>
<button class="pill" type="button" data-f="kind:metric" aria-pressed="false">metrics</button>
<button class="pill" type="button" data-f="data:image" aria-pressed="false">images</button>
<button class="pill" type="button" data-f="data:text" aria-pressed="false">text</button>
<span class="lab-note" id="ptCount">{{ site.data.concepts | size }} of {{ site.data.concepts | size }} shown</span>
</div>

{% include map.html %}

<div class="pt-detail" id="ptDetail" aria-live="polite"><noscript>Each tile links to the concept’s spec card in its chapter.</noscript></div>

<div class="hs">
<div class="hs-head"><h2 id="reading-a-tile">Reading a tile and a spec card</h2><p>the same fields are in concepts.json for agents</p></div>
<div class="cards">
<div class="card c1"><span class="k">tile</span><h4>Number · symbol · section</h4><p>Numbers run through the families in chapter order. The two-letter symbol is unique. The corner shows the ISLP section. A small square means you have read the chapter that covers it; a violet underline means it is in your workflow.</p></div>
<div class="card c2"><span class="k">for · tuned by</span><h4>What it does and what you set</h4><p>The tasks it serves — regression, classification, counts, survival, unsupervised, testing — and the knob that controls it: λ, K, depth, C, the number of components.</p></div>
<div class="card c4"><span class="k">flexibility · reads as</span><h4>Where it sits on the trade-off</h4><p>Two 4-level ordinal scales for models: how many shapes of f it can fit, and how readable the fit is. Together they place a method on the map of Chapter 2.</p></div>
<div class="card c6"><span class="k">works with · contrast · stage</span><h4>Where it fits</h4><p>Concepts it is used with, the ones it is usually compared to (dashed chips), and its stage in an analysis — frame, prepare, explore, fit, tune, assess, interpret — the order the <a href="workflows.html">workflow builder</a> uses.</p></div>
</div>
</div>
