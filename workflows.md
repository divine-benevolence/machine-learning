---
title: "Workflow Builder"
description: "Put concepts in the order an analysis needs them — frame, prepare, explore, fit, tune, assess, interpret — and get warnings about conflicts, redundancies and missing steps; plus the fifteen canonical workflows, from explaining a quantitative response to testing thousands of hypotheses."
wide: true
---

[← Back to Contents](./README.md)

# Workflow Builder

<p class="hh-dek">An analysis is a sequence: frame the question, prepare the predictors, look at the data, fit candidate models, tune them, assess the winner on untouched data, then interpret it. Pick concepts on the left — or press “Add to workflow builder” on any spec card on the <a href="map.html">Map</a>, or send a workflow from the <a href="finder.html">Method Finder</a> — and the builder sorts them into that order and checks the plan: is there an honest estimate of test error? are scale-sensitive methods standardized? are many tests corrected? Your workflow is saved in this browser.</p>

<div id="builder" class="builder"><noscript>The workflow builder needs JavaScript. The canonical workflows below are plain text.</noscript></div>

<div class="hs">
<div class="hs-head"><h2 id="canonical-workflows">Fifteen canonical workflows</h2><p>each step links to its concept · “load” sends a workflow to the builder</p></div>
{% for w in site.data.workflows %}
{% include workflow.html id=w.id %}
<p class="lab-note"><button class="btn" type="button" data-load-flow="{{ w.id }}">Load “{{ w.title }}” into the builder ↑</button></p>
{% endfor %}
</div>

<div class="hs">
<div class="hs-head"><h2 id="the-stages">The seven stages</h2><p>the order the builder sorts by, and the stage on every spec card</p></div>
<figure class="plate"><div class="fig" data-fig="workflow"></div><figcaption>Frame, prepare, explore and reduce, fit, tune, assess, interpret and infer.</figcaption></figure>
</div>
