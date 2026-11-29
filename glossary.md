---
title: "Index A–Z"
description: "Over 300 terms of statistical learning, in the spirit of ISLP’s index — from activation function to z-statistic — each defined in a sentence and linked to the concept card or chapter that develops it."
wide: true
---

[← Back to Contents](./README.md)

# Index A–Z

> **In one sentence:** The index of a textbook is a list of where ideas live; this one also says what each idea is, in a sentence, and links to the card that explains it.

{%- assign terms = site.data.index | sort_natural: "t" -%}
{%- assign groups = terms | group_by_exp: "g", "g.t | slice: 0 | upcase" %}

<p class="hh-dek">{{ terms | size }} terms. Each links to a spec card on the <a href="map.html">Map</a> (by name) or to a chapter. Search them all with <kbd>/</kbd>.</p>

<nav class="az" aria-label="Letters">{% for grp in groups %}<a href="#letter-{{ grp.name | downcase }}">{{ grp.name }}</a>{% endfor %}</nav>

<div class="glossary">
{%- for grp in groups %}
<h3 id="letter-{{ grp.name | downcase }}">{{ grp.name }}</h3>
<dl>
{%- for g in grp.items -%}
{%- if g.c -%}{%- assign o = site.data.concepts | where: "id", g.c | first -%}{%- endif %}
<dt id="{{ g.t | slugify }}">{{ g.t }}</dt>
<dd>{{ g.d }}{% if g.c and o %}<span class="see">→ <a href="{{ o.ch | append: '.html#c-' | append: o.id | relative_url }}">{{ o.name }}</a> · ISLP §{{ o.sec }}</span>{% elsif g.u %}<span class="see">→ <a href="{{ g.u | relative_url }}">read</a></span>{% endif %}</dd>
{%- endfor %}
</dl>
{%- endfor %}
</div>
