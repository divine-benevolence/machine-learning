/* ==========================================================================
   Machine Learning — instruments
   The Map (filters, detail drawer, add-to-workflow) · Method Finder ·
   Workflow Builder (ordering, conflicts, redundancies, missing steps).
   Data: /assets/data/concepts.json (built from _data/*.yml).
   ========================================================================== */
(function (root) {
  'use strict';
  var STAGES = ['frame', 'prepare', 'explore & reduce', 'fit', 'tune', 'assess', 'interpret & infer'];

  // ---------------------------------------------------------- pure logic
  /** Pairwise rules beyond the per-record relations: [a, b, kind, message]. kind: clash | redundant | order | good | info */
  var RULES = [
    ['standardize', 'ridge', 'good', 'Standardize before ridge: the penalty treats every coefficient on the same scale only if the predictors are.'],
    ['standardize', 'lasso', 'good', 'Standardize before the lasso, inside each CV fold.'],
    ['standardize', 'enet', 'good', 'Standardize before the elastic net.'],
    ['standardize', 'knn', 'good', 'KNN distances are dominated by the predictor with the largest units unless you standardize.'],
    ['standardize', 'pca', 'good', 'Scale before PCA unless all variables share units; otherwise PC1 is just the variable with the biggest variance.'],
    ['standardize', 'svm', 'good', 'Kernels are distance-based: standardize first.'],
    ['standardize', 'kmeans', 'good', 'K-means minimises squared distances — standardize unless units are comparable.'],
    ['standardize', 'mlp', 'good', 'Networks train far better on standardized inputs.'],
    ['standardize', 'snn', 'good', 'Networks train far better on standardized inputs.'],
    ['standardize', 'ols', 'info', 'Least squares is scale-equivariant: standardizing changes the coefficients’ units but not the fit.'],
    ['standardize', 'regtree', 'info', 'Trees are invariant to monotone rescaling — standardizing is harmless but unnecessary.'],
    ['standardize', 'rf', 'info', 'Forests are invariant to rescaling: standardizing does nothing.'],
    ['standardize', 'boosting', 'info', 'Tree boosting is invariant to rescaling.'],
    ['bestsub', 'highdim', 'clash', 'Best subset with p ≥ n is infeasible (2ᵖ models) and every large model fits the training data exactly.'],
    ['ols', 'highdim', 'clash', 'Least squares has no unique solution when p ≥ n: R² = 1 and the test error is huge. Use ridge, lasso, PCR or forward stepwise.'],
    ['mlr', 'highdim', 'clash', 'Least squares has no unique solution when p ≥ n.'],
    ['backward', 'highdim', 'clash', 'Backward stepwise starts from the full least-squares fit, which needs n > p.'],
    ['knn', 'curse', 'clash', 'KNN degrades quickly as p grows: the nearest neighbours stop being near.'],
    ['loess', 'curse', 'clash', 'Local regression suffers the same curse beyond 3–4 predictors.'],
    ['bagging', 'rf', 'redundant', 'A random forest with m = p is bagging — keep the forest and tune m.'],
    ['rf', 'oob', 'good', 'OOB error is a free, nearly LOOCV-quality estimate for the forest.'],
    ['bagging', 'oob', 'good', 'OOB error validates bagging without cross-validation.'],
    ['boosting', 'oob', 'clash', 'Boosting has no out-of-bag samples — use a validation set or CV to choose B.'],
    ['boosting', 'kfold', 'good', 'Choose B, λ and depth by cross-validation (or early stopping on a validation set).'],
    ['kfold', 'loocv', 'redundant', 'Pick one CV scheme; 5- or 10-fold usually has the better bias–variance trade-off.'],
    ['valset', 'kfold', 'info', 'Use k-fold to tune and compare, then a separate validation/test set — never the same data for both.'],
    ['cp', 'kfold', 'info', 'Cp/AIC/BIC estimate test error from training RSS under model assumptions; CV estimates it directly. Agreement is reassuring.'],
    ['bic', 'kfold', 'info', 'BIC targets the true model (inference), CV the best predictor; they often choose different sizes.'],
    ['cp', 'bic', 'info', 'BIC penalises each parameter by log n instead of 2 and picks smaller models than Cp.'],
    ['forward', 'kfold', 'order', 'Run the selection inside each fold: choosing predictors on all the data, then cross-validating the final fit, leaks.'],
    ['forward', 'leakage', 'good', 'Selection inside the folds is exactly the leakage rule.'],
    ['bestsub', 'kfold', 'order', 'Choose the subset size by CV with the search repeated inside each fold.'],
    ['lasso', 'onese', 'good', 'The one-SE rule gives a sparser lasso with almost the same CV error.'],
    ['lasso', 'lampath', 'good', 'Fit the whole path once; choose λ by CV.'],
    ['ridge', 'lampath', 'good', 'Fit the whole path once; choose λ by CV.'],
    ['lasso', 'ridge', 'info', 'Lasso for a sparse truth, ridge for many small effects; the elastic net covers both.'],
    ['pcr', 'lasso', 'info', 'PCR shrinks along principal directions without selecting variables; prefer the lasso if interpretation matters.'],
    ['pcr', 'pca', 'good', 'PCR is PCA followed by least squares on the first M scores.'],
    ['pcr', 'ridge', 'info', 'Ridge is the continuous version of PCR: it shrinks low-variance directions most instead of dropping them.'],
    ['logit', 'lda', 'info', 'Both give linear boundaries; LDA is steadier with small n or well-separated classes, logistic assumes less.'],
    ['lda', 'qda', 'info', 'QDA needs far more data per class; compare the two by CV.'],
    ['logit', 'thresh', 'good', 'Choose the threshold from the costs of the two errors, tuned by CV.'],
    ['logit', 'roc', 'good', 'Compare classifiers by ROC/AUC before fixing a threshold.'],
    ['poisson', 'ols', 'redundant', 'For counts, Poisson regression replaces least squares (non-negative fits, variance growing with the mean).'],
    ['km', 'cox', 'good', 'KM curves describe; Cox adjusts for covariates. Plot KM by group, then fit Cox.'],
    ['cox', 'phcheck', 'good', 'Always check proportional hazards after fitting a Cox model.'],
    ['cox', 'cindex', 'good', 'Validate the Cox risk score on held-out data with the C-index.'],
    ['cox', 'coxpen', 'redundant', 'Penalized Cox is Cox with a lasso/ridge penalty — use it when p is large.'],
    ['cox', 'ols', 'clash', 'Least squares on survival times ignores censoring — use Cox or another survival model.'],
    ['km', 'logrank', 'good', 'The log-rank test compares the KM curves formally.'],
    ['fwer', 'fdr', 'info', 'Bonferroni/Holm control the chance of any false positive; BH controls their proportion — different questions.'],
    ['fwer', 'holm', 'redundant', 'Holm is uniformly more powerful than Bonferroni with the same FWER guarantee — use Holm.'],
    ['hyptest', 'fdr', 'good', 'Many p-values → control the FDR before reporting discoveries.'],
    ['hyptest', 'holm', 'good', 'A few tests where any false positive is costly → Holm.'],
    ['permtest', 'fdr', 'good', 'Permutation null distributions plug straight into FDR estimation.'],
    ['kmeans', 'hclust', 'info', 'K-means needs K in advance; hierarchical clustering gives all K at once. Compare their answers.'],
    ['hclust', 'linkage', 'good', 'Choose the linkage deliberately — complete or average for balanced clusters.'],
    ['hclust', 'dissim', 'good', 'Choose the dissimilarity first: Euclidean for levels, correlation for profiles.'],
    ['kmeans', 'clustprac', 'good', 'Check that the clusters survive other choices and subsamples.'],
    ['pca', 'pve', 'good', 'Use the scree plot to decide how many components to keep.'],
    ['cnn', 'augment', 'good', 'Augmentation is cheap regularization for image models.'],
    ['cnn', 'pretrain', 'good', 'Start from a pretrained network whenever labelled images are scarce.'],
    ['mlp', 'dropout', 'good', 'Dropout regularizes large fully connected layers.'],
    ['mlp', 'earlystop', 'good', 'Stop when validation error stops improving.'],
    ['sgd', 'earlystop', 'good', 'Early stopping acts like a ridge penalty on SGD.'],
    ['snn', 'backprop', 'good', 'Backpropagation computes the gradients SGD needs.'],
    ['mlp', 'backprop', 'good', 'Backpropagation computes the gradients SGD needs.'],
    ['rnn', 'arts', 'info', 'Always compare an RNN with a linear autoregression on the same lags.'],
    ['smspline', 'dof', 'good', 'Specify the smoothing parameter as effective degrees of freedom; LOOCV is cheap for linear smoothers.'],
    ['gam', 'backfit', 'good', 'Backfitting fits GAMs with any smoother per term.'],
    ['gam', 'natspline', 'good', 'Natural splines are the usual basis for each GAM term.'],
    ['poly', 'regspline', 'info', 'Splines give polynomial-like flexibility without wild tails; prefer natural splines over high-degree polynomials.'],
    ['poly', 'natspline', 'info', 'Natural splines are steadier than polynomials at the boundaries.'],
    ['regtree', 'ccprune', 'good', 'Grow a large tree, then prune by cost complexity and CV.'],
    ['regtree', 'rf', 'info', 'A forest of trees loses the single tree’s readability but usually halves its error.'],
    ['svm', 'kernel', 'good', 'Tune C and γ together on a log grid by CV.'],
    ['svc', 'logit', 'info', 'Hinge loss and logistic loss behave similarly; logistic gives probabilities.'],
    ['highdim', 'leakage', 'good', 'With p ≫ n, leaking even one screening step into CV can make noise look predictive.']
  ];

  function byId(cat) { var m = {}; cat.concepts.forEach(function (t) { m[t.id] = t; }); return m; }

  /** Analyse a workflow (array of ids). Returns {ordered, notes:[{kind,msg}]}. */
  function analyseFlow(ids, cat) {
    var M = byId(cat), sel = ids.filter(function (i) { return M[i]; });
    var ordered = sel.slice().sort(function (a, b) { return M[a].stage - M[b].stage || sel.indexOf(a) - sel.indexOf(b); });
    var notes = [], has = function (i) { return sel.indexOf(i) !== -1; }, seen = {};
    RULES.forEach(function (r) { if (has(r[0]) && has(r[1])) { var k = [r[0], r[1]].sort().join('|'); if (seen[k]) return; seen[k] = 1; notes.push({ kind: r[2], msg: r[3] }); } });
    var models = sel.filter(function (i) { return M[i].stage === 3 && M[i].flexibility !== null; });
    var assessors = ['kfold', 'loocv', 'valset', 'oob', 'cp', 'bic', 'adjr2', 'cverr', 'cindex', 'roc', 'mse', 'bootstrap'];
    if (models.length && !sel.some(function (i) { return assessors.indexOf(i) !== -1; })) notes.push({ kind: 'clash', msg: 'There is no estimate of test error: add cross-validation, a validation set, OOB error or a criterion such as BIC.' });
    var tuned = models.filter(function (i) { return M[i].tuned_by && !/^nothing|^none|^predictors/.test(M[i].tuned_by); });
    if (tuned.length && !sel.some(function (i) { return ['kfold', 'loocv', 'valset', 'oob', 'cp', 'bic', 'lampath', 'cverr', 'ccprune', 'earlystop'].indexOf(i) !== -1; })) notes.push({ kind: 'info', msg: tuned.map(function (i) { return M[i].name; }).join(', ') + ' — has a tuning parameter; choose it by cross-validation.' });
    var scaleNeed = ['ridge', 'lasso', 'enet', 'knn', 'knnreg', 'pca', 'pcr', 'pls', 'svm', 'svc', 'kmeans', 'snn', 'mlp'];
    if (sel.some(function (i) { return scaleNeed.indexOf(i) !== -1; }) && !has('standardize')) notes.push({ kind: 'info', msg: 'At least one step depends on the scale of the predictors — add standardization.' });
    if (has('cox') && !has('km')) notes.push({ kind: 'info', msg: 'Show Kaplan–Meier curves before the Cox model: they are the reader’s first check.' });
    if (has('hyptest') && !has('fwer') && !has('holm') && !has('fdr') && !has('tukey')) notes.push({ kind: 'clash', msg: 'Many tests with no FWER or FDR control: expect about α·m false positives.' });
    if (models.some(function (i) { return M[i].tasks.indexOf('surv') === -1; }) && sel.some(function (i) { return M[i].tasks.indexOf('surv') !== -1 && M[i].stage === 3; }) && has('censor')) notes.push({ kind: 'info', msg: 'Only survival models use censored observations correctly.' });
    return { ordered: ordered, notes: notes };
  }

  /** Rank fit-stage concepts for a Finder question q = {resp, goal, regime, data, shape}. */
  function rank(q, cat) {
    var out = [], stretch = [];
    cat.concepts.forEach(function (t) {
      var fitStage = t.stage === 3 || (q.resp === 'uns' && t.stage === 2 && t.tasks.indexOf('uns') !== -1) || (q.resp === 'test' && t.tasks.indexOf('test') !== -1 && t.kind !== 'concept');
      if (!fitStage) return;
      var tm = t.tasks.indexOf(q.resp) !== -1 || (q.resp === 'cls' && t.tasks.indexOf('multi') !== -1 && false);
      if (q.resp === 'multi' && t.tasks.indexOf('multi') === -1) tm = false;
      if (!tm) return;
      if (t.kind === 'algorithm' || t.kind === 'concept') return;
      var sc = 3, why = [];
      if (t.goals.indexOf(q.goal) !== -1) { sc += 2; why.push(q.goal === 'pred' ? 'built for prediction' : (q.goal === 'infer' ? 'supports inference' : 'exploratory')); }
      if (q.goal === 'infer' && t.interpretability != null) { sc += 0.6 * t.interpretability; if (t.interpretability >= 2) why.push('interpretable'); }
      if (q.goal === 'pred' && t.flexibility != null) sc += 0.25 * t.flexibility;
      if (t.regimes.indexOf(q.regime) !== -1) { sc += 1.5; if (q.regime === 'highdim') why.push('works with p ≥ n'); if (q.regime === 'small') why.push('fine with small n'); }
      var bad = (t.fails_in || []).indexOf(q.regime) !== -1;
      if (q.data && q.data !== 'tabular') { if (t.data.indexOf(q.data) !== -1) { sc += 2.5; why.push('made for ' + ({ image: 'images', text: 'text', seq: 'sequences' })[q.data]); } else if (t.data.indexOf('any') === -1) sc -= 2.5; }
      else if (t.data.indexOf('tabular') !== -1 || t.data.indexOf('any') !== -1) sc += 0.5;
      if (q.shape && q.shape !== 'unknown') { if (t.shape.indexOf(q.shape) !== -1) { sc += 1.4; why.push(({ linear: 'linear effects', smooth: 'smooth curves', complex: 'interactions & complex shapes' })[q.shape]); } else sc -= 1.2; }
      if (t.tasks.length === 1 && t.tasks[0] === q.resp) { sc += 1; why.unshift('dedicated to ' + ({ reg: 'regression', cls: 'binary outcomes', multi: 'several classes', count: 'counts', surv: 'survival data', uns: 'unlabelled data', test: 'testing' })[q.resp]); }
      if (q.data && q.data !== 'tabular' && t.data.length === 1 && t.data[0] === q.data) sc += 1;
      if (q.goal === 'pred' && (!q.data || q.data === 'tabular') && t.family === 'ens') { sc += 0.8; why.push('strong on tabular data'); }
      if (t.kind === 'model') sc += 0.2;
      var rec = { t: t, score: sc, why: why.join(' · ') || 'fits the task' };
      if (bad) { rec.why = 'fails when ' + ({ highdim: 'p ≥ n', small: 'n is small', large: 'n is huge' })[q.regime]; stretch.push(rec); } else out.push(rec);
    });
    out.sort(function (a, b) { return b.score - a.score; }); stretch.sort(function (a, b) { return b.score - a.score; });
    return { top: out, avoid: stretch };
  }
  function matchWorkflows(q, cat) {
    var res = [];
    (cat.workflows || []).forEach(function (w) {
      var m = w.match || {}, ok = true, n = 0, WT = { resp: 3, data: 2.5, regime: 1.5, shape: 1, goal: 1 };
      Object.keys(m).forEach(function (k) { var v = q[k]; if (v == null) { ok = false; return; } if (m[k].indexOf(v) !== -1) n += WT[k] || 1; else ok = false; });
      if (ok && n) res.push({ w: w, n: n });
    });
    res.sort(function (a, b) { return b.n - a.n; });
    return res.map(function (x) { return x.w; });
  }
  var NOTES = {
    'regime:highdim': 'With p ≥ n, training error, R², p-values and Cp mean nothing: least squares fits perfectly whatever the truth. Judge models only on held-out data, and keep every screening step inside the CV folds.',
    'regime:small': 'With small n, prefer low-variance methods (linear, LDA, lasso) and LOOCV or repeated k-fold; quantify uncertainty with the bootstrap.',
    'regime:large': 'With large n, flexible methods (boosting, forests, networks) can pay for their variance; a single validation split is often enough.',
    'resp:cls': 'Report a confusion matrix and the ROC/AUC, not just accuracy — and set the threshold from the costs of the two kinds of error.',
    'resp:multi': 'Stratify the CV folds by class; look at the confusion matrix to see which classes are confused.',
    'resp:count': 'Do not fit least squares to counts: it predicts negative values and gets the variance wrong. Check overdispersion.',
    'resp:surv': 'Never drop censored subjects or treat their censoring times as event times; check that censoring is unrelated to prognosis.',
    'resp:uns': 'There is no test error to optimise: scale the variables deliberately, try several choices, and check that the structure is stable.',
    'resp:test': 'Decide before looking whether a single false positive is costly (control FWER with Holm) or a proportion is acceptable (control FDR with BH).',
    'goal:infer': 'Coefficients answer “holding the others fixed” — watch for confounding and collinearity, and report intervals, not just p-values.',
    'goal:pred': 'Tune by cross-validation, then report error on a test set that no decision has touched.',
    'data:image': 'Start from a pretrained CNN with augmentation; training from scratch needs far more labelled images.',
    'data:text': 'A lasso-penalized logistic regression on bag-of-words is a strong, fast baseline before any sequence model.',
    'data:seq': 'Validate on later periods than you train on; never shuffle time series into random folds.'
  };

  var Pure = { analyseFlow: analyseFlow, rank: rank, matchWorkflows: matchWorkflows, RULES: RULES, STAGES: STAGES, NOTES: NOTES };
  if (typeof module !== 'undefined' && module.exports) { module.exports = Pure; return; }

  // ---------------------------------------------------------------- DOM
  var doc = root.document, ML = root.ML || { base: '' }, catP = null;
  function cat() { if (!catP) catP = fetch(ML.base + '/assets/data/concepts.json').then(function (r) { return r.json(); }); return catP; }
  function store(k, d) { try { var v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch (e) { return d; } }
  function save(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
  function h(s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function lvl(v, cls) { var s = '<span class="lvl' + (cls ? ' ' + cls : '') + '" aria-hidden="true">'; for (var i = 0; i < 4; i++) s += '<i' + (i <= v ? ' class="on"' : '') + '></i>'; return s + '</span>'; }
  var TASK = { reg: 'regression', cls: 'classification', multi: 'multi-class', count: 'counts', surv: 'survival', uns: 'unsupervised', test: 'inference', any: 'any task' };
  var FLEX = ['rigid', 'moderate', 'flexible', 'very flexible'], INTERP = ['black box', 'partly interpretable', 'interpretable', 'highly interpretable'];
  function link(t) { return ML.base + '/' + t.chapter_url.split('/').pop(); }
  function typeset(el) { if (root.MathJax && root.MathJax.typesetPromise) root.MathJax.typesetPromise([el]).catch(function () {}); }
  function specHTML(t, M, fams) {
    var fam = fams[t.family] || {};
    var chips = function (ids, vs) { return ids.map(function (i) { var o = M[i]; return o ? '<a class="chip' + (vs ? ' vs' : '') + '" href="' + link(o) + '">' + h(o.name) + '</a>' : ''; }).join(''); };
    return '<div class="spec"><div class="spec-head"><span class="spec-tile ' + (fam.b || '') + '"><span>' + t.n + '</span><b>' + h(t.symbol) + '</b></span><span class="spec-name"><b>' + h(t.name) + '</b><span>' + h(fam.name || t.family) + ' · ' + h(t.year) + '</span></span><span class="spec-kind k-' + t.kind + '">' + t.kind + '</span></div>' +
      '<p class="spec-what">' + h(t.what) + '</p>' + (t.formula_tex ? '<div class="spec-eq">' + h(t.formula_tex) + '</div>' : '') + '<dl class="spec-grid">' +
      '<div class="l"><dt>for</dt><dd>' + t.tasks.map(function (k) { return '<span class="tag t-' + k + '">' + TASK[k] + '</span>'; }).join('') + '</dd></div><div><dt>tuned by</dt><dd>' + h(t.tuned_by || 'nothing to tune') + '</dd></div>' +
      (t.flexibility != null ? '<div class="l"><dt>flexibility</dt><dd>' + lvl(t.flexibility) + FLEX[t.flexibility] + '</dd></div><div><dt>reads as</dt><dd>' + lvl(t.interpretability, 'interp') + INTERP[t.interpretability] + '</dd></div>' : '') +
      (t.assumes ? '<div class="full"><dt>assumes</dt><dd>' + h(t.assumes) + '</dd></div>' : '') +
      '<div class="l"><dt>good at</dt><dd>' + h(t.good_at) + '</dd></div><div><dt>watch</dt><dd>' + h(t.watch) + '</dd></div>' +
      (t.works_with.length ? '<div class="full"><dt>works with</dt><dd>' + chips(t.works_with) + '</dd></div>' : '') +
      (t.contrast_with.length ? '<div class="full"><dt>contrast</dt><dd>' + chips(t.contrast_with, true) + '</dd></div>' : '') +
      '<div class="full"><dt>python</dt><dd>' + t.python.map(function (p) { return '<code class="py">' + h(p) + '</code>'; }).join(' ') + '</dd></div></dl>' +
      '<div class="pt-actions"><a class="btn primary" href="' + link(t) + '">Read the section →</a><button class="btn" type="button" data-add="' + t.id + '"></button>' + (t.source_url ? '<a class="btn" href="' + h(t.source_url) + '" rel="noopener">Origin: ' + h(t.source) + ' ↗</a>' : '') + '<span class="lab-note">ISLP §' + h(t.islp_section) + ' · stage ' + t.stage + ' · ' + STAGES[t.stage] + '</span></div></div>';
  }
  function flowIds() { return store('ml-flow', []); }
  function setFlow(ids) { save('ml-flow', ids); doc.dispatchEvent(new CustomEvent('ml:flow', { detail: ids })); }
  function paintAddButtons() { var s = flowIds(); Array.prototype.forEach.call(doc.querySelectorAll('[data-add]'), function (b) { var on = s.indexOf(b.getAttribute('data-add')) !== -1; b.textContent = on ? '✓ in your workflow — remove' : '+ Add to workflow builder'; }); Array.prototype.forEach.call(doc.querySelectorAll('.el[data-id]'), function (e) { e.classList.toggle('instack', s.indexOf(e.getAttribute('data-id')) !== -1); }); }
  doc.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-add]'); if (!b) return;
    var id = b.getAttribute('data-add'), s = flowIds(), i = s.indexOf(id);
    if (i === -1) s.push(id); else s.splice(i, 1); setFlow(s); paintAddButtons();
  });
  doc.addEventListener('ml:flow', paintAddButtons);

  // --------------------------------------------------------------- the Map
  function initMap() {
    var table = doc.getElementById('ptable'), detail = doc.getElementById('ptDetail'), tools = doc.getElementById('ptTools');
    if (!table) return;
    paintAddButtons();
    if (!detail) return; // home page: tiles are plain links
    cat().then(function (Cg) {
      var M = byId(Cg), fams = {}; Cg.families.forEach(function (f) { fams[f.id] = f; });
      function show(id, scroll) {
        var t = M[id]; if (!t) return;
        Array.prototype.forEach.call(table.querySelectorAll('.el'), function (e) { e.classList.toggle('sel', e.getAttribute('data-id') === id); });
        detail.innerHTML = specHTML(t, M, fams); paintAddButtons(); typeset(detail);
        if (history.replaceState) history.replaceState(null, '', '#' + id);
        if (scroll) detail.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
      table.addEventListener('click', function (e) { var a = e.target.closest('.el[data-id]'); if (!a) return; e.preventDefault(); show(a.getAttribute('data-id'), true); });
      var hid = (location.hash || '').slice(1); show(M[hid] ? hid : 'lasso', !!M[hid]);
      if (tools) {
        var f = { q: '', pills: {} };
        var apply = function () {
          var n = 0;
          Array.prototype.forEach.call(table.querySelectorAll('.el[data-id]'), function (e) {
            var t = M[e.getAttribute('data-id')], ok = true;
            Object.keys(f.pills).forEach(function (k) {
              if (!f.pills[k]) return; var p = k.split(':');
              if (p[0] === 'task') ok = ok && (t.tasks.indexOf(p[1]) !== -1 || (p[1] === 'cls' && t.tasks.indexOf('multi') !== -1) || t.tasks.indexOf('any') !== -1);
              if (p[0] === 'goal') ok = ok && t.goals.indexOf(p[1]) !== -1;
              if (p[0] === 'regime') ok = ok && t.regimes.indexOf(p[1]) !== -1 && (t.fails_in || []).indexOf(p[1]) === -1;
              if (p[0] === 'interp') ok = ok && t.interpretability != null && t.interpretability >= +p[1];
              if (p[0] === 'flex') ok = ok && t.flexibility != null && t.flexibility >= +p[1];
              if (p[0] === 'kind') ok = ok && t.kind === p[1];
              if (p[0] === 'data') ok = ok && t.data.indexOf(p[1]) !== -1;
            });
            if (f.q) { var hay = (t.name + ' ' + t.what + ' ' + t.id + ' ' + t.python.join(' ') + ' ' + t.source + ' ' + t.kind + ' §' + t.islp_section).toLowerCase(); ok = ok && f.q.split(/\s+/).every(function (w) { return hay.indexOf(w) !== -1; }); }
            e.classList.toggle('dim', !ok); if (ok) n++;
          });
          var c = doc.getElementById('ptCount'); if (c) c.textContent = n + ' of ' + Cg.concepts.length + ' shown';
        };
        tools.addEventListener('click', function (e) { var b = e.target.closest('.pill'); if (!b) return; var k = b.getAttribute('data-f'), on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); f.pills[k] = on; apply(); });
        var inp = tools.querySelector('input[type="search"]'); if (inp) inp.addEventListener('input', function () { f.q = inp.value.trim().toLowerCase(); apply(); });
        apply();
      }
    });
  }

  // ------------------------------------------------------------ the Finder
  function initFinder() {
    var box = doc.getElementById('finder'); if (!box) return;
    var Q = [
      ['resp', 'What is the response?', [['reg', 'A number', 'wage, price, mpg'], ['cls', 'Yes / no', 'default, disease'], ['multi', 'One of several classes', 'species, tumour type'], ['count', 'A count', 'rentals per hour'], ['surv', 'Time to an event', 'some still waiting'], ['uns', 'No response', 'find structure'], ['test', 'Many hypotheses', 'one test per gene']]],
      ['goal', 'What do you need?', [['pred', 'Accurate predictions'], ['infer', 'Understanding', 'which predictors, how much'], ['explore', 'Exploration', 'groups, directions']]],
      ['regime', 'How much data?', [['small', 'Small n', 'tens to hundreds'], ['large', 'Large n', 'many thousands'], ['highdim', 'p ≥ n', 'more predictors than observations']]],
      ['data', 'What kind of data?', [['tabular', 'A table'], ['image', 'Images'], ['text', 'Text'], ['seq', 'A time series']]],
      ['shape', 'How do you expect Y to depend on X?', [['linear', 'Roughly linear'], ['smooth', 'Smooth curves'], ['complex', 'Interactions, thresholds'], ['unknown', 'No idea']]]
    ];
    var st = store('ml-finder', { resp: 'reg', goal: 'pred', regime: 'small', data: 'tabular', shape: 'unknown' });
    var form = doc.createElement('div'); form.className = 'qform';
    Q.forEach(function (q, qi) {
      var d = doc.createElement('div'); d.className = 'q';
      d.innerHTML = '<div class="q-h"><span>Q' + (qi + 1) + '</span>' + h(q[1]) + '</div><div class="opts" role="group" aria-label="' + h(q[1]) + '"></div>';
      var opts = d.querySelector('.opts');
      q[2].forEach(function (o) { var b = doc.createElement('button'); b.type = 'button'; b.className = 'opt'; b.setAttribute('data-k', q[0]); b.setAttribute('data-v', o[0]); b.innerHTML = h(o[1]) + (o[2] ? '<small>' + h(o[2]) + '</small>' : ''); opts.appendChild(b); });
      form.appendChild(d);
    });
    var res = doc.createElement('div'); res.className = 'result'; res.setAttribute('aria-live', 'polite');
    box.appendChild(form); box.appendChild(res);
    function paint() { Array.prototype.forEach.call(form.querySelectorAll('.opt'), function (b) { b.setAttribute('aria-pressed', String(st[b.getAttribute('data-k')] === b.getAttribute('data-v'))); }); }
    form.addEventListener('click', function (e) { var b = e.target.closest('.opt'); if (!b) return; st[b.getAttribute('data-k')] = b.getAttribute('data-v'); save('ml-finder', st); paint(); run(); });
    function run() {
      cat().then(function (Cg) {
        var M = byId(Cg), r = rank(st, Cg), wfs = matchWorkflows(st, Cg), html = '', fams = {}; Cg.families.forEach(function (f) { fams[f.id] = f; });
        if (wfs.length) {
          var w = wfs[0];
          html += '<h3>Start from this workflow</h3><div class="recipe-wrap"><div class="recipe-head"><b>' + h(w.title) + '</b><span>' + h(w.when) + '</span></div><ol class="recipe">' +
            w.steps.map(function (s) { var o = M[s.t]; return '<li><b>' + (o ? '<a href="' + link(o) + '">' + h(s.b || o.name) + '</a>' : h(s.b)) + '</b>' + h(s.d) + '</li>'; }).join('') +
            '</ol><p class="recipe-note"><strong>Expect:</strong> ' + h(w.expect) + (w.watch ? ' <strong>Watch:</strong> ' + h(w.watch) : '') + '</p>' +
            '<div class="pt-actions"><button class="btn" type="button" id="finderToFlow">Send these steps to the workflow builder</button><a class="btn" href="' + ML.base + '/workflows.html#w-' + w.id + '">All workflows →</a></div></div>';
          if (wfs[1]) html += '<p class="lab-note">Also relevant: <a href="' + ML.base + '/workflows.html#w-' + wfs[1].id + '">' + h(wfs[1].title) + '</a>' + (wfs[2] ? ' · <a href="' + ML.base + '/workflows.html#w-' + wfs[2].id + '">' + h(wfs[2].title) + '</a>' : '') + '.</p>';
        }
        html += '<h3>Ranked shortlist <small class="lab-note">(' + r.top.length + ' methods fit)</small></h3><ol class="rank">';
        r.top.slice(0, 10).forEach(function (x) { var t = x.t, fam = fams[t.family] || {}; html += '<li class="' + (fam.b || '') + '"><span class="rk-s">' + h(t.symbol) + '</span><span class="rk-t"><b><a href="' + link(t) + '">' + h(t.name) + '</a></b><span>' + h(t.what) + '</span></span><span class="rk-why">' + h(x.why) + (t.flexibility != null ? '<br>flex ' + lvl(t.flexibility) + ' read ' + lvl(t.interpretability, 'interp') : '') + '</span></li>'; });
        html += '</ol>';
        var notes = ['resp:' + st.resp, 'goal:' + st.goal, 'regime:' + st.regime, 'data:' + st.data].map(function (k) { return NOTES[k]; }).filter(Boolean);
        if (notes.length) html += '<h3>Watch for</h3><ul class="warnlist">' + notes.map(function (m) { return '<li class="info">' + h(m) + '</li>'; }).join('') + '</ul>';
        if (r.avoid.length) html += '<h3>Avoid here</h3><p class="lab-note">' + r.avoid.slice(0, 8).map(function (x) { return '<a href="' + link(x.t) + '">' + h(x.t.name) + '</a> (' + h(x.why) + ')'; }).join(' · ') + '</p>';
        res.innerHTML = html;
        var tf = doc.getElementById('finderToFlow');
        if (tf && wfs.length) tf.addEventListener('click', function () { setFlow(wfs[0].steps.map(function (s) { return s.t; }).filter(function (i, k, a) { return M[i] && a.indexOf(i) === k; })); tf.textContent = '✓ Sent — open the Workflow Builder to edit'; });
      });
    }
    paint(); run();
  }

  // -------------------------------------------------------- workflow builder
  function initBuilder() {
    var box = doc.getElementById('builder'); if (!box) return;
    cat().then(function (Cg) {
      var M = byId(Cg), pool = doc.createElement('div'), out = doc.createElement('div');
      pool.className = 'pool'; out.className = 'out'; box.appendChild(pool); box.appendChild(out);
      var groups = {}; Cg.concepts.forEach(function (t) { if (t.stage === 0 && t.id !== 'highdim' && t.id !== 'censor' && t.id !== 'curse') return; (groups[t.stage] = groups[t.stage] || []).push(t); });
      Object.keys(groups).sort(function (a, b) { return a - b; }).forEach(function (s) {
        var hd = doc.createElement('div'); hd.className = 'pool-h'; hd.textContent = s + ' · ' + STAGES[s]; pool.appendChild(hd);
        groups[s].forEach(function (t) { var b = doc.createElement('button'); b.type = 'button'; b.className = 'opt'; b.setAttribute('data-t', t.id); b.textContent = t.name; pool.appendChild(b); });
      });
      function render() {
        var ids = flowIds(), a = analyseFlow(ids, Cg);
        Array.prototype.forEach.call(pool.querySelectorAll('.opt'), function (b) { b.setAttribute('aria-pressed', String(ids.indexOf(b.getAttribute('data-t')) !== -1)); });
        var html = '<div class="recipe-head"><b>Your workflow</b><span>' + a.ordered.length + ' steps · sorted into analysis order</span></div>';
        if (!a.ordered.length) html += '<p class="lab-note">Pick concepts on the left (or press “Add to workflow builder” on any spec card on the Map, or send a workflow from the Method Finder). The builder orders them by stage and checks known conflicts, redundancies and missing steps — a test-error estimate, standardization, multiple-testing control.</p>';
        else {
          html += '<ol class="stage-list">' + a.ordered.map(function (id, i) { var t = M[id]; return '<li><span class="sn">' + (i + 1) + '</span><span><b><a href="' + link(t) + '">' + h(t.name) + '</a></b><br><span class="sg">' + t.stage + ' · ' + STAGES[t.stage] + ' · ' + t.kind + '</span></span><button type="button" aria-label="Remove ' + h(t.name) + '" data-rm="' + id + '">×</button></li>'; }).join('') + '</ol>';
          html += '<ul class="warnlist">' + a.notes.map(function (n) { return '<li class="' + (n.kind === 'good' ? 'ok' : (n.kind === 'info' || n.kind === 'order' ? 'info' : '')) + '"><b>' + ({ clash: 'Problem', redundant: 'Redundant', order: 'Order', good: 'Works well', info: 'Note' })[n.kind] + ':</b> ' + h(n.msg) + '</li>'; }).join('') + '</ul>';
          html += '<div class="pt-actions"><button class="btn" type="button" id="flowCopy">Copy plan as text</button><button class="btn" type="button" id="flowClear">Clear</button></div>';
        }
        out.innerHTML = html;
        var cp = doc.getElementById('flowCopy'); if (cp) cp.addEventListener('click', function () { var txt = a.ordered.map(function (id, i) { return (i + 1) + '. ' + M[id].name + ' [' + STAGES[M[id].stage] + ']'; }).join('\n') + '\n' + a.notes.map(function (n) { return '- ' + n.kind + ': ' + n.msg; }).join('\n'); if (navigator.clipboard) navigator.clipboard.writeText(txt); cp.textContent = 'Copied'; });
        var cl = doc.getElementById('flowClear'); if (cl) cl.addEventListener('click', function () { setFlow([]); });
      }
      pool.addEventListener('click', function (e) { var b = e.target.closest('.opt'); if (!b) return; var id = b.getAttribute('data-t'), s = flowIds(), i = s.indexOf(id); if (i === -1) s.push(id); else s.splice(i, 1); setFlow(s); });
      out.addEventListener('click', function (e) { var b = e.target.closest('[data-rm]'); if (!b) return; var s = flowIds(), i = s.indexOf(b.getAttribute('data-rm')); if (i !== -1) s.splice(i, 1); setFlow(s); });
      doc.addEventListener('ml:flow', render); render();
      var load = doc.querySelectorAll('[data-load-flow]');
      Array.prototype.forEach.call(load, function (b) { b.addEventListener('click', function () { var w = (Cg.workflows || []).filter(function (x) { return x.id === b.getAttribute('data-load-flow'); })[0]; if (w) { setFlow(w.steps.map(function (s) { return s.t; }).filter(function (i, k, arr) { return M[i] && arr.indexOf(i) === k; })); box.scrollIntoView({ behavior: 'smooth', block: 'start' }); } }); });
    });
  }

  function init() { initMap(); initFinder(); initBuilder(); }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', init); else init();
})(typeof window !== 'undefined' ? window : this);
