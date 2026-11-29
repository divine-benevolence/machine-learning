/* ==========================================================================
   Machine Learning — figures
   MLFigs.algo[name](box, stage, lineIndex): visuals synced to algorithm plates.
   <div class="fig" data-fig="name">: standalone, theme-aware SVG figures.
   Colours are CSS custom properties, so every figure follows the theme and accent.
   Data are generated from seeded random numbers (MLPure.rng): every reader sees
   the same picture, and nothing is copied from the book.
   ========================================================================== */
(function () {
  'use strict';
  var K = window.MLKit, Pu = window.MLPure;
  if (!K || !Pu) return;
  var R = K.R, L = K.L, T = K.T, P = K.P, C = K.C, frame = K.frame, line = K.line, CL = K.CL, legend = K.legend;
  function svg(w, h, inner, label) { return '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="' + K.esc(label || '') + '">' + inner + '</svg>'; }
  var rng = Pu.rng, randn = Pu.randn, linspace = Pu.linspace;
  var A = {}, F = {};

  // ---------------------------------------------------------------- algorithm plates

  // KNN: query point, distances, K nearest, vote.  stage 0 data · 1 query · 2 distances · 3 neighbours · 4 vote
  A.knn = function (box, s) {
    var r = rng(5), pts = [], q = [0.52, 0.48], k = 5, out = '';
    for (var i = 0; i < 26; i++) pts.push([0.08 + 0.84 * r(), 0.08 + 0.84 * r(), r() < 0.5 ? 1 : 0]);
    var d = pts.map(function (p, i) { return [Math.hypot(p[0] - q[0], p[1] - q[1]), i]; }).sort(function (a, b) { return a[0] - b[0]; }), nb = d.slice(0, k).map(function (x) { return x[1]; });
    var Fr = frame(10, 10, 220, 150, [0, 1], [0, 1], { xt: [], yt: [] });
    if (s >= 3) out += C(Fr.X(q[0]), Fr.Y(q[1]), Math.abs(Fr.X(d[k - 1][0]) - Fr.X(0)) * 1, 'var(--acc)', { op: 0.1, stroke: 'var(--acc)' });
    pts.forEach(function (p, i) { if (s === 2 || (s >= 3 && nb.indexOf(i) !== -1)) out += L(Fr.X(q[0]), Fr.Y(q[1]), Fr.X(p[0]), Fr.Y(p[1]), nb.indexOf(i) !== -1 ? 'var(--acc)' : 'var(--rule-2)', { w: nb.indexOf(i) !== -1 && s >= 3 ? 1.4 : 0.8 }); });
    pts.forEach(function (p, i) { out += C(Fr.X(p[0]), Fr.Y(p[1]), 4, p[2] ? 'var(--c5)' : 'var(--c1)', { op: s >= 3 && nb.indexOf(i) === -1 ? 0.3 : 0.9 }); });
    var votes = nb.reduce(function (a, i) { return a + pts[i][2]; }, 0);
    if (s >= 1) out += '<rect x="' + (Fr.X(q[0]) - 5) + '" y="' + (Fr.Y(q[1]) - 5) + '" width="10" height="10" style="fill:' + (s >= 4 ? (votes > k / 2 ? 'var(--c5)' : 'var(--c1)') : 'var(--surface)') + ';stroke:var(--ink);stroke-width:1.6"/>';
    out += R(10, 10, 220, 150, 'none', { stroke: 'var(--rule-2)' });
    var msg = ['training points from two classes', 'a new observation x₀ to classify', 'distance from x₀ to every training point', 'keep the K = 5 nearest: the neighbourhood 𝒩₀', 'vote: ' + votes + ' of 5 are rose → Pr̂(rose | x₀) = ' + (votes / 5).toFixed(1)][Math.min(s, 4)];
    out += T(244, 40, 'K = 5', { fill: 'var(--ink)', size: 11 }) + T(244, 60, msg.slice(0, 28), { size: 9.5 }) + T(244, 74, msg.slice(28, 56), { size: 9.5 }) + T(244, 88, msg.slice(56), { size: 9.5 });
    box.innerHTML = svg(400, 170, out, 'K-nearest neighbours');
  };

  // IRLS for logistic regression: curve after each Newton step.  stage = iteration 0..5
  A.irls = function (box, s) {
    var r = rng(12), X = [], y = [];
    for (var i = 0; i < 120; i++) { var x = 3 * randn(r); X.push([1, x]); y.push(r() < Pu.sigmoid(-0.5 + 1.2 * x) ? 1 : 0); }
    var b = [0, 0], path = [b.slice()];
    for (var it = 0; it < 6; it++) { var H = [[0, 0], [0, 0]], g = [0, 0]; X.forEach(function (x, k) { var p = Pu.sigmoid(b[0] + b[1] * x[1]), w = p * (1 - p); g[0] += y[k] - p; g[1] += (y[k] - p) * x[1]; H[0][0] += w; H[0][1] += w * x[1]; H[1][1] += w * x[1] * x[1]; }); H[1][0] = H[0][1]; var dlt = Pu.solve(H, g); b = [b[0] + dlt[0], b[1] + dlt[1]]; path.push(b.slice()); }
    var Fr = frame(30, 10, 230, 140, [-8, 8], [-0.05, 1.05], { xt: [-8, 0, 8], yt: [0, 0.5, 1] }), out = Fr.axes(), gx = linspace(-8, 8, 80), st = Math.min(s, 6);
    X.forEach(function (x, k) { out += C(Fr.X(x[1]), Fr.Y(y[k] ? 1 : 0), 2, y[k] ? 'var(--c5)' : 'var(--c1)', { op: 0.35 }); });
    for (var j = 0; j < st; j++) out += P(line(gx, gx.map(function (v) { return Pu.sigmoid(path[j][0] + path[j][1] * v); }), Fr), 'var(--ink-4)', { w: 1 });
    out += P(line(gx, gx.map(function (v) { return Pu.sigmoid(path[st][0] + path[st][1] * v); }), Fr), 'var(--acc)', { w: 2.2 });
    var ll = Pu.logLik(X, y, path[st]);
    out += T(272, 30, 'iteration ' + st, { fill: 'var(--ink)', size: 11 }) + T(272, 50, 'β₀ = ' + path[st][0].toFixed(3), { size: 9.5 }) + T(272, 64, 'β₁ = ' + path[st][1].toFixed(3), { size: 9.5 }) + T(272, 84, 'ℓ(β) = ' + ll.toFixed(2), { size: 9.5, fill: 'var(--acc)' });
    box.innerHTML = svg(400, 165, out, 'Newton–Raphson for logistic regression');
  };

  // k-fold CV: the folds rotate.  stage 0 shuffle · 1..5 fold k held out · 6 average
  A.kfold = function (box, s) {
    var out = '', k = 5, n = 30, cw = 11, x0 = 10;
    for (var row = 0; row < k; row++) {
      var y = 14 + row * 24, active = s >= 1 && s <= 5 ? s - 1 : (s === 6 ? -2 : -1);
      for (var i = 0; i < n; i++) { var f = i % k, held = f === row, col = held ? 'var(--acc)' : 'var(--c1)', op = (active === row || active === -2) ? (held ? 0.95 : 0.4) : 0.15; if (s === 0) { col = 'var(--ink-4)'; op = 0.5; } out += R(x0 + i * cw, y, cw - 2, 16, col, { op: op, rx: 2 }); }
      out += T(x0 + n * cw + 8, y + 12, s === 0 ? '' : 'fold ' + (row + 1) + ' held out' + (s >= row + 1 && s <= 6 ? ' → MSE' + (row + 1) : ''), { size: 9.5, fill: active === row ? 'var(--ink)' : 'var(--ink-3)' });
    }
    out += T(x0, 146, s === 0 ? 'shuffle n = 30 observations, cut into k = 5 folds' : (s === 6 ? 'CV(5) = (MSE₁ + … + MSE₅) / 5' : 'train on the blue 4/5, test on the accent 1/5'), { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(470, 155, out, 'k-fold cross-validation');
  };

  // Bootstrap: resample with replacement.  stage 0 sample · 1 draw · 2 more draws · 3 distribution
  A.bootstrap = function (box, s) {
    var out = '', r = rng(3), z = [3.4, 5.1, 2.7, 4.4, 6.0], cols = [CL[0], CL[1], CL[2], CL[3], CL[4]];
    out += T(10, 16, 'original data Z (n = 5)', { size: 9.5, fill: 'var(--ink)' });
    z.forEach(function (v, i) { out += R(10 + i * 26, 22, 22, 22, cols[i], { op: 0.85, rx: 4 }) + T(21 + i * 26, 37, String(i + 1), { anchor: 'middle', size: 9.5, fill: 'var(--surface)' }); });
    var B = s >= 2 ? 4 : (s >= 1 ? 1 : 0), reps = [];
    for (var b = 0; b < B; b++) {
      var idx = []; for (var j = 0; j < 5; j++) idx.push(Math.floor(r() * 5)); reps.push(idx);
      var y = 62 + b * 24; out += T(10, y + 15, 'Z*' + (b + 1), { size: 9.5 });
      idx.forEach(function (ii, j2) { out += R(40 + j2 * 26, y, 22, 20, cols[ii], { op: 0.85, rx: 4 }) + T(51 + j2 * 26, y + 14, String(ii + 1), { anchor: 'middle', size: 9.5, fill: 'var(--surface)' }); });
      var m = idx.reduce(function (a, ii) { return a + z[ii]; }, 0) / 5; out += T(180, y + 14, '→ α̂*' + (b + 1) + ' = ' + m.toFixed(2), { size: 9.5, fill: 'var(--ink-2)' });
    }
    if (s >= 3) { var rr = rng(9), vals = []; for (var q = 0; q < 400; q++) { var t = 0; for (var u = 0; u < 5; u++) t += z[Math.floor(rr() * 5)]; vals.push(t / 5); } var Fh = frame(290, 40, 170, 100, [2.5, 6], [0, 1], { xt: [3, 4, 5, 6], yt: [] }), h = new Array(14).fill(0); vals.forEach(function (v) { var k = Math.min(13, Math.max(0, Math.floor((v - 2.5) / 3.5 * 14))); h[k]++; }); var mx = Math.max.apply(null, h); out += Fh.axes(); h.forEach(function (c, k) { out += R(290 + k * 170 / 14, 140 - 100 * c / mx, 170 / 14 - 1, 100 * c / mx, 'var(--acc)', { op: 0.6 }); }); out += T(290, 32, 'B = 400 replicates: SE = ' + Pu.sd(vals).toFixed(2), { size: 9.5, fill: 'var(--ink)' }); }
    box.innerHTML = svg(470, 165, out, 'The bootstrap');
  };

  // Forward stepwise: model sequence.  stage 0 null · 1..4 add a variable · 5 choose
  A.forward = function (box, s) {
    var vars = ['Rating', 'Income', 'Student', 'Limit', 'Cards', 'Age'], order = [0, 1, 2, 3], rss = [84, 64, 40, 32, 31.2], out = '';
    var Fr = frame(220, 14, 220, 120, [0, 4], [25, 90], { xt: [0, 1, 2, 3, 4], yt: [], xl: 'model size k', yl: 'training RSS (scaled)' }); out += Fr.axes();
    var st = Math.min(s, 4), xs = [], ys = []; for (var k = 0; k <= st; k++) { xs.push(k); ys.push(rss[k]); }
    out += P(line(xs, ys, Fr), 'var(--acc)', { w: 2 }); xs.forEach(function (k) { out += C(Fr.X(k), Fr.Y(rss[k]), 3.5, s >= 5 && k === 3 ? 'var(--c2)' : 'var(--acc)'); });
    vars.forEach(function (v, i) { var inM = order.slice(0, st).indexOf(i) !== -1, next = s >= 1 && s <= 4 && order[st - 1] === i; out += R(10, 14 + i * 22, 150, 18, inM ? 'var(--acc)' : 'var(--surface)', { op: inM ? (next ? 0.9 : 0.35) : 1, rx: 4, stroke: 'var(--rule-2)' }) + T(18, 27 + i * 22, v, { size: 10, fill: 'var(--ink)' }); });
    out += T(10, 154, ['ℳ₀: intercept only', 'ℳ₁: add the best single predictor', 'ℳ₂: keep it, add the best second', 'ℳ₃: …and so on, never removing', 'ℳ₄: p(p+1)/2 + 1 fits, not 2ᵖ', 'choose among ℳ₀…ℳ₄ by Cp, BIC or CV'][Math.min(s, 5)], { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(450, 162, out, 'Forward stepwise selection');
  };

  // Coordinate descent for the lasso.  stage 0 start · 1 partial residual · 2 soft-threshold · 3 cycle · 4 converged
  A.coord = function (box, s) {
    var out = '', Fr = frame(30, 14, 200, 130, [-3, 3], [-2.2, 2.2], { xt: [-2, 0, 2], yt: [-2, 0, 2], xl: 'z = ⟨xⱼ, rⱼ⟩/n', yl: 'β̂ⱼ' }), lam = 1, gx = linspace(-3, 3, 61);
    out += Fr.axes() + P(line(gx, gx, Fr), 'var(--ink-4)', { w: 1, dash: '3 3' }) + P(line(gx, gx.map(function (z) { return Math.sign(z) * Math.max(Math.abs(z) - lam, 0); }), Fr), s >= 2 ? 'var(--acc)' : 'var(--ink-4)', { w: s >= 2 ? 2.2 : 1 });
    if (s >= 2) out += R(Fr.X(-lam), 14, Fr.X(lam) - Fr.X(-lam), 130, 'var(--c1)', { op: 0.08 }) + T(Fr.X(0), 26, '|z| ≤ λ → 0', { anchor: 'middle', size: 9, fill: 'var(--c1)' });
    var bars = [[1.8, 0.9, 0.8], [0.6, 0, 0], [-1.3, -0.4, -0.3], [0.2, 0, 0]], st = Math.min(s, 4);
    bars.forEach(function (b, j) { var v = st >= 4 ? b[2] : (st >= 3 ? b[1] : (st >= 2 && j === 0 ? b[1] : 0)); out += T(270, 30 + j * 26, 'β' + (j + 1), { size: 10, fill: 'var(--ink)' }) + R(300, 20 + j * 26, Math.abs(v) * 50, 14, v === 0 ? 'var(--ink-4)' : 'var(--acc)', { op: 0.8, rx: 2 }) + T(306 + Math.abs(v) * 50, 31 + j * 26, v.toFixed(2), { size: 9 }); });
    out += T(260, 150, ['all β = 0; r = y', 'rⱼ = y − Σₖ≠ⱼ xₖβₖ', 'βⱼ ← S(z, λ): shrink, maybe to 0', 'sweep j = 1…p, repeat', 'converged: two zeros'][st], { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(430, 160, out, 'Coordinate descent for the lasso');
  };

  // Backfitting for a GAM: partial residuals and smooths.  stage 0 init · 1 f1 · 2 f2 · 3 f3 · 4 converged
  A.backfit = function (box, s) {
    var out = '', fs = [function (x) { return Math.sin(2.5 * x); }, function (x) { return 0.6 * x * x - 0.5; }, function (x) { return -0.5 * x; }], names = ['f₁(age)', 'f₂(year)', 'f₃(edu)'], gx = linspace(-1.5, 1.5, 40), r = rng(4);
    for (var j = 0; j < 3; j++) {
      var Fr = frame(10 + j * 140, 20, 120, 100, [-1.5, 1.5], [-1.6, 1.6], { xt: [], yt: [] }), done = s >= j + 1, cur = s === j + 1;
      out += R(10 + j * 140, 20, 120, 100, cur ? 'var(--acc-soft)' : 'var(--surface)', { stroke: cur ? 'var(--acc)' : 'var(--rule-2)', rx: 4 }) + T(14 + j * 140, 14, names[j], { size: 10, fill: 'var(--ink)' });
      if (cur || s >= 4) for (var i = 0; i < 30; i++) { var x = -1.4 + 2.8 * r(); out += C(Fr.X(x), Fr.Y(fs[j](x) + 0.35 * randn(r)), 1.8, 'var(--ink-3)', { op: 0.6 }); }
      out += P(line(gx, gx.map(function (x) { return done ? fs[j](x) * (s >= 4 ? 1 : 0.85) : 0; }), Fr), done ? 'var(--acc)' : 'var(--ink-4)', { w: done ? 2 : 1 });
    }
    out += T(10, 145, ['start: β₀ = ȳ, every fⱼ = 0', 'smooth y − β₀ − f₂ − f₃ against age → f₁', 'smooth y − β₀ − f₁ − f₃ against year → f₂', 'smooth y − β₀ − f₁ − f₂ against education → f₃', 'cycle until no fⱼ changes: the additive fit'][Math.min(s, 4)], { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(430, 155, out, 'Backfitting');
  };

  // Recursive binary splitting on a 2-D partition.  stage = number of splits 0..4
  A.rbs = function (box, s) {
    var D = Pu.boxData(120, 3), T0 = Pu.growClsTree(D.X, D.y, 4, 4), k = Math.min(s, T0.seq.length), snap = Pu.treeAt(T0, k), Fr = frame(10, 10, 150, 150, [0, 1], [0, 1], { xt: [], yt: [] }), out = '';
    snap.leaves.forEach(function (lf) { var b = [Math.max(0, lf.box[0]), Math.min(1, lf.box[1]), Math.max(0, lf.box[2]), Math.min(1, lf.box[3])]; out += R(Fr.X(b[0]), Fr.Y(b[3]), Fr.X(b[1]) - Fr.X(b[0]), Fr.Y(b[2]) - Fr.Y(b[3]), lf.pred ? 'var(--c5)' : 'var(--c1)', { op: 0.16 }); });
    D.X.forEach(function (x, i) { out += C(Fr.X(x[0]), Fr.Y(x[1]), 2, D.y[i] ? 'var(--c5)' : 'var(--c1)'); });
    T0.seq.slice(0, k).forEach(function (q, i) { var b = q.node.box, b0 = [Math.max(0, b[0]), Math.min(1, b[1]), Math.max(0, b[2]), Math.min(1, b[3])], col = i === k - 1 ? 'var(--acc)' : 'var(--ink-2)', w = i === k - 1 ? 2.4 : 1.2; out += q.j === 0 ? L(Fr.X(q.s), Fr.Y(b0[2]), Fr.X(q.s), Fr.Y(b0[3]), col, { w: w }) : L(Fr.X(b0[0]), Fr.Y(q.s), Fr.X(b0[1]), Fr.Y(q.s), col, { w: w }); });
    out += R(10, 10, 150, 150, 'none', { stroke: 'var(--rule-2)' });
    var last = T0.seq[k - 1];
    out += T(176, 30, k ? 'split ' + k + ': X' + (last.j ? '₂' : '₁') + ' < ' + last.s.toFixed(2) : 'one region: predict the majority', { size: 10, fill: 'var(--ink)' });
    out += T(176, 48, k ? 'Gini drop × n = ' + last.gain.toFixed(1) : 'try every j and s', { size: 9.5 }) + T(176, 64, snap.leaves.length + ' regions', { size: 9.5 }) + T(176, 96, 'greedy: the best split now,', { size: 9.5 }) + T(176, 110, 'not the best tree overall', { size: 9.5 });
    box.innerHTML = svg(400, 170, out, 'Recursive binary splitting');
  };

  // Boosting: fit residuals with small trees.  stage = b (0..5)
  A.boost = function (box, s) {
    var r = rng(2), xs = [], ys = [], n = 60, lam = 0.5; for (var i = 0; i < n; i++) { var x = r(); xs.push(x); ys.push(Math.sin(2 * Math.PI * x) + 0.25 * randn(r)); }
    var fhat = xs.map(function () { return 0; }), b = Math.min(s, 6), stump = null;
    for (var t = 0; t < b; t++) { var res = ys.map(function (y, k) { return y - fhat[k]; }), best = null; for (var c = 0.05; c < 0.96; c += 0.01) { var l = [], rr = []; xs.forEach(function (x, k) { (x < c ? l : rr).push(res[k]); }); if (l.length < 3 || rr.length < 3) continue; var ml = Pu.mean(l), mr = Pu.mean(rr), sse = 0; xs.forEach(function (x, k) { var d = res[k] - (x < c ? ml : mr); sse += d * d; }); if (!best || sse < best.sse) best = { sse: sse, c: c, ml: ml, mr: mr }; } stump = best; fhat = fhat.map(function (v, k) { return v + lam * (xs[k] < best.c ? best.ml : best.mr); }); }
    var Fa = frame(26, 12, 170, 120, [0, 1], [-1.6, 1.6], { xt: [], yt: [] }), Fb = frame(226, 12, 170, 120, [0, 1], [-1.6, 1.6], { xt: [], yt: [] }), out = R(26, 12, 170, 120, 'none', { stroke: 'var(--rule-2)' }) + R(226, 12, 170, 120, 'none', { stroke: 'var(--rule-2)' });
    var ord = xs.map(function (x, k) { return [x, k]; }).sort(function (a, c) { return a[0] - c[0]; });
    xs.forEach(function (x, k) { out += C(Fa.X(x), Fa.Y(ys[k]), 1.8, 'var(--ink-3)') + C(Fb.X(x), Fb.Y(ys[k] - fhat[k]), 1.8, 'var(--c1)'); });
    out += P(line(ord.map(function (o) { return o[0]; }), ord.map(function (o) { return fhat[o[1]]; }), Fa), 'var(--acc)', { w: 2 });
    if (stump && b > 0) out += L(Fb.X(0), Fb.Y(0), Fb.X(1), Fb.Y(0), 'var(--rule-2)') + T(230, 128, 'last stump fitted to these residuals', { size: 8.5 });
    out += T(26, 9, 'f̂(x) after B = ' + b + ' stumps (λ = ' + lam + ')', { size: 9.5, fill: 'var(--ink)' }) + T(226, 9, 'residuals rᵢ = yᵢ − f̂(xᵢ)', { size: 9.5, fill: 'var(--ink)' });
    out += T(26, 150, b === 0 ? 'start: f̂ = 0, residuals = y' : 'each stump explains a little of what is left; λ slows the learning', { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(420, 158, out, 'Boosting');
  };

  // Backprop: forward then backward through a 2-3-1 network.  stage 0 net · 1 forward · 2 loss · 3 backward · 4 update
  A.backprop = function (box, s) {
    var out = '', L0 = [[40, 50], [40, 110]], L1 = [[170, 30], [170, 80], [170, 130]], L2 = [[300, 80]];
    L0.forEach(function (a) { L1.forEach(function (b) { out += L(a[0], a[1], b[0], b[1], s === 1 ? 'var(--c1)' : (s === 3 || s === 4 ? 'var(--c5)' : 'var(--rule-2)'), { w: s === 4 ? 2 : 1.2, op: 0.8 }); }); });
    L1.forEach(function (a) { out += L(a[0], a[1], L2[0][0], L2[0][1], s === 1 ? 'var(--c1)' : (s >= 3 ? 'var(--c5)' : 'var(--rule-2)'), { w: s === 4 ? 2 : 1.2, op: 0.8 }); });
    L0.forEach(function (a, i) { out += C(a[0], a[1], 13, 'var(--surface)', { stroke: 'var(--ink-2)', sw: 1.4 }) + T(a[0], a[1] + 4, 'x' + (i + 1), { anchor: 'middle', size: 10, fill: 'var(--ink)' }); });
    L1.forEach(function (a, i) { out += C(a[0], a[1], 13, s >= 1 ? 'var(--acc-soft)' : 'var(--surface)', { stroke: 'var(--ink-2)', sw: 1.4 }) + T(a[0], a[1] + 4, 'A' + (i + 1), { anchor: 'middle', size: 10, fill: 'var(--ink)' }); });
    out += C(L2[0][0], L2[0][1], 15, s >= 2 ? 'var(--acc)' : 'var(--surface)', { stroke: 'var(--ink-2)', sw: 1.4 }) + T(300, 84, 'f(x)', { anchor: 'middle', size: 10, fill: s >= 2 ? 'var(--on-acc)' : 'var(--ink)' });
    if (s >= 2) out += T(330, 70, 'R = ½(y − f)²', { size: 9.5, fill: 'var(--ink)' });
    if (s === 3) out += T(330, 96, '∂R/∂f = −(y − f)', { size: 9.5, fill: 'var(--c5)' }) + T(196, 158, '← δ flows back: ∂R/∂wₖⱼ = δₖ · xⱼ', { size: 9.5, fill: 'var(--c5)' });
    if (s === 1) out += T(40, 158, 'forward: zₖ = wₖ₀ + Σⱼ wₖⱼxⱼ,  Aₖ = g(zₖ) →', { size: 9.5, fill: 'var(--c1)' });
    if (s === 4) out += T(40, 158, 'update every weight: w ← w − ρ · ∂R/∂w', { size: 9.5, fill: 'var(--c5)' });
    box.innerHTML = svg(430, 168, out, 'Backpropagation');
  };

  // Kaplan–Meier product-limit steps.  stage 0 data · 1..4 event times · 5 curve
  A.km = function (box, s) {
    var data = [[2, 1], [3, 0], [5, 1], [6, 1], [8, 0], [9, 1], [12, 0], [14, 1]], out = '', Fr = frame(220, 14, 190, 120, [0, 15], [0, 1.05], { xt: [0, 5, 10, 15], yt: [0, 0.5, 1], xl: 'months', yl: 'Ŝ(t)' });
    data.forEach(function (d, i) { var y = 14 + i * 16; out += L(20, y, 20 + d[0] * 11, y, 'var(--ink-3)', { w: 2 }) + (d[1] ? C(20 + d[0] * 11, y, 4, 'var(--c5)') : L(20 + d[0] * 11 - 4, y - 5, 20 + d[0] * 11 + 4, y + 5, 'var(--c1)', { w: 2 }) + L(20 + d[0] * 11 - 4, y + 5, 20 + d[0] * 11 + 4, y - 5, 'var(--c1)', { w: 2 })); });
    out += T(20, 150, '● death   × censored', { size: 9.5 }) + Fr.axes();
    var Ssum = 1, pts = [[0, 1]], risk = 8, ev = 0, lines = [];
    data.forEach(function (d) { if (d[1]) { ev++; if (ev <= Math.min(s, 5)) { lines.push('t=' + d[0] + ': ' + risk + ' at risk, 1 died → ×' + ((risk - 1) / risk).toFixed(2)); Ssum *= (risk - 1) / risk; pts.push([d[0], Ssum]); } } risk--; });
    pts.push([s >= 5 ? 15 : pts[pts.length - 1][0] + 0.01, Ssum]);
    if (s >= 1) out += P(K.stepPath(pts, Fr), 'var(--acc)', { w: 2.2 });
    var show = lines.slice(-2); show.forEach(function (t, i) { out += T(220, 152 + i * 12 - (show.length - 1) * 12, t, { size: 9, fill: 'var(--ink-2)' }); });
    if (s >= 5) out += T(300, 30, 'Ŝ(14) = ' + Ssum.toFixed(3), { size: 10, fill: 'var(--acc)' });
    box.innerHTML = svg(420, 165, out, 'Kaplan–Meier estimator');
  };

  // K-means: Lloyd’s algorithm.  stage 0 random labels · 1 centroids · 2 assign · 3 centroids · 4 assign · 5 converged
  A.kmeans = function (box, s) {
    var X = Pu.blobs(60, [[-1.6, -0.8], [1.5, -0.9], [0, 1.4]], 0.5, 3), lab = Pu.kmeansInit(X, 3, 11), Cc = Pu.centroids(X, lab, 3);
    for (var t = 1; t <= Math.min(s, 5); t++) { if (t % 2 === 0) lab = Pu.assign(X, Cc); else Cc = Pu.centroids(X, lab, 3); }
    if (s >= 5) { for (var g = 0; g < 10; g++) { lab = Pu.assign(X, Cc); Cc = Pu.centroids(X, lab, 3); } }
    var Fr = frame(10, 10, 220, 150, [-3, 3], [-2.4, 2.8], { xt: [], yt: [] }), out = R(10, 10, 220, 150, 'none', { stroke: 'var(--rule-2)' });
    X.forEach(function (x, i) { out += C(Fr.X(x[0]), Fr.Y(x[1]), 3, CL[lab[i]], { op: 0.85 }); });
    if (s >= 1) Cc.forEach(function (c, k) { out += L(Fr.X(c[0]) - 6, Fr.Y(c[1]) - 6, Fr.X(c[0]) + 6, Fr.Y(c[1]) + 6, 'var(--ink)', { w: 3 }) + L(Fr.X(c[0]) - 6, Fr.Y(c[1]) + 6, Fr.X(c[0]) + 6, Fr.Y(c[1]) - 6, 'var(--ink)', { w: 3 }) + L(Fr.X(c[0]) - 5, Fr.Y(c[1]) - 5, Fr.X(c[0]) + 5, Fr.Y(c[1]) + 5, CL[k], { w: 1.6 }); });
    out += T(244, 36, ['random initial labels', 'update: centroids = means', 'assign: nearest centroid', 'update the centroids again', 'assign again', 'converged — no label changes'][Math.min(s, 5)], { size: 10, fill: 'var(--ink)' }) + T(244, 56, 'W = ' + Pu.wcss(X, lab, Pu.centroids(X, lab, 3)).toFixed(1), { size: 9.5, fill: 'var(--acc)' });
    box.innerHTML = svg(420, 170, out, 'K-means clustering');
  };

  // Agglomerative clustering: fusions so far.  stage = number of fusions shown (0..7 mapped)
  A.hclust = function (box, s) {
    var X = Pu.blobs(9, [[-1.2, -0.5], [1.2, -0.6], [0, 1.2]], 0.45, 8), M = Pu.hclustFit(X, 'complete'), k = [0, 1, 2, 3, 5, 6, 8][Math.min(s, 6)], n = X.length;
    var lab = Pu.cutTree(M.slice(0, k), n, Infinity), Fr = frame(10, 10, 160, 150, [-2.6, 2.6], [-2, 2.4], { xt: [], yt: [] }), out = R(10, 10, 160, 150, 'none', { stroke: 'var(--rule-2)' });
    X.forEach(function (x, i) { out += C(Fr.X(x[0]), Fr.Y(x[1]), 7, CL[lab[i] % 8], { op: 0.85 }) + T(Fr.X(x[0]), Fr.Y(x[1]) + 3, String(i + 1), { anchor: 'middle', size: 8, fill: 'var(--surface)' }); });
    var kids = {}, order = []; M.forEach(function (m) { kids[m.id] = m; }); (function dfs(id) { if (id < n) { order.push(id); return; } dfs(kids[id].a); dfs(kids[id].b); })(M[M.length - 1].id);
    var top = M[M.length - 1].h, D = frame(200, 14, 200, 130, [0, n - 1], [0, top * 1.05], { xt: [], yt: [] }), xp = {}, yp = {};
    order.forEach(function (id, j) { xp[id] = j; yp[id] = 0; out += T(D.X(j), 158, String(id + 1), { anchor: 'middle', size: 8.5 }); });
    M.forEach(function (m, j) { var c = j < k ? 'var(--acc)' : 'var(--rule-2)'; out += L(D.X(xp[m.a]), D.Y(yp[m.a]), D.X(xp[m.a]), D.Y(m.h), c, { w: 1.4 }) + L(D.X(xp[m.b]), D.Y(yp[m.b]), D.X(xp[m.b]), D.Y(m.h), c, { w: 1.4 }) + L(D.X(xp[m.a]), D.Y(m.h), D.X(xp[m.b]), D.Y(m.h), c, { w: 1.4 }); xp[m.id] = (xp[m.a] + xp[m.b]) / 2; yp[m.id] = m.h; });
    out += T(200, 10, k + ' of ' + M.length + ' fusions · complete linkage', { size: 9.5, fill: 'var(--ink)' });
    box.innerHTML = svg(420, 168, out, 'Hierarchical clustering');
  };

  // Benjamini–Hochberg.  stage 0 p-values · 1 sort · 2 line · 3 find L · 4 reject
  A.bh = function (box, s) {
    var r = rng(6), m = 20, q = 0.2, ps = []; for (var i = 0; i < m; i++) ps.push(i < 6 ? Math.pow(r(), 6) * 0.05 : r()); var ord = ps.slice().sort(function (a, b) { return a - b; }), Lh = -1; ord.forEach(function (p, j) { if (p <= q * (j + 1) / m) Lh = j; });
    var Fr = frame(36, 12, 340, 120, [0, m + 1], [0, s >= 1 ? 0.4 : 1], { xt: [1, 5, 10, 15, 20], xl: s >= 1 ? 'rank j' : 'test', yl: 'p-value' }), out = Fr.axes(), vals = s >= 1 ? ord : ps;
    if (s >= 2) out += L(Fr.X(0), Fr.Y(0), Fr.X(m + 1), Fr.Y(q * (m + 1) / m), 'var(--c2)', { w: 1.6 }) + T(Fr.X(m), Fr.Y(Math.min(0.4, q)) + 12, 'qj/m', { size: 9, fill: 'var(--c2)' });
    vals.forEach(function (p, j) { var y0 = Math.min(p, s >= 1 ? 0.4 : 1), rej = s >= 4 && j <= Lh, isL = s >= 3 && j === Lh; out += C(Fr.X(j + 1), Fr.Y(y0), isL ? 5 : 3.5, rej ? 'var(--acc)' : 'var(--ink-3)', { stroke: isL ? 'var(--ink)' : null, sw: 1.5 }); });
    out += T(36, 158, ['m = 20 p-values, in no particular order', 'sort them: p₍₁₎ ≤ p₍₂₎ ≤ … ≤ p₍₂₀₎', 'draw the line qj/m with q = 0.2', 'L = the LARGEST j with p₍ⱼ₎ below the line (j = ' + (Lh + 1) + ')', 'reject H₀₍₁₎ … H₀₍' + (Lh + 1) + '₎ — even those above the line before L'][Math.min(s, 4)], { size: 9.5, fill: 'var(--ink-2)' });
    box.innerHTML = svg(400, 165, out, 'Benjamini–Hochberg procedure');
  };

  // ------------------------------------------------------------------- plates

  // The flexibility–interpretability map of methods (Ch 2).
  F.flexmap = function (el) {
    var items = [['Subset selection, lasso', 0.6, 3.6], ['Least squares', 1.4, 3.1], ['Logistic · LDA', 1.6, 2.7], ['GAMs', 2.6, 2.2], ['Trees', 3.0, 2.6], ['KNN', 3.6, 1.0], ['Random forests · bagging', 4.0, 0.9], ['Boosting', 4.4, 0.6], ['SVMs', 4.1, 1.35], ['Deep learning', 4.75, 0.3]];
    var Fr = frame(60, 16, 470, 200, [0, 5], [0, 4], { xt: [], yt: [], xl: 'flexibility →', yl: 'interpretability ↑' }), out = Fr.axes();
    out += P('M' + Fr.X(0.3) + ',' + Fr.Y(3.8) + ' C' + Fr.X(2) + ',' + Fr.Y(3.4) + ' ' + Fr.X(3.6) + ',' + Fr.Y(1.4) + ' ' + Fr.X(4.9) + ',' + Fr.Y(0.15), 'var(--rule-2)', { w: 10, op: 0.4 });
    items.forEach(function (it, i) { out += C(Fr.X(it[1]), Fr.Y(it[2]), 4.5, CL[i % 7]) + T(Fr.X(it[1]) + 8, Fr.Y(it[2]) + 4, it[0], { size: 10.5, fill: 'var(--ink)' }); });
    out += T(64, 236, 'low: few parameters, strong assumptions, easy to explain', { size: 9.5 }) + T(530, 236, 'high: fits almost any f, hard to explain', { anchor: 'end', size: 9.5 });
    el.innerHTML = svg(560, 244, out, 'Flexibility versus interpretability');
  };

  // The statistical-learning workflow (Ch 1).
  F.workflow = function (el) {
    var st = ['frame', 'prepare', 'explore & reduce', 'fit', 'tune', 'assess', 'interpret & infer'], ex = ['task · response · goal · n vs p', 'dummies · scaling · interactions · bases', 'PCA · clustering · plots · KM curves', 'least squares · logistic · trees · SVM · nets', 'λ · K · depth · C · df — by CV', 'test error · ROC · C-index · residuals', 'SEs · tests · FDR · importance'], cols = ['var(--c4)', 'var(--c1)', 'var(--c6)', 'var(--acc)', 'var(--c2)', 'var(--c5)', 'var(--c3)'], out = '';
    st.forEach(function (s, i) { var x = 4 + (i % 4) * 138, y = i < 4 ? 8 : 90; out += R(x, y, 130, 66, cols[i], { op: 0.14, rx: 8, stroke: cols[i] }) + T(x + 10, y + 20, i + ' · ' + s, { fill: 'var(--ink)', size: 11 }); ex[i].split(' · ').forEach(function (w, k) { out += T(x + 10, y + 36 + k * 11, w, { size: 9 }); }); });
    out += T(556, 172, 'the stage on every spec card; the order the workflow builder uses', { anchor: 'end', size: 9 });
    el.innerHTML = svg(560, 178, out, 'The seven stages of an analysis');
  };

  // The design matrix X (Ch 1): n rows, p columns, response y.
  F.design = function (el) {
    var out = '', n = 7, p = 6, cw = 38, ch = 20, x0 = 60, y0 = 26;
    for (var i = 0; i < n; i++) for (var j = 0; j < p; j++) out += R(x0 + j * cw, y0 + i * ch, cw - 3, ch - 3, j === 2 ? 'var(--c1)' : (i === 3 ? 'var(--c2)' : 'var(--ink-4)'), { op: j === 2 || i === 3 ? 0.45 : 0.18, rx: 3 });
    for (var k = 0; k < n; k++) out += R(x0 + p * cw + 22, y0 + k * ch, cw - 3, ch - 3, 'var(--acc)', { op: 0.5, rx: 3 });
    out += T(x0 + p * cw / 2, 16, 'X — n × p design matrix', { anchor: 'middle', size: 11, fill: 'var(--ink)' }) + T(x0 + p * cw + 40, 16, 'y', { anchor: 'middle', size: 11, fill: 'var(--ink)' });
    out += T(x0 - 8, y0 + 3 * ch + 13, 'xᵢᵀ', { anchor: 'end', size: 10.5, fill: 'var(--c2)' }) + T(x0 + 2 * cw + 17, y0 + n * ch + 16, 'xⱼ', { anchor: 'middle', size: 10.5, fill: 'var(--c1)' });
    out += T(x0 + p * cw + 80, 50, 'row i: observation i', { size: 10 }) + T(x0 + p * cw + 80, 66, '(xᵢ₁, …, xᵢₚ) — one person, one day', { size: 9.5 }) + T(x0 + p * cw + 80, 92, 'column j: predictor j', { size: 10 }) + T(x0 + p * cw + 80, 108, '(x₁ⱼ, …, xₙⱼ) — one variable', { size: 9.5 }) + T(x0 + p * cw + 80, 134, 'y: the response, one per row', { size: 10 }) + T(x0 + p * cw + 80, 150, 'absent in unsupervised learning', { size: 9.5 });
    el.innerHTML = svg(560, 190, out, 'The design matrix');
  };

  // Residual plot patterns (Ch 3).
  F.resid = function (el) {
    var r = rng(4), panels = [['no pattern: good', function (x) { return 0.5 * randn(r); }], ['curve: non-linearity', function (x) { return 1.2 * (x - 0.5) * (x - 0.5) * 6 - 0.5 + 0.35 * randn(r); }], ['funnel: heteroscedasticity', function (x) { return (0.1 + 1.2 * x) * randn(r); }]], out = '';
    panels.forEach(function (pn, k) { var Fr = frame(14 + k * 182, 22, 164, 120, [0, 1], [-2.2, 2.2], { xt: [], yt: [] }); out += R(14 + k * 182, 22, 164, 120, 'none', { stroke: 'var(--rule-2)' }) + L(Fr.X(0), Fr.Y(0), Fr.X(1), Fr.Y(0), 'var(--rule-2)', { dash: '3 3' }) + T(14 + k * 182, 14, pn[0], { size: 10, fill: 'var(--ink)' }); for (var i = 0; i < 70; i++) { var x = r(); out += C(Fr.X(x), Fr.Y(Math.max(-2.1, Math.min(2.1, pn[1](x)))), 2.2, k === 0 ? 'var(--c2)' : 'var(--c5)', { op: 0.7 }); } out += T(14 + k * 182, 156, 'fitted values →', { size: 9 }); });
    el.innerHTML = svg(560, 162, out, 'Residual plot patterns');
  };

  // Outlier vs leverage (Ch 3).
  F.leverage = function (el) {
    var r = rng(9), base = []; for (var i = 0; i < 20; i++) { var x = 1 + 4 * r(); base.push([x, 1 + 0.7 * x + 0.4 * randn(r)]); }
    var cases = [['outlier (unusual y)', [3, 6.2]], ['high leverage (unusual x)', [8.5, 1 + 0.7 * 8.5]], ['both: influential', [8.5, 2]]], out = '';
    cases.forEach(function (cs, k) {
      var Fr = frame(14 + k * 182, 22, 164, 120, [0, 9.5], [0, 8], { xt: [], yt: [] }), xs = base.map(function (p) { return p[0]; }).concat([cs[1][0]]), ys = base.map(function (p) { return p[1]; }).concat([cs[1][1]]), f = Pu.slr(xs, ys), g = Pu.slr(xs.slice(0, -1), ys.slice(0, -1));
      out += R(14 + k * 182, 22, 164, 120, 'none', { stroke: 'var(--rule-2)' }) + T(14 + k * 182, 14, cs[0], { size: 10, fill: 'var(--ink)' });
      base.forEach(function (p) { out += C(Fr.X(p[0]), Fr.Y(p[1]), 2.2, 'var(--c1)', { op: 0.75 }); });
      out += L(Fr.X(0), Fr.Y(g.b0), Fr.X(9.5), Fr.Y(g.b0 + 9.5 * g.b1), 'var(--ink-3)', { dash: '4 3' }) + L(Fr.X(0), Fr.Y(f.b0), Fr.X(9.5), Fr.Y(f.b0 + 9.5 * f.b1), 'var(--acc)', { w: 1.8 }) + C(Fr.X(cs[1][0]), Fr.Y(cs[1][1]), 4.5, 'var(--c5)');
      out += T(14 + k * 182, 156, 'h = ' + f.lev[20].toFixed(2) + ' · t = ' + f.stud[20].toFixed(1) + ' · D = ' + f.cook[20].toFixed(2), { size: 9 });
    });
    el.innerHTML = svg(560, 162, out, 'Outliers and leverage');
  };

  // Interaction: parallel vs non-parallel lines (Ch 3).
  F.interact = function (el) {
    var out = '';
    [['no interaction: parallel lines', 0], ['interaction: slopes differ', 1]].forEach(function (cs, k) {
      var Fr = frame(40 + k * 270, 22, 220, 130, [0, 10], [0, 10], { xt: [], yt: [], xl: 'income', yl: k ? '' : 'balance' });
      out += Fr.axes() + T(40 + k * 270, 14, cs[0], { size: 10, fill: 'var(--ink)' });
      out += L(Fr.X(0), Fr.Y(2), Fr.X(10), Fr.Y(cs[1] ? 4 : 6), 'var(--c1)', { w: 2 }) + L(Fr.X(0), Fr.Y(4), Fr.X(10), Fr.Y(cs[1] ? 9.5 : 8), 'var(--c5)', { w: 2 });
      out += T(Fr.X(10), Fr.Y(cs[1] ? 4 : 6) + 12, 'non-student', { anchor: 'end', size: 9, fill: 'var(--c1)' }) + T(Fr.X(10), Fr.Y(cs[1] ? 9.5 : 8) - 5, 'student', { anchor: 'end', size: 9, fill: 'var(--c5)' });
    });
    el.innerHTML = svg(560, 180, out, 'Interaction between a quantitative and a qualitative predictor');
  };

  // Linear vs logistic probabilities (Ch 4).
  F.sigmoid = function (el) {
    var r = rng(12), xs = [], ys = []; for (var i = 0; i < 300; i++) { var x = Math.max(0, 835 + 480 * randn(r)); xs.push(x); ys.push(r() < Pu.sigmoid(-10.65 + 0.0055 * x) ? 1 : 0); }
    var X = xs.map(function (x) { return [1, x]; }), lin = Pu.lsFit(X, ys, 0, 2), lg = Pu.logisticFit(X, ys), gx = linspace(0, 2700, 100), out = '';
    [['least squares on 0/1', function (v) { return lin[0] + lin[1] * v; }, 'var(--c4)'], ['logistic regression', function (v) { return Pu.sigmoid(lg[0] + lg[1] * v); }, 'var(--acc)']].forEach(function (cs, k) {
      var Fr = frame(40 + k * 270, 20, 220, 130, [0, 2700], [-0.15, 1.1], { xl: 'balance', yt: [0, 0.5, 1], nx: 3 }); out += Fr.axes() + L(Fr.X(0), Fr.Y(0), Fr.X(2700), Fr.Y(0), 'var(--rule-2)', { dash: '2 3' }) + L(Fr.X(0), Fr.Y(1), Fr.X(2700), Fr.Y(1), 'var(--rule-2)', { dash: '2 3' }) + T(40 + k * 270, 12, cs[0], { size: 10, fill: 'var(--ink)' });
      xs.forEach(function (x, i) { out += L(Fr.X(x), Fr.Y(ys[i]) - 3, Fr.X(x), Fr.Y(ys[i]) + 3, ys[i] ? 'var(--c5)' : 'var(--c1)', { op: 0.4 }); });
      out += P(line(gx, gx.map(cs[1]), Fr), cs[2], { w: 2.2 });
    });
    el.innerHTML = svg(560, 178, out, 'Linear versus logistic probability');
  };

  // LDA with one predictor: two Gaussian densities and the boundary (Ch 4).
  F.lda1d = function (el) {
    var Fr = frame(40, 14, 480, 150, [-4, 4], [0, 0.45], { yt: [], xl: 'x' }), gx = linspace(-4, 4, 160), mu = [-1.25, 1.25], out = Fr.axes();
    [0, 1].forEach(function (k) { out += P(line(gx, gx.map(function (x) { return Pu.normPdf(x - mu[k]); }), Fr), k ? 'var(--c5)' : 'var(--c1)', { w: 2 }); });
    out += P(line(gx, gx.map(function (x) { return 0.3 * Pu.normPdf(x - mu[0]); }), Fr), 'var(--c1)', { w: 1, dash: '3 3' }) + P(line(gx, gx.map(function (x) { return 0.7 * Pu.normPdf(x - mu[1]); }), Fr), 'var(--c5)', { w: 1, dash: '3 3' });
    var xb = (mu[0] + mu[1]) / 2 + Math.log(0.3 / 0.7) / (mu[1] - mu[0]);
    out += L(Fr.X(0), 14, Fr.X(0), 164, 'var(--ink)', { w: 1.6 }) + T(Fr.X(0) + 4, 26, 'equal priors: x = (μ₁ + μ₂)/2', { size: 9 }) + L(Fr.X(xb), 14, Fr.X(xb), 164, 'var(--ink-3)', { w: 1.3, dash: '4 3' }) + T(Fr.X(xb) - 4, 40, 'π₂ = 0.7: boundary moves', { anchor: 'end', size: 9 });
    out += legend(44, 196, [['var(--c1)', 'f₁(x)'], ['var(--c5)', 'f₂(x)'], ['var(--ink-3)', 'πₖ fₖ(x)', 'dash']], 90);
    el.innerHTML = svg(560, 202, out, 'Linear discriminant analysis with one predictor');
  };

  // Validation set vs LOOCV vs k-fold (Ch 5).
  F.cvsplits = function (el) {
    var out = '', n = 24, cw = 13, rows = [['validation set', function (i) { return i % 2 === 0 ? 1 : 0; }, 1], ['LOOCV (1 of n fits)', function (i) { return i === 7 ? 1 : 0; }, 1], ['5-fold CV (1 of 5)', function (i) { return Math.floor(i / 5) === 1 ? 1 : 0; }, 1]];
    rows.forEach(function (rw, k) { var y = 14 + k * 34; out += T(10, y + 13, rw[0], { size: 10, fill: 'var(--ink)' }); for (var i = 0; i < n; i++) out += R(160 + i * cw, y, cw - 2, 18, rw[1](i) ? 'var(--acc)' : 'var(--c1)', { op: rw[1](i) ? 0.95 : 0.35, rx: 2 }); });
    out += legend(160, 124, [['var(--c1)', 'training'], ['var(--acc)', 'held out']], 100);
    el.innerHTML = svg(560, 130, out, 'Resampling schemes');
  };

  // Cp, BIC and adjusted R² against model size (Ch 6, Credit-like).
  F.criteria = function (el) {
    var rss = [], n = 400, s2 = 1; for (var d = 0; d <= 10; d++) rss.push(n * (0.08 + 2.2 * Math.exp(-1.2 * d)) + (d > 4 ? -0.8 * (d - 4) : 0));
    var tss = rss[0] * 1.02, cp = rss.map(function (r, d) { return (r + 2 * d * s2 * 40) / n; }), bic = rss.map(function (r, d) { return (r + Math.log(n) * d * s2 * 40) / n; }), adj = rss.map(function (r, d) { return 1 - (r / (n - d - 1)) / (tss / (n - 1)); }), out = '';
    [['Cp', cp, 'var(--acc)', false], ['BIC', bic, 'var(--c1)', false], ['adjusted R²', adj, 'var(--c2)', true]].forEach(function (cs, k) {
      var v = cs[1], lo = Math.min.apply(null, v), hi = Math.max.apply(null, v), Fr = frame(36 + k * 178, 18, 140, 110, [0, 10], [lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)], { yt: [], xl: 'd', nx: 5 }), xs = []; for (var i = 0; i <= 10; i++) xs.push(i);
      var best = 0; v.forEach(function (x, i) { if (cs[3] ? x > v[best] : x < v[best]) best = i; });
      out += Fr.axes() + T(36 + k * 178, 12, cs[0], { size: 10.5, fill: 'var(--ink)' }) + P(line(xs, v, Fr), cs[2], { w: 2 }) + C(Fr.X(best), Fr.Y(v[best]), 4.5, 'var(--ink)') + T(Fr.X(best) + 6, Fr.Y(v[best]) + (cs[3] ? 14 : -6), 'best d = ' + best, { size: 9 });
    });
    el.innerHTML = svg(560, 152, out, 'Model-selection criteria');
  };

  // Piecewise polynomials with increasing constraints (Ch 7).
  F.knots = function (el) {
    var r = rng(3), xs = [], ys = [], f = function (x) { return Math.sin(5 * x) * 0.8 + x; }; for (var i = 0; i < 60; i++) { var x = r(); xs.push(x); ys.push(f(x) + 0.25 * randn(r)); }
    var c = 0.5, cases = [['piecewise cubic', 0], ['continuous', 1], ['cubic spline (C², smooth)', 2]], out = '';
    cases.forEach(function (cs, k) {
      var Fr = frame(14 + k * 182, 22, 164, 120, [0, 1], [-0.8, 2.2], { xt: [], yt: [] }); out += R(14 + k * 182, 22, 164, 120, 'none', { stroke: 'var(--rule-2)' }) + T(14 + k * 182, 14, cs[0], { size: 10, fill: 'var(--ink)' }) + L(Fr.X(c), 22, Fr.X(c), 142, 'var(--ink-4)', { dash: '3 3' });
      xs.forEach(function (x, i) { out += C(Fr.X(x), Fr.Y(ys[i]), 1.8, 'var(--ink-3)', { op: 0.6 }); });
      var g = linspace(0, 1, 101), pred;
      if (cs[1] === 0) { pred = [0, 1].map(function (h) { var xi = [], yi = []; xs.forEach(function (x, i) { if ((x >= c) === !!h) { xi.push(x); yi.push(ys[i]); } }); return Pu.polyFitPredict(xi, yi, g, 3, h ? c : 0, h ? 1 : c); }); out += P(line(g.filter(function (x) { return x < c; }), pred[0].filter(function (_, i) { return g[i] < c; }), Fr), 'var(--acc)', { w: 2 }) + P(line(g.filter(function (x) { return x >= c; }), pred[1].filter(function (_, i) { return g[i] >= c; }), Fr), 'var(--acc)', { w: 2 }); }
      else { var kind = cs[1] === 1 ? 'cont' : 'cubic', des = function (v) { return v.map(function (x) { var z = Math.max(0, x - c); return kind === 'cont' ? [1, x, x * x, x * x * x, z, z * z, z * z * z] : [1, x, x * x, x * x * x, z * z * z]; }); }, b = Pu.lsFit(des(xs), ys, 0, kind === 'cont' ? 7 : 5); out += P(line(g, Pu.predict(des(g), b), Fr), 'var(--acc)', { w: 2 }); }
      out += T(14 + k * 182, 156, ['8 parameters, a jump at the knot', '7: values match at the knot', '5 = K + 4: f, f′, f″ match'][k], { size: 9 });
    });
    el.innerHTML = svg(560, 162, out, 'Constraints at a knot');
  };

  // Truncated-power and natural spline basis functions (Ch 7).
  F.basis = function (el) {
    var g = linspace(0, 1, 120), kn = [0.25, 0.5, 0.75], out = '', Fa = frame(30, 20, 230, 120, [0, 1], [-0.05, 1], { yt: [], nx: 4 }), Fb = frame(310, 20, 230, 120, [0, 1], [-0.6, 1.1], { yt: [], nx: 4 });
    out += Fa.axes() + Fb.axes() + T(30, 12, 'cubic spline basis: x, x², x³, (x − ξₖ)³₊', { size: 9.5, fill: 'var(--ink)' }) + T(310, 12, 'natural cubic spline basis (linear tails)', { size: 9.5, fill: 'var(--ink)' });
    [function (x) { return x; }, function (x) { return x * x; }, function (x) { return x * x * x; }].forEach(function (f, i) { out += P(line(g, g.map(f), Fa), 'var(--ink-4)', { w: 1.2 }); void i; });
    kn.forEach(function (q, i) { out += P(line(g, g.map(function (x) { var t = Math.max(0, x - q); return t * t * t * 8; }), Fa), CL[i], { w: 1.8 }) + L(Fa.X(q), 140, Fa.X(q), 134, CL[i], { w: 1.5 }); });
    var B = Pu.splineDesign(g, 'natural', 3, 0, 1); for (var j = 1; j < B[0].length; j++) { var col = B.map(function (r) { return r[j]; }), mx = Math.max.apply(null, col.map(Math.abs)); out += P(line(g, col.map(function (v) { return v / mx; }), Fb), CL[(j + 5) % 7], { w: 1.8 }); }
    el.innerHTML = svg(560, 160, out, 'Spline basis functions');
  };

  // A tree and the partition it defines (Ch 8).
  F.treepart = function (el) {
    var out = '', Fr = frame(20, 14, 200, 170, [0, 1], [0, 1], { xt: [], yt: [] });
    var regs = [[0, 0.45, 0, 1, 'R₁', 5.1], [0.45, 1, 0, 0.6, 'R₂', 6.0], [0.45, 1, 0.6, 1, 'R₃', 6.7]];
    regs.forEach(function (g, i) { out += R(Fr.X(g[0]), Fr.Y(g[3]), Fr.X(g[1]) - Fr.X(g[0]), Fr.Y(g[2]) - Fr.Y(g[3]), CL[[0, 2, 6][i]], { op: 0.18, stroke: 'var(--ink-3)' }) + T(Fr.X((g[0] + g[1]) / 2), Fr.Y((g[2] + g[3]) / 2) + 4, g[4], { anchor: 'middle', size: 12, fill: 'var(--ink)' }); });
    out += T(20, 198, 'Years → (split at 4.5)', { size: 9 }) + T(224, 22, '↑ Hits', { size: 9 });
    var nodes = [[380, 26, 'Years < 4.5'], [300, 90, 'R₁: 5.11'], [460, 90, 'Hits < 117.5'], [400, 154, 'R₂: 6.00'], [520, 154, 'R₃: 6.74']];
    [[0, 1], [0, 2], [2, 3], [2, 4]].forEach(function (e) { out += L(nodes[e[0]][0], nodes[e[0]][1] + 8, nodes[e[1]][0], nodes[e[1]][1] - 8, 'var(--rule-2)', { w: 1.4 }); });
    nodes.forEach(function (nd, i) { var leaf = i === 1 || i >= 3; out += R(nd[0] - 46, nd[1] - 11, 92, 20, leaf ? 'var(--acc-soft)' : 'var(--surface)', { rx: 5, stroke: leaf ? 'var(--acc)' : 'var(--rule-2)' }) + T(nd[0], nd[1] + 3, nd[2], { anchor: 'middle', size: 9.5, fill: 'var(--ink)' }); });
    out += T(300, 196, 'leaf values: mean log(salary) of players in the region', { size: 9 });
    el.innerHTML = svg(560, 204, out, 'A regression tree and its partition');
  };

  // Maximal margin hyperplane (Ch 9).
  F.margin = function (el) {
    var r = rng(21), X = [], y = []; for (var i = 0; i < 30; i++) { var c = i % 2; X.push([(c ? 1.3 : -1.3) + 0.55 * randn(r), (c ? 0.9 : -0.9) + 0.55 * randn(r)]); y.push(c ? 1 : -1); }
    var M = Pu.smo(X, y, 1e4, Pu.kern('linear'), 1, 20), w = [0, 0]; M.sv.forEach(function (i) { w[0] += M.alpha[i] * y[i] * X[i][0]; w[1] += M.alpha[i] * y[i] * X[i][1]; });
    var Fr = frame(20, 10, 300, 200, [-3.2, 3.2], [-2.6, 2.6], { xt: [], yt: [] }), out = R(20, 10, 300, 200, 'none', { stroke: 'var(--rule-2)' }), xx = [-3.2, 3.2];
    [-1, 0, 1].forEach(function (lv) { var ys = xx.map(function (x) { return (lv - M.b - w[0] * x) / w[1]; }); out += L(Fr.X(xx[0]), Fr.Y(ys[0]), Fr.X(xx[1]), Fr.Y(ys[1]), lv ? 'var(--ink-3)' : 'var(--ink)', { w: lv ? 1.2 : 2, dash: lv ? '5 4' : null }); });
    X.forEach(function (x, i) { var sv = M.alpha[i] > 1e-6; out += C(Fr.X(x[0]), Fr.Y(x[1]), 4, y[i] > 0 ? 'var(--c5)' : 'var(--c1)', { stroke: sv ? 'var(--ink)' : null, sw: 2 }); });
    out += T(340, 40, 'β₀ + βᵀx = 0: the hyperplane', { size: 10, fill: 'var(--ink)' }) + T(340, 58, 'dashed: β₀ + βᵀx = ±1', { size: 9.5 }) + T(340, 76, 'margin M = 1/‖β‖ = ' + (1 / Math.hypot(w[0], w[1])).toFixed(2), { size: 9.5 }) + T(340, 100, M.sv.length + ' ringed support vectors:', { size: 9.5 }) + T(340, 114, 'move any other point (outside', { size: 9.5 }) + T(340, 128, 'the margin) and nothing changes', { size: 9.5 });
    el.innerHTML = svg(560, 220, out, 'Maximal margin classifier');
  };

  // Enlarging the feature space (Ch 9).
  F.kernelmap = function (el) {
    var r = rng(5), xs = [], out = ''; for (var i = 0; i < 40; i++) xs.push(-2 + 4 * r());
    var cls = function (x) { return Math.abs(x) > 1 ? 1 : 0; }, Fa = frame(20, 30, 230, 100, [-2.2, 2.2], [-1, 1], { xt: [-2, -1, 0, 1, 2], yt: [] }), Fb = frame(320, 14, 220, 150, [-2.2, 2.2], [-0.2, 4.6], { xt: [-2, 0, 2], yt: [0, 2, 4], xl: 'x', yl: 'x²' });
    out += L(Fa.X(-2.2), Fa.Y(0), Fa.X(2.2), Fa.Y(0), 'var(--rule-2)') + T(20, 20, 'one predictor: no single cut separates', { size: 10, fill: 'var(--ink)' }) + Fb.axes() + T(320, 8, 'add x²: now a line separates', { size: 10, fill: 'var(--ink)' });
    xs.forEach(function (x) { var col = cls(x) ? 'var(--c5)' : 'var(--c1)'; out += C(Fa.X(x), Fa.Y(0), 4, col, { op: 0.85 }) + C(Fb.X(x), Fb.Y(x * x), 3.5, col, { op: 0.85 }); });
    out += L(Fb.X(-2.2), Fb.Y(1), Fb.X(2.2), Fb.Y(1), 'var(--acc)', { w: 2 }) + T(Fb.X(2.2), Fb.Y(1) - 5, 'x² = 1', { anchor: 'end', size: 9, fill: 'var(--acc)' });
    out += T(20, 160, 'a kernel does this implicitly, in many dimensions at once', { size: 9.5 });
    el.innerHTML = svg(560, 176, out, 'Feature expansion makes classes linearly separable');
  };

  // Network architecture (Ch 10).
  F.nnarch = function (el) {
    var out = '', layers = [[4, 40, 'input layer X'], [5, 200, 'hidden layer A = g(w₀ + WX)'], [1, 360, 'output f(X) = β₀ + βᵀA']];
    var pos = layers.map(function (Ly) { var o = []; for (var i = 0; i < Ly[0]; i++) o.push([Ly[1], 100 + (i - (Ly[0] - 1) / 2) * 34]); return o; });
    for (var l = 0; l < 2; l++) pos[l].forEach(function (a) { pos[l + 1].forEach(function (b) { out += L(a[0], a[1], b[0], b[1], 'var(--rule-2)', { w: 1 }); }); });
    pos.forEach(function (ps, l) { ps.forEach(function (p, i) { out += C(p[0], p[1], 13, l === 1 ? 'var(--acc-soft)' : (l === 2 ? 'var(--acc)' : 'var(--surface)'), { stroke: 'var(--ink-2)', sw: 1.3 }) + T(p[0], p[1] + 4, l === 0 ? 'X' + (i + 1) : (l === 1 ? 'A' + (i + 1) : 'f'), { anchor: 'middle', size: 9.5, fill: l === 2 ? 'var(--on-acc)' : 'var(--ink)' }); }); out += T(layers[l][1], 196, layers[l][2], { anchor: 'middle', size: 9.5 }); });
    out += T(430, 70, 'p = 4 inputs, K = 5 units', { size: 9.5, fill: 'var(--ink)' }) + T(430, 86, 'parameters: 5 × (4 + 1)', { size: 9.5 }) + T(430, 100, '+ (5 + 1) = 31', { size: 9.5 }) + T(430, 124, 'g: ReLU or sigmoid', { size: 9.5 });
    el.innerHTML = svg(560, 204, out, 'A single-layer neural network');
  };

  // Convolution filter and max pooling (Ch 10).
  F.conv = function (el) {
    var img = [], r = rng(3), out = '', cs = 16; for (var i = 0; i < 8; i++) { var row = []; for (var j = 0; j < 8; j++) row.push((j > 2 && j < 5) || (i === 5) ? 0.9 : 0.15 * r()); img.push(row); }
    var k = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], fm = [];
    for (var a = 0; a < 6; a++) { var rr = []; for (var b = 0; b < 6; b++) { var s = 0; for (var u = 0; u < 3; u++) for (var v = 0; v < 3; v++) s += k[u][v] * img[a + u][b + v]; rr.push(s); } fm.push(rr); }
    for (i = 0; i < 8; i++) for (j = 0; j < 8; j++) out += R(10 + j * cs, 26 + i * cs, cs - 1, cs - 1, 'var(--ink)', { op: 0.08 + 0.8 * img[i][j] });
    out += R(10 + 2 * cs - 1, 26 + 1 * cs - 1, 3 * cs + 1, 3 * cs + 1, 'none', { stroke: 'var(--acc)', sw: 2 }) + T(10, 18, '8×8 image', { size: 10, fill: 'var(--ink)' });
    for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) out += R(170 + j * 18, 60 + i * 18, 17, 17, k[i][j] > 0 ? 'var(--c5)' : (k[i][j] < 0 ? 'var(--c1)' : 'var(--sunk)'), { op: 0.7 }) + T(178 + j * 18, 72 + i * 18, String(k[i][j]), { anchor: 'middle', size: 9 });
    out += T(170, 52, '3×3 filter', { size: 10, fill: 'var(--ink)' }) + T(170, 130, 'vertical-edge detector', { size: 9 });
    var mx = 0; fm.forEach(function (rw) { rw.forEach(function (v) { mx = Math.max(mx, Math.abs(v)); }); });
    for (i = 0; i < 6; i++) for (j = 0; j < 6; j++) out += R(260 + j * cs, 42 + i * cs, cs - 1, cs - 1, fm[i][j] >= 0 ? 'var(--c5)' : 'var(--c1)', { op: 0.1 + 0.8 * Math.abs(fm[i][j]) / mx });
    out += R(260 + 1 * cs - 1, 42 - 1, cs + 1, cs + 1, 'none', { stroke: 'var(--acc)', sw: 2 }) + T(260, 34, '6×6 convolved map', { size: 10, fill: 'var(--ink)' });
    for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) { var m = -Infinity; for (u = 0; u < 2; u++) for (v = 0; v < 2; v++) m = Math.max(m, fm[2 * i + u][2 * j + v]); out += R(400 + j * 22, 58 + i * 22, 21, 21, m >= 0 ? 'var(--c5)' : 'var(--c1)', { op: 0.1 + 0.8 * Math.abs(m) / mx }); }
    out += T(400, 50, '3×3 after 2×2 max pool', { size: 10, fill: 'var(--ink)' }) + T(10, 172, 'one filter = 9 shared weights, applied at all 36 positions; pooling keeps the strongest response per block', { size: 9.5 });
    el.innerHTML = svg(560, 180, out, 'Convolution and pooling');
  };

  // An unrolled RNN (Ch 10).
  F.rnn = function (el) {
    var out = '', n = 5;
    for (var l = 0; l < n; l++) {
      var x = 50 + l * 100;
      out += R(x - 24, 120, 48, 24, 'var(--surface)', { rx: 5, stroke: 'var(--ink-3)' }) + T(x, 136, 'X' + (l + 1), { anchor: 'middle', size: 10, fill: 'var(--ink)' });
      out += R(x - 24, 64, 48, 28, 'var(--acc-soft)', { rx: 6, stroke: 'var(--acc)' }) + T(x, 82, 'A' + (l + 1), { anchor: 'middle', size: 10.5, fill: 'var(--ink)' }) + L(x, 120, x, 92, 'var(--ink-3)', { w: 1.3 }) + T(x + 6, 110, 'W', { size: 8.5 });
      if (l < n - 1) out += L(x + 24, 78, x + 76, 78, 'var(--acc)', { w: 1.6 }) + T(x + 50, 72, 'U', { anchor: 'middle', size: 8.5, fill: 'var(--acc)' });
      if (l === n - 1) out += R(x - 22, 14, 44, 24, 'var(--acc)', { rx: 5 }) + T(x, 30, 'O', { anchor: 'middle', size: 10.5, fill: 'var(--on-acc)' }) + L(x, 64, x, 38, 'var(--ink-3)', { w: 1.3 }) + T(x + 6, 52, 'B', { size: 8.5 });
    }
    out += T(20, 166, 'the same W, U, B at every step: A_ℓ = g(w₀ + W X_ℓ + U A_ℓ₋₁); only the last output O is used to classify a document', { size: 9.5 });
    el.innerHTML = svg(560, 174, out, 'A recurrent neural network unrolled over a sequence');
  };

  // Survival and censoring times on a calendar (Ch 11).
  F.censoring = function (el) {
    var pts = [[0, 30, 1], [5, 38, 0], [8, 22, 1], [12, 48, 0], [16, 44, 1], [20, 48, 0], [25, 41, 0]], Fr = frame(60, 16, 460, 150, [0, 50], [0, 7.5], { xt: [0, 10, 20, 30, 40, 50], yt: [], xl: 'calendar time (months)' }), out = Fr.axes();
    out += L(Fr.X(48), 16, Fr.X(48), 166, 'var(--ink-3)', { dash: '4 3' }) + T(Fr.X(48) - 4, 26, 'study ends', { anchor: 'end', size: 9 });
    pts.forEach(function (p, i) { var y = Fr.Y(7 - i); out += T(54, y + 4, 'patient ' + (i + 1), { anchor: 'end', size: 9 }) + L(Fr.X(p[0]), y, Fr.X(p[1]), y, p[2] ? 'var(--c5)' : 'var(--c1)', { w: 3 }) + C(Fr.X(p[0]), y, 3, 'var(--ink-3)'); out += p[2] ? C(Fr.X(p[1]), y, 5, 'var(--c5)') : L(Fr.X(p[1]) - 4, y - 5, Fr.X(p[1]) + 4, y + 5, 'var(--c1)', { w: 2 }) + L(Fr.X(p[1]) - 4, y + 5, Fr.X(p[1]) + 4, y - 5, 'var(--c1)', { w: 2 }); });
    out += legend(64, 196, [['var(--c5)', 'death observed (δ = 1)', 'dot'], ['var(--c1)', 'censored: alive at last contact (δ = 0)']], 190);
    el.innerHTML = svg(560, 202, out, 'Survival and censoring times');
  };

  // Hazard shapes and proportional hazards (Ch 11).
  F.hazards = function (el) {
    var g = linspace(0.05, 10, 120), out = '', Fa = frame(40, 18, 220, 130, [0, 10], [0, 1], { yt: [], xl: 't', yl: 'h(t)' }), Fb = frame(320, 18, 220, 130, [0, 10], [0, 1.02], { yt: [0, 0.5, 1], xl: 't', yl: 'S(t)' });
    var h0 = function (t) { return 0.08 + 0.25 * Math.exp(-t) + 0.006 * t * t; }, HR = 2.2;
    out += Fa.axes() + Fb.axes() + T(40, 10, 'hazards: proportional (×' + HR + ' at every t)', { size: 10, fill: 'var(--ink)' }) + T(320, 10, 'implied survival curves', { size: 10, fill: 'var(--ink)' });
    out += P(line(g, g.map(h0), Fa), 'var(--c1)', { w: 2 }) + P(line(g, g.map(function (t) { return Math.min(1, HR * h0(t)); }), Fa), 'var(--c5)', { w: 2 });
    var cum = function (t, m) { var s = 0, dt = t / 100; for (var i = 0; i < 100; i++) s += m * h0((i + 0.5) * dt) * dt; return Math.exp(-s); };
    out += P(line(g, g.map(function (t) { return cum(t, 1); }), Fb), 'var(--c1)', { w: 2 }) + P(line(g, g.map(function (t) { return cum(t, HR); }), Fb), 'var(--c5)', { w: 2 });
    out += legend(44, 176, [['var(--c1)', 'baseline h₀(t)'], ['var(--c5)', 'h₀(t)·e^β']], 120);
    el.innerHTML = svg(560, 182, out, 'Proportional hazards');
  };

  // Scree plot and cumulative PVE (Ch 12).
  F.scree = function (el) {
    var pve = [0.62, 0.247, 0.089, 0.043], cum = [], s = 0, out = ''; pve.forEach(function (v) { s += v; cum.push(s); });
    [['proportion of variance explained', pve], ['cumulative PVE', cum]].forEach(function (cs, k) { var Fr = frame(40 + k * 270, 20, 210, 120, [0.8, 4.2], [0, 1], { xt: [1, 2, 3, 4], yt: [0, 0.5, 1], xl: 'principal component' }); out += Fr.axes() + T(40 + k * 270, 12, cs[0], { size: 10, fill: 'var(--ink)' }) + P(line([1, 2, 3, 4], cs[1], Fr), 'var(--acc)', { w: 2 }); cs[1].forEach(function (v, i) { out += C(Fr.X(i + 1), Fr.Y(v), 4, 'var(--acc)') + T(Fr.X(i + 1) + 6, Fr.Y(v) - 6, (100 * v).toFixed(1) + '%', { size: 8.5 }); }); });
    el.innerHTML = svg(560, 168, out, 'Scree plot');
  };

  // Linkage comparison sketch (Ch 12).
  F.linkages = function (el) {
    var A0 = [[0.15, 0.4], [0.25, 0.65], [0.3, 0.3]], B0 = [[0.7, 0.45], [0.8, 0.7], [0.85, 0.35]], kinds = [['complete: max', 0], ['single: min', 1], ['average: mean of all 9', 2], ['centroid', 3]], out = '';
    kinds.forEach(function (kd, k) {
      var Fr = frame(10 + k * 138, 22, 128, 100, [0, 1], [0, 1], { xt: [], yt: [] }); out += R(10 + k * 138, 22, 128, 100, 'none', { stroke: 'var(--rule-2)' }) + T(10 + k * 138, 14, kd[0], { size: 9.5, fill: 'var(--ink)' });
      var pairs = []; A0.forEach(function (a) { B0.forEach(function (b) { pairs.push([a, b, Math.hypot(a[0] - b[0], a[1] - b[1])]); }); }); pairs.sort(function (x, y) { return x[2] - y[2]; });
      if (kd[1] === 0) out += L(Fr.X(pairs[8][0][0]), Fr.Y(pairs[8][0][1]), Fr.X(pairs[8][1][0]), Fr.Y(pairs[8][1][1]), 'var(--acc)', { w: 2 });
      if (kd[1] === 1) out += L(Fr.X(pairs[0][0][0]), Fr.Y(pairs[0][0][1]), Fr.X(pairs[0][1][0]), Fr.Y(pairs[0][1][1]), 'var(--acc)', { w: 2 });
      if (kd[1] === 2) pairs.forEach(function (pr) { out += L(Fr.X(pr[0][0]), Fr.Y(pr[0][1]), Fr.X(pr[1][0]), Fr.Y(pr[1][1]), 'var(--acc)', { w: 0.8, op: 0.6 }); });
      if (kd[1] === 3) { var ca = [Pu.mean(A0.map(function (p) { return p[0]; })), Pu.mean(A0.map(function (p) { return p[1]; }))], cb = [Pu.mean(B0.map(function (p) { return p[0]; })), Pu.mean(B0.map(function (p) { return p[1]; }))]; out += L(Fr.X(ca[0]), Fr.Y(ca[1]), Fr.X(cb[0]), Fr.Y(cb[1]), 'var(--acc)', { w: 2 }) + C(Fr.X(ca[0]), Fr.Y(ca[1]), 3, 'var(--ink)') + C(Fr.X(cb[0]), Fr.Y(cb[1]), 3, 'var(--ink)'); }
      A0.forEach(function (p) { out += C(Fr.X(p[0]), Fr.Y(p[1]), 4.5, 'var(--c1)'); }); B0.forEach(function (p) { out += C(Fr.X(p[0]), Fr.Y(p[1]), 4.5, 'var(--c5)'); });
    });
    el.innerHTML = svg(560, 130, out, 'Linkage definitions');
  };

  // The map of chapters (Ch 1).
  F.chapters = function (el) {
    var ch = [['2', 'Statistical learning', 'f, error, bias–variance', 'var(--c4)'], ['3', 'Linear regression', 'least squares, diagnostics', 'var(--c1)'], ['4', 'Classification', 'logistic, LDA, GLMs', 'var(--c1)'], ['5', 'Resampling', 'CV, bootstrap', 'var(--c4)'], ['6', 'Selection & shrinkage', 'subsets, ridge, lasso', 'var(--c2)'], ['7', 'Beyond linearity', 'splines, GAMs', 'var(--acc)'], ['8', 'Trees', 'bagging, forests, boosting', 'var(--acc)'], ['9', 'SVMs', 'margins, kernels', 'var(--acc)'], ['10', 'Deep learning', 'CNN, RNN, SGD', 'var(--acc)'], ['11', 'Survival', 'censoring, Cox', 'var(--c5)'], ['12', 'Unsupervised', 'PCA, clustering', 'var(--c5)'], ['13', 'Multiple testing', 'FWER, FDR', 'var(--c5)']], out = '';
    ch.forEach(function (c, i) { var x = 6 + (i % 4) * 138, y = 8 + Math.floor(i / 4) * 64; out += R(x, y, 130, 56, c[3], { op: 0.13, rx: 8, stroke: c[3] }) + T(x + 10, y + 19, c[0] + ' · ' + c[1], { size: 10.5, fill: 'var(--ink)' }) + T(x + 10, y + 36, c[2], { size: 9 }); });
    el.innerHTML = svg(560, 200, out, 'The chapters as a map');
  };

  window.MLFigs = { algo: A, fig: F };
  Array.prototype.forEach.call(document.querySelectorAll('.fig[data-fig]'), function (el) { var f = F[el.getAttribute('data-fig')]; if (f) try { f(el); } catch (e) { el.textContent = 'Figure failed: ' + e.message; if (window.console) console.error(e); } });
  document.dispatchEvent(new CustomEvent('ml:figs-ready'));
})();
