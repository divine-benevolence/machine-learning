/* walk-ml.js: statistical learning, linear algebra and measuring. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, mse, T, dot, mul, range, clip, n, sg, list, norm, softmax, inv, svd, erf } = WALK.h, add = WALK.add;
const N0 = x => n(x, 0), N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), sig = v => 1 / (1 + Math.exp(-v));

add('ols', {
  t: 'Least squares and ridge: solve for the best line at once',
  task: 'Five homes, their size and their price. The best line is the one with the smallest sum of squared errors, and it can be computed with one matrix equation. Ridge adds a penalty that keeps the slope small.',
  ctl: [{ k: 'λ', label: 'Ridge penalty λ', v: 0, o: [[0, '0 (least squares)'], [1, '1'], [10, '10']] }],
  given: () => ({ x: [[1.0, 2.0, 3.0, 4.0, 5.0], 'Size (in 50 m²).', { d: 1 }], y: [[1.2, 1.9, 3.2, 3.8, 5.1], 'Price (in 100,000).', { d: 1 }] }),
  run({ x, y }, c, s) {
    const X = x.map(v => [1, v]), G = mul(T(X), X), Gr = map(G, (v, i, j) => v + (i === j && i ? c.λ : 0)), r = T(X).map(k => dot(k, y)), Gi = inv(Gr), b = Gi.map(k => dot(k, r)), f = X.map(k => dot(k, b)), e = y.map((v, i) => v - f[i]), rss = sum(e.map(v => v * v)), tss = sum(y.map(v => (v - mean(y)) ** 2));
    s('Add a column of ones', 'X = [1 | x]', ['x'], { X: [X, 'one row for each home; the ones carry the intercept', { d: 1, c: ['1', 'x'] }] }, '');
    s('Collect', 'G = X^T X,   r = X^T y', ['X', 'y'], { G: [G, 'how the columns of X go together', { d: 1 }], r: [r, 'how they go together with y', { d: 1 }] }, '');
    s('Add the penalty', "G' = G + λ · [0, 0;  0, 1]", ['G'], { "G'": [Gr, 'only the slope is penalised, not the intercept', { d: 1 }] }, `λ = ${c.λ}`);
    s('Solve', "b = G'^{−1} r", ["G'", 'r'], { "G'^{−1}": [Gi, 'inverse', { d: 4 }], b: [b, 'intercept and slope', { d: 4, c: ['intercept', 'slope'] }] }, `price = ${N3(b[0])} + ${N3(b[1])} · size`);
    s('Predict', 'ŷ = X b,   e = y − ŷ', ['X', 'b', 'y'], { 'ŷ': [f, 'points on the line'], e: [e, 'residuals'] }, '', { 'ŷ': (i, j) => `${N3(b[0])} + ${N3(b[1])} · ${N1(x[j])} = ${N3(f[j])}` });
    s('How good is it?', 'RSS = Σ e^2,   R^2 = 1 − @{RSS}{Σ (y − ȳ)^2}', ['e', 'y'], { RSS: [rss, 'residual sum of squares', { d: 4 }], 'R^2': [1 - rss / tss, 'share of the variation that the line explains'] }, 'No other line has a smaller RSS than the one with λ = 0. A larger λ fits these points less well, and new points sometimes better.');
  }
});

add('lasso', {
  t: 'The lasso: coefficients that become exactly zero',
  task: 'The lasso penalises the sum of absolute coefficients. Going through them one at a time, each is first fitted to what the others leave over, and then pulled towards zero. Small ones land on zero and stay there.',
  ctl: [{ k: 'λ', label: 'Penalty λ', v: 0.5, o: [[0, '0'], [0.2, '0.2'], [0.5, '0.5'], [1, '1.0']] }],
  given: () => ({ X: [[[1, 0.5, -1], [-1, 1, 0.2], [0.5, -1.5, 1], [-1.2, -0.3, -0.8], [0.7, 0.3, 0.6]], 'Five samples × three features.', { d: 1, c: ['x1', 'x2', 'x3'] }], y: [[2.1, -1.8, 0.9, -2.5, 1.6], 'Target.', { d: 1 }] }),
  run({ X, y }, c, s) {
    const N = 5, z = T(X).map(k => dot(k, k) / N), st = v => Math.sign(v) * Math.max(Math.abs(v) - c.λ, 0), cc = { c: ['x1', 'x2', 'x3'] }; let b = [0, 0, 0]; const rj = (b, j) => X.map((r, i) => y[i] - dot(r, b) + r[j] * b[j]), ρ = (b, j) => dot(T(X)[j], rj(b, j)) / N;
    s('Start with nothing', 'b = 0,   z_j = @{1}{N} Σ x_j^2', ['X'], { b: [b, 'coefficients', cc], z: [z, 'size of each feature', cc] }, '');
    for (let j = 0; j < 3; j++) { const p = ρ(b, j), r = rj(b, j), b0 = b; b = b.map((v, k) => k === j ? st(p) / z[j] : v); s(`Feature ${j + 1}: fit the rest, then shrink`, 'r = y − X b (without feature j),   ρ = @{1}{N} x_j · r,   b_j = @{sign(ρ) · max(|ρ| − λ, 0)}{z_j}', ['X', 'y', 'b', 'z'], { r: [r, 'what the other features do not explain'], ρ: [p, 'how well feature j explains it'], b: [b] }, `ρ = ${N3(p)};  |ρ| − λ = ${N3(Math.abs(p) - c.λ)} → b_{${j + 1}} = ${N3(b[j])}`); void b0; }
    for (let k = 0; k < 200; k++) for (let j = 0; j < 3; j++) { const p = ρ(b, j); b = b.map((v, q) => q === j ? st(p) / z[j] : v); }
    s('Go round until nothing changes', 'the same three steps, again and again', ['b'], { b: [b] }, `λ = ${c.λ}: ${b.filter(v => v === 0).length} of 3 coefficients are exactly zero`);
    const o = inv(mul(T(X), X)), ls = o.map(r => dot(r, T(X).map(k => dot(k, y)))); s('Compare with least squares', 'b_{LS} = (X^T X)^{−1} X^T y', ['X', 'y'], { 'b_{LS}': [ls, 'without a penalty', cc] }, 'Ridge would shrink all of them and set none to zero.');
  }
});

add('logistic', {
  t: 'Logistic regression: one step of learning a probability',
  task: 'Four patients, two measurements, and whether they fell ill. The model turns a weighted sum into a probability. The gradient is simply the error times the input.',
  ctl: [{ k: 'k', label: 'Steps', v: 100, o: [[1, '1'], [10, '10'], [100, '100']] }],
  given: () => ({ X: [[[1, 0.5, 1.2], [1, 2.0, 0.3], [1, 2.5, 1.9], [1, 0.2, 0.4]], 'A one for the intercept, and two measurements.', { d: 1 }], y: [[0, 1, 1, 0], 'Ill or not.', { ty: 'int32', fix: 1 }], w: [[0, 0, 0], 'Weights at the start.', { d: 3 }] }),
  run({ X, y, w }, c, s) {
    const f = w => X.map(r => sig(dot(r, w))), L = w => -mean(f(w).map((p, i) => y[i] ? Math.log(p) : Math.log(1 - p))), g = w => T(X).map(k => dot(k, f(w).map((p, i) => p - y[i])) / 4), p = f(w), G = g(w); let v = w; for (let i = 0; i < c.k; i++) { const q = g(v); v = v.map((a, j) => a - q[j]); }
    s('Weighted sum', 'z = X w', ['X', 'w'], { z: [X.map(r => dot(r, w)), 'log-odds'] }, '');
    s('Turn it into a probability', 'p = @{1}{1 + e^{−z}}', ['z'], { p: [p, 'predicted probability of falling ill'] }, 'With all weights at zero, everyone gets ½.');
    s('Loss', 'L = −mean(y ln p + (1 − y) ln(1 − p))', ['p', 'y'], { L: [L(w), 'cross-entropy', { d: 4 }] }, `L = ${N4(L(w))}`);
    s('Gradient', 'g = @{1}{N} X^T (p − y)', ['X', 'p', 'y'], { g: [G, 'error times input, averaged'] }, '', (i, j) => `¼ (${X.map((r, k) => `(${N1(r[j])})(${N3(p[k] - y[k])})`).join(' + ')}) = ${N3(G[j])}`);
    s('Step, and repeat', 'w ← w − η · g', ['w', 'g'], { w: [v], p: [f(v)], L: [L(v)] }, `η = 1, ${c.k} step${c.k > 1 ? 's' : ''}: loss ${N4(L(v))}`);
    s('Read a weight', 'e^{w}', ['w'], { odds: [v.map(Math.exp), 'factor by which the odds change when a measurement grows by 1'] }, 'These four points can be separated perfectly, so the weights would grow for ever. A penalty stops that.');
  }
});

add('knn', {
  t: 'K-nearest neighbours: ask those who are most alike',
  task: 'There is no training. For a new point, the distances to all known points are computed, and the nearest ones vote.',
  ctl: [{ k: 'K', label: 'Neighbours K', v: 3, o: [[1, '1'], [3, '3'], [5, '5']] }],
  given: () => ({ X: [[[1.0, 1.2], [1.5, 0.8], [3.0, 3.2], [3.4, 2.6], [2.2, 1.6], [2.8, 1.9]], 'Six known points.', { d: 1, r: range(6).map(i => 'pt ' + (i + 1)) }], y: [['blue', 'blue', 'red', 'red', 'red', 'blue'], 'Their colours.', { ty: 'label' }], q: [[2.3, 1.7], 'New point.', { d: 1 }] }),
  run({ X, y, q }, c, s) {
    const d = X.map(r => norm(r.map((v, i) => v - q[i]))), o = range(6).sort((a, b) => d[a] - d[b]), k = o.slice(0, c.K), v = ['blue', 'red'].map(l => k.filter(i => y[i] === l).length), pc = { c: range(6).map(i => 'pt ' + (i + 1)) };
    s('Differences', 'D = X − q', ['X', 'q'], { D: [map(X, (a, i, j) => a - q[j]), 'how far away in each direction', { d: 1 }] }, '');
    s('Distances', 'd = √(Σ D^2)', ['D'], { d: [d, 'straight-line distance', pc] }, 'The features should have similar scales, otherwise the largest one decides alone.', (i, j) => `√(${X[j].map((a, z) => `(${N1(a - q[z])})^2`).join(' + ')}) = ${N3(d[j])}`);
    s('Take the nearest', 'N = K smallest d', ['d'], { N: [k.map(i => i + 1), 'the neighbours', 'int32'] }, `K = ${c.K}`);
    s('Let them vote', 'p = @{votes}{K}', ['N', 'y'], { votes: [v, 'number of neighbours of each colour', { ty: 'count', c: ['blue', 'red'] }], p: [v.map(a => a / c.K), 'estimated probability', { d: 2, c: ['blue', 'red'] }] }, '');
    s('Answer', 'colour = argmax p', ['p'], { colour: [v[0] > v[1] ? 'blue' : 'red', 'prediction', { ty: 'label' }] }, 'Try K = 1, 3 and 5: a small K follows every single point, a large K smooths.');
  }
});

add('tree', {
  t: 'A decision tree: find the best question',
  task: 'A tree splits the data with a question like “is x below 2.5?”. Every possible threshold is tried, and the one that leaves the purest groups wins. Then each group is split again in the same way.',
  given: () => ({ x: [[1.0, 1.5, 2.0, 3.0, 3.5, 4.0], 'One feature, sorted.', { d: 1 }], y: [[0, 0, 1, 0, 1, 1], 'Class.', { ty: 'int32', fix: 1 }] }),
  run({ x, y }, c, s) {
    const N = 6, th = range(5).map(i => (x[i] + x[i + 1]) / 2), gi = a => { const p = mean(a); return 2 * p * (1 - p); }, L = th.map((_, i) => y.slice(0, i + 1)), Rr = th.map((_, i) => y.slice(i + 1)), gl = L.map(gi), gr = Rr.map(gi), W = th.map((_, i) => (L[i].length * gl[i] + Rr[i].length * gr[i]) / N), g0 = gi(y), b = W.indexOf(Math.min(...W)), cc = { c: th.map(v => '< ' + N2(v)) };
    s('How mixed is everything now?', 'G_0 = 2 p (1 − p)', ['y'], { 'G_0': [g0, 'Gini impurity: 0 is pure, ½ is an even mix'] }, `p = ${N3(mean(y))}`);
    s('List the possible questions', 'θ_i = @{x_i + x_{i+1}}{2}', ['x'], { θ: [th, 'thresholds halfway between neighbours', { d: 2 }] }, '');
    s('Split at each of them', 'p_L, p_R = share of class 1 on each side', ['θ', 'y'], { 'p_L': [L.map(mean), 'left side', cc], 'p_R': [Rr.map(mean), 'right side', cc] }, '', { 'p_L': (i, j) => `${L[j].join(', ')} → ${N3(mean(L[j]))}`, 'p_R': (i, j) => `${Rr[j].join(', ')} → ${N3(mean(Rr[j]))}` });
    s('Impurity after the split', 'G = @{n_L G_L + n_R G_R}{n}', ['p_L', 'p_R'], { G: [W, 'weighted by the size of the groups; the framed one is lowest', { ...cc, hl: (i, j) => j === b }] }, '', (i, j) => `(${L[j].length} · ${N3(gl[j])} + ${Rr[j].length} · ${N3(gr[j])}) / 6 = ${N3(W[j])}`);
    s('Ask the best question', 'gain = G_0 − min G', ['G_0', 'G'], { gain: [g0 - W[b], 'impurity removed'], 'θ*': [th[b], 'chosen threshold', { d: 2 }] }, `“Is x below ${N2(th[b])}?” A random forest asks such questions on random samples and features, and averages many trees.`);
  }
});

add('boosting', {
  t: 'Gradient boosting: each small tree repairs what is still wrong',
  task: 'The first guess is the mean. Then a tiny tree with one question is fitted to the errors, and a part of it is added. The next tree looks at the errors that are left.',
  ctl: [{ k: 'η', label: 'Learning rate', v: 0.5, o: [[0.1, '0.1'], [0.5, '0.5'], [1, '1.0']] }],
  given: () => ({ x: [[1, 2, 3, 4, 5, 6], 'Feature.', { d: 0 }], y: [[1.0, 1.4, 1.1, 3.2, 3.6, 5.0], 'Target.', { d: 1 }] }),
  run({ x, y }, c, s) {
    const stump = r => { let b = null; for (let i = 1; i < 6; i++) { const a = mean(r.slice(0, i)), d = mean(r.slice(i)), e = sum(r.map((v, j) => (v - (j < i ? a : d)) ** 2)); if (!b || e < b.e) b = { e, i, a, d }; } return { ...b, f: r.map((_, j) => j < b.i ? b.a : b.d) }; }; let F = y.map(() => mean(y)); const ls = [mse(F, y)];
    s('Start with the mean', 'F = mean(y)', ['y'], { F: [F, 'prediction'] }, `mean squared error ${N4(ls[0])}`);
    for (let k = 1; k <= 3; k++) { const r = y.map((v, i) => v - F[i]), h = stump(r), F0 = F; F = F.map((v, i) => v + c.η * h.f[i]); ls.push(mse(F, y)); s(`Tree ${k}: fit the errors`, 'r = y − F,   h = best single question for r,   F ← F + η · h', ['y', 'F', 'x'], { r: [r, 'errors so far; for squared loss they are the negative gradient'], h: [h.f, 'what the small tree says'], F: [F] }, `question: x < ${h.i + 0.5}?  left ${N3(h.a)}, right ${N3(h.d)}.  Error now ${N4(ls[k])}`, { F: (i, j) => `${N3(F0[j])} + ${c.η} · (${N3(h.f[j])}) = ${N3(F[j])}` }); }
    s('Progress', 'MSE after each tree', ['F', 'y'], { MSE: [ls, 'training error', { d: 4, c: ['mean', 'tree 1', 'tree 2', 'tree 3'] }] }, 'It keeps falling on the training data. When to stop is decided on data held back.');
  }
});

add('svm', {
  t: 'Support vector machine: only the points near the border count',
  task: 'The machine looks for the line with the widest empty strip on both sides. Points outside the strip have no influence at all. Points inside it, or on the wrong side, push the line.',
  ctl: [{ k: 'C', label: 'Cost of a violation C', v: 1, o: [[0.05, '0.05'], [1, '1'], [100, '100']] }],
  given: () => ({ X: [[[1.0, 1.0], [2.0, 0.5], [1.5, 2.0], [3.0, 3.0], [4.0, 2.5], [2.4, 2.4]], 'Six points.', { d: 1 }], y: [[-1, -1, -1, 1, 1, 1], 'Class.', { ty: 'int32', fix: 1 }] }),
  run({ X, y }, c, s) {
    let w = [0, 0], b = 0, best = null; const J = (w, b) => dot(w, w) / 2 + c.C * sum(X.map((r, i) => Math.max(0, 1 - y[i] * (dot(r, w) + b)))); for (let t = 1; t <= 40000; t++) { const m = X.map((r, i) => y[i] * (dot(r, w) + b)), v = m.map(q => q < 1 ? 1 : 0), lr = 0.5 / (1 + c.C) / Math.sqrt(t); w = w.map((q, k) => q - lr * (q - c.C * sum(X.map((r, i) => v[i] * y[i] * r[k])))); b += lr * c.C * sum(y.map((q, i) => v[i] * q)); if (t % 50 === 0) { const j = J(w, b); if (!best || j < best.j) best = { j, w: w.slice(), b }; } } w = best.w; b = best.b;
    const m = X.map((r, i) => y[i] * (dot(r, w) + b)), h = m.map(v => Math.max(0, 1 - v));
    s('What is minimised', 'J = ½ ‖w‖^2 + C · Σ max(0, 1 − y · (X w + b))', ['X', 'y'], { w: [w, 'direction of the best line, found by many small steps'], b: [b, 'its offset'] }, `C = ${c.C}`);
    s('Margin of each point', 'm = y · (X w + b)', ['y', 'X', 'w', 'b'], { m: [m, 'above 1: outside the strip; 1: on its edge; below 1: inside'] }, '', (i, j) => `${N0(y[j])} · (${N3(dot(X[j], w))} ${sg(b, 3)}) = ${N3(m[j])}`);
    s('Hinge loss', 'h = max(0, 1 − m)', ['m'], { h: [h, 'zero for all points that are safely on their side'] }, '');
    s('Support vectors', 'S = [m ≤ 1]', ['m'], { S: [m.map(v => v <= 1.01 ? 1 : 0), '1 for the points that hold the line in place', 'bool'] }, 'Every other point could be moved or removed, and the line would stay.');
    s('Width of the strip', 'width = @{2}{‖w‖}', ['w'], { width: [2 / norm(w), 'distance between the two edges'] }, 'A small C allows violations and gives a wide strip. A large C insists on every point.');
  }
});

add('kmeans', {
  t: 'K-means: move the centres until nothing changes',
  task: 'Each point joins the nearest centre, then each centre moves to the middle of its points. The two steps alternate, and the total distance can only fall.',
  given: () => ({ X: [[[1.0, 1.1], [1.4, 0.7], [0.8, 1.6], [4.0, 3.8], [4.5, 4.2], [3.6, 4.4], [2.4, 2.2]], 'Seven points.', { d: 1, r: range(7).map(i => 'pt ' + (i + 1)) }], M: [[[1.0, 1.1], [1.4, 0.7]], 'Two centres, started on two of the points.', { d: 2, r: ['centre 1', 'centre 2'] }] }),
  run({ X, M }, c, s) {
    const pc = { c: range(7).map(i => 'pt ' + (i + 1)) }, D = M => T(X.map(p => M.map(m => sum(p.map((v, i) => (v - m[i]) ** 2))))), as = d => T(d).map(r => r[1] < r[0] ? 1 : 0), up = (a, M) => M.map((m, k) => { const q = X.filter((_, i) => a[i] === k); return q.length ? T(q).map(mean) : m; }), J = (a, M) => sum(X.map((p, i) => sum(p.map((v, j) => (v - M[a[i]][j]) ** 2))));
    for (let k = 1; k <= 3; k++) { const d = D(M), a = as(d), M0 = M; M = up(a, M); if (k === 1) { s('Round 1: distances', 'D_{ki} = ‖X_i − M_k‖^2', ['X', 'M'], { D: [d, 'squared distance of every point to both centres', { r: ['centre 1', 'centre 2'], ...pc }] }, ''); s('Round 1: join the nearest', 'a = argmin_k D', ['D'], { a: [a.map(v => v + 1), 'group of each point', { ty: 'int32', ...pc }] }, `total distance ${N3(J(a, M0))}`); s('Round 1: move the centres', 'M_k ← mean of the points with a = k', ['X', 'a', 'M'], { M: [M] }, `total distance ${N3(J(a, M))}`); } else s(`Round ${k}`, 'a = argmin_k ‖X − M_k‖^2,   M_k ← mean of the points with a = k', ['X', 'M'], { a: [a.map(v => v + 1), null, { ty: 'int32', ...pc }], M: [M] }, `total distance ${N3(J(a, M))}`); }
    const a = as(D(M)); s('Stop when no point changes its group', 'J = Σ_i ‖X_i − M_{a_i}‖^2', ['X', 'M', 'a'], { J: [J(a, M), 'within-cluster distance'] }, 'The result depends on the start, so one runs it several times and keeps the smallest J.');
  }
});

add('pca', {
  t: 'Principal components: the direction with the most variation',
  task: 'The data are centred and their covariance is computed. A vector that is multiplied by the covariance again and again turns towards the direction in which the data spread most.',
  ctl: [{ k: 'k', label: 'Power iterations', v: 10, o: [[1, '1'], [3, '3'], [10, '10']] }],
  given: () => ({ X: [[[2.5, 2.4], [0.5, 0.7], [2.2, 2.9], [1.9, 2.2], [3.1, 3.0], [1.0, 1.1]], 'Six samples × two features.', { d: 1 }] }),
  run({ X }, c, s) {
    const m = T(X).map(mean), Z = map(X, (v, i, j) => v - m[j]), S = map(mul(T(Z), Z), v => v / 5), tr = S[0][0] + S[1][1]; let v = [1, 0]; const h = [v]; for (let i = 0; i < c.k; i++) { const u = S.map(r => dot(r, v)), l = norm(u); v = u.map(q => q / l); h.push(v); } const lam = dot(S.map(r => dot(r, v)), v), t = Z.map(r => dot(r, v)), Xr = t.map((q, i) => v.map((p, j) => q * p + m[j]));
    s('Centre', 'Z = X − mean(X)', ['X'], { m: [m, 'mean of each feature'], Z: [Z, 'centred data', { d: 2 }] }, '');
    s('Covariance', 'S = @{1}{n − 1} Z^T Z', ['Z'], { S: [S, 'spread of each feature, and how they go together'] }, '');
    s('Power iteration', 'v ← @{S v}{‖S v‖}', ['S'], { V: [h.slice(0, 5), 'the vector after 0, 1, 2 … rounds', { d: 4 }], v: [v, 'first principal direction', { d: 4 }] }, 'Each multiplication stretches the strongest direction most.');
    s('How much does it explain?', 'λ = v^T S v,   share = @{λ}{trace(S)}', ['v', 'S'], { λ: [lam, 'variance along v'], share: [lam / tr, 'part of the total variance'] }, `${N3(lam)} / ${N3(tr)} = ${N3(lam / tr)}`);
    s('Project', 't = Z v', ['Z', 'v'], { t: [t, 'one number for each sample instead of two'] }, '', (i, j) => `(${N2(Z[j][0])})(${N3(v[0])}) + (${N2(Z[j][1])})(${N3(v[1])}) = ${N3(t[j])}`);
    s('Go back', 'X̂ = t v^T + m', ['t', 'v', 'm'], { 'X̂': [Xr, 'data rebuilt from one number each', { d: 2 }] }, `mean squared error ${N4(mse(Xr, X))}`);
  }
});

add('cv', {
  t: 'Cross-validation: every point is a test point once',
  task: 'How well will a model do on new data? The data are cut into folds. Each fold is predicted by a model that has not seen it, and the errors are averaged.',
  ctl: [{ k: 'm', label: 'Model', v: 'line', o: [['mean', 'The mean'], ['line', 'A line'], ['nn', 'Nearest neighbour']] }],
  given: () => ({ x: [[1, 2, 3, 4, 5, 6], 'Feature.', { d: 0 }], y: [[1.3, 1.8, 3.4, 3.7, 5.3, 5.6], 'Target.', { d: 1 }] }),
  run({ x, y }, c, s) {
    const F = [0, 1, 2, 0, 1, 2], pr = (I, q) => { const X = I.map(i => x[i]), Y = I.map(i => y[i]); if (c.m === 'mean') return mean(Y); if (c.m === 'nn') return Y[X.reduce((b, v, i) => Math.abs(v - q) < Math.abs(X[b] - q) ? i : b, 0)]; const mx = mean(X), my = mean(Y), b = sum(X.map((v, i) => (v - mx) * (Y[i] - my))) / sum(X.map(v => (v - mx) ** 2)); return my + b * (q - mx); }, all = range(6), P = all.map(i => pr(all.filter(j => F[j] !== F[i]), x[i])), Tn = all.map(i => pr(all, x[i])), e = P.map((v, i) => (v - y[i]) ** 2), fe = [0, 1, 2].map(k => mean(e.filter((_, i) => F[i] === k)));
    s('Deal the points into folds', 'f = fold of each point', ['x'], { f: [F.map(v => v + 1), 'three folds', 'int32'] }, 'At random in real life, and never splitting things that belong together.');
    s('Predict each fold with a model trained on the other two', 'p_i = model trained without fold f_i, applied to x_i', ['x', 'y', 'f'], { p: [P, 'predictions for points the model has not seen'] }, `${{ mean: 'the mean', line: 'a line', nn: 'nearest neighbour' }[c.m]}, fitted three times`);
    s('Squared errors', 'e = (p − y)^2', ['p', 'y'], { e: [e, 'honest errors', { d: 4 }] }, '', (i, j) => `(${N3(P[j])} − ${N1(y[j])})^2 = ${N4(e[j])}`);
    s('Average in each fold, then over the folds', 'CV = mean over folds of mean(e)', ['e', 'f'], { E: [fe, 'error of each fold', { d: 4, c: ['fold 1', 'fold 2', 'fold 3'] }], CV: [mean(fe), 'estimate of the error on new data', { d: 4 }] }, '');
    s('Compare with the training error', 'train = mean((model(x) − y)^2)', ['x', 'y'], { train: [mse(Tn, y), 'error on the points that were used for fitting', { d: 4 }] }, 'Nearest neighbour gets 0 here, which says nothing about new data.');
  }
});

add('bootstrap', {
  t: 'The bootstrap: how sure is this number?',
  task: 'A median has no simple formula for its uncertainty. So the experiment is repeated on paper: draw a new sample from the one at hand, with replacement, compute the median, and do that many times.',
  given: () => ({ x: [[3.1, 4.7, 2.2, 5.9, 3.8, 4.1, 2.9, 6.4], 'Eight measurements.', { d: 1 }] }),
  run({ x }, c, s) {
    let q = 7; const rnd = () => (q = (q * 1103515245 + 12345) % 2147483648) / 2147483648, med = a => { const b = a.slice().sort((p, r) => p - r), m = b.length / 2; return (b[m - 1] + b[m]) / 2; }, I = range(1000).map(() => range(8).map(() => Math.floor(rnd() * 8))), m = I.map(r => med(r.map(i => x[i]))), so = m.slice().sort((a, b) => a - b), rr = range(4).map(i => 'draw ' + (i + 1));
    s('The number we care about', 'θ = median(x)', ['x'], { θ: [med(x), 'estimate from the data', { d: 2 }] }, '');
    s('Draw positions with replacement', 'I = random numbers from 1 to n', [], { I: [I.slice(0, 4).map(r => r.map(v => v + 1)), 'four of 1,000 draws; some points come twice, others not at all', { ty: 'int32', r: rr }] }, 'About 63 % of the points appear in each draw.');
    s('Build the new samples', 'X* = x[I]', ['x', 'I'], { 'X*': [I.slice(0, 4).map(r => r.map(i => x[i])), 'resampled data', { d: 1, r: rr }] }, '');
    s('Compute the median of each', 'm = median of each row', ['X*'], { m: [m.slice(0, 4), 'the first four of 1,000 medians', { d: 2, c: rr }] }, '');
    s('Look at their spread', 'SE = standard deviation of all m', ['m'], { SE: [WALK.h.std(m), 'standard error of the median'], CI: [[so[25], so[974]], 'middle 95 % of the medians', { d: 2, c: ['low', 'high'] }] }, 'No formula was needed, only repetition.');
  }
});

add('km', {
  t: 'Kaplan–Meier: survival when some leave the study',
  task: 'Some patients are still alive when they leave the study. Throwing them out would be wrong, and so would counting them as dead. The curve only asks, at each death: of those still watched, how many got through this day?',
  given: () => ({ t: [[2, 3, 3, 5, 6, 8, 9, 11], 'Time of death or of leaving, in months.', { ty: 'int32' }], d: [[1, 1, 0, 1, 0, 1, 1, 0], '1 for a death, 0 for someone who left (censored).', { ty: 'int32', fix: 1 }] }),
  run({ t, d }, c, s) {
    const u = [...new Set(t.filter((_, i) => d[i]))].sort((a, b) => a - b), r = u.map(v => t.filter(q => q >= v).length), k = u.map(v => t.filter((q, i) => q === v && d[i]).length), h = k.map((v, i) => 1 - v / r[i]); let S = 1; const cu = h.map(v => (S *= v)), cc = { c: u.map(v => 'month ' + v) }; let g = 0; const se = k.map((v, i) => { g += r[i] > v ? v / (r[i] * (r[i] - v)) : 0; return cu[i] * Math.sqrt(g); });
    s('Times at which someone died', 'u = distinct times with d = 1', ['t', 'd'], { u: [u, 'the curve changes only here', 'int32'] }, '');
    s('Who is still being watched?', 'r_k = number with t ≥ u_k', ['t', 'u'], { r: [r, 'at risk; those who left earlier are not counted any more', { ty: 'count', ...cc }] }, '');
    s('How many died?', 'n_k = deaths at u_k', ['t', 'd', 'u'], { n: [k, 'deaths', { ty: 'count', ...cc }] }, '');
    s('Chance to get through', 'h = 1 − @{n}{r}', ['n', 'r'], { h: [h, 'survival of this moment, for those who reached it', cc] }, '', (i, j) => `1 − ${k[j]}/${r[j]} = ${N3(h[j])}`);
    s('Multiply along the way', 'S_k = h_1 · h_2 · … · h_k', ['h'], { S: [cu, 'survival curve', cc], SE: [se, 'standard error (Greenwood)', cc] }, `counting everyone who left as alive for ever would give ${N3(1 - sum(d) / t.length)} at the end`, { S: (i, j) => `${N3(j ? cu[j - 1] : 1)} · ${N3(h[j])} = ${N3(cu[j])}` });
  }
});

add('bh', {
  t: 'Benjamini–Hochberg: many tests, few false alarms',
  task: 'Ten genes are tested at once. With a limit of 0.05 for each, false alarms are to be expected. Bonferroni avoids nearly all of them but misses much. Benjamini–Hochberg controls the share of false alarms among the discoveries.',
  ctl: [{ k: 'q', label: 'Allowed share of false discoveries', v: 0.1, o: [[0.05, '5 %'], [0.1, '10 %'], [0.2, '20 %']] }],
  given: () => ({ p: [[0.041, 0.0008, 0.32, 0.012, 0.74, 0.0061, 0.027, 0.19, 0.55, 0.036], 'p-values of ten tests.', { d: 4 }] }),
  run({ p }, c, s) {
    const m = p.length, o = range(m).sort((a, b) => p[a] - p[b]), P = o.map(i => p[i]), l = P.map((_, k) => (k + 1) / m * c.q), ok = P.map((v, k) => v <= l[k] ? 1 : 0), L = ok.lastIndexOf(1) + 1, cc = { c: o.map((_, k) => 'rank ' + (k + 1)) };
    s('Sort', 'P = sorted p', ['p'], { P: [P, 'smallest first', { d: 4, ...cc }] }, '');
    s('Draw a rising line', 'l_k = @{k}{m} · q', [], { l: [l, 'limit for each rank', { d: 4, ...cc }] }, `m = ${m}, q = ${c.q}`);
    s('Compare', 'below = [P ≤ l]', ['P', 'l'], { below: [ok, '1 if the p-value lies under the line', { ty: 'bool', ...cc }] }, '');
    s('Find the last one below the line', 'K = largest k with below = 1', ['below'], { K: [L, 'number of discoveries', 'int32'] }, 'Everything up to K counts, even if one in between lies above the line.');
    s('Name the discoveries', 'D = the first K tests in sorted order', ['K', 'P'], { D: [L ? o.slice(0, L).map(i => i + 1) : [0], L ? 'numbers of the tests' : 'none', 'int32'] }, `without any correction: ${p.filter(v => v <= 0.05).length};  Bonferroni (p ≤ ${0.05 / m}): ${p.filter(v => v <= 0.05 / m).length}`);
  }
});

/* ------------------------------------------------------------------ measuring */
add('confusion', {
  t: 'From four counts to every classification score',
  task: 'A test for a rare disease. All scores for yes-or-no decisions come from the same four numbers. Which one to look at depends on which mistake hurts.',
  ctl: [{ k: 'p', label: 'How common is the disease?', v: 1, data: 1, o: [[1, '1 in 100'], [10, '10 in 100'], [50, '50 in 100']] }],
  given: c => ({ C: [[[Math.round(c.p * 9), Math.round(c.p)], [Math.round((100 - c.p) * 0.5), Math.round((100 - c.p) * 9.5)]], '1,000 people: rows are the truth, columns the answer of the test.', { ty: 'count', r: ['ill', 'healthy'], c: ['says ill', 'says healthy'] }] }),
  run({ C }, c, s) {
    const [[a, b], [f, d]] = C, P = a / (a + f), R = a / (a + b), Sp = d / (d + f), N = a + b + f + d, mcc = (a * d - f * b) / Math.sqrt((a + f) * (a + b) * (d + f) * (d + b));
    s('Accuracy', 'acc = @{TP + TN}{all}', ['C'], { acc: [(a + d) / N, 'share of right answers'] }, `a test that always says “healthy” gets ${N3((f + d) / N)}`);
    s('Recall: of the ill, how many are found?', 'R = @{TP}{TP + FN}', ['C'], { R: [R, 'also called sensitivity: it reads the first row'] }, `${a} / (${a} + ${b}) = ${N3(R)}`);
    s('Specificity: of the healthy, how many are left alone?', 'Sp = @{TN}{TN + FP}', ['C'], { Sp: [Sp, 'it reads the second row'] }, `${d} / (${d} + ${f}) = ${N3(Sp)}`);
    s('Precision: of the alarms, how many are true?', 'P = @{TP}{TP + FP}', ['C'], { P: [P, 'it reads the first column, so it depends on how common the disease is'] }, `${a} / (${a} + ${f}) = ${N3(P)}`);
    s('Bring precision and recall together', 'F_1 = @{2 P R}{P + R}', ['P', 'R'], { 'F_1': [2 * P * R / (P + R), 'harmonic mean: low if either is low'] }, '');
    s('Use all four numbers', 'MCC = @{TP · TN − FP · FN}{√((TP+FP)(TP+FN)(TN+FP)(TN+FN))}', ['C'], { MCC: [mcc, 'correlation of truth and answer, from −1 to 1'] }, 'Change how common the disease is: recall and specificity stay, precision does not.');
  }
});

add('roc', {
  t: 'ROC and AUC: grade the ranking, not the threshold',
  task: 'The model gives scores. For each possible threshold, the share of found positives is plotted against the share of false alarms. The area under this curve is the chance that a positive gets a higher score than a negative.',
  given: () => ({ s: [[0.95, 0.85, 0.80, 0.70, 0.55, 0.45, 0.40, 0.20], 'Scores, sorted.', { d: 2 }], y: [[1, 1, 0, 1, 0, 1, 0, 0], 'Truth.', { ty: 'int32', fix: 1 }] }),
  run({ s: q, y }, c, s) {
    const o = range(q.length).sort((a, b) => q[b] - q[a]), Y = o.map(i => y[i]), P = sum(Y), N = Y.length - P; let a = 0, b = 0; const tp = Y.map(v => (a += v)), fp = Y.map(v => (b += 1 - v)), t = [0, ...tp.map(v => v / P)], f = [0, ...fp.map(v => v / N)], A = sum(range(t.length - 1).map(i => (f[i + 1] - f[i]) * (t[i + 1] + t[i]) / 2)), ps = o.filter(i => y[i]).map(i => q[i]), ns = o.filter(i => !y[i]).map(i => q[i]), W = ps.map(u => ns.map(v => u > v ? 1 : u === v ? 0.5 : 0)), cc = { c: ['none', ...o.map(i => '≥ ' + N2(q[i]))] };
    s('Lower the threshold step by step', 'TP, FP = running counts of positives and negatives', ['s', 'y'], { TP: [tp, 'positives found so far', { ty: 'count', c: cc.c.slice(1) }], FP: [fp, 'false alarms so far', { ty: 'count', c: cc.c.slice(1) }] }, '');
    s('Turn into shares', 'TPR = @{TP}{positives},   FPR = @{FP}{negatives}', ['TP', 'FP'], { TPR: [t, 'height of the curve', { d: 2, ...cc }], FPR: [f, 'position from left to right', { d: 2, ...cc }] }, `${P} positives, ${N} negatives`);
    s('Area under the curve', 'AUC = Σ ΔFPR · mean height', ['TPR', 'FPR'], { AUC: [A, '1 is perfect, ½ is guessing'] }, '');
    s('The same number without a curve', 'W_{ij} = [score of positive i > score of negative j]', ['s', 'y'], { W: [W, 'every pair of a positive (row) and a negative (column)', { d: 1, r: ps.map(N2), c: ns.map(N2) }] }, '');
    s('Count the pairs that are in order', "AUC' = mean(W)", ['W'], { "AUC'": [mean(W), 'chance that a positive is ranked above a negative'] }, `${sum(W)} of ${ps.length * ns.length} pairs.  It equals the area.`);
  }
});

add('ece', {
  t: 'Calibration: does 80 % mean 80 %?',
  task: 'A classifier says how sure it is. Predictions are sorted into bins by confidence, and in each bin the average confidence is compared with the share that was right. Temperature scaling repairs most of the gap with one number.',
  ctl: [{ k: 'T', label: 'Temperature', v: 1, o: [[1, '1 (as trained)'], [2, '2'], [3, '3']] }],
  given: () => ({ z: [[4.1, 3.2, 2.9, 2.6, 2.2, 1.9, 1.5, 1.2, 0.8, 0.5], 'Logit of the predicted class (two classes).', { d: 1 }], r: [[1, 1, 0, 1, 1, 0, 1, 0, 1, 0], 'Was the prediction right?', { ty: 'int32', fix: 1 }] }),
  run({ z, r }, c, s) {
    const p = z.map(v => sig(v / c.T)), ed = [0.5, 0.7, 0.8, 0.9, 1.0001], bn = p.map(v => Math.max(0, ed.findIndex((e, i) => v >= e && v < ed[i + 1]))), nm = { c: ['50–70 %', '70–80 %', '80–90 %', '90–100 %'] }, K = range(4), cnt = K.map(k => bn.filter(b => b === k).length), av = a => K.map(k => cnt[k] ? mean(a.filter((_, i) => bn[i] === k)) : 0), cf = av(p), ac = av(r), g = cf.map((v, k) => Math.abs(v - ac[k])), nll = -mean(p.map((v, i) => Math.log(r[i] ? v : 1 - v)));
    s('Confidence', 'p = @{1}{1 + e^{−z/T}}', ['z'], { p: [p, 'what the model claims'] }, `T = ${c.T}`);
    s('Sort into bins', 'b = bin of p', ['p'], { b: [bn.map(v => v + 1), 'bin of each prediction', 'int32'], n: [cnt, 'predictions in each bin', { ty: 'count', ...nm }] }, '');
    s('Claim and truth in each bin', 'conf = mean p,   acc = mean r', ['p', 'r', 'b'], { conf: [cf, 'average claim', nm], acc: [ac, 'share that was right', nm] }, 'Bins without predictions show 0.');
    s('Expected calibration error', 'gap = |conf − acc|,   ECE = Σ @{n}{N} · gap', ['conf', 'acc', 'n'], { gap: [g, 'distance in each bin', nm], ECE: [sum(g.map((v, k) => v * cnt[k] / 10)), 'average gap'] }, 'With few points the bins are noisy, and other bins give another number.');
    s('A score without bins', 'NLL = −mean ln(probability given to what happened)', ['p', 'r'], { NLL: [nll, 'rewards honest probabilities', { d: 4 }] }, 'Temperature scaling picks the T with the lowest NLL on held-out data. The ranking and the accuracy do not change.');
  }
});

add('ndcg', {
  t: 'NDCG: good results belong at the top',
  task: 'A search engine returns five results. Each has a grade of usefulness. The value of a result is divided by a number that grows with its position, and the total is compared with the best possible order.',
  given: () => ({ g: [[3, 0, 2, 0, 1], 'Grades of the results, in the order shown.', { ty: 'int32', c: range(5).map(i => 'place ' + (i + 1)) }] }),
  run({ g }, c, s) {
    const cc = { c: range(5).map(i => 'place ' + (i + 1)) }, u = g.map(v => 2 ** v - 1), w = range(5).map(i => 1 / Math.log2(i + 2)), id = g.slice().sort((a, b) => b - a), v = id.map(q => 2 ** q - 1), f = g.findIndex(q => q > 0);
    s('Value of a grade', 'u = 2^{g} − 1', ['g'], { u: [u, 'a 3 is worth much more than a 1', { d: 0, ...cc }] }, '');
    s('Discount by position', 'w_i = @{1}{log_2(i + 1)}', [], { w: [w, 'few people look at the lower places', cc] }, '', (i, j) => `1 / log_2(${j + 2}) = ${N3(w[j])}`);
    s('Add up', 'DCG = Σ u · w', ['u', 'w'], { DCG: [dot(u, w), 'discounted value of this order'] }, u.map((q, i) => `${N0(q)}·${N3(w[i])}`).join(' + ') + ` = ${N3(dot(u, w))}`);
    s('The best possible order', 'IDCG = Σ (2^{g*} − 1) · w,   with g* = g sorted', ['g', 'w'], { 'g*': [id, 'highest grades first', { ty: 'int32', ...cc }], IDCG: [dot(v, w), 'value of the best order'] }, '');
    s('Divide', 'NDCG = @{DCG}{IDCG}', ['DCG', 'IDCG'], { NDCG: [dot(v, w) ? dot(u, w) / dot(v, w) : 0, '1 for a perfect order'] }, `for comparison: the reciprocal rank looks only at the first useful result: ${N3(f < 0 ? 0 : 1 / (f + 1))}`);
  }
});

add('bleu', {
  t: 'BLEU: counting shared word groups',
  task: 'A translation is compared with a reference. BLEU counts how many of its words, pairs and triples also occur in the reference, and punishes translations that are too short.',
  given: () => ({ c: [['the', 'boat', 'sails', 'the', 'street'], 'Translation.', { ty: 'text' }], r: [['the', 'boat', 'sails', 'down', 'the', 'street'], 'Reference.', { ty: 'text' }] }),
  run({ c: h, r }, c, s) {
    const G = (a, k) => range(Math.max(0, a.length - k + 1)).map(i => a.slice(i, i + k).join(' ')), st = [1, 2, 3].map(k => { const a = G(h, k), b = G(r, k), u = [...new Set(a)], m = u.map(g => Math.min(a.filter(x => x === g).length, b.filter(x => x === g).length)); return { a, u, m, p: sum(m) / a.length }; }), bp = h.length >= r.length ? 1 : Math.exp(1 - r.length / h.length), P = st.map(v => v.p), B = P.some(v => !v) ? 0 : bp * Math.exp(mean(P.map(Math.log)));
    s('Words', 'm = matches of each word, at most as often as in r', ['c', 'r'], { u: [st[0].u, 'different words of the translation', { ty: 'text' }], m: [st[0].m, 'matches', { ty: 'count', c: st[0].u }] }, `${sum(st[0].m)} of ${h.length}. The limit stops “the the the” from scoring.`);
    s('Pairs', 'm_2 = matches of each pair', ['c', 'r'], { 'u_2': [st[1].u, 'pairs of the translation', { ty: 'text' }], 'm_2': [st[1].m, 'matches', { ty: 'count', c: st[1].u }] }, `${sum(st[1].m)} of ${st[1].a.length}`);
    s('Precision for one, two and three words', 'p_n = @{matches}{number of groups}', ['m', 'm_2'], { p: [P, 'longer groups test the order of the words', { c: ['1 word', '2 words', '3 words'] }] }, 'The usual BLEU goes up to four.');
    s('Punish short texts', 'BP = min(1, e^{1 − r/c})', ['c', 'r'], { BP: [bp, 'brevity penalty'] }, `lengths ${h.length} and ${r.length}`);
    s('Geometric mean', 'BLEU = BP · (p_1 · p_2 · p_3)^{1/3}', ['BP', 'p'], { BLEU: [B, 'score between 0 and 1'] }, 'A single zero makes the whole score zero, so BLEU is meant for many sentences at once.');
  }
});

/* ------------------------------------------------------------------ linear algebra and calculus */
add('gauss', {
  t: 'Gaussian elimination: three equations, one unknown at a time',
  task: 'Rows are swapped and subtracted until only a triangle is left. Then the last unknown can be read off, and the others follow from the bottom up.',
  given: () => ({ A: [[[1, 2, 1], [3, 8, 1], [0, 4, 1]], 'Coefficients.', { d: 1 }], b: [[2, 12, 2], 'Right-hand side.', { d: 1 }] }),
  run({ A, b }, c, s) {
    let M = A.map((r, i) => [...r, b[i]]); const o = { d: 3, c: ['x', 'y', 'z', 'b'] }; s('Write everything into one table', 'M = [A | b]', ['A', 'b'], { M: [M, 'augmented matrix', o] }, '');
    for (let k = 0; k < 2; k++) {
      let p = k; for (let i = k + 1; i < 3; i++) if (Math.abs(M[i][k]) > Math.abs(M[p][k])) p = i; const S = M.slice();[S[k], S[p]] = [S[p], S[k]]; const f = range(3).map(i => i > k ? S[i][k] / S[k][k] : 0), M2 = S.map((r, i) => r.map((v, j) => i > k ? (j === k ? 0 : v - f[i] * S[k][j]) : v));
      s(`Column ${k + 1}: largest number to the top, zeros below`, 'f_i = @{M_{ik}}{M_{kk}},   M_i ← M_i − f_i · M_k', ['M'], { f: [f, 'multiple of the pivot row that is subtracted from each row'], M: [M2] }, p !== k ? `rows ${k + 1} and ${p + 1} are swapped first. A large pivot keeps rounding errors small.` : 'no swap is needed', { M: (i, j) => i > k ? `${N3(S[i][j])} − ${N3(f[i])} · (${N3(S[k][j])}) = ${N3(M2[i][j])}` : 'unchanged' }); M = M2;
    }
    const x = [0, 0, 0]; for (let i = 2; i >= 0; i--) x[i] = (M[i][3] - sum(range(3).map(j => j > i ? M[i][j] * x[j] : 0))) / M[i][i];
    s('Read from the bottom up', 'x_i = @{M_{i4} − Σ_{j>i} M_{ij} x_j}{M_{ii}}', ['M'], { x: [x, 'solution', { c: ['x', 'y', 'z'] }] }, '');
    s('Check', 'e = A x − b', ['A', 'x', 'b'], { e: [A.map((r, i) => dot(r, x) - b[i]), 'should be zero'] }, `determinant: ${N3(M[0][0] * M[1][1] * M[2][2])} up to the sign`);
  }
});

add('eigen', {
  t: 'Eigenvalues: directions that a matrix does not turn',
  task: 'A matrix turns almost every vector. A few directions are only stretched. For a 2 × 2 matrix they come from a quadratic equation.',
  given: () => ({ A: [[[4, 1], [2, 3]], 'A matrix.', { d: 1 }] }),
  run({ A }, c, s) {
    const t = A[0][0] + A[1][1], d = A[0][0] * A[1][1] - A[0][1] * A[1][0], D = t * t / 4 - d, q = Math.sqrt(Math.max(0, D)), L = [t / 2 + q, t / 2 - q], V = L.map(l => { const v = Math.abs(A[0][1]) > 1e-12 ? [A[0][1], l - A[0][0]] : Math.abs(A[1][0]) > 1e-12 ? [l - A[1][1], A[1][0]] : (l === A[0][0] ? [1, 0] : [0, 1]), m = norm(v); return v.map(x => x / m); });
    s('Two numbers of the matrix', 't = a_{11} + a_{22},   d = a_{11} a_{22} − a_{12} a_{21}', ['A'], { t: [t, 'trace: the sum of the eigenvalues'], d: [d, 'determinant: their product'] }, '');
    s('The equation', 'λ^2 − t λ + d = 0', ['t', 'd'], { Δ: [D, 'the number under the root, t²/4 − d'] }, D < 0 ? 'It is negative: the eigenvalues are complex and the matrix turns every real vector. Only the real part is shown below.' : 'It is not negative, so the eigenvalues are real.');
    s('Its solutions', 'λ = @{t}{2} ± √Δ', ['t', 'Δ'], { λ: [L, 'eigenvalues: how much each direction is stretched'] }, `${N3(t / 2)} ± ${N3(q)}`);
    s('The directions', 'v = (a_{12}, λ − a_{11}),   scaled to length 1', ['A', 'λ'], { V: [T(V), 'eigenvectors, one per column'] }, '');
    s('Check', 'A V = V · λ', ['A', 'V', 'λ'], { L: [mul(A, T(V)), 'the matrix applied to its eigenvectors'], Rr: [T(V).map(r => r.map((v, j) => v * L[j])), 'the eigenvectors, only stretched'] }, D < 0 ? 'They differ, because the true eigenvalues are complex.' : 'Both are the same.');
  }
});

add('newton', {
  t: 'Gradient descent and Newton: two ways down the same hill',
  task: 'Gradient descent looks at the slope and takes a small step. Newton’s method also looks at the curvature and jumps to where the slope would be zero if the hill were a parabola.',
  ctl: [{ k: 'η', label: 'Step size of gradient descent', v: 0.05, o: [[0.01, '0.01'], [0.05, '0.05'], [0.2, '0.2 (too large)']] }],
  given: () => ({ x: [[2.0, 1.0], 'Start.', { d: 1, c: ['x_1', 'x_2'] }] }),
  run({ x }, c, s) {
    const f = ([a, b]) => 0.5 * a * a + 5 * b * b + 0.1 * a ** 4, g = ([a, b]) => [a + 0.4 * a ** 3, 10 * b], H = ([a]) => [[1 + 1.2 * a * a, 0], [0, 10]], nm = { c: ['x_1', 'x_2'] }, G = g(x), x1 = x.map((v, i) => v - c.η * G[i]), P = inv(H(x)).map(r => dot(r, G)), y1 = x.map((v, i) => v - P[i]); let a = x, b = x; const fa = [f(x)], fb = [f(x)]; for (let i = 0; i < 6; i++) { const q = g(a); a = a.map((v, k) => clip(v - c.η * q[k], -1e3, 1e3)); const r = inv(H(b)).map(z => dot(z, g(b))); b = b.map((v, k) => v - r[k]); fa.push(Math.min(f(a), 1e6)); fb.push(f(b)); }
    s('Slope', 'g = (x_1 + 0.4 x_1^3,   10 x_2)', ['x'], { g: [G, 'gradient of f(x) = ½ x_1² + 5 x_2² + 0.1 x_1⁴', nm] }, `f(x) = ${N3(f(x))}`);
    s('A step of gradient descent', 'x_G = x − η · g', ['x', 'g'], { 'x_G': [x1, 'after one step', nm] }, `η = ${c.η}. One direction is ten times steeper than the other, and both share the same η.`);
    s('Curvature', 'H = [1 + 1.2 x_1^2, 0;  0, 10]', ['x'], { H: [H(x), 'Hessian: how fast the slope changes', { d: 2 }] }, '');
    s('A step of Newton', 'd = H^{−1} g,   x_N = x − d', ['H', 'g', 'x'], { d: [P, 'slope divided by curvature', nm], 'x_N': [y1, 'after one step', nm] }, 'Each direction gets its own step size.');
    s('Six steps of each', 'f after every step', ['x'], { F: [[fa, fb], 'height of the hill', { d: 4, r: ['gradient', 'Newton'], c: range(7).map(i => 'step ' + i) }] }, 'For a million parameters the Hessian would have 10^{12} entries. Adam, K-FAC and Muon are cheap stand-ins.');
  }
});

add('bayes', {
  t: 'Bayes: how one piece of evidence changes a belief',
  task: 'A disease affects one person in a hundred. A test is right in most cases, and it is positive. How likely is the disease now? And after a second positive test?',
  ctl: [{ k: 'r', label: 'Test result', v: 1, o: [[1, 'positive'], [0, 'negative']] }],
  given: () => ({ p: [[0.01, 0.99], 'Belief before the test.', { d: 4, c: ['ill', 'healthy'] }], S: [[[0.9, 0.1], [0.05, 0.95]], 'How the test behaves: rows are the truth.', { d: 2, r: ['ill', 'healthy'], c: ['positive', 'negative'] }] }),
  run({ p, S }, c, s) {
    const k = c.r ? 0 : 1, L = S.map(r => r[k]), nm = { d: 4, c: ['ill', 'healthy'] }, up = p => { const j = p.map((v, i) => v * L[i]); return { j, e: sum(j), q: j.map(v => v / sum(j)) }; }, a = up(p), b = up(a.q);
    s('How well does each state explain the result?', 'L = column of S for this result', ['S'], { L: [L, 'likelihood', nm] }, `result: ${c.r ? 'positive' : 'negative'}`);
    s('Multiply with the belief', 'J = p · L', ['p', 'L'], { J: [a.j, 'joint probability', { d: 5, c: nm.c }] }, '', (i, j) => `${N4(p[j])} · ${N2(L[j])} = ${n(a.j[j], 5)}`);
    s('Add up', 'E = Σ J', ['J'], { E: [a.e, 'how often such a result occurs at all', { d: 5 }] }, '');
    s('Divide', 'q = @{J}{E}', ['J', 'E'], { q: [a.q, 'belief after the test', nm] }, c.r ? 'Most positive tests come from healthy people, because there are so many more of them.' : 'Almost certainly healthy.');
    s('The same test again', "q' = @{q · L}{Σ q · L}", ['q', 'L'], { "q'": [b.q, 'belief after a second, independent result of the same kind', nm] }, 'The old result is the new starting point.');
  }
});

add('entropy', {
  t: 'Entropy, cross-entropy and KL divergence',
  task: 'Four kinds of weather. The entropy says how many bits a perfect code needs on average. If the code is built for wrong probabilities, it needs more, and the difference is the KL divergence.',
  given: () => ({ p: [[0.5, 0.25, 0.125, 0.125], 'True probabilities.', { d: 3, c: ['sun', 'cloud', 'rain', 'snow'] }], q: [[0.25, 0.25, 0.25, 0.25], 'What we believe.', { d: 3, c: ['sun', 'cloud', 'rain', 'snow'] }] }),
  run({ p, q }, c, s) {
    const nm = { c: ['sun', 'cloud', 'rain', 'snow'] }, lg = v => v > 0 ? -Math.log2(v) : 0, a = p.map(lg), b = q.map(lg), H = dot(p, a), X = dot(p, b);
    s('Surprise of each event', 'a = −log_2 p', ['p'], { a: [a, 'bits of the best code word', nm] }, 'Rare events are more surprising.', (i, j) => `−log_2 ${N3(p[j])} = ${N3(a[j])}`);
    s('Entropy', 'H = Σ p · a', ['p', 'a'], { H: [H, 'average number of bits with the best code'] }, p.map((v, i) => `${N3(v)}·${N1(a[i])}`).join(' + ') + ` = ${N3(H)}`);
    s('Code words for the wrong belief', 'b = −log_2 q', ['q'], { b: [b, 'bits if the code is built for q', nm] }, '');
    s('Cross-entropy', 'X = Σ p · b', ['p', 'b'], { X: [X, 'average number of bits with that code'] }, 'This is the loss with which classifiers and language models are trained.');
    s('KL divergence', 'KL = X − H = Σ p · log_2 @{p}{q}', ['X', 'H', 'p', 'q'], { KL: [X - H, 'bits that are wasted; never negative'] }, `${N3(X)} − ${N3(H)} = ${N3(X - H)}`);
  }
});

add('fourier', {
  t: 'Fourier series: a square wave out of sine waves',
  task: 'A sine wave fits a square wave roughly. Adding sine waves of three, five and seven times the frequency makes the fit better. The strength of each is an average of the product of both curves.',
  ctl: [{ k: 'K', label: 'Highest frequency', v: 5, o: [[1, '1'], [3, '3'], [5, '5'], [7, '7']] }],
  given: () => ({ t: [range(16).map(i => (i + 0.5) / 16), 'Sixteen moments within one period.', { d: 5 }], f: [range(16).map(i => i < 8 ? 1 : -1), 'Square wave at these moments.', { d: 0 }] }),
  run({ t, f }, c, s) {
    const K = [1, 3, 5, 7].filter(k => k <= c.K), S = K.map(k => t.map(v => Math.sin(2 * Math.PI * k * v))), b = K.map(k => 4 / (Math.PI * k)), y = t.map((_, i) => sum(K.map((_, j) => b[j] * S[j][i]))), num = S.map(r => 2 * mean(r.map((v, i) => v * f[i]))), rr = K.map(k => 'k = ' + k);
    s('The building blocks', 'S_k = sin(2π k t)', ['t'], { S: [S, 'one row for each frequency', { r: rr }] }, 'Even frequencies are missing, because they cancel out for this wave.');
    s('How much of each?', 'b_k = 2 · mean(S_k · f)', ['S', 'f'], { b: [num, 'measured from the sixteen points', { c: rr }] }, `the exact integral gives 4/(πk): ${list(b)}`, (i, j) => `2 · mean(S_{${K[j]}} · f) = ${N3(num[j])}`);
    s('Add them up', 'y = Σ_k @{4}{πk} · S_k', ['S'], { y: [y, 'sum of the sine waves'] }, '');
    s('Compare', 'e = y − f', ['y', 'f'], { e: [y.map((v, i) => v - f[i]), 'error at each moment'] }, `mean squared error ${N4(mse(y, f))}. Next to the jump, a small overshoot of about 9 % of the jump never goes away.`);
  }
});

add('euler', {
  t: 'Euler and Runge–Kutta: following a differential equation',
  task: 'The equation says how fast something changes at every moment. Euler takes that speed and walks straight on for a while. Runge–Kutta looks at the speed in four places before each step.',
  ctl: [{ k: 'h', label: 'Step size h', v: 0.5, o: [[0.25, '0.25'], [0.5, '0.5'], [1, '1.0']] }],
  given: () => ({ y: [1.0, 'Value at time 0. The equation is y′ = −2y + t.', { d: 2 }] }),
  run({ y }, c, s) {
    const f = (t, y) => -2 * y + t, ex = t => t / 2 - 0.25 + (y + 0.25) * Math.exp(-2 * t), h = c.h, k1 = f(0, y), k2 = f(h / 2, y + h / 2 * k1), k3 = f(h / 2, y + h / 2 * k2), k4 = f(h, y + h * k3), N = Math.round(2 / h), E = [y], Q = [y]; for (let i = 0; i < N; i++) { const t = i * h, a = E[i], b = Q[i]; E.push(a + h * f(t, a)); const p1 = f(t, b), p2 = f(t + h / 2, b + h / 2 * p1), p3 = f(t + h / 2, b + h / 2 * p2), p4 = f(t + h, b + h * p3); Q.push(b + h / 6 * (p1 + 2 * p2 + 2 * p3 + p4)); }
    s('Speed at the start', 'k_1 = −2y + t', ['y'], { 'k_1': [k1, 'slope at time 0'] }, `−2 · ${N2(y)} + 0 = ${N3(k1)}`);
    s('Euler step', 'y_E = y + h · k_1', ['y', 'k_1'], { 'y_E': [y + h * k1, 'value after one straight step', { d: 4 }] }, `h = ${h};  the exact value is ${N4(ex(h))}`);
    s('Look ahead, three more times', 'k_2 = f(t + ½h, y + ½h k_1),   k_3 = f(t + ½h, y + ½h k_2),   k_4 = f(t + h, y + h k_3)', ['y', 'k_1'], { k: [[k1, k2, k3, k4], 'slopes at the start, twice in the middle, at the end', { c: ['k_1', 'k_2', 'k_3', 'k_4'] }] }, '');
    s('Runge–Kutta step', 'y_R = y + @{h}{6} (k_1 + 2k_2 + 2k_3 + k_4)', ['y', 'k'], { 'y_R': [Q[1], 'value after one step', { d: 4 }] }, `error ${N4(Q[1] - ex(h))}, against ${N4(E[1] - ex(h))} for Euler`);
    s('On to time 2', 'the same, step after step', ['y'], { Y: [[E, Q, range(N + 1).map(i => ex(i * h))], 'both methods and the exact solution', { d: 4, r: ['Euler', 'Runge–Kutta', 'exact'], c: range(N + 1).map(i => 't ' + N2(i * h)) }] }, 'Halving h halves the error of Euler and divides that of Runge–Kutta by about 16.');
  }
});
})();
