/* ==========================================================================
   Machine Learning — labs
   Layer 1: pure functions (exported for Node: tools/test_labs.js).
   Layer 2: renderers registered in LABS[name], mounted on <div class="lab" data-lab="name">.
   Everything is computed in the browser from seeded random numbers, so a lab
   shows the same data every time it loads and the numbers in the chapters can
   be checked.
   ========================================================================== */
(function (root) {
  'use strict';

  // ============================================================ random ==
  function rng(seed) { var a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function randn(r) { var u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  function shuffle(n, r) { var a = []; for (var i = 0; i < n; i++) a.push(i); for (var j = n - 1; j > 0; j--) { var k = Math.floor(r() * (j + 1)), t = a[j]; a[j] = a[k]; a[k] = t; } return a; }
  function linspace(a, b, n) { var o = []; for (var i = 0; i < n; i++) o.push(a + (b - a) * i / (n - 1)); return o; }
  function mean(a) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i]; return s / a.length; }
  function variance(a, ddof) { var m = mean(a), s = 0; for (var i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m); return s / (a.length - (ddof == null ? 1 : ddof)); }
  function sd(a) { return Math.sqrt(variance(a)); }
  function median(a) { var b = a.slice().sort(function (x, y) { return x - y; }), n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; }
  function erfc(x) { var z = Math.abs(x), t = 1 / (1 + 0.5 * z); var r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))); return x >= 0 ? r : 2 - r; }
  function normCdf(x) { return 0.5 * erfc(-x / Math.SQRT2); }
  function normPdf(x) { return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI); }
  function sigmoid(z) { return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)); }

  // ==================================================== linear algebra ==
  function zeros(r, c) { var A = []; for (var i = 0; i < r; i++) { var row = []; for (var j = 0; j < c; j++) row.push(0); A.push(row); } return A; }
  function eye(n) { var A = zeros(n, n); for (var i = 0; i < n; i++) A[i][i] = 1; return A; }
  function tr(A) { var m = A.length, n = A[0].length, B = zeros(n, m); for (var i = 0; i < m; i++) for (var j = 0; j < n; j++) B[j][i] = A[i][j]; return B; }
  function matMul(A, B) { var m = A.length, k = B.length, n = B[0].length, C = zeros(m, n); for (var i = 0; i < m; i++) for (var t = 0; t < k; t++) { var a = A[i][t]; if (a === 0) continue; var Bt = B[t], Ci = C[i]; for (var j = 0; j < n; j++) Ci[j] += a * Bt[j]; } return C; }
  function matVec(A, v) { return A.map(function (row) { var s = 0; for (var j = 0; j < row.length; j++) s += row[j] * v[j]; return s; }); }
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function gram(X) { var p = X[0].length, G = zeros(p, p); X.forEach(function (row) { for (var i = 0; i < p; i++) { var a = row[i]; if (a === 0) continue; for (var j = i; j < p; j++) G[i][j] += a * row[j]; } }); for (var i = 0; i < p; i++) for (var j = 0; j < i; j++) G[i][j] = G[j][i]; return G; }
  function xty(X, y) { var p = X[0].length, v = []; for (var j = 0; j < p; j++) v.push(0); X.forEach(function (row, i) { for (var j = 0; j < p; j++) v[j] += row[j] * y[i]; }); return v; }
  /** Solve A x = b by Gaussian elimination with partial pivoting (A is copied). */
  function solve(A, b) {
    var n = A.length, M = A.map(function (r, i) { return r.slice().concat([b[i]]); });
    for (var c = 0; c < n; c++) {
      var piv = c; for (var r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
      var t = M[c]; M[c] = M[piv]; M[piv] = t;
      var d = M[c][c]; if (Math.abs(d) < 1e-300) d = 1e-300;
      for (var r2 = c + 1; r2 < n; r2++) { var f = M[r2][c] / d; if (f === 0) continue; for (var k = c; k <= n; k++) M[r2][k] -= f * M[c][k]; }
    }
    var x = new Array(n);
    for (var i = n - 1; i >= 0; i--) { var s = M[i][n]; for (var j = i + 1; j < n; j++) s -= M[i][j] * x[j]; x[i] = s / (Math.abs(M[i][i]) < 1e-300 ? 1e-300 : M[i][i]); }
    return x;
  }
  function inv(A) { var n = A.length, I = eye(n), cols = I.map(function (e) { return solve(A, e); }); return tr(cols); }
  /** Least squares with an optional ridge term on all but the first `free` columns. */
  function lsFit(X, y, ridge, free) {
    var G = gram(X), b = xty(X, y), p = G.length; ridge = ridge || 0; free = free == null ? 1 : free;
    for (var j = 0; j < p; j++) G[j][j] += (j < free ? 1e-10 : ridge) + 1e-12;
    return solve(G, b);
  }
  function predict(X, beta) { return X.map(function (r) { return dot(r, beta); }); }
  function mse(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s / a.length; }
  /** Symmetric eigen-decomposition by cyclic Jacobi rotations. Returns {vals, vecs} with vecs[i][k] = component i of eigenvector k. */
  function eigSym(S) {
    var n = S.length, A = S.map(function (r) { return r.slice(); }), V = eye(n);
    for (var sweep = 0; sweep < 100; sweep++) {
      var off = 0; for (var i = 0; i < n; i++) for (var j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
      if (off < 1e-22) break;
      for (var p = 0; p < n; p++) for (var q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        var th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (var k = 0; k < n; k++) { var akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (var k2 = 0; k2 < n; k2++) { var apk = A[p][k2], aqk = A[q][k2]; A[p][k2] = c * apk - s * aqk; A[q][k2] = s * apk + c * aqk; }
        for (var k3 = 0; k3 < n; k3++) { var vkp = V[k3][p], vkq = V[k3][q]; V[k3][p] = c * vkp - s * vkq; V[k3][q] = s * vkp + c * vkq; }
      }
    }
    var vals = []; for (var d = 0; d < n; d++) vals.push(A[d][d]);
    return { vals: vals, vecs: V };
  }

  // ========================================== simple regression & leverage ==
  /** Least-squares line with the diagnostics of §3.3.3. */
  function slr(xs, ys) {
    var n = xs.length, mx = mean(xs), my = mean(ys), sxx = 0, sxy = 0, i;
    for (i = 0; i < n; i++) { sxx += (xs[i] - mx) * (xs[i] - mx); sxy += (xs[i] - mx) * (ys[i] - my); }
    var b1 = sxy / sxx, b0 = my - b1 * mx, rss = 0, tss = 0, res = [];
    for (i = 0; i < n; i++) { var e = ys[i] - b0 - b1 * xs[i]; res.push(e); rss += e * e; tss += (ys[i] - my) * (ys[i] - my); }
    var s2 = rss / (n - 2), lev = xs.map(function (x) { return 1 / n + (x - mx) * (x - mx) / sxx; });
    var stud = res.map(function (e, k) { // externally studentized: leave-one-out variance
      var s2i = (rss - e * e / (1 - lev[k])) / (n - 3); return e / Math.sqrt(s2i * (1 - lev[k]));
    });
    var cook = res.map(function (e, k) { return e * e / (2 * s2) * lev[k] / ((1 - lev[k]) * (1 - lev[k])); });
    return { b0: b0, b1: b1, rss: rss, tss: tss, r2: 1 - rss / tss, rse: Math.sqrt(s2), se1: Math.sqrt(s2 / sxx), se0: Math.sqrt(s2 * (1 / n + mx * mx / sxx)), lev: lev, stud: stud, cook: cook, res: res };
  }

  // ===================================================== linear smoother ==
  /** Discrete smoothing spline on n equally spaced points: minimise ‖y − g‖² + λ‖D₂g‖². Eigen-basis cached per n. */
  var SMC = {};
  function smootherBasis(n) {
    if (SMC[n]) return SMC[n];
    var P = zeros(n, n);
    for (var i = 0; i + 2 < n; i++) { var d = [1, -2, 1]; for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) P[i + a][i + b] += d[a] * d[b]; }
    return (SMC[n] = eigSym(P));
  }
  function smootherDf(E, lam) { var s = 0; E.vals.forEach(function (e) { s += 1 / (1 + lam * Math.max(e, 0)); }); return s; }
  /** λ giving the requested effective degrees of freedom (2 < df ≤ n). */
  function lambdaForDf(E, df) {
    var lo = -12, hi = 14; for (var it = 0; it < 80; it++) { var mid = (lo + hi) / 2; if (smootherDf(E, Math.pow(10, mid)) > df) lo = mid; else hi = mid; }
    return Math.pow(10, (lo + hi) / 2);
  }
  function smoothApply(E, lam, y) {
    var V = E.vecs, n = y.length, c = [], k, i;
    for (k = 0; k < n; k++) { var s = 0; for (i = 0; i < n; i++) s += V[i][k] * y[i]; c.push(s / (1 + lam * Math.max(E.vals[k], 0))); }
    var out = []; for (i = 0; i < n; i++) { var t = 0; for (k = 0; k < n; k++) t += V[i][k] * c[k]; out.push(t); }
    return out;
  }
  /** Exact bias–variance decomposition (fixed design) for the smoother at df: averages over the n design points. */
  function biasVar(fv, sigma, df) {
    var n = fv.length, E = smootherBasis(n), lam = lambdaForDf(E, df), Sf = smoothApply(E, lam, fv), b2 = 0, i;
    for (i = 0; i < n; i++) b2 += (Sf[i] - fv[i]) * (Sf[i] - fv[i]);
    var s2sum = 0, oneMinus = 0; E.vals.forEach(function (e) { var s = 1 / (1 + lam * Math.max(e, 0)); s2sum += s * s; oneMinus += (1 - s) * (1 - s); });
    var v = sigma * sigma * s2sum / n, bias2 = b2 / n;
    return { lam: lam, df: smootherDf(E, lam), bias2: bias2, variance: v, noise: sigma * sigma, test: sigma * sigma + bias2 + v, train: bias2 + sigma * sigma * oneMinus / n, fit: Sf };
  }
  var TRUE_F = {
    near:   function (x) { return 1 + 2.2 * x + 0.25 * Math.sin(2 * Math.PI * x); },
    smooth: function (x) { return 2 + 1.4 * Math.sin(2 * Math.PI * x) * Math.exp(-0.6 * x) - 0.8 * x; },
    wiggly: function (x) { return 2 + Math.sin(2 * Math.PI * x) + 0.8 * Math.sin(7 * Math.PI * x) * x; }
  };

  // ======================================================= classification ==
  /** Two-class 2-D mixture: each class is a mixture of `k` Gaussians around random centres (ESL-style). */
  function mixture(seed, k) {
    var r = rng(seed || 7), m = [[], []], K = k || 6;
    for (var c = 0; c < 2; c++) for (var j = 0; j < K; j++) m[c].push([(c ? 0.6 : -0.6) + 1.1 * randn(r), (c ? -0.3 : 0.4) + 1.1 * randn(r)]);
    return { means: m, s: 0.55 };
  }
  function mixSample(M, n, seed) {
    var r = rng(seed), X = [], y = [];
    for (var i = 0; i < n; i++) { var c = i % 2, mu = M.means[c][Math.floor(r() * M.means[c].length)]; X.push([mu[0] + M.s * randn(r), mu[1] + M.s * randn(r)]); y.push(c); }
    return { X: X, y: y };
  }
  function mixPost(M, x) { // Pr(Y = 1 | x) under the known mixture (equal priors)
    var d = [0, 0]; for (var c = 0; c < 2; c++) M.means[c].forEach(function (mu) { var dx = x[0] - mu[0], dy = x[1] - mu[1]; d[c] += Math.exp(-(dx * dx + dy * dy) / (2 * M.s * M.s)); });
    return d[1] / (d[0] + d[1] + 1e-300);
  }
  function bayesError(M, n, seed) { var T = mixSample(M, n, seed), e = 0; T.X.forEach(function (x) { var p = mixPost(M, x); e += Math.min(p, 1 - p); }); return e / n; }
  /** k-NN vote fraction for class 1 at x. */
  function knnProb(X, y, x, k) {
    var d = X.map(function (z, i) { var a = z[0] - x[0], b = z[1] - x[1]; return [a * a + b * b, y[i]]; });
    d.sort(function (u, v) { return u[0] - v[0]; });
    var s = 0; for (var i = 0; i < k; i++) s += d[i][1]; return s / k;
  }
  function knnError(X, y, T, k) { var e = 0; T.X.forEach(function (x, i) { var p = knnProb(X, y, x, k); if (p === 0.5) p = knnProb(X, y, x, 1); var yh = p > 0.5 ? 1 : 0; if (yh !== T.y[i]) e++; }); return e / T.X.length; } // ties broken by the single nearest neighbour

  /** Logistic regression by Newton–Raphson (IRLS). X includes the intercept column. */
  function logisticFit(X, y, iters) {
    var p = X[0].length, b = []; for (var j = 0; j < p; j++) b.push(0);
    for (var it = 0; it < (iters || 25); it++) {
      var H = zeros(p, p), g = []; for (j = 0; j < p; j++) g.push(0);
      X.forEach(function (x, i) { var pi = sigmoid(dot(x, b)), w = pi * (1 - pi); for (var a = 0; a < p; a++) { g[a] += (y[i] - pi) * x[a]; for (var c = 0; c < p; c++) H[a][c] += w * x[a] * x[c]; } });
      for (j = 0; j < p; j++) H[j][j] += 1e-9;
      var step = solve(H, g), mx = 0; for (j = 0; j < p; j++) { b[j] += step[j]; mx = Math.max(mx, Math.abs(step[j])); }
      if (mx < 1e-10) break;
    }
    return b;
  }
  function logLik(X, y, b) { var s = 0; X.forEach(function (x, i) { var p = sigmoid(dot(x, b)); s += y[i] ? Math.log(Math.max(p, 1e-300)) : Math.log(Math.max(1 - p, 1e-300)); }); return s; }

  /** Gaussian classes in 2-D: LDA and QDA fitted from data; returns discriminant functions. */
  function cov2(X, mu) { var a = 0, b = 0, c = 0; X.forEach(function (x) { var u = x[0] - mu[0], v = x[1] - mu[1]; a += u * u; b += u * v; c += v * v; }); var n = X.length; return [[a / (n - 1), b / (n - 1)], [b / (n - 1), c / (n - 1)]]; }
  function inv2(S) { var d = S[0][0] * S[1][1] - S[0][1] * S[1][0]; return { I: [[S[1][1] / d, -S[0][1] / d], [-S[1][0] / d, S[0][0] / d]], det: d }; }
  function gaussLogDens(x, mu, S) { var q = inv2(S), u = x[0] - mu[0], v = x[1] - mu[1]; return -0.5 * (u * (q.I[0][0] * u + q.I[0][1] * v) + v * (q.I[1][0] * u + q.I[1][1] * v)) - 0.5 * Math.log(q.det) - Math.log(2 * Math.PI); }
  function fitDiscrim(X, y) {
    var g = [[], []]; X.forEach(function (x, i) { g[y[i]].push(x); });
    var mu = g.map(function (G) { return [mean(G.map(function (x) { return x[0]; })), mean(G.map(function (x) { return x[1]; }))]; });
    var S = g.map(function (G, c) { return cov2(G, mu[c]); }), n0 = g[0].length, n1 = g[1].length, n = n0 + n1;
    var pooled = [[((n0 - 1) * S[0][0][0] + (n1 - 1) * S[1][0][0]) / (n - 2), ((n0 - 1) * S[0][0][1] + (n1 - 1) * S[1][0][1]) / (n - 2)], [0, ((n0 - 1) * S[0][1][1] + (n1 - 1) * S[1][1][1]) / (n - 2)]];
    pooled[1][0] = pooled[0][1];
    var pi = [n0 / n, n1 / n];
    return {
      mu: mu, S: S, pooled: pooled, pi: pi,
      lda: function (x) { return gaussLogDens(x, mu[1], pooled) + Math.log(pi[1]) - gaussLogDens(x, mu[0], pooled) - Math.log(pi[0]); },
      qda: function (x) { return gaussLogDens(x, mu[1], S[1]) + Math.log(pi[1]) - gaussLogDens(x, mu[0], S[0]) - Math.log(pi[0]); }
    };
  }
  function gaussSample(mu, S, n, r) { // Cholesky of 2x2
    var l11 = Math.sqrt(S[0][0]), l21 = S[1][0] / l11, l22 = Math.sqrt(Math.max(S[1][1] - l21 * l21, 1e-12)), out = [];
    for (var i = 0; i < n; i++) { var a = randn(r), b = randn(r); out.push([mu[0] + l11 * a, mu[1] + l21 * a + l22 * b]); }
    return out;
  }

  /** Binormal ROC: negatives N(0,1), positives N(d, s²). */
  function rocPoint(d, s, t) { return { fpr: 1 - normCdf(t), tpr: 1 - normCdf((t - d) / s) }; }
  function rocAuc(d, s) { return normCdf(d / Math.sqrt(1 + s * s)); }
  function empiricalAuc(neg, pos) { var c = 0; pos.forEach(function (p) { neg.forEach(function (q) { c += p > q ? 1 : (p === q ? 0.5 : 0); }); }); return c / (pos.length * neg.length); }

  // ====================================================== resampling ==
  /** Orthogonal (Legendre) polynomial design on x scaled to [−1, 1] by the range [a, b]. */
  function legendre(x, d, a, b) {
    return x.map(function (v) { var z = 2 * (v - a) / (b - a) - 1, P = [1, z]; for (var k = 2; k <= d; k++) P.push(((2 * k - 1) * z * P[k - 1] - (k - 1) * P[k - 2]) / k); return P.slice(0, d + 1); });
  }
  function polyFitPredict(xtr, ytr, xte, d, a, b) { var beta = lsFit(legendre(xtr, d, a, b), ytr, 0, d + 1); return predict(legendre(xte, d, a, b), beta); }
  /** Data like mpg vs horsepower: curved, noisy, heteroscedastic-free. */
  function autoLike(n, seed) { var r = rng(seed), x = [], y = []; for (var i = 0; i < n; i++) { var h = 0.05 + 0.95 * Math.pow(r(), 1.4); x.push(h); y.push(38 - 52 * h + 30 * h * h + 3.2 * randn(r)); } return { x: x, y: y, f: function (h) { return 38 - 52 * h + 30 * h * h; }, sigma: 3.2 }; }
  function kfoldMSE(x, y, d, k, seed) {
    var n = x.length, idx = shuffle(n, rng(seed)), tot = 0;
    for (var f = 0; f < k; f++) {
      var tr0 = [], te0 = []; idx.forEach(function (ii, j) { (j % k === f ? te0 : tr0).push(ii); });
      var pr = polyFitPredict(tr0.map(function (i) { return x[i]; }), tr0.map(function (i) { return y[i]; }), te0.map(function (i) { return x[i]; }), d, 0, 1);
      te0.forEach(function (i, j) { tot += (y[i] - pr[j]) * (y[i] - pr[j]); });
    }
    return tot / n;
  }
  function valsetMSE(x, y, d, seed) {
    var n = x.length, idx = shuffle(n, rng(seed)), h = Math.floor(n / 2), tr0 = idx.slice(0, h), te0 = idx.slice(h);
    var pr = polyFitPredict(tr0.map(function (i) { return x[i]; }), tr0.map(function (i) { return y[i]; }), te0.map(function (i) { return x[i]; }), d, 0, 1);
    return mse(te0.map(function (i) { return y[i]; }), pr);
  }
  /** LOOCV for least squares via the leverage shortcut, checked against brute force in the tests. */
  function loocvShortcut(x, y, d) {
    var X = legendre(x, d, 0, 1), G = gram(X); for (var j = 0; j < G.length; j++) G[j][j] += 1e-12;
    var Gi = inv(G), beta = matVec(Gi, xty(X, y)), s = 0;
    X.forEach(function (row, i) { var h = dot(row, matVec(Gi, row)), e = (y[i] - dot(row, beta)) / (1 - h); s += e * e; });
    return s / x.length;
  }
  function loocvBrute(x, y, d) { var s = 0; for (var i = 0; i < x.length; i++) { var xt = x.filter(function (_, j) { return j !== i; }), yt = y.filter(function (_, j) { return j !== i; }); var p = polyFitPredict(xt, yt, [x[i]], d, 0, 1)[0]; s += (y[i] - p) * (y[i] - p); } return s / x.length; }

  /** Portfolio α of §5.2: the share invested in X that minimises Var(αX + (1 − α)Y). */
  function alphaHat(X, Y) { var vx = variance(X), vy = variance(Y), mx = mean(X), my = mean(Y), c = 0; for (var i = 0; i < X.length; i++) c += (X[i] - mx) * (Y[i] - my); c /= (X.length - 1); return (vy - c) / (vx + vy - 2 * c); }
  function portfolioSample(n, r) { var X = [], Y = []; for (var i = 0; i < n; i++) { var a = randn(r), b = randn(r); X.push(a); Y.push(Math.sqrt(1.25) * (0.5 / Math.sqrt(1.25) * a + Math.sqrt(1 - 0.25 / 1.25) * b)); } return { X: X, Y: Y }; }
  var STATS = {
    mean: function (d) { return mean(d.X); },
    median: function (d) { return median(d.X); },
    alpha: function (d) { return alphaHat(d.X, d.Y); },
    cor: function (d) { var mx = mean(d.X), my = mean(d.Y), a = 0, b = 0, c = 0; for (var i = 0; i < d.X.length; i++) { a += (d.X[i] - mx) * (d.Y[i] - my); b += (d.X[i] - mx) * (d.X[i] - mx); c += (d.Y[i] - my) * (d.Y[i] - my); } return a / Math.sqrt(b * c); }
  };
  function bootReplicates(d, stat, B, seed) {
    var r = rng(seed), n = d.X.length, out = [];
    for (var b = 0; b < B; b++) { var X = [], Y = []; for (var i = 0; i < n; i++) { var k = Math.floor(r() * n); X.push(d.X[k]); Y.push(d.Y[k]); } out.push(stat({ X: X, Y: Y })); }
    return out;
  }

  // ===================================================== shrinkage ==
  /** Standardize columns (population SD, as glmnet); returns {Z, mu, s}. */
  function standardize(X) {
    var p = X[0].length, n = X.length, mu = [], s = [];
    for (var j = 0; j < p; j++) { var m = 0, v = 0, i; for (i = 0; i < n; i++) m += X[i][j]; m /= n; for (i = 0; i < n; i++) v += (X[i][j] - m) * (X[i][j] - m); mu.push(m); s.push(Math.sqrt(v / n) || 1); }
    return { Z: X.map(function (r) { return r.map(function (v, j) { return (v - mu[j]) / s[j]; }); }), mu: mu, s: s };
  }
  /** Lasso by cyclic coordinate descent on standardized Z and centred y: minimise (1/2n)‖y − Zβ‖² + λ‖β‖₁. */
  function lassoCD(Z, y, lam, warm, alpha) {
    var n = Z.length, p = Z[0].length, b = warm ? warm.slice() : new Array(p).fill(0), r = y.slice(), j, i, a = alpha == null ? 1 : alpha;
    for (i = 0; i < n; i++) for (j = 0; j < p; j++) r[i] -= Z[i][j] * b[j];
    var cn = []; for (j = 0; j < p; j++) { var s = 0; for (i = 0; i < n; i++) s += Z[i][j] * Z[i][j]; cn.push(s / n); }
    for (var it = 0; it < 1000; it++) {
      var mx = 0;
      for (j = 0; j < p; j++) {
        var rho = 0; for (i = 0; i < n; i++) rho += Z[i][j] * r[i]; rho = rho / n + cn[j] * b[j];
        var nb = Math.sign(rho) * Math.max(Math.abs(rho) - lam * a, 0) / (cn[j] + lam * (1 - a)), d = nb - b[j];
        if (d !== 0) { for (i = 0; i < n; i++) r[i] -= Z[i][j] * d; b[j] = nb; mx = Math.max(mx, Math.abs(d)); }
      }
      if (mx < 1e-8) break;
    }
    return b;
  }
  /** Ridge on standardized Z: minimise (1/2n)‖y − Zβ‖² + (λ/2)‖β‖² → (ZᵀZ/n + λI)β = Zᵀy/n. */
  function ridgeFit(Z, y, lam) { var n = Z.length, G = gram(Z), b = xty(Z, y); for (var i = 0; i < G.length; i++) { for (var j = 0; j < G.length; j++) G[i][j] /= n; G[i][i] += lam; } return solve(G, b.map(function (v) { return v / n; })); }
  function lambdaMax(Z, y) { var n = Z.length, m = 0; for (var j = 0; j < Z[0].length; j++) { var s = 0; for (var i = 0; i < n; i++) s += Z[i][j] * y[i]; m = Math.max(m, Math.abs(s / n)); } return m; }
  function shrinkData(seed, n, p, rho) {
    var r = rng(seed), X = [], y = [], beta = [3, -2, 1.5]; while (beta.length < p) beta.push(0);
    for (var i = 0; i < n; i++) { var z = randn(r), row = []; for (var j = 0; j < p; j++) row.push(Math.sqrt(rho) * z + Math.sqrt(1 - rho) * randn(r)); X.push(row); y.push(dot(row, beta) + 2.5 * randn(r)); }
    return { X: X, y: y, beta: beta };
  }
  /** Path over a log grid of λ with k-fold CV. method: 'lasso' | 'ridge'. */
  function pathCV(X, y, method, nl, k, seed) {
    var n = X.length, st = standardize(X), my = mean(y), yc = y.map(function (v) { return v - my; });
    var lmax = method === 'lasso' ? lambdaMax(st.Z, yc) : lambdaMax(st.Z, yc) * 100, grid = [];
    for (var g = 0; g < nl; g++) grid.push(lmax * Math.pow(10, -3.5 * g / (nl - 1)));
    var path = [], w = null; grid.forEach(function (l) { w = method === 'lasso' ? lassoCD(st.Z, yc, l, w) : ridgeFit(st.Z, yc, l); path.push(w.slice()); });
    var idx = shuffle(n, rng(seed)), err = grid.map(function () { return []; });
    for (var f = 0; f < k; f++) {
      var tri = [], tei = []; idx.forEach(function (ii, j) { (j % k === f ? tei : tri).push(ii); });
      var Xt = tri.map(function (i) { return X[i]; }), sT = standardize(Xt), yt = tri.map(function (i) { return y[i]; }), mt = mean(yt), ytc = yt.map(function (v) { return v - mt; }), ww = null;
      grid.forEach(function (l, gi) {
        ww = method === 'lasso' ? lassoCD(sT.Z, ytc, l, ww) : ridgeFit(sT.Z, ytc, l);
        var e = 0; tei.forEach(function (i) { var pr = mt; for (var j = 0; j < ww.length; j++) pr += ww[j] * (X[i][j] - sT.mu[j]) / sT.s[j]; e += (y[i] - pr) * (y[i] - pr); });
        err[gi].push(e / tei.length);
      });
    }
    var cv = err.map(mean), cvse = err.map(function (e) { return sd(e) / Math.sqrt(k); }), imin = 0;
    cv.forEach(function (v, i) { if (v < cv[imin]) imin = i; });
    var i1 = imin; for (var q = 0; q < grid.length; q++) if (cv[q] <= cv[imin] + cvse[imin]) { i1 = q; break; }
    return { grid: grid, path: path, cv: cv, cvse: cvse, imin: imin, i1se: i1 };
  }
  /** 2-D constrained problem: minimise (β − b)ᵀA(β − b) subject to ‖β‖₁ ≤ s (lasso) or ‖β‖₂ ≤ s (ridge). */
  function quad(A, b, x) { var u = x[0] - b[0], v = x[1] - b[1]; return A[0][0] * u * u + 2 * A[0][1] * u * v + A[1][1] * v * v; }
  function constrained2(A, b, s, kind) {
    if (kind === 'ridge') {
      if (Math.hypot(b[0], b[1]) <= s) return b.slice();
      var lo = 0, hi = 1e6, x = b;
      for (var it = 0; it < 200; it++) { var lam = (lo + hi) / 2, M = [[A[0][0] + lam, A[0][1]], [A[1][0], A[1][1] + lam]], rhs = [A[0][0] * b[0] + A[0][1] * b[1], A[1][0] * b[0] + A[1][1] * b[1]]; x = solve(M, rhs); if (Math.hypot(x[0], x[1]) > s) lo = lam; else hi = lam; }
      return x;
    }
    if (Math.abs(b[0]) + Math.abs(b[1]) <= s) return b.slice();
    var best = null, bv = Infinity, V = [[s, 0], [0, s], [-s, 0], [0, -s]];
    for (var e = 0; e < 4; e++) { // minimise the quadratic along each edge of the diamond
      var P = V[e], Q = V[(e + 1) % 4], d = [Q[0] - P[0], Q[1] - P[1]], w = [P[0] - b[0], P[1] - b[1]];
      var a2 = A[0][0] * d[0] * d[0] + 2 * A[0][1] * d[0] * d[1] + A[1][1] * d[1] * d[1], a1 = A[0][0] * w[0] * d[0] + A[0][1] * (w[0] * d[1] + w[1] * d[0]) + A[1][1] * w[1] * d[1];
      var t = Math.max(0, Math.min(1, -a1 / a2)), x2 = [P[0] + t * d[0], P[1] + t * d[1]], q = quad(A, b, x2);
      if (q < bv - 1e-12) { bv = q; best = x2; }
    }
    if (Math.abs(best[0]) < 1e-9 * s) best[0] = 0; if (Math.abs(best[1]) < 1e-9 * s) best[1] = 0;
    return best;
  }

  // ================================================= beyond linearity ==
  function splineDesign(x, kind, K, a, b) {
    var kn = []; for (var k = 1; k <= K; k++) kn.push(a + (b - a) * k / (K + 1));
    return x.map(function (v) {
      var z = (v - a) / (b - a), row = [1];
      if (kind === 'step') { for (var k2 = 0; k2 < K; k2++) row.push(v >= kn[k2] ? 1 : 0); return row; }
      if (kind === 'cubic') { row.push(z, z * z, z * z * z); kn.forEach(function (q) { var t = Math.max(0, z - (q - a) / (b - a)); row.push(t * t * t); }); return row; }
      if (kind === 'natural') { // ESL (5.4)–(5.5) with boundary knots at the ends of the range
        var all = [0].concat(kn.map(function (q) { return (q - a) / (b - a); })).concat([1]), Kn = all.length;
        var dk = function (k) { var c = function (q) { var t = Math.max(0, z - q); return t * t * t; }; return (c(all[k]) - c(all[Kn - 1])) / (all[Kn - 1] - all[k]); };
        row.push(z); for (var k3 = 0; k3 < Kn - 2; k3++) row.push(dk(k3) - dk(Kn - 2)); return row;
      }
      return row;
    });
  }
  function splineFitPredict(xtr, ytr, xte, kind, K, a, b) { var X = splineDesign(xtr, kind, K, a, b), beta = lsFit(X, ytr, 0, X[0].length); return { pred: predict(splineDesign(xte, kind, K, a, b), beta), df: X[0].length }; }
  /** Penalized cubic regression spline with 30 knots (a smoothing-spline surrogate): penalty λ on the knot coefficients. */
  function pSplineFitPredict(xtr, ytr, xte, df, a, b) {
    var K = 30, X = splineDesign(xtr, 'cubic', K, a, b), G = gram(X), rhs = xty(X, ytr), p = G.length;
    function trS(l) { var M = G.map(function (r, i) { return r.map(function (v, j) { return v + (i === j && i >= 4 ? l : 0) + (i === j ? 1e-10 : 0); }); }); var Mi = inv(M), t = 0; for (var i = 0; i < p; i++) for (var j = 0; j < p; j++) t += Mi[i][j] * G[j][i]; return { t: t, M: M }; }
    var lo = -12, hi = 6; for (var it = 0; it < 60; it++) { var mid = (lo + hi) / 2; if (trS(Math.pow(10, mid)).t > df) lo = mid; else hi = mid; }
    var res = trS(Math.pow(10, (lo + hi) / 2)), beta = solve(res.M, rhs);
    return { pred: predict(splineDesign(xte, 'cubic', K, a, b), beta), df: res.t };
  }
  function wageLike(n, seed) {
    var r = rng(seed), x = [], y = [], f = function (t) { return 1.1 + 2.4 * t - 2.6 * t * t + 0.35 * Math.sin(9 * t); };
    for (var i = 0; i < n; i++) { var t = Math.min(1, Math.max(0, 0.45 + 0.24 * randn(r))); x.push(t); y.push(f(t) + 0.32 * randn(r)); }
    return { x: x, y: y, f: f };
  }

  // =========================================================== trees ==
  function gini(c0, c1) { var n = c0 + c1; if (!n) return 0; var p = c1 / n; return 2 * p * (1 - p); }
  /** Best-first classification tree on 2-D data: returns the sequence of splits, each with the leaf it splits. */
  function growClsTree(X, y, maxSplits, minLeaf) {
    minLeaf = minLeaf || 3;
    var root0 = { idx: X.map(function (_, i) { return i; }), box: [-Infinity, Infinity, -Infinity, Infinity], depth: 0 };
    function stats(node) { var c1 = 0; node.idx.forEach(function (i) { c1 += y[i]; }); node.c1 = c1; node.c0 = node.idx.length - c1; node.pred = c1 * 2 >= node.idx.length ? 1 : 0; }
    function best(node) {
      var bestG = 0, out = null, n = node.idx.length, base = n * gini(node.c0, node.c1);
      for (var j = 0; j < 2; j++) {
        var ord = node.idx.slice().sort(function (a, b) { return X[a][j] - X[b][j]; }), l1 = 0;
        for (var k = 0; k < n - 1; k++) {
          l1 += y[ord[k]]; var nl = k + 1, nr = n - nl;
          if (nl < minLeaf || nr < minLeaf || X[ord[k]][j] === X[ord[k + 1]][j]) continue;
          var gl = nl * gini(nl - l1, l1), r1 = node.c1 - l1, gr = nr * gini(nr - r1, r1), gain = base - gl - gr;
          if (gain > bestG + 1e-12) { bestG = gain; out = { j: j, s: (X[ord[k]][j] + X[ord[k + 1]][j]) / 2, gain: gain }; }
        }
      }
      return out;
    }
    stats(root0); var leaves = [root0], seq = [];
    for (var t = 0; t < maxSplits; t++) {
      var cand = null, cn = null;
      leaves.forEach(function (L) { if (L.split === undefined) L.split = best(L); if (L.split && (!cand || L.split.gain > cand.gain)) { cand = L.split; cn = L; } });
      if (!cand) break;
      var j = cand.j, s = cand.s, lb = cn.box.slice(), rb = cn.box.slice();
      if (j === 0) { lb[1] = s; rb[0] = s; } else { lb[3] = s; rb[2] = s; }
      var L1 = { idx: cn.idx.filter(function (i) { return X[i][j] < s; }), box: lb, depth: cn.depth + 1, parent: cn }, R1 = { idx: cn.idx.filter(function (i) { return X[i][j] >= s; }), box: rb, depth: cn.depth + 1, parent: cn };
      stats(L1); stats(R1); cn.left = L1; cn.right = R1; cn.rule = { j: j, s: s };
      leaves.splice(leaves.indexOf(cn), 1, L1, R1); seq.push({ node: cn, j: j, s: s, gain: cand.gain });
    }
    return { root: root0, seq: seq };
  }
  /** Snapshot of the tree after k splits: leaves with boxes and predictions. */
  function treeAt(T, k) {
    var cut = T.seq.slice(0, k).map(function (s) { return s.node; }), leaves = [];
    (function walk(nd) { if (cut.indexOf(nd) !== -1) { walk(nd.left); walk(nd.right); } else leaves.push(nd); })(T.root);
    return { leaves: leaves, internal: cut };
  }
  function treePredict(T, k, x) { var cut = T.seq.slice(0, k).map(function (s) { return s.node; }), nd = T.root; while (cut.indexOf(nd) !== -1) nd = x[nd.rule.j] < nd.rule.s ? nd.left : nd.right; return nd.pred; }
  function boxData(n, seed) { // class 1 inside an L-shaped region plus label noise
    var r = rng(seed), X = [], y = [];
    for (var i = 0; i < n; i++) { var a = r(), b = r(), inside = (a > 0.55 && b > 0.3) || (a > 0.2 && b > 0.72); X.push([a, b]); y.push(r() < 0.1 ? 1 - inside : +inside); }
    return { X: X, y: y };
  }

  /** Regression tree for ensembles: depth- and leaf-limited, m features tried per split. */
  function regTree(X, y, idx, opt, r) {
    var p = X[0].length;
    function build(ix, depth) {
      var n = ix.length, s = 0, i; for (i = 0; i < n; i++) s += y[ix[i]];
      var node = { v: s / n };
      if (depth >= opt.depth || n < 2 * opt.leaf) return node;
      var feats = []; for (i = 0; i < p; i++) feats.push(i);
      if (opt.m < p) { for (i = p - 1; i > 0; i--) { var k = Math.floor(r() * (i + 1)), t = feats[i]; feats[i] = feats[k]; feats[k] = t; } feats = feats.slice(0, opt.m); }
      var tot2 = 0; for (i = 0; i < n; i++) tot2 += y[ix[i]] * y[ix[i]];
      var best = { sse: tot2 - s * s / n - 1e-12, j: -1 };
      feats.forEach(function (j) {
        var ord = ix.slice().sort(function (a, b) { return X[a][j] - X[b][j]; }), ls = 0, ls2 = 0;
        for (var q = 0; q < n - 1; q++) {
          var yv = y[ord[q]]; ls += yv; ls2 += yv * yv; var nl = q + 1, nr = n - nl;
          if (nl < opt.leaf || nr < opt.leaf || X[ord[q]][j] === X[ord[q + 1]][j]) continue;
          var rs = s - ls, rs2 = tot2 - ls2, sse = (ls2 - ls * ls / nl) + (rs2 - rs * rs / nr);
          if (sse < best.sse) best = { sse: sse, j: j, s: (X[ord[q]][j] + X[ord[q + 1]][j]) / 2 };
        }
      });
      if (best.j < 0) return node;
      node.j = best.j; node.s = best.s;
      node.l = build(ix.filter(function (i2) { return X[i2][best.j] < best.s; }), depth + 1);
      node.r = build(ix.filter(function (i2) { return X[i2][best.j] >= best.s; }), depth + 1);
      return node;
    }
    return build(idx, 0);
  }
  function regTreePredict(t, x) { while (t.j !== undefined) t = x[t.j] < t.s ? t.l : t.r; return t.v; }
  function friedman1(n, seed) { var r = rng(seed), X = [], y = []; for (var i = 0; i < n; i++) { var x = []; for (var j = 0; j < 10; j++) x.push(r()); X.push(x); y.push(10 * Math.sin(Math.PI * x[0] * x[1]) + 20 * (x[2] - 0.5) * (x[2] - 0.5) + 10 * x[3] + 5 * x[4] + randn(r)); } return { X: X, y: y }; }
  /** Test-MSE curves for bagging (m = p), random forest (m) and boosting (depth d, rate λ). */
  function ensembleCurves(opt) {
    var tr0 = friedman1(opt.n || 200, opt.seed || 3), te = friedman1(opt.nt || 500, (opt.seed || 3) + 100), r = rng(opt.seed || 3), n = tr0.X.length, out = { bag: [], rf: [], boost: [] };
    ['bag', 'rf'].forEach(function (kind) {
      var acc = te.X.map(function () { return 0; });
      for (var b = 1; b <= opt.B; b++) {
        var idx = []; for (var i = 0; i < n; i++) idx.push(Math.floor(r() * n));
        var t = regTree(tr0.X, tr0.y, idx, { depth: 30, leaf: 3, m: kind === 'bag' ? 10 : opt.m }, r);
        te.X.forEach(function (x, k) { acc[k] += regTreePredict(t, x); });
        out[kind].push(mse(te.y, acc.map(function (v) { return v / b; })));
      }
    });
    var F = tr0.y.map(function () { return mean(tr0.y); }), G = te.y.map(function () { return mean(tr0.y); }), all = tr0.X.map(function (_, i) { return i; });
    for (var b2 = 1; b2 <= opt.Bboost; b2++) {
      var res = tr0.y.map(function (v, i) { return v - F[i]; }), t2 = regTree(tr0.X, res, all, { depth: opt.d, leaf: 5, m: 10 }, r);
      F = F.map(function (v, i) { return v + opt.lam * regTreePredict(t2, tr0.X[i]); }); G = G.map(function (v, k) { return v + opt.lam * regTreePredict(t2, te.X[k]); });
      out.boost.push(mse(te.y, G));
    }
    var single = regTree(tr0.X, tr0.y, all, { depth: 5, leaf: 5, m: 10 }, r); out.single = mse(te.y, te.X.map(function (x) { return regTreePredict(single, x); }));
    out.noise = 1; return out;
  }

  // ============================================================= SVM ==
  function kern(kind, g, d) {
    if (kind === 'linear') return function (a, b) { return a[0] * b[0] + a[1] * b[1]; };
    if (kind === 'poly') return function (a, b) { return Math.pow(1 + a[0] * b[0] + a[1] * b[1], d || 3); };
    return function (a, b) { var u = a[0] - b[0], v = a[1] - b[1]; return Math.exp(-g * (u * u + v * v)); };
  }
  /** Simplified SMO (Platt, 1998) with labels ±1; C is sklearn's C (cost of a violation). */
  function smo(X, y, C, K, seed, maxPass) {
    var n = X.length, a = new Array(n).fill(0), b = 0, r = rng(seed || 1), Km = X.map(function (xi) { return X.map(function (xj) { return K(xi, xj); }); }), tol = 1e-3, passes = 0, iter = 0;
    function f(i) { var s = b; for (var j = 0; j < n; j++) if (a[j]) s += a[j] * y[j] * Km[j][i]; return s; }
    while (passes < (maxPass || 8) && iter < 400) {
      var changed = 0; iter++;
      for (var i = 0; i < n; i++) {
        var Ei = f(i) - y[i];
        if ((y[i] * Ei < -tol && a[i] < C) || (y[i] * Ei > tol && a[i] > 0)) {
          var j = Math.floor(r() * (n - 1)); if (j >= i) j++;
          var Ej = f(j) - y[j], ai = a[i], aj = a[j], L, H;
          if (y[i] !== y[j]) { L = Math.max(0, aj - ai); H = Math.min(C, C + aj - ai); } else { L = Math.max(0, ai + aj - C); H = Math.min(C, ai + aj); }
          if (L === H) continue;
          var eta = 2 * Km[i][j] - Km[i][i] - Km[j][j]; if (eta >= 0) continue;
          var nj = aj - y[j] * (Ei - Ej) / eta; nj = Math.min(H, Math.max(L, nj)); if (Math.abs(nj - aj) < 1e-6) continue;
          var ni = ai + y[i] * y[j] * (aj - nj);
          var b1 = b - Ei - y[i] * (ni - ai) * Km[i][i] - y[j] * (nj - aj) * Km[i][j], b2 = b - Ej - y[i] * (ni - ai) * Km[i][j] - y[j] * (nj - aj) * Km[j][j];
          a[i] = ni; a[j] = nj; b = (ni > 0 && ni < C) ? b1 : ((nj > 0 && nj < C) ? b2 : (b1 + b2) / 2); changed++;
        }
      }
      passes = changed ? 0 : passes + 1;
    }
    var sv = []; a.forEach(function (v, i) { if (v > 1e-6) sv.push(i); });
    return { alpha: a, b: b, sv: sv, f: function (x) { var s = b; sv.forEach(function (i) { s += a[i] * y[i] * K(X[i], x); }); return s; } };
  }

  // =============================================== networks & descent ==
  /** One-hidden-layer network for binary classification trained by full-batch Adam on cross-entropy. */
  function makeNet(H, seed) { var r = rng(seed || 5), W1 = [], b1 = [], W2 = [], s = 1.2; for (var h = 0; h < H; h++) { W1.push([s * randn(r), s * randn(r)]); b1.push(0.3 * randn(r)); W2.push(randn(r) / Math.sqrt(H)); } return { H: H, W1: W1, b1: b1, W2: W2, b2: 0, m: null, v: null, t: 0 }; }
  function netForward(net, x, act) { var A = [], z = net.b2; for (var h = 0; h < net.H; h++) { var u = net.b1[h] + net.W1[h][0] * x[0] + net.W1[h][1] * x[1], a = act === 'tanh' ? Math.tanh(u) : Math.max(0, u); A.push([u, a]); z += net.W2[h] * a; } return { A: A, p: sigmoid(z) }; }
  function netStep(net, X, y, act, lr, wd) {
    var H = net.H, n = X.length, g = { W1: net.W1.map(function () { return [0, 0]; }), b1: new Array(H).fill(0), W2: new Array(H).fill(0), b2: 0 }, loss = 0;
    X.forEach(function (x, i) {
      var F = netForward(net, x, act), d = F.p - y[i]; loss -= y[i] ? Math.log(Math.max(F.p, 1e-12)) : Math.log(Math.max(1 - F.p, 1e-12));
      g.b2 += d; for (var h = 0; h < H; h++) { g.W2[h] += d * F.A[h][1]; var da = d * net.W2[h] * (act === 'tanh' ? 1 - F.A[h][1] * F.A[h][1] : (F.A[h][0] > 0 ? 1 : 0)); g.b1[h] += da; g.W1[h][0] += da * x[0]; g.W1[h][1] += da * x[1]; }
    });
    var flat = [], grad = [];
    for (var h = 0; h < H; h++) { flat.push(net.W1[h][0], net.W1[h][1], net.b1[h], net.W2[h]); grad.push(g.W1[h][0] / n + wd * net.W1[h][0], g.W1[h][1] / n + wd * net.W1[h][1], g.b1[h] / n, g.W2[h] / n + wd * net.W2[h]); }
    flat.push(net.b2); grad.push(g.b2 / n);
    if (!net.m) { net.m = grad.map(function () { return 0; }); net.v = grad.map(function () { return 0; }); }
    net.t++; var b1c = 1 - Math.pow(0.9, net.t), b2c = 1 - Math.pow(0.999, net.t);
    for (var k = 0; k < flat.length; k++) { net.m[k] = 0.9 * net.m[k] + 0.1 * grad[k]; net.v[k] = 0.999 * net.v[k] + 0.001 * grad[k] * grad[k]; flat[k] -= lr * (net.m[k] / b1c) / (Math.sqrt(net.v[k] / b2c) + 1e-8); }
    for (h = 0; h < H; h++) { net.W1[h][0] = flat[4 * h]; net.W1[h][1] = flat[4 * h + 1]; net.b1[h] = flat[4 * h + 2]; net.W2[h] = flat[4 * h + 3]; }
    net.b2 = flat[4 * H];
    var pen = 0; for (h = 0; h < H; h++) pen += net.W1[h][0] * net.W1[h][0] + net.W1[h][1] * net.W1[h][1] + net.W2[h] * net.W2[h];
    return loss / n + wd * pen / 2;
  }
  function moons(n, seed, noise) { var r = rng(seed), X = [], y = []; for (var i = 0; i < n; i++) { var c = i % 2, t = Math.PI * r(); X.push(c ? [1 - Math.cos(t) + noise * randn(r), 0.5 - Math.sin(t) + noise * randn(r)] : [Math.cos(t) + noise * randn(r), Math.sin(t) + noise * randn(r)]); y.push(c); } return { X: X, y: y }; }

  /** Double descent (Hastie et al., 2022 style): n = 20 Gaussian observations of D = 60 features with βⱼ ∝ j^(−1/2);
      fit least squares on the first p features — minimum-norm when p > n, plus a ridge λ·n if λ > 0.
      Test MSE is exact for an isotropic design: σ² + ‖β̂ − β‖². Returns the median over `reps` training sets. */
  function ddCurve(D, n, reps, seed, sigma, lam) {
    var r = rng(seed), beta = [], j, q; for (j = 0; j < D; j++) beta.push(Math.pow(j + 1, -0.5));
    var nb = Math.sqrt(dot(beta, beta)); beta = beta.map(function (v) { return v / nb; });
    var data = []; for (q = 0; q < reps; q++) { var X = [], y = []; for (var i = 0; i < n; i++) { var x = []; for (j = 0; j < D; j++) x.push(randn(r)); X.push(x); y.push(dot(x, beta) + sigma * randn(r)); } data.push({ X: X, y: y }); }
    var out = [];
    for (var p = 1; p <= D; p++) {
      var errs = data.map(function (d) {
        var Phi = d.X.map(function (x) { return x.slice(0, p); }), b;
        if (p <= n) { var G = gram(Phi); for (var i = 0; i < p; i++) G[i][i] += lam * n + 1e-12; b = solve(G, xty(Phi, d.y)); }
        else { var K = matMul(Phi, tr(Phi)); for (var i2 = 0; i2 < n; i2++) K[i2][i2] += lam * n + 1e-12; var al = solve(K, d.y); b = new Array(p).fill(0); Phi.forEach(function (row, i3) { for (var k = 0; k < p; k++) b[k] += row[k] * al[i3]; }); }
        var e = sigma * sigma; for (var k2 = 0; k2 < D; k2++) { var dd = (k2 < p ? b[k2] : 0) - beta[k2]; e += dd * dd; } return e;
      });
      out.push(median(errs));
    }
    return out;
  }

  // ======================================================= survival ==
  /** Two groups with exponential event times (hazard h0 and h0·HR), exponential censoring at rate c, administrative end at tmax. */
  function survSim(n, h0, HR, c, tmax, seed) {
    var r = rng(seed), out = [];
    for (var i = 0; i < 2 * n; i++) { var g = i < n ? 0 : 1, T = -Math.log(1 - r()) / (h0 * (g ? HR : 1)), C = c > 0 ? -Math.log(1 - r()) / c : Infinity; C = Math.min(C, tmax); out.push({ g: g, t: Math.min(T, C), d: T <= C ? 1 : 0 }); }
    return out;
  }
  function kaplanMeier(data) {
    var d = data.slice().sort(function (a, b) { return a.t - b.t || b.d - a.d; }), atRisk = d.length, S = 1, steps = [{ t: 0, s: 1, r: atRisk }], cens = [], i = 0;
    while (i < d.length) {
      var t = d[i].t, q = 0, c = 0; while (i < d.length && d[i].t === t) { if (d[i].d) q++; else c++; i++; }
      if (q) { S *= (atRisk - q) / atRisk; steps.push({ t: t, s: S, r: atRisk, q: q }); }
      for (var k = 0; k < c; k++) cens.push({ t: t, s: S });
      atRisk -= q + c;
    }
    return { steps: steps, cens: cens, median: (steps.filter(function (s) { return s.s <= 0.5; })[0] || {}).t };
  }
  function logRank(data) {
    var times = data.filter(function (x) { return x.d; }).map(function (x) { return x.t; }).filter(function (t, i, a) { return a.indexOf(t) === i; }).sort(function (a, b) { return a - b; }), O = 0, Ex = 0, V = 0;
    times.forEach(function (t) {
      var r1 = 0, r = 0, q1 = 0, q = 0; data.forEach(function (x) { if (x.t >= t) { r++; if (x.g) r1++; } if (x.t === t && x.d) { q++; if (x.g) q1++; } });
      O += q1; Ex += q * r1 / r; if (r > 1) V += q * (r1 / r) * (1 - r1 / r) * (r - q) / (r - 1);
    });
    var W = (O - Ex) / Math.sqrt(V); return { W: W, p: 2 * (1 - normCdf(Math.abs(W))), O: O, E: Ex };
  }

  // ===================================================== unsupervised ==
  function pca2(P) { var mx = mean(P.map(function (p) { return p[0]; })), my = mean(P.map(function (p) { return p[1]; })), S = cov2(P, [mx, my]), e = eigSym(S), k = e.vals[0] >= e.vals[1] ? 0 : 1; return { mu: [mx, my], S: S, l1: e.vals[k], l2: e.vals[1 - k], v1: [e.vecs[0][k], e.vecs[1][k]] }; }
  function projVar(P, mu, th) { var c = Math.cos(th), s = Math.sin(th), z = P.map(function (p) { return (p[0] - mu[0]) * c + (p[1] - mu[1]) * s; }); return variance(z); }
  function blobs(n, centers, s, seed) { var r = rng(seed), X = []; for (var i = 0; i < n; i++) { var c = centers[i % centers.length]; X.push([c[0] + s * randn(r), c[1] + s * randn(r)]); } return X; }
  function kmeansInit(X, K, seed) { var r = rng(seed); return X.map(function () { return Math.floor(r() * K); }); }
  function centroids(X, lab, K) { var c = []; for (var k = 0; k < K; k++) { var m = [0, 0], n = 0; X.forEach(function (x, i) { if (lab[i] === k) { m[0] += x[0]; m[1] += x[1]; n++; } }); c.push(n ? [m[0] / n, m[1] / n] : X[k % X.length].slice()); } return c; }
  function assign(X, C) { return X.map(function (x) { var b = 0, bd = Infinity; C.forEach(function (c, k) { var d = (x[0] - c[0]) * (x[0] - c[0]) + (x[1] - c[1]) * (x[1] - c[1]); if (d < bd) { bd = d; b = k; } }); return b; }); }
  function wcss(X, lab, C) { var s = 0; X.forEach(function (x, i) { var c = C[lab[i]]; s += (x[0] - c[0]) * (x[0] - c[0]) + (x[1] - c[1]) * (x[1] - c[1]); }); return s; }
  function kmeansRun(X, K, seed) { var lab = kmeansInit(X, K, seed), C, hist = []; for (var it = 0; it < 100; it++) { C = centroids(X, lab, K); hist.push(wcss(X, lab, C)); var nl = assign(X, C), ch = 0; nl.forEach(function (v, i) { if (v !== lab[i]) ch++; }); lab = nl; if (!ch) break; } C = centroids(X, lab, K); return { lab: lab, C: C, w: wcss(X, lab, C), hist: hist }; }
  /** Agglomerative clustering; returns merges [{a, b, h, size}] with cluster ids n, n+1, … for new clusters. */
  function hclustFit(X, link) {
    var n = X.length, D = X.map(function (a) { return X.map(function (b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }); });
    var clusters = {}, merges = []; for (var i = 0; i < n; i++) clusters[i] = [i];
    function cd(A, B) {
      if (link === 'centroid') { var ca = [mean(A.map(function (i2) { return X[i2][0]; })), mean(A.map(function (i2) { return X[i2][1]; }))], cb = [mean(B.map(function (i2) { return X[i2][0]; })), mean(B.map(function (i2) { return X[i2][1]; }))]; return Math.hypot(ca[0] - cb[0], ca[1] - cb[1]); }
      var v = link === 'single' ? Infinity : (link === 'complete' ? -Infinity : 0);
      A.forEach(function (a) { B.forEach(function (b) { var d = D[a][b]; if (link === 'single') v = Math.min(v, d); else if (link === 'complete') v = Math.max(v, d); else v += d; }); });
      return link === 'average' ? v / (A.length * B.length) : v;
    }
    var next = n;
    while (Object.keys(clusters).length > 1) {
      var keys = Object.keys(clusters), best = null;
      for (var p = 0; p < keys.length; p++) for (var q = p + 1; q < keys.length; q++) { var d = cd(clusters[keys[p]], clusters[keys[q]]); if (!best || d < best.h - 1e-12) best = { a: +keys[p], b: +keys[q], h: d }; }
      clusters[next] = clusters[best.a].concat(clusters[best.b]); delete clusters[best.a]; delete clusters[best.b];
      merges.push({ a: best.a, b: best.b, h: best.h, id: next, size: clusters[next].length }); next++;
    }
    return merges;
  }
  function cutTree(merges, n, h) { var parent = []; for (var i = 0; i < n + merges.length; i++) parent.push(i); function find(x) { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; } merges.forEach(function (m) { if (m.h <= h) { parent[find(m.a)] = m.id; parent[find(m.b)] = m.id; } }); var lab = [], map = {}; for (var k = 0; k < n; k++) { var r = find(k); if (map[r] === undefined) map[r] = Object.keys(map).length; lab.push(map[r]); } return lab; }

  // ================================================= multiple testing ==
  function pvalSim(m, pi0, mu, seed) { var r = rng(seed), out = []; for (var i = 0; i < m; i++) { var nul = i < Math.round(m * pi0), z = (nul ? 0 : mu) + randn(r); out.push({ p: 1 - normCdf(z), nul: nul }); } return out; }
  /** Indices rejected by a method: none | bonferroni | holm | bh. */
  function reject(ps, method, a) {
    var m = ps.length, ord = ps.map(function (p, i) { return [p, i]; }).sort(function (x, y) { return x[0] - y[0]; }), rej = [];
    if (method === 'none') ps.forEach(function (p, i) { if (p <= a) rej.push(i); });
    else if (method === 'bonferroni') ps.forEach(function (p, i) { if (p <= a / m) rej.push(i); });
    else if (method === 'holm') { for (var j = 0; j < m; j++) { if (ord[j][0] <= a / (m - j)) rej.push(ord[j][1]); else break; } }
    else if (method === 'bh') { var L = -1; for (var k = 0; k < m; k++) if (ord[k][0] <= a * (k + 1) / m) L = k; for (var q = 0; q <= L; q++) rej.push(ord[q][1]); }
    return rej;
  }
  function fwerNoCorrection(m, a) { return 1 - Math.pow(1 - a, m); }

  var Pure = {
    rng: rng, randn: randn, shuffle: shuffle, linspace: linspace, mean: mean, variance: variance, sd: sd, median: median, erfc: erfc, normCdf: normCdf, normPdf: normPdf, sigmoid: sigmoid,
    solve: solve, inv: inv, gram: gram, xty: xty, lsFit: lsFit, predict: predict, mse: mse, eigSym: eigSym, matMul: matMul, tr: tr, dot: dot,
    slr: slr, smootherBasis: smootherBasis, smootherDf: smootherDf, lambdaForDf: lambdaForDf, smoothApply: smoothApply, biasVar: biasVar, TRUE_F: TRUE_F,
    mixture: mixture, mixSample: mixSample, mixPost: mixPost, bayesError: bayesError, knnProb: knnProb, knnError: knnError,
    logisticFit: logisticFit, logLik: logLik, fitDiscrim: fitDiscrim, gaussSample: gaussSample, gaussLogDens: gaussLogDens,
    rocPoint: rocPoint, rocAuc: rocAuc, empiricalAuc: empiricalAuc,
    legendre: legendre, polyFitPredict: polyFitPredict, autoLike: autoLike, kfoldMSE: kfoldMSE, valsetMSE: valsetMSE, loocvShortcut: loocvShortcut, loocvBrute: loocvBrute,
    alphaHat: alphaHat, portfolioSample: portfolioSample, STATS: STATS, bootReplicates: bootReplicates,
    standardize: standardize, lassoCD: lassoCD, ridgeFit: ridgeFit, lambdaMax: lambdaMax, shrinkData: shrinkData, pathCV: pathCV, constrained2: constrained2,
    splineDesign: splineDesign, splineFitPredict: splineFitPredict, pSplineFitPredict: pSplineFitPredict, wageLike: wageLike,
    gini: gini, growClsTree: growClsTree, treeAt: treeAt, treePredict: treePredict, boxData: boxData, regTree: regTree, regTreePredict: regTreePredict, friedman1: friedman1, ensembleCurves: ensembleCurves,
    kern: kern, smo: smo, makeNet: makeNet, netForward: netForward, netStep: netStep, moons: moons, ddCurve: ddCurve,
    survSim: survSim, kaplanMeier: kaplanMeier, logRank: logRank,
    pca2: pca2, projVar: projVar, blobs: blobs, kmeansInit: kmeansInit, centroids: centroids, assign: assign, wcss: wcss, kmeansRun: kmeansRun, hclustFit: hclustFit, cutTree: cutTree,
    pvalSim: pvalSim, reject: reject, fwerNoCorrection: fwerNoCorrection, cov2: cov2
  };
  if (typeof module !== 'undefined' && module.exports) { module.exports = Pure; return; }
  root.MLPure = Pure;

  // ============================================================ UI kit ==
  var doc = root.document;
  function el(tag, cls, html) { var e = doc.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function fmt(x, d) { if (x == null || isNaN(x)) return '–'; if (!isFinite(x)) return '∞'; var a = Math.abs(x); if (a >= 1e5 || (a > 0 && a < 1e-4)) return x.toExponential(d == null ? 2 : d).replace('e+', 'e'); return x.toFixed(d == null ? 2 : d); }
  function shell(host, title, wide) {
    host.innerHTML = ''; host.id = host.id || ('lab-' + host.getAttribute('data-lab'));
    if (wide !== false) host.classList.add('lab-wide');
    var head = el('div', 'lab-head', '<span class="lab-k">lab</span><span class="lab-t"></span>');
    head.querySelector('.lab-t').textContent = title;
    var rb = el('button', 'lab-reset', 'reset'); rb.type = 'button'; head.appendChild(rb);
    var body = el('div', 'lab-body'), ctl = el('div', 'lab-ctl'), view = el('div', 'lab-view');
    body.appendChild(ctl); body.appendChild(view); host.appendChild(head); host.appendChild(body);
    return { ctl: ctl, view: view, reset: rb };
  }
  function slider(ctl, o, cb) {
    var w = el('label', 'ctl'), top = el('span'), name = el('span'), out = el('output'), inp = el('input');
    name.textContent = o.label; top.appendChild(name); top.appendChild(out); w.appendChild(top);
    inp.type = 'range'; inp.min = o.min; inp.max = o.max; inp.step = o.step || 1; inp.value = o.value; w.appendChild(inp);
    var f = o.fmt || function (v) { return v; };
    function upd() { out.textContent = f(+inp.value); }
    inp.addEventListener('input', function () { upd(); cb(+inp.value); }); upd(); ctl.appendChild(w);
    return { get: function () { return +inp.value; }, set: function (v) { inp.value = v; upd(); }, input: inp };
  }
  function select(ctl, o, cb) {
    var w = el('label', 'ctl'), top = el('span'), s = el('select'); top.textContent = o.label; w.appendChild(top);
    o.options.forEach(function (p) { var op = el('option'); op.value = p[0]; op.textContent = p[1]; s.appendChild(op); });
    s.value = o.value; s.addEventListener('change', function () { cb(s.value); }); w.appendChild(s); ctl.appendChild(w);
    return { get: function () { return s.value; }, set: function (v) { s.value = v; } };
  }
  function check(ctl, o, cb) {
    var w = el('label', 'ctl check'), i = el('input'); i.type = 'checkbox'; i.checked = !!o.value; w.appendChild(i);
    var t = el('span'); t.textContent = o.label; w.appendChild(t);
    i.addEventListener('change', function () { cb(i.checked); }); ctl.appendChild(w);
    return { get: function () { return i.checked; }, set: function (v) { i.checked = v; } };
  }
  function button(ctl, label, cb, primary) { var b = el('button', 'btn' + (primary ? ' primary' : '')); b.type = 'button'; b.textContent = label; b.addEventListener('click', cb); ctl.appendChild(b); return b; }
  function readouts(view, keys) {
    var box = el('div', 'readouts'), map = {};
    keys.forEach(function (k) { var d = el('div', '', '<b>–</b><span></span>'); d.querySelector('span').textContent = k[1]; box.appendChild(d); map[k[0]] = d; });
    view.appendChild(box);
    return function (k, v, cls) { var d = map[k]; if (!d) return; d.querySelector('b').textContent = v; d.className = cls || ''; };
  }
  function note(view, html) { var p = el('p', 'lab-note', html); view.appendChild(p); return p; }
  function svgBox(view, w, h) { var d = el('div', 'lab-svg'); view.appendChild(d); return { el: d, w: w, h: h, draw: function (inner, label) { d.innerHTML = '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="' + esc(label || '') + '">' + inner + '</svg>'; return d.firstChild; } }; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function n1(v) { return (+v).toFixed(1); }
  function T(x, y, s, o) { o = o || {}; return '<text x="' + n1(x) + '" y="' + n1(y) + '" class="chart-lab"' + (o.anchor ? ' text-anchor="' + o.anchor + '"' : '') + ' style="' + (o.fill ? 'fill:' + o.fill + ';' : '') + (o.size ? 'font-size:' + o.size + 'px;' : '') + (o.weight ? 'font-weight:' + o.weight + ';' : '') + '">' + esc(s) + '</text>'; }
  function R(x, y, w, h, fill, o) { o = o || {}; return '<rect x="' + n1(x) + '" y="' + n1(y) + '" width="' + n1(Math.max(0, w)) + '" height="' + n1(Math.max(0, h)) + '" rx="' + (o.rx || 0) + '" style="fill:' + fill + ';' + (o.op != null ? 'opacity:' + o.op + ';' : '') + (o.stroke ? 'stroke:' + o.stroke + ';stroke-width:' + (o.sw || 1) + ';' : '') + (o.dash ? 'stroke-dasharray:' + o.dash + ';' : '') + '"/>'; }
  function L(x1, y1, x2, y2, col, o) { o = o || {}; return '<line x1="' + n1(x1) + '" y1="' + n1(y1) + '" x2="' + n1(x2) + '" y2="' + n1(y2) + '" style="stroke:' + col + ';stroke-width:' + (o.w || 1) + ';' + (o.dash ? 'stroke-dasharray:' + o.dash + ';' : '') + (o.op != null ? 'opacity:' + o.op + ';' : '') + 'stroke-linecap:round;"/>'; }
  function P(d, col, o) { o = o || {}; return '<path d="' + d + '" style="fill:' + (o.fill || 'none') + ';stroke:' + col + ';stroke-width:' + (o.w || 1.5) + ';' + (o.op != null ? 'opacity:' + o.op + ';' : '') + (o.fop != null ? 'fill-opacity:' + o.fop + ';' : '') + (o.dash ? 'stroke-dasharray:' + o.dash + ';' : '') + 'stroke-linejoin:round;stroke-linecap:round;"/>'; }
  function C(x, y, r, fill, o) { o = o || {}; return '<circle cx="' + n1(x) + '" cy="' + n1(y) + '" r="' + r + '" style="fill:' + fill + ';' + (o.op != null ? 'opacity:' + o.op + ';' : '') + (o.stroke ? 'stroke:' + o.stroke + ';stroke-width:' + (o.sw || 1) + ';' : '') + '"' + (o.attr || '') + '/>'; }
  function niceTicks(a, b, n) { var span = b - a, step = Math.pow(10, Math.floor(Math.log10(span / (n || 5)))), err = span / (n || 5) / step; if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2; var t = [], v = Math.ceil(a / step - 1e-9) * step; for (; v <= b + 1e-9 * step; v += step) t.push(Math.abs(v) < step * 1e-9 ? 0 : v); return t; }
  /** A plotting frame: scales, axes and labels in a sub-rectangle of an SVG. */
  function frame(x0, y0, w, h, xr, yr, o) {
    o = o || {};
    var lx = o.logx, ly = o.logy, tx = function (v) { return lx ? Math.log10(v) : v; }, ty = function (v) { return ly ? Math.log10(v) : v; };
    var X = function (v) { return x0 + w * (tx(v) - tx(xr[0])) / (tx(xr[1]) - tx(xr[0])); }, Y = function (v) { return y0 + h - h * (ty(v) - ty(yr[0])) / (ty(yr[1]) - ty(yr[0])); };
    function axes() {
      var s = L(x0, y0 + h, x0 + w, y0 + h, 'var(--rule-2)') + L(x0, y0, x0, y0 + h, 'var(--rule-2)');
      var xt = o.xt || (lx ? logTicks(xr) : niceTicks(xr[0], xr[1], o.nx || 5)), yt = o.yt || (ly ? logTicks(yr) : niceTicks(yr[0], yr[1], o.ny || 4));
      xt.forEach(function (v) { var px = X(v); if (px < x0 - 0.5 || px > x0 + w + 0.5) return; s += L(px, y0 + h, px, y0 + h + 3, 'var(--rule-2)') + T(px, y0 + h + 13, o.xf ? o.xf(v) : tickFmt(v), { anchor: 'middle', size: 9 }); if (o.grid) s += L(px, y0, px, y0 + h, 'var(--rule)', { dash: '2 3' }); });
      yt.forEach(function (v) { var py = Y(v); if (py < y0 - 0.5 || py > y0 + h + 0.5) return; s += L(x0 - 3, py, x0, py, 'var(--rule-2)') + T(x0 - 5, py + 3, o.yf ? o.yf(v) : tickFmt(v), { anchor: 'end', size: 9 }); if (o.grid) s += L(x0, py, x0 + w, py, 'var(--rule)', { dash: '2 3' }); });
      if (o.xl) s += T(x0 + w, y0 + h + 25, o.xl, { anchor: 'end', size: 9.5 });
      if (o.yl) s += T(x0 + 4, y0 - 4, o.yl, { size: 9.5 });
      return s;
    }
    return { X: X, Y: Y, axes: axes, x0: x0, y0: y0, w: w, h: h, inv: function (px, py) { return [xr[0] + (px - x0) / w * (xr[1] - xr[0]), yr[0] + (y0 + h - py) / h * (yr[1] - yr[0])]; } };
  }
  function logTicks(r) { var t = [], a = Math.floor(Math.log10(r[0])), b = Math.ceil(Math.log10(r[1])); for (var e = a; e <= b; e++) [1, 2, 5].forEach(function (m) { var v = m * Math.pow(10, e); if (v >= r[0] * 0.999 && v <= r[1] * 1.001) t.push(v); }); return t.length > 7 ? t.filter(function (v) { return /^1/.test(String(v)) || v === r[0]; }) : t; }
  function tickFmt(v) { var a = Math.abs(v); if (a >= 1000) return (v / 1000).toFixed(a % 1000 ? 1 : 0) + 'k'; if (a >= 10 || v === 0) return String(Math.round(v * 100) / 100); if (a >= 1) return String(+v.toFixed(2)); return String(+v.toPrecision(2)); }
  function line(xs, ys, F) { var d = ''; for (var i = 0; i < xs.length; i++) { if (!isFinite(ys[i])) continue; d += (d ? 'L' : 'M') + n1(F.X(xs[i])) + ',' + n1(F.Y(ys[i])); } return d; }
  function stepPath(pts, F) { var d = 'M' + n1(F.X(pts[0][0])) + ',' + n1(F.Y(pts[0][1])); for (var i = 1; i < pts.length; i++) d += 'H' + n1(F.X(pts[i][0])) + 'V' + n1(F.Y(pts[i][1])); return d; }
  /** Marching squares for the zero level of fn over a grid: returns an SVG path of segments. */
  function contour0(fn, F, xr, yr, nx, ny) {
    var gx = [], gy = [], V = [], i, j;
    for (i = 0; i <= nx; i++) gx.push(xr[0] + (xr[1] - xr[0]) * i / nx);
    for (j = 0; j <= ny; j++) gy.push(yr[0] + (yr[1] - yr[0]) * j / ny);
    for (j = 0; j <= ny; j++) { var row = []; for (i = 0; i <= nx; i++) row.push(fn([gx[i], gy[j]])); V.push(row); }
    var d = '';
    function ip(a, b, va, vb) { var t = va / (va - vb); return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; }
    for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) {
      var p = [[gx[i], gy[j]], [gx[i + 1], gy[j]], [gx[i + 1], gy[j + 1]], [gx[i], gy[j + 1]]], v = [V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]], pts = [];
      for (var e = 0; e < 4; e++) { var a = v[e], b = v[(e + 1) % 4]; if ((a < 0) !== (b < 0)) pts.push(ip(p[e], p[(e + 1) % 4], a, b)); }
      for (var k = 0; k + 1 < pts.length; k += 2) d += 'M' + n1(F.X(pts[k][0])) + ',' + n1(F.Y(pts[k][1])) + 'L' + n1(F.X(pts[k + 1][0])) + ',' + n1(F.Y(pts[k + 1][1]));
    }
    return d;
  }
  /** Shaded decision regions: fn returns a probability-like value in [0, 1]. */
  function regions(fn, F, xr, yr, nx, ny, c0, c1) {
    var s = '', dx = (xr[1] - xr[0]) / nx, dy = (yr[1] - yr[0]) / ny;
    for (var j = 0; j < ny; j++) for (var i = 0; i < nx; i++) {
      var x = [xr[0] + (i + 0.5) * dx, yr[0] + (j + 0.5) * dy], p = fn(x), x0 = F.X(xr[0] + i * dx), x1 = F.X(xr[0] + (i + 1) * dx), y0 = F.Y(yr[0] + (j + 1) * dy), y1 = F.Y(yr[0] + j * dy);
      // opaque mixes, slightly overlapped: no seams between cells
      s += '<rect x="' + n1(x0 - 0.3) + '" y="' + n1(y0 - 0.3) + '" width="' + n1(x1 - x0 + 0.6) + '" height="' + n1(y1 - y0 + 0.6) + '" style="fill:color-mix(in oklab, ' + (p > 0.5 ? c1 : c0) + ' ' + (5 + 22 * Math.min(1, Math.abs(p - 0.5) * 2)).toFixed(0) + '%, var(--surface))"/>';
    }
    return '<g>' + s + '</g>';
  }
  function svgPoint(svg, e) { var r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal; return [(e.clientX - r.left) / r.width * vb.width, (e.clientY - r.top) / r.height * vb.height]; }
  var CL = ['var(--c1)', 'var(--c5)', 'var(--c2)', 'var(--c4)', 'var(--c6)', 'var(--c3)', 'var(--acc)', 'var(--ink-2)'];
  function legend(x, y, items, gap) { var s = ''; items.forEach(function (it, i) { var xx = x + i * (gap || 96); s += (it[2] === 'dot' ? C(xx + 4, y - 3, 3.5, it[0]) : L(xx, y - 3, xx + 12, y - 3, it[0], { w: 2, dash: it[2] === 'dash' ? '4 3' : null })) + T(xx + 16, y, it[1], { size: 9.5 }); }); return s; }
  root.MLKit = { el: el, fmt: fmt, shell: shell, slider: slider, select: select, check: check, button: button, readouts: readouts, note: note, svgBox: svgBox, T: T, R: R, L: L, P: P, C: C, frame: frame, line: line, stepPath: stepPath, contour0: contour0, regions: regions, legend: legend, esc: esc, CL: CL };

  var LABS = {};
  function debounce(f, ms) { var t = null; return function () { var a = arguments; clearTimeout(t); t = setTimeout(function () { f.apply(null, a); }, ms); }; }

  // ------------------------------------------------------------ bias–variance (ch 2)
  LABS.biasvar = function (host) {
    var ui = shell(host, 'Flexibility & the U-shaped test curve'), st = { f: 'smooth', sigma: 0.5, df: 6, seed: 3 };
    var sf = select(ui.ctl, { label: 'true f', options: [['near', 'nearly linear'], ['smooth', 'smooth curve'], ['wiggly', 'wiggly']], value: st.f }, function (v) { st.f = v; recompute(); });
    var ss = slider(ui.ctl, { label: 'noise σ', min: 0.1, max: 1.5, step: 0.05, value: st.sigma, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.sigma = v; recompute(); });
    var sd2 = slider(ui.ctl, { label: 'flexibility (degrees of freedom)', min: 0, max: 100, value: 40, fmt: function (v) { return dfOf(v).toFixed(1); } }, function (v) { st.df = dfOf(v); draw(); });
    button(ui.ctl, 'new training sample', function () { st.seed++; draw(); });
    function dfOf(v) { return 2.05 * Math.pow(45 / 2.05, v / 100); }
    var ro = readouts(ui.view, [['df', 'degrees of freedom'], ['tr', 'training MSE (this sample)'], ['te', 'expected test MSE'], ['b2', 'bias²'], ['va', 'variance']]);
    var box = svgBox(ui.view, 560, 256), nt = note(ui.view, ''), n = 50, xs = linspace(0, 1, n), curves = null;
    function recompute() { var f = TRUE_F[st.f], fv = xs.map(f), grid = []; for (var g = 0; g <= 40; g++) grid.push(dfOf(g * 2.5)); curves = { grid: grid, r: grid.map(function (d) { return biasVar(fv, st.sigma, d); }) }; draw(); }
    function draw() {
      var f = TRUE_F[st.f], fv = xs.map(f), r = rng(st.seed), y = fv.map(function (v) { return v + st.sigma * randn(r); }), E = smootherBasis(n), lam = lambdaForDf(E, st.df), fit = smoothApply(E, lam, y), bv = biasVar(fv, st.sigma, st.df);
      var trm = mse(y, fit), yr = [Math.min.apply(null, y) - 0.3, Math.max.apply(null, y) + 0.3];
      var A = frame(30, 14, 230, 190, [0, 1], yr, { xl: 'X', yl: 'Y' }), out = A.axes();
      y.forEach(function (v, i) { out += C(A.X(xs[i]), A.Y(v), 2.6, 'var(--ink-3)', { op: 0.65 }); });
      out += P(line(xs, fv, A), 'var(--ink-2)', { w: 1.3, dash: '4 3' }) + P(line(xs, fit, A), 'var(--acc)', { w: 2.2 });
      var mx = 0; curves.r.forEach(function (q) { mx = Math.max(mx, q.test, q.train); });
      var B = frame(320, 14, 225, 190, [2, 46], [0, mx * 1.08], { logx: true, xt: [2, 5, 10, 20, 40], xl: 'flexibility (df, log scale)', yl: 'error' }), o2 = B.axes();
      var g = curves.grid, pick = function (k) { return curves.r.map(function (q) { return q[k]; }); };
      o2 += L(B.X(2), B.Y(st.sigma * st.sigma), B.X(46), B.Y(st.sigma * st.sigma), 'var(--ink-3)', { dash: '2 3' }) + T(B.X(46), B.Y(st.sigma * st.sigma) - 3, 'Var(ε)', { anchor: 'end', size: 9 });
      o2 += P(line(g, pick('bias2'), B), 'var(--c4)', { w: 1.4 }) + P(line(g, pick('variance'), B), 'var(--c2)', { w: 1.4 }) + P(line(g, pick('train'), B), 'var(--c1)', { w: 1.8 }) + P(line(g, pick('test'), B), 'var(--acc)', { w: 2.4 });
      o2 += L(B.X(st.df), 14, B.X(st.df), 204, 'var(--ink-2)', { dash: '3 2' }) + C(B.X(st.df), B.Y(bv.test), 4, 'var(--acc)');
      out += o2 + legend(32, 252, [['var(--ink-2)', 'true f', 'dash'], ['var(--acc)', 'f̂ / test'], ['var(--c1)', 'train'], ['var(--c4)', 'bias²'], ['var(--c2)', 'variance']], 100);
      box.draw(out, 'Fit and error curves');
      ro('df', st.df.toFixed(1)); ro('tr', fmt(trm, 3)); ro('te', fmt(bv.test, 3)); ro('b2', fmt(bv.bias2, 4)); ro('va', fmt(bv.variance, 4));
      var best = curves.r.reduce(function (a, b) { return b.test < a.test ? b : a; });
      nt.innerHTML = 'The smoother is a <b>linear smoother</b> ŷ = S<sub>λ</sub>y (a discrete smoothing spline), so bias² and variance are computed exactly rather than simulated. Training error (blue) falls all the way to zero as df → n; expected test error (accent) bottoms out near <b>df ≈ ' + best.df.toFixed(1) + '</b> at ' + fmt(best.test, 3) + ' and never goes below Var(ε) = ' + fmt(st.sigma * st.sigma, 3) + '. Try the nearly linear f: the minimum moves left, because extra flexibility buys almost no bias reduction.';
    }
    ui.reset.addEventListener('click', function () { st = { f: 'smooth', sigma: 0.5, df: dfOf(40), seed: 3 }; sf.set('smooth'); ss.set(0.5); sd2.set(40); recompute(); });
    st.df = dfOf(40); recompute();
  };

  // ------------------------------------------------------------ KNN (ch 2)
  LABS.knn = function (host) {
    var ui = shell(host, 'KNN boundary vs the Bayes boundary'), M = mixture(7), st = { k: 10, n: 200, seed: 1, bayes: true };
    var sk = slider(ui.ctl, { label: 'K (neighbours)', min: 1, max: 100, value: st.k }, function (v) { st.k = v; drawSoon(); });
    var sn = select(ui.ctl, { label: 'training points', options: [[100, '100'], [200, '200'], [400, '400']], value: st.n }, function (v) { st.n = +v; resample(); });
    var sb = check(ui.ctl, { label: 'show Bayes boundary', value: st.bayes }, function (v) { st.bayes = v; draw(); });
    button(ui.ctl, 'new training sample', function () { st.seed++; resample(); });
    var ro = readouts(ui.view, [['tr', 'training error'], ['te', 'test error'], ['be', 'Bayes error rate'], ['fl', '1/K']]);
    var box = svgBox(ui.view, 560, 300), nt = note(ui.view, ''), tr0, te, curve, be = bayesError(M, 6000, 99), xr = [-3.2, 3.6], yr = [-3, 3.3];
    function resample() { tr0 = mixSample(M, st.n, st.seed); te = mixSample(M, 1200, 500 + st.seed); curve = [1, 3, 5, 9, 15, 25, 45, 75, 99].map(function (k) { return [k, knnError(tr0.X, tr0.y, tr0, k), knnError(tr0.X, tr0.y, te, k)]; }); draw(); }
    var drawSoon = debounce(function () { draw(); }, 30);
    function draw() {
      var A = frame(14, 10, 300, 270, xr, yr, { xt: [], yt: [] }), out = '';
      out += regions(function (x) { return knnProb(tr0.X, tr0.y, x, st.k); }, A, xr, yr, 46, 42, 'var(--c1)', 'var(--c5)');
      tr0.X.forEach(function (x, i) { if (x[0] < xr[0] || x[0] > xr[1] || x[1] < yr[0] || x[1] > yr[1]) return; out += C(A.X(x[0]), A.Y(x[1]), 2.4, tr0.y[i] ? 'var(--c5)' : 'var(--c1)', { stroke: 'var(--surface)', sw: 0.6 }); });
      out += P(contour0(function (x) { return knnProb(tr0.X, tr0.y, x, st.k) - 0.5 + 1e-9; }, A, xr, yr, 46, 42), 'var(--ink)', { w: 1.6 });
      if (st.bayes) out += P(contour0(function (x) { return mixPost(M, x) - 0.5; }, A, xr, yr, 60, 56), 'var(--acc)', { w: 1.6, dash: '5 4' });
      out += R(14, 10, 300, 270, 'none', { stroke: 'var(--rule-2)' });
      var B = frame(360, 18, 185, 230, [0.01, 1], [0, 0.42], { logx: true, xt: [0.01, 0.1, 1], xf: function (v) { return v === 1 ? '1' : String(v); }, xl: '1/K (flexibility, log)', yl: 'error rate' }), o2 = B.axes();
      o2 += L(B.X(0.01), B.Y(be), B.X(1), B.Y(be), 'var(--acc)', { dash: '4 3' }) + T(B.X(0.012), B.Y(be) - 4, 'Bayes ' + be.toFixed(3), { size: 9, fill: 'var(--acc)' });
      o2 += P(line(curve.map(function (c) { return 1 / c[0]; }), curve.map(function (c) { return c[1]; }), B), 'var(--c1)', { w: 1.6 }) + P(line(curve.map(function (c) { return 1 / c[0]; }), curve.map(function (c) { return c[2]; }), B), 'var(--ink)', { w: 2 });
      o2 += L(B.X(1 / st.k), 18, B.X(1 / st.k), 248, 'var(--ink-3)', { dash: '3 2' });
      out += o2 + legend(360, 294, [['var(--c1)', 'train'], ['var(--ink)', 'test']], 70);
      box.draw(out, 'KNN decision regions');
      var e1 = knnError(tr0.X, tr0.y, tr0, st.k), e2 = knnError(tr0.X, tr0.y, te, st.k);
      ro('tr', e1.toFixed(3)); ro('te', e2.toFixed(3), e2 < be + 0.03 ? 'good' : ''); ro('be', be.toFixed(3)); ro('fl', (1 / st.k).toFixed(3));
      nt.innerHTML = 'Solid line: the KNN boundary (K = ' + st.k + '); dashed: the <b>Bayes boundary</b>, computable here because the two classes are known Gaussian mixtures. K = 1 has zero training error but a jagged boundary and high test error; K = 100 is nearly linear and biased. The test-error curve is U-shaped in 1/K, with its bottom close to — never below — the Bayes error.';
    }
    ui.reset.addEventListener('click', function () { st = { k: 10, n: 200, seed: 1, bayes: true }; sk.set(10); sn.set(200); sb.set(true); resample(); });
    resample();
  };

  // ------------------------------------------------------------ least squares & leverage (ch 3)
  LABS.ols = function (host) {
    var ui = shell(host, 'Drag a point: leverage & influence'), base, pt = [9.2, 3.5], seed = 4;
    function gen() { var r = rng(seed); base = []; for (var i = 0; i < 24; i++) { var x = 1 + 6 * r(); base.push([x, 1.2 + 0.8 * x + 0.9 * randn(r)]); } }
    var ro = readouts(ui.view, [['b1', 'slope with · without'], ['r2', 'R²'], ['h', 'leverage h (avg ' + (2 / 25).toFixed(2) + ')'], ['t', 'studentized residual'], ['d', 'Cook’s distance']]);
    var box = svgBox(ui.view, 560, 280), nt = note(ui.view, ''), dragging = false, A = frame(40, 12, 500, 236, [0, 11], [-1, 12], { xl: 'X', yl: 'Y' });
    button(ui.ctl, 'high leverage, on the line', function () { pt = [10.2, 1.2 + 0.8 * 10.2]; draw(); });
    button(ui.ctl, 'outlier, average X', function () { pt = [4, 10]; draw(); });
    button(ui.ctl, 'high leverage + outlier', function () { pt = [10.2, 1.5]; draw(); });
    button(ui.ctl, 'new data', function () { seed++; gen(); draw(); });
    note(ui.ctl, 'Or drag the <b>red point</b> anywhere on the plot.');
    function draw() {
      var xs = base.map(function (p) { return p[0]; }).concat([pt[0]]), ys = base.map(function (p) { return p[1]; }).concat([pt[1]]), f = slr(xs, ys), g = slr(xs.slice(0, -1), ys.slice(0, -1)), k = xs.length - 1;
      var out = A.axes();
      out += L(A.X(0), A.Y(g.b0), A.X(11), A.Y(g.b0 + 11 * g.b1), 'var(--ink-3)', { dash: '5 4', w: 1.4 });
      out += L(A.X(0), A.Y(f.b0), A.X(11), A.Y(f.b0 + 11 * f.b1), 'var(--acc)', { w: 2.2 });
      base.forEach(function (p, i) { out += L(A.X(p[0]), A.Y(p[1]), A.X(p[0]), A.Y(f.b0 + f.b1 * p[0]), 'var(--rule-2)') + C(A.X(p[0]), A.Y(p[1]), 3.2, 'var(--c1)', { op: 0.85 }); });
      out += C(A.X(pt[0]), A.Y(pt[1]), 7, 'var(--c5)', { stroke: 'var(--surface)', sw: 2, attr: ' class="drag" style="cursor:grab"' });
      out += legend(46, 274, [['var(--acc)', 'fit with the red point'], ['var(--ink-3)', 'fit without it', 'dash']], 160);
      var svg = box.draw(out, 'Least-squares fit with one movable point');
      ro('b1', f.b1.toFixed(2) + ' · ' + g.b1.toFixed(2)); ro('r2', f.r2.toFixed(3)); ro('h', f.lev[k].toFixed(3), f.lev[k] > 3 * 2 / 25 ? 'bad' : ''); ro('t', f.stud[k].toFixed(2), Math.abs(f.stud[k]) > 3 ? 'bad' : ''); ro('d', f.cook[k].toFixed(2), f.cook[k] > 1 ? 'bad' : '');
      var hl = f.lev[k] > 3 * 2 / 25, ol = Math.abs(f.stud[k]) > 3, inf = f.cook[k] > 1;
      nt.innerHTML = 'This point is ' + (hl ? '<b>high-leverage</b>' : 'not high-leverage') + ', ' + (ol ? '<b>an outlier</b>' : 'not an outlier') + ' and ' + (inf ? '<b>influential</b> (Cook’s D > 1): removing it changes the slope from ' + f.b1.toFixed(2) + ' to ' + g.b1.toFixed(2) : 'not influential') + '. Leverage depends only on X; a high-leverage point on the line does no harm — it even shrinks the standard error. Influence needs both an unusual X and a large residual.';
      void svg;
    }
    var moveSoon = null;
    function move(e) { var svg = box.el.querySelector('svg'); if (!svg) return; var p = svgPoint(svg, e), q = A.inv(p[0], p[1]); pt = [Math.max(0.1, Math.min(10.9, q[0])), Math.max(-0.9, Math.min(11.9, q[1]))]; if (!moveSoon) moveSoon = requestAnimationFrame(function () { moveSoon = null; draw(); }); }
    box.el.addEventListener('pointerdown', function (e) { dragging = true; try { box.el.setPointerCapture(e.pointerId); } catch (x) {} move(e); e.preventDefault(); });
    box.el.addEventListener('pointermove', function (e) { if (dragging) move(e); });
    box.el.addEventListener('pointerup', function () { dragging = false; });
    box.el.addEventListener('pointercancel', function () { dragging = false; });
    ui.reset.addEventListener('click', function () { seed = 4; gen(); pt = [9.2, 3.5]; draw(); });
    gen(); draw();
  };

  // ------------------------------------------------------------ logistic (ch 4)
  LABS.logistic = function (host) {
    var ui = shell(host, 'Logistic curve & likelihood'), r = rng(12), X = [], y = [], st = { b0: -7, b1: 0.004, lin: true };
    for (var i = 0; i < 1500; i++) { var x = Math.max(0, 835 + 480 * randn(r)); X.push([1, x]); y.push(r() < sigmoid(-10.65 + 0.0055 * x) ? 1 : 0); }
    var mle = logisticFit(X, y), lmax = logLik(X, y, mle), lin = lsFit(X, y, 0, 2), jit = X.map(function () { return r(); });
    var s0 = slider(ui.ctl, { label: 'β₀ (intercept)', min: -16, max: -3, step: 0.05, value: st.b0, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.b0 = v; draw(); });
    var s1 = slider(ui.ctl, { label: 'β₁ (per $ of balance)', min: 0, max: 0.012, step: 0.0001, value: st.b1, fmt: function (v) { return v.toFixed(4); } }, function (v) { st.b1 = v; draw(); });
    var cl = check(ui.ctl, { label: 'show the linear-regression fit', value: st.lin }, function (v) { st.lin = v; draw(); });
    var fitBtn = button(ui.ctl, 'fit by Newton’s method', function () { newton(); }, true);
    var ro = readouts(ui.view, [['ll', 'log-likelihood ℓ(β)'], ['gap', 'ℓ(β̂) − ℓ(β)'], ['p2', 'Pr(default | $2000)'], ['ev', 'defaults in data']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function newton() {
      var b = [st.b0, st.b1], k = 0; fitBtn.disabled = true;
      (function stepOnce() {
        var H = [[0, 0], [0, 0]], g = [0, 0]; X.forEach(function (x, i2) { var p = sigmoid(b[0] + b[1] * x[1]), w = p * (1 - p); g[0] += y[i2] - p; g[1] += (y[i2] - p) * x[1]; H[0][0] += w; H[0][1] += w * x[1]; H[1][1] += w * x[1] * x[1]; });
        H[1][0] = H[0][1]; var d = solve(H, g); b = [b[0] + d[0], b[1] + d[1]]; st.b0 = b[0]; st.b1 = b[1]; s0.set(Math.max(-16, Math.min(-3, b[0]))); s1.set(Math.max(0, Math.min(0.012, b[1]))); draw(k + 1); k++;
        if (k < 8 && Math.abs(d[0]) > 1e-6) setTimeout(stepOnce, 380); else fitBtn.disabled = false;
      })();
    }
    function draw(iter) {
      var b = [st.b0, st.b1], ll = logLik(X, y, b), A = frame(40, 12, 500, 196, [0, 2800], [-0.25, 1.1], { xl: 'balance ($)', yl: 'Pr(default = yes | balance)', yt: [0, 0.25, 0.5, 0.75, 1] }), out = A.axes();
      out += L(A.X(0), A.Y(0), A.X(2800), A.Y(0), 'var(--rule-2)', { dash: '2 3' }) + L(A.X(0), A.Y(1), A.X(2800), A.Y(1), 'var(--rule-2)', { dash: '2 3' });
      X.forEach(function (x, i2) { if (i2 % 2 && !y[i2]) return; out += C(A.X(x[1]), A.Y(y[i2] ? 1 - 0.04 * jit[i2] : 0.04 * jit[i2]), 1.6, y[i2] ? 'var(--c5)' : 'var(--c1)', { op: 0.35 }); });
      var gx = linspace(0, 2800, 120);
      if (st.lin) out += P(line(gx, gx.map(function (v) { return lin[0] + lin[1] * v; }), A), 'var(--c4)', { w: 1.6, dash: '5 3' });
      out += P(line(gx, gx.map(function (v) { return sigmoid(b[0] + b[1] * v); }), A), 'var(--acc)', { w: 2.4 });
      out += legend(46, 244, [['var(--acc)', 'logistic p(X)'], ['var(--c4)', 'least-squares line', 'dash'], ['var(--c5)', 'defaulted', 'dot'], ['var(--c1)', 'did not', 'dot']], 128);
      box.draw(out, 'Logistic regression on simulated card balances');
      ro('ll', ll.toFixed(1)); ro('gap', fmt(lmax - ll, 2), lmax - ll < 0.01 ? 'good' : ''); ro('p2', sigmoid(b[0] + b[1] * 2000).toFixed(3)); ro('ev', y.reduce(function (a, c) { return a + c; }, 0) + ' / ' + y.length);
      nt.innerHTML = (iter ? '<b>Newton step ' + iter + '.</b> ' : '') + 'The MLE is β̂₀ = ' + mle[0].toFixed(2) + ', β̂₁ = ' + mle[1].toFixed(5) + ' (data simulated from ISLP’s fitted Default model, −10.65 and 0.0055). Newton’s method (iteratively reweighted least squares) reaches it in about six steps from almost anywhere. The straight line fitted by least squares predicts <b>negative probabilities</b> for small balances — the reason to model the log-odds instead.';
    }
    ui.reset.addEventListener('click', function () { st = { b0: -7, b1: 0.004, lin: true }; s0.set(-7); s1.set(0.004); cl.set(true); draw(); });
    draw();
  };

  // ------------------------------------------------------------ LDA / QDA (ch 4)
  LABS.discrim = function (host) {
    var ui = shell(host, 'LDA vs QDA vs the Bayes boundary'), st = { sc: 'unequal', n: 50, seed: 2 };
    var SC = { equal: { mu: [[-1, -0.4], [1, 0.6]], S: [[[1, 0.5], [0.5, 1]], [[1, 0.5], [0.5, 1]]] }, unequal: { mu: [[-1, -0.4], [1, 0.6]], S: [[[1, 0.5], [0.5, 1]], [[1.6, -0.7], [-0.7, 0.9]]] } };
    var ss = select(ui.ctl, { label: 'scenario', options: [['equal', 'shared covariance (LDA’s assumption)'], ['unequal', 'different covariances']], value: st.sc }, function (v) { st.sc = v; draw(); });
    var sn = slider(ui.ctl, { label: 'training points per class', min: 10, max: 300, step: 5, value: st.n }, function (v) { st.n = v; draw(); });
    button(ui.ctl, 'new training sample', function () { st.seed++; draw(); });
    var ro = readouts(ui.view, [['be', 'Bayes error'], ['le', 'LDA test error'], ['qe', 'QDA test error']]);
    var box = svgBox(ui.view, 560, 290), nt = note(ui.view, ''), xr = [-4.2, 4.4], yr = [-3.4, 3.6];
    function draw() {
      var S = SC[st.sc], r = rng(st.seed), X = [], y = [];
      [0, 1].forEach(function (c) { gaussSample(S.mu[c], S.S[c], st.n, r).forEach(function (x) { X.push(x); y.push(c); }); });
      var fit = fitDiscrim(X, y), bayes = function (x) { return gaussLogDens(x, S.mu[1], S.S[1]) - gaussLogDens(x, S.mu[0], S.S[0]); };
      var rt = rng(777), te = [], ty = []; [0, 1].forEach(function (c) { gaussSample(S.mu[c], S.S[c], 2500, rt).forEach(function (x) { te.push(x); ty.push(c); }); });
      var er = function (f) { var e = 0; te.forEach(function (x, i) { if ((f(x) > 0 ? 1 : 0) !== ty[i]) e++; }); return e / te.length; };
      var A = frame(14, 10, 360, 260, xr, yr, { xt: [], yt: [] }), out = '';
      out += regions(function (x) { return sigmoid(bayes(x)); }, A, xr, yr, 40, 30, 'var(--c1)', 'var(--c5)');
      X.forEach(function (x, i) { if (x[0] < xr[0] || x[0] > xr[1] || x[1] < yr[0] || x[1] > yr[1]) return; out += C(A.X(x[0]), A.Y(x[1]), 2.3, y[i] ? 'var(--c5)' : 'var(--c1)', { stroke: 'var(--surface)', sw: 0.5 }); });
      out += P(contour0(bayes, A, xr, yr, 60, 50), 'var(--ink-2)', { w: 1.6, dash: '5 4' }) + P(contour0(fit.lda, A, xr, yr, 50, 40), 'var(--c2)', { w: 2 }) + P(contour0(fit.qda, A, xr, yr, 60, 50), 'var(--acc)', { w: 2 });
      out += R(14, 10, 360, 260, 'none', { stroke: 'var(--rule-2)' }) + legend(390, 40, [['var(--ink-2)', 'Bayes', 'dash']]) + legend(390, 60, [['var(--c2)', 'LDA']]) + legend(390, 80, [['var(--acc)', 'QDA']]);
      out += T(390, 120, 'n = ' + st.n + ' per class', { size: 9.5 }) + T(390, 136, 'LDA: 4 means + 3 covariance', { size: 9.5 }) + T(390, 152, 'QDA: 4 means + 2 × 3 covariance', { size: 9.5 });
      box.draw(out, 'Discriminant boundaries');
      var be = er(bayes), le = er(fit.lda), qe = er(fit.qda);
      ro('be', be.toFixed(3)); ro('le', le.toFixed(3), le <= qe ? 'good' : ''); ro('qe', qe.toFixed(3), qe < le ? 'good' : '');
      nt.innerHTML = st.sc === 'equal' ? 'When both classes share one covariance matrix the Bayes boundary is a straight line and <b>LDA is right</b>; QDA estimates extra covariance parameters it does not need, so with few points per class its test error is slightly worse.' : 'With different covariances the Bayes boundary curves. <b>QDA</b> can follow it; LDA cannot. With very few points per class LDA may still win — QDA’s extra variance outweighs its smaller bias. Slide n down to 10 to see it.';
    }
    ui.reset.addEventListener('click', function () { st = { sc: 'unequal', n: 50, seed: 2 }; ss.set('unequal'); sn.set(50); draw(); });
    draw();
  };

  // ------------------------------------------------------------ ROC (ch 4)
  LABS.roc = function (host) {
    var ui = shell(host, 'Threshold, confusion matrix & ROC'), st = { d: 1.6, s: 1, t: 0.8, pi: 0.1 };
    var sdd = slider(ui.ctl, { label: 'separation of the classes (d)', min: 0, max: 3.5, step: 0.05, value: st.d, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.d = v; draw(); });
    var ssd = slider(ui.ctl, { label: 'SD of positive scores', min: 0.5, max: 2, step: 0.05, value: st.s, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.s = v; draw(); });
    var stt = slider(ui.ctl, { label: 'threshold t', min: -3, max: 5, step: 0.05, value: st.t, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.t = v; draw(); });
    var spi = slider(ui.ctl, { label: 'prevalence of positives', min: 0.01, max: 0.5, step: 0.01, value: st.pi, fmt: function (v) { return (100 * v).toFixed(0) + ' %'; } }, function (v) { st.pi = v; draw(); });
    var ro = readouts(ui.view, [['se', 'sensitivity (TPR)'], ['sp', 'specificity (1 − FPR)'], ['pp', 'precision (PPV)'], ['auc', 'AUC']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function draw() {
      var A = frame(30, 14, 260, 190, [-4, 6.5], [0, 0.45], { xl: 'score', yt: [], yl: 'density' }), out = A.axes(), gx = linspace(-4, 6.5, 160);
      var f0 = function (v) { return normPdf(v); }, f1 = function (v) { return normPdf((v - st.d) / st.s) / st.s; };
      var area = function (f, from, to, col) { var xs = linspace(from, to, 60), d = 'M' + n1(A.X(from)) + ',' + n1(A.Y(0)); xs.forEach(function (v) { d += 'L' + n1(A.X(v)) + ',' + n1(A.Y(f(v))); }); d += 'L' + n1(A.X(to)) + ',' + n1(A.Y(0)) + 'Z'; return P(d, 'none', { fill: col, fop: 0.22, w: 0 }); };
      out += area(f0, st.t, 6.5, 'var(--c1)') + area(f1, st.t, 6.5, 'var(--c5)');
      out += P(line(gx, gx.map(f0), A), 'var(--c1)', { w: 1.8 }) + P(line(gx, gx.map(f1), A), 'var(--c5)', { w: 1.8 }) + L(A.X(st.t), 14, A.X(st.t), 204, 'var(--ink)', { w: 1.4 }) + T(A.X(st.t) + 4, 26, 'predict + →', { size: 9 });
      var B = frame(345, 14, 190, 190, [0, 1], [0, 1], { xl: 'false-positive rate', yl: 'true-positive rate', nx: 4, ny: 4 }), o2 = B.axes(), ts = linspace(-6, 9, 120);
      o2 += L(B.X(0), B.Y(0), B.X(1), B.Y(1), 'var(--rule-2)', { dash: '3 3' }) + P(line(ts.map(function (t) { return rocPoint(st.d, st.s, t).fpr; }), ts.map(function (t) { return rocPoint(st.d, st.s, t).tpr; }), B), 'var(--acc)', { w: 2.2 });
      var q = rocPoint(st.d, st.s, st.t); o2 += C(B.X(q.fpr), B.Y(q.tpr), 4.5, 'var(--ink)');
      out += o2 + legend(34, 244, [['var(--c1)', 'negatives'], ['var(--c5)', 'positives']], 90);
      box.draw(out, 'Score distributions and ROC curve');
      var tp = st.pi * q.tpr, fp = (1 - st.pi) * q.fpr, ppv = tp / (tp + fp || 1), N = 10000;
      ro('se', q.tpr.toFixed(3)); ro('sp', (1 - q.fpr).toFixed(3)); ro('pp', isFinite(ppv) ? ppv.toFixed(3) : '–', ppv < 0.5 ? 'bad' : ''); ro('auc', rocAuc(st.d, st.s).toFixed(3));
      var TP = Math.round(N * tp), FN = Math.round(N * st.pi) - TP, FP = Math.round(N * fp), TN = N - Math.round(N * st.pi) - FP;
      nt.innerHTML = 'Per 10 000 cases: <b>' + TP + '</b> true positives, <b>' + FN + '</b> missed, <b>' + FP + '</b> false alarms, <b>' + TN + '</b> true negatives. Moving the threshold trades sensitivity for specificity along the ROC curve; the AUC (' + rocAuc(st.d, st.s).toFixed(3) + ' = Φ(d/√(1+s²))) does not depend on t or on prevalence — but precision does: at ' + (100 * st.pi).toFixed(0) + ' % prevalence, ' + (100 * (1 - ppv)).toFixed(0) + ' % of positive predictions are false alarms.';
    }
    ui.reset.addEventListener('click', function () { st = { d: 1.6, s: 1, t: 0.8, pi: 0.1 }; sdd.set(1.6); ssd.set(1); stt.set(0.8); spi.set(0.1); draw(); });
    draw();
  };

  // ------------------------------------------------------------ cross-validation (ch 5)
  LABS.cv = function (host) {
    var ui = shell(host, 'Validation set vs k-fold cross-validation'), D = autoLike(100, 11), st = { m: 'val' };
    var sm = select(ui.ctl, { label: 'estimate', options: [['val', 'validation set (50/50), 10 random splits'], ['k10', '10-fold CV, 10 random fold assignments'], ['k5', '5-fold CV, 10 random fold assignments'], ['loo', 'LOOCV (deterministic)']], value: st.m }, function (v) { st.m = v; draw(); });
    var ro = readouts(ui.view, [['sel', 'degree chosen (range over repeats)'], ['m2', 'estimate at degree 2 (mean)'], ['s2', 'spread at degree 2 (SD)'], ['tt', 'true test MSE at degree 2']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, ''), degs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    var te = autoLike(3000, 99), truth = degs.map(function (d) { return mse(te.y, polyFitPredict(D.x, D.y, te.x, d, 0, 1)); });
    function draw() {
      var curves = [];
      if (st.m === 'loo') curves.push(degs.map(function (d) { return loocvShortcut(D.x, D.y, d); }));
      else for (var s = 0; s < 10; s++) curves.push(degs.map(function (d) { return st.m === 'val' ? valsetMSE(D.x, D.y, d, 40 + s) : kfoldMSE(D.x, D.y, d, st.m === 'k10' ? 10 : 5, 40 + s); }));
      var A = frame(44, 14, 300, 196, [1, 10], [8, 22], { xl: 'polynomial degree', yl: 'estimated test MSE', nx: 9 }), out = A.axes();
      curves.forEach(function (c, i) { out += P(line(degs, c, A), CL[i % 7], { w: 1.4, op: 0.85 }); });
      out += P(line(degs, truth, A), 'var(--ink)', { w: 2, dash: '5 3' }) + T(A.X(10), A.Y(truth[9]) - 5, 'true test MSE', { anchor: 'end', size: 9 });
      var B = frame(380, 14, 160, 196, [8, 22], [0, 1], { xt: [], yt: [] }), o2 = '';
      o2 += T(380, 30, 'the data (n = 100)', { size: 9.5 });
      var F = frame(380, 40, 160, 160, [0, 1], [5, 42], { xt: [], yt: [] }); D.x.forEach(function (x, i) { o2 += C(F.X(x), F.Y(D.y[i]), 1.8, 'var(--ink-3)', { op: 0.7 }); });
      var gx = linspace(0, 1, 60); o2 += P(line(gx, gx.map(D.f), F), 'var(--acc)', { w: 1.8 }) + R(380, 40, 160, 160, 'none', { stroke: 'var(--rule-2)' });
      out += o2; box.draw(out, 'Cross-validation curves'); void B;
      var picks = curves.map(function (c) { var b = 0; c.forEach(function (v, i) { if (v < c[b]) b = i; }); return degs[b]; }), at2 = curves.map(function (c) { return c[1]; });
      ro('sel', Math.min.apply(null, picks) + (Math.max.apply(null, picks) > Math.min.apply(null, picks) ? '–' + Math.max.apply(null, picks) : '')); ro('m2', mean(at2).toFixed(2)); ro('s2', at2.length > 1 ? sd(at2).toFixed(2) : '0 (one curve)'); ro('tt', truth[1].toFixed(2));
      nt.innerHTML = 'Every method agrees that the quadratic is a big improvement on the line. But the <b>validation-set</b> curves scatter widely — each is based on 50 fits-and-tests — and its estimates are biased upward because each model trains on only half the data. k-fold CV curves nearly coincide; LOOCV is a single deterministic curve, computed here in one fit per degree with the leverage shortcut CV = (1/n)Σ((yᵢ − ŷᵢ)/(1 − hᵢ))².';
    }
    ui.reset.addEventListener('click', function () { st.m = 'val'; sm.set('val'); draw(); });
    draw();
  };

  // ------------------------------------------------------------ bootstrap (ch 5)
  LABS.boot = function (host) {
    var ui = shell(host, 'Bootstrap a standard error'), st = { stat: 'alpha', n: 100, B: 1000, seed: 9 };
    var ss = select(ui.ctl, { label: 'statistic', options: [['alpha', 'portfolio α (§5.2)'], ['mean', 'mean of X'], ['median', 'median of X'], ['cor', 'correlation of X and Y']], value: st.stat }, function (v) { st.stat = v; truthCache = null; draw(); });
    var sn = slider(ui.ctl, { label: 'sample size n', min: 20, max: 400, step: 10, value: st.n }, function (v) { st.n = v; truthCache = null; draw(); });
    var sb = slider(ui.ctl, { label: 'bootstrap replicates B', min: 1, max: 4, step: 0.05, value: 3, fmt: function (v) { return String(Math.round(Math.pow(10, v))); } }, function (v) { st.B = Math.round(Math.pow(10, v)); draw(); });
    button(ui.ctl, 'draw a new original sample', function () { st.seed++; draw(); });
    var ro = readouts(ui.view, [['est', 'estimate from this sample'], ['bse', 'bootstrap SE'], ['tse', 'true SE (1000 new samples)'], ['rat', 'bootstrap ÷ true']]);
    var box = svgBox(ui.view, 560, 230), nt = note(ui.view, ''), truthCache = null;
    function truth() { if (truthCache) return truthCache; var r = rng(4242), v = []; for (var k = 0; k < 1000; k++) v.push(STATS[st.stat](portfolioSample(st.n, r))); return (truthCache = v); }
    function hist(v, lo, hi, nb) { var h = new Array(nb).fill(0); v.forEach(function (x) { var k = Math.floor((x - lo) / (hi - lo) * nb); if (k >= 0 && k < nb) h[k]++; }); return h.map(function (c) { return c / v.length / ((hi - lo) / nb); }); }
    function draw() {
      var d = portfolioSample(st.n, rng(st.seed)), est = STATS[st.stat](d), reps = bootReplicates(d, STATS[st.stat], st.B, st.seed * 7 + 1), tv = truth();
      var all = reps.concat(tv), lo = Math.min.apply(null, all), hi = Math.max.apply(null, all), pad = (hi - lo) * 0.05; lo -= pad; hi += pad;
      var nb = 40, hb = hist(reps, lo, hi, nb), ht = hist(tv, lo, hi, nb), ym = Math.max(Math.max.apply(null, hb), Math.max.apply(null, ht)) * 1.1;
      var A = frame(40, 14, 500, 180, [lo, hi], [0, ym], { yt: [], xl: 'value of the statistic', yl: 'density' }), out = A.axes(), w = 500 / nb;
      hb.forEach(function (c, k) { out += R(40 + k * w + 0.5, A.Y(c), w - 1, A.Y(0) - A.Y(c), 'var(--acc)', { op: 0.55 }); });
      var dpath = ''; ht.forEach(function (c, k) { dpath += (k ? 'L' : 'M') + n1(40 + k * w) + ',' + n1(A.Y(c)) + 'H' + n1(40 + (k + 1) * w); }); out += P(dpath, 'var(--ink-2)', { w: 1.4 });
      out += L(A.X(est), 14, A.X(est), 194, 'var(--c5)', { w: 1.8 }) + T(A.X(est) + 3, 24, 'estimate', { size: 9, fill: 'var(--c5)' });
      out += legend(44, 226, [['var(--acc)', B_label(st.B)], ['var(--ink-2)', 'true sampling distribution']], 200);
      box.draw(out, 'Bootstrap distribution');
      var bse = sd(reps), tse = sd(tv);
      ro('est', est.toFixed(3)); ro('bse', bse.toFixed(4)); ro('tse', tse.toFixed(4)); ro('rat', (bse / tse).toFixed(2), Math.abs(bse / tse - 1) < 0.15 ? 'good' : 'bad');
      nt.innerHTML = 'The true sampling distribution needs 1000 <i>new</i> data sets from the population — impossible in practice. The bootstrap uses only the one sample: resample its n rows with replacement, recompute, repeat B times. The histogram is centred on this sample’s estimate, not on the truth, but its <b>spread</b> is close to the true spread. The median’s bootstrap distribution is lumpy (it can take only a few values) — a known weak spot.';
    }
    function B_label(B) { return 'bootstrap replicates (B = ' + B + ')'; }
    ui.reset.addEventListener('click', function () { st = { stat: 'alpha', n: 100, B: 1000, seed: 9 }; ss.set('alpha'); sn.set(100); sb.set(3); truthCache = null; draw(); });
    draw();
  };

  // ------------------------------------------------------------ lasso geometry (ch 6)
  LABS.shrink = function (host) {
    var ui = shell(host, 'Why the lasso gives zeros'), st = { rho: 0.5, s: 1.0, b: [1.6, 0.55] };
    var sr = slider(ui.ctl, { label: 'correlation of the two predictors', min: -0.8, max: 0.8, step: 0.05, value: st.rho, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.rho = v; draw(); });
    var sbud = slider(ui.ctl, { label: 'budget s', min: 0, max: 2.4, step: 0.02, value: st.s, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.s = v; draw(); });
    var sb2 = slider(ui.ctl, { label: 'least-squares β̂₂', min: -1, max: 1.6, step: 0.05, value: st.b[1], fmt: function (v) { return v.toFixed(2); } }, function (v) { st.b[1] = v; draw(); });
    var ro = readouts(ui.view, [['l', 'lasso (β₁, β₂)'], ['r', 'ridge (β₁, β₂)'], ['z', 'lasso zeros']]);
    var box = svgBox(ui.view, 560, 270), nt = note(ui.view, '');
    function ellipse(F, A, b, q) { // points with (β − b)ᵀA(β − b) = q
      var e = eigSym(A), d = ''; for (var k = 0; k <= 72; k++) { var t = 2 * Math.PI * k / 72, u = Math.cos(t) * Math.sqrt(q / Math.max(e.vals[0], 1e-9)), v = Math.sin(t) * Math.sqrt(q / Math.max(e.vals[1], 1e-9)), x = b[0] + e.vecs[0][0] * u + e.vecs[0][1] * v, y = b[1] + e.vecs[1][0] * u + e.vecs[1][1] * v; d += (k ? 'L' : 'M') + n1(F.X(x)) + ',' + n1(F.Y(y)); } return d;
    }
    function panel(x0, kind, sol) {
      var F = frame(x0, 16, 230, 214, [-1.3, 2.4], [-1.3, 2.4], { xt: [-1, 0, 1, 2], yt: [-1, 0, 1, 2], xl: 'β₁', yl: 'β₂' }), A = [[1, st.rho], [st.rho, 1]], o = F.axes(), s = st.s;
      o += L(F.X(-1.3), F.Y(0), F.X(2.4), F.Y(0), 'var(--rule)') + L(F.X(0), F.Y(-1.3), F.X(0), F.Y(2.4), 'var(--rule)');
      if (kind === 'lasso') o += P('M' + n1(F.X(s)) + ',' + n1(F.Y(0)) + 'L' + n1(F.X(0)) + ',' + n1(F.Y(s)) + 'L' + n1(F.X(-s)) + ',' + n1(F.Y(0)) + 'L' + n1(F.X(0)) + ',' + n1(F.Y(-s)) + 'Z', 'var(--c1)', { fill: 'var(--c1)', fop: 0.18, w: 1.4 });
      else o += C(F.X(0), F.Y(0), Math.abs(F.X(s) - F.X(0)), 'var(--c2)', { op: 0.25, stroke: 'var(--c2)', sw: 1.4 });
      var q = quad(A, st.b, sol); [q, q * 2.2, q * 4].forEach(function (qq, i) { if (qq > 1e-9) o += P(ellipse(F, A, st.b, qq), 'var(--c5)', { w: i ? 1 : 1.6, op: i ? 0.5 : 1 }); });
      o += C(F.X(st.b[0]), F.Y(st.b[1]), 3.5, 'var(--ink)') + T(F.X(st.b[0]) + 6, F.Y(st.b[1]) - 5, 'β̂ (least squares)', { size: 9 });
      o += C(F.X(sol[0]), F.Y(sol[1]), 5, 'var(--acc)', { stroke: 'var(--surface)', sw: 1.5 }) + T(x0 + 4, 12, kind === 'lasso' ? 'lasso: |β₁| + |β₂| ≤ s' : 'ridge: β₁² + β₂² ≤ s²', { size: 10, fill: 'var(--ink)' });
      return o;
    }
    function draw() {
      var A = [[1, st.rho], [st.rho, 1]], la = constrained2(A, st.b, st.s, 'lasso'), ri = constrained2(A, st.b, st.s, 'ridge');
      box.draw(panel(36, 'lasso', la) + panel(318, 'ridge', ri), 'Lasso and ridge constraint regions');
      ro('l', '(' + la[0].toFixed(2) + ', ' + la[1].toFixed(2) + ')'); ro('r', '(' + ri[0].toFixed(2) + ', ' + ri[1].toFixed(2) + ')'); var z = (la[0] === 0 ? 1 : 0) + (la[1] === 0 ? 1 : 0); ro('z', z ? (z === 2 ? 'both' : (la[1] === 0 ? 'β₂ = 0' : 'β₁ = 0')) : 'none', z ? 'good' : '');
      nt.innerHTML = 'Each method finds the point of its constraint region on the <b>lowest RSS contour</b> (red ellipses around β̂). The ℓ₂ disc is round, so the first contact is almost never on an axis: ridge shrinks both coefficients but zeros neither. The ℓ₁ diamond has corners on the axes, and an ellipse often touches a corner first — a coefficient exactly zero. Shrink the budget s and watch the lasso drop β₂ well before β₁.';
    }
    ui.reset.addEventListener('click', function () { st = { rho: 0.5, s: 1.0, b: [1.6, 0.55] }; sr.set(0.5); sbud.set(1); sb2.set(0.55); draw(); });
    draw();
  };

  // ------------------------------------------------------------ paths & CV (ch 6)
  LABS.path = function (host) {
    var ui = shell(host, 'Coefficient paths & cross-validation for λ'), st = { m: 'lasso', i: 20, seed: 6 }, D, R0;
    var sm = select(ui.ctl, { label: 'method', options: [['lasso', 'lasso'], ['ridge', 'ridge']], value: st.m }, function (v) { st.m = v; fit(); });
    var sl = slider(ui.ctl, { label: 'λ (grid position: large → small)', min: 0, max: 49, value: st.i, fmt: function (v) { return R0 ? fmt(R0.grid[v], 3) : v; } }, function (v) { st.i = v; draw(); });
    button(ui.ctl, 'go to λ (min CV)', function () { st.i = R0.imin; sl.set(st.i); draw(); });
    button(ui.ctl, 'go to λ (1-SE rule)', function () { st.i = R0.i1se; sl.set(st.i); draw(); });
    button(ui.ctl, 'new data', function () { st.seed++; D = shrinkData(st.seed, 60, 10, 0.5); fit(); });
    var ro = readouts(ui.view, [['nz', 'non-zero coefficients'], ['cv', 'CV MSE at this λ'], ['b', 'β̂₁, β̂₂, β̂₃ (truth 3, −2, 1.5)']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function fit() { R0 = pathCV(D.X, D.y, st.m, 50, 10, 1); sl.set(st.i); draw(); }
    function draw() {
      var g = R0.grid, lg = g.map(function (v) { return Math.log10(v); }), all = []; R0.path.forEach(function (b) { all = all.concat(b); });
      var ymax = Math.max.apply(null, all.map(Math.abs)) * 1.1 + 0.1, A = frame(36, 14, 250, 196, [Math.min.apply(null, lg), Math.max.apply(null, lg)], [-ymax, ymax], { xl: 'log₁₀ λ', yl: 'standardized coefficients' }), out = A.axes();
      out += L(A.X(lg[0]), A.Y(0), A.X(lg[49]), A.Y(0), 'var(--rule-2)');
      for (var j = 9; j >= 0; j--) out += P(line(lg, R0.path.map(function (b) { return b[j]; }), A), j < 3 ? CL[j === 0 ? 6 : j === 1 ? 0 : 2] : 'var(--ink-4)', { w: j < 3 ? 2 : 1.1 });
      out += L(A.X(lg[st.i]), 14, A.X(lg[st.i]), 210, 'var(--ink-2)', { dash: '3 2' });
      var cm = Math.max.apply(null, R0.cv.map(function (v, i) { return v + R0.cvse[i]; })), B = frame(326, 14, 215, 196, [Math.min.apply(null, lg), Math.max.apply(null, lg)], [Math.min.apply(null, R0.cv) * 0.85, cm * 1.03], { xl: 'log₁₀ λ', yl: '10-fold CV MSE' }), o2 = B.axes();
      R0.cv.forEach(function (v, i) { o2 += L(B.X(lg[i]), B.Y(v - R0.cvse[i]), B.X(lg[i]), B.Y(v + R0.cvse[i]), 'var(--rule-2)') + C(B.X(lg[i]), B.Y(v), 2.2, 'var(--c5)'); });
      o2 += L(B.X(lg[R0.imin]), 14, B.X(lg[R0.imin]), 210, 'var(--c2)', { dash: '4 3' }) + L(B.X(lg[R0.i1se]), 14, B.X(lg[R0.i1se]), 210, 'var(--c6)', { dash: '4 3' }) + L(B.X(lg[st.i]), 14, B.X(lg[st.i]), 210, 'var(--ink-2)', { dash: '3 2' });
      o2 += T(B.X(lg[R0.imin]) + 3, 24, 'min', { size: 9, fill: 'var(--c2)' }) + T(B.X(lg[R0.i1se]) + 3, 36, '1-SE', { size: 9, fill: 'var(--c6)' });
      out += o2 + legend(40, 246, [['var(--acc)', 'β₁'], ['var(--c1)', 'β₂'], ['var(--c2)', 'β₃'], ['var(--ink-4)', '7 noise predictors']], 64);
      box.draw(out, 'Regularization path and CV curve');
      var b = R0.path[st.i], nz = b.filter(function (v) { return Math.abs(v) > 1e-9; }).length, s = standardize(D.X).s;
      ro('nz', nz + ' of 10'); ro('cv', R0.cv[st.i].toFixed(2)); ro('b', [0, 1, 2].map(function (k) { return (b[k] / s[k]).toFixed(2); }).join(', '));
      nt.innerHTML = 'Ten correlated predictors (ρ = 0.5), only the first three real, n = 60. Read the path right to left: as λ falls, coefficients enter (lasso) or grow (ridge). The CV curve (red, ±1 SE) is flat near its minimum; the <b>one-standard-error rule</b> picks the largest λ within one SE of the best — here a lasso with ' + R0.path[R0.i1se].filter(function (v) { return Math.abs(v) > 1e-9; }).length + ' predictors against ' + R0.path[R0.imin].filter(function (v) { return Math.abs(v) > 1e-9; }).length + ' at the minimum. Coefficients in the readout are on the original scale.';
    }
    ui.reset.addEventListener('click', function () { st = { m: 'lasso', i: 20, seed: 6 }; sm.set('lasso'); D = shrinkData(6, 60, 10, 0.5); fit(); });
    D = shrinkData(st.seed, 60, 10, 0.5); fit();
  };

  // ------------------------------------------------------------ splines (ch 7)
  LABS.spline = function (host) {
    var ui = shell(host, 'Polynomials, steps & splines'), D = wageLike(250, 5), te = wageLike(3000, 77), st = { m: 'natural', k: 4 };
    var RANGE = { poly: [1, 14, 'degree d'], step: [1, 15, 'number of cuts K'], cubic: [1, 15, 'interior knots K'], natural: [1, 15, 'interior knots K'], smooth: [2, 20, 'degrees of freedom'] };
    var sm = select(ui.ctl, { label: 'basis', options: [['poly', 'polynomial'], ['step', 'step functions'], ['cubic', 'cubic regression spline'], ['natural', 'natural cubic spline'], ['smooth', 'smoothing spline (penalized)']], value: st.m }, function (v) { st.m = v; var r = RANGE[v]; sk.input.min = r[0]; sk.input.max = r[1]; st.k = Math.min(r[1], Math.max(r[0], st.k)); sk.set(st.k); lbl(); draw(); });
    var sk = slider(ui.ctl, { label: 'flexibility', min: 1, max: 15, value: st.k }, function (v) { st.k = v; draw(); });
    function lbl() { sk.input.parentNode.querySelector('span span').textContent = RANGE[st.m][2]; }
    var ro = readouts(ui.view, [['df', 'degrees of freedom'], ['tr', 'training MSE'], ['te', 'expected test MSE'], ['ir', 'irreducible σ²']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, ''), gx = linspace(0, 1, 160);
    function fitOn(xte) { if (st.m === 'poly') return { pred: polyFitPredict(D.x, D.y, xte, st.k, 0, 1), df: st.k + 1 }; if (st.m === 'smooth') return pSplineFitPredict(D.x, D.y, xte, st.k, 0, 1); return splineFitPredict(D.x, D.y, xte, st.m, st.k, 0, 1); }
    function draw() {
      var g = fitOn(gx), ftr = fitOn(D.x), fte = fitOn(te.x), A = frame(36, 14, 500, 196, [0, 1], [-0.6, 2.6], { xl: 'X (rescaled age)', yl: 'Y' }), out = A.axes();
      D.x.forEach(function (x, i) { out += C(A.X(x), A.Y(D.y[i]), 2, 'var(--ink-3)', { op: 0.5 }); });
      out += P(line(gx, gx.map(D.f), A), 'var(--ink-2)', { w: 1.3, dash: '4 3' }) + P(line(gx, g.pred.map(function (v) { return Math.max(-0.6, Math.min(2.6, v)); }), A), 'var(--acc)', { w: 2.4 });
      if (st.m !== 'poly' && st.m !== 'smooth') for (var k = 1; k <= st.k; k++) { var q = k / (st.k + 1); out += L(A.X(q), A.Y(-0.6), A.X(q), A.Y(-0.6) - 7, 'var(--acc)', { w: 1.5 }); }
      if (st.m === 'natural') out += L(A.X(0), A.Y(-0.6), A.X(0), A.Y(-0.6) - 7, 'var(--c2)', { w: 1.5 }) + L(A.X(1), A.Y(-0.6), A.X(1), A.Y(-0.6) - 7, 'var(--c2)', { w: 1.5 });
      out += legend(40, 246, [['var(--ink-2)', 'true f', 'dash'], ['var(--acc)', 'fit'], ['var(--ink-3)', 'data (sparse in the tails)', 'dot']], 110);
      box.draw(out, 'Basis-function fits');
      var trm = mse(D.y, ftr.pred), tem = 0.32 * 0.32 + mse(te.x.map(D.f), fte.pred); // σ² + average (f − f̂)² over new x: exact expected test MSE for this fit
      ro('df', fmt(g.df, 1)); ro('tr', trm.toFixed(4)); ro('te', tem.toFixed(4), tem < 0.12 ? 'good' : (tem > 0.2 ? 'bad' : '')); ro('ir', (0.32 * 0.32).toFixed(4));
      var msg = { poly: 'A single global polynomial: past degree 4 or 5 it chases noise in the sparse tails, where its swings are largest.', step: 'Piecewise constants between equally spaced cuts (ticks): a local fit that misses the trend inside each bin.', cubic: 'Cubic pieces joined smoothly at the knots (ticks): K + 4 degrees of freedom. Variance is high at the edges where data are sparse.', natural: 'A natural spline is forced to be linear beyond the boundary knots (green ticks), which steadies the tails: K + 2 degrees of freedom for K interior knots.', smooth: 'A penalized spline with 30 knots, shrunk until its effective degrees of freedom equal the target — the knot placement problem disappears into one smoothing parameter.' };
      nt.innerHTML = msg[st.m] + ' Test MSE can never fall below σ² = ' + (0.32 * 0.32).toFixed(4) + '.';
    }
    ui.reset.addEventListener('click', function () { st = { m: 'natural', k: 4 }; sm.set('natural'); var r = RANGE.natural; sk.input.min = r[0]; sk.input.max = r[1]; sk.set(4); lbl(); draw(); });
    lbl(); draw();
  };

  // ------------------------------------------------------------ tree (ch 8)
  LABS.tree = function (host) {
    var ui = shell(host, 'Grow a tree, split by split'), st = { k: 3, seed: 3 }, D, te, Tr;
    var sk = slider(ui.ctl, { label: 'number of splits', min: 0, max: 16, value: st.k }, function (v) { st.k = v; draw(); });
    button(ui.ctl, 'new data', function () { st.seed++; build(); });
    var ro = readouts(ui.view, [['lv', 'leaves |T|'], ['tr', 'training error'], ['te', 'test error']]);
    var box = svgBox(ui.view, 560, 290), nt = note(ui.view, '');
    function build() { D = boxData(220, st.seed); te = boxData(2000, st.seed + 500); Tr = growClsTree(D.X, D.y, 16, 4); draw(); }
    function draw() {
      var k = Math.min(st.k, Tr.seq.length), snap = treeAt(Tr, k), A = frame(14, 10, 250, 250, [0, 1], [0, 1], { xt: [], yt: [] }), out = '';
      snap.leaves.forEach(function (lf) { var b = [Math.max(0, lf.box[0]), Math.min(1, lf.box[1]), Math.max(0, lf.box[2]), Math.min(1, lf.box[3])], pur = Math.abs(lf.c1 / lf.idx.length - 0.5) * 2; out += R(A.X(b[0]), A.Y(b[3]), A.X(b[1]) - A.X(b[0]), A.Y(b[2]) - A.Y(b[3]), lf.pred ? 'var(--c5)' : 'var(--c1)', { op: 0.08 + 0.2 * pur }); });
      D.X.forEach(function (x, i) { out += C(A.X(x[0]), A.Y(x[1]), 2.3, D.y[i] ? 'var(--c5)' : 'var(--c1)'); });
      Tr.seq.slice(0, k).forEach(function (s, i) { var b = s.node.box, b0 = [Math.max(0, b[0]), Math.min(1, b[1]), Math.max(0, b[2]), Math.min(1, b[3])], last = i === k - 1, col = last ? 'var(--acc)' : 'var(--ink-2)', w = last ? 2.4 : 1.3; out += s.j === 0 ? L(A.X(s.s), A.Y(b0[2]), A.X(s.s), A.Y(b0[3]), col, { w: w }) : L(A.X(b0[0]), A.Y(s.s), A.X(b0[1]), A.Y(s.s), col, { w: w }); });
      out += R(14, 10, 250, 250, 'none', { stroke: 'var(--rule-2)' }) + T(14, 276, 'X₁ →', { size: 9 }) + T(268, 20, '↑ X₂', { size: 9 });
      // tree diagram
      var cut = snap.internal, leafI = 0, depthMax = 0;
      (function lay(nd, d) { depthMax = Math.max(depthMax, d); if (cut.indexOf(nd) !== -1) { lay(nd.left, d + 1); lay(nd.right, d + 1); nd.__x = (nd.left.__x + nd.right.__x) / 2; } else { nd.__x = leafI++; } nd.__d = d; })(Tr.root, 0);
      var nL = Math.max(1, leafI), X0 = 290, W0 = 260, dy = Math.min(46, 230 / Math.max(1, depthMax)), px = function (nd) { return X0 + (nL === 1 ? W0 / 2 : W0 * nd.__x / (nL - 1)); }, py = function (nd) { return 26 + nd.__d * dy; };
      (function edges(nd) { if (cut.indexOf(nd) === -1) return; [nd.left, nd.right].forEach(function (c) { out += L(px(nd), py(nd), px(c), py(c), 'var(--rule-2)', { w: 1.2 }); edges(c); }); })(Tr.root);
      (function nodes(nd) { if (cut.indexOf(nd) !== -1) { out += R(px(nd) - 28, py(nd) - 9, 56, 15, 'var(--surface)', { rx: 4, stroke: nd === (Tr.seq[k - 1] || {}).node ? 'var(--acc)' : 'var(--rule-2)' }) + T(px(nd), py(nd) + 2, 'X' + (nd.rule.j ? '₂' : '₁') + ' < ' + nd.rule.s.toFixed(2), { anchor: 'middle', size: 8.5, fill: 'var(--ink)' }); nodes(nd.left); nodes(nd.right); } else out += C(px(nd), py(nd), 6, nd.pred ? 'var(--c5)' : 'var(--c1)', { op: 0.85 }) + T(px(nd), py(nd) + 17, String(nd.idx.length), { anchor: 'middle', size: 8 }); })(Tr.root);
      box.draw(out, 'Partition and tree');
      var etr = 0, ete = 0; D.X.forEach(function (x, i) { if (treePredict(Tr, k, x) !== D.y[i]) etr++; }); te.X.forEach(function (x, i) { if (treePredict(Tr, k, x) !== te.y[i]) ete++; });
      ro('lv', String(snap.leaves.length)); ro('tr', (etr / D.X.length).toFixed(3)); ro('te', (ete / te.X.length).toFixed(3));
      nt.innerHTML = k ? 'Split ' + k + ' (accent) is the single cut, over both predictors and every position, that most reduced the <b>Gini index</b> among the current leaves. The true class-1 region is an L-shape with 10 % label noise, so the test error can approach 0.10 but no lower. Keep splitting and training error keeps falling while test error turns up — grow a big tree, then prune it by cross-validation.' : 'One leaf: predict the majority class everywhere. Move the slider to grow the tree.';
    }
    ui.reset.addEventListener('click', function () { st = { k: 3, seed: 3 }; sk.set(3); build(); });
    build();
  };

  // ------------------------------------------------------------ ensembles (ch 8)
  LABS.ensemble = function (host) {
    var ui = shell(host, 'One tree vs bagging, random forests & boosting'), st = { m: 3, lam: 0.1, d: 2 }, res = null;
    var smm = slider(ui.ctl, { label: 'random forest m (of p = 10)', min: 1, max: 10, value: st.m }, function (v) { st.m = v; go(); });
    var sl = select(ui.ctl, { label: 'boosting shrinkage λ', options: [['0.01', '0.01'], ['0.05', '0.05'], ['0.1', '0.1'], ['0.3', '0.3']], value: '0.1' }, function (v) { st.lam = +v; go(); });
    var sd3 = select(ui.ctl, { label: 'boosting tree depth d', options: [['1', '1 (stumps: additive)'], ['2', '2'], ['4', '4']], value: '2' }, function (v) { st.d = +v; go(); });
    var ro = readouts(ui.view, [['sg', 'single tree (depth 5)'], ['bg', 'bagging, B = 150'], ['rf', 'random forest, B = 150'], ['bo', 'boosting, B = 400']]);
    var box = svgBox(ui.view, 560, 240), nt = note(ui.view, 'Computing 700 trees in your browser…');
    var go = debounce(function () { nt.textContent = 'Computing 700 trees in your browser…'; setTimeout(function () { res = ensembleCurves({ B: 150, m: st.m, Bboost: 400, d: st.d, lam: st.lam, seed: 3 }); draw(); }, 20); }, 120);
    function draw() {
      var top = Math.max(res.single, res.bag[0], res.rf[0]) * 1.05, A = frame(44, 14, 490, 186, [1, 400], [0, top], { xl: 'number of trees B', yl: 'test MSE' }), out = A.axes(), xs = function (n) { var o = []; for (var i = 1; i <= n; i++) o.push(i); return o; };
      out += L(A.X(1), A.Y(res.single), A.X(400), A.Y(res.single), 'var(--ink-3)', { dash: '5 3' }) + T(A.X(400), A.Y(res.single) - 4, 'single pruned tree', { anchor: 'end', size: 9 });
      out += L(A.X(1), A.Y(1), A.X(400), A.Y(1), 'var(--rule-2)', { dash: '2 3' }) + T(A.X(400), A.Y(1) - 4, 'σ² = 1 (irreducible)', { anchor: 'end', size: 9 });
      out += P(line(xs(150), res.bag, A), 'var(--c1)', { w: 1.8 }) + P(line(xs(150), res.rf, A), 'var(--c2)', { w: 1.8 }) + P(line(xs(400), res.boost, A), 'var(--acc)', { w: 2.2 });
      out += legend(48, 236, [['var(--c1)', 'bagging (m = p)'], ['var(--c2)', 'random forest (m = ' + st.m + ')'], ['var(--acc)', 'boosting (λ = ' + st.lam + ', d = ' + st.d + ')']], 150);
      box.draw(out, 'Ensemble test error curves');
      ro('sg', res.single.toFixed(2)); ro('bg', res.bag[149].toFixed(2)); ro('rf', res.rf[149].toFixed(2), res.rf[149] < res.bag[149] ? 'good' : ''); ro('bo', res.boost[399].toFixed(2), res.boost[399] < res.rf[149] ? 'good' : '');
      nt.innerHTML = 'Friedman’s benchmark: y = 10 sin(πx₁x₂) + 20(x₃ − ½)² + 10x₄ + 5x₅ + ε with five pure-noise predictors, n = 200. Averaging bootstrapped trees cuts the single tree’s error roughly in half and <b>never overfits as B grows</b>. With five irrelevant predictors, a small m sometimes leaves only noise to split on — try m = 5–7. Boosting learns slowly, fitting residuals; with λ = 0.3 it overfits as B grows, with λ = 0.01 it has not finished after 400 trees.';
    }
    ui.reset.addEventListener('click', function () { st = { m: 3, lam: 0.1, d: 2 }; smm.set(3); sl.set('0.1'); sd3.set('2'); go(); });
    go();
  };

  // ------------------------------------------------------------ SVM (ch 9)
  LABS.svm = function (host) {
    var ui = shell(host, 'Margins, budgets & kernels'), st = { data: 'blobs', k: 'linear', lc: 0, lg: 0, seed: 2 };
    var sdat = select(ui.ctl, { label: 'data', options: [['blobs', 'two overlapping clouds'], ['moons', 'two moons'], ['ring', 'a ring around a core']], value: st.data }, function (v) { st.data = v; fit(); });
    var sk = select(ui.ctl, { label: 'kernel', options: [['linear', 'linear (support vector classifier)'], ['poly', 'polynomial, degree 3'], ['rbf', 'radial (RBF)']], value: st.k }, function (v) { st.k = v; fit(); });
    var sc = slider(ui.ctl, { label: 'cost C (log₁₀)', min: -2, max: 3, step: 0.25, value: st.lc, fmt: function (v) { return 'C = ' + fmt(Math.pow(10, v), v < 0 ? 2 : 0); } }, function (v) { st.lc = v; fitSoon(); });
    var sg = slider(ui.ctl, { label: 'RBF γ (log₁₀)', min: -1.5, max: 1.5, step: 0.25, value: st.lg, fmt: function (v) { return 'γ = ' + fmt(Math.pow(10, v), 2); } }, function (v) { st.lg = v; fitSoon(); });
    button(ui.ctl, 'new data', function () { st.seed++; fit(); });
    var ro = readouts(ui.view, [['sv', 'support vectors'], ['tr', 'training error'], ['te', 'test error']]);
    var box = svgBox(ui.view, 560, 300), nt = note(ui.view, ''), xr = [-2.6, 2.6], yr = [-2.4, 2.4];
    function gen(n, seed) {
      var r = rng(seed), X = [], y = [];
      for (var i = 0; i < n; i++) {
        var c = i % 2, x;
        if (st.data === 'blobs') x = [(c ? 0.8 : -0.8) + 0.75 * randn(r), (c ? 0.5 : -0.5) + 0.75 * randn(r)];
        else if (st.data === 'moons') { var t = Math.PI * r(); x = c ? [1 - Math.cos(t) - 0.5, 0.25 - Math.sin(t) + 0.1 * randn(r)] : [Math.cos(t) - 0.5, Math.sin(t) - 0.25 + 0.1 * randn(r)]; x = [x[0] * 1.6, x[1] * 1.6]; }
        else { var a = 2 * Math.PI * r(), rad = c ? 1.7 + 0.25 * randn(r) : 0.6 * Math.abs(randn(r)); x = [rad * Math.cos(a), rad * Math.sin(a)]; }
        X.push(x); y.push(c ? 1 : -1);
      }
      return { X: X, y: y };
    }
    var D, te, M;
    var fitSoon = debounce(function () { fit(); }, 60);
    function fit() { D = gen(80, st.seed); te = gen(600, st.seed + 300); M = smo(D.X, D.y, Math.pow(10, st.lc), kern(st.k, Math.pow(10, st.lg), 3), 1, 6); draw(); }
    function draw() {
      var A = frame(14, 10, 380, 280, xr, yr, { xt: [], yt: [] }), out = '';
      out += regions(function (x) { return sigmoid(2 * M.f(x)); }, A, xr, yr, 52, 40, 'var(--c1)', 'var(--c5)');
      out += P(contour0(function (x) { return M.f(x) - 1; }, A, xr, yr, 52, 40), 'var(--ink-3)', { w: 1, dash: '4 3' }) + P(contour0(function (x) { return M.f(x) + 1; }, A, xr, yr, 52, 40), 'var(--ink-3)', { w: 1, dash: '4 3' });
      out += P(contour0(M.f, A, xr, yr, 52, 40), 'var(--ink)', { w: 2 });
      D.X.forEach(function (x, i) { if (x[0] < xr[0] || x[0] > xr[1] || x[1] < yr[0] || x[1] > yr[1]) return; var isv = M.alpha[i] > 1e-6; out += C(A.X(x[0]), A.Y(x[1]), 3, D.y[i] > 0 ? 'var(--c5)' : 'var(--c1)', { stroke: isv ? 'var(--ink)' : 'var(--surface)', sw: isv ? 1.6 : 0.6 }); });
      out += R(14, 10, 380, 280, 'none', { stroke: 'var(--rule-2)' });
      out += legend(408, 40, [['var(--ink)', 'f(x) = 0']]) + legend(408, 58, [['var(--ink-3)', 'f(x) = ±1', 'dash']]) + C(412, 74, 3.5, 'var(--surface)', { stroke: 'var(--ink)', sw: 1.6 }) + T(424, 77, 'support vector', { size: 9.5 });
      if (st.k === 'linear') { var w = [0, 0]; M.sv.forEach(function (i) { w[0] += M.alpha[i] * D.y[i] * D.X[i][0]; w[1] += M.alpha[i] * D.y[i] * D.X[i][1]; }); out += T(408, 104, 'margin width 2/‖β‖', { size: 9.5 }) + T(408, 118, '= ' + (2 / Math.hypot(w[0], w[1])).toFixed(2), { size: 9.5, fill: 'var(--ink)' }); }
      box.draw(out, 'SVM decision boundary');
      var e1 = 0, e2 = 0; D.X.forEach(function (x, i) { if (M.f(x) * D.y[i] <= 0) e1++; }); te.X.forEach(function (x, i) { if (M.f(x) * te.y[i] <= 0) e2++; });
      ro('sv', M.sv.length + ' of 80'); ro('tr', (e1 / 80).toFixed(3)); ro('te', (e2 / 600).toFixed(3));
      nt.innerHTML = 'Fitted by sequential minimal optimization. Here C is the software convention — the <b>cost</b> of a margin violation, the inverse of ISLP’s budget: small C means a wide, soft margin with many support vectors (low variance, more bias); large C a narrow margin that bends to individual points. Only the circled points determine the boundary. ' + (st.k === 'rbf' ? 'With the radial kernel, large γ makes each support vector’s influence very local — watch the boundary wrap around single points.' : (st.data !== 'blobs' && st.k === 'linear' ? 'No straight line separates these classes: switch the kernel.' : ''));
    }
    ui.reset.addEventListener('click', function () { st = { data: 'blobs', k: 'linear', lc: 0, lg: 0, seed: 2 }; sdat.set('blobs'); sk.set('linear'); sc.set(0); sg.set(0); fit(); });
    fit();
  };

  // ------------------------------------------------------------ neural network (ch 10)
  LABS.nn = function (host) {
    var ui = shell(host, 'Train a tiny network'), st = { H: 10, act: 'relu', lr: 0.03, wd: 0.0005, seed: 5 }, D = moons(200, 4, 0.2), te = moons(1000, 44, 0.2), net, hist = [], epoch = 0, timer = null;
    var sh = slider(ui.ctl, { label: 'hidden units K', min: 1, max: 32, value: st.H }, function (v) { st.H = v; restart(); });
    var sa = select(ui.ctl, { label: 'activation g', options: [['relu', 'ReLU'], ['tanh', 'tanh']], value: st.act }, function (v) { st.act = v; restart(); });
    var slr0 = select(ui.ctl, { label: 'learning rate', options: [['0.003', '0.003'], ['0.01', '0.01'], ['0.03', '0.03'], ['0.1', '0.1']], value: '0.03' }, function (v) { st.lr = +v; });
    var swd = select(ui.ctl, { label: 'weight decay λ', options: [['0', '0'], ['0.0005', '0.0005'], ['0.005', '0.005'], ['0.05', '0.05']], value: '0.0005' }, function (v) { st.wd = +v; });
    var tb = button(ui.ctl, '▶ train', function () { if (timer) stop(); else start(); }, true);
    button(ui.ctl, 'new initialization', function () { st.seed++; restart(); });
    var ro = readouts(ui.view, [['ep', 'epochs (full-batch Adam)'], ['ls', 'training loss'], ['tr', 'training accuracy'], ['te', 'test accuracy']]);
    var box = svgBox(ui.view, 560, 270), nt = note(ui.view, ''), xr = [-1.6, 2.6], yr = [-1.2, 1.7];
    function restart() { stop(); net = makeNet(st.H, st.seed); hist = []; epoch = 0; draw(); }
    function start() { tb.textContent = '❚❚ pause'; (function loop() { for (var k = 0; k < 15; k++) { hist.push(netStep(net, D.X, D.y, st.act, st.lr, st.wd)); epoch++; } draw(); if (epoch >= 3000) { stop(); return; } timer = requestAnimationFrame(loop); })(); }
    function stop() { if (timer) cancelAnimationFrame(timer); timer = null; tb.textContent = '▶ train'; }
    function acc(S) { var c = 0; S.X.forEach(function (x, i) { if ((netForward(net, x, st.act).p > 0.5 ? 1 : 0) === S.y[i]) c++; }); return c / S.X.length; }
    function draw() {
      var A = frame(14, 10, 340, 236, xr, yr, { xt: [], yt: [] }), out = '';
      out += regions(function (x) { return netForward(net, x, st.act).p; }, A, xr, yr, 46, 32, 'var(--c1)', 'var(--c5)');
      out += P(contour0(function (x) { return netForward(net, x, st.act).p - 0.5; }, A, xr, yr, 46, 32), 'var(--ink)', { w: 1.8 });
      D.X.forEach(function (x, i) { if (x[0] < xr[0] || x[0] > xr[1] || x[1] < yr[0] || x[1] > yr[1]) return; out += C(A.X(x[0]), A.Y(x[1]), 2.4, D.y[i] ? 'var(--c5)' : 'var(--c1)', { stroke: 'var(--surface)', sw: 0.5 }); });
      out += R(14, 10, 340, 236, 'none', { stroke: 'var(--rule-2)' });
      var B = frame(392, 16, 150, 200, [0, Math.max(100, epoch)], [0, 0.8], { xl: 'epoch', yl: 'loss', nx: 3 }), o2 = B.axes();
      if (hist.length) { var xs = [], ys = []; for (var i = 0; i < hist.length; i += Math.max(1, Math.floor(hist.length / 200))) { xs.push(i + 1); ys.push(Math.min(0.8, hist[i])); } o2 += P(line(xs, ys, B), 'var(--acc)', { w: 1.8 }); }
      out += o2 + T(14, 264, st.H + ' hidden units · ' + (4 * st.H + 1) + ' parameters', { size: 9.5 });
      box.draw(out, 'Network decision regions and loss curve');
      ro('ep', String(epoch)); ro('ls', hist.length ? hist[hist.length - 1].toFixed(3) : '–'); ro('tr', acc(D).toFixed(3)); ro('te', acc(te).toFixed(3));
      nt.innerHTML = 'Each hidden unit computes g(w₀ + w₁x₁ + w₂x₂): with ReLU, a hinge along a line, so the boundary is built from straight pieces — one per unit, roughly. Backpropagation gives the gradient of the cross-entropy for all ' + (4 * st.H + 1) + ' weights at once. With K = 1 or 2 the network cannot bend enough; with K = 32 and no weight decay it can carve out individual points. A different initialization gives a different fit — the problem is not convex.';
    }
    ui.reset.addEventListener('click', function () { st = { H: 10, act: 'relu', lr: 0.03, wd: 0.0005, seed: 5 }; sh.set(10); sa.set('relu'); slr0.set('0.03'); swd.set('0.0005'); restart(); });
    restart();
  };

  // ------------------------------------------------------------ double descent (ch 10)
  LABS.ddescent = function (host) {
    var ui = shell(host, 'Double descent'), st = { lam: 0, sigma: 0.25, p: 40 }, cache = {};
    var sl = select(ui.ctl, { label: 'ridge penalty λ', options: [['0', '0 — minimum-norm least squares'], ['0.001', '0.001'], ['0.01', '0.01'], ['0.1', '0.1']], value: '0' }, function (v) { st.lam = +v; draw(); });
    var ss = slider(ui.ctl, { label: 'noise σ', min: 0, max: 0.6, step: 0.05, value: st.sigma, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.sigma = v; draw(); });
    var sp = slider(ui.ctl, { label: 'features used p', min: 1, max: 60, value: st.p }, function (v) { st.p = v; draw(); });
    var ro = readouts(ui.view, [['pp', 'test MSE at p'], ['p20', 'at p = n = 20'], ['p60', 'at p = 60'], ['mn', 'best p < 20']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function curve() { var k = st.lam + '|' + st.sigma; if (!cache[k]) cache[k] = ddCurve(60, 20, 40, 1, st.sigma, st.lam); return cache[k]; }
    function draw() {
      var c = curve(), ps = []; for (var i = 1; i <= 60; i++) ps.push(i);
      var ymin = Math.max(0.02, Math.min.apply(null, c) * 0.7), A = frame(50, 14, 480, 190, [1, 60], [ymin, Math.max(40, Math.max.apply(null, c) * 1.3)], { logy: true, xl: 'number of features p', yl: 'test MSE (log scale)', nx: 6 }), out = A.axes();
      out += R(A.X(1), 14, A.X(20) - A.X(1), 190, 'var(--c1)', { op: 0.05 }) + R(A.X(20), 14, A.X(60) - A.X(20), 190, 'var(--c6)', { op: 0.05 });
      out += L(A.X(20), 14, A.X(20), 204, 'var(--ink-3)', { dash: '4 3' }) + T(A.X(20) + 4, 26, 'p = n: interpolation threshold', { size: 9 }) + T(A.X(2), 26, 'p < n: classical regime', { size: 9 }) + T(A.X(59), 40, 'p > n: every fit interpolates', { anchor: 'end', size: 9 });
      out += P(line(ps, c, A), 'var(--acc)', { w: 2.2 }) + C(A.X(st.p), A.Y(c[st.p - 1]), 4.5, 'var(--ink)');
      out += L(A.X(1), A.Y(Math.max(st.sigma * st.sigma, ymin)), A.X(60), A.Y(Math.max(st.sigma * st.sigma, ymin)), 'var(--rule-2)', { dash: '2 3' });
      box.draw(out, 'Double descent curve');
      var best = Math.min.apply(null, c.slice(0, 19));
      ro('pp', fmt(c[st.p - 1], 3)); ro('p20', fmt(c[19], 2), c[19] > 3 * best ? 'bad' : ''); ro('p60', fmt(c[59], 3)); ro('mn', fmt(best, 3));
      nt.innerHTML = 'n = 20 observations, 60 Gaussian features with slowly decaying true coefficients; fit least squares on the first p. Up to p = n the curve is the familiar U. At p = n the fit must pass through all 20 points with no freedom left, and the variance explodes. Beyond it, infinitely many coefficient vectors interpolate and we take the one with <b>smallest norm</b> — an implicit ridge penalty — so error falls again. Add a small explicit λ and the spike disappears: regularization was the point all along.';
    }
    ui.reset.addEventListener('click', function () { st = { lam: 0, sigma: 0.25, p: 40 }; sl.set('0'); ss.set(0.25); sp.set(40); draw(); });
    draw();
  };

  // ------------------------------------------------------------ survival (ch 11)
  LABS.survival = function (host) {
    var ui = shell(host, 'Censoring & Kaplan–Meier'), st = { hr: 2, cf: 0.3, n: 60, seed: 4 }, h0 = 0.06, tmax = 36;
    var sh = slider(ui.ctl, { label: 'hazard ratio (group B ÷ A)', min: -1.4, max: 1.4, step: 0.05, value: Math.log(2), fmt: function (v) { return Math.exp(v).toFixed(2); } }, function (v) { st.hr = Math.exp(v); draw(); });
    var sc = slider(ui.ctl, { label: 'random censoring', min: 0, max: 0.8, step: 0.05, value: st.cf, fmt: function (v) { return (100 * v).toFixed(0) + ' % target'; } }, function (v) { st.cf = v; draw(); });
    var sn = slider(ui.ctl, { label: 'patients per group', min: 15, max: 250, step: 5, value: st.n }, function (v) { st.n = v; draw(); });
    button(ui.ctl, 'new trial', function () { st.seed++; draw(); });
    var ro = readouts(ui.view, [['ev', 'events · censored'], ['md', 'median survival A · B (months)'], ['w', 'log-rank W'], ['p', 'p-value']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function draw() {
      var hbar = h0 * (1 + st.hr) / 2, c = st.cf > 0 ? st.cf * hbar / (1 - st.cf) : 0, d = survSim(st.n, h0, st.hr, c, tmax, st.seed), A = frame(40, 14, 490, 190, [0, tmax], [0, 1.02], { xl: 'months since treatment', yl: 'estimated survival S(t)', yt: [0, 0.25, 0.5, 0.75, 1] }), out = A.axes();
      var kms = [0, 1].map(function (g) { return kaplanMeier(d.filter(function (x) { return x.g === g; })); }), cols = ['var(--c1)', 'var(--c5)'], gx = linspace(0, tmax, 80);
      [0, 1].forEach(function (g) { var hz = h0 * (g ? st.hr : 1); out += P(line(gx, gx.map(function (t) { return Math.exp(-hz * t); }), A), cols[g], { w: 1, dash: '3 3', op: 0.8 }); });
      kms.forEach(function (km, g) { var pts = km.steps.map(function (s) { return [s.t, s.s]; }); pts.push([tmax, pts[pts.length - 1][1]]); out += P(stepPath(pts, A), cols[g], { w: 2.2 }); km.cens.forEach(function (cc) { out += L(A.X(cc.t), A.Y(cc.s) - 4, A.X(cc.t), A.Y(cc.s) + 4, cols[g], { w: 1.2 }); }); });
      out += L(A.X(0), A.Y(0.5), A.X(tmax), A.Y(0.5), 'var(--rule-2)', { dash: '2 3' });
      out += legend(44, 246, [['var(--c1)', 'group A (Kaplan–Meier)'], ['var(--c5)', 'group B'], ['var(--ink-3)', 'true S(t)', 'dash']], 160) + T(530, 246, '| = censored', { anchor: 'end', size: 9.5 });
      box.draw(out, 'Kaplan–Meier curves');
      var lr = logRank(d), ev = d.filter(function (x) { return x.d; }).length;
      ro('ev', ev + ' · ' + (d.length - ev)); ro('md', (kms[0].median ? kms[0].median.toFixed(1) : '> ' + tmax) + ' · ' + (kms[1].median ? kms[1].median.toFixed(1) : '> ' + tmax)); ro('w', lr.W.toFixed(2)); ro('p', lr.p < 1e-4 ? lr.p.toExponential(1) : lr.p.toFixed(4), lr.p < 0.05 ? 'good' : '');
      nt.innerHTML = 'Exponential survival times with hazard ' + h0 + '/month in group A and ' + (h0 * st.hr).toFixed(3) + ' in group B; independent random censoring plus the end of the study at ' + tmax + ' months. Each tick is a patient who left the study alive: they count in the risk set until they leave, then drop out without a step down. More censoring means fewer events and wider uncertainty, but <b>no bias</b> — the curves stay close to the truth. Set the hazard ratio to 1 and the log-rank p-value is uniform: about one trial in twenty is “significant”.';
    }
    ui.reset.addEventListener('click', function () { st = { hr: 2, cf: 0.3, n: 60, seed: 4 }; sh.set(Math.log(2)); sc.set(0.3); sn.set(60); draw(); });
    draw();
  };

  // ------------------------------------------------------------ PCA (ch 12)
  LABS.pca = function (host) {
    var ui = shell(host, 'Find the first principal component'), st = { rho: 0.75, th: 10, snap: false };
    var sr = slider(ui.ctl, { label: 'correlation of the two variables', min: 0, max: 0.97, step: 0.01, value: st.rho, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.rho = v; draw(); });
    var sth = slider(ui.ctl, { label: 'direction of the line θ', min: 0, max: 180, value: st.th, fmt: function (v) { return v + '°'; } }, function (v) { st.th = v; draw(); });
    button(ui.ctl, 'snap to PC1', function () { st.snap = true; draw(); });
    var ro = readouts(ui.view, [['v', 'variance of projections'], ['d', 'mean squared distance to the line'], ['l1', 'λ₁ (variance along PC1)'], ['pve', 'PVE of PC1']]);
    var box = svgBox(ui.view, 560, 260), nt = note(ui.view, '');
    function draw() {
      var r = rng(8), Pts = []; for (var i = 0; i < 70; i++) { var a = randn(r), b = randn(r); Pts.push([1.4 * a, 1.4 * (st.rho * a + Math.sqrt(1 - st.rho * st.rho) * b) * 0.8]); }
      var pc = pca2(Pts), pcAng = (Math.atan2(pc.v1[1], pc.v1[0]) * 180 / Math.PI + 180) % 180;
      if (st.snap) { st.th = Math.round(pcAng); sth.set(st.th); st.snap = false; }
      var th = st.th * Math.PI / 180, c = Math.cos(th), s = Math.sin(th), A = frame(14, 10, 300, 240, [-4.2, 4.2], [-3.4, 3.4], { xt: [], yt: [] }), out = '<defs><clipPath id="' + host.id + '-clip"><rect x="14" y="10" width="300" height="240"/></clipPath></defs><g clip-path="url(#' + host.id + '-clip)">';
      out += L(A.X(-4.2), A.Y(0), A.X(4.2), A.Y(0), 'var(--rule)') + L(A.X(0), A.Y(-3.4), A.X(0), A.Y(3.4), 'var(--rule)');
      out += L(A.X(pc.mu[0] - 5 * pc.v1[0]), A.Y(pc.mu[1] - 5 * pc.v1[1]), A.X(pc.mu[0] + 5 * pc.v1[0]), A.Y(pc.mu[1] + 5 * pc.v1[1]), 'var(--c2)', { dash: '2 4', w: 1 });
      var tot = 0, dist = 0;
      Pts.forEach(function (p) { var u = p[0] - pc.mu[0], v = p[1] - pc.mu[1], z = u * c + v * s, q = [pc.mu[0] + z * c, pc.mu[1] + z * s]; dist += (u - z * c) * (u - z * c) + (v - z * s) * (v - z * s); tot += u * u + v * v; out += L(A.X(p[0]), A.Y(p[1]), A.X(q[0]), A.Y(q[1]), 'var(--c5)', { op: 0.45 }) + C(A.X(p[0]), A.Y(p[1]), 2.6, 'var(--ink-3)') + C(A.X(q[0]), A.Y(q[1]), 2, 'var(--acc)'); });
      out += L(A.X(pc.mu[0] - 5 * c), A.Y(pc.mu[1] - 5 * s), A.X(pc.mu[0] + 5 * c), A.Y(pc.mu[1] + 5 * s), 'var(--acc)', { w: 2.2 }) + '</g>' + R(14, 10, 300, 240, 'none', { stroke: 'var(--rule-2)' });
      var thg = linspace(0, 180, 91), vv = thg.map(function (t) { return projVar(Pts, pc.mu, t * Math.PI / 180); }), B = frame(356, 18, 185, 200, [0, 180], [0, Math.max.apply(null, vv) * 1.1], { xt: [0, 45, 90, 135, 180], xl: 'θ (degrees)', yl: 'variance of projections' }), o2 = B.axes();
      o2 += P(line(thg, vv, B), 'var(--acc)', { w: 2 }) + L(B.X(pcAng), 18, B.X(pcAng), 218, 'var(--c2)', { dash: '3 3' }) + C(B.X(st.th), B.Y(projVar(Pts, pc.mu, th)), 4, 'var(--ink)');
      out += o2; box.draw(out, 'Projection onto a line');
      var n = Pts.length - 1, vproj = projVar(Pts, pc.mu, th);
      ro('v', vproj.toFixed(3)); ro('d', (dist / n).toFixed(3)); ro('l1', pc.l1.toFixed(3)); ro('pve', (pc.l1 / (pc.l1 + pc.l2) * 100).toFixed(1) + ' %');
      nt.innerHTML = 'The accent line is a candidate direction; red segments are the distances from each point to it. Its variance plus the mean squared distance is constant (' + (tot / n).toFixed(3) + ', the total variance), so the direction that <b>maximises the variance of the projections</b> is the same one that <b>minimises the squared distances</b> — the first principal component (dotted green, at ' + pcAng.toFixed(0) + '°). As the correlation rises, PC1 captures more of the total.';
    }
    ui.reset.addEventListener('click', function () { st = { rho: 0.75, th: 10, snap: false }; sr.set(0.75); sth.set(10); draw(); });
    draw();
  };

  // ------------------------------------------------------------ K-means (ch 12)
  LABS.kmeans = function (host) {
    var ui = shell(host, 'K-means, step by step'), st = { K: 3, seed: 1, spread: 0.7 }, X, lab, C0, phase, it, hist;
    var sK = slider(ui.ctl, { label: 'K (clusters)', min: 1, max: 8, value: st.K }, function (v) { st.K = v; init(); });
    var sS = slider(ui.ctl, { label: 'spread of the blobs', min: 0.3, max: 1.4, step: 0.05, value: st.spread, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.spread = v; makeData(); init(); });
    var bStep = button(ui.ctl, 'step', function () { step(); draw(); }, true);
    button(ui.ctl, 'run to convergence', function () { for (var g = 0; g < 100 && phase !== 'done'; g++) step(); draw(); });
    button(ui.ctl, 'new random start', function () { st.seed++; init(); });
    var ro = readouts(ui.view, [['it', 'iteration'], ['ph', 'next step'], ['w', 'within-cluster variation'], ['b', 'best of 20 random starts']]);
    var box = svgBox(ui.view, 560, 260), nt = note(ui.view, ''), best = null;
    function makeData() { X = blobs(150, [[-1.8, -1], [1.6, -1.2], [0, 1.6], [2.2, 1.8]], st.spread, 7); }
    function init() { lab = kmeansInit(X, st.K, st.seed); C0 = centroids(X, lab, st.K); phase = 'assign'; it = 0; hist = [wcss(X, lab, C0)]; best = Math.min.apply(null, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19].map(function (s) { return kmeansRun(X, st.K, 100 + s).w; })); draw(); }
    function step() { if (phase === 'done') return; if (phase === 'assign') { var nl = assign(X, C0), ch = 0; nl.forEach(function (v, i) { if (v !== lab[i]) ch++; }); lab = nl; it++; phase = ch || it === 1 ? 'update' : 'done'; } else { C0 = centroids(X, lab, st.K); phase = 'assign'; } hist.push(wcss(X, lab, C0)); }
    function draw() {
      var A = frame(14, 10, 330, 240, [-4, 4.4], [-3.4, 3.8], { xt: [], yt: [] }), out = '';
      X.forEach(function (x, i) { out += C(A.X(x[0]), A.Y(x[1]), 3, CL[lab[i] % 8], { op: 0.8 }); });
      C0.forEach(function (c, k) { out += L(A.X(c[0]) - 7, A.Y(c[1]) - 7, A.X(c[0]) + 7, A.Y(c[1]) + 7, 'var(--ink)', { w: 3.5 }) + L(A.X(c[0]) - 7, A.Y(c[1]) + 7, A.X(c[0]) + 7, A.Y(c[1]) - 7, 'var(--ink)', { w: 3.5 }) + L(A.X(c[0]) - 6, A.Y(c[1]) - 6, A.X(c[0]) + 6, A.Y(c[1]) + 6, CL[k % 8], { w: 2 }) + L(A.X(c[0]) - 6, A.Y(c[1]) + 6, A.X(c[0]) + 6, A.Y(c[1]) - 6, CL[k % 8], { w: 2 }); });
      out += R(14, 10, 330, 240, 'none', { stroke: 'var(--rule-2)' });
      var B = frame(386, 18, 155, 200, [0, Math.max(6, hist.length - 1)], [0, Math.max.apply(null, hist) * 1.1], { xl: 'step', yl: 'within-cluster SS', nx: 3 }), o2 = B.axes(), xs = hist.map(function (_, i) { return i; });
      o2 += P(line(xs, hist, B), 'var(--acc)', { w: 2 }) + L(B.X(0), B.Y(best), B.X(Math.max(6, hist.length - 1)), B.Y(best), 'var(--c2)', { dash: '3 3' });
      out += o2; box.draw(out, 'K-means iterations');
      ro('it', String(it)); ro('ph', phase === 'done' ? 'converged' : (phase === 'assign' ? 'assign points to nearest centroid' : 'move centroids to cluster means')); ro('w', hist[hist.length - 1].toFixed(2)); ro('b', best.toFixed(2), Math.abs(hist[hist.length - 1] - best) < 1e-6 && phase === 'done' ? 'good' : '');
      bStep.disabled = phase === 'done';
      nt.innerHTML = 'Start from a random cluster label for every point. <b>Update</b>: each centroid moves to the mean of its points. <b>Assign</b>: each point joins its nearest centroid. Neither step can increase the within-cluster sum of squares, so the curve only falls — but it stops at a <b>local</b> optimum. Try a few random starts with K = 4: some get stuck above the best solution (dashed). That is why software runs many starts (n_init) and keeps the best.';
    }
    ui.reset.addEventListener('click', function () { st = { K: 3, seed: 1, spread: 0.7 }; sK.set(3); sS.set(0.7); makeData(); init(); });
    makeData(); init();
  };

  // ------------------------------------------------------------ hierarchical clustering (ch 12)
  LABS.hclust = function (host) {
    var ui = shell(host, 'Linkage & the dendrogram'), st = { link: 'complete', cut: 0.5 }, X = blobs(16, [[-1.5, -0.8], [1.4, -1], [0, 1.4]], 0.55, 21);
    var sl = select(ui.ctl, { label: 'linkage', options: [['complete', 'complete (max)'], ['average', 'average (mean)'], ['single', 'single (min)'], ['centroid', 'centroid']], value: st.link }, function (v) { st.link = v; draw(); });
    var sc = slider(ui.ctl, { label: 'cut height (fraction of the tree)', min: 0, max: 1, step: 0.01, value: st.cut, fmt: function (v) { return (100 * v).toFixed(0) + ' %'; } }, function (v) { st.cut = v; draw(); });
    var ro = readouts(ui.view, [['k', 'clusters at the cut'], ['h', 'cut height'], ['top', 'height of the final fusion']]);
    var box = svgBox(ui.view, 560, 260), nt = note(ui.view, '');
    function draw() {
      var M = hclustFit(X, st.link), n = X.length, top = Math.max.apply(null, M.map(function (m) { return m.h; })), h = st.cut * top * 1.02, lab = cutTree(M, n, h), K = Math.max.apply(null, lab) + 1;
      var A = frame(14, 10, 230, 230, [-3.2, 3.2], [-2.8, 3.2], { xt: [], yt: [] }), out = R(14, 10, 230, 230, 'none', { stroke: 'var(--rule-2)' });
      X.forEach(function (x, i) { out += C(A.X(x[0]), A.Y(x[1]), 8, CL[lab[i] % 8], { op: 0.85 }) + T(A.X(x[0]), A.Y(x[1]) + 3, String(i + 1), { anchor: 'middle', size: 8, fill: 'var(--surface)', weight: 700 }); });
      // dendrogram: order leaves by DFS of the merge tree
      var kids = {}, order = []; M.forEach(function (m) { kids[m.id] = [m.a, m.b, m.h]; });
      (function dfs(id) { if (id < n) { order.push(id); return; } dfs(kids[id][0]); dfs(kids[id][1]); })(M[M.length - 1].id);
      var B = frame(290, 14, 255, 210, [0, n - 1], [0, top * 1.05], { xt: [], xl: '', yl: 'fusion height' }), o2 = B.axes(), xpos = {}, ypos = {};
      order.forEach(function (id, k) { xpos[id] = k; ypos[id] = 0; o2 += T(B.X(k), 238, String(id + 1), { anchor: 'middle', size: 8.5, fill: CL[lab[id] % 8] }); });
      M.forEach(function (m) { var xa = xpos[m.a], xb = xpos[m.b], c = m.h <= h ? 'var(--ink-2)' : 'var(--ink-3)'; o2 += L(B.X(xa), B.Y(ypos[m.a]), B.X(xa), B.Y(m.h), c, { w: 1.3 }) + L(B.X(xb), B.Y(ypos[m.b]), B.X(xb), B.Y(m.h), c, { w: 1.3 }) + L(B.X(xa), B.Y(m.h), B.X(xb), B.Y(m.h), c, { w: 1.3 }); xpos[m.id] = (xa + xb) / 2; ypos[m.id] = m.h; });
      o2 += L(B.X(0) - 6, B.Y(h), B.X(n - 1) + 6, B.Y(h), 'var(--acc)', { w: 1.8, dash: '5 3' }) + T(B.X(n - 1) + 6, B.Y(h) - 4, 'cut', { anchor: 'end', size: 9, fill: 'var(--acc)' });
      out += o2; box.draw(out, 'Dendrogram');
      ro('k', String(K)); ro('h', h.toFixed(2)); ro('top', top.toFixed(2));
      var inv = st.link === 'centroid' && M.some(function (m, i) { return i && m.h < M[i - 1].h - 1e-9; });
      nt.innerHTML = 'Agglomerative clustering fuses the two closest clusters at each step; the height of each horizontal bar is the dissimilarity at which they fused. One dendrogram gives every number of clusters — cut it lower for more. Points that fuse low are similar; two leaves that sit next to each other at the bottom need not be. ' + ({ complete: 'Complete linkage uses the farthest pair: compact, balanced clusters.', average: 'Average linkage uses the mean pairwise distance: a compromise.', single: 'Single linkage uses the closest pair, so clusters grow by chaining — often one big cluster and stragglers.', centroid: 'Centroid linkage uses the distance between means' + (inv ? ' — and here it produced an <b>inversion</b>, a fusion lower than the one before.' : '; it can produce inversions.') })[st.link];
    }
    ui.reset.addEventListener('click', function () { st = { link: 'complete', cut: 0.5 }; sl.set('complete'); sc.set(0.5); draw(); });
    draw();
  };

  // ------------------------------------------------------------ multiple testing (ch 13)
  LABS.fdr = function (host) {
    var ui = shell(host, 'Bonferroni, Holm & Benjamini–Hochberg'), st = { lm: 2.3, pi0: 0.8, mu: 3, a: 0.1, meth: 'bh', seed: 1, zoom: true };
    var smm = slider(ui.ctl, { label: 'number of tests m', min: 1, max: 3.3, step: 0.05, value: st.lm, fmt: function (v) { return String(Math.round(Math.pow(10, v))); } }, function (v) { st.lm = v; draw(); });
    var sp = slider(ui.ctl, { label: 'share of true nulls π₀', min: 0.5, max: 1, step: 0.01, value: st.pi0, fmt: function (v) { return (100 * v).toFixed(0) + ' %'; } }, function (v) { st.pi0 = v; draw(); });
    var smu = slider(ui.ctl, { label: 'effect size of real signals (z)', min: 0, max: 5, step: 0.1, value: st.mu, fmt: function (v) { return v.toFixed(1); } }, function (v) { st.mu = v; draw(); });
    var sa = slider(ui.ctl, { label: 'level α (FWER) or q (FDR)', min: 0.01, max: 0.25, step: 0.01, value: st.a, fmt: function (v) { return v.toFixed(2); } }, function (v) { st.a = v; draw(); });
    var sm = select(ui.ctl, { label: 'procedure', options: [['none', 'none (each test at α)'], ['bonferroni', 'Bonferroni'], ['holm', 'Holm'], ['bh', 'Benjamini–Hochberg']], value: st.meth }, function (v) { st.meth = v; draw(); });
    var sz = check(ui.ctl, { label: 'zoom to the smallest p-values', value: st.zoom }, function (v) { st.zoom = v; draw(); });
    button(ui.ctl, 'new data', function () { st.seed++; draw(); });
    var ro = readouts(ui.view, [['r', 'rejections R'], ['v', 'false rejections V'], ['fdp', 'false discovery proportion'], ['pw', 'power (share of real signals found)']]);
    var box = svgBox(ui.view, 560, 250), nt = note(ui.view, '');
    function draw() {
      var m = Math.round(Math.pow(10, st.lm)), sim = pvalSim(m, st.pi0, st.mu, st.seed), ps = sim.map(function (s) { return s.p; }), rej = reject(ps, st.meth, st.a), rs = {}; rej.forEach(function (i) { rs[i] = 1; });
      var ord = sim.map(function (s, i) { return [s.p, i]; }).sort(function (x, y) { return x[0] - y[0]; }), show = st.zoom ? Math.min(m, Math.max(10, Math.ceil(m * 0.15), rej.length + 8)) : m;
      var ymax = st.zoom ? Math.max(st.a * show / m * 1.6, ord[Math.min(show, m) - 1][0] * 1.05, st.a * 0.2) : 1, A = frame(50, 14, 480, 190, [0, show], [0, ymax], { xl: 'rank j of the sorted p-values', yl: 'p-value p₍ⱼ₎' }), out = A.axes();
      var js = linspace(0, show, 100);
      out += P(line(js, js.map(function (j) { return st.a * j / m; }), A), 'var(--c2)', { w: 1.6 }) + T(A.X(show) - 2, A.Y(Math.min(ymax, st.a * show / m)) - 5, 'BH: qj/m', { anchor: 'end', size: 9, fill: 'var(--c2)' });
      out += L(A.X(0), A.Y(st.a / m), A.X(show), A.Y(st.a / m), 'var(--c5)', { w: 1.4 }) + T(A.X(show) - 2, A.Y(st.a / m) + 11, 'Bonferroni α/m', { anchor: 'end', size: 9, fill: 'var(--c5)' });
      out += P(line(js.map(function (j) { return Math.max(1, j); }), js.map(function (j) { return st.a / (m + 1 - Math.max(1, j)); }), A), 'var(--c4)', { w: 1.2, dash: '4 3' });
      if (st.meth === 'none' && st.a <= ymax) out += L(A.X(0), A.Y(st.a), A.X(show), A.Y(st.a), 'var(--ink-3)', { dash: '2 3' });
      for (var k = 0; k < show; k++) { var o = ord[k], s = sim[o[1]], y0 = Math.min(o[0], ymax); out += C(A.X(k + 1), A.Y(y0), show > 400 ? 1.6 : 2.6, s.nul ? 'var(--ink-4)' : 'var(--acc)', rs[o[1]] ? { stroke: 'var(--ink)', sw: 1.2 } : {}); }
      out += legend(54, 246, [['var(--acc)', 'real signal', 'dot'], ['var(--ink-4)', 'true null', 'dot'], ['var(--c4)', 'Holm α/(m+1−j)', 'dash']], 120) + T(530, 246, 'ringed = rejected', { anchor: 'end', size: 9.5 });
      box.draw(out, 'Sorted p-values and rejection thresholds');
      var V = rej.filter(function (i) { return sim[i].nul; }).length, m1 = sim.filter(function (s) { return !s.nul; }).length, S = rej.length - V;
      ro('r', String(rej.length)); ro('v', String(V), V ? 'bad' : 'good'); ro('fdp', rej.length ? (V / rej.length).toFixed(3) : '0', rej.length && V / rej.length > st.a ? 'bad' : ''); ro('pw', m1 ? (S / m1).toFixed(3) : '–');
      nt.innerHTML = 'Sort the p-values and compare each with a threshold. Bonferroni’s is flat at α/m; Holm’s rises slowly (it is uniformly more powerful); <b>Benjamini–Hochberg</b> rejects everything up to the <i>last</i> p-value under the line qj/m, so it gains power as signals accumulate. Without any correction, testing ' + m + ' hypotheses at α = ' + st.a + ' makes at least one false positive essentially certain when many nulls are true (' + (fwerNoCorrection(Math.round(m * st.pi0), st.a)).toFixed(3) + ' for independent tests).';
    }
    ui.reset.addEventListener('click', function () { st = { lm: 2.3, pi0: 0.8, mu: 3, a: 0.1, meth: 'bh', seed: 1, zoom: true }; smm.set(2.3); sp.set(0.8); smu.set(3); sa.set(0.1); sm.set('bh'); sz.set(true); draw(); });
    draw();
  };

  // ---------------------------------------------------------------- hero
  function hero() {
    var fig = doc.getElementById('heroFig'), rg = doc.getElementById('heroRange'); if (!fig || !rg) return;
    var n = 50, xs = linspace(0, 1, n), f = TRUE_F.smooth, fv = xs.map(f), r = rng(3), sigma = 0.45, y = fv.map(function (v) { return v + sigma * randn(r); }), E = smootherBasis(n);
    function draw() {
      var df = 2.05 * Math.pow(45 / 2.05, +rg.value / 100), lam = lambdaForDf(E, df), fit = smoothApply(E, lam, y), bv = biasVar(fv, sigma, df), W = 520, H = 230;
      var A = frame(6, 8, W - 12, H - 16, [0, 1], [0.1, 4.1], { xt: [], yt: [] }), out = '';
      y.forEach(function (v, i) { out += L(A.X(xs[i]), A.Y(v), A.X(xs[i]), A.Y(fit[i]), 'var(--rule-2)') + C(A.X(xs[i]), A.Y(v), 3, 'var(--ink-3)'); });
      var gx = linspace(0, 1, 120); out += P(line(gx, gx.map(f), A), 'var(--ink-2)', { w: 1.4, dash: '5 4' }) + P(line(xs, fit, A), 'var(--acc)', { w: 2.6 });
      fig.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="A smoothing spline fit with ' + df.toFixed(1) + ' degrees of freedom">' + out + '</svg>';
      doc.getElementById('heroVal').textContent = df.toFixed(1); doc.getElementById('heroDf').textContent = df.toFixed(1) + ' df';
      doc.getElementById('heroTr').textContent = mse(y, fit).toFixed(3); doc.getElementById('heroTe').textContent = bv.test.toFixed(3);
      doc.getElementById('heroMsg').textContent = df < 4 ? 'underfit: high bias' : (df > 16 ? 'overfit: high variance' : 'about right');
    }
    rg.addEventListener('input', draw); draw();
  }

  root.MLLabs = LABS;
  function mount() {
    Array.prototype.forEach.call(doc.querySelectorAll('.lab[data-lab]'), function (host) {
      var f = LABS[host.getAttribute('data-lab')]; if (!f) return;
      try { f(host); } catch (e) { host.innerHTML = '<p class="lab-note">This lab failed to start: ' + esc(e.message) + '</p>'; if (root.console) console.error(e); }
    });
    hero();
  }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', mount); else mount();
})(typeof window !== 'undefined' ? window : this);
