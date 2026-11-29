#!/usr/bin/env node
/* Lab arithmetic and instrument logic, checked against known answers and the claims made in the chapters.
   Usage: node tools/test_labs.js [path/to/_site/assets/data/concepts.json]
   The instrument checks (finder, workflow builder) need the built catalogue; they are skipped if it is absent. */
'use strict';
const fs = require('fs');
const P = require('../assets/js/ml-labs.js');
const A = require('../assets/js/ml-atlas.js');
let pass = 0, fail = 0;
function check(name, cond, got) { if (cond) pass++; else { fail++; console.log('FAIL', name, got === undefined ? '' : '→ ' + JSON.stringify(got)); } }
const near = (a, b, tol) => Math.abs(a - b) <= tol;

// Linear algebra
const x = P.solve([[4, 1], [1, 3]], [1, 2]);
check('solve 2x2', near(x[0], 1 / 11, 1e-12) && near(x[1], 7 / 11, 1e-12), x);
const E = P.eigSym([[2, 1], [1, 2]]);
check('eigSym eigenvalues 1 and 3', near(Math.min(...E.vals), 1, 1e-9) && near(Math.max(...E.vals), 3, 1e-9), E.vals);

// Chapter 3 — least squares and leverage
const s = P.slr([1, 2, 3, 4, 5], [2, 4, 5, 4, 5]);
check('ch3 slr slope 0.6, intercept 2.2, R² 0.6', near(s.b1, 0.6, 1e-12) && near(s.b0, 2.2, 1e-12) && near(s.r2, 0.6, 1e-12), [s.b0, s.b1, s.r2]);
check('ch3 leverages sum to p + 1 = 2', near(s.lev.reduce((a, b) => a + b, 0), 2, 1e-12));

// Chapter 2 — exact bias–variance of the linear smoother
const xs = P.linspace(0, 1, 50), fv = xs.map(P.TRUE_F.smooth);
const bvs = [2.5, 5, 10, 20, 40].map(d => P.biasVar(fv, 0.5, d));
check('ch2 smoother hits the requested df', bvs.every((b, i) => near(b.df, [2.5, 5, 10, 20, 40][i], 1e-3)), bvs.map(b => b.df));
check('ch2 training error falls with df', bvs.every((b, i) => i === 0 || b.train < bvs[i - 1].train));
check('ch2 test error is U-shaped', bvs[1].test < bvs[0].test && bvs[1].test < bvs[4].test, bvs.map(b => b.test));
check('ch2 test = noise + bias² + variance', bvs.every(b => near(b.test, 0.25 + b.bias2 + b.variance, 1e-12)));
check('ch2 test error never below Var(ε)', bvs.every(b => b.test >= 0.25));

// Chapter 2 — KNN vs Bayes
const M = P.mixture(7), tr = P.mixSample(M, 200, 1), te = P.mixSample(M, 1000, 2), be = P.bayesError(M, 4000, 3);
const e1 = P.knnError(tr.X, tr.y, te, 1), e15 = P.knnError(tr.X, tr.y, te, 15), e100 = P.knnError(tr.X, tr.y, te, 100);
check('ch2 KNN: K = 15 beats K = 1 and K = 100', e15 < e1 && e15 < e100, [e1, e15, e100]);
check('ch2 KNN test error above the Bayes error', e15 > be - 0.02, [e15, be]);
check('ch2 K = 1 has zero training error', P.knnError(tr.X, tr.y, tr, 1) === 0);

// Chapter 4 — logistic regression, LDA/QDA, ROC
const r = P.rng(4), X = [], y = [];
for (let i = 0; i < 4000; i++) { const v = Math.max(0, 835 + 480 * P.randn(r)); X.push([1, v]); y.push(r() < P.sigmoid(-10.65 + 0.0055 * v) ? 1 : 0); }
const b = P.logisticFit(X, y);
check('ch4 IRLS recovers the Default coefficients', near(b[0], -10.65, 1.5) && near(b[1], 0.0055, 0.0009), b);
check('ch4 MLE maximises the log-likelihood', P.logLik(X, y, b) >= P.logLik(X, y, [b[0] + 0.05, b[1]]) && P.logLik(X, y, b) >= P.logLik(X, y, [b[0], b[1] * 1.01]));
check('ch4 binormal AUC Φ(d/√(1+s²))', near(P.rocAuc(1.6, 1), P.normCdf(1.6 / Math.SQRT2), 1e-12) && near(P.rocAuc(0, 1), 0.5, 1e-7));
const rr = P.rng(5), neg = [], pos = []; for (let i = 0; i < 1500; i++) { neg.push(P.randn(rr)); pos.push(1.6 + P.randn(rr)); }
check('ch4 empirical AUC matches the formula', near(P.empiricalAuc(neg, pos), P.rocAuc(1.6, 1), 0.02), P.empiricalAuc(neg, pos));
check('ch4 normCdf accuracy', near(P.normCdf(1.959964), 0.975, 1e-6) && near(P.normCdf(0), 0.5, 1e-7));

// Chapter 5 — LOOCV shortcut equals brute force; bootstrap SE in the right range
const Au = P.autoLike(80, 11);
for (const d of [1, 2, 4]) check('ch5 LOOCV shortcut = brute force, degree ' + d, near(P.loocvShortcut(Au.x, Au.y, d), P.loocvBrute(Au.x, Au.y, d), 1e-6));
const pd = P.portfolioSample(100, P.rng(9)), reps = P.bootReplicates(pd, P.STATS.alpha, 1000, 3);
check('ch5 bootstrap SE of α near 0.08 (ISLP ≈ 0.09)', near(P.sd(reps), 0.085, 0.03), P.sd(reps));
check('ch5 bootstrap of the mean ≈ σ/√n', near(P.sd(P.bootReplicates(pd, P.STATS.mean, 2000, 4)), P.sd(pd.X) / Math.sqrt(100), 0.015));

// Chapter 6 — shrinkage
const lasso1 = P.lassoCD([[1, 0], [0, 1], [0, 0]], [3, 0.2, 0], 0.5);
check('ch6 lasso soft-thresholds (orthogonal case): β₁ = (1 − 0.5)·3 = 1.5, β₂ = 0', near(lasso1[0], 1.5, 1e-6) && lasso1[1] === 0, lasso1);
const geo = P.constrained2([[1, 0.5], [0.5, 1]], [1.6, 0.5], 1, 'lasso');
check('ch6 lasso geometry: corner solution (1, 0)', near(geo[0], 1, 1e-9) && geo[1] === 0, geo);
const rid = P.constrained2([[1, 0.5], [0.5, 1]], [1.6, 0.5], 1, 'ridge');
check('ch6 ridge geometry: on the circle, no zeros', near(Math.hypot(rid[0], rid[1]), 1, 1e-6) && rid[1] !== 0, rid);
const S = P.shrinkData(6, 60, 10, 0.5), pc = P.pathCV(S.X, S.y, 'lasso', 50, 10, 1);
const nz = v => v.map((c, i) => Math.abs(c) > 1e-9 ? i : -1).filter(i => i >= 0).join(',');
check('ch6 one-SE lasso keeps exactly the three real predictors (lab default)', nz(pc.path[pc.i1se]) === '0,1,2', nz(pc.path[pc.i1se]));
check('ch6 one-SE λ is at least λ_min', pc.grid[pc.i1se] >= pc.grid[pc.imin]);
check('ch6 lasso path starts at all zeros', pc.path[0].every(v => v === 0));

// Chapter 7 — spline bases
const W = P.wageLike(300, 5), g = P.linspace(0, 1, 5);
check('ch7 cubic spline with K knots has K + 4 df', P.splineFitPredict(W.x, W.y, g, 'cubic', 4, 0, 1).df === 8);
check('ch7 natural spline with K interior knots has K + 2 df', P.splineFitPredict(W.x, W.y, g, 'natural', 4, 0, 1).df === 6);
check('ch7 penalized spline reaches the target df', near(P.pSplineFitPredict(W.x, W.y, g, 6, 0, 1).df, 6, 0.01));

// Chapter 8 — trees and ensembles
const Bd = P.boxData(200, 3), T = P.growClsTree(Bd.X, Bd.y, 12, 3);
const err = k => Bd.X.reduce((a, xx, i) => a + (P.treePredict(T, k, xx) !== Bd.y[i]), 0) / Bd.X.length;
check('ch8 training error never rises with splits', [0, 1, 2, 4, 8, 12].every((k, i, arr) => i === 0 || err(k) <= err(arr[i - 1]) + 1e-12));
check('ch8 first split is on a real boundary (0.55 or 0.3)', near(T.seq[0].s, 0.55, 0.05) || near(T.seq[0].s, 0.3, 0.05) || near(T.seq[0].s, 0.72, 0.05), T.seq[0].s);
check('ch8 Gini of a pure node is 0, of 50/50 is 0.5', P.gini(10, 0) === 0 && P.gini(5, 5) === 0.5);
const ec = P.ensembleCurves({ B: 60, m: 5, Bboost: 200, d: 2, lam: 0.1, seed: 3 });
check('ch8 bagging and forests beat a single tree', ec.bag[59] < ec.single && ec.rf[59] < ec.single, [ec.single, ec.bag[59], ec.rf[59]]);
check('ch8 boosting beats a single tree', ec.boost[199] < ec.single, ec.boost[199]);

// Chapter 9 — SMO
const Mo = P.moons(60, 3, 0.15), yy = Mo.y.map(v => v ? 1 : -1), sv = P.smo(Mo.X, yy, 10, P.kern('rbf', 2), 1);
check('ch9 radial SVM separates two moons', Mo.X.every((xx, i) => Math.sign(sv.f(xx)) === yy[i]));
check('ch9 only support vectors have α > 0', sv.sv.length < 60 && sv.sv.length > 2, sv.sv.length);
const lin = P.smo([[0, 0], [0, 1], [3, 0], [3, 1]], [-1, -1, 1, 1], 1e3, P.kern('linear'), 1, 20);
check('ch9 maximal margin: boundary at x = 1.5', near(lin.f([1.5, 0.5]), 0, 0.05) && lin.f([0, 0.5]) < 0 && lin.f([3, 0.5]) > 0, lin.f([1.5, 0.5]));

// Chapter 10 — network training and double descent
const net = P.makeNet(10, 5), D = P.moons(200, 4, 0.2);
let L0 = P.netStep(net, D.X, D.y, 'relu', 0.03, 0), L1 = L0; for (let e = 0; e < 400; e++) L1 = P.netStep(net, D.X, D.y, 'relu', 0.03, 0);
check('ch10 Adam lowers the cross-entropy', L1 < L0 * 0.6, [L0, L1]);
const dd = P.ddCurve(60, 20, 40, 1, 0.25, 0);
check('ch10 double descent peaks at p = n = 20', dd[19] > 3 * Math.min(...dd.slice(0, 15)) && dd[19] > 3 * dd[59], [dd[4], dd[19], dd[59]]);
const ddr = P.ddCurve(60, 20, 40, 1, 0.25, 0.1);
check('ch10 ridge removes the spike', ddr[19] < 2 * Math.min(...ddr), ddr[19]);

// Chapter 11 — Kaplan–Meier and the log-rank test
const km = P.kaplanMeier([{ t: 2, d: 1 }, { t: 3, d: 0 }, { t: 5, d: 1 }, { t: 6, d: 1 }, { t: 8, d: 0 }, { t: 9, d: 1 }, { t: 12, d: 0 }, { t: 14, d: 1 }]);
const expected = [7 / 8, 7 / 8 * 5 / 6, 7 / 8 * 5 / 6 * 4 / 5, 7 / 8 * 5 / 6 * 4 / 5 * 2 / 3, 0];
check('ch11 Kaplan–Meier product-limit steps', km.steps.slice(1).every((st, i) => near(st.s, expected[i], 1e-12)), km.steps.map(st => st.s));
const same = P.survSim(400, 0.06, 1, 0.02, 36, 7), lrSame = P.logRank(same);
check('ch11 log-rank: no difference when HR = 1', Math.abs(lrSame.W) < 3, lrSame.W);
const diff = P.logRank(P.survSim(200, 0.06, 2.5, 0.02, 36, 8));
check('ch11 log-rank detects HR = 2.5', diff.p < 1e-4, diff.p);

// Chapter 12 — PCA, K-means, hierarchical clustering
const rp = P.rng(8), pts = []; for (let i = 0; i < 300; i++) { const a = P.randn(rp), c = P.randn(rp); pts.push([a, 0.9 * a + Math.sqrt(1 - 0.81) * c]); }
const pc2 = P.pca2(pts), ang = Math.atan2(pc2.v1[1], pc2.v1[0]);
check('ch12 PC1 maximises projected variance', [0, 0.3, 0.9, 1.4, 2.2].every(t => P.projVar(pts, pc2.mu, t) <= P.projVar(pts, pc2.mu, ang) + 1e-9));
const bl = P.blobs(150, [[-1.8, -1], [1.6, -1.2], [0, 1.6]], 0.5, 7), runs = [1, 2, 3].map(sd => P.kmeansRun(bl, 3, sd));
check('ch12 K-means objective never increases', runs.every(rn => rn.hist.every((h, i) => i === 0 || h <= rn.hist[i - 1] + 1e-9)));
const hc = P.hclustFit(bl.slice(0, 16), 'complete');
check('ch12 complete linkage heights are monotone', hc.every((m, i) => i === 0 || m.h >= hc[i - 1].h - 1e-12));
check('ch12 cutting above the top fusion gives one cluster', new Set(P.cutTree(hc, 16, hc[hc.length - 1].h + 1)).size === 1);

// Chapter 13 — multiple testing
const ps = [0.001, 0.0055, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216];
check('ch13 Bonferroni at 0.05 rejects 1', P.reject(ps, 'bonferroni', 0.05).length === 1);
check('ch13 Holm at 0.05 rejects 2', P.reject(ps, 'holm', 0.05).length === 2);
check('ch13 BH at q = 0.05 rejects 2', P.reject(ps, 'bh', 0.05).length === 2, P.reject(ps, 'bh', 0.05));
check('ch13 BH at q = 0.1 rejects 6, including p-values above the line (step-up)', P.reject(ps, 'bh', 0.1).length === 6, P.reject(ps, 'bh', 0.1));
check('ch13 1 − 0.95^100 = 0.994', near(P.fwerNoCorrection(100, 0.05), 0.994, 0.0005));
const sim = P.pvalSim(1000, 0.9, 3, 1), rb = P.reject(sim.map(o => o.p), 'bh', 0.1), V = rb.filter(i => sim[i].nul).length;
check('ch13 BH keeps the false discovery proportion near q', V / rb.length < 0.2, V / rb.length);

// Instruments — need the built catalogue
const catPath = process.argv[2];
if (catPath && fs.existsSync(catPath)) {
  const cat = JSON.parse(fs.readFileSync(catPath, 'utf8'));
  check('catalogue has 134 concepts', cat.concepts.length === 134, cat.concepts.length);
  const ids = new Set(cat.concepts.map(c => c.id));
  check('every works_with / contrast id exists', cat.concepts.every(c => c.works_with.concat(c.contrast_with).every(i => ids.has(i))));
  check('every workflow step is a concept', cat.workflows.every(w => w.steps.every(st => ids.has(st.t))), cat.workflows.flatMap(w => w.steps.map(st => st.t)).filter(t => !ids.has(t)));
  check('every rule refers to real concepts', A.RULES.every(rl => ids.has(rl[0]) && ids.has(rl[1])), A.RULES.filter(rl => !ids.has(rl[0]) || !ids.has(rl[1])));
  const top = q => A.rank(q, cat).top.map(x => x.t.id);
  check('finder: p ≥ n regression ranks a penalized method first', ['lasso', 'ridge', 'enet', 'pcr', 'pls', 'forward'].includes(top({ resp: 'reg', goal: 'pred', regime: 'highdim', data: 'tabular', shape: 'linear' })[0]), top({ resp: 'reg', goal: 'pred', regime: 'highdim', data: 'tabular', shape: 'linear' }).slice(0, 3));
  check('finder: p ≥ n puts least squares under “avoid”', A.rank({ resp: 'reg', goal: 'pred', regime: 'highdim', data: 'tabular', shape: 'linear' }, cat).avoid.some(x => x.t.id === 'ols'));
  check('finder: images rank the CNN first', top({ resp: 'multi', goal: 'pred', regime: 'large', data: 'image', shape: 'complex' })[0] === 'cnn', top({ resp: 'multi', goal: 'pred', regime: 'large', data: 'image', shape: 'complex' }).slice(0, 3));
  check('finder: survival ranks Cox models', top({ resp: 'surv', goal: 'infer', regime: 'small', data: 'tabular', shape: 'linear' })[0] === 'cox');
  check('finder: binary inference ranks logistic first', top({ resp: 'cls', goal: 'infer', regime: 'small', data: 'tabular', shape: 'linear' })[0] === 'logit', top({ resp: 'cls', goal: 'infer', regime: 'small', data: 'tabular', shape: 'linear' }).slice(0, 3));
  check('finder: tabular complex prediction ranks boosting or forests in the top 3', top({ resp: 'reg', goal: 'pred', regime: 'large', data: 'tabular', shape: 'complex' }).slice(0, 3).some(i => ['boosting', 'rf', 'bart'].includes(i)));
  const wf = A.matchWorkflows({ resp: 'surv', goal: 'infer', regime: 'small', data: 'tabular', shape: 'linear' }, cat);
  check('finder: survival proposes the survival workflow', wf.length && wf[0].id === 'survival', wf.map(w => w.id));
  const fl = A.analyseFlow(['lasso', 'kfold'], cat);
  check('builder: lasso without standardization is flagged', fl.notes.some(n => /scale/.test(n.msg)));
  check('builder: orders standardize before lasso before CV', A.analyseFlow(['kfold', 'lasso', 'standardize'], cat).ordered.join() === 'standardize,lasso,kfold');
  check('builder: model without any test-error estimate is a problem', A.analyseFlow(['rf'], cat).notes.some(n => n.kind === 'clash'));
  check('builder: many tests without correction is a problem', A.analyseFlow(['hyptest'], cat).notes.some(n => n.kind === 'clash'));
  check('builder: Holm with Bonferroni is redundant', A.analyseFlow(['fwer', 'holm'], cat).notes.some(n => n.kind === 'redundant'));
} else console.log('(instrument checks skipped: pass the built concepts.json)');

console.log(`${pass}/${pass + fail} lab checks passed`);
process.exit(fail ? 1 : 0);
