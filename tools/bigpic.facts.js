/* [computed value, words in _data/bigpic.yml that contain it] */
module.exports = W => { const P = W.poly, n = x => x.toFixed(1); return [
  [W.D.length === 40 && 'Forty', 'Forty days make forty rows'], [n(W.line.b), '4.6 ice creams per degree'], [Math.round(W.line.rmse), 'A typical gap is 16 ice creams'], [n(W.boot.lo), 'between 3.9'], [n(W.boot.hi), 'and 5.3'],
  [n(P[0].tr), 'falls from 15.8'], [n(P[11].tr), 'to 7.9'], [n(P[11].te), 'rises again, to 19.8'], [W.bestd, 'The valley lies at degree 5'], [W.cvbest, 'it picks degree 3'],
  [n(W.logit.half), 'At 25.0 degrees'], [['none', 'one', 'two', 'three', 'four'][W.logit.fn], 'one missed'], [['none', 'one', 'two', 'three', 'four'][W.logit.fp], 'three false alarms'], [W.logit.fn + W.logit.fp === 4 && 'Four', 'Four of the forty days are judged wrongly'],
  [W.lassoFirst[0].join() === '0' && W.lassoFirst[5].join() === '0,1' && 'only the temperature', 'only the temperature stays'], [W.peak.toFixed(0), 'highest at 29 degrees'], [n(W.tree.c), 'Warmer than 23.7 degrees'], [W.tree.r.v === 's' && Math.abs(W.tree.r.c - 7.5) < .1 && 'seven and a half', 'more than seven and a half hours of sun'],
  [n(W.treeErr), 'off by 14.4'], [n(W.forestErr), 'together by 12.9'], [W.svm.n, 'Only the 19 circled days'], [40 - W.svm.n, 'throw the other 21 away'], [W.net.size, 'It has 25 numbers'], [W.net.wrong, 'Now 3 days'], [W.svm.wrong, 'instead of 5'],
  [W.cens, 'On 25 of the 40 days'], [n(W.naive), 'you get 4.6 hours'], [n(W.median), 'says 6.9 hours'], [W.false5, '3 of them pass'], [W.bonf === 0 && 'none', 'none is left']]; };
