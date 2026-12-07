import { conformalKNNPvalueGrid, conformalPvalueGrid, extractIntervals, intervalsLength } from './conformal';

/**
 * Cross-validate k for the k-NN nonconformity score.
 *
 * Split: even-indexed bin points = calibration, odd-indexed = test.
 * For each candidate k = 1…knnMax and each test point i:
 *   - calibration set = even-indexed y values in i's bin
 *   - prediction set  = {y_h : p_kNN(y_h | calY, k) > epsilon}
 *   - record length(prediction set)  and  covered = (y_test ∈ prediction set)
 *
 * We optimise k by minimising average prediction set length over test points,
 * subject to achieved coverage ≥ 1−ε (the conformal guarantee handles this
 * in expectation, but finite-sample checks reveal the length–coverage tradeoff).
 *
 * @returns knnStar    argmin of avgLengthPerK
 * @returns avgLengthPerK  average prediction set length for k = 1…knnMax
 * @returns covPerK        empirical coverage for k = 1…knnMax
 */
export function selectKnnCV(
  y: number[],
  breakpoints: number[],
  epsilon: number,
  knnMax: number,
  nGrid = 600
): { knnStar: number; avgLengthPerK: number[]; covPerK: number[] } {
  const K = breakpoints.length - 1;

  // Pre-split each bin into cal (even) / test (odd) y-values.
  const calPerBin: number[][] = [];
  const testPerBin: number[][] = [];
  for (let b = 0; b < K; b++) {
    const cal: number[] = [], tst: number[] = [];
    for (let i = breakpoints[b]; i < breakpoints[b + 1]; i++) {
      (i % 2 === 0 ? cal : tst).push(y[i]);
    }
    calPerBin.push(cal);
    testPerBin.push(tst);
  }

  const avgLengthPerK: number[] = [];
  const covPerK: number[] = [];

  for (let k = 1; k <= knnMax; k++) {
    let totalLength = 0;
    let nCovered = 0;
    let nTest = 0;

    for (let b = 0; b < K; b++) {
      const calY = calPerBin[b];
      const testY = testPerBin[b];
      if (calY.length < k || testY.length === 0) continue;

      // Grid spanning calibration y-range ± 4 SD
      const mean = calY.reduce((s, v) => s + v, 0) / calY.length;
      let std = 0;
      for (const v of calY) std += (v - mean) ** 2;
      std = calY.length > 1 ? Math.sqrt(std / (calY.length - 1)) : 1;
      const lo = Math.min(...calY) - 4 * std;
      const hi = Math.max(...calY) + 4 * std;

      // Evaluate on grid + test points together (one call)
      const gridPts: number[] = new Array(nGrid);
      for (let i = 0; i < nGrid; i++) gridPts[i] = lo + (hi - lo) * (i / (nGrid - 1));

      const allQuery = [...gridPts, ...testY];
      const pvals = conformalKNNPvalueGrid(calY, allQuery, k);

      const pvGrid = pvals.slice(0, nGrid);
      const pvTest = pvals.slice(nGrid);

      const segs = extractIntervals(pvGrid, gridPts, epsilon);
      const len = intervalsLength(segs);

      for (let t = 0; t < testY.length; t++) {
        totalLength += len;
        if (pvTest[t] > epsilon) nCovered++;
        nTest++;
      }
    }

    avgLengthPerK.push(nTest > 0 ? totalLength / nTest : Infinity);
    covPerK.push(nTest > 0 ? nCovered / nTest : 0);
  }

  // k* = argmin average length (1-indexed)
  const minLen = Math.min(...avgLengthPerK);
  const knnStar = avgLengthPerK.indexOf(minLen) + 1;

  return { knnStar, avgLengthPerK, covPerK };
}

/**
 * Compute average prediction set length vs target coverage (1−ε) curves
 * for both k-NN (at k = knnStar) and CRPS, using the even/odd split.
 *
 * P-values are computed once per bin; lengths are derived by sweeping epsilon.
 * The resulting curves let us compare efficiency across coverage levels.
 *
 * @returns covGrid     target coverage values (1−ε), length nEps
 * @returns knnLengths  avg prediction set length for k-NN at each target
 * @returns crpsLengths avg prediction set length for CRPS at each target
 */
export function computeLengthCurves(
  y: number[],
  breakpoints: number[],
  knnStar: number,
  nEps = 30,
  nGrid = 500
): { covGrid: number[]; knnLengths: number[]; crpsLengths: number[] } {
  const K = breakpoints.length - 1;
  // Target coverage grid: 50% … 99%
  const covGrid = Array.from({ length: nEps }, (_, i) => 0.50 + 0.49 * i / (nEps - 1));

  // Pre-split and pre-compute p-value grids per bin (done once)
  type BinCache = {
    nGrid: number;
    step: number;
    knnPvGrid: Float64Array;
    crpsPvGrid: Float64Array;
    testCount: number;
  };
  const cache: (BinCache | null)[] = [];

  for (let b = 0; b < K; b++) {
    const calY: number[] = [], testY: number[] = [];
    for (let i = breakpoints[b]; i < breakpoints[b + 1]; i++) {
      (i % 2 === 0 ? calY : testY).push(y[i]);
    }
    if (calY.length < Math.max(knnStar, 1) || testY.length === 0) {
      cache.push(null); continue;
    }

    const mean = calY.reduce((s, v) => s + v, 0) / calY.length;
    let std = 0;
    for (const v of calY) std += (v - mean) ** 2;
    std = calY.length > 1 ? Math.sqrt(std / (calY.length - 1)) : 1;
    const lo = Math.min(...calY) - 4 * std;
    const hi = Math.max(...calY) + 4 * std;
    const step = (hi - lo) / (nGrid - 1);

    const gridPts: number[] = new Array(nGrid);
    for (let i = 0; i < nGrid; i++) gridPts[i] = lo + step * i;

    const knnPvGrid = conformalKNNPvalueGrid(calY, gridPts, knnStar);
    const crpsPvGrid = conformalPvalueGrid(calY, gridPts);

    cache.push({ nGrid, step, knnPvGrid, crpsPvGrid, testCount: testY.length });
  }

  const knnLengths: number[] = new Array(nEps).fill(0);
  const crpsLengths: number[] = new Array(nEps).fill(0);

  for (let ei = 0; ei < nEps; ei++) {
    const eps = 1 - covGrid[ei];
    let knnTot = 0, crpsTot = 0, nTest = 0;

    for (let b = 0; b < K; b++) {
      const bd = cache[b];
      if (!bd) continue;
      let knnLen = 0, crpsLen = 0;
      for (let i = 0; i < bd.nGrid; i++) {
        if (bd.knnPvGrid[i] > eps) knnLen += bd.step;
        if (bd.crpsPvGrid[i] > eps) crpsLen += bd.step;
      }
      knnTot  += knnLen  * bd.testCount;
      crpsTot += crpsLen * bd.testCount;
      nTest   += bd.testCount;
    }

    knnLengths[ei]  = nTest > 0 ? knnTot  / nTest : 0;
    crpsLengths[ei] = nTest > 0 ? crpsTot / nTest : 0;
  }

  return { covGrid, knnLengths, crpsLengths };
}

/**
 * Compute CRPS-score conformal efficiency on the same even/odd split.
 * Used as a reference point in the efficiency frontier chart.
 */
export function computeCrpsBaseline(
  y: number[],
  breakpoints: number[],
  epsilon: number,
  nGrid = 600
): { avgLength: number; coverage: number } {
  const K = breakpoints.length - 1;
  let totalLength = 0, nCovered = 0, nTest = 0;

  for (let b = 0; b < K; b++) {
    const calY: number[] = [], testY: number[] = [];
    for (let i = breakpoints[b]; i < breakpoints[b + 1]; i++) {
      (i % 2 === 0 ? calY : testY).push(y[i]);
    }
    if (calY.length === 0 || testY.length === 0) continue;

    const mean = calY.reduce((s, v) => s + v, 0) / calY.length;
    let std = 0;
    for (const v of calY) std += (v - mean) ** 2;
    std = calY.length > 1 ? Math.sqrt(std / (calY.length - 1)) : 1;
    const lo = Math.min(...calY) - 4 * std;
    const hi = Math.max(...calY) + 4 * std;

    const gridPts: number[] = new Array(nGrid);
    for (let i = 0; i < nGrid; i++) gridPts[i] = lo + (hi - lo) * (i / (nGrid - 1));

    const allQuery = [...gridPts, ...testY];
    const pvals = conformalPvalueGrid(calY, allQuery);

    const pvGrid = pvals.slice(0, nGrid);
    const pvTest = pvals.slice(nGrid);

    const segs = extractIntervals(pvGrid, gridPts, epsilon);
    const len = intervalsLength(segs);

    for (let t = 0; t < testY.length; t++) {
      totalLength += len;
      if (pvTest[t] > epsilon) nCovered++;
      nTest++;
    }
  }

  return {
    avgLength: nTest > 0 ? totalLength / nTest : 0,
    coverage: nTest > 0 ? nCovered / nTest : 0,
  };
}
