import { pairwiseAbsSum } from './binning';

/**
 * Vectorized CRPS conformal p-values for a grid of hypothetical responses.
 *
 * For each y_h in yhGrid:
 *   α(y_h) = CRPS(y_h; yBin)
 * p(y_h) = (1 + #{j: α(y_j) >= α(y_h)}) / (m+1)
 */
export function conformalPvalueGrid(
  yBin: number[],
  yhGrid: number[]
): Float64Array {
  const m = yBin.length;
  const ng = yhGrid.length;
  const result = new Float64Array(ng);

  if (m === 0) {
    result.fill(NaN);
    return result;
  }

  const W_m = pairwiseAbsSum(yBin);

  const alphaH = new Float64Array(ng);
  for (let g = 0; g < ng; g++) {
    let sumAbs = 0;
    for (let i = 0; i < m; i++) sumAbs += Math.abs(yBin[i] - yhGrid[g]);
    alphaH[g] = sumAbs / m - W_m / (m * m);
  }

  const d = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    let dj = 0;
    for (let i = 0; i < m; i++) dj += Math.abs(yBin[i] - yBin[j]);
    d[j] = dj;
  }

  const sumAbsG = new Float64Array(ng);
  for (let g = 0; g < ng; g++) {
    let s = 0;
    for (let i = 0; i < m; i++) s += Math.abs(yBin[i] - yhGrid[g]);
    sumAbsG[g] = s;
  }

  for (let g = 0; g < ng; g++) {
    const aH = alphaH[g];
    let count = 1;
    const yh = yhGrid[g];
    for (let j = 0; j < m; j++) {
      const absJG = Math.abs(yBin[j] - yh);
      const A = sumAbsG[g] - absJG;
      const alphaJ = (d[j] + absJG) / m - (W_m - d[j]) / (m * m) - A / (m * m);
      if (alphaJ >= aH) count++;
    }
    result[g] = count / (m + 1);
  }

  return result;
}

/**
 * k-NN conformal p-values for a grid of hypothetical responses.
 *
 * Nonconformity score: distance to the k-th nearest neighbour.
 *   Calibration: α_j = d_k^LOO(y_j)  = k-th nearest distance from y_j to {y_i : i≠j}
 *   Test:        α(y_h) = d_k(y_h)   = k-th nearest distance from y_h to {y_j}
 *
 * For k=1 this is the standard 1-NN score.  For larger k the score is
 * proportional to a k-NN density estimate, giving smoother prediction sets.
 */
export function conformalKNNPvalueGrid(
  yBin: number[],
  yhGrid: number[],
  k: number
): Float64Array {
  const m = yBin.length;
  const ng = yhGrid.length;
  const result = new Float64Array(ng);

  if (m === 0) { result.fill(NaN); return result; }

  // Clamp k to what LOO can support
  const kEff = Math.min(k, m - 1);
  if (kEff < 1) {
    // m === 1: no LOO neighbours; p-value = 1 everywhere
    result.fill(1);
    return result;
  }

  // Calibration LOO-kNN scores: d_k^LOO(y_j)
  // Sort the m-1 LOO distances and take the k-th smallest.
  const calibAlpha = new Float64Array(m);
  const tmpDists = new Float64Array(m - 1);
  for (let j = 0; j < m; j++) {
    let t = 0;
    for (let i = 0; i < m; i++) {
      if (i !== j) tmpDists[t++] = Math.abs(yBin[i] - yBin[j]);
    }
    // Partial sort: find kEff-th smallest (0-indexed: kEff-1)
    tmpDists.sort();
    calibAlpha[j] = tmpDists[kEff - 1];
  }

  // Test scores: d_k(y_h) for each grid point
  const testDists = new Float64Array(m);
  for (let g = 0; g < ng; g++) {
    const yh = yhGrid[g];
    for (let j = 0; j < m; j++) testDists[j] = Math.abs(yBin[j] - yh);
    testDists.sort();
    const testAlpha = testDists[kEff - 1];

    let count = 1; // count y_h itself
    for (let j = 0; j < m; j++) {
      if (calibAlpha[j] >= testAlpha) count++;
    }
    result[g] = count / (m + 1);
  }

  return result;
}

/**
 * Extract contiguous intervals where pvals > epsilon from a grid.
 * Returns an array of [lo, hi] pairs (possibly empty or multiple segments).
 */
export function extractIntervals(
  pvals: Float64Array,
  grid: number[],
  epsilon: number
): [number, number][] {
  const segments: [number, number][] = [];
  let inRegion = false;
  let regionStart = 0;
  for (let i = 0; i < grid.length; i++) {
    if (pvals[i] > epsilon && !inRegion) {
      inRegion = true;
      regionStart = i;
    } else if (pvals[i] <= epsilon && inRegion) {
      inRegion = false;
      segments.push([grid[regionStart], grid[i - 1]]);
    }
  }
  if (inRegion) segments.push([grid[regionStart], grid[grid.length - 1]]);
  return segments;
}

/**
 * Total Lebesgue measure of an array of intervals.
 */
export function intervalsLength(intervals: [number, number][]): number {
  return intervals.reduce((s, [lo, hi]) => s + (hi - lo), 0);
}

/**
 * Conformal prediction intervals for a single bin via grid search.
 * Returns array of [lo, hi] segments (non-contiguous possible with 'knn').
 */
export function conformalIntervals(
  yBin: number[],
  epsilon: number,
  scoreType: 'crps' | 'knn',
  k = 1,
  nGrid = 2000
): [number, number][] {
  if (yBin.length === 0) return [];

  const sorted = yBin.slice().sort((a, b) => a - b);
  const mn = sorted[0];
  const mx = sorted[sorted.length - 1];
  let std = 0;
  const mean = yBin.reduce((s, v) => s + v, 0) / yBin.length;
  for (const v of yBin) std += (v - mean) * (v - mean);
  std = yBin.length > 1 ? Math.sqrt(std / (yBin.length - 1)) : 1;

  const lo = mn - 4 * std;
  const hi = mx + 4 * std;

  const grid: number[] = new Array(nGrid);
  for (let i = 0; i < nGrid; i++) grid[i] = lo + (hi - lo) * (i / (nGrid - 1));

  const pvals = scoreType === 'knn'
    ? conformalKNNPvalueGrid(yBin, grid, k)
    : conformalPvalueGrid(yBin, grid);

  return extractIntervals(pvals, grid, epsilon);
}

/**
 * Conformal prediction interval for a single bin (CRPS score, single interval).
 * @deprecated prefer conformalIntervals
 */
export function conformalInterval(
  yBin: number[],
  epsilon: number,
  nGrid = 2000
): [number, number] {
  const segs = conformalIntervals(yBin, epsilon, 'crps', 1, nGrid);
  if (segs.length === 0) return [NaN, NaN];
  return [segs[0][0], segs[segs.length - 1][1]];
}
