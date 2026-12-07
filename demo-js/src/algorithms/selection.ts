import { pairwiseAbsSum, precomputeCosts, optimalPartition, binXBoundaries } from './binning';

/**
 * Empirical CRPS of y_support at y_obs.
 * = (1/m) Σ|y_i - y_obs| - W / m²
 */
export function crpsEmpirical(ySupport: number[], yObs: number): number {
  const m = ySupport.length;
  if (m === 0) return NaN;
  let sumAbs = 0;
  for (let i = 0; i < m; i++) sumAbs += Math.abs(ySupport[i] - yObs);
  const W = pairwiseAbsSum(ySupport);
  return sumAbs / m - W / (m * m);
}

export interface CVResult {
  Kstar: number;
  /** LOO total cost per K (length Kmax) — within-sample, gameable */
  looPerK: number[];
  /** Average test CRPS per K (length Kmax) — cross-validated */
  testCrpsPerK: number[];
}

/**
 * Evaluate a single CV fold: fit on (xTr, yTr), score on (xTe, yTe).
 * Returns an array of length Kmax with the mean test CRPS for each K.
 */
function evaluateFold(
  xTr: number[],
  yTr: number[],
  xTe: number[],
  yTe: number[],
  Kmax: number
): number[] {
  const nTr = xTr.length;
  const C_tr = precomputeCosts(yTr);
  const foldCrps: number[] = new Array(Kmax).fill(Infinity);

  for (let K = 1; K <= Kmax; K++) {
    if (K > Math.floor(nTr / 2)) break;

    const bp = optimalPartition(nTr, K, C_tr);
    const edges = binXBoundaries(xTr, bp);
    const Kbins = bp.length - 1;

    let total = 0;
    for (let qi = 0; qi < xTe.length; qi++) {
      const xq = xTe[qi];
      const yq = yTe[qi];
      let idx = upperBound(edges, xq) - 1;
      idx = Math.max(0, Math.min(Kbins - 1, idx));
      const yBin = yTr.slice(bp[idx], bp[idx + 1]);
      total += crpsEmpirical(yBin, yq);
    }
    foldCrps[K - 1] = total / xTe.length;
  }

  return foldCrps;
}

/**
 * Select K by interleaved K-fold cross-validation.
 * Observation i is assigned to fold (i % nFolds).
 */
export function selectKCV(
  x: number[],
  y: number[],
  Kmax: number,
  nFolds: number = 5
): CVResult {
  const n = x.length;

  // ── Interleaved fold assignment ──────────────────────────────────────────
  const foldIds = new Array(n);
  for (let i = 0; i < n; i++) foldIds[i] = i % nFolds;

  // ── K-fold CV: average test CRPS across folds ───────────────────────────
  const allFoldCrps: number[][] = [];

  for (let f = 0; f < nFolds; f++) {
    const xTr: number[] = [];
    const yTr: number[] = [];
    const xTe: number[] = [];
    const yTe: number[] = [];
    for (let i = 0; i < n; i++) {
      if (foldIds[i] === f) {
        xTe.push(x[i]);
        yTe.push(y[i]);
      } else {
        xTr.push(x[i]);
        yTr.push(y[i]);
      }
    }
    if (xTe.length === 0 || xTr.length < 4) continue;
    allFoldCrps.push(evaluateFold(xTr, yTr, xTe, yTe, Kmax));
  }

  // Average across folds
  const testCrpsPerK: number[] = new Array(Kmax).fill(Infinity);
  if (allFoldCrps.length > 0) {
    for (let k = 0; k < Kmax; k++) {
      let sum = 0;
      for (let f = 0; f < allFoldCrps.length; f++) sum += allFoldCrps[f][k];
      testCrpsPerK[k] = sum / allFoldCrps.length;
    }
  }

  // ── LOO cost on full data (within-sample metric) ────────────────────────
  const looPerK: number[] = new Array(Kmax).fill(Infinity);
  const C_full = precomputeCosts(y);
  for (let K = 1; K <= Kmax; K++) {
    if (K > Math.floor(n / 2)) break;
    const bp = optimalPartition(n, K, C_full);
    const Kbins = bp.length - 1;
    let dpCost = 0;
    for (let k = 0; k < Kbins; k++) {
      const m = bp[k + 1] - bp[k];
      if (m < 2) { dpCost = Infinity; break; }
      let W = 0;
      const sorted = y.slice(bp[k], bp[k + 1]).slice().sort((a, b) => a - b);
      for (let idx = 0; idx < m; idx++) W += sorted[idx] * (2 * idx - (m - 1));
      dpCost += (m * W) / ((m - 1) * (m - 1));
    }
    looPerK[K - 1] = dpCost;
  }

  // ── Find Kstar = argmin over finite entries ─────────────────────────────
  let Kstar = 1;
  let best = Infinity;
  for (let K = 1; K <= Kmax; K++) {
    if (testCrpsPerK[K - 1] < best) {
      best = testCrpsPerK[K - 1];
      Kstar = K;
    }
  }

  return { Kstar, looPerK, testCrpsPerK };
}

/** searchsorted right: first index where edges[idx] > val */
function upperBound(arr: ArrayLike<number>, val: number): number {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= val) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
