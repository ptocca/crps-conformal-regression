import { precomputeCosts, optimalPartition, binXBoundaries } from '../algorithms/binning';
import { selectKCV } from '../algorithms/selection';
import { conformalIntervals } from '../algorithms/conformal';
import { selectKnnCV, computeCrpsBaseline, computeLengthCurves } from '../algorithms/knn_selection';
import type { RunParams, WorkerMessage, ComputeResult, BinData } from './protocol';

const COLORS = [
  '#4e79a7', '#f28e2b', '#e15759', '#76b7b2',
  '#59a14f', '#edc948', '#b07aa1', '#ff9da7',
];

function progress(step: string, message: string): void {
  const msg: WorkerMessage = { type: 'progress', step, message };
  self.postMessage(msg);
}

function yieldControl(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0));
}

self.onmessage = async (event: MessageEvent<RunParams>) => {
  const { x, y, Kmax, epsilon, scoreType, knn, knnMax, knnAuto } = event.data;
  const n = x.length;

  try {
    // ── Step 1: K-selection CV ───────────────────────────────────────────────
    progress('1/4', `Running 5-fold CV for K-selection (n = ${n})…`);
    await yieldControl();

    const { Kstar, looPerK, testCrpsPerK } = selectKCV(x, y, Kmax);

    // ── Step 2: full partition ───────────────────────────────────────────────
    progress('2/4', `Fitting optimal ${Kstar}-bin partition on all ${n} points…`);
    await yieldControl();

    const C_full = precomputeCosts(y);
    const bp = optimalPartition(n, Kstar, C_full);
    const edges = binXBoundaries(x, bp);
    const K = bp.length - 1;

    // ── Step 3: k-NN CV (when applicable) ───────────────────────────────────
    let knnStar = 1;
    let knnLengthPerK: number[] = [];
    let knnCovPerK: number[] = [];
    let crpsAvgLength = 0, crpsCoverage = 0;
    let covGrid: number[] = [], knnLengthCurve: number[] = [], crpsLengthCurve: number[] = [];
    let effectiveK = scoreType === 'knn' ? knn : 1;

    if (scoreType === 'knn') {
      progress('3/4', `Cross-validating k = 1…${knnMax} for k-NN score + CRPS baseline…`);
      await yieldControl();

      ({ knnStar, avgLengthPerK: knnLengthPerK, covPerK: knnCovPerK } =
        selectKnnCV(y, bp, epsilon, knnMax));
      ({ avgLength: crpsAvgLength, coverage: crpsCoverage } =
        computeCrpsBaseline(y, bp, epsilon));

      if (knnAuto) effectiveK = knnStar;

      // Length-vs-coverage curves for the efficiency frontier panel
      ({ covGrid, knnLengths: knnLengthCurve, crpsLengths: crpsLengthCurve } =
        computeLengthCurves(y, bp, effectiveK));
    } else {
      progress('3/4', 'Skipping k-NN CV (CRPS score selected)…');
      await yieldControl();
    }

    // ── Step 4: per-bin conformal intervals ─────────────────────────────────
    progress('4/4', `Computing per-bin conformal intervals (ε = ${epsilon.toFixed(2)})…`);
    await yieldControl();

    const bins: BinData[] = [];
    for (let k = 0; k < K; k++) {
      const yBin = y.slice(bp[k], bp[k + 1]);
      const xBin = x.slice(bp[k], bp[k + 1]);
      const xMid = xBin[Math.floor(xBin.length / 2)];
      const intervals = conformalIntervals(yBin, epsilon, scoreType, effectiveK, 1500);
      bins.push({
        yBin,
        xMid,
        size: yBin.length,
        color: COLORS[k % COLORS.length],
        intervals,
      });
    }

    const result: ComputeResult = {
      x,
      y,
      breakpoints: bp,
      edges: Array.from(edges),
      K,
      looPerK,
      testCrpsPerK,
      Kstar,
      bins,
      epsilon,
      scoreType,
      knn: effectiveK,
      knnStar,
      knnLengthPerK,
      knnCovPerK,
      crpsAvgLength,
      crpsCoverage,
      covGrid,
      knnLengthCurve,
      crpsLengthCurve,
    };

    const msg: WorkerMessage = { type: 'result', data: result };
    self.postMessage(msg);
  } catch (err) {
    const msg: WorkerMessage = {
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(msg);
  }
};
