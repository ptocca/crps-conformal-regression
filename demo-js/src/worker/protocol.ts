export type ScoreType = 'crps' | 'knn';

export interface RunParams {
  x: number[];
  y: number[];
  Kmax: number;
  epsilon: number;
  seed: number;
  scoreType: ScoreType;
  /** k for k-NN score (ignored when scoreType === 'crps') */
  knn: number;
  /** maximum k to evaluate during CV */
  knnMax: number;
  /** if true, override knn with the CV-selected k* */
  knnAuto: boolean;
}

export interface BinData {
  /** y values in this bin */
  yBin: number[];
  /** median x of the training points in this bin */
  xMid: number;
  /** number of training points */
  size: number;
  /** CSS color string */
  color: string;
  /** conformal prediction set as array of [lo, hi] segments (may be non-contiguous for 1-NN) */
  intervals: [number, number][];
}

export interface ComputeResult {
  x: number[];
  y: number[];
  /** breakpoints array, length K+1 */
  breakpoints: number[];
  /** x-axis bin edges, length K+1 */
  edges: number[];
  K: number;
  /** LOO total cost per K (gameable) */
  looPerK: number[];
  /** Cross-validated test CRPS per K */
  testCrpsPerK: number[];
  Kstar: number;
  bins: BinData[];
  epsilon: number;
  scoreType: ScoreType;
  /** Effective k used for k-NN intervals (1 when scoreType === 'crps') */
  knn: number;
  /** CV-selected k* (populated when scoreType === 'knn') */
  knnStar: number;
  /** Average prediction set length per k = 1…knnMax */
  knnLengthPerK: number[];
  /** Empirical coverage per k = 1…knnMax */
  knnCovPerK: number[];
  /** CRPS baseline avg length on the same split (populated when scoreType === 'knn') */
  crpsAvgLength: number;
  /** CRPS baseline empirical coverage on the same split */
  crpsCoverage: number;
  /** Target coverage grid (1−ε from 0.50 to 0.99) for length curves */
  covGrid: number[];
  /** Avg prediction set length for k-NN (k=knnStar) at each target coverage */
  knnLengthCurve: number[];
  /** Avg prediction set length for CRPS at each target coverage */
  crpsLengthCurve: number[];
}

export type WorkerMessage =
  | { type: 'progress'; step: string; message: string }
  | { type: 'result'; data: ComputeResult }
  | { type: 'error'; message: string };
