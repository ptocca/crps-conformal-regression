import Plotly from 'plotly.js-dist-min';
import type { ComputeResult } from '../worker/protocol';

/**
 * Three equal-width panels:
 *   Left   : avg prediction set length vs k         (minimise → efficient)
 *   Centre : empirical coverage vs k               (should stay ≥ 1−ε)
 *   Right  : avg prediction set length vs target coverage (1−ε)
 *            k-NN and CRPS as two lines — efficiency advantage is visible
 *            when k-NN line sits below CRPS for the same target coverage.
 */
export function plotKnnSelect(result: ComputeResult, elId: string): void {
  const {
    knnLengthPerK, knnCovPerK, knnStar, knn, epsilon, scoreType,
    covGrid, knnLengthCurve, crpsLengthCurve,
  } = result;

  if (scoreType !== 'knn' || knnLengthPerK.length === 0) {
    Plotly.react(elId, [], {
      annotations: [{
        text: 'Switch the nonconformity score to "k-NN distance" and click ▶ Run.',
        xref: 'paper', yref: 'paper', x: 0.5, y: 0.5,
        showarrow: false, font: { size: 14, color: '#888' },
      }],
      margin: { t: 20, l: 20, r: 20, b: 20 },
    }, { responsive: true });
    return;
  }

  const ks   = Array.from({ length: knnLengthPerK.length }, (_, i) => i + 1);
  const kmax = ks.length;
  const nomCov = 1 - epsilon;

  // Equal-width panel domains (gap = 0.06 between each)
  const dom1x: [number, number] = [0,    0.28];
  const dom2x: [number, number] = [0.36, 0.64];
  const dom3x: [number, number] = [0.72, 1.0 ];
  const domY:  [number, number] = [0,    1.0 ];

  // ── Panel 1: length vs k ──────────────────────────────────────────────────
  const traceLen: Partial<Plotly.ScatterData> = {
    x: ks, y: knnLengthPerK,
    mode: 'lines+markers',
    name: 'Avg set length',
    line: { color: '#4e79a7', width: 2 },
    marker: { size: 5 },
    xaxis: 'x', yaxis: 'y',
  };

  // ── Panel 2: coverage vs k ────────────────────────────────────────────────
  const traceCov: Partial<Plotly.ScatterData> = {
    x: ks, y: knnCovPerK,
    mode: 'lines+markers',
    name: 'Empirical coverage',
    line: { color: '#59a14f', width: 2 },
    marker: { size: 5 },
    xaxis: 'x2', yaxis: 'y2',
  };
  const traceNomLine: Partial<Plotly.ScatterData> = {
    x: [1, kmax], y: [nomCov, nomCov],
    mode: 'lines',
    name: `Nominal ${Math.round(100 * nomCov)}%`,
    line: { color: '#e45756', dash: 'dash', width: 1.5 },
    xaxis: 'x2', yaxis: 'y2',
    showlegend: false,
  };

  // ── Panel 3: avg length vs target coverage ────────────────────────────────
  const traceKnnCurve: Partial<Plotly.ScatterData> = {
    x: covGrid, y: knnLengthCurve,
    mode: 'lines',
    name: `k-NN (k = ${knn})`,
    line: { color: '#4e79a7', width: 2 },
    xaxis: 'x3', yaxis: 'y3',
  };
  const traceCrpsCurve: Partial<Plotly.ScatterData> = {
    x: covGrid, y: crpsLengthCurve,
    mode: 'lines',
    name: 'CRPS',
    line: { color: '#e45756', width: 2, dash: 'dash' },
    xaxis: 'x3', yaxis: 'y3',
  };
  // Vertical marker at current epsilon
  const traceEpsLine: Partial<Plotly.ScatterData> = {
    x: [nomCov, nomCov],
    y: [0, Math.max(...knnLengthCurve, ...crpsLengthCurve) * 1.05],
    mode: 'lines',
    line: { color: '#888', dash: 'dot', width: 1 },
    showlegend: false,
    xaxis: 'x3', yaxis: 'y3',
  };

  // ── Shapes: k* lines on panels 1 & 2 ─────────────────────────────────────
  const shapes: Partial<Plotly.Shape>[] = [
    {
      type: 'line', x0: knnStar, x1: knnStar, y0: 0, y1: 1,
      xref: 'x',
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      yref: 'y domain' as any,
      line: { color: '#f28e2b', width: 1.5, dash: 'dot' },
    },
    {
      type: 'line', x0: knnStar, x1: knnStar, y0: 0, y1: 1,
      xref: 'x2',
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      yref: 'y2 domain' as any,
      line: { color: '#f28e2b', width: 1.5, dash: 'dot' },
    },
  ];

  // ── Annotations ───────────────────────────────────────────────────────────
  const annotations: Partial<Plotly.Annotations>[] = [
    // Subplot titles (above each panel)
    {
      text: '<b>Set length vs k</b>',
      xref: 'x domain', yref: 'paper',
      x: 0.5, y: 1.0, xanchor: 'center', yanchor: 'bottom',
      showarrow: false, font: { size: 11 },
    } as Partial<Plotly.Annotations>,
    {
      text: '<b>Coverage vs k</b>',
      xref: 'x2 domain', yref: 'paper',
      x: 0.5, y: 1.0, xanchor: 'center', yanchor: 'bottom',
      showarrow: false, font: { size: 11 },
    } as Partial<Plotly.Annotations>,
    {
      text: '<b>Avg set length vs target coverage</b>',
      xref: 'x3 domain', yref: 'paper',
      x: 0.5, y: 1.0, xanchor: 'center', yanchor: 'bottom',
      showarrow: false, font: { size: 11 },
    } as Partial<Plotly.Annotations>,
    // k* label in panel 1
    {
      text: `k* = ${knnStar}`,
      xref: 'x', yref: 'paper',
      x: knnStar, y: domY[1] - 0.02,
      xanchor: knnStar <= kmax / 2 ? 'left' : 'right',
      yanchor: 'top',
      showarrow: false, font: { color: '#f28e2b', size: 10 },
    } as Partial<Plotly.Annotations>,
    // current epsilon label in panel 3
    {
      text: `ε = ${epsilon.toFixed(2)}`,
      xref: 'x3', yref: 'paper',
      x: nomCov, y: domY[1] - 0.02,
      xanchor: 'left', yanchor: 'top',
      showarrow: false, font: { color: '#888', size: 9 },
    } as Partial<Plotly.Annotations>,
  ];

  const layout: Partial<Plotly.Layout> = {
    title: {
      text: `k-NN efficiency  [k* = ${knnStar}${knn !== knnStar ? `,  chosen k = ${knn}` : ''}]`,
      font: { size: 13 }, y: 0.99, yanchor: 'top',
    },
    xaxis:  { title: 'k', domain: dom1x, tickmode: 'linear', dtick: 1, anchor: 'y' },
    yaxis:  { title: 'Avg length', domain: domY, rangemode: 'tozero', anchor: 'x' },
    xaxis2: { title: 'k', domain: dom2x, tickmode: 'linear', dtick: 1, anchor: 'y2' },
    yaxis2: { title: 'Coverage', domain: domY, range: [0, 1.05], anchor: 'x2' },
    xaxis3: { title: 'Target coverage (1−ε)', domain: dom3x, anchor: 'y3' },
    yaxis3: { title: 'Avg length', domain: domY, rangemode: 'tozero', anchor: 'x3' },
    shapes,
    annotations,
    legend: {
      orientation: 'h', x: 0.5, y: -0.05,
      xanchor: 'center', yanchor: 'top',
      bgcolor: 'rgba(255,255,255,0.85)', bordercolor: '#ddd', borderwidth: 1,
    },
    margin: { t: 65, l: 60, r: 20, b: 70 },
  } as Partial<Plotly.Layout>;

  Plotly.react(
    elId,
    [traceLen, traceCov, traceNomLine, traceKnnCurve, traceCrpsCurve, traceEpsLine],
    layout,
    { responsive: true }
  );
}
