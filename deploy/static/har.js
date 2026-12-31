/*
 * Inférence du CNN 1D dans le navigateur : traduction ligne à ligne de har_numpy.py.
 * Script classique (pas un module) : il définit l'objet global HAR.
 *
 *   const model = HAR.createModel(json)           // json = contenu de model/weights.json
 *   const x = model.toWindow(t_ms, acc_ms2, gyro_rads, R)   // fenêtre 6 x 128
 *   const p = model.predictProba(x)               // probabilités des 5 classes
 */
(function (root) {
  'use strict';
  const G = 9.80665;

  // x : tableau de C lignes (Float64Array de longueur T) ; W : {shape:[O,C,K], data}
  function conv1d(x, W, b) {
    const [O, C, K] = W.shape, T = x[0].length, pad = (K - 1) >> 1, w = W.data;
    const out = [];
    for (let o = 0; o < O; o++) {
      const row = new Float64Array(T).fill(b.data[o]);
      for (let c = 0; c < C; c++) {
        const xc = x[c], base = (o * C + c) * K;
        for (let k = 0; k < K; k++) {
          const wk = w[base + k], shift = k - pad;
          const t0 = Math.max(0, -shift), t1 = Math.min(T, T - shift);
          for (let t = t0; t < t1; t++) row[t] += wk * xc[t + shift];
        }
      }
      out.push(row);
    }
    return out;
  }

  function relu(x) { for (const r of x) for (let i = 0; i < r.length; i++) if (r[i] < 0) r[i] = 0; return x; }

  function maxpool2(x) {
    return x.map(r => {
      const n = r.length >> 1, o = new Float64Array(n);
      for (let i = 0; i < n; i++) o[i] = Math.max(r[2 * i], r[2 * i + 1]);
      return o;
    });
  }

  function interp(xq, xs, ys) {
    // comme numpy.interp : xs croissant, valeurs constantes hors de l'intervalle
    const out = new Float64Array(xq.length);
    let j = 0;
    for (let i = 0; i < xq.length; i++) {
      const v = xq[i];
      if (v <= xs[0]) { out[i] = ys[0]; continue; }
      if (v >= xs[xs.length - 1]) { out[i] = ys[ys.length - 1]; continue; }
      while (xs[j + 1] < v) j++;
      const a = (v - xs[j]) / (xs[j + 1] - xs[j]);
      out[i] = ys[j] + a * (ys[j + 1] - ys[j]);
    }
    return out;
  }

  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm3 = a => Math.sqrt(dot3(a, a));
  const matmul3 = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));

  function rotationBetween(a, b) {
    // rotation minimale qui envoie la direction de a sur celle de b (Rodrigues)
    a = a.map(v => v / norm3(a)); b = b.map(v => v / norm3(b));
    const v = cross3(a, b), c = dot3(a, b);
    if (c < -0.999999) {
      let axis = cross3(a, [1, 0, 0]);
      if (norm3(axis) < 1e-6) axis = cross3(a, [0, 1, 0]);
      const n = norm3(axis); axis = axis.map(q => q / n);
      return [0, 1, 2].map(i => [0, 1, 2].map(j => 2 * axis[i] * axis[j] - (i === j ? 1 : 0)));
    }
    const K = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]];
    const K2 = matmul3(K, K);
    return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + K[i][j] + K2[i][j] / (1 + c)));
  }

  function createModel(json) {
    const meta = json.meta, L = json.layers;
    const fs = meta.fs_hz, n = meta.window;

    function logits(x) {
      let h = x.map((r, c) => r.map(v => (v - meta.mu[c]) / meta.sd[c]));
      h = maxpool2(relu(conv1d(h, L.W0, L.b0)));
      h = maxpool2(relu(conv1d(h, L.W1, L.b1)));
      h = relu(conv1d(h, L.W2, L.b2));
      const pooled = h.map(r => r.reduce((s, v) => s + v, 0) / r.length);
      const [nc, nf] = L.Wfc.shape, z = [];
      for (let k = 0; k < nc; k++) {
        let s = L.bfc.data[k];
        for (let f = 0; f < nf; f++) s += L.Wfc.data[k * nf + f] * pooled[f];
        z.push(s);
      }
      return z;
    }

    function predictProba(x) {
      const z = logits(x), m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
      return e.map(v => v / s);
    }

    function toWindow(tMs, acc, gyr, R) {
      // tri, suppression des instants en double, rééchantillonnage des 2,56 dernières s à 50 Hz
      const idx = tMs.map((_, i) => i).sort((i, j) => tMs[i] - tMs[j]);
      const t = [], a = [], g = [];
      for (const i of idx) {
        const ti = tMs[i] / 1000;
        if (t.length && ti === t[t.length - 1]) continue;
        t.push(ti); a.push(acc[i].map(v => v / G)); g.push(gyr[i]);
      }
      const duration = n / fs;
      if (t.length < 20 || t[t.length - 1] - t[0] < duration * 0.9) throw new Error(`il faut au moins ${duration.toFixed(2)} s de mesures`);
      const grid = Array.from({ length: n }, (_, i) => t[t.length - 1] - duration + (i + 1) / fs);
      let A = [0, 1, 2].map(k => interp(grid, t, a.map(p => p[k])));
      let Gy = [0, 1, 2].map(k => interp(grid, t, g.map(p => p[k])));
      if (R) {
        const rot = M => [0, 1, 2].map(i => M[0].map((_, j) => R[i][0] * M[0][j] + R[i][1] * M[1][j] + R[i][2] * M[2][j]));
        A = rot(A).map(r => Float64Array.from(r)); Gy = rot(Gy).map(r => Float64Array.from(r));
      }
      return [...A, ...Gy];
    }

    function calibration(acc) {
      if (acc.length < 20) throw new Error('aucune mesure des capteurs reçue');
      const m = [0, 1, 2].map(k => acc.reduce((s, p) => s + p[k], 0) / acc.length / G);
      const nrm = norm3(m);
      if (!(nrm > 0.8 && nrm < 1.2)) throw new Error(`téléphone en mouvement pendant la calibration (|g| = ${nrm.toFixed(2)})`);
      return rotationBetween(m, meta.g_ref);
    }

    return { meta, labels: meta.labels, logits, predictProba, toWindow, calibration };
  }

  root.HAR = { createModel, rotationBetween };
})(typeof window !== 'undefined' ? window : this);
