/* Bias-modulation lock-in study: physics engine.
   Runs in the browser (window.LIK), in a Web Worker (self.LIK) and in Node (module.exports).

   Sensor model (same atoms for every scheme):
     dS/dt = Γ(1 − S) − iΔ(t) S                      complex transverse spin, S = 1 on resonance
     Δ(t)  = ε [B_off + b(t)] + Δm cos(ω_m t)         ε = 2πγ (rad/s per pT), b = every field at the cell
     V(t)  = (1 + r(t)) (1 − C + C Re S(t)) + n_d(t)   photodiode, relative to its on-resonance level
   Schemes
     A  "direct": no modulation, DC field parked on the steepest flank (Δ0 = Γ/√3), output = low-passed V.
     B  "lock-in": DC field at line centre (plus an optional offset), modulation Δm cos ω_m t,
        output = low-pass[ 2 V cos(ω_m t − ψ) ], ψ chosen for maximum slope.
   All spectra are one-sided. ASD in pT/√Hz for fields, 1/√Hz (relative) for RIN and detector noise. */
(function (root) {
  "use strict";
  const TAU = 2 * Math.PI;
  const QE = 1.602176634e-19, KT4 = 4 * 1.380649e-23 * 300;

  // ------------------------------------------------------------------ helpers
  function logInterp(xs, ys, x) {
    const n = xs.length;
    if (x <= xs[0]) {
      const j = Math.min(6, n - 1), s = Math.log(ys[j] / ys[0]) / Math.log(xs[j] / xs[0]);
      return ys[0] * Math.pow(x / xs[0], s);
    }
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
    const t = Math.log(x / xs[lo]) / Math.log(xs[hi] / xs[lo]);
    return Math.exp(Math.log(ys[lo]) + t * (Math.log(ys[hi]) - Math.log(ys[lo])));
  }
  const logspace = (a, b, n) => Array.from({ length: n }, (_, i) => Math.pow(10, Math.log10(a) + (Math.log10(b) - Math.log10(a)) * i / (n - 1)));

  // ------------------------------------------------------------------ defaults (from the Mx noise-model chat unless marked)
  const DEFAULTS = {
    gamma: 6.9958e-3,      // 87Rb F=2 [Hz/pT]
    GamHz: 150,            // transverse HWHM Γ/2π [Hz] (Gam0 75 + GamP 75)
    C: 0.35,               // resonance contrast on the photodiode (model's m)
    // modulation (scheme B)
    fm: 500,               // modulation frequency [Hz]
    BmNT: 0,               // modulation amplitude [nT]; 0 = choose the optimum
    offNT: 0,              // DC offset from line centre in scheme B [nT]
    // test signal
    fs_sig: 10, Bsig: 50,  // tone frequency [Hz] and peak amplitude [pT]
    band: [1, 40],         // SNR band [Hz]
    // field-like sources
    amb: true, b1: 44, beta: 0.733, bw: 0.3,     // ambient: b1 (1 Hz/f)^beta ⊕ bw  [pT/√Hz]
    lsK: 5.349,            // light-shift coupling |∂f/∂I| [Hz/µA] (model best estimate)
    ls: true,
    dcCoil: "in",          // bias / compensation driver: "in" | "bypass" | "off"
    acCoil: "in",          // modulation driver: "in" | "bypass" | "off"
    acCoupled: false,      // modulation driver AC-coupled (no current below fm/10)
    coilK: 6, coilProj: 0.7, // fT/pA, projection on the sensitive axis
    // light
    rin: true, rinScale: 1,
    I0: 1.36e-3, Vdc: 1.7606, eta: 0.2434, P0: 1.393e-4,   // laser operating point (model)
    // detector
    Ppd: 40e-6, resp: 0.55, Rf: 100e3,
    det1f: 100             // detector 1/f corner [Hz] (assumed; not measured)
  };

  const COIL = { in: [29.1, 26.9, 75], bypass: [4100, 3000, 1800] };   // pA/√Hz at 10, 100, 1000 Hz (board SPICE)
  function coilCurrent(state, f) {
    if (state === "off") return 0;
    const v = COIL[state];
    if (f < 10) return v[0] * Math.sqrt((1 + 10 / f) / 2);
    return logInterp([10, 100, 1000], v, f);
  }

  // ------------------------------------------------------------------ noise spectra (one-sided PSD)
  // laser: measured driver voltage ASD -> current noise (sense interpretation: dI = dV I0/Vdc)
  function makeSources(p, laserV) {
    const LF = laserV.map((r) => r[0]), LA = laserV.map((r) => r[1]);
    const dI = (f) => logInterp(LF, LA, Math.max(f, 0.05)) * p.I0 / p.Vdc;            // A/√Hz
    const kLS = p.lsK * 1e6 / p.gamma;                                                  // pT per A
    const kRIN = p.eta / p.P0 * p.rinScale;                                             // 1 per A
    const Ipd = p.resp * p.Ppd;
    const white = (2 * QE / Ipd) + KT4 / p.Rf / (Ipd * Ipd);                            // relative PSD
    const coilPT = (state, f) => coilCurrent(state, f) * p.coilK * 1e-3 * p.coilProj;   // pT/√Hz
    const fl = (f) => Math.max(f, 0.02);
    return {
      kLS, kRIN, dI,
      S_I: (f) => dI(f) ** 2,
      amb: (f) => p.amb ? (p.b1 * Math.pow(fl(f), -p.beta)) ** 2 + p.bw ** 2 : 0,
      ls: (f) => p.ls ? (kLS * dI(f)) ** 2 : 0,
      dc: (f) => coilPT(p.dcCoil, fl(f)) ** 2,
      ac: (f) => {
        const s = coilPT(p.acCoil, fl(f)) ** 2;
        if (!p.acCoupled) return s;
        const fc = p.fm / 10, a = (f / fc) ** 2; return s * a / (1 + a);              // 1st-order high-pass at fm/10
      },
      rin: (f) => p.rin ? (kRIN * dI(f)) ** 2 : 0,
      det: (f) => white * (1 + p.det1f / fl(f)),
      white
    };
  }

  // ------------------------------------------------------------------ complex tridiagonal solver
  // (b_k) x_k + o (x_{k-1} + x_{k+1}) = d_k,  o = i*oIm (constant), k = 0..n-1
  function solveTri(bRe, bIm, oIm, dRe, dIm) {
    const n = bRe.length;
    const cpRe = new Float64Array(n), cpIm = new Float64Array(n), dpRe = new Float64Array(n), dpIm = new Float64Array(n);
    // o = (0, oIm)
    let prevCRe = 0, prevCIm = 0, prevDRe = 0, prevDIm = 0;
    for (let k = 0; k < n; k++) {
      // m = b_k - o*c'_{k-1}
      const ocRe = -oIm * prevCIm, ocIm = oIm * prevCRe;
      const mRe = bRe[k] - ocRe, mIm = bIm[k] - ocIm;
      const den = mRe * mRe + mIm * mIm;
      // c'_k = o / m
      cpRe[k] = (oIm * mIm) / den; cpIm[k] = (oIm * mRe) / den;
      // d'_k = (d_k - o d'_{k-1}) / m
      const odRe = -oIm * prevDIm, odIm = oIm * prevDRe;
      const nRe = dRe[k] - odRe, nIm = dIm[k] - odIm;
      dpRe[k] = (nRe * mRe + nIm * mIm) / den; dpIm[k] = (nIm * mRe - nRe * mIm) / den;
      prevCRe = cpRe[k]; prevCIm = cpIm[k]; prevDRe = dpRe[k]; prevDIm = dpIm[k];
    }
    const xRe = new Float64Array(n), xIm = new Float64Array(n);
    xRe[n - 1] = dpRe[n - 1]; xIm[n - 1] = dpIm[n - 1];
    for (let k = n - 2; k >= 0; k--) {
      xRe[k] = dpRe[k] - (cpRe[k] * xRe[k + 1] - cpIm[k] * xIm[k + 1]);
      xIm[k] = dpIm[k] - (cpRe[k] * xIm[k + 1] + cpIm[k] * xRe[k + 1]);
    }
    return { re: xRe, im: xIm };
  }

  // ------------------------------------------------------------------ harmonic balance
  // Periodic orbit S_p(t) = Σ p_k e^{ikθ}, and the linear response to δΔ = e^{iνt} (1 rad/s):
  // δS = Σ s_k(ν) e^{i(ν + kω)t}.
  function makeHB(G, D0, Dm, w) {
    const x = Dm / Math.max(w, 1e-9);
    const K = Math.min(600, Math.max(12, Math.ceil(1.3 * x + 4 * Math.sqrt(x) + 12 + 6 * Dm / G)));
    const n = 2 * K + 1;
    const bRe = new Float64Array(n), bIm = new Float64Array(n);
    for (let j = 0; j < n; j++) { bRe[j] = G; bIm[j] = D0 + (j - K) * w; }
    const dRe = new Float64Array(n), dIm = new Float64Array(n); dRe[K] = G;
    const p = solveTri(bRe, bIm, Dm / 2, dRe, dIm);
    const cache = new Map();
    function resp(nu) {                       // returns {re, im} of s_k, index j = k + K
      const key = nu.toPrecision(12);
      if (cache.has(key)) return cache.get(key);
      const bI = new Float64Array(n);
      for (let j = 0; j < n; j++) bI[j] = D0 + nu + (j - K) * w;
      // rhs = -i p_k
      const rRe = new Float64Array(n), rIm = new Float64Array(n);
      for (let j = 0; j < n; j++) { rRe[j] = p.im[j]; rIm[j] = -p.re[j]; }
      const s = solveTri(bRe, bI, Dm / 2, rRe, rIm);
      if (cache.size > 4000) cache.clear();
      cache.set(key, s);
      return s;
    }
    const get = (arr, k) => (k < -K || k > K) ? 0 : arr[k + K];
    return { K, p, resp, get };
  }

  // ------------------------------------------------------------------ scheme set-up
  function setup(p, scheme) {
    const G = TAU * p.GamHz, eps = TAU * p.gamma;
    if (scheme === "A") {
      const D0 = G / Math.sqrt(3);
      return { scheme, G, eps, D0, Dm: 0, w: 0, psi: 0, hb: makeHB(G, D0, 0, 1) };
    }
    const w = TAU * p.fm;
    const D0 = eps * p.offNT * 1e3;
    const Dm = p.BmNT > 0 ? eps * p.BmNT * 1e3 : optimumDm(p);
    const hb = makeHB(G, D0, Dm, w);
    // LO phase: maximise the static slope. Y = s_1(0) + conj(s_{-1}(0)); G0 = C Re(e^{iψ} Y)
    const s0 = hb.resp(0);
    const Yre = hb.get(s0.re, 1) + hb.get(s0.re, -1), Yim = hb.get(s0.im, 1) - hb.get(s0.im, -1);
    const psi = -Math.atan2(Yim, Yre);
    return { scheme, G, eps, D0, Dm, w, psi, hb };
  }

  // static slope of scheme B for a given Δm (per rad/s of Δ, before contrast)
  function slopeB(G, D0, Dm, w) {
    const hb = makeHB(G, D0, Dm, w); const s0 = hb.resp(0);
    const Yre = hb.get(s0.re, 1) + hb.get(s0.re, -1), Yim = hb.get(s0.im, 1) - hb.get(s0.im, -1);
    return Math.hypot(Yre, Yim);
  }
  function optimumDm(p) {
    const G = TAU * p.GamHz, w = TAU * p.fm, eps = TAU * p.gamma, D0 = eps * p.offNT * 1e3;
    // scan the modulation index on a log grid, then refine (golden section)
    let best = 0, bestDm = G;
    const lo = 0.05 * Math.max(G, w), hi = 8 * Math.max(G, w);
    for (const Dm of logspace(lo, hi, 40)) { const s = slopeB(G, D0, Dm, w); if (s > best) { best = s; bestDm = Dm; } }
    let a = bestDm / 1.3, b = bestDm * 1.3; const gr = 0.6180339887;
    for (let i = 0; i < 25; i++) {
      const c = b - gr * (b - a), d = a + gr * (b - a);
      if (slopeB(G, D0, c, w) > slopeB(G, D0, d, w)) b = d; else a = c;
    }
    return 0.5 * (a + b);
  }

  // conversion gains to the output at baseband ν from an input at ν' = ν + nω
  //   field (per pT): Gb_n ; RIN: Gr_n ; detector: Gd_n
  function gains(set, p, nu, n) {
    const { hb, psi, eps } = set, C = p.C;
    if (set.scheme === "A") {
      if (n !== 0) return { b: [0, 0], r: [0, 0], d: [0, 0] };
      const sp = hb.resp(nu), sm = hb.resp(-nu);
      const re = 0.5 * C * eps * (hb.get(sp.re, 0) + hb.get(sm.re, 0));
      const im = 0.5 * C * eps * (hb.get(sp.im, 0) - hb.get(sm.im, 0));
      const v0 = 1 - C + C * hb.get(hb.p.re, 0);
      return { b: [re, im], r: [v0, 0], d: [1, 0] };
    }
    const nup = nu + n * set.w;
    const sp = hb.resp(nup), sm = hb.resp(-nup);
    const c1 = Math.cos(psi), s1 = Math.sin(psi);
    // X = s_{-n-1}(ν') + conj(s_{n+1}(-ν'));  Y = s_{-n+1}(ν') + conj(s_{n-1}(-ν'))
    const Xre = hb.get(sp.re, -n - 1) + hb.get(sm.re, n + 1), Xim = hb.get(sp.im, -n - 1) - hb.get(sm.im, n + 1);
    const Yre = hb.get(sp.re, -n + 1) + hb.get(sm.re, n - 1), Yim = hb.get(sp.im, -n + 1) - hb.get(sm.im, n - 1);
    // G = (C ε / 2) [ e^{-iψ} X + e^{iψ} Y ]
    const bRe = 0.5 * C * eps * (c1 * Xre + s1 * Xim + c1 * Yre - s1 * Yim);
    const bIm = 0.5 * C * eps * (c1 * Xim - s1 * Xre + c1 * Yim + s1 * Yre);
    // background harmonics v_k = (1-C)δ_k0 + C (p_k + conj p_{-k})/2
    const v = (k) => {
      const re = (k === 0 ? 1 - C : 0) + 0.5 * C * (hb.get(hb.p.re, k) + hb.get(hb.p.re, -k));
      const im = 0.5 * C * (hb.get(hb.p.im, k) - hb.get(hb.p.im, -k));
      return [re, im];
    };
    const va = v(-n - 1), vb = v(-n + 1);
    const rRe = c1 * va[0] + s1 * va[1] + c1 * vb[0] - s1 * vb[1];
    const rIm = c1 * va[1] - s1 * va[0] + c1 * vb[1] + s1 * vb[0];
    let d = [0, 0];
    if (n === -1) d = [c1, -s1]; else if (n === 1) d = [c1, s1];
    return { b: [bRe, bIm], r: [rRe, rIm], d };
  }

  // ------------------------------------------------------------------ analytic output spectra (field-referred, pT/√Hz)
  // returns per-source PSD arrays for scheme A or B at frequencies fq
  function analytic(p, laserV, scheme, fq, opts) {
    const set = setup(p, scheme);
    const src = makeSources(p, laserV);
    const nMax = scheme === "A" ? 0 : (opts && opts.nMax) || 6;
    const keys = ["amb", "ls", "dc", "ac", "rin", "det"];
    const out = { f: fq, set, total: [], gain: [] };
    for (const k of keys) out[k] = [];
    for (const nu of fq) {
      const g0 = gains(set, p, nu, 0).b, G0 = g0[0] * g0[0] + g0[1] * g0[1];
      const acc = { amb: 0, ls: 0, dc: 0, ac: 0, rin: 0, det: 0 };
      for (let n = -nMax; n <= nMax; n++) {
        const fin = Math.abs(nu + n * set.w / TAU);
        if (fin < 1e-6) continue;
        const g = gains(set, p, nu, n);
        const Gb = g.b[0] ** 2 + g.b[1] ** 2, Gr = g.r[0] ** 2 + g.r[1] ** 2, Gd = g.d[0] ** 2 + g.d[1] ** 2;
        acc.amb += Gb * src.amb(fin);
        acc.dc += Gb * src.dc(fin);
        if (scheme === "B") acc.ac += Gb * src.ac(fin);
        acc.ls += Gb * src.ls(fin);
        acc.rin += Gr * src.rin(fin);
        acc.det += Gd * src.det(fin);
      }
      // light shift and RIN share one current; their correlation sign depends on the flank and the
      // laser detuning, so they are treated as independent here (in the simulation too)
      for (const k of keys) out[k].push(acc[k] / G0);
      const tot = (acc.amb + acc.dc + acc.ac + acc.det + acc.ls + acc.rin) / G0;
      out.total.push(tot);
      out.gain.push(Math.sqrt(G0));
    }
    return out;
  }

  // ------------------------------------------------------------------ FFT (radix-2, in place)
  function fft(re, im, inverse) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (inverse ? 2 : -2) * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang), half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < half; k++) {
          const a = i + k, b = a + half;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
    if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }

  function rng(seed) {                       // mulberry32 + Box-Muller
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r; do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
      const m = Math.sqrt(-2 * Math.log(r) / r); spare = y * m; return x * m;
    };
  }

  // Gaussian noise with one-sided PSD S(f)
  function colored(N, fs, S, g) {
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let k = 1; k < N / 2; k++) {
      const sig = Math.sqrt(S(k * fs / N) * fs * N / 4);
      const a = sig * g(), b = sig * g();
      re[k] = a; im[k] = b; re[N - k] = a; im[N - k] = -b;
    }
    re[N / 2] = Math.sqrt(S(fs / 2) * fs * N / 2) * g();
    fft(re, im, true);
    return re;
  }

  // biquad low-pass cascade (Butterworth, order 2*nb)
  function lpfDesign(fc, fs, nb) {
    const out = [];
    for (let i = 0; i < nb; i++) {
      const q = 1 / (2 * Math.cos(Math.PI * (2 * i + 1) / (4 * nb)));
      const w0 = TAU * fc / fs, al = Math.sin(w0) / (2 * q), cw = Math.cos(w0);
      const a0 = 1 + al;
      out.push({ b0: (1 - cw) / 2 / a0, b1: (1 - cw) / a0, b2: (1 - cw) / 2 / a0, a1: -2 * cw / a0, a2: (1 - al) / a0 });
    }
    return out;
  }
  function lpfMag(bq, f, fs) {
    let m = 1; const w = TAU * f / fs;
    for (const s of bq) {
      const c1 = Math.cos(w), s1 = Math.sin(w), c2 = Math.cos(2 * w), s2 = Math.sin(2 * w);
      const nr = s.b0 + s.b1 * c1 + s.b2 * c2, ni = -(s.b1 * s1 + s.b2 * s2);
      const dr = 1 + s.a1 * c1 + s.a2 * c2, di = -(s.a1 * s1 + s.a2 * s2);
      m *= Math.sqrt((nr * nr + ni * ni) / (dr * dr + di * di));
    }
    return m;
  }

  function welch(x, fs, L) {
    const N = x.length, w = new Float64Array(L); let w2 = 0;
    for (let i = 0; i < L; i++) { w[i] = 0.5 - 0.5 * Math.cos(TAU * i / L); w2 += w[i] * w[i]; }
    const P = new Float64Array(L / 2 + 1); let nseg = 0;
    const re = new Float64Array(L), im = new Float64Array(L);
    for (let s = 0; s + L <= N; s += L / 2) {
      // remove a straight line (mean and slope) from each segment
      let sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let i = 0; i < L; i++) { const y = x[s + i]; sx += i; sy += y; sxx += i * i; sxy += i * y; }
      const sl = (L * sxy - sx * sy) / (L * sxx - sx * sx), ic = (sy - sl * sx) / L;
      for (let i = 0; i < L; i++) { re[i] = (x[s + i] - ic - sl * i) * w[i]; im[i] = 0; }
      fft(re, im, false);
      for (let k = 0; k <= L / 2; k++) P[k] += (re[k] * re[k] + im[k] * im[k]);
      nseg++;
    }
    const f = new Float64Array(L / 2 + 1);
    for (let k = 0; k <= L / 2; k++) { f[k] = k * fs / L; P[k] *= (k === 0 || k === L / 2 ? 1 : 2) / (fs * w2 * nseg); }
    return { f, P, nseg };
  }

  // ------------------------------------------------------------------ time-domain simulation
  // Generates every source as a random time series, integrates the Bloch equation, runs each scheme's readout.
  // Each source is simulated alone (with the deterministic drive) and the noiseless run is subtracted,
  // which isolates its contribution exactly as the linear analysis does.
  function simulate(p, laserV, opt) {
    // sample rate follows the modulation frequency (≥ 16 samples per period); output rate 512 Hz
    const fsAuto = Math.min(65536, Math.max(8192, Math.pow(2, Math.ceil(Math.log2(16 * p.fm)))));
    opt = Object.assign({ fs: fsAuto, N: 1 << 19, seed: 12345 }, opt || {});
    const { fs, N } = opt, dec = Math.round(fs / 512), dt = 1 / fs, g = rng(opt.seed);
    const src = makeSources(p, laserV);
    const t0 = Date.now();
    // sources
    const dI = colored(N, fs, src.S_I, g);              // laser current [A] -> light shift
    const dIr = colored(N, fs, src.S_I, g);             // independent realisation -> RIN (see analytic())
    const amb = colored(N, fs, src.amb, g);
    const dc = colored(N, fs, src.dc, g);
    const ac = colored(N, fs, src.ac, g);
    const det = colored(N, fs, src.det, g);
    const sig = new Float64Array(N);
    for (let i = 0; i < N; i++) sig[i] = p.Bsig * Math.sin(TAU * p.fs_sig * i * dt);
    const fieldOf = {
      none: null, sig: [[sig, 1]], amb: p.amb ? [[amb, 1]] : [], ls: p.ls ? [[dI, src.kLS]] : [],
      dc: [[dc, 1]], ac: [[ac, 1]], rin: [], det: [],
      all: [[sig, 1], [amb, p.amb ? 1 : 0], [dI, p.ls ? src.kLS : 0], [dc, 1], [ac, 1]]
    };
    const rinOf = { rin: p.rin, all: p.rin };
    const detOf = { det: true, all: true };

    const fsOut = fs / dec;
    const res = {};
    for (const scheme of ["A", "B"]) {
      const set = setup(p, scheme);
      const G = set.G, eps = set.eps, D0 = set.D0, Dm = set.Dm, w = set.w, psi = set.psi;
      const fc = scheme === "A" ? Math.min(160, 0.3 * fsOut) : Math.min(160, 0.3 * fsOut, 0.35 * p.fm);
      const bq = lpfDesign(fc, fs, 4);
      const runs = scheme === "A" ? ["none", "sig", "amb", "ls", "dc", "rin", "det", "all"] : ["none", "sig", "amb", "ls", "dc", "ac", "rin", "det", "all"];
      const outs = {};
      let pdKeep = null;
      for (const run of runs) {
        const fl = fieldOf[run] || [];
        if (scheme === "A" && run === "all") fl.splice(4, 1);      // no modulation driver in scheme A
        const useRin = !!rinOf[run], useDet = !!detOf[run];
        let Sre = 1 / (1 + (D0 / G) ** 2), Sim = -(D0 / G) / (1 + (D0 / G) ** 2);
        // pre-settle on the periodic orbit for scheme B (start from harmonic-balance value)
        if (scheme === "B") { Sre = 0; Sim = 0; for (let k = -set.hb.K; k <= set.hb.K; k++) { Sre += set.hb.get(set.hb.p.re, k); Sim += set.hb.get(set.hb.p.im, k); } }
        const st = bq.map(() => [0, 0, 0, 0]);
        const o = new Float64Array(N / dec);
        const keepPD = scheme === "B" && run === "all";
        const pd = keepPD ? new Float32Array(N) : null;
        let sPrev = Math.sin(w * 0);
        for (let i = 0; i < N; i++) {
          // field at the cell
          let b = 0; for (let q = 0; q < fl.length; q++) b += fl[q][0][i] * fl[q][1];
          const sNext = Math.sin(w * (i + 1) * dt);
          const modMean = w > 0 ? Dm * (sNext - sPrev) / (w * dt) : 0;
          sPrev = sNext;
          const Dl = D0 + eps * b + modMean;
          // exact step for constant Δ over dt
          const ex = Math.exp(-G * dt), ph = -Dl * dt;
          const Er = ex * Math.cos(ph), Ei = ex * Math.sin(ph);
          const den = G * G + Dl * Dl;
          const fr = (G * G) / den, fi = (-G * Dl) / den;            // Γ/(Γ+iΔ)
          const oneEr = 1 - Er, oneEi = -Ei;
          const nr = Sre * Er - Sim * Ei + (fr * oneEr - fi * oneEi);
          const ni = Sre * Ei + Sim * Er + (fr * oneEi + fi * oneEr);
          Sre = nr; Sim = ni;
          // photodiode
          const rr = useRin ? src.kRIN * dIr[i] : 0;
          let V = (1 + rr) * (1 - p.C + p.C * Sre) + (useDet ? det[i] : 0);
          if (keepPD) pd[i] = V;
          if (scheme === "B") V = 2 * V * Math.cos(w * (i + 1) * dt - psi);
          // low-pass
          let x = V;
          for (let q = 0; q < bq.length; q++) {
            const s = bq[q], z = st[q];
            const y = s.b0 * x + s.b1 * z[0] + s.b2 * z[1] - s.a1 * z[2] - s.a2 * z[3];
            z[1] = z[0]; z[0] = x; z[3] = z[2]; z[2] = y; x = y;
          }
          if ((i + 1) % dec === 0) o[(i + 1) / dec - 1] = x;
        }
        outs[run] = o;
        if (keepPD) pdKeep = pd;
      }
      // field-referred spectra of each contribution
      const skip = Math.ceil(0.5 * fsOut);          // drop filter start-up
      const L = Math.pow(2, Math.floor(Math.log2((N / dec - skip) / 4)));   // ≈ 7 half-overlapped segments
      const comp = {};
      for (const run of runs) {
        if (run === "none") continue;
        const d = new Float64Array(outs[run].length - skip);
        for (let i = 0; i < d.length; i++) d[i] = outs[run][i + skip] - outs.none[i + skip];
        comp[run] = welch(d, fsOut, L);
      }
      // reference to the field with the analytic small-signal gain × the low-pass
      const f = comp.all.f, ref = new Float64Array(f.length);
      for (let k = 1; k < f.length; k++) {
        const g0 = gains(set, p, f[k], 0).b; ref[k] = Math.hypot(g0[0], g0[1]) * lpfMag(bq, f[k], fs);
      }
      const asd = {};
      for (const run in comp) { const a = new Float64Array(f.length); for (let k = 1; k < f.length; k++) a[k] = Math.sqrt(comp[run].P[k]) / ref[k]; asd[run] = a; }
      // tone check: recovered amplitude of the test signal
      const dS = new Float64Array(outs.sig.length - skip);
      for (let i = 0; i < dS.length; i++) dS[i] = outs.sig[i + skip] - outs.none[i + skip];
      let cs = 0, sn = 0; for (let i = 0; i < dS.length; i++) { const ph = TAU * p.fs_sig * (i + skip) / fsOut; cs += dS[i] * Math.cos(ph); sn += dS[i] * Math.sin(ph); }
      const toneOut = 2 * Math.hypot(cs, sn) / dS.length;
      const g0s = gains(set, p, p.fs_sig, 0).b;
      const toneRef = toneOut / (Math.hypot(g0s[0], g0s[1]) * lpfMag(bq, p.fs_sig, fs));
      res[scheme] = { f, asd, fc, toneRef, set: { D0, Dm, psi, w, BmNT: Dm / eps / 1e3 } };
      if (pdKeep) {
        // photodiode spectrum (relative ASD), long segments for resolution
        const Lp = 1 << 16, x = new Float64Array(N); for (let i = 0; i < N; i++) x[i] = pdKeep[i];
        const W = welch(x, fs, Lp);
        res.pd = { f: W.f, asd: W.P.map(Math.sqrt), df: fs / Lp };
      }
    }
    res.ms = Date.now() - t0;
    res.fsOut = fsOut; res.T = N / fs; res.fs = fs; res.N = N;
    return res;
  }

  // noise in a band from an analytic result on a fine grid: returns rms [pT] per key
  function bandRms(p, laserV, scheme, band) {
    const fq = logspace(band[0], band[1], 160);
    const a = analytic(p, laserV, scheme, fq);
    const keys = ["amb", "ls", "dc", "ac", "rin", "det", "total"], out = {};
    for (const k of keys) {
      let s = 0; for (let i = 1; i < fq.length; i++) s += 0.5 * (a[k][i] + a[k][i - 1]) * (fq[i] - fq[i - 1]);
      out[k] = Math.sqrt(s);
    }
    return out;
  }

  const API = { bandRms, DEFAULTS, COIL, coilCurrent, makeSources, setup, gains, analytic, simulate, optimumDm, slopeB, makeHB, logspace, logInterp, fft, welch, lpfDesign, lpfMag };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.LIK = API;
})(typeof self !== "undefined" ? self : (typeof window !== "undefined" ? window : globalThis));
