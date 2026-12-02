/* Mx-OPM frequency-noise model. Pure functions; runs in the browser (window.OPM) and in Node (module.exports).
   All spectra are one-sided amplitude spectral densities (ASD) unless named S* (PSD).
   Units: SI inside (A, V, W, Hz), field in pT, light shift in Hz. */
(function (root) {
  "use strict";
  const C = 299792458, QE = 1.602176634e-19, KT4 = 4 * 1.380649e-23 * 300;

  // ---------- helpers ----------
  function logInterp(xs, ys, x) {            // log-log interpolation, clamps with power-law extrapolation at ends
    const n = xs.length;
    if (x <= xs[0]) {
      const s = Math.log(ys[Math.min(6, n - 1)] / ys[0]) / Math.log(xs[Math.min(6, n - 1)] / xs[0]);
      return ys[0] * Math.pow(x / xs[0], s);
    }
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    const t = Math.log(x / xs[lo]) / Math.log(xs[hi] / xs[lo]);
    return Math.exp(Math.log(ys[lo]) + t * (Math.log(ys[hi]) - Math.log(ys[lo])));
  }
  function linInterp(xs, ys, x) {
    const n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0; while (xs[i + 1] < x) i++;
    const t = (x - xs[i]) / (xs[i + 1] - xs[i]);
    return ys[i] + t * (ys[i + 1] - ys[i]);
  }
  function slopeAt(xs, ys, x, w) {          // least-squares slope over x ± w
    let sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    for (let i = 0; i < xs.length; i++) if (Math.abs(xs[i] - x) <= w) { sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; n++; }
    return (n * sxy - sx * sy) / (n * sxx - sx * sx);
  }
  const sinc2 = (u) => { if (Math.abs(u) < 1e-9) return 1; const s = Math.sin(Math.PI * u) / (Math.PI * u); return s * s; };
  const logspace = (a, b, n) => Array.from({ length: n }, (_, i) => Math.pow(10, Math.log10(a) + (Math.log10(b) - Math.log10(a)) * i / (n - 1)));

  // ---------- defaults ----------
  const DEFAULTS = {
    // readout
    readout: "counter",     // "counter" = bench counter that wrote this file; "tdc" = on-board TDC7200, one period per reading
    fs: 50 / 0.26086447,    // reading rate of the file [Hz], from the 50 Hz line position
    tauG: 5e-3,             // counter gate [s]
    fsTDC: 2000,            // on-board reading rate [Hz] in TDC mode
    fL: 14574.8,            // oscillation frequency [Hz]
    sigTDC: 35e-12,         // timer single-shot [s] (TDC7200 typ.)
    hpf: 41e3, lpf: 159e3,  // RC band-pass corners in front of U19 and U20 [Hz]
    nSec: 2,                // RC band-pass sections before the timing edge (2 = on-board comparator U20, 1 = V_OUTA)
    famp: 35e3,             // U19 closed-loop bandwidth (MCP6N11-100: 35 MHz GBW / gain 1001) [Hz]
    tanTh: 0.10,            // comparator hysteresis / amplitude at the comparator (tan of the trigger phase)
    // laser
    interp: "sense",        // how the measured voltage maps to current: sense (V proportional to I) | anode (V across the VCSEL) | power
    kI: 1.0,                // scale applied to the inferred current noise
    I0: 1.36e-3,            // operating current [A] (firmware setpoint 29696 of 32767 = 1.5 mA)
    Vdc: 1.7606,            // DC of the noise measurement [V]
    Rth: 3.0,               // VCSEL thermal resistance [K/mW] -> current tuning
    TClam: 0.055,           // [nm/K] datasheet
    lam: 794.98,            // [nm]
    linewidth: 50e6,        // intrinsic laser linewidth FWHM [Hz] (datasheet max 100 MHz)
    rinInt: 1e-7,           // intrinsic RIN [1/sqrt(Hz)] (-140 dB/Hz)
    // atoms + loop
    gammaHzPerPT: 6.9958e-3,// 87Rb F=2 [Hz/pT]
    GamOpt: 300e6,          // optical HWHM [Hz]
    OD: 1.0,                // on-resonance optical depth
    x: 0.0,                 // detuning / GamOpt
    ALS: 2.5,               // peak light shift along B at |x| = 1, operating power [Hz]
    Gam0: 75, GamP: 75,     // transverse HWHM: unpumped + pump-broadened part [Hz]
    epsDeg: 20,             // loop phase error [deg]
    kAMPM: 0.02,            // electronics phase change per unit relative amplitude change [rad]
    m: 0.08,                // modulation depth of the PD signal (AC peak / DC)
    Ppd: 40e-6, resp: 0.55, Rf: 100e3,   // light on PD1, responsivity, TIA1 feedback
    regime: "osc",          // "osc" limit cycle | "sub" below threshold (filtered noise)
    GamCl: 0.5,             // closed-loop HWHM below threshold [Hz]
    kSub: 3.0,              // white-FM level below threshold = kSub * GamCl [Hz^2/Hz] (simulation)
    // magnetic field
    b1: 20,                 // ambient field noise at 1 Hz [pT/sqrt(Hz)]
    beta: 1.0,              // ASD slope of the ambient term (ASD ~ f^-beta)
    bw: 0.3,                // white ambient/field floor [pT/sqrt(Hz)]
    coil: "in",             // coil drivers: "in" (coarse filter in), "bypass", "off"
    coilK: 6,               // field per current [fT/pA] (X,Y 6; Z 0.7)
    coilProj: 0.7,          // projection of the coil field on B0
    // which laser paths are on
    paths: { amLS: true, amPull: true, amPM: true, fmLS: true, fmPull: true, fmPM: true, hyst: true, intFM: true }
  };

  // coil-driver current noise from the board doc (SPICE, pA/sqrt(Hz)) at 10, 100, 1000 Hz
  const COIL = { in: [29.1, 26.9, 75], bypass: [4100, 3000, 1800] };
  function coilCurrent(state, f) {
    if (state === "off") return 0;
    const v = COIL[state], fx = [10, 100, 1000];
    if (f < 10) return v[0] * Math.sqrt((1 + 10 / f) / 2); // DAC 1/f, corner near 10 Hz
    return logInterp(fx, v, f);
  }

  // ---------- datasheet operating point ----------
  function laserOP(p, DS) {
    const I = DS.I_mA, V = DS.V, P = DS.P_mW, ImA = p.I0 * 1e3;
    const V0 = linInterp(I, V, ImA);
    const rd = slopeAt(I, V, ImA, 0.25) * 1e3;           // ohm
    const eta = slopeAt(I, P, ImA, 0.3);                  // mW/mA = W/A
    const P0 = linInterp(I, P, ImA) * 1e-3;               // W
    const dPdiss = p.Vdc + p.I0 * rd - eta;               // W/A, d(VI - P)/dI
    const dlamdI = p.TClam * 1e-9 * (p.Rth * 1e3) * dPdiss; // m/A
    const dnudI = -C / Math.pow(p.lam * 1e-9, 2) * dlamdI;   // Hz/A (current up -> wavelength up -> frequency down)
    return { V0, rd, eta, P0, dPdiss, dlamdI, dnudI };
  }

  // measured laser-driver voltage ASD [V/rtHz] at f
  function laserV(f, LZ) { return logInterp(LZ.f, LZ.a, f); }

  // current noise [A/rtHz] for the chosen interpretation
  function currentNoise(dV, p, op) {
    const k = p.kI === undefined ? 1 : p.kI;
    if (p.interp === "anode") return k * dV / op.rd;
    if (p.interp === "sense") return k * dV * p.I0 / p.Vdc;
    return k * dV / p.Vdc * op.P0 / op.eta;                // "power": dV/Vdc is dP/P; equivalent current
  }

  // ---------- coefficients ----------
  function coeffs(p, op) {
    const x = p.x, q = 1 + x * x;
    const eps = p.epsDeg * Math.PI / 180;
    const Gam2 = p.Gam0 + p.GamP, Geff = Gam2 / Math.pow(Math.cos(eps), 2);
    const dLSdlnP = p.ALS * 2 * x / q;                    // Hz per unit dP/P
    const dLSdnu = p.ALS * 2 * (1 - x * x) / (q * q) / p.GamOpt;   // Hz per Hz of laser frequency
    const dlnRdnu = -2 * x / q / p.GamOpt;
    const dlnTdnu = p.OD * 2 * x / (q * q) / p.GamOpt;
    const am = op.eta / op.P0;                            // dlnP/dI [1/A]
    const fm = op.dnudI;                                  // dnu/dI [Hz/A]
    const pull = Math.tan(eps) * p.GamP;                  // Hz per unit dlnR
    // per-ampere coupling of each static path [Hz/A]
    const path = {
      amLS: am * dLSdlnP,
      amPull: am * pull,
      amPM: am * Geff * p.kAMPM,
      fmLS: fm * dLSdnu,
      fmPull: fm * pull * dlnRdnu,
      fmPM: fm * Geff * p.kAMPM * dlnTdnu
    };
    const dlnAdI = am + fm * dlnTdnu;                     // signal amplitude change per ampere [1/A]
    return { eps, Gam2, Geff, dLSdlnP, dLSdnu, dlnRdnu, dlnTdnu, am, fm, pull, path, dlnAdI };
  }

  // effective noise bandwidth at the comparator, referred to the signal at fL
  function noiseBW(p) {
    const H2 = (f) => { const a = (f / p.hpf) ** 2; return Math.pow((a / (1 + a)) / (1 + (f / p.lpf) ** 2), p.nSec) / (1 + (f / p.famp) ** 2); };
    let s = 0; const fs = logspace(10, 1e7, 3000);
    for (let i = 1; i < fs.length; i++) s += 0.5 * (H2(fs[i]) + H2(fs[i - 1])) * (fs[i] - fs[i - 1]);
    return s / H2(p.fL);
  }

  // ---------- the model ----------
  // returns physical frequency-noise PSD components S_nu(f) [Hz^2/Hz] and white readout terms
  function build(p, DS, LZ) {
    const op = laserOP(p, DS), c = coeffs(p, op);
    const on = p.paths;
    const staticK = (on.amLS ? c.path.amLS : 0) + (on.amPull ? c.path.amPull : 0) + (on.amPM ? c.path.amPM : 0)
                  + (on.fmLS ? c.path.fmLS : 0) + (on.fmPull ? c.path.fmPull : 0) + (on.fmPM ? c.path.fmPM : 0);
    // loop-mediated paths settle with the loop bandwidth Geff
    const fastK = (on.amLS ? c.path.amLS : 0) + (on.fmLS ? c.path.fmLS : 0);
    const slowK = staticK - fastK;

    // near-carrier noise -> additive phase noise
    const fLwin = (f0) => { let s = 0, n = 0; for (let i = 0; i < LZ.f.length; i++) if (LZ.f[i] > f0 / 1.15 && LZ.f[i] < f0 * 1.15) { s += LZ.a[i] ** 2; n++; } return Math.sqrt(s / Math.max(n, 1)); };
    const dIc = currentNoise(fLwin(p.fL), p, op);
    const dIwb = currentNoise(fLwin(Math.sqrt(p.hpf * p.lpf)), p, op);
    const Ipd = p.resp * p.Ppd;
    const rShot = Math.sqrt(2 * QE / Ipd), rTIA = Math.sqrt(KT4 / p.Rf) / Ipd;
    const rIntFM = Math.abs(c.dlnTdnu) * Math.sqrt(p.linewidth / Math.PI);
    const rLc = Math.abs(c.dlnAdI) * dIc, rLwb = Math.abs(c.dlnAdI) * dIwb;
    const Nc = rLc ** 2 + p.rinInt ** 2 + rIntFM ** 2 + rShot ** 2 + rTIA ** 2;
    const Nwb = rLwb ** 2 + p.rinInt ** 2 + rIntFM ** 2 + rShot ** 2 + rTIA ** 2;
    const Sphi = 2 * Nc / (p.m * p.m), SphiWB = 2 * Nwb / (p.m * p.m);
    const SleesonWhite = p.regime === "osc" ? Sphi * c.Geff * c.Geff : p.kSub * p.GamCl;
    const Beff = noiseBW(p);
    // edge jitter: sigma_phi^2 = N0*Beff/A^2 = (Sphi/2)*Beff
    const sigEadd = Math.sqrt(SphiWB * Beff / 2) / (2 * Math.PI * p.fL);
    const sigE = Math.sqrt(sigEadd ** 2 + p.sigTDC ** 2);
    // readout modes: "counter" (gate tauG, dead time between readings), "tdc" (one period per reading, independent edges),
    // "gapless" (every edge time-stamped, consecutive periods share an edge)
    const mode = p.readout;
    const tau = mode === "counter" ? Math.max(p.tauG, 1 / p.fL) : 1 / p.fL;
    const fsR = mode === "counter" ? p.fs : (mode === "tdc" ? p.fsTDC : p.fL);
    const sigY = Math.SQRT2 * sigE * p.fL / tau;           // Hz per reading (independent start and stop edges)
    const Sread = 2 * sigY * sigY / fsR;                   // Hz^2/Hz, white after sampling
    const readPSD = (f) => mode === "gapless"
      ? Math.pow(p.fL, 4) * (2 * sigE * sigE / fsR) * 4 * Math.pow(Math.sin(Math.PI * f / fsR), 2)
      : Sread;

    const gam = p.gammaHzPerPT;
    const intFMasd = Math.sqrt(p.linewidth / Math.PI);     // Hz/rtHz of laser frequency

    // physical PSD components at frequency f
    function comps(f) {
      const dI = currentNoise(laserV(f, LZ), p, op);
      const hl = 1 / Math.sqrt(1 + (f / c.Geff) ** 2);       // loop settling for pulling / AM-PM paths
      // coherent static sum (fast + slow parts with the loop low-pass, phase ignored beyond magnitude)
      const re = fastK + slowK * hl * hl, im = -slowK * hl * hl * (f / c.Geff);
      const hyst = on.hyst ? f * p.tanTh * Math.abs(c.dlnAdI) : 0;    // derivative path, in quadrature
      const laser = (re * re + im * im + hyst * hyst) * dI * dI;
      const single = {};
      for (const k of ["amLS", "amPull", "amPM", "fmLS", "fmPull", "fmPM"]) {
        const fast = (k === "amLS" || k === "fmLS");
        single[k] = on[k] ? (c.path[k] * (fast ? 1 : hl)) ** 2 * dI * dI : 0;
      }
      single.hyst = hyst * hyst * dI * dI;
      const intFM = on.intFM ? (c.dLSdnu * intFMasd) ** 2 : 0;
      const amb = (gam ** 2) * ((p.b1 * Math.pow(f, -p.beta)) ** 2 + p.bw ** 2);
      const ic = coilCurrent(p.coil, f);                     // pA/rtHz
      const coil = (gam * ic * p.coilK * 1e-3 * p.coilProj) ** 2;   // fT->pT
      return { laser, single, intFM, leeson: SleesonWhite, amb, coil, dI };
    }

    // readout: gate + sampling with aliasing
    function readoutPSD(f, getter) {
      let s = 0; const kmax = Math.min(400, Math.ceil(40 / (tau * fsR)) + 2);
      for (let k = 0; k <= kmax; k++) {
        const u1 = k * fsR + f; s += getter(u1) * sinc2(u1 * tau);
        if (k > 0) { const u2 = k * fsR - f; if (u2 > 0) s += getter(u2) * sinc2(u2 * tau); }
      }
      return s;
    }

    return { op, c, dIc, dIwb, rLc, rShot, rTIA, rIntFM, Nc, Nwb, Sphi, SphiWB, SleesonWhite, Beff, sigE, sigEadd, sigY, Sread, readPSD, tau, fsR, mode, comps, readoutPSD };
  }

  // evaluate model ASDs at frequencies fq (Hz) as seen in the readings (gate + sampling with aliasing)
  function evaluate(p, DS, LZ, fq) {
    const M = build(p, DS, LZ);
    const keys = ["laser", "intFM", "leeson", "amb", "coil"];
    const sk = ["amLS", "amPull", "amPM", "fmLS", "fmPull", "fmPM", "hyst"];
    const out = { f: fq, total: [], read: [], physTotal: [], single: {} };
    for (const k of keys) out[k] = [];
    for (const k of sk) out.single[k] = [];
    const tau = M.tau, fsR = M.fsR;
    const kmax = Math.min(1200, Math.ceil(20 / (tau * fsR)) + 2);
    for (const f of fq) {
      const acc = { laser: 0, intFM: 0, leeson: 0, amb: 0, coil: 0 };
      const accS = { amLS: 0, amPull: 0, amPM: 0, fmLS: 0, fmPull: 0, fmPM: 0, hyst: 0 };
      const add = (u) => {
        if (u <= 0) return;
        const w = sinc2(u * tau); if (w < 1e-16) return;
        const c = M.comps(u);
        for (const k of keys) acc[k] += w * c[k];
        for (const k of sk) accS[k] += w * c.single[k];
      };
      for (let k = 0; k <= kmax; k++) { add(k * fsR + f); if (k > 0) add(k * fsR - f); }
      const rd = M.readPSD(f); let tot = rd;
      for (const k of keys) { out[k].push(Math.sqrt(acc[k])); tot += acc[k]; }
      for (const k of sk) out.single[k].push(Math.sqrt(accS[k]));
      out.read.push(Math.sqrt(rd));
      out.total.push(Math.sqrt(tot));
      const cf = M.comps(f); out.physTotal.push(Math.sqrt(cf.laser + cf.intFM + cf.leeson + cf.amb + cf.coil));
    }
    out.M = M;
    return out;
  }

  // band-pass power transfer in front of the timing edge (normalised later)
  function bpH2(p, f) { const a = (f / p.hpf) ** 2; return Math.pow((a / (1 + a)) / (1 + (f / p.lpf) ** 2), p.nSec) / (1 + (f / p.famp) ** 2); }

  // ---------- fitting (Nelder-Mead on log ASD) ----------
  function nelderMead(fun, x0, step, iters) {
    const n = x0.length; let S = [x0.slice()];
    for (let i = 0; i < n; i++) { const v = x0.slice(); v[i] += step[i]; S.push(v); }
    let F = S.map(fun);
    for (let it = 0; it < iters; it++) {
      const idx = F.map((v, i) => i).sort((a, b) => F[a] - F[b]); S = idx.map((i) => S[i]); F = idx.map((i) => F[i]);
      const cen = Array(n).fill(0); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) cen[j] += S[i][j] / n;
      const xr = cen.map((v, j) => v + (v - S[n][j])); const fr = fun(xr);
      if (fr < F[0]) { const xe = cen.map((v, j) => v + 2 * (v - S[n][j])); const fe = fun(xe); if (fe < fr) { S[n] = xe; F[n] = fe; } else { S[n] = xr; F[n] = fr; } }
      else if (fr < F[n - 1]) { S[n] = xr; F[n] = fr; }
      else { const xc = cen.map((v, j) => v + 0.5 * (S[n][j] - v)); const fc = fun(xc);
        if (fc < F[n]) { S[n] = xc; F[n] = fc; } else { for (let i = 1; i <= n; i++) { S[i] = S[i].map((v, j) => S[0][j] + 0.5 * (v - S[0][j])); F[i] = fun(S[i]); } } }
    }
    const i0 = F.indexOf(Math.min(...F)); return { x: S[i0], f: F[i0] };
  }

  // fit chosen parameters (names) in log space to measured bins [{f, asd}] between fmin and fmax
  function fit(p, DS, LZ, bins, names, fmin, fmax, iters) {
    const sel = bins.filter((b) => b[0] >= fmin && b[0] <= fmax);
    const fq = sel.map((b) => b[0]), y = sel.map((b) => Math.log(b[1]));
    const lin = { beta: true };
    const hi = { m: 1, x: 5, kI: 100 };                           // parameters fitted linearly, others in log
    const toX = (q) => names.map((k) => lin[k] ? q[k] : Math.log(q[k]));
    const fromX = (v, q) => { const r = Object.assign({}, q, { paths: q.paths }); names.forEach((k, i) => { r[k] = lin[k] ? v[i] : Math.exp(v[i]); }); return r; };
    const cost = (v) => {
      const q = fromX(v, p); if (q.beta !== undefined && (q.beta < 0 || q.beta > 3)) return 1e9;
      for (const k of names) if (hi[k] !== undefined && q[k] > hi[k]) return 1e9;
      const e = evaluate(q, DS, LZ, fq); let s = 0;
      for (let i = 0; i < fq.length; i++) { const d = Math.log(e.total[i]) - y[i]; s += d * d; }
      return s / fq.length;
    };
    const r = nelderMead(cost, toX(p), names.map((k) => lin[k] ? 0.3 : 0.7), iters || 160);
    return { p: fromX(r.x, p), rms: Math.sqrt(r.f) };
  }

  const API = { bpH2, DEFAULTS, COIL, logInterp, linInterp, laserOP, currentNoise, coeffs, noiseBW, build, evaluate, fit, logspace, sinc2, coilCurrent };
  if (typeof module !== "undefined" && module.exports) module.exports = API; else root.OPM = API;
})(typeof window !== "undefined" ? window : globalThis);
