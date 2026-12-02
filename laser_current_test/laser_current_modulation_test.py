#!/usr/bin/env python3
"""Measure how the Mx oscillation frequency follows the laser current.

The ATtiny firmware, built with ENABLE_CURRENT_MOD = 1, switches the laser
current in a square wave around its set point: +a codes for the first half of
each period, -a for the second, with a stepping through a list of amplitudes
in blocks (default 0, 4, 8, 16 codes; 1 code = 45.8 nA). This script finds
that square wave in a frequency log and fits the coupling

    K = df / dI   [Hz per uA of laser current]

then compares it with the noise model in ../data.json:

    ~0.05 Hz/uA  amplitude (power) paths only
    ~5    Hz/uA  best estimate of the noise model
    ~26   Hz/uA  needed for laser current noise to explain the whole 1/f rise

Subcommands

    plan      expected signal, noise and run length for each scenario
    simulate  write a synthetic frequency log, to rehearse the analysis
    analyze   fit K in one or more frequency logs and write a report

Frequency logs

    counter   one reading per line (a bench counter's data log, as
              DataLogA_20261005_114543.csv). The reading rate comes from
              --fs, or with --fs auto from the 50 Hz mains line.
    stream    two columns, time in seconds and frequency in Hz, with or
              without a header (the STM32 'Time_s,Frequency_Hz' stream).

Examples

    python3 laser_current_modulation_test.py plan
    python3 laser_current_modulation_test.py simulate sim.csv --K 5.3
    python3 laser_current_modulation_test.py analyze sim.csv
    python3 laser_current_modulation_test.py analyze run_4700.csv run_4730.csv \\
        --label "SL 4700" --label "SL 4730" --out report_temp

Needs numpy and matplotlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DATA = HERE.parent / "data.json"

# ---------------------------------------------------------------- constants
CODE_UA = 1.5e3 / 32768               # one DAC code in uA (1.5 mA = 1500 uA full scale / 32768) = 0.04578 uA
GAMMA_HZ_PER_PT = 6.9958e-3            # 87Rb F = 2
DNU_DI_MHZ_PER_UA = 133.7              # VCSEL current tuning used by the noise model
GAMMA_OPT_MHZ = 300.0                  # optical half-width used by the noise model
SCENARIOS = [                          # (name, K in Hz/uA)
    ("amplitude paths only", 0.054),
    ("best estimate", 5.3),
    ("laser explains all", 26.0),
]
# best-fit noise of the 5 Oct log, used by plan and simulate
NOISE_B1_HZ = 44.0 * GAMMA_HZ_PER_PT   # 0.308 Hz/rtHz at 1 Hz
NOISE_BETA = 0.733
NOISE_WHITE_HZ = 0.0142
MAINS_AMP_HZ = 8.1
DETECT_SNR = 30.0                      # peak / mean noise power needed to call the square wave found


@dataclass
class Schedule:
    period: float = 0.8                 # s, firmware MOD_PERIOD_MS / 1000
    block_cycles: int = 75              # MOD_BLOCK_CYCLES
    amps: list = field(default_factory=lambda: [0, 4, 8, 16])   # MOD_AMPLITUDES, codes
    lead: float = 20.0                  # MOD_LEAD_S

    def amp_at_cycle(self, cycle: np.ndarray) -> np.ndarray:
        idx = (np.floor_divide(cycle, self.block_cycles) % len(self.amps)).astype(int)
        return np.asarray(self.amps, float)[idx]


# ---------------------------------------------------------------- loading
_NUM = re.compile(r"^[\s]*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?[\s]*$")


def _is_num(s: str) -> bool:
    return bool(_NUM.match(s))


def load_log(path: Path, fmt: str, fs, mains: float):
    """Return (t [s], f [Hz], info dict)."""
    lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    rows = []
    for ln in lines:
        parts = [p for p in re.split(r"[,;\t ]+", ln) if p]
        if parts and all(_is_num(p) for p in parts):
            rows.append([float(p) for p in parts])
    if not rows:
        raise SystemExit(f"{path}: no numeric rows found")
    ncol = max(len(r) for r in rows)
    kind = fmt if fmt != "auto" else ("stream" if ncol >= 2 else "counter")
    info = {"file": str(path), "format": kind}
    if kind == "stream":
        arr = np.array([r[:2] for r in rows if len(r) >= 2])
        t, f = arr[:, 0], arr[:, 1]
        o = np.argsort(t)
        t, f = t[o] - t[o][0], f[o]
        info["reading_rate"] = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else float("nan")
    else:
        f = np.array([r[0] for r in rows])
        if fs in (None, "auto"):
            fs_val = infer_fs(f, mains)
            info["fs_source"] = f"inferred from the {mains:g} Hz line"
        else:
            fs_val = float(fs)
            info["fs_source"] = "given"
        t = np.arange(len(f)) / fs_val
        info["reading_rate"] = fs_val
    good = np.isfinite(f) & np.isfinite(t)
    t, f = t[good], f[good]
    med = np.median(f)
    mad = 1.4826 * np.median(np.abs(f - med)) or 1.0
    keep = np.abs(f - med) < 12 * mad
    info["n_readings"] = int(len(f))
    info["n_outliers"] = int((~keep).sum())
    info["mean_hz"] = float(np.mean(f[keep]))
    info["duration_s"] = float(t[keep][-1] - t[keep][0])
    return t[keep], f[keep], info


def infer_fs(f: np.ndarray, mains: float) -> float:
    """Reading rate from the strongest line above 0.02 cycles/reading, taken as the mains line (unaliased branch)."""
    x = f - np.mean(f)
    n = min(len(x), 1 << 15)
    seg = x[:n] * np.hanning(n)
    p = np.abs(np.fft.rfft(seg)) ** 2
    c = np.fft.rfftfreq(n, 1.0)
    m = c > 0.02
    k = np.argmax(p * m)
    if 0 < k < len(p) - 1:   # parabolic refinement
        a, b, cc = np.log(p[k - 1] + 1e-30), np.log(p[k] + 1e-30), np.log(p[k + 1] + 1e-30)
        k = k + 0.5 * (a - cc) / (a - 2 * b + cc)
    r = k / n
    fs = mains / r
    if not (20 < fs < 5000):
        raise SystemExit(f"could not infer the reading rate (got {fs:.1f}/s); pass --fs")
    return fs


# ---------------------------------------------------------------- analysis core
def bin_series(t, f, dt):
    idx = np.floor((t - t[0]) / dt).astype(np.int64)
    n = np.bincount(idx)
    sf = np.bincount(idx, weights=f)
    st = np.bincount(idx, weights=t)
    ok = n > 0
    return st[ok] / n[ok], sf[ok] / n[ok]


def highpass(t, x, width):
    """Subtract a centred running mean of the given width (s)."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.searchsorted(t, t - width / 2)
    hi = np.searchsorted(t, t + width / 2, side="right")
    return x - (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)


def find_modulation(tb, xb, period, tol=0.04):
    """Search the fundamental of the square wave near 1/period. Returns (f_mod, detected, snr, grid, power, noise)."""
    f0 = 1.0 / period
    T = tb[-1] - tb[0]
    x = highpass(tb, xb - xb.mean(), period)
    step = 0.1 / T
    grid = np.arange(f0 * (1 - tol), f0 * (1 + tol), step)
    pw = np.empty(len(grid))
    tt = tb - tb[0]
    for i in range(0, len(grid), 64):
        g = grid[i:i + 64]
        ph = 2 * np.pi * np.outer(g, tt)
        with np.errstate(all="ignore"):           # Accelerate BLAS raises spurious FP flags here
            re_, im_ = np.cos(ph) @ x, np.sin(ph) @ x
        pw[i:i + 64] = re_ ** 2 + im_ ** 2
    k = int(np.argmax(pw))
    fk = grid[k]
    if 0 < k < len(pw) - 1:
        a, b, c = pw[k - 1], pw[k], pw[k + 1]
        den = a - 2 * b + c
        if den < 0:
            fk = grid[k] + 0.5 * (a - c) / den * step
    away = np.abs(np.arange(len(pw)) - k) > 12
    noise = np.median(pw[away]) / math.log(2)           # mean noise power of the search
    snr = pw[k] / noise
    return fk, snr > DETECT_SNR, snr, grid, pw, noise


def square(tt, t0, period):
    ph = np.mod((tt - t0) / period, 1.0)
    return np.where(ph < 0.5, 1.0, -1.0)


def per_period(tb, xb, t0, period, min_cover=0.7, lines=()):
    """Least-squares step per period: x = c*sq + b0 + b1*(t - mid) [+ sin/cos at each line frequency].
    Returns k, mid, c."""
    k0 = int(math.ceil((tb[0] - t0) / period))
    k1 = int(math.floor((tb[-1] - t0) / period)) - 1
    ks, mids, cs = [], [], []
    starts = np.searchsorted(tb, t0 + np.arange(k0, k1 + 2) * period)
    dt_med = np.median(np.diff(tb))
    for j, k in enumerate(range(k0, k1 + 1)):
        a, b = starts[j], starts[j + 1]
        if b - a < min_cover * period / dt_med:
            continue
        tt, xx = tb[a:b], xb[a:b]
        s = square(tt, t0, period)
        if abs(s.sum()) > 0.3 * len(s):
            continue
        mid = t0 + (k + 0.5) * period
        cols = [s, np.ones_like(tt), tt - mid]
        for fl in lines:
            cols += [np.cos(2 * np.pi * fl * tt), np.sin(2 * np.pi * fl * tt)]
        A = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(A, xx, rcond=None)
        ks.append(k); mids.append(mid); cs.append(coef[0])
    return np.array(ks), np.array(mids), np.array(cs)


def match_schedule(ks, cs, sched: Schedule, keep=None):
    """Best schedule offset m: model c_k = Kc * a[(k+m)], over the periods in keep. Returns (m, Kc, resid)."""
    if keep is None:
        keep = np.ones(len(ks), bool)
    L = sched.block_cycles * len(sched.amps)
    kk, cc = ks[keep], cs[keep]
    best = (0, 0.0, np.inf)
    for m in range(L):
        a = sched.amp_at_cycle(kk + m)
        saa = (a * a).sum()
        if saa == 0:
            continue
        Kc = (cc * a).sum() / saa
        r = ((cc - Kc * a) ** 2).sum()
        if r < best[2]:
            best = (m, Kc, r)
    return best


def robust_match(ks, cs, sched: Schedule, n_iter=4, clip=5.0):
    """match_schedule with rejection of periods that do not follow the schedule
    (the firmware's hold before the first period, lost lock, glitches). Returns (m, Kc, resid, keep)."""
    keep = np.ones(len(ks), bool)
    for _ in range(n_iter):
        m, Kc, r = match_schedule(ks, cs, sched, keep)
        res = cs - Kc * sched.amp_at_cycle(ks + m)
        sig = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) or np.std(res[keep]) or 1.0
        new = np.abs(res) < clip * sig
        if new.sum() < 4 or (new == keep).all():
            break
        keep = new
    m, Kc, r = match_schedule(ks, cs, sched, keep)
    return m, Kc, r, keep


@dataclass
class Result:
    label: str
    file: str
    detected: bool
    snr: float
    f_mod_hz: float
    period_s: float
    osc_error_pct: float
    K_hz_per_uA: float
    K_err_hz_per_uA: float
    detection_limit_hz_per_uA: float
    sign_resolved: bool
    sign_delta_chi2: float
    per_amp: list
    linearity_k3_rel_at_max: float
    n_periods: int
    n_periods_rejected: int
    sigma_c_hz: float
    light_shift_equiv_hz: float
    implied: dict
    info: dict


def analyze_one(path: Path, label: str, sched: Schedule, args) -> tuple[Result, dict]:
    t, f, info = load_log(path, args.format, args.fs, args.mains)
    if args.skip > 0:
        m = t >= t[0] + args.skip
        t, f = t[m], f[m]
    tb, fb = bin_series(t, f, args.bin)
    xb = fb - fb.mean()
    f_mod, detected, snr, grid, pw, noise = find_modulation(tb, xb, sched.period, args.tol)
    # smallest coupling the search would have found: fundamental of a +-c square wave is 4c/pi,
    # summed coherently over the record with the schedule's mean amplitude
    mean_amp = float(np.mean(sched.amps)) * CODE_UA
    K_limit = math.sqrt(DETECT_SNR * noise) / (len(xb) / 2 * 4 / math.pi * mean_amp) if mean_amp > 0 else float("nan")
    period = 1.0 / f_mod
    # phase of the fundamental
    hp = highpass(tb, xb, period)
    w = 2 * np.pi * f_mod
    A = np.column_stack([np.cos(w * tb), np.sin(w * tb)])
    (ca, sb), *_ = np.linalg.lstsq(A, hp, rcond=None)
    t0 = math.atan2(-ca, sb) / w

    # per-period fits on the raw readings (binning blurs the edges), with the mains harmonics as nuisance terms
    xr = f - fb.mean()
    lines = () if args.mains <= 0 or args.no_mains else tuple(h * args.mains for h in (1, 2, 3, 5))
    fits = []
    for shift in (0.0, 0.5):
        tt0 = t0 + shift * period
        ks, mids, cs = per_period(t, xr, tt0, period, lines=lines)
        if len(ks) < 4:
            continue
        m, Kc, r, keep = robust_match(ks, cs, sched)
        # refine the edge time: maximise the matched response over +-4 % of a period
        if detected:
            def score(d):
                k2, _, c2 = per_period(t, xr, tt0 + d, period, lines=lines)
                ok = np.isin(k2, ks[keep])
                k2, c2 = k2[ok], c2[ok]
                a2 = sched.amp_at_cycle(k2 + m)
                saa = (a2 * a2).sum()
                return (c2 * a2).sum() ** 2 / saa if saa else 0.0
            ds = np.linspace(-0.04, 0.04, 9) * period
            sc = np.array([score(d) for d in ds])
            j = int(np.argmax(sc))
            d = ds[j]
            if 0 < j < len(ds) - 1:
                den = sc[j - 1] - 2 * sc[j] + sc[j + 1]
                if den < 0:
                    d = ds[j] + 0.5 * (sc[j - 1] - sc[j + 1]) / den * (ds[1] - ds[0])
            tt0 = tt0 + d
            ks, mids, cs = per_period(t, xr, tt0, period, lines=lines)
            m, Kc, r, keep = robust_match(ks, cs, sched)
        fits.append(dict(shift=shift, t0=tt0, ks=ks, mids=mids, cs=cs, m=m, Kc=Kc, r=r, keep=keep,
                         rn=r / max(keep.sum() - 1, 1)))
    if not fits:
        raise SystemExit(f"{path}: too few complete modulation periods")
    # Which half of the period is the +a half? The firmware starts every block with +a, so with the right
    # alignment the first and last period of each block are clean steps; with the wrong one they straddle
    # two blocks. Score only those boundary periods, without rejection, where the neighbours are on schedule.
    for fit in fits:
        res_k = fit["cs"] - fit["Kc"] * sched.amp_at_cycle(fit["ks"] + fit["m"])
        sig = 1.4826 * np.median(np.abs(res_k[fit["keep"]])) or 1.0
        kept = set(fit["ks"][fit["keep"]].tolist())
        pos = (fit["ks"] + fit["m"]) % sched.block_cycles
        edge = (pos == 0) | (pos == sched.block_cycles - 1)
        nb_ok = np.array([(k - 2 in kept) and (k + 2 in kept) for k in fit["ks"].tolist()])
        sel = edge & nb_ok
        fit["edge_chi2"] = float((res_k[sel] ** 2).sum() / sig ** 2)
        fit["edge_n"] = int(sel.sum())
    if len(fits) > 1 and min(f["edge_n"] for f in fits) >= 4:
        fits.sort(key=lambda d: d["edge_chi2"])
    else:
        fits.sort(key=lambda d: d["rn"])
    best = fits[0]
    kp = best["keep"]
    n_rejected = int((~kp).sum())
    for key in ("ks", "mids", "cs"):
        best[key + "_all"] = best[key]
        best[key] = best[key][kp]
    ks, mids, cs, m, Kc = best["ks"], best["mids"], best["cs"], best["m"], best["Kc"]
    a = sched.amp_at_cycle(ks + m)
    n = len(cs)
    sig_c = math.sqrt(best["r"] / max(n - 1, 1))
    nonzero = sorted({x for x in sched.amps if x != 0})
    sign_resolved, dchi2 = False, 0.0
    if detected and len(fits) > 1 and (0 in sched.amps or len(nonzero) > 1):
        if min(f["edge_n"] for f in fits) >= 4:
            dchi2 = fits[1]["edge_chi2"] - best["edge_chi2"]
            sign_resolved = dchi2 > 9
    # error on Kc: formal and from block-to-block scatter
    saa = (a * a).sum()
    err_formal = sig_c / math.sqrt(saa) if saa > 0 else float("nan")
    blk = np.floor_divide(ks + m, sched.block_cycles)
    kb = []
    for b in np.unique(blk):
        sel = blk == b
        aa = a[sel]
        if (aa != 0).any() and sel.sum() >= 5:
            kb.append((cs[sel] * aa).sum() / (aa * aa).sum())
    err_blocks = float(np.std(kb, ddof=1) / math.sqrt(len(kb))) if len(kb) >= 3 else float("nan")
    err_c = np.nanmax([err_formal, err_blocks])
    if not sign_resolved:
        Kc = abs(Kc)
    K = Kc / CODE_UA
    Kerr = err_c / CODE_UA
    # per amplitude
    per_amp = []
    for amp in sorted(set(sched.amps)):
        sel = a == amp
        if not sel.any():
            continue
        cm = float(cs[sel].mean())
        ce = float(cs[sel].std(ddof=1) / math.sqrt(sel.sum())) if sel.sum() > 1 else float("nan")
        if not sign_resolved:
            cm = cm * np.sign(best["Kc"]) if best["Kc"] != 0 else cm
        per_amp.append(dict(amp_codes=amp, amp_uA=amp * CODE_UA, n=int(sel.sum()), half_step_hz=cm, err_hz=ce,
                            K_hz_per_uA=(cm / (amp * CODE_UA) if amp else None)))
    # odd nonlinearity: c = K1 a + K3 a^3
    k3rel = float("nan")
    if len(nonzero) >= 2:
        sel = a != 0
        X = np.column_stack([a[sel], a[sel] ** 3])
        (k1, k3), *_ = np.linalg.lstsq(X, cs[sel] * (1 if sign_resolved else np.sign(best["Kc"] or 1)), rcond=None)
        amax = max(nonzero)
        k3rel = float(k3 * amax ** 3 / (k1 * amax)) if k1 != 0 else float("nan")
    # residual noise spectrum after removing the fitted square wave
    # subtract the fitted square wave from the raw readings (sharp edges on both), then bin
    if detected:
        kk = np.floor((t - best["t0"]) / period).astype(int)
        resid_raw = xr - best["Kc"] * sched.amp_at_cycle(kk + m) * square(t, best["t0"], period)
    else:
        resid_raw = xr
    tr, rb = bin_series(t, resid_raw, args.bin)
    fr, asd = welch_uniform(tr, rb, args.bin)
    implied = implied_noise(abs(K) if detected else K_limit, fr, asd)

    res = Result(label=label, file=str(path), detected=bool(detected), snr=float(snr), f_mod_hz=float(f_mod),
                 period_s=float(period), osc_error_pct=float((sched.period / period - 1) * 100),
                 K_hz_per_uA=float(K), K_err_hz_per_uA=float(Kerr), detection_limit_hz_per_uA=float(K_limit),
                 sign_resolved=bool(sign_resolved),
                 sign_delta_chi2=float(dchi2), per_amp=per_amp, linearity_k3_rel_at_max=k3rel, n_periods=int(n),
                 n_periods_rejected=n_rejected,
                 sigma_c_hz=float(sig_c), light_shift_equiv_hz=float(abs(K) * GAMMA_OPT_MHZ / (2 * DNU_DI_MHZ_PER_UA)),
                 implied=implied["summary"], info=info)
    extra = dict(t=t, f=f, tb=tb, xb=xb, best=best, a=a, period=period, grid=grid, pw=pw, fr=fr, asd=asd,
                 implied=implied, sched=sched)
    return res, extra


def welch_uniform(tb, x, dt, seg_s=40.0):
    """ASD of a binned series, after interpolation onto a uniform grid."""
    tu = np.arange(tb[0], tb[-1], dt)
    xu = np.interp(tu, tb, x)
    n = int(min(len(xu), round(seg_s / dt)))
    n = max(n, 64)
    w = np.hanning(n)
    acc, k = 0.0, 0
    for i in range(0, len(xu) - n + 1, n // 2):
        s = xu[i:i + n]
        s = s - np.polyval(np.polyfit(np.arange(n), s, 1), np.arange(n))
        acc = acc + np.abs(np.fft.rfft(s * w)) ** 2
        k += 1
    fs = 1.0 / dt
    psd = 2 * acc / max(k, 1) / (fs * (w * w).sum())
    fr = np.fft.rfftfreq(n, dt)
    return fr[1:], np.sqrt(psd[1:])


def load_model():
    if not MODEL_DATA.exists():
        return None
    try:
        return json.loads(MODEL_DATA.read_text())
    except Exception:
        return None


def laser_dI(fq, model, interp):
    """Laser current noise [uA/rtHz] from the driver spectrum in data.json."""
    lf = np.array([r[0] for r in model["laser"]])
    la = np.array([r[1] for r in model["laser"]])
    dv = np.exp(np.interp(np.log(fq), np.log(lf), np.log(la)))
    if interp == "sense":
        return dv * 1.36e-3 / model.get("laser_vdc", 1.7606) * 1e6
    return dv / 140.6 * 1e6     # across the VCSEL, r_d at 1.36 mA


def implied_noise(K, fr, asd):
    model = load_model()
    out = {"summary": {}}
    if model is None:
        out["summary"]["note"] = f"{MODEL_DATA} not found; implied-noise comparison skipped"
        return out
    bins = np.array(model["meas_bins"])
    f_lo = max(0.33, float(model["laser"][0][0]))      # the driver spectrum starts here
    fq = np.logspace(math.log10(f_lo), math.log10(min(95.0, fr[-1] if len(fr) else 95.0)), 120)
    out["fq"] = fq
    out["oct5"] = (bins[:, 0], bins[:, 1])
    for interp in ("sense", "anode"):
        out[interp] = K * laser_dI(fq, model, interp)
    for f0 in (1.0, 10.0):
        meas_oct = float(np.exp(np.interp(math.log(f0), np.log(bins[:, 0]), np.log(bins[:, 1]))))
        run = float(np.exp(np.interp(math.log(f0), np.log(fr), np.log(asd)))) if len(fr) else float("nan")
        for interp in ("sense", "anode"):
            v = float(K * laser_dI(np.array([f0]), model, interp)[0])
            out["summary"][f"{interp}_{f0:g}Hz"] = dict(laser_hz=v, share_of_oct5_power=(v / meas_oct) ** 2,
                                                        share_of_this_run_power=(v / run) ** 2 if run == run else None)
        out["summary"][f"oct5_{f0:g}Hz"] = meas_oct
        out["summary"][f"this_run_{f0:g}Hz"] = run
    return out


# ---------------------------------------------------------------- report
def verdict(K, Kerr):
    lo, hi = K - 2 * Kerr, K + 2 * Kerr
    names = [n for n, v in SCENARIOS if lo <= v <= hi]
    if K < 0.2 and hi < 1:
        return "Consistent with amplitude paths only: the laser current does not set the 1/f rise."
    if hi < 15:
        return ("Laser current couples through the wavelength, but too weakly to explain the whole spectrum; "
                "most of the 1/f rise is something else (field, temperature).")
    if lo > 15:
        return "Strong coupling: laser current noise can explain most of the 1/f rise."
    return "In between: see the implied-noise shares." + (f" Matches: {', '.join(names)}." if names else "")


def sched_amps_codes(r: "Result"):
    return [d["amp_codes"] for d in r.per_amp] or [16]


def print_report(r: Result):
    p = print
    p(f"\n=== {r.label}  ({Path(r.file).name})")
    p(f"  readings {r.info['n_readings']} ({r.info['n_outliers']} outliers dropped), {r.info['duration_s']:.0f} s, "
      f"rate {r.info['reading_rate']:.2f}/s ({r.info.get('fs_source', 'time stamps')}), mean {r.info['mean_hz']:.2f} Hz")
    if r.detected:
        p(f"  modulation found: {r.f_mod_hz:.5f} Hz, period {r.period_s * 1e3:.2f} ms "
          f"(firmware clock {r.osc_error_pct:+.2f} %), peak/noise {r.snr:.0f}")
    else:
        p(f"  modulation not found: best peak/noise {r.snr:.0f}, {DETECT_SNR:.0f} needed")
    if not r.detected:
        p(f"  No square wave in the data. IF the firmware ran ENABLE_CURRENT_MOD for the whole log, then "
          f"|K| < {r.detection_limit_hz_per_uA:.2g} Hz/uA (the smallest coupling this record would reveal).")
        p("  Confirm the test mode first: V_PD2 (laser monitor) AC-coupled on a scope shows a "
          f"±{max(sched_amps_codes(r)) * CODE_UA * 0.175:.2f} % power square wave in the largest block.")
        for n, v in SCENARIOS:
            p(f"    vs {n:<22s} {v:6.3g} Hz/uA: {'excluded' if v > r.detection_limit_hz_per_uA else 'not excluded'}")
        if r.detection_limit_hz_per_uA < 1:
            p("  With the test mode confirmed: the laser current does not set the 1/f rise; its coupling is far below "
              "the 5-26 Hz/uA that would matter.")
        else:
            p("  Record longer or use larger amplitudes (MOD_AMPLITUDES) to push the limit below 1 Hz/uA.")
        return
    sgn = "" if r.sign_resolved else "|K| "
    p(f"  {sgn}K = {r.K_hz_per_uA:+.3f} ± {r.K_err_hz_per_uA:.3f} Hz/uA   "
      f"({r.K_hz_per_uA / GAMMA_HZ_PER_PT * 1e-3:+.3f} nT/uA)   from {r.n_periods} periods"
      f"{f' ({r.n_periods_rejected} off-schedule periods dropped)' if r.n_periods_rejected else ''}, σ per period {r.sigma_c_hz:.3f} Hz")
    if r.sign_resolved:
        p(f"  sign: frequency {'rises' if r.K_hz_per_uA > 0 else 'falls'} with current (Δχ² = {r.sign_delta_chi2:.0f})")
    else:
        p(f"  sign not resolved (Δχ² = {r.sign_delta_chi2:.1f}); magnitude only")
    p("  per amplitude:")
    for d in r.per_amp:
        k = "" if d["K_hz_per_uA"] is None else f"   K {d['K_hz_per_uA']:+.3f} Hz/uA"
        p(f"    ±{d['amp_codes']:>3d} codes (±{d['amp_uA']:.3f} uA): half-step {d['half_step_hz']:+.4f} ± {d['err_hz']:.4f} Hz, n={d['n']}{k}")
    if r.linearity_k3_rel_at_max == r.linearity_k3_rel_at_max:
        p(f"  cubic term at the largest step: {r.linearity_k3_rel_at_max * 100:+.1f} % of the linear response")
    p(f"  equivalent peak light shift A_LS ≈ {r.light_shift_equiv_hz:.2f} Hz (Γ_opt 300 MHz, 134 MHz/uA, laser at line centre)")
    s = r.implied
    if "sense_1Hz" in s:
        for f0 in ("1Hz", "10Hz"):
            a, b = s[f"sense_{f0}"], s[f"anode_{f0}"]
            p(f"  at {f0}: laser-driven {a['laser_hz']:.3g} Hz/rtHz (V∝I) or {b['laser_hz']:.3g} (V across VCSEL); "
              f"measured 5 Oct {s[f'oct5_{f0}']:.3g}, this run {s[f'this_run_{f0}']:.3g} Hz/rtHz -> "
              f"share of 5 Oct power {a['share_of_oct5_power'] * 100:.0f} % / {b['share_of_oct5_power'] * 100:.0f} %")
    for n, v in SCENARIOS:
        z = (abs(r.K_hz_per_uA) - v) / r.K_err_hz_per_uA if r.K_err_hz_per_uA > 0 else float("nan")
        p(f"    vs {n:<22s} {v:6.3g} Hz/uA: {z:+7.1f} σ")
    p("  " + verdict(abs(r.K_hz_per_uA), r.K_err_hz_per_uA))


def plot_report(results, extras, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e8eb", "grid.linewidth": 0.6, "legend.frameon": False})
    col = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
    for i, (r, e) in enumerate(zip(results, extras)):
        c = col[i % len(col)]
        best, sched, period = e["best"], e["sched"], e["period"]
        # (a) excerpt from the largest-amplitude block
        if i == 0:
            amax = max(sched.amps)
            sel = np.where(e["a"] == amax)[0]
            if len(sel):
                k = best["ks"][sel[len(sel) // 2]]
                ta = best["t0"] + (k - 2) * period
                tz = ta + 6 * period
                mt = (e["t"] >= ta) & (e["t"] < tz)
                mb = (e["tb"] >= ta) & (e["tb"] < tz)
                fm = e["f"].mean()
                ax[0, 0].plot(e["t"][mt] - ta, e["f"][mt] - fm, ".", ms=1.5, color="#9aa6b2", label="readings")
                ax[0, 0].plot(e["tb"][mb] - ta, e["xb"][mb] + (e["f"].mean() - fm), "-", lw=1, color=c, label=f"{1e3 * float(np.median(np.diff(e['tb']))):.0f} ms bins")
                tt = np.linspace(ta, tz, 2000)
                kk = np.floor((tt - best["t0"]) / period).astype(int)
                mod = best["Kc"] * sched.amp_at_cycle(kk + best["m"]) * square(tt, best["t0"], period)
                ax[0, 0].plot(tt - ta, mod, "-", lw=2, color="#13202c", label=f"fit, ±{amax} codes")
                ax[0, 0].set_xlabel("Time (s)"); ax[0, 0].set_ylabel("f − mean (Hz)")
                ax[0, 0].set_title("Square-wave response, six periods", loc="left")
                ax[0, 0].legend(loc="upper right")
        # (b) per-period steps vs time
        if r.detected:
            ax[0, 1].plot(best["mids"] / 60, best["cs"], ".", ms=3, color=c, alpha=0.6, label=r.label)
            ax[0, 1].plot(best["mids"] / 60, best["Kc"] * e["a"], "-", lw=1.2, color="#13202c")
        # (c) linearity
        amps = np.array([d["amp_uA"] for d in r.per_amp])
        hs = np.array([d["half_step_hz"] for d in r.per_amp])
        he = np.array([d["err_hz"] for d in r.per_amp])
        if r.detected:
            ax[1, 0].errorbar(amps, hs, yerr=2 * np.nan_to_num(he), fmt="o", color=c, ms=5, capsize=3,
                              label=f"{r.label}: K = {r.K_hz_per_uA:.3g} ± {r.K_err_hz_per_uA:.2g} Hz/µA")
            xa = np.linspace(0, max(amps.max(), 1e-3) * 1.1, 10)
            ax[1, 0].plot(xa, r.K_hz_per_uA * xa, "-", color=c, lw=1)
        else:
            xa = np.linspace(0, max(amps.max(), 1e-3) * 1.1, 10)
            ax[1, 0].fill_between(xa, -r.detection_limit_hz_per_uA * xa, r.detection_limit_hz_per_uA * xa,
                                  color=c, alpha=0.15, label=f"{r.label}: not found, |K| < {r.detection_limit_hz_per_uA:.2g} Hz/µA")
        # (d) noise
        ax[1, 1].loglog(e["fr"], e["asd"], "-", lw=0.8, color=c, alpha=0.7, label=f"{r.label}: residual noise")
        imp = e["implied"]
        if "fq" in imp:
            kk_ = "|K|" if r.detected else "limit"
            ax[1, 1].loglog(imp["fq"], imp["sense"], "-", lw=2, color=c, label=f"{r.label}: {kk_}·δI (V∝I)")
            ax[1, 1].loglog(imp["fq"], imp["anode"], "--", lw=1.2, color=c, label=f"{r.label}: {kk_}·δI (V across VCSEL)")
    ax[0, 1].set_xlabel("Time (min)"); ax[0, 1].set_ylabel("Half-step per period (Hz)")
    ax[0, 1].set_title("Every period, with the fitted schedule", loc="left")
    amax_uA = max(max(d["amp_uA"] for d in r.per_amp) for r in results) * 1.1
    xa = np.linspace(0, amax_uA, 10)
    for (n, v), ls in zip(SCENARIOS, (":", "-.", "--")):
        ax[1, 0].plot(xa, v * xa, ls, color="#586877", lw=1, label=f"{n}: {v:g} Hz/µA")
    ax[1, 0].set_xlabel("Current half-step (µA)"); ax[1, 0].set_ylabel("Frequency half-step (Hz)")
    ax[1, 0].set_title("Response against step size (±2σ)", loc="left"); ax[1, 0].legend(fontsize=7.5)
    imp = extras[0]["implied"]
    if "oct5" in imp:
        ax[1, 1].loglog(imp["oct5"][0], imp["oct5"][1], "o", ms=3, color="#13202c", label="5 Oct log, robust level")
    ax[1, 1].set_xlabel("Frequency (Hz)"); ax[1, 1].set_ylabel("Frequency noise (Hz/√Hz)")
    ax[1, 1].set_title("How much of the noise the measured K explains", loc="left"); ax[1, 1].legend(fontsize=7)
    fig.suptitle("Laser-current modulation test", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- simulate / plan
def colored_noise(n, fs, rng, scale=1.0):
    w = rng.standard_normal(n)
    X = np.fft.rfft(w)
    fr = np.fft.rfftfreq(n, 1 / fs)
    fr[0] = fr[1]
    S = (NOISE_B1_HZ * fr ** -NOISE_BETA) ** 2 + NOISE_WHITE_HZ ** 2
    X *= np.sqrt(S * fs / 2) * scale
    X[0] = 0
    return np.fft.irfft(X, n)


def schedule_offset(t_fw, sched: Schedule):
    """Current offset (codes) at firmware time t_fw (s since the TCA0 clock started)."""
    u = t_fw - sched.lead
    halves = np.floor(u / (sched.period / 2)).astype(np.int64)
    cycle = halves // 2
    a = sched.amp_at_cycle(cycle)
    s = np.where(halves % 2 == 0, 1.0, -1.0)
    return np.where(u >= 0, a * s, 0.0)


def keysight(v):
    m, e = f"{v:+.14E}".split("E")
    return f"{m}E{int(e):+04d}"


def cmd_simulate(args, sched):
    rng = np.random.default_rng(args.seed)
    fs = args.fs if args.fs not in (None, "auto") else 50 / 0.26086447
    fs = float(fs)
    n = int(args.duration * fs)
    t = np.arange(n) / fs
    if args.format == "stream":
        t = t + rng.normal(0, 0.1 / fs, n)
        t.sort()
    f = args.f0 + colored_noise(n, fs, rng, args.noise_scale)
    f += MAINS_AMP_HZ * np.sin(2 * np.pi * 50.0 * t + 0.3)
    t_fw = (t + args.start) * (1 + args.osc_error)       # firmware clock runs fast by osc_error
    f += args.K * CODE_UA * schedule_offset(t_fw, sched)
    out = Path(args.output)
    with out.open("w") as fh:
        if args.format == "stream":
            fh.write("Time_s,Frequency_Hz\n")
            for ti, fi in zip(t, f):
                fh.write(f"{ti:.6f},{fi:.6f}\n")
        else:
            for fi in f:
                fh.write(keysight(fi) + "\n")
    print(f"wrote {out}: {n} readings, {args.duration:.0f} s, K = {args.K} Hz/uA, firmware clock {args.osc_error * 100:+.2f} %, "
          f"recording starts {args.start:.1f} s after the firmware clock")


def cmd_plan(args, sched):
    rng = np.random.default_rng(1)
    fs = 50 / 0.26086447
    dur = 600.0
    n = int(dur * fs)
    t = np.arange(n) / fs
    x = colored_noise(n, fs, rng)
    tb, xb = bin_series(t, x, args.bin)
    ks, mids, cs = per_period(tb, xb, 0.0, sched.period)
    sig_c = float(np.std(cs, ddof=1))
    L = sched.block_cycles * len(sched.amps) * sched.period
    a2_per_s = sum(a * a for a in sched.amps) * sched.block_cycles / L       # sum a^2 per second of record
    print(f"Schedule: period {sched.period * 1e3:.0f} ms, {sched.block_cycles} periods per block, "
          f"amplitudes {sched.amps} codes (1 code = {CODE_UA * 1e3:.2f} nA), one pass {L:.0f} s, lead {sched.lead:.0f} s")
    print(f"Noise per period from the 5 Oct spectrum (f^-{NOISE_BETA} with 44 pT/rtHz at 1 Hz): σ = {sig_c:.3f} Hz\n")
    print(f"{'scenario':<24s}{'K Hz/uA':>9s}" + "".join(f"{'±' + str(a) + ' codes':>14s}" for a in sched.amps if a))
    for name, K in SCENARIOS:
        row = f"{name:<24s}{K:>9.3g}"
        for a in sched.amps:
            if a:
                c = K * a * CODE_UA
                snr_block = c / (sig_c / math.sqrt(sched.block_cycles))
                row += f"{c:>8.3f} Hz/{snr_block:>4.0f}σ"
        print(row)
    print("\n(each cell: frequency half-step and its significance in one block)\n")
    print(f"{'record length':<16s}{'σ(K) Hz/uA':>12s}" + "".join(f"{n:>24s}" for n, _ in SCENARIOS))
    for minutes in (5, 10, 20, 40):
        sK = sig_c / math.sqrt(a2_per_s * minutes * 60) / CODE_UA
        print(f"{minutes:>4d} min       {sK:>12.4f}" + "".join(f"{K / sK:>21.0f} σ " for _, K in SCENARIOS))
    print("\nStart the frequency log at least MOD_LEAD_S after the ATtiny resets, or pass --skip.")


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sched_args(p):
        p.add_argument("--period", type=float, default=0.8, help="MOD_PERIOD_MS / 1000 (s), default 0.8")
        p.add_argument("--block-cycles", type=int, default=75, help="MOD_BLOCK_CYCLES, default 75")
        p.add_argument("--amps", default="0,4,8,16", help="MOD_AMPLITUDES in codes, default 0,4,8,16")
        p.add_argument("--lead", type=float, default=20.0, help="MOD_LEAD_S (s), default 20")
        p.add_argument("--bin", type=float, default=0.02, help="averaging bin before the fit (s), default 0.02")

    p = sub.add_parser("plan", help="expected signal and uncertainty")
    sched_args(p)

    p = sub.add_parser("simulate", help="write a synthetic frequency log")
    sched_args(p)
    p.add_argument("output")
    p.add_argument("--K", type=float, default=5.3, help="true coupling, Hz/uA (sign included)")
    p.add_argument("--duration", type=float, default=600.0)
    p.add_argument("--fs", default="191.67")
    p.add_argument("--f0", type=float, default=14574.8)
    p.add_argument("--format", choices=["counter", "stream"], default="counter")
    p.add_argument("--start", type=float, default=37.0, help="recording start after the firmware clock (s)")
    p.add_argument("--osc-error", type=float, default=0.013, help="ATtiny clock error (fraction)")
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=7)

    p = sub.add_parser("analyze", help="fit df/dI in frequency logs")
    sched_args(p)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--label", action="append", help="label per file, in order")
    p.add_argument("--format", choices=["auto", "counter", "stream"], default="auto")
    p.add_argument("--fs", default="auto", help="reading rate of a counter log (/s), or 'auto' from the mains line")
    p.add_argument("--mains", type=float, default=50.0, help="mains frequency (Hz); its harmonics are fitted out")
    p.add_argument("--no-mains", action="store_true", help="do not fit out mains harmonics")
    p.add_argument("--skip", type=float, default=0.0, help="drop this many seconds at the start")
    p.add_argument("--tol", type=float, default=0.04, help="period search range (fraction), default 0.04")
    p.add_argument("--out", type=Path, default=None, help="report path without extension (default: next to the first file)")

    args = ap.parse_args(argv)
    sched = Schedule(period=args.period, block_cycles=args.block_cycles,
                     amps=[int(a) for a in str(args.amps).split(",")], lead=args.lead)
    if args.cmd == "plan":
        return cmd_plan(args, sched)
    if args.cmd == "simulate":
        return cmd_simulate(args, sched)

    labels = args.label or []
    results, extras = [], []
    for i, fpath in enumerate(args.files):
        lab = labels[i] if i < len(labels) else fpath.stem
        r, e = analyze_one(fpath, lab, sched, args)
        print_report(r)
        results.append(r); extras.append(e)
    out = args.out or args.files[0].with_name(args.files[0].stem + "_currentmod")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps([asdict(r) for r in results], indent=2, default=float))
    plot_report(results, extras, out)
    print(f"\nReport: {out.with_suffix('.png')} and {out.with_suffix('.json')}")
    if len(results) > 1:
        print("\nSummary")
        for r in results:
            if r.detected:
                print(f"  {r.label:<24s} K = {r.K_hz_per_uA:+.3f} ± {r.K_err_hz_per_uA:.3f} Hz/uA")
            else:
                print(f"  {r.label:<24s} not found, |K| < {r.detection_limit_hz_per_uA:.2g} Hz/uA")


if __name__ == "__main__":
    sys.exit(main())
