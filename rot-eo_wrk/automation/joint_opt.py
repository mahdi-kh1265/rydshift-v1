# -*- coding: utf-8 -*-
"""
joint_opt.py -- simultaneous Gamma_S / Gamma_L / Pavs optimization; every function evaluation is an ADS HB
simulation (hpeesofsim via CircuitSimulator.run_netlist) of the MRF300 netlist template.

  $env:HPEESOF_DIR='C:\\Program Files\\Keysight\\ADS2026_Update1'
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\joint_opt.py --axis X --freq 50 --nstarts 5

Native-optimizer note: the ADS `Optim` controller (OptimType="random") does run through run_netlist, but the
gradient/quasi-Newton/minimax engines need an external optimizer.map that is not installed. Multi-start with a
local Nelder-Mead, with ADS HB as the only evaluator, is used instead (full control over starts/constraints).

Variables  x = [Re Gs, Im Gs, Re Gl, Im Gl]  (|G| projected to <= RHO_MAX);  Pavs is solved per evaluation as the
drive level at which Pdel == P_target (interpolated over a 7-point HB Pavs sweep, re-centred if not bracketed),
so the Pdel constraint is met by construction and Pavs is a reported result of each evaluation.
Objective: minimise -PAE + 20*max(0, GC-GC_MAX)^2  (GC = peak swept gain - gain at target, as in the staged flow).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mrf300_opt as m  # noqa: E402

VG = 2.3594
RHO_MAX = 0.97
GC_MAX = 1.5
REFINED = m.WS / "data" / "MRF300_operating_impedance_table_refined.csv"
OUT = m.HERE / "runs" / "joint"
BAD = 1e3


def proj(g: complex) -> complex:
    a = abs(g)
    return g if a <= RHO_MAX else g * RHO_MAX / a


class Case:
    def __init__(self, axis, f_mhz, log_path):
        self.axis, self.f_mhz, self.f = axis, f_mhz, f_mhz * 1e6
        df = pd.read_csv(REFINED)
        self.df = df
        self.row = df[(df.axis == axis) & (df.frequency_MHz == f_mhz)].iloc[0]
        self.tgt = float(self.row["P_device_target_dBm"])
        self.pav0 = float(self.row["Pavs_required_dBm"])
        self.rundir = OUT / f"{axis}_{f_mhz:g}MHz"
        self.rundir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self.n = 0
        self.cache = {}
        self.hist = []          # every ADS evaluation
        self.pav_guess = self.pav0

    def z(self, which, row=None):
        r = self.row if row is None else row
        return complex(r[which + "_real"], r[which + "_imag"])

    def evaluate(self, gs: complex, gl: complex) -> dict:
        """One ADS HB evaluation at Pdel == target. Returns dict(feasible, Pavs, PAE, Gain, GC, Idc, Pdel)."""
        gs, gl = proj(gs), proj(gl)
        key = (round(gs.real, 5), round(gs.imag, 5), round(gl.real, 5), round(gl.imag, 5))
        if key in self.cache:
            return self.cache[key]
        zs = m.gamma_to_z(gs)
        load = dict(re_min=gl.real, re_max=gl.real, re_n=1, im_min=gl.imag, im_max=gl.imag, im_n=1)
        c = self.pav_guess
        res = None
        for attempt in range(3):
            s, e = c - 3.0, c + 3.0
            nl = m.make_netlist(self.f, VG, (s - 12, s - 12, 1.0), s, e, 1.0, load, zs)
            self.n += 1
            tag = f"e{self.n:05d}"
            try:
                ds = m.run_sim(tag, nl, self.rundir / "tmp")
                d = m.read_ds(ds)
            except Exception as ex:  # noqa: BLE001
                res = dict(feasible=False, err=str(ex)[:80])
                break
            finally:
                shutil.rmtree(self.rundir / "tmp", ignore_errors=True)
            cand = m.interp_to_target(d, self.tgt, 1.0) if len(d) else None
            if cand is not None:
                res = dict(cand, feasible=True, Pdel=self.tgt)
                self.pav_guess = cand["Pavs"]
                break
            if len(d) == 0:
                res = dict(feasible=False, err="no converged points")
                break
            hi = d[d.pavs >= s - 1e-9]
            gain = float((hi["Pdel_dBm"] - hi["pavs"]).median()) if len(hi) else 20.0
            c = self.tgt - gain
        if res is None:
            short = 30.0
            try:
                if len(d):
                    short = float(self.tgt - d["Pdel_dBm"].max())
            except Exception:  # noqa: BLE001
                pass
            res = dict(feasible=False, err="target not bracketed", short=short)
        elif not res["feasible"]:
            res.setdefault("short", 30.0)
        res.update(gs=gs, gl=gl)
        self.cache[key] = res
        self.hist.append(res)
        return res

    def cost(self, x):
        gs, gl = complex(x[0], x[1]), complex(x[2], x[3])
        r = self.evaluate(gs, gl)
        if not r["feasible"]:
            return 200.0 + 5.0 * max(0.0, r.get("short", 30.0))  # graded, so the simplex can climb out
        pen = 400.0 * max(0.0, r["GC"] - (GC_MAX - 0.05)) ** 2  # steep: keeps GC <= GC_MAX
        # soft pull-back inside the disc so the simplex does not stall on the projection
        pen += 50.0 * (max(0.0, abs(gs) - RHO_MAX) ** 2 + max(0.0, abs(gl) - RHO_MAX) ** 2)
        return -r["PAE"] + pen

    def run_start(self, name, zs0, zl0, pav0, maxfev, log):
        if pav0 is not None:
            self.pav_guess = pav0
        x0 = np.array([m.z_to_gamma(zs0).real, m.z_to_gamma(zs0).imag,
                       m.z_to_gamma(zl0).real, m.z_to_gamma(zl0).imag])
        n0 = len(self.hist)
        t0 = time.time()
        simplex = [x0] + [x0 + np.eye(4)[i] * 0.04 for i in range(4)]  # 0.04 Gamma initial steps
        r = minimize(self.cost, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=np.array(simplex), maxfev=maxfev, xatol=2e-3, fatol=2e-3))
        b = self.evaluate(complex(r.x[0], r.x[1]), complex(r.x[2], r.x[3]))
        out = dict(start=name, nfev=int(r.nfev), nsim=len(self.hist) - n0, converged=bool(r.success and b["feasible"]),
                   runtime_s=time.time() - t0)
        if b["feasible"]:
            zs, zl = m.gamma_to_z(b["gs"]), m.gamma_to_z(b["gl"])
            out.update(ZS=[zs.real, zs.imag], ZL=[zl.real, zl.imag], Pavs=b["Pavs"], Pdel=self.tgt,
                       PAE=b["PAE"], Gain=b["Gain"], GC=b["GC"], Idc=b["Idc"])
        log(f"{name}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()
                                      if k != 'ZS' and k != 'ZL'}) +
            (f" ZL={zl.real:.2f}{zl.imag:+.2f}j ZS={zs.real:.2f}{zs.imag:+.2f}j" if b["feasible"] else ""))
        return out


def make_starts(case: Case, rng):
    r, df = case.row, case.df
    zs0, zl0, pav = case.z("ZS"), case.z("ZL"), case.pav0
    starts = [("refined", zs0, zl0, pav)]
    gs0, gl0 = m.z_to_gamma(zs0), m.z_to_gamma(zl0)
    for i in range(2):
        pg = lambda g: g + 0.05 * (rng.standard_normal() + 1j * rng.standard_normal())  # noqa: E731
        starts.append((f"perturb{i + 1}", m.gamma_to_z(proj(pg(gs0))), m.gamma_to_z(proj(pg(gl0))), pav))
    freqs = sorted(df[df.axis == case.axis].frequency_MHz.unique())
    k = freqs.index(case.f_mhz)
    for nb in ([freqs[k - 1]] if k > 0 else []) + ([freqs[k + 1]] if k + 1 < len(freqs) else []):
        nr = df[(df.axis == case.axis) & (df.frequency_MHz == nb)].iloc[0]
        starts.append((f"neighbour{nb:g}MHz", case.z("ZS", nr), case.z("ZL", nr), None))
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="X")
    ap.add_argument("--freq", type=float, default=50)
    ap.add_argument("--maxfev", type=int, default=120)
    ap.add_argument("--extra", default="", help="extra starts 'name:ZLr,ZLi:ZSr,ZSi;...'")
    ap.add_argument("--only", default="", help="comma list of start names to run")
    a = ap.parse_args()
    case_dir = OUT / f"{a.axis}_{a.freq:g}MHz"
    case_dir.mkdir(parents=True, exist_ok=True)
    lp = case_dir / "log.txt"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {a.axis}@{a.freq:g} {msg}"
        print(line, flush=True)
        with open(lp, "a") as fh:
            fh.write(line + "\n")

    case = Case(a.axis, a.freq, lp)
    log(f"target Pdel={case.tgt:.2f} dBm  refined Pavs={case.pav0:.2f}")
    starts = make_starts(case, np.random.default_rng(int(a.freq) + (0 if a.axis == "X" else 1000)))
    for item in filter(None, a.extra.split(";")):
        nme, zl, zs = item.split(":")
        zl = complex(*map(float, zl.split(","))); zs = complex(*map(float, zs.split(",")))
        starts.append((nme, zs, zl, None))
    if a.only:
        starts = [s for s in starts if s[0] in a.only.split(",")]
    results = []
    rf = case_dir / "starts.json"
    for nme, zs0, zl0, p0 in starts:
        log(f"start {nme}: ZL0={zl0:.2f} ZS0={zs0:.2f}")
        results.append(case.run_start(nme, zs0, zl0, p0, a.maxfev, log))
        rf.write_text(json.dumps(results, indent=1))
        pd.DataFrame([{**{k: (str(v) if k in ('gs', 'gl') else v) for k, v in h.items()}} for h in case.hist]
                     ).to_csv(case_dir / "all_evals.csv", index=False)
    log(f"done: {len(case.hist)} ADS HB evaluations")


if __name__ == "__main__":
    main()
