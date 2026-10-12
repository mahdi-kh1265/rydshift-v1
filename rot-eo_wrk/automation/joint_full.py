# -*- coding: utf-8 -*-
"""
joint_full.py -- full joint ZS/ZL optimization with feasibility restoration, near-optimal region scans,
design-point selection and direct-ADS verification. Every number comes from an ADS HB run.

  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\joint_full.py --axes X,Y --freqs 100,90,...,6

Per (axis,f):
  1. multi-start Nelder-Mead (refined, 2 perturbations, high/low-frequency neighbour refined solutions);
     each seed that is infeasible (target unreachable / GC>2) is first walked toward the staged solution
     with real ADS evaluations until feasible.
  2. ADS optimum = best start with GC<=1.5. 3. cross-section scans around it: load grid (ZS=ZS_opt) and
     source grid (ZL=ZL_opt) -> regions PAE>=best-0.5 / -1.0 with GC<=1.5, Pdel==target.
  4. f<=20 MHz: coarse global load grid (ZS=ZS_opt) to look for matching-friendly alternatives (this also
     directly checks e.g. the 15+j15 ohm area).
  5. design points chosen from ADS-simulated points; joint pair re-verified; Pdel verified at the reported Pavs.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_opt as j  # noqa: E402
import mrf300_opt as m  # noqa: E402

GC_MAX, PDEL_TOL = 1.5, 0.1
LOAD_HALF, LOAD_N = 0.12, 7
SRC_HALF, SRC_N = 0.30, 9
GLOBAL_N = 9


def zc(g):
    z = m.gamma_to_z(g)
    return [float(z.real), float(z.imag)]


def seed_restore(case, gs, gl, gs_ref, gl_ref, log):
    """If the seed is infeasible (Pdel target unreachable) or badly compressed, walk it toward the staged solution."""
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        g1, g2 = (1 - t) * gs + t * gs_ref, (1 - t) * gl + t * gl_ref
        r = case.evaluate(g1, g2)
        if r["feasible"] and r["GC"] <= GC_MAX + 0.7:
            if t > 0:
                log(f"   seed restored at t={t:.2f} toward staged solution")
            return g1, g2, t
    return gs_ref, gl_ref, 1.0


def verify_direct(case, gs, gl, pavs):
    """Single-Pavs ADS HB run at the reported Pavs: returns (Pdel_dBm, Pdel error, PAE, GC from a -12 dB ref)."""
    gs, gl = j.proj(gs), j.proj(gl)
    load = dict(re_min=gl.real, re_max=gl.real, re_n=1, im_min=gl.imag, im_max=gl.imag, im_n=1)
    nl = m.make_netlist(case.f, j.VG, (pavs - 12, pavs - 12, 1.0), pavs, pavs, 1.0, load, m.gamma_to_z(gs))
    case.n += 1
    try:
        d = m.read_ds(m.run_sim(f"v{case.n:05d}", nl, case.rundir / "tmp"))
    finally:
        shutil.rmtree(case.rundir / "tmp", ignore_errors=True)
    hi = d[d.pavs > pavs - 6]
    lo = d[d.pavs < pavs - 6]
    row = hi.iloc[0]
    gc = float((lo.Pdel_dBm.iloc[0] - lo.pavs.iloc[0]) - (row.Pdel_dBm - row.pavs)) if len(lo) else float("nan")
    return float(row.Pdel_dBm), float(row.Pdel_dBm - case.tgt), float(row.PAE), gc


def scan(case, kind, gs0, gl0, half, n, log):
    """Cross-section scan, returns DataFrame (all points, feasible flag)."""
    rows = []
    c0 = gl0 if kind == "load" else gs0
    re = np.linspace(c0.real - half, c0.real + half, n)
    im = np.linspace(c0.imag - half, c0.imag + half, n)
    for a in im:
        for b in re:
            g = complex(b, a)
            if abs(g) > j.RHO_MAX:
                continue
            r = case.evaluate(gs0 if kind == "load" else g, g if kind == "load" else gl0)
            z = m.gamma_to_z(g)
            rows.append(dict(kind=kind, gre=g.real, gim=g.imag, Zre=z.real, Zim=z.imag, feasible=r["feasible"],
                             Pavs=r.get("Pavs", np.nan), PAE=r.get("PAE", np.nan), Gain=r.get("Gain", np.nan),
                             GC=r.get("GC", np.nan), Idc=r.get("Idc", np.nan)))
    return pd.DataFrame(rows)


def region(df, best_pae, tol, half, center):
    ok = df[df.feasible & (df.GC <= GC_MAX) & (df.PAE >= best_pae - tol)]
    if ok.empty:
        return dict(n=0)
    gm = ok.gre.to_numpy() + 1j * ok.gim.to_numpy()
    edge = bool(((ok.gre - center.real).abs() > half - 1e-6).any() or ((ok.gim - center.imag).abs() > half - 1e-6).any())
    return dict(n=int(len(ok)), n_total=int(len(df)), Zre=[float(ok.Zre.min()), float(ok.Zre.max())],
                Zim=[float(ok.Zim.min()), float(ok.Zim.max())], gamma_radius=float(np.abs(gm - center).max()),
                touches_scan_edge=edge, PAE_min=float(ok.PAE.min()), Gain=[float(ok.Gain.min()), float(ok.Gain.max())],
                Pavs=[float(ok.Pavs.min()), float(ok.Pavs.max())])


def classify(good_gammas, best_g, reg05, scan_half):
    if not good_gammas:
        return "LOW"
    spread = max(abs(g - best_g) for g in good_gammas)
    frac = len(good_gammas)
    if reg05.get("touches_scan_edge") or spread > 0.2:
        return "LOW"
    if spread <= 0.05 and frac >= 3 and reg05.get("gamma_radius", 1) <= 0.5 * scan_half:
        return "HIGH"
    return "MEDIUM"


def run_case(axis, f_mhz, prev_design, log_dir, maxfev):
    case = j.Case(axis, f_mhz, None)
    out_json = case.rundir / "result_full.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    lp = case.rundir / "log_full.txt"

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {axis}@{f_mhz:g} {msg}"
        print(line, flush=True)
        with open(lp, "a") as fh:
            fh.write(line + "\n")

    t0 = time.time()
    rng = np.random.default_rng(int(f_mhz) + (0 if axis == "X" else 1000))
    zs_ref, zl_ref = case.z("ZS"), case.z("ZL")
    gs_ref, gl_ref = m.z_to_gamma(zs_ref), m.z_to_gamma(zl_ref)
    log(f"target {case.tgt:.2f} dBm; staged ZL={zl_ref:.2f} ZS={zs_ref:.2f} PAE={case.row['PAE_pct']:.2f}")
    starts = j.make_starts(case, rng)
    results = []
    for nme, zs0, zl0, p0 in starts:
        gs, gl, t = seed_restore(case, m.z_to_gamma(zs0), m.z_to_gamma(zl0), gs_ref, gl_ref, log)
        if p0 is not None:
            case.pav_guess = p0
        res = case.run_start(nme, m.gamma_to_z(gs), m.gamma_to_z(gl), None, maxfev, log)
        res["seed_walk_t"] = t
        results.append(res)
    good = [r for r in results if "PAE" in r and r["GC"] <= GC_MAX + 1e-9]
    if not good:
        log("NO feasible optimum found"); out = dict(axis=axis, f_MHz=f_mhz, status="INFEASIBLE", starts=results)
        out_json.write_text(json.dumps(out, indent=1)); return out
    best = max(good, key=lambda r: r["PAE"])
    zs_o, zl_o = complex(*best["ZS"]), complex(*best["ZL"])
    gs_o, gl_o = m.z_to_gamma(zs_o), m.z_to_gamma(zl_o)
    pae_b = best["PAE"]
    log(f"OPT: ZL={zl_o:.2f} ZS={zs_o:.2f} PAE={pae_b:.3f} Gain={best['Gain']:.2f} GC={best['GC']:.2f} ({best['start']})")

    # ---- near-optimal region scans (cross sections through the optimum)
    sl = scan(case, "load", gs_o, gl_o, LOAD_HALF, LOAD_N, log)
    ss = scan(case, "source", gs_o, gl_o, SRC_HALF, SRC_N, log)
    # a scan point may beat the NM optimum: promote it (still a real ADS point)
    for df, kind in ((sl, "load"), (ss, "source")):
        k = df[df.feasible & (df.GC <= GC_MAX)]
        if len(k) and k.PAE.max() > pae_b + 1e-6:
            r = k.loc[k.PAE.idxmax()]
            g = complex(r.gre, r.gim)
            if kind == "load": gl_o = g
            else: gs_o = g
            pae_b = float(r.PAE); best = dict(best, PAE=pae_b, Gain=float(r.Gain), GC=float(r.GC), Pavs=float(r.Pavs))
            log(f"   scan improved optimum ({kind}): PAE={pae_b:.3f}")
    reg = {}
    for nm, df, half, cen in (("ZL", sl, LOAD_HALF, gl_o), ("ZS", ss, SRC_HALF, gs_o)):
        for tol in (0.5, 1.0):
            reg[f"{nm}_{tol}"] = region(df, pae_b, tol, half, cen)

    # ---- global load grid for matching-friendly alternatives (low frequencies)
    glob = None
    if f_mhz <= 20:
        glob = scan(case, "load", gs_o, gl_o, 0.85, GLOBAL_N, log)
        glob["kind"] = "load_global"
        feas = glob[glob.feasible]
        log(f"   global load grid: {len(feas)}/{len(glob)} feasible; "
            f"PAE>=best-1: {(feas.PAE >= pae_b - 1).sum()}  (best grid PAE {feas.PAE.max() if len(feas) else float('nan'):.2f})")

    # ---- design points
    prev_gl = prev_design.get("gl") if prev_design else None
    prev_gs = prev_design.get("gs") if prev_design else None

    def pick_load():
        pools = [sl]
        if glob is not None:
            pools.append(glob)
        c = pd.concat(pools)
        for tol in (0.5, 1.0):
            ok = c[c.feasible & (c.GC <= GC_MAX) & (c.PAE >= pae_b - tol)]
            if len(ok):
                if prev_gl is None:
                    row = ok.iloc[((ok.gre - gl_o.real) ** 2 + (ok.gim - gl_o.imag) ** 2).argmin()]
                else:
                    d = np.abs(ok.gre.to_numpy() + 1j * ok.gim.to_numpy() - prev_gl)
                    row = ok.iloc[d.argmin()]
                return complex(row.gre, row.gim), tol
        return gl_o, 0.0

    def pick_src():
        ok = ss[ss.feasible & (ss.GC <= GC_MAX) & (ss.PAE >= pae_b - 0.5)]
        if ok.empty:
            return gs_o
        g = ok.gre.to_numpy() + 1j * ok.gim.to_numpy()
        ref = prev_gs if prev_gs is not None else gs_o
        score = ok.Gain.to_numpy() - 10.0 * np.abs(g - ref) - 20.0 * np.maximum(0, np.abs(g) - 0.9)
        row = ok.iloc[score.argmax()]
        return complex(row.gre, row.gim)

    gl_d, tol_used = pick_load()
    gs_d = pick_src()
    rd = case.evaluate(gs_d, gl_d)
    if not (rd["feasible"] and rd["GC"] <= GC_MAX and rd["PAE"] >= pae_b - 0.5 - (tol_used - 0.5 if tol_used > 0.5 else 0)):
        log("   joint design pair failed re-verification -> falling back to ZS_opt with chosen ZL")
        gs_d = gs_o
        rd = case.evaluate(gs_d, gl_d)
        if not (rd["feasible"] and rd["GC"] <= GC_MAX):
            gl_d, gs_d, tol_used = gl_o, gs_o, 0.0
            rd = case.evaluate(gs_d, gl_d)
    ro = case.evaluate(gs_o, gl_o)
    pd_o = verify_direct(case, gs_o, gl_o, ro["Pavs"])
    pd_d = verify_direct(case, gs_d, gl_d, rd["Pavs"])
    log(f"DESIGN: ZL={m.gamma_to_z(gl_d):.2f} ZS={m.gamma_to_z(gs_d):.2f} PAE={rd['PAE']:.3f} Gain={rd['Gain']:.2f} "
        f"GC={rd['GC']:.2f} Pavs={rd['Pavs']:.2f}; direct Pdel err opt={pd_o[1]:+.3f} design={pd_d[1]:+.3f} dB")

    # ---- confidence from repeatability
    tolr = [r for r in good if r["PAE"] >= pae_b - 0.5]
    gl_list = [m.z_to_gamma(complex(*r["ZL"])) for r in tolr]
    gs_list = [m.z_to_gamma(complex(*r["ZS"])) for r in tolr]
    zl_conf = classify(gl_list, gl_o, reg["ZL_0.5"], LOAD_HALF)
    zs_conf = classify(gs_list, gs_o, reg["ZS_0.5"], SRC_HALF)
    sp = lambda key: float(max(r[key] for r in good) - min(r[key] for r in good))  # noqa: E731
    out = dict(
        axis=axis, f_MHz=f_mhz, status="OK", Ptarget_dBm=case.tgt, P_device_target_W=float(case.row["P_device_target_W"]),
        n_starts=len(results), n_converged=len(good), runtime_s=time.time() - t0,
        opt=dict(ZL=zc(gl_o), ZS=zc(gs_o), Pavs=ro["Pavs"], PAE=ro["PAE"], Gain=ro["Gain"], GC=ro["GC"], Idc=ro["Idc"],
                 direct_Pdel_err=pd_o[1], direct_PAE=pd_o[2]),
        design=dict(ZL=zc(gl_d), ZS=zc(gs_d), Pavs=rd["Pavs"], PAE=rd["PAE"], Gain=rd["Gain"], GC=rd["GC"], Idc=rd["Idc"],
                    direct_Pdel_err=pd_d[1], direct_PAE=pd_d[2], load_tol_used=tol_used),
        staged=dict(ZL=[zl_ref.real, zl_ref.imag], ZS=[zs_ref.real, zs_ref.imag], PAE=float(case.row["PAE_pct"]),
                    Pavs=case.pav0),
        regions=reg, ZL_conf=zl_conf, ZS_conf=zs_conf,
        spread=dict(ZL_gamma=float(max([abs(g - gl_o) for g in gl_list] or [0])),
                    ZS_gamma=float(max([abs(g - gs_o) for g in gs_list] or [0])), PAE=sp("PAE"), Gain=sp("Gain")),
        starts=results)
    pd.concat([sl, ss] + ([glob] if glob is not None else [])).to_csv(case.rundir / "scans.csv", index=False)
    out_json.write_text(json.dumps(out, indent=1, default=float))
    out["_gl"], out["_gs"] = gl_d, gs_d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", default="X,Y")
    ap.add_argument("--freqs", default="100,90,80,70,60,50,40,30,20,10,6")
    ap.add_argument("--maxfev", type=int, default=70)
    a = ap.parse_args()
    for axis in a.axes.split(","):
        prev = None
        for f in [float(x) for x in a.freqs.split(",")]:
            r = run_case(axis, f, prev, None, a.maxfev)
            if r.get("status") == "OK":
                prev = dict(gl=m.z_to_gamma(complex(*r["design"]["ZL"])), gs=m.z_to_gamma(complex(*r["design"]["ZS"])))


if __name__ == "__main__":
    main()
