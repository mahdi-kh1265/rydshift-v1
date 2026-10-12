# -*- coding: utf-8 -*-
"""
run_optimizer.py -- X/Y-axis operating-point optimizer for the MRF300 push-pull PA.

  $env:HPEESOF_DIR='C:\\Program Files\\Keysight\\ADS2026_Update1'
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\run_optimizer.py --freqs 50 --axes X --workers 1   # trial
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\run_optimizer.py --workers 4                        # full

Per (axis, f):
  0. Pdev_target = P_EO(f) / (n_dev * eta_net(f))                       [first-order PLACEHOLDER P_EO model]
  1. coarse global load pull (ZS = ZS_seed)     -> rough ZL, Pavs
  2. fine load pull, recentred if optimum on edge -> ZL_initial, Pavs_required (initial), PAE, Gain, GC, Idc
  3. source pull (polar Gamma_S grid, then refine) at ZL_initial and the same Pavs neighbourhood -> ZS_opt
  4. load pull re-run with ZS_opt (two passes, shrinking grid) -> ZL_opt and final operating point
Selection rule everywhere: highest PAE subject to GainCompression <= max_gcomp (GC = peak gain at that
load/source over the swept Pavs minus gain at the point). Source pull tie-break: among points within 0.15 % PAE
of the best, take the highest gain (PAE is nearly flat vs ZS).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mrf300_opt as m  # noqa: E402

ZS_SEED = complex(6.182, 11.694)   # known-good 50 MHz source impedance (used only for the first load-pull stages)
FREQS_MHZ = [6, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
RUNS = m.HERE / "runs" / "opt"


class Log:
    def __init__(self, path: Path, prefix: str):
        self.path, self.prefix = path, prefix
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')}] {self.prefix} {msg}"
        print(line, flush=True)
        with open(self.path, "a") as fh:
            fh.write(line + "\n")


def bracket(p0, half=4.0, step=1.0):
    """Pavs bracket (start, stop, step, ref) centred on p0; ref = single low-drive point for the peak-gain reference."""
    start = float(np.floor(p0 - half)); stop = float(np.ceil(p0 + half))
    return start, stop, step, start - 12.0


def load_stage(tag, f, vg, zs, gc, r, n, p0, half, tgt_dbm, max_gcomp, rundir, log, max_recenter=2):
    """Fine load pull with automatic recentring when the optimum sits on the grid edge."""
    best = None
    for it in range(max_recenter + 1):
        g = m.grid_around(gc, r, n)
        s, e, st, ref = bracket(p0, half)
        nl = m.make_netlist(f, vg, ref, s, e, st, g, zs)
        ds = m.run_sim(f"{tag}_it{it}", nl, rundir)
        df = m.read_ds(ds)
        c = m.candidates(df, tgt_dbm, ["li", "lr"], st)
        b = m.pick_best(c, max_gcomp)
        if b is None:
            log(f"{tag}_it{it}: no point reaches {tgt_dbm:.2f} dBm with GC<={max_gcomp} (n_cand={len(c)}); widening Pavs")
            half += 3.0
            continue
        gam = complex(b["lr"], b["li"])
        step = 2 * r / (n - 1)
        edge = abs(gam.real - gc.real) > r - 0.25 * step or abs(gam.imag - gc.imag) > r - 0.25 * step
        best = (b, gam, c)
        log(f"{tag}_it{it}: ZL={m.gamma_to_z(gam):.3f} Pavs={b['Pavs']:.2f} PAE={b['PAE']:.1f} "
            f"G={b['Gain']:.2f} GC={b['GC']:.2f} Idc={b['Idc']:.2f} edge={edge}")
        p0, gc = b["Pavs"], gam
        if not edge:
            break
    return best, p0


def optimize(axis, f_mhz, vg, max_gcomp, eta_table, n_dev, keep_ds):
    f = f_mhz * 1e6
    tg = m.targets(axis, f, eta_table, n_dev)
    rundir = RUNS / f"{axis}_{f_mhz:g}MHz"
    log = Log(rundir / "log.txt", f"{axis}@{f_mhz:g}MHz")
    out_json = rundir / "result.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    tgt = tg["Pdev_dBm"]
    log(f"P_EO={tg['P_EO_W']:.2f} W  eta={tg['eta_net']:.3f}  Pdev_target={tg['Pdev_W']:.2f} W = {tgt:.2f} dBm")
    t0 = time.time()

    # ---- stage 1: coarse global load pull (shared Pavs sweep over the whole usable Smith disc)
    coarse_grid = dict(re_min=-0.9, re_max=0.9, re_n=9, im_min=-0.9, im_max=0.9, im_n=9)
    nl = m.make_netlist(f, vg, -6, 0, 33, 3, coarse_grid, ZS_SEED)
    df = m.read_ds(m.run_sim("s1_coarse", nl, rundir))
    c = m.candidates(df, tgt, ["li", "lr"], 3.0)
    b = m.pick_best(c, max_gcomp + 1.0)  # coarse (3 dB Pavs steps) -> relaxed GC filter
    if b is None:
        log("coarse stage found no feasible load"); raise RuntimeError("infeasible at coarse stage")
    gc, p0 = complex(b["lr"], b["li"]), b["Pavs"]
    log(f"s1 coarse: ZL~{m.gamma_to_z(gc):.2f} Pavs~{p0:.1f} PAE~{b['PAE']:.1f} GC~{b['GC']:.2f}")

    # ---- stage 2: fine load pull -> ZL_initial
    (b2, gam2, _), p2 = load_stage("s2_fine", f, vg, ZS_SEED, gc, 0.12, 8, p0, 4.0, tgt, max_gcomp, rundir, log)
    zl_init = m.gamma_to_z(gam2)
    init = dict(Pavs=float(b2["Pavs"]), PAE=float(b2["PAE"]), Gain=float(b2["Gain"]), GC=float(b2["GC"]),
                Idc=float(b2["Idc"]), ZL=[zl_init.real, zl_init.imag])

    # ---- stage 3: source pull at ZL_initial, same operating-power neighbourhood
    load1 = dict(re_min=gam2.real, re_max=gam2.real, re_n=1, im_min=gam2.imag, im_max=gam2.imag, im_n=1)
    gs = dict(rho_min=0.3, rho_max=0.95, rho_n=7, th_min=0.0, th_max=2 * np.pi * 11 / 12, th_n=12)
    s, e, st, ref = p2 - 6, p2 + 12, 2.0, p2 - 18
    nl = m.make_netlist(f, vg, ref, s, e, st, load1, None, src_grid=gs)
    df = m.read_ds(m.run_sim("s3_src_coarse", nl, rundir))
    c = m.candidates(df, tgt, ["zsth", "zsrho"], st)
    bs = m.pick_best(c, max_gcomp + 1.0, tie_pae=0.15)
    if bs is None:
        raise RuntimeError("source-pull coarse found no feasible ZS")
    rho_c, th_c, ps = float(bs["zsrho"]), float(bs["zsth"]), float(bs["Pavs"])
    log(f"s3 coarse ZS={m.gamma_to_z(rho_c*np.exp(1j*th_c)):.2f} Pavs={ps:.1f} PAE={bs['PAE']:.1f} G={bs['Gain']:.1f}")
    for it in range(4):  # fine source pull (+ recentring while the optimum sits on the grid edge)
        gs = dict(rho_min=max(rho_c - 0.10, 0.05), rho_max=min(rho_c + 0.10, 0.97), rho_n=5,
                  th_min=th_c - 0.35, th_max=th_c + 0.35, th_n=5)
        s, e, st, ref = bracket(ps, 3.5)
        nl = m.make_netlist(f, vg, ref, s, e, st, load1, None, src_grid=gs)
        df = m.read_ds(m.run_sim(f"s3_src_fine{it}", nl, rundir))
        c = m.candidates(df, tgt, ["zsth", "zsrho"], st)
        bs2 = m.pick_best(c, max_gcomp, tie_pae=0.15)
        if bs2 is None:
            bs2 = m.pick_best(c, max_gcomp + 1.0, tie_pae=0.15)
        if bs2 is None:
            break
        edge = (abs(bs2["zsrho"] - rho_c) > 0.075 or abs(bs2["zsth"] - th_c) > 0.26)
        rho_c, th_c, ps = float(bs2["zsrho"]), float(bs2["zsth"]), float(bs2["Pavs"])
        log(f"s3 fine{it}: ZS={m.gamma_to_z(rho_c*np.exp(1j*th_c)):.3f} Pavs={ps:.2f} PAE={bs2['PAE']:.1f} "
            f"G={bs2['Gain']:.2f} GC={bs2['GC']:.2f} edge={edge}")
        if not edge:
            break
    zs_opt = m.gamma_to_z(rho_c * np.exp(1j * th_c))

    # ---- stage 4: load pull re-run with ZS_opt (two shrinking passes)
    (b4, gam4, _), p4 = load_stage("s4_loadA", f, vg, zs_opt, gam2, 0.08, 8, ps, 3.5, tgt, max_gcomp, rundir, log)
    (b5, gam5, _), p5 = load_stage("s4_loadB", f, vg, zs_opt, gam4, 0.03, 6, p4, 2.5, tgt, max_gcomp, rundir, log, 1)
    zl_opt = m.gamma_to_z(gam5)

    res = dict(
        axis=axis, frequency_MHz=f_mhz, VEO_pk_diff=m.AXES[axis]["VEO_pk_diff"], C_electrode_pF=m.AXES[axis]["C_pF"],
        Pout_target_W=tg["Pout_target_W"], Pout_target_dBm=tg["Pout_target_dBm"],
        Pavs_required_dBm=float(b5["Pavs"]),
        ZS_real=zs_opt.real, ZS_imag=zs_opt.imag, ZL_real=zl_opt.real, ZL_imag=zl_opt.imag,
        ZDD_real=2 * zl_opt.real, ZDD_imag=2 * zl_opt.imag,
        PAE_pct=float(b5["PAE"]), Gain_dB=float(b5["Gain"]), GainCompression_dB=float(b5["GC"]), Idc_A=float(b5["Idc"]),
        # extras
        P_EO_W=tg["P_EO_W"], eta_net=tg["eta_net"], Pdev_target_W=tg["Pdev_W"], Pdev_target_dBm=tg["Pdev_dBm"],
        Vgs=vg, ZL_initial_real=init["ZL"][0], ZL_initial_imag=init["ZL"][1], Pavs_initial_dBm=init["Pavs"],
        PAE_initial_pct=init["PAE"], Gain_initial_dB=init["Gain"], GC_initial_dB=init["GC"], Idc_initial_A=init["Idc"],
        power_model="placeholder: P_EO=P100*f/100MHz (const Q_L~10)", runtime_s=time.time() - t0,
    )
    out_json.write_text(json.dumps(res, indent=1))
    log(f"DONE ZS={zs_opt:.3f} ZL={zl_opt:.3f} ZDD={2*zl_opt:.3f} Pavs={res['Pavs_required_dBm']:.2f} "
        f"PAE={res['PAE_pct']:.1f} G={res['Gain_dB']:.2f} GC={res['GainCompression_dB']:.2f} "
        f"Idc={res['Idc_A']:.2f}  ({res['runtime_s']/60:.1f} min)")
    if not keep_ds:
        for p in rundir.glob("*.ds"):
            p.unlink()
    return res


def job(args):
    f_mhz, axes, vg, gcmax, eta_table, n_dev, keep = args
    out = []
    for ax in axes:
        try:
            out.append(optimize(ax, f_mhz, vg, gcmax, eta_table, n_dev, keep))
        except Exception:
            print(f"[ERROR] {ax}@{f_mhz} MHz\n{traceback.format_exc()}", flush=True)
    return out


COLS = ["axis", "frequency_MHz", "VEO_pk_diff", "C_electrode_pF", "Pout_target_W", "Pout_target_dBm",
        "Pavs_required_dBm", "ZS_real", "ZS_imag", "ZL_real", "ZL_imag", "ZDD_real", "ZDD_imag",
        "PAE_pct", "Gain_dB", "GainCompression_dB", "Idc_A"]


def write_table(rows, path: Path):
    df = pd.DataFrame(rows)
    df["_o"] = df["axis"].map({"X": 0, "Y": 1})
    df = df.sort_values(["_o", "frequency_MHz"]).drop(columns="_o")
    extras = [c for c in df.columns if c not in COLS]
    df[COLS + extras].to_csv(path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freqs", type=float, nargs="*", default=FREQS_MHZ)
    ap.add_argument("--axes", nargs="*", default=["X", "Y"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-gcomp", type=float, default=1.5)
    ap.add_argument("--n-dev", type=int, default=2, help="transistors in the push-pull pair")
    ap.add_argument("--eta-file", help="CSV with columns frequency_MHz,eta_net (default eta_net=1)")
    ap.add_argument("--keep-ds", action="store_true")
    ap.add_argument("--out", default=str(m.WS / "data" / "MRF300_operating_impedance_table.csv"))
    a = ap.parse_args()
    vg = json.loads((m.HERE / "bias.json").read_text())["VGS_for_IDQ_100mA"]
    eta = None
    if a.eta_file:
        e = pd.read_csv(a.eta_file); eta = dict(zip(e.frequency_MHz, e.eta_net))
    print(f"VGS={vg} V (IDQ=100 mA @ 50 V)  max_gcomp={a.max_gcomp} dB  n_dev={a.n_dev}  eta={'file' if eta else 1.0}")
    jobs = [(f, a.axes, vg, a.max_gcomp, eta, a.n_dev, a.keep_ds) for f in a.freqs]
    rows = []
    if a.workers <= 1:
        for j in jobs:
            rows += job(j)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for fut in as_completed([ex.submit(job, j) for j in jobs]):
                rows += fut.result()
                if rows:
                    write_table(rows, Path(a.out))  # incremental
    if rows:
        df = write_table(rows, Path(a.out))
        print(df[COLS].round(3).to_string(index=False))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
