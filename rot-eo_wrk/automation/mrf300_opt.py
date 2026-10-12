# -*- coding: utf-8 -*-
"""
mrf300_opt.py -- netlist-driven operating-point optimizer (hpeesofsim via CircuitSimulator.run_netlist).

Chain (per axis, per frequency):
  fixed VEO_pk_diff -> P_EO(f) -> P_device_target(f) = P_EO/(2*eta_net) -> Pavs_required (RESULT)
  -> coarse global load pull -> fine load pull (ZL_initial) -> source pull (ZS_opt)
  -> load pull re-run with ZS_opt (ZL_opt, final operating point)

Nothing here edits a schematic or an existing dataset: every run is a text netlist derived from the frozen
template automation/PSweep_template.net (copy of ADS's netlist for HB1Tone_LoadPull_PSweep).
"""
from __future__ import annotations

import json
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import keysight.ads.dds  # noqa: F401  (must precede keysight.ads.dataset)
import keysight.ads.dataset as dataset
from keysight.edatoolbox import ads

HERE = Path(__file__).resolve().parent
WS = HERE.parent
TEMPLATE = HERE / "PSweep_template.net"
Z0 = 50.0

# ------------------------------------------------------------------ EO / network model (first-order placeholder)
AXES = {
    "X": dict(VEO_pk_diff=571.9, C_pF=16.88, P100_W=173.4),
    "Y": dict(VEO_pk_diff=628.5, C_pF=16.18, P100_W=200.8),
}


def eo_numbers(axis: str, f_hz: float) -> dict:
    a = AXES[axis]
    vrms = a["VEO_pk_diff"] / math.sqrt(2)
    w = 2 * math.pi * f_hz
    c = a["C_pF"] * 1e-12
    return dict(Vrms=vrms, Irms=w * c * vrms, Q_var=w * c * vrms**2,
                P_EO_W=a["P100_W"] * f_hz / 100e6)  # PLACEHOLDER: constant loaded-Q (Q_L~10) => P ~ f


def eta_net(f_hz: float, table: dict | None = None) -> float:
    """Network (matching + TLT) efficiency. Default 1.0 (lossless) for the first pass."""
    if not table:
        return 1.0
    fs = np.array(sorted(table)); es = np.array([table[k] for k in fs])
    return float(np.interp(f_hz / 1e6, fs, es))


def targets(axis: str, f_hz: float, eta_table=None, n_dev: int = 2) -> dict:
    eo = eo_numbers(axis, f_hz)
    eta = eta_net(f_hz, eta_table)
    p_pa = eo["P_EO_W"] / eta                  # total PA-pair output power
    p_dev = p_pa / n_dev                       # per transistor
    return dict(**eo, eta_net=eta, Pout_target_W=p_pa, Pout_target_dBm=10 * math.log10(p_pa * 1e3),
                Pdev_W=p_dev, Pdev_dBm=10 * math.log10(p_dev * 1e3))


# ------------------------------------------------------------------ netlist generation
def _template_lines() -> list[str]:
    return TEMPLATE.read_text().splitlines()


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def make_netlist(f_hz, vg, pavs_ref, pavs_start, pavs_stop, pavs_step, load, zs, src_grid=None):
    """
    load = dict(re_min,re_max,re_n, im_min,im_max,im_n)   (Gamma-plane rectangular grid, Z0=50)
    zs   = complex (fixed source impedance, ohm)  -- ignored when src_grid is given
    src_grid = dict(rho_min,rho_max,rho_n, th_min,th_max,th_n)  (Gamma_S polar grid, theta in rad)
    """
    out = []
    r0, r1, rs = pavs_ref if isinstance(pavs_ref, tuple) else (pavs_ref, pavs_ref, 1)
    for ln in _template_lines():
        if ln.startswith("Load_Pull_Instrument_PSweep1_r1:X1"):
            if src_grid:
                zsx = "50*(1+zs_rho*exp(j*zs_th))/(1-zs_rho*exp(j*zs_th))"
            else:
                zsx = f"{_fmt(zs.real)}+j*{_fmt(zs.imag)}"
            ln = (
                "Load_Pull_Instrument_PSweep1_r1:X1  N__5 N__0 N__5 N__0 "
                f"V_Bias1={_fmt(vg)} V V_Bias2=50 V RF_Freq=SweepVar "
                f"Pavs_dBm_Start1={_fmt(r0)} Pavs_dBm_Stop1={_fmt(r1)} Pavs_dBm_Step1={_fmt(rs)} "
                f"Pavs_dBm_Start2={_fmt(pavs_start)} Pavs_dBm_Stop2={_fmt(pavs_stop)} Pavs_dBm_Step2={_fmt(pavs_step)} "
                "Z0=50+j*0 Specify_Load_Center_S=yes Sweep_Rectangular_Region=yes Swept_Harmonic_Num=1 "
                "Z_Load_Baseband=50+j*0 Z_Load_Center_Fund=50+j*0 Z_Load_Center_2nd=50+j*0 Z_Load_Center_3rd=50+j*0 "
                "Z_Load_4th=50+j*0 Z_Load_5th=50+j*0 S_Load_Baseband=0*exp(j*0*pi) S_Load_Center_Fund=0 "
                "S_Load_Center_2nd=0 S_Load_Center_3rd=0 S_Load_4th=0*exp(j*0*pi) S_Load_5th=0*exp(j*0*pi) "
                f"S_Load_Radius=0.2 Num_Points=64 S_imag_min={_fmt(load['im_min'])} S_imag_max={_fmt(load['im_max'])} "
                f"S_imag_num_pts={load['im_n']} S_real_min={_fmt(load['re_min'])} S_real_max={_fmt(load['re_max'])} "
                f"S_real_num_pts={load['re_n']} Z_Source_Fund={zsx} Z_Source_2nd=1000 Z_Source_3rd=1000 "
                "Z_Source_4th=1000 Z_Source_5th=1000 "
            )
        elif ln.startswith("SweepPlan: Sweep3_stim"):
            ln = f"SweepPlan: Sweep3_stim Start={_fmt(f_hz)} Stop={_fmt(f_hz)} Step=10 MHz"
        out.append(ln)
    text = "\n".join(out) + "\n"
    if src_grid:
        g = src_grid  # polar: Gamma_S = rho*exp(j*theta), theta in rad
        text += (
            "zs_rho=0.5\nzs_th=0\n"
            'ParamSweep:SrcOuter SimInstanceName[1]="SrcInner" StatusLevel=1 SweepVar="zs_th" SweepPlan="SrcOuter_stim"\n'
            f"SweepPlan: SrcOuter_stim Start={_fmt(g['th_min'])} Stop={_fmt(g['th_max'])} Lin={g['th_n']}\n"
            'ParamSweep:SrcInner SimInstanceName[1]="Sweep3" StatusLevel=1 SweepVar="zs_rho" SweepPlan="SrcInner_stim"\n'
            f"SweepPlan: SrcInner_stim Start={_fmt(g['rho_min'])} Stop={_fmt(g['rho_max'])} Lin={g['rho_n']}\n"
        )
    return text


# ------------------------------------------------------------------ run + read
def run_sim(tag: str, netlist: str, rundir: Path) -> Path:
    rundir.mkdir(parents=True, exist_ok=True)
    ds = rundir / f"{tag}.ds"
    if ds.exists():
        return ds
    # Own working dir per run: parallel hpeesofsim processes otherwise collide on spectra.raw.
    wd = rundir / f"work_{tag}"
    wd.mkdir(parents=True, exist_ok=True)
    for cfg in ("hpeesofsim.cfg", "de_sim.cfg", "lib.defs"):
        if (WS / cfg).exists():
            shutil.copy2(WS / cfg, wd / cfg)
    stray = wd / f"{tag}.ds"
    t0 = time.time()
    try:
        ads.CircuitSimulator().run_netlist(
            netlist, output_dir=str(rundir), working_dir=str(wd),
            output_file=str(rundir / f"{tag}_out.txt"), netlist_file=str(rundir / f"{tag}.net"), dataset_name=tag)
    finally:
        if stray.exists():
            stray.replace(ds)
    if not ds.exists():
        raise RuntimeError(f"no dataset for {tag}; see {rundir / (tag + '_out.txt')}")
    shutil.rmtree(wd, ignore_errors=True)
    print(f"    [{tag}] simulated in {time.time() - t0:.0f}s", flush=True)
    return ds


def _find_block(ds, var):
    hits = list(ds.find_varblocks_with_var_name(var))
    if not hits:
        raise KeyError(var)
    return hits[0] if not isinstance(hits[0], str) else ds.varblocks[hits[0]]


def _classify(names):
    m = {}
    for n in names:
        if "imag_indexs11" in n: m["li"] = n
        elif "real_indexs11" in n: m["lr"] = n
        elif "Pavs_dBm" in n: m["pavs"] = n
        elif n == "SweepVar": m["f"] = n
        elif n == "zs_th": m["zsth"] = n
        elif n == "zs_rho": m["zsrho"] = n
    return m


def read_ds(path: Path) -> pd.DataFrame:
    """Columns: [zsth, zsrho,] f, li, lr, pavs, Pdel_dBm, PAE, Idc.  NaN/non-converged rows dropped."""
    with dataset.open_dataset_for_reading(str(path)) as ds:
        series = {}
        for var, col in (("X1.Pdel_dBm", "Pdel_dBm"), ("X1.PAE", "PAE")):
            df = _find_block(ds, var).to_dataframe()
            idx = _classify(df.index.names)
            series[col] = df[var]
        main = _find_block(ds, "X1.Is_2.i").to_dataframe()
        idc = main["X1.Is_2.i"].xs(0, level="harmindex").apply(lambda z: abs(np.real(z)))
        series["Idc"] = idc
    df = pd.concat(series, axis=1)
    df.index.names = [{v: k for k, v in idx.items()}.get(n, n) for n in df.index.names]
    df = df.reset_index()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Pdel_dBm", "PAE", "Idc"])
    return df


# ------------------------------------------------------------------ extraction
def interp_to_target(g: pd.DataFrame, target_dbm: float, max_step: float):
    """g: one load/source point, rows over Pavs. Returns dict at Pdel=target or None. Lowest up-crossing."""
    g = g.sort_values("pavs")
    a = g["pavs"].to_numpy(); p = g["Pdel_dBm"].to_numpy()
    gain = p - a
    gpk = gain.max()
    for i in range(len(g) - 1):
        if a[i + 1] - a[i] > max_step + 1e-9:
            continue  # do not interpolate across the reference-point gap
        if p[i] <= target_dbm <= p[i + 1] and p[i + 1] > p[i]:
            t = (target_dbm - p[i]) / (p[i + 1] - p[i])
            r0, r1 = g.iloc[i], g.iloc[i + 1]
            pav = r0["pavs"] + t * (r1["pavs"] - r0["pavs"])
            pae = r0["PAE"] + t * (r1["PAE"] - r0["PAE"])
            idc = r0["Idc"] + t * (r1["Idc"] - r0["Idc"])
            gn = target_dbm - pav
            return dict(Pavs=pav, PAE=pae, Gain=gn, GC=gpk - gn, Idc=idc)
    return None


def candidates(df: pd.DataFrame, target_dbm: float, keys, max_step: float) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys):
        r = interp_to_target(g, target_dbm, max_step)
        if r is None:
            continue
        r.update(dict(zip(keys, k if isinstance(k, tuple) else (k,))))
        rows.append(r)
    return pd.DataFrame(rows)


def pick_best(c: pd.DataFrame, max_gcomp: float, tie_pae=0.0):
    """Highest PAE subject to GC<=max_gcomp. tie_pae>0: among points within tie_pae of the best PAE, take highest gain."""
    if c.empty:
        return None
    ok = c[c["GC"] <= max_gcomp]
    if ok.empty:
        return None
    if tie_pae > 0:
        ok = ok[ok["PAE"] >= ok["PAE"].max() - tie_pae]
        return ok.loc[ok["Gain"].idxmax()]
    return ok.loc[ok["PAE"].idxmax()]


def gamma_to_z(g: complex) -> complex:
    return Z0 * (1 + g) / (1 - g)


def z_to_gamma(z: complex) -> complex:
    return (z - Z0) / (z + Z0)


def grid_around(gc: complex, r: float, n: int) -> dict:
    return dict(re_min=gc.real - r, re_max=gc.real + r, re_n=n, im_min=gc.imag - r, im_max=gc.imag + r, im_n=n)


def on_edge(vals_re, vals_im, bre, bim, tol=1e-6) -> bool:
    return (abs(bre - min(vals_re)) < tol or abs(bre - max(vals_re)) < tol
            or abs(bim - min(vals_im)) < tol or abs(bim - max(vals_im)) < tol)
