# -*- coding: utf-8 -*-
"""
rot_eo_loadpull_summary.py
==========================
Broadband load-pull summary viewer for the MRF300 push-pull study.

Reads   : data/HB1Tone_LoadPull_PSweep.ds          (READ ONLY, never modified)
Writes  : data/MRF300_broadband_loadpull_summary.csv   (one optimum row / frequency)
          data/MRF300_broadband_summary.ds              (small derived dataset used by the DDS)
          HB1Tone_LoadPull_Broadband.dds                (Data Display page)

Run with ADS's own Python (it ships keysight.ads.dataset and keysight.ads.dds):

    "C:\\Program Files\\Keysight\\ADS2026_Update1\\tools\\python\\python.exe" rot_eo_loadpull_summary.py

Options:
    --mode interp|window   interp (default): linearly interpolate in Pavs to Pdel = target
                           window          : best-PAE simulated point with |Pdel - target| <= tol
    --target 54.0   --tol 0.2   --z0 50
    --no-dds        only extract + write CSV
    --check-only    extract, print the table and validation, write nothing

Dataset facts (read from the dataset itself, not assumed -- see load_dataset()):
    independent variables, in storage order:
        SweepVar (Hz) | X1.X1.imag_indexs11 | X1.X1.real_indexs11 | X1.Pavs_dBm [| harmindex]
    dependent variables are located BY NAME (varblock order in the file is not alphabetical):
        X1.Pdel_dBm, X1.PAE, X1.Pdc, X1.P_In_Watts, X1.Is_2.i (drain supply branch current)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import keysight.ads.dds as dds  # isort:skip  (must be imported BEFORE keysight.ads.dataset)
import keysight.ads.dataset as dataset  # isort:skip

WORKSPACE = Path(r"C:\Users\mahdi\Documents\rydshift-v1\rot-eo_wrk")
DATA_DIR = WORKSPACE / "data"
SRC_DS = DATA_DIR / "HB1Tone_LoadPull_PSweep.ds"
CSV_PATH = DATA_DIR / "MRF300_broadband_loadpull_summary.csv"
SUMMARY_DS = DATA_DIR / "MRF300_broadband_summary.ds"
DDS_NAME = "HB1Tone_LoadPull_Broadband.dds"

# Expected independent-variable names; verified against the dataset at load time.
IV_FREQ, IV_IMAG, IV_REAL, IV_PAVS = "SweepVar", "X1.X1.imag_indexs11", "X1.X1.real_indexs11", "X1.Pavs_dBm"
KEY = [IV_FREQ, IV_IMAG, IV_REAL, IV_PAVS]

# 50 MHz known-good manual result used as a sanity check.
VALIDATION_50MHZ = dict(zl=complex(4.602, 1.718), pdel=54.03, pae=72.5, gain=29.0)


# --------------------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------------------
def _find_block(ds, var_name: str):
    """Return the varblock holding dependent variable `var_name`."""
    hits = ds.find_varblocks_with_var_name(var_name)
    if not hits:
        raise KeyError(f"Dependent variable '{var_name}' not found in {SRC_DS.name}")
    hits = list(hits)
    return hits[0] if not isinstance(hits[0], str) else ds.varblocks[hits[0]]


def _scalar_frame(ds, var_name: str) -> pd.Series:
    df = _find_block(ds, var_name).to_dataframe()
    if list(df.index.names) != KEY:
        raise RuntimeError(
            f"Unexpected independent-variable order for {var_name}: {list(df.index.names)} (expected {KEY})"
        )
    return df[var_name]


def load_dataset(path: Path = SRC_DS) -> pd.DataFrame:
    """One row per (freq, imag, real, Pavs) with Pdel_dBm, PAE, Pdc, Pin_W, BiasCurrent."""
    with dataset.open_dataset_for_reading(path) as ds:
        pdel = _scalar_frame(ds, "X1.Pdel_dBm")
        pae = _scalar_frame(ds, "X1.PAE")
        pdc = _scalar_frame(ds, "X1.Pdc")
        pin = _scalar_frame(ds, "X1.P_In_Watts")

        main = _find_block(ds, "X1.Is_2.i").to_dataframe()
        if list(main.index.names)[:4] != KEY or main.index.names[-1] != "harmindex":
            raise RuntimeError(f"Unexpected HB varblock index: {list(main.index.names)}")
        # DC drain-supply current = harmonic index 0 of the drain branch current.
        idc = main["X1.Is_2.i"].xs(0, level="harmindex").apply(lambda z: abs(np.real(z)))

    df = pd.concat(
        {"Pdel_dBm": pdel, "PAE": pae, "Pdc_W": pdc, "Pin_W": pin, "BiasCurrent": idc}, axis=1
    ).reset_index()
    df.columns = ["freq_Hz", "imag_s11", "real_s11", "Pavs_dBm", "Pdel_dBm", "PAE", "Pdc_W", "Pin_W", "BiasCurrent"]
    # Drop invalid / non-converged samples (NaN or non-finite).
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Pdel_dBm", "PAE", "BiasCurrent"])
    df["Gain"] = df["Pdel_dBm"] - df["Pavs_dBm"]  # transducer gain (dB)
    print(f"[load] {n0} samples, {n0 - len(df)} invalid dropped, {len(df)} valid")
    return df


# --------------------------------------------------------------------------------------
# 2. Extract
# --------------------------------------------------------------------------------------
def _interp_point(g: pd.DataFrame, target: float):
    """First Pavs interval whose Pdel brackets `target`; linear interpolation of all columns."""
    g = g.sort_values("Pavs_dBm")
    p, a = g["Pdel_dBm"].to_numpy(), g["Pavs_dBm"].to_numpy()
    for i in range(len(g) - 1):
        lo, hi = p[i], p[i + 1]
        if lo <= target <= hi and hi > lo and (a[i + 1] - a[i]) <= 1.0 + 1e-9:  # adjacent grid points only
            t = (target - lo) / (hi - lo)
            r0, r1 = g.iloc[i], g.iloc[i + 1]
            out = {c: r0[c] + t * (r1[c] - r0[c]) for c in ("Pavs_dBm", "PAE", "Gain", "BiasCurrent")}
            out["Pdel_dBm"] = target
            return out
    return None


def extract(df: pd.DataFrame, target=54.0, tol=0.2, z0=50.0, mode="interp", max_gcomp=None) -> pd.DataFrame:
    """GainComp = (peak gain over the Pavs sweep at that load) - gain at the point, in dB.

    max_gcomp=None follows the literal spec (highest PAE, no compression limit). Because PAE keeps
    rising into deep compression, that can select heavily overdriven points; pass e.g. 3.0 to
    keep only points with <= 3 dB gain compression.
    """
    rows = []
    for f, gf in df.groupby("freq_Hz"):
        best = None
        for (im, re), gl in gf.groupby(["imag_s11", "real_s11"]):
            if mode == "interp":
                pt = _interp_point(gl, target)
            else:
                w = gl[(gl["Pdel_dBm"] >= target - tol) & (gl["Pdel_dBm"] <= target + tol)]
                pt = None if w.empty else w.loc[w["PAE"].idxmax()].to_dict()
            if pt is None:
                continue
            pt["GainComp"] = gl["Gain"].max() - pt["Gain"]
            if max_gcomp is not None and pt["GainComp"] > max_gcomp:
                continue
            if best is None or pt["PAE"] > best["PAE"]:
                best = dict(pt, imag_s11=im, real_s11=re, freq_Hz=f)
        if best is None:
            print(f"[extract] WARNING: no valid point near {target} dBm at {f/1e6:g} MHz")
            continue
        gam = complex(best["real_s11"], best["imag_s11"])
        zl = z0 * (1 + gam) / (1 - gam)
        rows.append(
            dict(
                Frequency_Hz=best["freq_Hz"],
                f_MHz=best["freq_Hz"] / 1e6,
                ZL_real=zl.real, ZL_imag=zl.imag,
                GammaL_real=gam.real, GammaL_imag=gam.imag,
                Pavs_dBm=best["Pavs_dBm"], Pdel_dBm=best["Pdel_dBm"],
                PAE=best["PAE"], Gain=best["Gain"], GainComp=best["GainComp"],
                BiasCurrent=best["BiasCurrent"],
                ZDD_real=2 * zl.real, ZDD_imag=2 * zl.imag,
                method=mode,
            )
        )
    out = pd.DataFrame(rows).sort_values("f_MHz").reset_index(drop=True)
    out["ZL"] = [f"{r:.3f}{i:+.3f}j" for r, i in zip(out.ZL_real, out.ZL_imag)]
    out["ZDD"] = [f"{r:.3f}{i:+.3f}j" for r, i in zip(out.ZDD_real, out.ZDD_imag)]
    return out


def validate_indexing(df: pd.DataFrame, target=54.0, z0=50.0) -> bool:
    """HARD check: at the simulated load nearest the known-good 50 MHz ZL, interpolating to the
    target power must reproduce the known-good PAE and gain. Proves dimension/indexing is right."""
    v = VALIDATION_50MHZ
    gam_ref = (v["zl"] - z0) / (v["zl"] + z0)
    g50 = df[np.isclose(df.freq_Hz, 50e6)]
    loads = g50[["imag_s11", "real_s11"]].drop_duplicates()
    d = np.hypot(loads.real_s11 - gam_ref.real, loads.imag_s11 - gam_ref.imag)
    n = loads.loc[d.idxmin()]
    gl = g50[np.isclose(g50.imag_s11, n.imag_s11) & np.isclose(g50.real_s11, n.real_s11)]
    pt = _interp_point(gl, v["pdel"])
    if pt is None:
        print("[validate] no bracket at the reference load")
        return False
    zl = z0 * (1 + complex(n.real_s11, n.imag_s11)) / (1 - complex(n.real_s11, n.imag_s11))
    print(
        f"[validate] reference load: nearest simulated ZL={zl.real:.3f}{zl.imag:+.3f}j (ref {v['zl']}, |dG|={d.min():.3f})"
        f"  PAE={pt['PAE']:.1f} (ref {v['pae']})  Gain={pt['Gain']:.1f} (ref {v['gain']})"
    )
    ok = d.min() < 0.03 and abs(pt["PAE"] - v["pae"]) < 2.0 and abs(pt["Gain"] - v["gain"]) < 1.0
    print("[validate] indexing " + ("OK" if ok else "FAILED - investigate dataset dimensions before trusting any table"))
    return ok


def report_50mhz(summary: pd.DataFrame) -> None:
    """Informational: how the *selected optimum* compares with the manual 50 MHz point."""
    r = summary[np.isclose(summary.f_MHz, 50.0)]
    if r.empty:
        return
    r = r.iloc[0]
    v = VALIDATION_50MHZ
    print(
        f"[info] 50 MHz selected: ZL={r.ZL_real:.3f}{r.ZL_imag:+.3f}j PAE={r.PAE:.1f} Gain={r.Gain:.1f} "
        f"GainComp={r.GainComp:.1f} dB  | manual: ZL={v['zl']} PAE={v['pae']} Gain={v['gain']}"
    )
    if r.GainComp > 3.0:
        print("[info] selected point is >3 dB compressed; consider --max-gcomp 3 (see docstring of extract()).")


def raw_curves_at_selected_load(df: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """Pdel / PAE / Gain / GainComp vs Pavs at each frequency's selected load (for the raw-data plots)."""
    parts = []
    for _, s in summary.iterrows():
        g = df[
            (df.freq_Hz == s.Frequency_Hz)
            & np.isclose(df.real_s11, s.GammaL_real)
            & np.isclose(df.imag_s11, s.GammaL_imag)
        ].sort_values("Pavs_dBm")
        g = g.assign(f_MHz=s.f_MHz, GainComp=g["Gain"].max() - g["Gain"])
        parts.append(g[["f_MHz", "Pavs_dBm", "Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent"]])
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------------------
# 3. Outputs
# --------------------------------------------------------------------------------------
CSV_COLS = [
    "Frequency_Hz", "f_MHz", "ZL_real", "ZL_imag", "ZL", "GammaL_real", "GammaL_imag",
    "Pavs_dBm", "Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent", "ZDD_real", "ZDD_imag", "ZDD", "method",
]


def export_csv(summary: pd.DataFrame, path: Path = CSV_PATH) -> Path:
    summary[CSV_COLS].to_csv(path, index=False)
    print(f"[csv] wrote {path}")
    return path


def write_summary_dataset(summary: pd.DataFrame, raw: pd.DataFrame, path: Path = SUMMARY_DS) -> None:
    """Small derived dataset (separate file) so the DDS can use native traces. Source .ds untouched."""
    s = summary.set_index("f_MHz")
    s["GammaL"] = s["GammaL_real"] + 1j * s["GammaL_imag"]
    s["ZL_c"] = s["ZL_real"] + 1j * s["ZL_imag"]
    s["ZDD_c"] = s["ZDD_real"] + 1j * s["ZDD_imag"]
    num = ["ZL_real", "ZL_imag", "ZDD_real", "ZDD_imag", "GammaL", "ZL_c", "ZDD_c",
           "Pavs_dBm", "Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent"]
    r = raw.set_index(["f_MHz", "Pavs_dBm"]).add_prefix("raw_")
    if path.exists():
        path.unlink()
    with dataset.create_dataset(path) as ds:
        ds.create_varblock_from_dataframe("summary", s[num])
        ds.create_varblock_from_dataframe("raw", r)
    print(f"[ds ] wrote {path}")


def build_dds(summary: pd.DataFrame, out_name: str = DDS_NAME) -> None:
    """Build the Data Display page with the supported keysight.ads.dds API (see ADS doc examples
    simple.py / expressions_and_dataframes.py). Needs MRF300_broadband_summary.ds already written."""

    f = dds.new_dds_file(SRC_DS.name, WORKSPACE)  # default dataset = the load-pull dataset (not modified)
    page = f.pages[0]
    S = "MRF300_broadband_summary"

    # Bridge the derived dataset's variables into the page namespace as equations.
    for c in ("ZL_c", "ZDD_c", "ZL_real", "ZL_imag", "ZDD_real", "ZDD_imag", "GammaL",
              "Pavs_dBm", "Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent"):
        page.add_equation(f"s_{c} = {S}..{c}")
    for c in ("Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent"):
        page.add_equation(f"r_{c} = {S}..raw_{c}")

    page.add_text("MRF300 broadband load-pull summary  (Pdel target ~54 dBm, ZL = 50(1+G)/(1-G), ZDD = 2*ZL)", (10, 10))

    # 1. Summary table (f_MHz is the independent column of every s_* variable)
    tbl = page.add_list(
        traces=["s_ZL_c", "s_ZDD_c", "s_Pdel_dBm", "s_PAE", "s_Gain", "s_BiasCurrent", "s_Pavs_dBm"],
        title="Summary",
    )
    # 2. ZL Smith chart (shown as reflection coefficient on the chart; one marker per frequency)
    sm = page.add_smith_chart(traces=["s_GammaL"], title="Optimum load GammaL(f)")
    try:
        for k, fm in enumerate(summary.f_MHz):
            sm.traces[0].add_marker(f"m_{fm:g}MHz", k)
    except Exception as e:  # marker labelling is best-effort
        print(f"[dds] note: Smith markers not added ({e})")
    # 3-5. Impedance / performance vs frequency, separate plots where units differ
    plots = [
        page.add_plot(traces=["s_ZL_real", "s_ZL_imag"], title="ZL vs frequency (ohm)"),
        page.add_plot(traces=["s_ZDD_real", "s_ZDD_imag"], title="ZDD = 2*ZL vs frequency (ohm)"),
        page.add_plot(traces=["s_PAE"], title="PAE (%)"),
        page.add_plot(traces=["s_Gain", "s_GainComp"], title="Gain and gain compression (dB)"),
        page.add_plot(traces=["s_Pdel_dBm"], title="Pdel (dBm)"),
        page.add_plot(traces=["s_BiasCurrent"], title="Drain DC current (A)"),
    ]
    # Raw curves at each frequency's selected load: one curve per frequency vs Pavs.
    raw_plots = [
        page.add_plot(traces=[f"r_{c}"], title=f"{c} vs Pavs (selected load, all freqs)")
        for c in ("Pdel_dBm", "PAE", "Gain", "GainComp")
    ]
    page.align_grid([tbl, sm] + plots + raw_plots, 7, 2)

    # Optional raw-data frequency selector (non-blocking; edit freq_index in the DDS).
    try:
        page.add_equation("freq_index = 4")
        for c in ("PAE", "Gain"):
            page.add_equation(f"sel_{c} = r_{c}[freq_index,::]")
        page.add_plot(traces=["sel_PAE", "sel_Gain"], title="Selected frequency: PAE & Gain vs Pavs")
    except Exception as e:
        print(f"[dds] note: freq_index selector not added ({e})")

    f.save(out_name, WORKSPACE)
    print(f"[dds] saved {WORKSPACE / out_name}")


# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("interp", "window"), default="interp")
    ap.add_argument("--target", type=float, default=54.0)
    ap.add_argument("--tol", type=float, default=0.2)
    ap.add_argument("--z0", type=float, default=50.0)
    ap.add_argument("--max-gcomp", type=float, default=None,
                    help="optional: reject points with more than this many dB of gain compression")
    ap.add_argument("--no-dds", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)

    df = load_dataset()
    if not validate_indexing(df, a.target, a.z0):
        print("Stopping: indexing validation failed; not writing outputs.")
        return 2
    summary = extract(df, a.target, a.tol, a.z0, a.mode, a.max_gcomp)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["f_MHz", "ZL", "ZDD", "Pdel_dBm", "PAE", "Gain", "GainComp", "BiasCurrent", "Pavs_dBm"]].round(3).to_string(index=False))
    report_50mhz(summary)
    if a.check_only:
        return 0
    export_csv(summary)
    if not a.no_dds:
        raw = raw_curves_at_selected_load(df, summary)
        write_summary_dataset(summary, raw)
        build_dds(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
