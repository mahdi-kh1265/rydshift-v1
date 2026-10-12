# -*- coding: utf-8 -*-
"""
build_region_dds.py -- Keysight DDS with, per frequency (one page each), source/load Smith charts of the ADS HB
mathematical optimum, recommended design point, and the 0.5- and 1.0-PAE-point near-optimal regions (X and Y).
Data: automation/runs/joint/*/result_full.json + scans.csv (all real ADS HB points).

  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\build_region_dds.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import keysight.ads.dds as dds  # noqa: F401  (before dataset)
import keysight.ads.dataset as dataset

HERE = Path(__file__).resolve().parent
WS = HERE.parent
RUNS = HERE / "runs" / "joint"
DS_PATH = WS / "data" / "MRF300_joint_regions.ds"
DDS_NAME = "MRF300_joint_regions.dds"
FREQS = [6, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
NAN = complex(np.nan, np.nan)


def z2g(z):
    return (z - 50) / (z + 50)


def sets_for(ax, f):
    r = json.loads((RUNS / f"{ax}_{f}MHz" / "result_full.json").read_text())
    s = pd.read_csv(RUNS / f"{ax}_{f}MHz" / "scans.csv")
    pae_b = r["opt"]["PAE"]
    out = {}
    for kind, kinds in (("L", ("load", "load_global")), ("S", ("source",))):
        d = s[s.kind.isin(kinds) & s.feasible & (s.GC <= 1.5)]
        g = lambda df: (df.gre.to_numpy() + 1j * df.gim.to_numpy()) if len(df) else np.array([NAN])  # noqa: E731
        out[f"{kind}_r10"] = g(d[d.PAE >= pae_b - 1.0])
        out[f"{kind}_r05"] = g(d[d.PAE >= pae_b - 0.5])
        key = "ZL" if kind == "L" else "ZS"
        out[f"{kind}_opt"] = np.array([z2g(complex(*r["opt"][key]))])
        out[f"{kind}_des"] = np.array([z2g(complex(*r["design"][key]))])
    return out, r


def main():
    if DS_PATH.exists():
        DS_PATH.unlink()
    names, info = [], {}
    with dataset.create_dataset(DS_PATH) as ds:
        for f in FREQS:
            for ax in "XY":
                sets, r = sets_for(ax, f)
                info[(ax, f)] = r
                for k, v in sets.items():
                    col = f"{ax}{f}_{k}"
                    ds.create_varblock_from_dataframe(f"vb_{col}", pd.DataFrame({col: v}, index=pd.Index(range(len(v)), name=f"i_{col}")))
                    names.append(col)
    S = DS_PATH.stem
    fdds = dds.new_dds_file(DS_PATH.name, WS)
    first = True
    for f in FREQS:
        page = fdds.pages[0] if first else fdds.new_page(f"f{f}MHz")
        if first:
            fdds.rename_page(page.name, f"f{f}MHz") if hasattr(fdds, "rename_page") else None
        first = False
        for ax in "XY":
            for k in ("L", "S"):
                for t in ("r10", "r05", "opt", "des"):
                    c = f"{ax}{f}_{k}_{t}"
                    page.add_equation(f"v_{c} = {S}..{c}")
        objs = []
        ix = info[("X", f)]
        page.add_text(f"MRF300 joint ADS-HB optimum / design / near-optimal regions @ {f} MHz   (VDD=50 V, VGS=2.3594 V)", (10, 10))
        page.add_text("traces per chart: 1.0-pt PAE region, 0.5-pt PAE region, ADS optimum, design target  (Gamma, Z0=50, per device); "
                      "region = PAE>=best-tol, GC<=1.5 dB, Pdel on target", (10, 30))
        for ax in "XY":
            r = info[(ax, f)]
            page.add_text(f"{ax}: ZL_opt={complex(*r['opt']['ZL']):.1f}  ZL_des={complex(*r['design']['ZL']):.1f}  "
                          f"ZS_opt={complex(*r['opt']['ZS']):.1f}  ZS_des={complex(*r['design']['ZS']):.1f}  "
                          f"conf ZL={r['ZL_conf']} ZS={r['ZS_conf']}", (10, 50 if ax == "X" else 70))
        for k, nm in (("L", "Load Gamma_L"), ("S", "Source Gamma_S")):
            for ax in "XY":
                objs.append(page.add_smith_chart(
                    traces=[f"v_{ax}{f}_{k}_{t}" for t in ("r10", "r05", "opt", "des")],
                    title=f"{ax}-axis {nm} @ {f} MHz"))
        page.align_grid(objs, 2, 2)
    fdds.save(DDS_NAME, WS)
    print("saved", WS / DDS_NAME)
    g = dds.open_dds_file(str(WS / DDS_NAME))
    bad = tot = 0
    for p in g.pages:
        for e in getattr(p, "equations", []):
            tot += 1
            if "valid" not in str(getattr(e, "status", "")).lower():
                bad += 1
    print(f"pages={len(g.pages)} equations valid {tot - bad}/{tot}")


if __name__ == "__main__":
    main()
