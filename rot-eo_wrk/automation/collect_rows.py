# -*- coding: utf-8 -*-
"""
collect_rows.py -- read-only watcher: rebuilds the intermediate/final CSV from automation/runs/joint/*/result_full.json
whenever a new row finishes, and prints a compact Jack/Tyler line per newly verified row.
Never touches ADS (no license use) so it is safe to run next to joint_full.py.

  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\collect_rows.py --watch      # loop
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\collect_rows.py              # one pass (final)
A row is 'verified' iff status OK, |direct Pdel error| <= 0.10 dB (opt and design) and GC_design <= 1.50 dB.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WS = HERE.parent
RUNS = HERE / "runs" / "joint"
OUT = WS / "data" / "MRF300_high_confidence_impedance_targets.csv"
PARTIAL = WS / "data" / "MRF300_high_confidence_impedance_targets_partial.csv"
UNVER = WS / "data" / "MRF300_joint_unverified_rows.csv"
LINES = WS / "data" / "MRF300_jack_tyler_lines.txt"
REFINED = WS / "data" / "MRF300_operating_impedance_table_refined.csv"


def desc(reg, tag):
    r05, r10 = reg.get(f"{tag}_0.5", {}), reg.get(f"{tag}_1.0", {})

    def one(r, nm):
        if not r.get("n"):
            return f"{nm}: none"
        e = " (touches scan edge: region extends beyond scan)" if r.get("touches_scan_edge") else ""
        return (f"{nm}: Re {r['Zre'][0]:.1f}-{r['Zre'][1]:.1f}, Im {r['Zim'][0]:.1f}-{r['Zim'][1]:.1f} ohm, "
                f"{r['n']}/{r['n_total']} pts, gain {r['Gain'][0]:.1f}-{r['Gain'][1]:.1f} dB{e}")
    return one(r05, "PAE>=best-0.5") + " | " + one(r10, "PAE>=best-1.0")


def row_of(r, ref):
    o, d, s = r["opt"], r["design"], r["staged"]
    zl_o, zs_o, zl_d, zs_d = complex(*o["ZL"]), complex(*o["ZS"]), complex(*d["ZL"]), complex(*d["ZS"])
    zl_s, zs_s = complex(*s["ZL"]), complex(*s["ZS"])
    pe = ref
    return dict(
        axis=r["axis"], frequency_MHz=r["f_MHz"], P_device_target_W=r["P_device_target_W"], Ptarget_dBm=r["Ptarget_dBm"],
        Pavs_required_dBm=d["Pavs"], Pavs_opt_dBm=o["Pavs"],
        ZL_opt_real=zl_o.real, ZL_opt_imag=zl_o.imag, ZL_design_real=zl_d.real, ZL_design_imag=zl_d.imag,
        ZS_opt_real=zs_o.real, ZS_opt_imag=zs_o.imag, ZS_design_real=zs_d.real, ZS_design_imag=zs_d.imag,
        ZDD_design_real=2 * zl_d.real, ZDD_design_imag=2 * zl_d.imag, ZGG_design_real=2 * zs_d.real, ZGG_design_imag=2 * zs_d.imag,
        PAE_opt=o["PAE"], PAE_design=d["PAE"], Gain_design=d["Gain"], GainCompression_design=d["GC"], Idc_design=d["Idc"],
        ZL_confidence=r["ZL_conf"], ZS_confidence=r["ZS_conf"],
        ZL_near_opt_region_description=desc(r["regions"], "ZL"), ZS_near_opt_region_description=desc(r["regions"], "ZS"),
        optimizer_starts=r["n_starts"], optimizer_converged=r["n_converged"],
        ZL_staged_real=zl_s.real, ZL_staged_imag=zl_s.imag, delta_ZL_abs_ohm=abs(zl_o - zl_s),
        ZS_staged_real=zs_s.real, ZS_staged_imag=zs_s.imag, delta_ZS_abs_ohm=abs(zs_o - zs_s),
        PAE_staged=s["PAE"], ZL_design_PAE_tolerance_used=d["load_tol_used"],
        direct_Pdel_err_opt_dB=o["direct_Pdel_err"], direct_Pdel_err_design_dB=d["direct_Pdel_err"],
        spread_ZL_gamma=r["spread"]["ZL_gamma"], spread_ZS_gamma=r["spread"]["ZS_gamma"],
        spread_PAE=r["spread"]["PAE"], spread_Gain=r["spread"]["Gain"],
        ZL_region05=json.dumps(r["regions"].get("ZL_0.5", {})), ZL_region10=json.dumps(r["regions"].get("ZL_1.0", {})),
        ZS_region05=json.dumps(r["regions"].get("ZS_0.5", {})), ZS_region10=json.dumps(r["regions"].get("ZS_1.0", {})),
        runtime_s=r["runtime_s"])


def verified(r):
    return (r.get("status") == "OK" and abs(r["opt"]["direct_Pdel_err"]) <= 0.10
            and abs(r["design"]["direct_Pdel_err"]) <= 0.10 and r["design"]["GC"] <= 1.50)


def line(x):
    return (f"{x['axis']} {x['frequency_MHz']:g}MHz  Pdev={x['Ptarget_dBm']:.2f}dBm  Pavs={x['Pavs_required_dBm']:.1f}dBm | "
            f"ZL={x['ZL_design_real']:.1f}{x['ZL_design_imag']:+.1f}j  ZS={x['ZS_design_real']:.1f}{x['ZS_design_imag']:+.1f}j  "
            f"(ZDD={x['ZDD_design_real']:.1f}{x['ZDD_design_imag']:+.1f}j  ZGG={x['ZGG_design_real']:.1f}{x['ZGG_design_imag']:+.1f}j) | "
            f"PAE={x['PAE_design']:.1f}% (opt {x['PAE_opt']:.1f}%) G={x['Gain_design']:.1f}dB GC={x['GainCompression_design']:.2f}dB | "
            f"conf ZL={x['ZL_confidence']} ZS={x['ZS_confidence']}")


def collect(seen):
    good, bad = [], []
    for p in sorted(RUNS.glob("*_*MHz/result_full.json")):
        r = json.loads(p.read_text())
        if r.get("status") != "OK":
            bad.append(dict(axis=r["axis"], frequency_MHz=r["f_MHz"], reason=r.get("status")))
            continue
        x = row_of(r, None)
        (good if verified(r) else bad).append(x if verified(r) else dict(x, reason="verification failed"))
    if good:
        df = pd.DataFrame(good).sort_values(["axis", "frequency_MHz"]).reset_index(drop=True)
        df.to_csv(PARTIAL, index=False)
        for _, x in df.iterrows():
            k = (x["axis"], x["frequency_MHz"])
            if k not in seen:
                seen.add(k)
                s = line(x)
                print(s, flush=True)
                with open(LINES, "a", encoding="utf-8") as fh:
                    fh.write(s + "\n")
    if bad:
        pd.DataFrame(bad).to_csv(UNVER, index=False)
    return len(good), len(bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    seen = set()
    while True:
        ng, nb = collect(seen)
        if not a.watch:
            if ng and ng + nb >= 22:
                pd.read_csv(PARTIAL).to_csv(OUT, index=False)
                print(f"final CSV written: {OUT}")
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
