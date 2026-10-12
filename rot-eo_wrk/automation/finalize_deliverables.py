# -*- coding: utf-8 -*-
"""
finalize_deliverables.py -- turns data/MRF300_operating_impedance_table_refined.csv (raw output of refine_lowfreq.py)
into the final ordered table, the Jack / Tyler tables, a derived dataset and a Keysight DDS viewer.

  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\finalize_deliverables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import keysight.ads.dds as dds  # isort:skip  (before dataset)
import keysight.ads.dataset as dataset  # isort:skip

WS = Path(__file__).resolve().parent.parent
DATA = WS / "data"
REFINED = DATA / "MRF300_operating_impedance_table_refined.csv"
JACK = DATA / "MRF300_table_Jack.csv"
TYLER = DATA / "MRF300_table_Tyler.csv"
DS_PATH = DATA / "MRF300_operating_points.ds"
DDS_NAME = "MRF300_operating_points.dds"
RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
NOTE = ("2*ZL (ZDD) and 2*ZS (ZGG) are first-order half-circuit symmetric push-pull conversions, to be validated in a "
        "full two-transistor push-pull HB simulation. EO power uses the placeholder constant-loaded-Q model "
        "(P_EO = P100*f/100 MHz) with eta_net=1: NOT a final system power requirement.")

FIRST_COLS = [
    "axis", "frequency_MHz", "VEO_pk_diff", "C_electrode_pF", "P_EO_W", "eta_net", "P_device_target_W",
    "Pout_target_W", "Pout_target_dBm", "Pavs_required_dBm", "ZS_real", "ZS_imag", "ZGG_real", "ZGG_imag",
    "ZL_real", "ZL_imag", "ZDD_real", "ZDD_imag", "Pdel_dBm", "PAE_pct", "Gain_dB", "GainCompression_dB", "Idc_A",
    "ZL_status", "ZS_status", "ZL_grid_edge", "ZS_grid_edge", "ZL_PAE_span_near_opt", "ZS_PAE_span_near_opt",
    "confidence", "design_status", "ZL_firstpass", "ZS_firstpass",
]


def finalize_table() -> pd.DataFrame:
    d = pd.read_csv(REFINED)
    # A flat source region that runs off the local assessment grid cannot be called HIGH-confidence.
    touch = d["ZS_status"].str.contains("touches", na=False) & (d["ZS_confidence"] == "HIGH")
    d.loc[touch, "ZS_confidence"] = "MEDIUM"
    d["confidence"] = [a if RANK[a] <= RANK[b] else b for a, b in zip(d["ZL_confidence"], d["ZS_confidence"])]
    d["design_status"] = np.where(
        d["source"] == "refined", "REFINED(" + d["confidence"] + ")", "PROVISIONAL(" + d["confidence"] + ")")
    d["notes"] = NOTE
    extras = [c for c in d.columns if c not in FIRST_COLS and c != "notes"]
    d = d[FIRST_COLS + extras + ["notes"]]
    d.to_csv(REFINED, index=False)
    return d


def zs(r, i):
    return f"{r:.2f}{i:+.2f}j"


def engineering_tables(d: pd.DataFrame):
    d = d.copy()
    d["ZL"] = [zs(a, b) for a, b in zip(d.ZL_real, d.ZL_imag)]
    d["ZDD"] = [zs(a, b) for a, b in zip(d.ZDD_real, d.ZDD_imag)]
    d["ZS"] = [zs(a, b) for a, b in zip(d.ZS_real, d.ZS_imag)]
    d["ZGG"] = [zs(a, b) for a, b in zip(d.ZGG_real, d.ZGG_imag)]
    jack = d[["frequency_MHz", "axis", "Pout_target_W", "ZL", "ZDD", "ZL_confidence", "confidence", "design_status"]].rename(
        columns={"Pout_target_W": "P_pair_target_W", "ZL": "ZL_per_device", "ZDD": "ZDD_differential"})
    tyler = d[["frequency_MHz", "axis", "Pavs_required_dBm", "ZS", "ZGG", "ZL", "ZDD", "Gain_dB", "PAE_pct",
               "ZS_confidence", "ZL_confidence", "confidence", "design_status"]].rename(
        columns={"Pavs_required_dBm": "Pavs_per_device_dBm", "ZS": "ZS_per_device", "ZGG": "ZGG_differential",
                 "ZL": "ZL_per_device", "ZDD": "ZDD_differential"})
    for t in (jack, tyler):
        t.sort_values(["frequency_MHz", "axis"], inplace=True)
    jack.to_csv(JACK, index=False); tyler.to_csv(TYLER, index=False)
    return jack, tyler


# ------------------------------------------------------------------ derived dataset + DDS
def gam(z, z0):
    return (z - z0) / (z + z0)


def write_dataset(d: pd.DataFrame):
    cols = {}
    freqs = sorted(d.frequency_MHz.unique())
    for ax in ("X", "Y"):
        a = d[d.axis == ax].set_index("frequency_MHz").loc[freqs]
        zl = a.ZL_real.to_numpy() + 1j * a.ZL_imag.to_numpy()
        zsv = a.ZS_real.to_numpy() + 1j * a.ZS_imag.to_numpy()
        low = (a.confidence == "LOW").to_numpy() | a.ZL_grid_edge.to_numpy(bool) | a.ZS_grid_edge.to_numpy(bool)
        nan = np.nan + 1j * np.nan
        g = {
            "GL": gam(zl, 50), "GS": gam(zsv, 50), "GDD": gam(2 * zl, 100), "GGG": gam(2 * zsv, 100),
        }
        for k, v in g.items():
            cols[f"{ax}_{k}"] = v
            cols[f"{ax}_{k}_low"] = np.where(low, v, nan)
        cols[f"{ax}_ZL_re"] = zl.real; cols[f"{ax}_ZL_im"] = zl.imag
        cols[f"{ax}_ZS_re"] = zsv.real; cols[f"{ax}_ZS_im"] = zsv.imag
        cols[f"{ax}_ZDD_re"] = 2 * zl.real; cols[f"{ax}_ZDD_im"] = 2 * zl.imag
        cols[f"{ax}_ZGG_re"] = 2 * zsv.real; cols[f"{ax}_ZGG_im"] = 2 * zsv.imag
        cols[f"{ax}_Pavs"] = a.Pavs_required_dBm.to_numpy()
        cols[f"{ax}_Pdev_dBm"] = a.P_device_target_dBm.to_numpy()
        cols[f"{ax}_PAE"] = a.PAE_pct.to_numpy()
        cols[f"{ax}_Gain"] = a.Gain_dB.to_numpy()
        cols[f"{ax}_GC"] = a.GainCompression_dB.to_numpy()
        cols[f"{ax}_conf"] = a.confidence.map(RANK).to_numpy(float)   # 0=LOW 1=MEDIUM 2=HIGH
    df = pd.DataFrame(cols, index=pd.Index(freqs, name="f_MHz"))
    if DS_PATH.exists():
        DS_PATH.unlink()
    with dataset.create_dataset(DS_PATH) as ds:
        ds.create_varblock_from_dataframe("ops", df)
    return df


def build_dds(df: pd.DataFrame):
    S = DS_PATH.stem
    f = dds.new_dds_file(DS_PATH.name, WS)
    page = f.pages[0]
    for c in df.columns:  # bridge dataset variables into the page namespace
        page.add_equation(f"v_{c} = {S}..{c}")
    objs = []
    page.add_text("MRF300 push-pull PA operating points vs frequency  |  X and Y axes  |  VDD=50 V, VGS=2.3594 V (IDQ=100 mA)", (10, 10))
    page.add_text("ZL, ZS: per device (Z0=50). ZDD=2*ZL, ZGG=2*ZS: first-order half-circuit differential (Smith charts: Z0=100). "
                  "Open markers/overlay = LOW confidence or grid-edge. EO power: placeholder model, eta_net=1.", (10, 30))
    page.add_text("confidence code: 2=HIGH 1=MEDIUM 0=LOW   |   30-100 MHz = PROVISIONAL design targets", (10, 50))

    def smith(name, title):
        tr = [f"v_X_{name}", f"v_Y_{name}", f"v_X_{name}_low", f"v_Y_{name}_low"]
        return page.add_smith_chart(traces=tr, title=title)

    objs.append(smith("GL", "Gamma_L(f)  [ZL, per device, Z0=50]  X / Y / LOW"))
    objs.append(smith("GS", "Gamma_S(f)  [ZS, per device, Z0=50]  X / Y / LOW"))
    objs.append(smith("GDD", "Gamma_DD(f)  [ZDD=2*ZL, Z0=100]  X / Y / LOW"))
    objs.append(smith("GGG", "Gamma_GG(f)  [ZGG=2*ZS, Z0=100]  X / Y / LOW"))

    def plot(t, title):
        return page.add_plot(traces=t, title=title)

    objs += [
        plot(["v_X_ZL_re", "v_Y_ZL_re"], "Re(ZL) per device (ohm)"),
        plot(["v_X_ZL_im", "v_Y_ZL_im"], "Im(ZL) per device (ohm)"),
        plot(["v_X_ZS_re", "v_Y_ZS_re"], "Re(ZS) per device (ohm)"),
        plot(["v_X_ZS_im", "v_Y_ZS_im"], "Im(ZS) per device (ohm)"),
        plot(["v_X_Pavs", "v_Y_Pavs"], "Pavs_required per device (dBm)"),
        plot(["v_X_Pdev_dBm", "v_Y_Pdev_dBm"], "P_device_target (dBm)"),
        plot(["v_X_PAE", "v_Y_PAE"], "PAE (%)"),
        plot(["v_X_Gain", "v_Y_Gain"], "Gain (dB)"),
        plot(["v_X_GC", "v_Y_GC"], "Gain compression (dB)"),
    ]
    for ax in ("X", "Y"):
        objs.append(page.add_list(
            traces=[f"v_{ax}_Pavs", f"v_{ax}_ZS_re", f"v_{ax}_ZS_im", f"v_{ax}_ZL_re", f"v_{ax}_ZL_im",
                    f"v_{ax}_ZGG_re", f"v_{ax}_ZGG_im", f"v_{ax}_ZDD_re", f"v_{ax}_ZDD_im",
                    f"v_{ax}_PAE", f"v_{ax}_Gain", f"v_{ax}_GC", f"v_{ax}_conf"],
            title=f"{ax}-axis summary (f in MHz)"))
    page.align_grid(objs, 8, 2)
    f.save(DDS_NAME, WS)
    print("saved", WS / DDS_NAME)
    # verify equations
    g = dds.open_dds_file(str(WS / DDS_NAME))
    bad = 0; tot = 0
    for p in g.pages:
        for e in getattr(p, "equations", []):
            tot += 1
            if str(getattr(e, "status", "")).lower() not in ("valid", "status.valid", "equationstatus.valid"):
                bad += 1; print("  eq issue:", e.expression, "|", getattr(e, "status", ""), getattr(e, "errors", ""))
    print(f"equations: {tot - bad}/{tot} valid")


def main():
    d = finalize_table()
    jack, tyler = engineering_tables(d)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nJACK table (ZL per device, ZDD differential; 30-100 MHz = provisional design targets)")
    print(jack.round(2).to_string(index=False))
    print("\nTYLER table")
    print(tyler.round(2).to_string(index=False))
    print("\nNOTE:", NOTE)
    df = write_dataset(d)
    try:
        build_dds(df)
    except Exception as e:  # noqa: BLE001
        import traceback; traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
