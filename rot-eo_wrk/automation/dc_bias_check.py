# -*- coding: utf-8 -*-
"""
DC bias check for the MRF300 model: find VGS giving IDQ = 100 mA at VDS = 50 V.
Netlist-only (hpeesofsim via run_netlist); no schematic/dataset is modified.
Stage 1: coarse VGS sweep.  Stage 2: fine sweep around the crossing.  Stage 3: verify at exact VGS.
Writes automation/bias.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

import keysight.ads.dds  # noqa: F401  (must precede dataset import)
from keysight.edatoolbox import ads
from keysight.ads import dataset

HERE = Path(__file__).resolve().parent
WS = HERE.parent
RUN = HERE / "runs" / "dc_bias"
INC = "C:/Users/mahdi/Documents/rydshift-v1/rot-eo_wrk/MRF300N_Level1_Rev0_DK//circuit/models/nxp_MRF300N_pkg_netlists.net"
DATA = "C:/Users/mahdi/Documents/rydshift-v1/rot-eo_wrk/MRF300N_Level1_Rev0_DK//circuit/data/NXP_MRF300N_Data/"
VDS = 50.0
IDQ_TARGET = 0.100


def netlist(plan: str) -> str:
    return f"""Options ResourceUsage=yes UseNutmegFormat=no TopDesignName="dc_bias" DcopOutputNodeVoltages=yes DcopOutputPinCurrents=yes
#ifndef NXP_MRF300N_Level1_Rev0_DK_TECH_INCLUDE_DEF
#define NXP_MRF300N_Level1_Rev0_DK_TECH_INCLUDE_DEF
#include "{INC}"
#endif
Vgs=2.5
NXP_MRF300A_Level1_Rev0_SPmodel_FET2:FET2NXP1  G 0 D T Selft=1 TNOM=298.15 TSNK=25 DataPath="{DATA}"
R:R1  0 T R=50 Ohm Temp=25 Noise=yes
V_Source:VD  Vd 0 Type="V_DC" Vdc={VDS} V SaveCurrent=1
V_Source:VG  Vg 0 Type="V_DC" Vdc=Vgs SaveCurrent=1
Short:Id  Vd D Mode=0 SaveCurrent=yes
Short:Ig  Vg G Mode=0 SaveCurrent=yes
DC:DC1 SweepVar="Vgs" SweepPlan="Plan1" StatusLevel=1
SweepPlan: Plan1 {plan}
"""


def run(tag: str, plan: str):
    RUN.mkdir(parents=True, exist_ok=True)
    ds = RUN / f"{tag}.ds"
    stray = WS / f"{tag}.ds"
    ads.CircuitSimulator().run_netlist(
        netlist(plan), output_dir=str(RUN), working_dir=str(WS),
        output_file=str(RUN / f"{tag}_out.txt"), netlist_file=str(RUN / f"{tag}.net"),
        dataset_name=tag)
    if stray.exists():
        stray.replace(ds)
    d = dataset.open_dataset_for_reading(str(ds))
    for name in d.varblock_names:
        df = d.varblocks[name].to_dataframe().reset_index()
        cols = [c for c in df.columns if c.lower().startswith("id.i")]
        if cols:
            vg = df["Vgs"].to_numpy(float)
            idv = np.abs(df[cols[0]].to_numpy(complex)).astype(float)
            o = np.argsort(vg)
            return vg[o], idv[o]
    raise SystemExit(f"Id.i not found; blocks={d.varblock_names}")


def crossing(vg, idv):
    # Id is monotonic in Vgs near threshold; interpolate in log(Id)
    k = np.where(idv >= IDQ_TARGET)[0][0]
    x0, x1 = vg[k - 1], vg[k]
    y0, y1 = np.log(idv[k - 1]), np.log(idv[k])
    return x0 + (np.log(IDQ_TARGET) - y0) * (x1 - x0) / (y1 - y0)


def main():
    vg, idv = run("coarse", "Start=1 Stop=4 Step=0.1")
    for a, b in zip(vg, idv):
        print(f"  Vgs={a:5.2f}  Id={b*1e3:10.3f} mA")
    v0 = crossing(vg, idv)
    vg, idv = run("fine", f"Start={v0-0.1:.4f} Stop={v0+0.1:.4f} Step=0.005")
    v1 = crossing(vg, idv)
    vv, iv = run("verify", f"Start={v1:.5f} Stop={v1:.5f} Step=0.01")
    res = {"VDS": VDS, "VGS_for_IDQ_100mA": round(float(v1), 4), "Idq_verify_A": float(iv[0]),
           "coarse_estimate": float(v0)}
    (HERE / "bias.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    sys.exit(main())
