# -*- coding: utf-8 -*-
"""
Smoke test of the netlist automation path (no schematic or existing dataset is modified).

1. Take the frozen netlist template automation/PSweep_template.net (copy of ADS's netlist.log
   for HB1Tone_LoadPull_PSweep).
2. Change ONLY the outer frequency sweep plan to 50 MHz.
3. Run it with keysight.edatoolbox.ads.CircuitSimulator().run_netlist() into automation/runs/smoke_50MHz.
4. Compare the new 50 MHz results with the 50 MHz slice of data/HB1Tone_LoadPull_PSweep.ds.

Run:
  $env:HPEESOF_DIR='C:\\Program Files\\Keysight\\ADS2026_Update1'
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\smoke_test_50MHz.py
"""
import sys
from pathlib import Path

import numpy as np

import keysight.ads.dds  # noqa: F401  (must be imported before keysight.ads.dataset)
from keysight.edatoolbox import ads

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE))
import rot_eo_loadpull_summary as lp  # noqa: E402  (reuse the verified dataset loader)

TEMPLATE = HERE / "PSweep_template.net"
OLD_SWEEP = "SweepPlan: Sweep3_stim Start=10 MHz Stop=100 MHz Step=10 MHz"
NEW_SWEEP = "SweepPlan: Sweep3_stim Start=50 MHz Stop=50 MHz Step=10 MHz"
RUN = HERE / "runs" / "smoke_50MHz"


def main() -> int:
    text = TEMPLATE.read_text()
    if OLD_SWEEP not in text:
        raise SystemExit("template sweep line not found")
    netlist = text.replace(OLD_SWEEP, NEW_SWEEP)
    RUN.mkdir(parents=True, exist_ok=True)

    ds = RUN / "smoke_50MHz.ds"
    stray = WORKSPACE / "smoke_50MHz.ds"  # run_netlist writes the dataset into working_dir
    if not ds.exists() and not stray.exists():
        sim = ads.CircuitSimulator()
        sim.run_netlist(
            netlist,
            output_dir=str(RUN),
            working_dir=str(WORKSPACE),
            output_file=str(RUN / "sim_output.txt"),
            netlist_file=str(RUN / "smoke_50MHz.net"),
            dataset_name="smoke_50MHz",
        )
    if stray.exists():
        stray.replace(ds)
    if not ds.exists():
        print("no dataset produced; see", RUN / "sim_output.txt")
        return 2

    new = lp.load_dataset(ds)
    ref = lp.load_dataset(lp.SRC_DS)
    ref = ref[np.isclose(ref.freq_Hz, 50e6)]
    new = new[np.isclose(new.freq_Hz, 50e6)]
    key = ["imag_s11", "real_s11", "Pavs_dBm"]
    m = ref.round({"imag_s11": 6, "real_s11": 6}).merge(
        new.round({"imag_s11": 6, "real_s11": 6}), on=key, suffixes=("_ref", "_new")
    )
    print(f"rows ref={len(ref)} new={len(new)} matched={len(m)}")
    for c in ("Pdel_dBm", "PAE", "BiasCurrent"):
        d = (m[c + "_new"] - m[c + "_ref"]).abs()
        print(f"{c}: max|diff|={d.max():.3g}  mean|diff|={d.mean():.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
