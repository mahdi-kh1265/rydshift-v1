# -*- coding: utf-8 -*-
"""
patch_loadpull_dds_freq.py
==========================
Clone the Keysight-generated swept-Pavs load-pull Data Display and make it work with the
extra outer frequency sweep (SweepVar), WITHOUT rebuilding the page.

  in : HB1Tone_LoadPull_PSweep.dds           (never modified; also backed up in ..\\backups)
  out: HB1Tone_LoadPull_PSweep_Freq.dds

What it does (everything else in the file is round-tripped untouched):
  1. Opens the original DDS with the ADS 2026 Python API and saves it under the new name.
  2. On the 'Equations' page adds one frequency-sliced equation (named <var>_f) per dataset variable
     the original equations read, e.g.
         Pdel_dBm_f = HB1Tone_LoadPull_PSweep..Pdel_dBm[freq_index,::,::,::]
     (ADS cannot reuse the dataset variable's own name: it renames the equation and rejects
     dotted names), then repoints whole-token references in the ORIGINAL equations and trace
     expressions to those *_f variables, so they see the 3-D (imag x real x Pavs) data they were
     written for.  Sliced variables:
         4 ivars (SweepVar,imag,real,Pavs): Pdel_dBm PAE Z_s_fund_O Z_s_2nd_O Z_s_3rd_O Z0_O Pavs_dBm
         5 ivars (+harmindex):               V_In Vload I_In.i Iload.i Is_1.i Is_2.i
         sweep grids: imag_indexs11 [f,imag]  real_indexs11 [f,imag,real]
  3. Patches ONE existing equation that referenced a stale hierarchical name
     (HB1.HB.X1.X1.imag_indexs11 -> imag_indexs11).
  4. Adds a frequency selector (same construction as the original 'Select desired available
     source power' slider: a plot of index-vs-value with a marker) above the Pavs slider,
     plus a read-out of the selected frequency in MHz.

Run:
  $env:HPEESOF_DIR='C:\\Program Files\\Keysight\\ADS2026_Update1'
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" patch_loadpull_dds_freq.py
"""
import re
from pathlib import Path

import keysight.ads.dds as dds

WORKSPACE = Path(r"C:\Users\mahdi\Documents\rydshift-v1\rot-eo_wrk")
SRC = WORKSPACE / "HB1Tone_LoadPull_PSweep.dds"
OUT_NAME = "HB1Tone_LoadPull_PSweep_Freq.dds"
DS = "HB1Tone_LoadPull_PSweep"
INITIAL_FREQ_MHZ = 50  # marker x-position (MHz) -> freq_index 4

# dataset variable -> (sliced-equation name, index string).  Original names cannot be reused:
# ADS renames an equation that collides with a dataset variable and rejects dotted names.
SLICES = {
    # 4 independent variables (SweepVar, imag, real, Pavs)
    "Pdel_dBm": ("Pdel_dBm_f", "[freq_index,::,::,::]"),
    "PAE": ("PAE_f", "[freq_index,::,::,::]"),
    "Z_s_fund_O": ("Z_s_fund_O_f", "[freq_index,::,::,::]"),
    "Z_s_2nd_O": ("Z_s_2nd_O_f", "[freq_index,::,::,::]"),
    "Z_s_3rd_O": ("Z_s_3rd_O_f", "[freq_index,::,::,::]"),
    "Z0_O": ("Z0_O_f", "[freq_index,::,::,::]"),
    "Pavs_dBm": ("Pavs_dBm_f", "[freq_index,::,::,::]"),
    # 5 independent variables (+ harmindex)
    "V_In": ("V_In_f", "[freq_index,::,::,::,::]"),
    "Vload": ("Vload_f", "[freq_index,::,::,::,::]"),
    "I_In.i": ("I_In_i_f", "[freq_index,::,::,::,::]"),
    "Iload.i": ("Iload_i_f", "[freq_index,::,::,::,::]"),
    "Is_1.i": ("Is_1_i_f", "[freq_index,::,::,::,::]"),
    "Is_2.i": ("Is_2_i_f", "[freq_index,::,::,::,::]"),
    # swept-variable grids
    "imag_indexs11": ("imag_indexs11_f", "[freq_index,::]"),
    "real_indexs11": ("real_indexs11_f", "[freq_index,::,::]"),
}


def _repoint(expr: str, lhs_protect: bool) -> str:
    """Rewrite whole-token references to dataset variables with their sliced equivalent."""
    head, body = "", expr
    if lhs_protect and "=" in expr:  # leave the equation's own name alone
        head, body = expr.split("=", 1)
        head += "="
    for old, (new, _) in SLICES.items():
        body = re.sub(r"(?<![\w.])" + re.escape(old) + r"(?![\w])", new, body)
    return head + body


def main() -> None:
    f = dds.open_dds_file(str(SRC))
    pages = {p.name: p for p in f.pages}
    eq_page = pages["Equations"]
    pv_page = pages["Power Delivered versus PAE"]

    # --- 3. patch the one stale-name equation in place -------------------------------
    patched = 0
    for p in f.pages:
        for o in p.objects:
            if type(o).__name__ == "Equation" and "HB1.HB.X1.X1.imag_indexs11" in o.expression:
                o.expression = o.expression.replace("HB1.HB.X1.X1.imag_indexs11", "imag_indexs11")
                patched += 1
    print(f"patched {patched} equation(s) with stale hierarchical name")

    # --- 2. repoint ORIGINAL equations / traces (whole-token rewrite, nothing else changes) ---
    n_eq = n_tr = 0
    for p in f.pages:
        for o in p.objects:
            t = type(o).__name__
            if t == "Equation":
                new = _repoint(o.expression, lhs_protect=True)
                if new != o.expression:
                    o.expression = new
                    n_eq += 1
            for tr in getattr(o, "traces", []):
                new = _repoint(tr.expression, lhs_protect=False)
                if new != tr.expression:
                    tr.expression = new
                    n_tr += 1
    print(f"repointed {n_eq} equation(s) and {n_tr} trace expression(s)")

    # --- 2b. add the frequency-sliced equations they now refer to ---------------------------
    eq_page.add_text(
        "Outer SweepVar (frequency) is sliced with freq_index; original equations now read these *_f variables\n"
        "(same data they used to read, with the outer frequency dimension removed).",
        (5500, -2600),
    )
    for old, (new, idx) in SLICES.items():
        eq_page.add_equation(f"{new}={DS}..{old}{idx}")
    eq_page.add_equation("freq_MHz=SweepVar[freq_index]/1e6")

    # --- 4. frequency selector above the Pavs selector --------------------------------
    sel = pv_page.add_plot(
        location=dds.Rect(top_left=(375, -950), bottom_right=(4125, -325)),
        traces=["vs([0::sweep_size(SweepVar)-1],SweepVar/1e6)"],
    )
    sel.traces[0].add_marker("freq_index", INITIAL_FREQ_MHZ)
    pv_page.add_text("Select frequency (index 0..9 = 10..100 MHz)", (625, -1200))
    pv_page.add_text("Selected frequency = @freq_MHz MHz", (4250, -700))
    f.save(OUT_NAME, str(WORKSPACE))
    print("saved", WORKSPACE / OUT_NAME)


if __name__ == "__main__":
    main()
