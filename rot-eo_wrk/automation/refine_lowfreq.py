# -*- coding: utf-8 -*-
"""
refine_lowfreq.py -- robustness / refinement pass for the MRF300 operating-point table.

  $env:HPEESOF_DIR='C:\\Program Files\\Keysight\\ADS2026_Update1'
  & "$env:HPEESOF_DIR\\tools\\python\\python.exe" automation\\refine_lowfreq.py            # refine 6/10/20 + assess 30-100

Reads  data/MRF300_operating_impedance_table_firstpass.csv  (never modified).
Writes data/MRF300_operating_impedance_table_refined.csv, automation/runs/refine/** (datasets + logs kept).

Per (axis, f in refine list), processed in DESCENDING frequency so neighbour-frequency continuity can be used:
  A. broad Smith-chart load survey (21x21 grid, 1 dB Pavs steps)         -> basins / peaks
  B. fine load search (step ~0.008 in Gamma, 0.5 dB Pavs steps) from several start centres
     (first-pass optimum, survey peaks, neighbour-frequency optimum), auto-recentred until the optimum is interior
  C. near-optimal feasible region:  GC<=max_gcomp,  PAE>=PAEmax-pae_tol,  Gain>=Gainmax-gain_tol (within that region)
     ranking = local sensitivity (PAE/Gain/Pdel spans over neighbouring Gamma) + neighbour-frequency continuity
               + grid-edge penalty + small PAE/Gain terms   (the exact PAE maximum is NOT chosen blindly)
  D. same procedure for source pull (polar Gamma_S grid) at the selected ZL
  E. final load search with the selected ZS
For 30-100 MHz the first-pass values are kept, but a local robustness assessment (grid around the selected point) is run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mrf300_opt as m  # noqa: E402
from run_optimizer import Log  # noqa: E402

RUNS = m.HERE / "runs" / "refine"
DATA = m.WS / "data"
FIRST = DATA / "MRF300_operating_impedance_table_firstpass.csv"
OUT = DATA / "MRF300_operating_impedance_table_refined.csv"
RHO_MAX = 0.97


# ------------------------------------------------------------------ small helpers
def cz(r, i):
    return complex(float(r), float(i))


def zfmt(z):
    return f"{z.real:.2f}{z.imag:+.2f}j"


def key_of(row_or_vals, keys):
    return tuple(round(float(row_or_vals[k]), 5) for k in keys)


def curves_of(df, keys):
    d = {}
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        g = g.sort_values("pavs")
        d[tuple(round(float(x), 5) for x in k)] = (g["pavs"].to_numpy(), g["Pdel_dBm"].to_numpy())
    return d


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ one simulation pass
def make_cands(df, tgt, kind, max_step):
    keys = ["li", "lr"] if kind == "load" else ["zsth", "zsrho"]
    c = m.candidates(df, tgt, keys, max_step)
    if c.empty:
        return c, curves_of(df, keys)
    if kind == "load":
        c["g"] = c["lr"].to_numpy() + 1j * c["li"].to_numpy()
    else:
        c["g"] = c["zsrho"].to_numpy() * np.exp(1j * c["zsth"].to_numpy())
    c["_k"] = [key_of(r, keys) for _, r in c.iterrows()]
    return c, curves_of(df, keys)


def pass_grids(kind, center, fixed, cfg):
    """Return (netlist kwargs, step_in_Gamma, edge_fn)."""
    if kind == "load":
        r, n = cfg.load_r, cfg.load_n
        g = m.grid_around(center, r, n)
        step = 2 * r / (n - 1)

        def edge_fn(row):
            return (abs(row["lr"] - center.real) > r - 0.6 * step) or (abs(row["li"] - center.imag) > r - 0.6 * step)

        return dict(load=g, zs=fixed, src_grid=None), step, edge_fn
    rho_c = float(np.clip(abs(center), 0.1, RHO_MAX)); th_c = float(np.angle(center))
    dr, n = cfg.src_r, cfg.src_n
    rlo, rhi = max(rho_c - dr, 0.05), min(rho_c + dr, RHO_MAX)
    dth = dr / rho_c
    srcg = dict(rho_min=rlo, rho_max=rhi, rho_n=n, th_min=th_c - dth, th_max=th_c + dth, th_n=n)
    srho, sth = (rhi - rlo) / (n - 1), 2 * dth / (n - 1)
    step = max(srho, rho_c * sth)
    load1 = dict(re_min=fixed.real, re_max=fixed.real, re_n=1, im_min=fixed.imag, im_max=fixed.imag, im_n=1)

    def edge_fn(row):
        return (row["zsrho"] <= rlo + 0.6 * srho or row["zsrho"] >= rhi - 0.6 * srho
                or abs(wrap(row["zsth"] - th_c)) > dth - 0.6 * sth)

    return dict(load=load1, zs=None, src_grid=srcg), step, edge_fn


def run_pass(kind, tag, f, vg, center, fixed, p0, half, pstep, tgt, cfg, rundir):
    kw, step, edge_fn = pass_grids(kind, center, fixed, cfg)
    s2 = np.floor((p0 - half) / pstep) * pstep
    e2 = np.ceil((p0 + half) / pstep) * pstep
    nl = m.make_netlist(f, vg, (s2 - 9, s2 - 3, 2.0), s2, e2, pstep, kw["load"], kw["zs"], src_grid=kw["src_grid"])
    df = m.read_ds(m.run_sim(tag, nl, rundir))
    c, cur = make_cands(df, tgt, kind, pstep)
    if not c.empty:
        c["edge"] = [edge_fn(r) for _, r in c.iterrows()]
        c["pass"] = tag
        c["step"] = step
    return c, cur


def search(kind, tag, f, vg, fixed, starts, tgt, cfg, rundir, log, pae_floor=None):
    """Fine search from several centres, recentring each until its best point is interior.
    A start whose best PAE is still below pae_floor after 2 passes is abandoned (different, poor basin)."""
    allc, curves, trace = [], {}, []
    for si, (c0, p0) in enumerate(starts):
        center, half = c0, 2.0
        for it in range(cfg.max_recenter + 1):
            c, cur = run_pass(kind, f"{tag}_c{si}_i{it}", f, vg, center, fixed, p0, half, 0.5, tgt, cfg, rundir)
            if c.empty:
                half += 2.0
                log(f"{tag}_c{si}_i{it}: nothing reaches target in Pavs window; widening to +-{half}")
                continue
            allc.append(c); curves.update(cur)
            ok = c[c["GC"] <= cfg.max_gcomp]
            if ok.empty:
                log(f"{tag}_c{si}_i{it}: no GC<={cfg.max_gcomp} points"); break
            b = ok.loc[ok["PAE"].idxmax()]
            trace.append(dict(tag=f"c{si}_i{it}", g=complex(b["g"]), PAE=float(b["PAE"]), edge=bool(b["edge"])))
            log(f"{tag}_c{si}_i{it}: center={center:.3f} best PAE={b['PAE']:.2f} Gain={b['Gain']:.2f} "
                f"GC={b['GC']:.2f} at {zfmt(m.gamma_to_z(complex(b['g'])) if kind == 'load' else m.gamma_to_z(complex(b['g'])))} "
                f"edge={bool(b['edge'])}")
            if not b["edge"]:
                break
            if pae_floor is not None and it >= 1 and b["PAE"] < pae_floor:
                log(f"{tag}_c{si}: abandoned (PAE {b['PAE']:.1f} < floor {pae_floor:.1f})"); break
            center, p0 = complex(b["g"]), float(b["Pavs"])
    if not allc:
        return None, curves, trace
    c = pd.concat(allc, ignore_index=True)
    # one row per distinct grid node, preferring an interior (non-edge) instance
    c["_r"] = [f"{x.real:.4f},{x.imag:.4f}" for x in c["g"]]
    c = c.sort_values("edge").drop_duplicates("_r").reset_index(drop=True)
    return c, curves, trace


# ------------------------------------------------------------------ survey + starts
def survey(kind, tag, f, vg, fixed, p0, tgt, cfg, rundir):
    if kind == "load":
        grid = dict(re_min=-0.95, re_max=0.95, re_n=21, im_min=-0.95, im_max=0.95, im_n=21)
        lo, hi = p0 - 10, p0 + 10
        nl = m.make_netlist(f, vg, (lo - 14, lo - 3, 2.0), lo, hi, 1.0, grid, fixed)
    else:
        sg = dict(rho_min=0.2, rho_max=RHO_MAX, rho_n=10, th_min=0.0, th_max=2 * np.pi * 35 / 36, th_n=36)
        load1 = dict(re_min=fixed.real, re_max=fixed.real, re_n=1, im_min=fixed.imag, im_max=fixed.imag, im_n=1)
        lo, hi = p0 - 6, p0 + 14
        nl = m.make_netlist(f, vg, (lo - 14, lo - 3, 2.0), lo, hi, 1.0, load1, None, src_grid=sg)
    df = m.read_ds(m.run_sim(tag, nl, rundir))
    c, cur = make_cands(df, tgt, kind, 1.0)
    return c


def _floor(c, cfg, drop=4.0):
    ok = c[c["GC"] <= cfg.max_gcomp + 0.5]
    return None if ok.empty else float(ok["PAE"].max()) - drop


def top_peaks(c, cfg, k=3, sep=0.2, window=3.0):
    ok = c[c["GC"] <= cfg.max_gcomp + 0.5].sort_values("PAE", ascending=False)
    if ok.empty:
        return []
    ok = ok[ok["PAE"] >= ok["PAE"].max() - window]
    picks = []
    for _, r in ok.iterrows():
        g = complex(r["g"])
        if all(abs(g - complex(q["g"])) > sep for q in picks):
            picks.append(r)
        if len(picks) >= k:
            break
    return picks


def build_starts(survey_c, extra, p_fallback, cfg):
    """extra: list of (Gamma, Pavs_guess or None, label). Dedupe centres closer than 0.08."""
    pts = [(complex(r["g"]), float(r["Pavs"])) for r in top_peaks(survey_c, cfg)]
    for g, p, _ in extra:
        pts.insert(0, (g, p))
    out = []
    for g, p in pts:
        if not survey_c.empty:
            d = np.abs(survey_c["g"].to_numpy() - g)
            near = survey_c.iloc[int(np.argmin(d))]
            p = float(near["Pavs"]) if (p is None or d.min() < 0.15) else p
        if p is None:
            p = p_fallback
        if all(abs(g - q[0]) > 0.08 for q in out):
            out.append((g, p))
    return out


# ------------------------------------------------------------------ robust selection
def components(pts, link):
    n = len(pts)
    lab = -np.ones(n, int); cur = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = cur
        while stack:
            a = stack.pop()
            for b in np.where((lab < 0) & (np.abs(pts - pts[a]) <= link))[0]:
                lab[b] = cur; stack.append(b)
        cur += 1
    return lab


def local_metrics(c, curves, row, step):
    d = np.abs(c["g"].to_numpy() - complex(row["g"]))
    nb = c[d <= 1.6 * step]
    pdel = []
    for _, r in nb.iterrows():
        pv, dv = curves.get(r["_k"], (None, None))
        if pv is not None and pv.min() <= row["Pavs"] <= pv.max():
            pdel.append(np.interp(row["Pavs"], pv, dv))
    return dict(
        nbr_frac=min(len(nb) / 9.0, 1.0),
        pae_span=float(nb["PAE"].max() - nb["PAE"].min()),
        gain_span=float(nb["Gain"].max() - nb["Gain"].min()),
        pdel_span=float(np.ptp(pdel)) if len(pdel) > 1 else float("nan"),
        feas_frac=float((nb["GC"] <= 1e9).mean()),
    )


def select(c, curves, ref_g, cfg, kind):
    """Near-optimal feasible region -> robust nominal."""
    if c is None or c.empty:
        return None
    feas = c[c["GC"] <= cfg.max_gcomp]
    if feas.empty:
        return None
    step = float(c["step"].min())
    pmax = feas["PAE"].max()
    N = feas[feas["PAE"] >= pmax - cfg.pae_tol].copy()
    gmax = N["Gain"].max()
    pool = N[N["Gain"] >= gmax - cfg.gain_tol]
    if pool.empty:
        pool = N
    lab = components(N["g"].to_numpy(), 2.2 * step)
    N["_lab"] = lab
    sizes = pd.Series(lab).value_counts()
    big = [l for l, s in sizes.items() if s >= 3]
    cent = {l: N["g"].to_numpy()[lab == l].mean() for l in big}
    far = [a for a in big for b in big if a < b and abs(cent[a] - cent[b]) > 0.15]
    n_basins = len(big) if far else 1
    rows = []
    for idx, r in pool.iterrows():
        lm = local_metrics(c, curves, r, step)
        dc = abs(complex(r["g"]) - ref_g) if ref_g is not None else 0.0
        cost = (2.0 * lm["pae_span"] / cfg.pae_tol + 1.0 * lm["gain_span"] / max(cfg.gain_tol, 1e-9)
                + 1.0 * (0 if np.isnan(lm["pdel_span"]) else lm["pdel_span"] / 0.5)
                + cfg.w_cont * dc / 0.2 + 0.5 * (pmax - r["PAE"]) / cfg.pae_tol
                + 0.5 * (gmax - r["Gain"]) / max(cfg.gain_tol, 1e-9)
                + (100.0 if r["edge"] else 0.0) + 10.0 * (1 - lm["nbr_frac"]))
        rows.append((cost, idx, lm, dc))
    cost, idx, lm, dc = min(rows, key=lambda t: t[0])
    best = pool.loc[idx]
    comp = N[N["_lab"] == N.loc[idx, "_lab"]]
    radius = float(np.abs(comp["g"].to_numpy() - complex(best["g"])).max())
    pm = feas.loc[feas["PAE"].idxmax()]
    info = dict(
        g=complex(best["g"]), Pavs=float(best["Pavs"]), PAE=float(best["PAE"]), Gain=float(best["Gain"]),
        GC=float(best["GC"]), Idc=float(best["Idc"]), edge=bool(best["edge"]),
        PAE_max=float(pmax), Gain_max_near=float(gmax), n_near=int(len(N)), n_basins=int(n_basins),
        region_radius=radius, region_pae_span=float(N["PAE"].max() - N["PAE"].min()),
        region_gain_span=float(N["Gain"].max() - N["Gain"].min()),
        local_pae_span=lm["pae_span"], local_gain_span=lm["gain_span"], local_pdel_span=lm["pdel_span"],
        nbr_frac=lm["nbr_frac"], cont_dist=dc, cost=float(cost), step=step,
        paemax_g=complex(pm["g"]), paemax_PAE=float(pm["PAE"]), paemax_edge=bool(pm["edge"]),
    )
    info["near_region"] = N[["g", "PAE", "Gain", "Pavs", "edge"]].assign(
        re=lambda d: d["g"].apply(lambda x: x.real), im=lambda d: d["g"].apply(lambda x: x.imag)).drop(columns="g")
    return info


def status_of(info, kind):
    if info["edge"]:
        return "EDGE"
    if info["n_basins"] > 1:
        return "MULTI-BASIN"
    flat_r = 0.15 if kind == "load" else 0.30
    return "INTERIOR-FLAT(robust nominal)" if info["region_radius"] > flat_r else "INTERIOR-WELL-DEFINED"


def confidence_of(info, kind):
    if info["edge"] or info["n_basins"] > 1 or info["nbr_frac"] < 0.6:
        return "LOW"
    flat_r = 0.15 if kind == "load" else 0.30
    cont_ok = info["cont_dist"] <= (0.35 if kind == "load" else 0.6)
    if info["local_pae_span"] <= 0.3 and info["local_gain_span"] <= 0.6 and info["region_radius"] <= flat_r and cont_ok:
        return "HIGH"
    return "MEDIUM"


RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


# ------------------------------------------------------------------ per-row refinement
def refine_row(axis, f_mhz, fp, ref_zl, ref_zs, vg, cfg):
    f = f_mhz * 1e6
    tg = m.targets(axis, f, cfg.eta, cfg.n_dev)
    tgt = tg["Pdev_dBm"]
    rundir = RUNS / f"{axis}_{f_mhz:g}MHz"
    log = Log(rundir / "log.txt", f"{axis}@{f_mhz:g}MHz")
    t0 = time.time()
    fp_zl, fp_zs = cz(fp.ZL_real, fp.ZL_imag), cz(fp.ZS_real, fp.ZS_imag)
    g_fp_zl, g_fp_zs = m.z_to_gamma(fp_zl), m.z_to_gamma(fp_zs)
    p_fp = float(fp.Pavs_required_dBm)
    log(f"target Pdev={tg['Pdev_W']:.2f} W ({tgt:.2f} dBm); first pass ZL={zfmt(fp_zl)} ZS={zfmt(fp_zs)} Pavs={p_fp:.2f}")
    gref_l = m.z_to_gamma(ref_zl) if ref_zl is not None else None
    gref_s = m.z_to_gamma(ref_zs) if ref_zs is not None else None

    # A/B. load survey + fine multi-start search (first-pass ZS)
    sv = survey("load", "A_load_survey", f, vg, fp_zs, p_fp, tgt, cfg, rundir)
    peaks = top_peaks(sv, cfg)
    log(f"survey: {len(sv)} feasible-reach loads; top peaks: " +
        "; ".join(f"{zfmt(m.gamma_to_z(complex(p['g'])))} PAE={p['PAE']:.1f}" for p in peaks))
    extra = [(g_fp_zl, p_fp, "firstpass")]
    if gref_l is not None:
        extra.append((gref_l, None, "continuity"))
    starts = build_starts(sv, extra, p_fp, cfg)
    cl, curl, tr = search("load", "B_load", f, vg, fp_zs, starts, tgt, cfg, rundir, log, _floor(sv, cfg))
    selL0 = select(cl, curl, gref_l, cfg, "load")
    if selL0 is None:
        raise RuntimeError("no feasible load")
    zl0 = m.gamma_to_z(selL0["g"])
    log(f"B select: ZL_initial={zfmt(zl0)} Pavs={selL0['Pavs']:.2f} PAE={selL0['PAE']:.2f} (max {selL0['PAE_max']:.2f}) "
        f"basins={selL0['n_basins']} radius={selL0['region_radius']:.3f} edge={selL0['edge']}")

    # C. source survey + fine multi-start search at ZL_initial
    ss = survey("src", "C_src_survey", f, vg, selL0["g"], selL0["Pavs"], tgt, cfg, rundir)
    extra = [(g_fp_zs, selL0["Pavs"], "firstpass")]
    if gref_s is not None:
        extra.append((gref_s, None, "continuity"))
    starts = build_starts(ss, extra, selL0["Pavs"], cfg)
    cs, curs, trs = search("src", "D_src", f, vg, selL0["g"], starts, tgt, cfg, rundir, log, _floor(ss, cfg))
    selS = select(cs, curs, gref_s, cfg, "src")
    if selS is None:
        raise RuntimeError("no feasible source")
    zs = m.gamma_to_z(selS["g"])
    log(f"D select: ZS={zfmt(zs)} Pavs={selS['Pavs']:.2f} PAE={selS['PAE']:.2f} (max {selS['PAE_max']:.2f}) "
        f"Gain={selS['Gain']:.2f} (near-opt gain span {selS['region_gain_span']:.2f} dB, PAE span {selS['region_pae_span']:.2f}) "
        f"basins={selS['n_basins']} radius={selS['region_radius']:.3f} edge={selS['edge']}")

    # E. final load search with ZS_opt
    starts = build_starts(sv, [(selL0["g"], selS["Pavs"], "ZL_initial"), (g_fp_zl, selS["Pavs"], "firstpass")]
                          + ([(gref_l, None, "continuity")] if gref_l is not None else []), selS["Pavs"], cfg)
    starts = [(g, selS["Pavs"] if abs(g - selL0["g"]) < 0.01 else p) for g, p in starts]
    cf, curf, trf = search("load", "E_load_final", f, vg, zs, starts, tgt, cfg, rundir, log, selL0["PAE"] - 4.0)
    selL = select(cf, curf, gref_l, cfg, "load")
    if selL is None:
        raise RuntimeError("no feasible final load")
    zl = m.gamma_to_z(selL["g"])
    log(f"E select: ZL_opt={zfmt(zl)} Pavs={selL['Pavs']:.2f} PAE={selL['PAE']:.2f} Gain={selL['Gain']:.2f} "
        f"GC={selL['GC']:.2f} localPAEspan={selL['local_pae_span']:.2f} basins={selL['n_basins']} edge={selL['edge']}")

    zl_conf, zs_conf = confidence_of(selL, "load"), confidence_of(selS, "src")
    conf = zl_conf if RANK[zl_conf] <= RANK[zs_conf] else zs_conf
    for tag, s in (("ZL", selL), ("ZS", selS)):
        s["near_region"].to_csv(rundir / f"near_region_{tag}.csv", index=False)
    zl_pm = m.gamma_to_z(selL["paemax_g"]); zs_pm = m.gamma_to_z(selS["paemax_g"])
    res = dict(
        axis=axis, frequency_MHz=f_mhz, VEO_pk_diff=m.AXES[axis]["VEO_pk_diff"], C_electrode_pF=m.AXES[axis]["C_pF"],
        P_EO_W=tg["P_EO_W"], eta_net=tg["eta_net"], Pout_target_W=tg["Pout_target_W"],
        Pout_target_dBm=tg["Pout_target_dBm"], P_device_target_W=tg["Pdev_W"], P_device_target_dBm=tg["Pdev_dBm"],
        Pavs_required_dBm=selL["Pavs"],
        ZS_real=zs.real, ZS_imag=zs.imag, ZGG_real=2 * zs.real, ZGG_imag=2 * zs.imag,
        ZL_real=zl.real, ZL_imag=zl.imag, ZDD_real=2 * zl.real, ZDD_imag=2 * zl.imag,
        Pdel_dBm=tgt, PAE_pct=selL["PAE"], Gain_dB=selL["Gain"], GainCompression_dB=selL["GC"], Idc_A=selL["Idc"],
        ZL_status=status_of(selL, "load"), ZS_status=status_of(selS, "src"),
        ZL_grid_edge=selL["edge"], ZS_grid_edge=selS["edge"],
        ZL_PAE_span_near_opt=selL["region_pae_span"], ZS_PAE_span_near_opt=selS["region_pae_span"],
        ZS_Gain_span_near_opt=selS["region_gain_span"], ZL_Gain_span_near_opt=selL["region_gain_span"],
        ZL_near_region_radius=selL["region_radius"], ZS_near_region_radius=selS["region_radius"],
        ZL_local_PAE_span=selL["local_pae_span"], ZL_local_Gain_span=selL["local_gain_span"],
        ZL_local_Pdel_span=selL["local_pdel_span"], ZS_local_PAE_span=selS["local_pae_span"],
        ZS_local_Gain_span=selS["local_gain_span"], ZL_basins=selL["n_basins"], ZS_basins=selS["n_basins"],
        ZL_cont_dist=selL["cont_dist"], ZS_cont_dist=selS["cont_dist"],
        ZL_confidence=zl_conf, ZS_confidence=zs_conf, confidence=conf,
        PAE_max_in_search=selL["PAE_max"], ZL_at_PAEmax=zfmt(zl_pm), ZS_at_PAEmax=zfmt(zs_pm),
        ZL_firstpass=zfmt(fp_zl), ZS_firstpass=zfmt(fp_zs),
        PAE_firstpass=float(fp.PAE_pct), Pavs_firstpass=p_fp, Vgs=vg, source="refined",
        runtime_s=time.time() - t0,
    )
    (rundir / "result.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"DONE ZL={zfmt(zl)} ZS={zfmt(zs)} conf={conf} (ZL {zl_conf}/{selL['n_basins']} basins, ZS {zs_conf}) "
        f"{res['runtime_s']/60:.1f} min")
    return res


# ------------------------------------------------------------------ assessment of kept first-pass points
def assess_row(axis, f_mhz, fp, ref_zl, ref_zs, vg, cfg):
    """Keep first-pass ZL/ZS; run one fine local load grid and one local source grid around them."""
    f = f_mhz * 1e6
    tg = m.targets(axis, f, cfg.eta, cfg.n_dev)
    tgt = tg["Pdev_dBm"]
    rundir = RUNS / f"{axis}_{f_mhz:g}MHz_assess"
    log = Log(rundir / "log.txt", f"{axis}@{f_mhz:g}MHz[assess]")
    fp_zl, fp_zs = cz(fp.ZL_real, fp.ZL_imag), cz(fp.ZS_real, fp.ZS_imag)
    gl, gs = m.z_to_gamma(fp_zl), m.z_to_gamma(fp_zs)
    p = float(fp.Pavs_required_dBm)
    a = argparse.Namespace(**vars(cfg)); a.load_r, a.load_n, a.src_r, a.src_n = 0.06, 13, 0.10, 11
    cl, curl, _ = search("load", "L", f, vg, fp_zs, [(gl, p)], tgt, a, rundir, log)
    cs, curs, _ = search("src", "S", f, vg, gl, [(gs, p)], tgt, a, rundir, log)
    selL = select(cl, curl, m.z_to_gamma(ref_zl) if ref_zl is not None else None, a, "load")
    selS = select(cs, curs, m.z_to_gamma(ref_zs) if ref_zs is not None else None, a, "src")
    # metrics AT the kept first-pass point
    def at(c, curves, g, kind):
        if c is None or c.empty:
            return None
        d = np.abs(c["g"].to_numpy() - g)
        r = c.iloc[int(np.argmin(d))]
        lm = local_metrics(c, curves, r, float(c["step"].min()))
        return r, lm, float(d.min())
    L, S = at(cl, curl, gl, "load"), at(cs, curs, gs, "src")
    out = {}
    for tag, sel, A, kind in (("ZL", selL, L, "load"), ("ZS", selS, S, "src")):
        if sel is None or A is None:
            out[tag] = dict(status="NO-DATA", conf="LOW", edge=True, span=np.nan, delta=np.nan)
            continue
        r, lm, dist = A
        better = sel["PAE_max"] - float(r["PAE"])
        # edge test: did the near-optimal region touch the grid boundary / is the kept point itself near an edge?
        touches = bool(sel["near_region"]["edge"].any())
        info = dict(sel, edge=bool(r["edge"]), local_pae_span=lm["pae_span"], local_gain_span=lm["gain_span"],
                    nbr_frac=lm["nbr_frac"])
        conf = confidence_of(info, kind)
        if better > cfg.pae_tol:
            conf = "LOW" if better > 2 * cfg.pae_tol else ("MEDIUM" if RANK[conf] > 1 else conf)
        out[tag] = dict(status=("EDGE" if info["edge"] else status_of(info, kind)) + (" +region-touches-grid-edge" if touches else ""),
                        conf=conf, edge=info["edge"], span=sel["region_pae_span"], delta=better,
                        radius=sel["region_radius"], lps=lm["pae_span"], lgs=lm["gain_span"], basins=sel["n_basins"],
                        gain_span=sel["region_gain_span"])
    conf = out["ZL"]["conf"] if RANK[out["ZL"]["conf"]] <= RANK[out["ZS"]["conf"]] else out["ZS"]["conf"]
    log(f"assess: ZL {out['ZL']['status']} (PAE below local max by {out['ZL']['delta']:.2f}) | "
        f"ZS {out['ZS']['status']} (below local max by {out['ZS']['delta']:.2f}) -> {conf}")
    zl, zs = fp_zl, fp_zs
    return dict(
        axis=axis, frequency_MHz=f_mhz, VEO_pk_diff=m.AXES[axis]["VEO_pk_diff"], C_electrode_pF=m.AXES[axis]["C_pF"],
        P_EO_W=tg["P_EO_W"], eta_net=tg["eta_net"], Pout_target_W=tg["Pout_target_W"],
        Pout_target_dBm=tg["Pout_target_dBm"], P_device_target_W=tg["Pdev_W"], P_device_target_dBm=tg["Pdev_dBm"],
        Pavs_required_dBm=p, ZS_real=zs.real, ZS_imag=zs.imag, ZGG_real=2 * zs.real, ZGG_imag=2 * zs.imag,
        ZL_real=zl.real, ZL_imag=zl.imag, ZDD_real=2 * zl.real, ZDD_imag=2 * zl.imag,
        Pdel_dBm=tgt, PAE_pct=float(fp.PAE_pct), Gain_dB=float(fp.Gain_dB), GainCompression_dB=float(fp.GainCompression_dB),
        Idc_A=float(fp.Idc_A),
        ZL_status=out["ZL"]["status"], ZS_status=out["ZS"]["status"],
        ZL_grid_edge=out["ZL"]["edge"], ZS_grid_edge=out["ZS"]["edge"],
        ZL_PAE_span_near_opt=out["ZL"]["span"], ZS_PAE_span_near_opt=out["ZS"]["span"],
        ZL_near_region_radius=out["ZL"].get("radius", np.nan), ZS_near_region_radius=out["ZS"].get("radius", np.nan),
        ZL_local_PAE_span=out["ZL"].get("lps", np.nan), ZS_local_PAE_span=out["ZS"].get("lps", np.nan),
        ZL_local_Gain_span=out["ZL"].get("lgs", np.nan), ZS_local_Gain_span=out["ZS"].get("lgs", np.nan),
        ZS_Gain_span_near_opt=out["ZS"].get("gain_span", np.nan),
        ZL_basins=out["ZL"].get("basins", np.nan), ZS_basins=out["ZS"].get("basins", np.nan),
        ZL_confidence=out["ZL"]["conf"], ZS_confidence=out["ZS"]["conf"], confidence=conf,
        PAE_below_local_max_ZL=out["ZL"]["delta"], PAE_below_local_max_ZS=out["ZS"]["delta"],
        ZL_firstpass=zfmt(zl), ZS_firstpass=zfmt(zs), PAE_firstpass=float(fp.PAE_pct), Pavs_firstpass=p,
        Vgs=vg, source="firstpass-kept(assessed)",
    )


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refine-freqs", type=float, nargs="*", default=[20, 10, 6])
    ap.add_argument("--axes", nargs="*", default=["X", "Y"])
    ap.add_argument("--max-gcomp", type=float, default=1.5)
    ap.add_argument("--pae-tol", type=float, default=0.5, help="near-optimal region: PAE >= PAEmax - tol (points)")
    ap.add_argument("--gain-tol", type=float, default=0.5, help="within region prefer Gain >= Gainmax - tol (dB)")
    ap.add_argument("--w-cont", type=float, default=1.0, help="weight of neighbour-frequency continuity in ranking")
    ap.add_argument("--n-dev", type=int, default=2)
    ap.add_argument("--eta-file", help="CSV frequency_MHz,eta_net (default 1.0)")
    ap.add_argument("--no-assess", action="store_true")
    ap.add_argument("--max-recenter", type=int, default=4)
    ap.add_argument("--load-r", type=float, default=0.04)
    ap.add_argument("--load-n", type=int, default=13)
    ap.add_argument("--src-r", type=float, default=0.06)
    ap.add_argument("--src-n", type=int, default=9)
    ap.add_argument("--out", default=str(OUT))
    cfg = ap.parse_args()
    cfg.eta = None
    if cfg.eta_file:
        e = pd.read_csv(cfg.eta_file); cfg.eta = dict(zip(e.frequency_MHz, e.eta_net))
    vg = json.loads((m.HERE / "bias.json").read_text())["VGS_for_IDQ_100mA"]
    first = pd.read_csv(FIRST)
    print(f"VGS={vg}  max_gcomp={cfg.max_gcomp}  pae_tol={cfg.pae_tol}  gain_tol={cfg.gain_tol}  w_cont={cfg.w_cont}")

    rows = {}
    for ax in cfg.axes:
        fa = first[first.axis == ax].set_index("frequency_MHz")
        fl = sorted(fa.index)
        # 1) refine low frequencies, descending so each uses its higher neighbour for continuity
        for f in sorted(cfg.refine_freqs, reverse=True):
            higher = [x for x in fl if x > f]
            nb = rows.get((ax, higher[0])) if higher else None
            if nb is None and higher:
                r = fa.loc[higher[0]]; ref_zl, ref_zs = cz(r.ZL_real, r.ZL_imag), cz(r.ZS_real, r.ZS_imag)
            elif nb is not None:
                ref_zl, ref_zs = cz(nb["ZL_real"], nb["ZL_imag"]), cz(nb["ZS_real"], nb["ZS_imag"])
            else:
                ref_zl = ref_zs = None
            rj = RUNS / f"{ax}_{f:g}MHz" / "result.json"
            if rj.exists():
                rows[(ax, f)] = json.loads(rj.read_text()); continue
            try:
                rows[(ax, f)] = refine_row(ax, f, fa.loc[f].rename(None) if False else _row(fa, f), ref_zl, ref_zs, vg, cfg)
            except Exception:
                print(f"[ERROR] {ax}@{f}\n{traceback.format_exc()}", flush=True)
        # 2) assess the kept first-pass points
        if not cfg.no_assess:
            for f in fl:
                if f in cfg.refine_freqs:
                    continue
                lower = [x for x in fl if x < f]
                rj = RUNS / f"{ax}_{f:g}MHz_assess" / "result.json"
                if rj.exists():
                    rows[(ax, f)] = json.loads(rj.read_text()); continue
                ref = _row(fa, lower[-1]) if lower else None
                ref_zl = cz(ref.ZL_real, ref.ZL_imag) if ref is not None else None
                ref_zs = cz(ref.ZS_real, ref.ZS_imag) if ref is not None else None
                try:
                    res = assess_row(ax, f, _row(fa, f), ref_zl, ref_zs, vg, cfg)
                    rj.parent.mkdir(parents=True, exist_ok=True)
                    rj.write_text(json.dumps(res, indent=1, default=str))
                    rows[(ax, f)] = res
                except Exception:
                    print(f"[ERROR] assess {ax}@{f}\n{traceback.format_exc()}", flush=True)
    df = pd.DataFrame(list(rows.values()))
    df["_o"] = df["axis"].map({"X": 0, "Y": 1})
    df = df.sort_values(["_o", "frequency_MHz"]).drop(columns="_o")
    df.to_csv(cfg.out, index=False)
    print("wrote", cfg.out, len(df), "rows")


def _row(fa, f):
    r = fa.loc[f]
    return r


if __name__ == "__main__":
    main()
