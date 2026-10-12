import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mrf300_opt as m

vg = json.loads((m.HERE / "bias.json").read_text())["VGS_for_IDQ_100mA"]
RUN = m.HERE / "runs" / "unit"
g0 = m.z_to_gamma(complex(4.5, 1.85))
load = m.grid_around(g0, 0.05, 2)
# 1) load pull, fixed ZS
nl = m.make_netlist(50e6, vg, 5, 20, 26, 3, load, complex(6.182, 11.694))
ds = m.run_sim("unit_load", nl, RUN)
d = m.read_ds(ds); print(d.head(12).to_string()); print(d.columns.tolist(), len(d))
# 2) source pull nesting
load1 = dict(re_min=g0.real, re_max=g0.real, re_n=1, im_min=g0.imag, im_max=g0.imag, im_n=1)
sg = dict(re_min=-0.7, re_max=-0.5, re_n=2, im_min=0.2, im_max=0.4, im_n=2)
nl = m.make_netlist(50e6, vg, 5, 20, 26, 3, load1, None, src_grid=sg)
ds = m.run_sim("unit_src", nl, RUN)
d = m.read_ds(ds); print(d.to_string()); print(d.columns.tolist(), len(d))
