"""One line per finished training run: held-out force/energy RMSE (pooled over the holdout files), val force RMSE,
and the settings that differ between sweeps.
Usage: python scripts/runs_table.py runs/sweep3_*
"""

import json
import pathlib
import sys

for d in sys.argv[1:]:
    p = pathlib.Path(d) / "result.json"
    if not p.exists():
        continue
    r = json.loads(p.read_text())
    h, a = r["holdout"], r["args"]
    n = sum(v["n"] for v in h.values())
    F = (sum(v["F_rmse"] ** 2 * v["n"] for v in h.values()) / n) ** 0.5 if n else float("nan")
    E = (sum(v["E_rmse"] ** 2 * v["n"] for v in h.values()) / n) ** 0.5 if n else float("nan")
    print(f"{pathlib.Path(d).name:42s} n_train {r['n']['train']:5d} holdout F {F:6.1f} E {E:5.1f} | "
          f"val F {r['val']['F_rmse']:6.1f} | {a['kind']} K {a['K']} h {a['h']} n{a['n_max']}l{a['l_max']} "
          f"rc {a['r_cut']} fs {a.get('f_scale')} lr {a['lr']} ep {a['epochs']} core {a.get('core')}")
