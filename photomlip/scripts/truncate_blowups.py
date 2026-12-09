"""Cut student trajectories written before scripts/student_md.py stopped at blow-ups: keep the frames before the
first one with non-finite positions or T_kin above max(3x the run's highest target temperature, 5000 K) (as the
newer student_md.py does itself), leave a <name>.blowup marker, and remove a trajectory with no frame left.
Usage: python scripts/truncate_blowups.py al/carbon/r00/md/*.extxyz
"""

import pathlib
import sys

import numpy as np
from ase.io import read, write

for f in sys.argv[1:]:
    fr = read(f, ":")
    T_max = max(a.info.get("T_target", 0) for a in fr)
    T_max = max(T_max, 6000 if "meltquench" in f else 0)
    bad = next((k for k, a in enumerate(fr) if not np.isfinite(a.positions).all()
                or not a.info.get("T_kin", 0) < max(3 * T_max, 5000)), None)
    if bad is None:
        continue
    if bad:
        write(f, fr[:bad], format="extxyz")
    else:
        pathlib.Path(f).unlink()
    pathlib.Path(f).with_suffix(".blowup").write_text(f"before frame {bad} (truncated afterwards)\n")
    print(f"{pathlib.Path(f).name}: kept {bad} of {len(fr)} frames", flush=True)
