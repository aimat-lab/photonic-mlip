"""What does a second process see while another one holds the NPU (documented: an exclusive lock per process)?

Usage: python -m npubench.bench.lock_test hold <seconds>     (initialises NPU 0, one small call, holds, releases)
       python -m npubench.bench.lock_test probe               (lists NPUs, tries init_npu and one small call)
"""

import sys
import time

import numpy as np


def main():
    from qant_native_computing_toolkit import generic, native

    from ..dtypes import bf

    t0 = time.time()
    x, w = bf(np.ones((1, 16)) * 0.1), bf(np.eye(16))
    if sys.argv[1] == "hold":
        generic.init_npu(0)
        native.linear_fprop(x, w)
        print(f"[hold] initialised and computed at +{time.time() - t0:.1f} s; holding {sys.argv[2]} s", flush=True)
        time.sleep(float(sys.argv[2]))
        generic.release_npu(0)
        print(f"[hold] released at +{time.time() - t0:.1f} s", flush=True)
        return
    print(f"[probe] get_available_npus: <removed>", flush=True)
    for name, fn in (("init_npu", lambda: generic.init_npu(0)), ("linear_fprop", lambda: native.linear_fprop(x, w))):
        a = time.time()
        try:
            fn()
            print(f"[probe] {name}: ok after {time.time() - a:.2f} s (at +{time.time() - t0:.1f} s)", flush=True)
        except Exception as e:  # noqa: BLE001 - we want to see whatever the toolkit raises
            print(f"[probe] {name}: {type(e).__name__}: {e} after {time.time() - a:.2f} s", flush=True)
    try:
        generic.release_npu(0)
    except Exception as e:  # noqa: BLE001
        print(f"[probe] release_npu: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
