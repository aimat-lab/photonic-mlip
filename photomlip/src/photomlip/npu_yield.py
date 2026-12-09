"""Shared-NPU etiquette (2026-11-13): npu_guard.sh on the NPS writes a reason into a flag file while another user is
logged in or running something there, or on a reserved day, and empties it 10 min after they have gone. NPU runs check
the flag at every step and end their segment the same way as at their time limit (state, trajectory and summary
written), so the NPU is free within one step; the queues start no new segment while the flag is raised.
The flag is ~/photonic_MLIP/NPU_YIELD (environment variable PHOTOMLIP_YIELD_FLAG to override); raised = non-empty.
"""

import os
import pathlib

FLAG = pathlib.Path(os.environ.get("PHOTOMLIP_YIELD_FLAG", "~/photonic_MLIP/NPU_YIELD")).expanduser()


def requested():
    """True while another user has priority on the NPU."""
    try:
        return FLAG.stat().st_size > 0
    except OSError:
        return False


def reason():
    try:
        return FLAG.read_text().strip()
    except OSError:
        return ""
