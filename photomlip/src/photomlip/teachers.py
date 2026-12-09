"""MACE foundation-model teachers (mace-torch >= 0.3.14). Licenses: MPA-0 MIT; OMAT-0, MATPES, MH-1, OMOL-0 ASL
(academic, non-commercial)."""

import torch

TEACHERS = {
    "mpa-0": dict(fn="mace_mp", model="medium-mpa-0"),
    "omat-0": dict(fn="mace_mp", model="medium-omat-0"),
    "matpes-r2scan-0": dict(fn="mace_mp", model="mace-matpes-r2scan-0"),
    "mh-1-omat": dict(fn="mace_mp", model="mh-1", head="omat_pbe"),
    "omol-0": dict(fn="mace_omol", model="extra_large"),
    "mh-1-omol": dict(fn="mace_mp", model="mh-1", head="omol"),
}


def get_teacher(name, dtype="float32", threads=4, device="cpu"):
    """ASE calculator of a teacher. Molecular teachers (OMOL heads) read atoms.info["charge"] and ["spin"]
    (spin multiplicity, 1 = singlet)."""
    import mace.calculators as mc

    torch.set_num_threads(threads)
    spec = dict(TEACHERS[name])
    fn = getattr(mc, spec.pop("fn"))
    return fn(default_dtype=dtype, device=device, **spec)
