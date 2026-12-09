"""ASE calculator for a (digital) student potential. The NPU inference engine will offer the same interface."""

import torch
from ase.calculators.calculator import Calculator, all_changes

from .data import collate, prepare
from .models import Potential


class StudentCalculator(Calculator):
    implemented_properties = ["energy", "forces", "energies"]

    def __init__(self, model, dtype=torch.float32, **kwargs):
        super().__init__(**kwargs)
        self.model = Potential.load(model)[0] if isinstance(model, str) else model
        self.model.eval()
        self.dtype = dtype

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        m = self.model
        b = collate([prepare(self.atoms, m.elements, m.descriptor.r_cut)], dtype=self.dtype)
        b["pos"].requires_grad_(True)
        e = m.atomic_energies(b)
        (g,) = torch.autograd.grad(e.sum(), b["pos"])
        e_ref = m.e_ref[b["s_idx"]]
        self.results = {"energies": (e.detach().double() + e_ref).numpy(),
                        "energy": float(e.detach().double().sum() + e_ref.sum()),
                        "forces": -g.double().numpy()}
