"""Observables for validating distilled students against their teachers.

Carbon: coordination fractions (sp / sp2 / sp3 from the number of neighbours within 1.85 A, as in GAP-17 a-C work)
        and the radial distribution function.
Protonated water cluster: the hydronium identity over time (each H belongs to its nearest O; the O with three H is the
        hydronium), proton hops (identity changes that persist), the Zundel share (the proton shared between two O,
        delta = |d(O1,H) - d(O2,H)| < 0.1 A), and the O-O RDF.
"""

import numpy as np
from ase.neighborlist import neighbor_list


def coordination_fractions(atoms, r_bond=1.85):
    i = neighbor_list("i", atoms, r_bond)
    cn = np.bincount(i, minlength=len(atoms))
    return {"sp": float(np.mean(cn == 2)), "sp2": float(np.mean(cn == 3)), "sp3": float(np.mean(cn == 4)),
            "other": float(np.mean((cn < 2) | (cn > 4)))}


def rdf(frames, r_max=6.0, n_bins=120, pair=None):
    """g(r) averaged over frames; pair=(Z1, Z2) restricts to those species. Periodic frames use the cell volume,
    clusters the volume of the sphere containing the atoms (only the shape is meaningful there)."""
    edges = np.linspace(0, r_max, n_bins + 1)
    hist, norm = np.zeros(n_bins), 0.0
    for a in frames:
        i, j, d = neighbor_list("ijd", a, r_max)
        if pair is not None:
            m = (a.numbers[i] == pair[0]) & (a.numbers[j] == pair[1])
            i, j, d = i[m], j[m], d[m]
            na, nb = np.sum(a.numbers == pair[0]), np.sum(a.numbers == pair[1])
        else:
            na = nb = len(a)
        hist += np.histogram(d, edges)[0]
        v = a.get_volume() if a.pbc.any() else 4 / 3 * np.pi * np.max(np.linalg.norm(a.positions - a.positions.mean(0), axis=1)) ** 3
        norm += na * nb / v
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    r = 0.5 * (edges[1:] + edges[:-1])
    return r, hist / (shell * norm)


def hydronium_track(frames, persist=5):
    """Hydronium oxygen index per frame, proton hops and Zundel share.

    A hop counts when the hydronium identity changes and the new identity persists for `persist` frames (filters
    the rattling of a shared proton). Returns dict(ion=array, hops=int, zundel_frac=float, delta=array)."""
    ion, delta = [], []
    for a in frames:
        O = np.where(a.numbers == 8)[0]
        H = np.where(a.numbers == 1)[0]
        d = a.get_all_distances()[np.ix_(H, O)]  # (nH, nO)
        owner = np.argmin(d, axis=1)
        counts = np.bincount(owner, minlength=len(O))
        ion.append(int(O[np.argmax(counts)]) if counts.max() == 3 else -1)
        ds = np.sort(d, axis=1)[:, :2]
        delta.append(float(np.min(ds[:, 1] - ds[:, 0])))  # most shared proton
    ion, delta = np.array(ion), np.array(delta)
    hops, cur = 0, None
    for k in range(len(ion)):
        if ion[k] < 0:
            continue
        if cur is None:
            cur = ion[k]
        elif ion[k] != cur and np.all(ion[k:k + persist] == ion[k]):
            hops += 1
            cur = ion[k]
    return dict(ion=ion, hops=hops, zundel_frac=float(np.mean(delta < 0.1)), delta=delta)
