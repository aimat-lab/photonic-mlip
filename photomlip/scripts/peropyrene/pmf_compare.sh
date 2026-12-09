#!/usr/bin/env bash
# Free-energy profiles (wham.py) of one umbrella run directory: the E -> Z torsion (13 windows) and the forming C-C
# distance along the cis ring closure (the chain windows 1.60-2.10 A pulled up from cis and the gap windows 1.95-2.55 A,
# all cis-like; the gap windows above 2.55 A and the chain from Z are trans-like and left out). Usage: pmf_compare.sh <dir>
D=$1
P=$(dirname $0)/wham.py
PY=${PY:-.venv/bin/python}
$PY $P --files "$D/tors_*.extxyz" --periodic --bins 72 --skip-ps 1 --out $D/pmf_torsion > $D/pmf_torsion.txt
$PY $P --files "$D/dform_1.60.extxyz" "$D/dform_1.75.extxyz" "$D/dform_1.90.extxyz" "$D/dform_2.10.extxyz" \
    "$D/gap_1.95.extxyz" "$D/gap_2.05.extxyz" "$D/gap_2.15.extxyz" "$D/gap_2.25.extxyz" "$D/gap_2.35.extxyz" \
    "$D/gap_2.45.extxyz" "$D/gap_2.55.extxyz" --range 1.45 2.65 --bins 48 --skip-ps 1 --out $D/pmf_dform_cis \
    > $D/pmf_dform_cis.txt
