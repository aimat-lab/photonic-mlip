#!/usr/bin/env bash
# Round 0 of the distillation data: teacher MD only (no student yet). Sized for the 8-core laptop:
# two niced chains with 4 threads each (four chains oversubscribed it and ran ~15x slower).
# Carbon: MACE-MATPES-r2SCAN-0, 64 atoms, melt-quench at 1.5-3.5 g/cm3 (half-length protocol: 1 ps 6000 K, 1 ps
#         5000 K, quench at ~1900 K/ps, 0.5 ps 300 K), then diamond / graphite / lonsdaleite at 300-3000 K.
# Cluster: MACE-OMOL-0, H+(H2O)21, 4 ps each at 300 and 400 K.
cd "$(dirname "$(realpath "$0")")/.."
export PATH="$HOME/.local/bin:$PATH" OMP_NUM_THREADS=4
C="nice -n 10 uv run python scripts/sample_carbon.py --teacher matpes-r2scan-0 --natoms 64 --threads 4 --out data/carbon"
W="nice -n 10 uv run python scripts/sample_cluster.py --teacher omol-0 --ps 4 --threads 4 --out data/cluster"
( for rho in 1.5 2.0 2.5 3.0 3.5; do $C --protocol meltquench --density $rho --seed ${rho/./} --scale 0.5; done
  for x in diamond graphite lonsdaleite; do $C --protocol crystal --crystal $x --seed 8 --scale 0.5; done
  echo CARBON_DONE ) > data/logs/round0_carbon.log 2>&1 &
( $W --T 300 --seed 0; $W --T 400 --seed 1; echo CLUSTER_DONE ) > data/logs/round0_cluster.log 2>&1 &
wait
