#!/usr/bin/env bash
# CPU energy per MD step of the final cluster student, as the first measurement (2026-11-01: hpccpuonly hkn0244,
# Xeon 8368, 256 GB, fast.py path: 67 mJ with 76 copies, 1.25 J with one copy), now on an exclusive hpc 'large'
# node (Xeon 8368, 4 TB RAM, so a higher idle power) with both host paths on the same node:
#   idle 60 s; fast2 (C kernels) 76 copies 4 min, 1 copy 2 min; fast (old Numba path) 76 copies 4 min, 1 copy 2 min.
# Each run is its own srun step; its node energy comes from sacct (ConsumedEnergyRaw). Energy per step = step energy /
# total MD steps (scripts/cpu_energy_run.py, one copy per physical core, npu_md.py --backend digital, skin 0.4 A).
#SBATCH --job-name=energy_cpu2
#SBATCH --account=<account>
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "^Model name|^CPU\(s\)|^Thread|^Core|^Socket"
free -g | head -2
M=npu_inputs/cluster_final.pt
S=npu_inputs/hw21_T300_s12_every50.extxyz
O=results/mlip/energy_cpu2
mkdir -p $O
uv run --no-sync python -c "import photomlip.fast2 as f; print('C kernels:', f.load_clib()[0] is not None)"
srun -n1 --cpu-bind=none sleep 60
for cp in fast2 fast; do
  sleep 20
  srun -n1 --cpu-bind=none uv run --no-sync python scripts/cpu_energy_run.py --model $M --start $S --minutes 4 \
      --cpu-path $cp --out runs/energy_cpu2_${cp}_n76
  sleep 20
  srun -n1 --cpu-bind=none uv run --no-sync python scripts/cpu_energy_run.py --model $M --start $S --minutes 2 --n 1 \
      --cpu-path $cp --out runs/energy_cpu2_${cp}_n1
  cp runs/energy_cpu2_${cp}_n76/energy_run.json $O/energy_${cp}_n76.json
  cp runs/energy_cpu2_${cp}_n1/energy_run.json $O/energy_${cp}_n1.json
done
sacct -j $SLURM_JOB_ID -o JobID,JobName,Start,End,Elapsed,ConsumedEnergyRaw,NodeList -P | tee $O/sacct.txt
