#!/usr/bin/env bash
# CPU-node energy per MD step of the two-layer paper students (cluster 2L pcp0, argyrodite 2L K512), same protocol and
# node type as energy_cpu2.sbatch (job 120076, hkn1905 'large', Xeon 8368): idle 60 s, then per student 76 copies
# for 4 min and 1 copy for 2 min, each its own srun step; node energy from sacct (ConsumedEnergyRaw). The CPU path of
# two-layer students is the exact engine (fast2 descriptor in C, matmuls with single-threaded BLAS), as in npu_md.py.
#SBATCH --job-name=energy_cpu_2L
#SBATCH --account=<account>
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out

hostname
lscpu | grep -E "^Model name|^CPU\(s\)|^Thread|^Core|^Socket"
free -g | head -2
O=results/mlip/energy_cpu_2L
mkdir -p $O
uv run --no-sync python -c "import photomlip.fast2 as f; print('C kernels:', f.load_clib()[0] is not None)"
srun -n1 --cpu-bind=none sleep 60
run() {  # tag model start md-args
  sleep 20
  srun -n1 --cpu-bind=none uv run --no-sync python scripts/cpu_energy_run.py --model $2 --start $3 --minutes 4 \
      --md-args "$4" --out runs/energy_cpu_2L_${1}_n76
  sleep 20
  srun -n1 --cpu-bind=none uv run --no-sync python scripts/cpu_energy_run.py --model $2 --start $3 --minutes 2 --n 1 \
      --md-args "$4" --out runs/energy_cpu_2L_${1}_n1
  cp runs/energy_cpu_2L_${1}_n76/energy_run.json $O/energy_${1}_n76.json
  cp runs/energy_cpu_2L_${1}_n1/energy_run.json $O/energy_${1}_n1.json
  cp runs/energy_cpu_2L_${1}_n1/cpu_0/meta.json $O/meta_${1}_n1.json
}
run cluster2L npu_inputs/cluster_2L_pcp0.pt npu_inputs/hw21_T300_s12_every50.extxyz "--T 300 --dt 0.5"
run argy2L npu_inputs/argy_final.pt npu_inputs/argy_start_T600.extxyz "--T 600 --dt 1.0"
sacct -j $SLURM_JOB_ID -o JobID,JobName,Start,End,Elapsed,ConsumedEnergyRaw,NodeList -P | tee $O/sacct.txt
