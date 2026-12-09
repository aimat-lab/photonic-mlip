#!/usr/bin/env bash
# Does FlashMD's cooling by systematic errors scale with the thermostat time constant? FlashMD (pet-omatpes-v2, stride
# 16 fs) for the 52-atom argyrodite at 600 K with time constants of 25, 50, 200 and 400 fs (100 fs: runs/flashmd_stack_T600):
# exact (4 seeds), common gain -0.1 % (4 seeds) and the processor's error mix, fixed 0.8 % + random 0.4 % (8 seeds),
# 100 ps each (scripts/flashmd/flashmd_stack.py, FlashMD venv). Then precision_analysis_argy.py per time constant against
# the exact FlashMD runs of the same time constant and the BAOAB teacher.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/flashmd_tau.sbatch <out dir>
#SBATCH --job-name=flashmd_tau
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=2
out=$1
mkdir -p $out
start='data/ref_argy/argy_n52_T600_strain+0.000_swap0_s7_matpes-r2scan-0.extxyz'
jobs=$out/jobs.txt
: > $jobs
i=0
add() {  # add <time constant> <inject> <seed>
    d=$out/tau$1
    mkdir -p $d
    echo "CUDA_VISIBLE_DEVICES=$((i % 4)) $HOME/photonic_MLIP/flashmd/.venv/bin/python scripts/flashmd/flashmd_stack.py \
--start '$start' --stride 16 --T 600 --ps 100 --time-constant $1 --seed $3 --inject $2 --out $d \
> $d/log_${2//[:,]/_}_s$3.txt 2>&1" >> $jobs
    i=$((i + 1))
}
for tau in 25 50 200 400; do
    for s in 0 1 2 3; do add $tau none $s; add $tau gain:-0.001 $s; done
    for s in 0 1 2 3 4 5 6 7; do add $tau weights:0.008,noise:0.004 $s; done
done
echo "$(wc -l < $jobs) runs"
xargs -P 12 -I{} bash -c '{}' < $jobs
for tau in 25 50 200 400; do
    echo "== time constant $tau fs"
    .venv/bin/python scripts/precision_analysis_argy.py $out/tau$tau/flashmd_* --ref-group flashmd \
        --teacher 'data/ref_argy_diff_baoab/argy_n52_T600_*.extxyz' --json $out/tau$tau/analysis.json 2>&1 | grep -v Warning
done
