#!/usr/bin/env bash
# Do long-stride MD and analog matrix products stack? FlashMD (pet-omatpes-v2, stride 16 fs) for the 52-atom argyrodite
# at 600 K, exactly (8 seeds) and with fixed weight errors, random weight noise (fresh per stride) and gain on every
# dense weight matrix of the FlashMD network
# (4 seeds per level), 100 ps each (scripts/flashmd/flashmd_stack.py, FlashMD venv). Then precision_analysis_argy.py
# (T, D_Li, Li-S RDF, PS4) against the exact FlashMD runs and the BAOAB teacher, and species_T.py.
# Optional settings (environment or leading KEY=value arguments): PS (ps per run, default 100), JOBS (job list file instead of the default set).
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/flashmd_stack.sbatch <out dir>
#SBATCH --job-name=flashmd_stack
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# settings as leading KEY=value arguments (gpu_cluster: GPU jobs submitted with --export=ALL,VAR=... fail with
# "user env retrieval failed", 2026-11-13)
while [ $# -gt 0 ] && [[ $1 =~ ^[A-Z_]+= ]]; do export "$1"; shift; done

export OMP_NUM_THREADS=2 PATH=$HOME/photonic_MLIP/flashmd/.venv/bin:$PATH
out=$1
mkdir -p $out
start='data/ref_argy/argy_n52_T600_strain+0.000_swap0_s7_matpes-r2scan-0.extxyz'
jobs=${JOBS:-$out/jobs.txt}
if [ -z "$JOBS" ]; then
    : > $jobs
    i=0
    add() {  # add <inject> <seed>
        echo "CUDA_VISIBLE_DEVICES=$((i % 4)) $HOME/photonic_MLIP/flashmd/.venv/bin/python scripts/flashmd/flashmd_stack.py \
--start '$start' --stride 16 --T 600 --ps ${PS:-100} --seed $2 --inject $1 --out $out > $out/log_${1/:/_}_s$2.txt 2>&1" >> $jobs
        i=$((i + 1))
    }
    for s in 0 1 2 3 4 5 6 7; do add none $s; done
    for lv in noise:0.01 noise:0.02 noise:0.04 weights:0.01 weights:0.02 weights:0.04 gain:-0.004; do
        for s in 0 1 2 3; do add $lv $s; done
    done
fi
echo "$(wc -l < $jobs) runs"
xargs -P 12 -I{} bash -c '{}' < $jobs
.venv/bin/python scripts/precision_analysis_argy.py $out/flashmd_* --ref-group flashmd \
    --teacher 'data/ref_argy_diff_baoab/argy_n52_T600_*.extxyz' --json $out/analysis.json 2>&1 | grep -v Warning
.venv/bin/python scripts/species_T.py $out/flashmd_* --equil 5 2>&1 | grep -v Warning
