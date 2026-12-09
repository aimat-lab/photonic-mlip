#!/usr/bin/env bash
# Can better training fix the cluster student's fast proton hopping (CPU, BAOAB: 1.51 hops/ps vs teacher 1.12;
# Zundel fraction 0.103 vs 0.083, scripts/cluster_hop_diagnosis.py)? Students of the paper's recipe (imp2 pcp0: cos2L,
# skip, sigma_w2 0.1, plain PCA, K 256) trained with the teacher's own BAOAB MD frames added to the data
# (data/ref_cluster_baoab s40-s47, every 5th frame = 50 fs), seeds 0 and 1. Control: imp2_cluster_pcp0_seed1 (paper
# recipe, other seed/split) for the spread between equally good students. Then 8 x 50 ps digital BAOAB MD per student
# (300 K, dt 0.5 fs, frames every 10 fs), precision_analysis.py against the teacher and cluster_hop_diagnosis.py.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_hopfix.sbatch
#SBATCH --job-name=cluster_hopfix
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
common=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
        'data/cluster/*.extxyz@::2'
        --train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
        'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz'
        --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
        --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 50
        --kind cos2L --skip --sigma-w2 0.1 --pc-power 0)
td=('data/ref_cluster_baoab/hw21_T300_s4[0-7]_*.extxyz@::5')
cpus=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
for s in 0 1; do
    mine=$(IFS=,; echo "${cpus[*]:$((16 * s)):16}")
    taskset -c $mine .venv/bin/python -m photomlip.train "${common[0]}" "${common[@]:1:3}" "${td[@]}" "${common[@]:4}" \
        --seed $s --threads 16 --device cuda:$s --out runs/hopfix_td_s$s > logs/hopfix_td_s${s}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_cluster_pcp0 runs/imp2_cluster_pcp0_seed1 runs/hopfix_td_s*

jobs=()
for m in imp2_cluster_pcp0_seed1 hopfix_td_s0 hopfix_td_s1; do
    mkdir -p runs/hopfix_md/$m
    for s in 0 1 2 3 4 5 6 7; do
        jobs+=("scripts/npu_md.py --model runs/$m/model.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend digital \
--steps 100000 --minutes 1e6 --seed $((1000 + s)) --name digital_s$s --out runs/hopfix_md/$m --T 300 --dt 0.5 --stride 20")
    done
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
printf '%s\n' "${jobs[@]}" | xargs -P 24 -I{} bash -c '.venv/bin/python {} > /dev/null 2>&1'
for m in imp2_cluster_pcp0_seed1 hopfix_td_s0 hopfix_td_s1; do
    echo "== $m"
    .venv/bin/python scripts/precision_analysis.py runs/hopfix_md/$m/digital_s* \
        --teacher 'data/ref_cluster_baoab/hw21_T300_*.extxyz' --json runs/hopfix_md/$m/analysis.json 2>&1 | grep -v Warning
done
.venv/bin/python scripts/cluster_hop_diagnosis.py --teacher 'data/ref_cluster_baoab/*.extxyz' \
    --student 'paper=runs/precision_H_2L_pcp0_baoab/md/digital_s*' \
    --student 'seed1=runs/hopfix_md/imp2_cluster_pcp0_seed1/digital_s*' \
    --student 'td_s0=runs/hopfix_md/hopfix_td_s0/digital_s*' --student 'td_s1=runs/hopfix_md/hopfix_td_s1/digital_s*' \
    --model paper=runs/imp2_cluster_pcp0/model.pt --model td_s0=runs/hopfix_td_s0/model.pt \
    --model td_s1=runs/hopfix_td_s1/model.pt --json runs/hopfix_md/hop_diagnosis.json 2>&1 | grep -v Warning
