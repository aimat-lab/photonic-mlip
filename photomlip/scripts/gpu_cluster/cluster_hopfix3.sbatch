#!/usr/bin/env bash
# Third test of the cluster student's fast proton hopping. Test 2 (cluster_hopfix2.sbatch): with all committee rounds
# r00-r06 the students hop 1.28-1.37 per ps (paper student 1.51, teacher 1.12-1.15). Here the same recipe ("al") plus hop
# round 1 (al/cluster_hop1/lab: frames of the test-2 student MD selected by committee disagreement and proton sharing,
# OMOL-0 labels), seeds 0-3, then 8 x 50 ps digital BAOAB MD per student (300 K, dt 0.5 fs, frames every 10 fs),
# precision_analysis.py and cluster_hop_diagnosis.py (with hopfix_al_s0 and the paper student for comparison).
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_hopfix3.sbatch
#SBATCH --job-name=cluster_hopfix3
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
data=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
      'data/cluster/*.extxyz@::2')
only=(--train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
      'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz' 'al/cluster/r0[1-6]/lab/*_omol-0.extxyz'
      'al/cluster_hop1/lab/*_omol-0.extxyz')
rest=(--holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
      --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 50
      --kind cos2L --skip --sigma-w2 0.1 --pc-power 0)
cpus=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
for s in 0 1 2 3; do
    mine=$(IFS=,; echo "${cpus[*]:$((16 * s)):16}")
    taskset -c $mine .venv/bin/python -m photomlip.train "${data[@]}" "${only[@]}" "${rest[@]}" \
        --seed $s --threads 16 --device cuda:$s --out runs/hop1_s$s > logs/hop1_s${s}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_cluster_pcp0 runs/hopfix_al_s* runs/hop1_s*

students=(hop1_s0 hop1_s1 hop1_s2 hop1_s3)
jobs=()
for m in "${students[@]}"; do
    mkdir -p runs/hopfix_md/$m
    for s in 0 1 2 3 4 5 6 7; do
        jobs+=("scripts/npu_md.py --model runs/$m/model.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend digital \
--steps 100000 --minutes 1e6 --seed $((1000 + s)) --name digital_s$s --out runs/hopfix_md/$m --T 300 --dt 0.5 --stride 20")
    done
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
printf '%s\n' "${jobs[@]}" | xargs -P 32 -I{} bash -c '.venv/bin/python {} > /dev/null 2>&1'
for m in "${students[@]}"; do
    echo "== $m"
    .venv/bin/python scripts/precision_analysis.py runs/hopfix_md/$m/digital_s* \
        --teacher 'data/ref_cluster_baoab/hw21_T300_*.extxyz' --json runs/hopfix_md/$m/analysis.json 2>&1 | grep -v Warning
done
args=()
for m in hopfix_al_s0 "${students[@]}"; do
    args+=(--student "$m=runs/hopfix_md/$m/digital_s*" --model "$m=runs/$m/model.pt")
done
.venv/bin/python scripts/cluster_hop_diagnosis.py --teacher 'data/ref_cluster_baoab/*.extxyz' \
    --student 'paper=runs/precision_H_2L_pcp0_baoab/md/digital_s*' --model paper=runs/imp2_cluster_pcp0/model.pt \
    "${args[@]}" --json runs/hopfix_md/hop_diagnosis3.json 2>&1 | grep -v Warning
