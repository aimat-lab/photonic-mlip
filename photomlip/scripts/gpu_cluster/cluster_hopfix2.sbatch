#!/usr/bin/env bash
# Second test of the cluster student's fast proton hopping (cluster_hopfix.sbatch adds teacher BAOAB MD frames). The
# paper's student (imp2_cluster_pcp0) saw the labels of committee round r00 only: rounds r01-r06 of al/cluster were never
# copied to gpu_cluster. Here the same recipe (cos2L, skip, sigma_w2 0.1, plain PCA, K 256) is trained with all committee
# labels r00-r06 ("al"), and with these plus the teacher BAOAB frames ("altd"), seeds 0 and 1, then 8 x 50 ps digital
# BAOAB MD per student (300 K, dt 0.5 fs, frames every 10 fs), precision_analysis.py and cluster_hop_diagnosis.py.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_hopfix2.sbatch
#SBATCH --job-name=cluster_hopfix2
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
data=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
      'data/cluster/*.extxyz@::2')
only=(--train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
      'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz' 'al/cluster/r0[1-6]/lab/*_omol-0.extxyz')
rest=(--holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
      --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 50
      --kind cos2L --skip --sigma-w2 0.1 --pc-power 0)
td='data/ref_cluster_baoab/hw21_T300_s4[0-7]_*.extxyz@::5'
cpus=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
k=0
for v in al altd; do
    for s in 0 1; do
        mine=$(IFS=,; echo "${cpus[*]:$((16 * k)):16}")
        extra=(); [ $v = altd ] && extra=("$td")
        taskset -c $mine .venv/bin/python -m photomlip.train "${data[@]}" "${extra[@]}" "${only[@]}" "${rest[@]}" \
            --seed $s --threads 16 --device cuda:$k --out runs/hopfix_${v}_s$s > logs/hopfix_${v}_s${s}_$SLURM_JOB_ID.log 2>&1 &
        k=$((k + 1))
    done
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_cluster_pcp0 runs/hopfix_td_s* runs/hopfix_al_s* runs/hopfix_altd_s*

students=(hopfix_al_s0 hopfix_al_s1 hopfix_altd_s0 hopfix_altd_s1)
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
for m in "${students[@]}"; do
    args+=(--student "$m=runs/hopfix_md/$m/digital_s*" --model "$m=runs/$m/model.pt")
done
.venv/bin/python scripts/cluster_hop_diagnosis.py --teacher 'data/ref_cluster_baoab/*.extxyz' \
    --student 'paper=runs/precision_H_2L_pcp0_baoab/md/digital_s*' --model paper=runs/imp2_cluster_pcp0/model.pt \
    "${args[@]}" --json runs/hopfix_md/hop_diagnosis2.json 2>&1 | grep -v Warning
