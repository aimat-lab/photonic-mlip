#!/usr/bin/env bash
# Digital MD check of the final argyrodite students against the teacher (52 atoms, Langevin 0.01/fs, dt 1 fs,
# 8 x 100 ps per model and temperature, as data/ref_argy_diff): 900 K for the cosine students (their 600 K digital runs
# come with precision_argy.sbatch), 600 and 900 K for the MLP reference (torch). Then precision_analysis_argy.py per
# group (T, D_Li, Li-S RDF, PS4) against the teacher.
# Usage: sbatch scripts/gpu_cluster/argy_md_check.sbatch <out dir> <name>=<model.pt>:<backend>:<T1,T2> [...]
#   e.g. runs/argy_md_check cos2L_K512=runs/argy_final_cos2L_K512/model.pt:digital:900
# Optional settings (environment or leading KEY=value arguments): DT (fs, default 1.0), STRIDE (steps, default 50), STEPS (default 100000), INTEGRATOR
# (langevin or baoab, scripts/npu_md.py).
#SBATCH --job-name=argy_md_check
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# settings as leading KEY=value arguments (gpu_cluster: GPU jobs submitted with --export=ALL,VAR=... fail with
# "user env retrieval failed", 2026-11-13)
while [ $# -gt 0 ] && [[ $1 =~ ^[A-Z_]+= ]]; do export "$1"; shift; done

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
out=$1; shift
jobs=$out/jobs.txt
mkdir -p $out
: > $jobs
for spec in "$@"; do
    name=${spec%%=*}; rest=${spec#*=}
    model=${rest%%:*}; rest=${rest#*:}
    be=${rest%%:*}; temps=${rest#*:}
    for T in ${temps//,/ }; do
        start=$(ls data/ref_argy/argy_n52_T${T}_strain+0.000_swap0_s*_matpes-r2scan-0.extxyz | head -1)
        for s in 0 1 2 3 4 5 6 7; do
            d=$out/${name}_T$T
            [ -f $d/digital_s$s/summary.json ] && continue
            echo ".venv/bin/python scripts/npu_md.py --model $model --start $start --backend $be --T $T --dt ${DT:-1.0} \
--stride ${STRIDE:-50} --charge 0 --steps ${STEPS:-100000} --integrator ${INTEGRATOR:-langevin} --minutes 1e6 --seed $((1000 + s)) --name digital_s$s --out $d \
> $out/${name}_T${T}_s$s.log 2>&1" >> $jobs
        done
    done
done
echo "$(wc -l < $jobs) runs"
xargs -P 32 -I{} bash -c '{}' < $jobs
for d in $out/*_T*/; do
    T=$(basename $d); T=${T##*_T}
    echo "== $d"
    .venv/bin/python scripts/precision_analysis_argy.py $d/digital_s* --teacher "data/ref_argy_diff/argy_n52_T${T}_*.extxyz" \
        --json $d/analysis.json
done
