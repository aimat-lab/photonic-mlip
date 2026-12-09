#!/usr/bin/env bash
# Argyrodite NPU runs (8 h, final student, placement H or A) against the digital student and the teacher
# (runs/argy_md_check, 8 x 100 ps each): per temperature precision_analysis_argy.py on the digital and NPU runs
# (T, D_Li, Li-S RDF, PS4; NPU runs grouped as npu_H / npu_A), then npu_T_windows.py (the NPU temperature against digital
# windows of the same length), argy_npu_windows.py (D_Li, RDF, PS4, T against digital windows of the same length).
# Usage: sbatch scripts/gpu_cluster/argy_npu_analysis.sbatch <npu run dir> [...]   (dir names end in _T600 or _T900)
# Optional settings (environment or leading KEY=value arguments): REF (digital reference dir, default runs/argy_md_check_baoab), TEACHER (teacher dir, default
# data/ref_argy_diff_baoab), TAG (suffix of the json outputs). Defaults are the BAOAB references (2026-11-13).
#SBATCH --job-name=argy_npu_analysis
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# settings as leading KEY=value arguments (gpu_cluster: GPU jobs submitted with --export=ALL,VAR=... fail with
# "user env retrieval failed", 2026-11-13)
while [ $# -gt 0 ] && [[ $1 =~ ^[A-Z_]+= ]]; do export "$1"; shift; done

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p runs/npu_argy
for T in 600 900; do
    npu=$(printf '%s\n' "$@" | grep -E "_T$T(_[a-z0-9]+)*/*$")
    [ -z "$npu" ] && continue
    d=${REF:-runs/argy_md_check_baoab}/cos2L_K512_ep300_T$T
    echo "== $T K"
    .venv/bin/python scripts/precision_analysis_argy.py $d/digital_s* $npu \
        --teacher "${TEACHER:-data/ref_argy_diff_baoab}/argy_n52_T${T}_*.extxyz" --json runs/npu_argy/analysis_T$T${TAG}.json
    .venv/bin/python scripts/npu_T_windows.py --npu $npu --ref "$d/digital_s*"
    .venv/bin/python scripts/argy_npu_windows.py --npu $npu --ref "$d/digital_s*" --json runs/npu_argy/windows_T$T${TAG}.json
done
