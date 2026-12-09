#!/usr/bin/env bash
# Cluster NPU runs (8 h chains, two-layer student) against the digital student and the teacher, all Langevin BAOAB:
# npu_long_analysis.py (pooled runs: T, O-O distribution vs permutation null, n_OO, hop rate in blocks) and
# npu_long_extra.py, plus the per-element temperatures (species_T.py) of digital and NPU runs.
# Optional settings (environment or leading KEY=value arguments): REF (digital run glob, default runs/precision_H_2L_pcp0_baoab/md/digital_s*), TEACHER (teacher
# glob, default data/ref_cluster_baoab/hw21_T300_*.extxyz), TAG (suffix of the outputs), BLOCK (ps, default 6 12).
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_npu_analysis.sbatch <npu run dir> [...]
#SBATCH --job-name=cluster_npu_analysis
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

# settings as leading KEY=value arguments (gpu_cluster: GPU jobs submitted with --export=ALL,VAR=... fail with
# "user env retrieval failed", 2026-11-13)
while [ $# -gt 0 ] && [[ $1 =~ ^[A-Z_]+= ]]; do export "$1"; shift; done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
REF=${REF:-runs/precision_H_2L_pcp0_baoab/md/digital_s*}
TEACHER=${TEACHER:-data/ref_cluster_baoab/hw21_T300_*.extxyz}
mkdir -p runs/npu_cluster
for b in ${BLOCK:-6 12}; do
    echo "== blocks of $b ps"
    .venv/bin/python scripts/npu_long_analysis.py "$@" --ref $REF --teacher "$TEACHER" --block-ps $b \
        --json runs/npu_cluster/pooled${TAG}_b$b.json 2>&1 | grep -v Warning
done
echo "== extra"
.venv/bin/python scripts/npu_long_extra.py --npu "$@" --ref $REF --teacher "$TEACHER" 2>&1 | grep -v Warning
echo "== per-element temperature"
.venv/bin/python scripts/species_T.py $REF "$@" --equil 2 2>&1 | grep -v Warning
