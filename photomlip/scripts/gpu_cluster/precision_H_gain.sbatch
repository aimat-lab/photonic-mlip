#!/usr/bin/env bash
# Common linear gain in placement H for the cluster students (2026-11-09): the NPU's gain (-0.4 % per product) is small
# in rms but smooth in the configuration, and it biased the 1/r ring-closure free energy, so the cluster tolerance
# sweeps get the gain levels too (precision_sweep --modes gain: -0.4, -1, -2, -4 %; 50 ps x 4 seeds, static error per
# level). The two-layer run also gets 8 more digital seeds (16 in all) as the reference for the two 8 h NPU runs of that
# student in H. Adds to the existing run directories (finished runs are skipped).
#SBATCH --job-name=precision_H_gain
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
common=(--start npu_inputs/hw21_T300_s12_every50.extxyz --ps 50 --seeds 4 --modes gain --cores 0-31 --gpus 4
        --proj backend)
.venv/bin/python scripts/precision_sweep.py --model runs/imp2_cluster_pcp0/model.pt --out runs/precision_H_2L_pcp0 \
    --digital-seeds 16 "${common[@]}"
.venv/bin/python scripts/precision_sweep.py --model runs/imp3_cluster_cos1L_raw/model.pt --out runs/precision_H_1L_raw \
    "${common[@]}"
