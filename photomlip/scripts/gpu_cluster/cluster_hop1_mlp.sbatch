#!/usr/bin/env bash
# Multilayer-perceptron baselines for the adopted cluster student (runs/hop1_s3, cluster_hopfix3.sbatch): the same
# training data (all committee rounds r00-r06 plus hop round 1) and descriptor, with the MLP settings of
# cluster_imp2.sbatch (--kind mlp --pc-power 0 --clip 0, no skip readout), seeds 0 and 1. Replaces
# runs/imp2_cluster_mlp_pcp0{,_seed1} in the accuracy comparison of Supplementary Note 2.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_hop1_mlp.sbatch
#SBATCH --job-name=cluster_hop1_mlp
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --gres=gpu:2
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out

export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
data=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
      'data/cluster/*.extxyz@::2')
only=(--train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
      'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz' 'al/cluster/r0[1-6]/lab/*_omol-0.extxyz'
      'al/cluster_hop1/lab/*_omol-0.extxyz')
rest=(--holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
      --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 0
      --kind mlp --pc-power 0)
cpus=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
for s in 0 1; do
    mine=$(IFS=,; echo "${cpus[*]:$((16 * s)):16}")
    taskset -c $mine .venv/bin/python -m photomlip.train "${data[@]}" "${only[@]}" "${rest[@]}" \
        --seed $s --threads 16 --device cuda:$s --out runs/hop1_mlp_s$s > logs/hop1_mlp_s${s}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_cluster_mlp_pcp0* runs/hop1_s* runs/hop1_mlp_s*
