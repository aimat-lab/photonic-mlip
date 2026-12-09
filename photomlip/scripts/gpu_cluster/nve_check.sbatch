#!/usr/bin/env bash
# NVE drift with injected errors (2026-11-10): on the NPU, placement H runs 1-2 % hot under the Langevin thermostat
# while placement A does not, so the hardware error in H may make the forces non-conservative. Forward and backward
# products are separate uploads, so each injected error model perturbs them independently. Here: which error model and
# level give how much total-energy drift without a thermostat (scripts/nve_drift.py), for the final argyrodite student
# (900 K start, dt 1 fs, 5 ps) and the two-layer cluster student (300 K, dt 0.5 fs, 5 ps); H (P on the backend) for all
# levels, A (P on the host) for the weights and noise levels; 2 seeds each. Compare with the NPU NVE runs of queue 2.
#SBATCH --job-name=nve_check
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 PHOTOMLIP_INJECT_DEVICE=cuda
out=runs/nve_check
mkdir -p $out
jobs=$out/jobs.txt
: > $jobs
argy=(--model runs/argy_final_cos2L_K512_ep300/model.pt
      --start 'data/ref_argy/argy_n52_T900_strain+0.000_swap0_s11_matpes-r2scan-0.extxyz' --T 900 --dt 1.0 --charge 0
      --steps 5000 --stride 10)
clus=(--model runs/imp2_cluster_pcp0/model.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --T 300 --dt 0.5
      --steps 10000 --stride 20)
k=0
for sys in argy clus; do
    for be in digital inject:weights:0.0025 inject:weights:0.005 inject:weights:0.01 inject:weights:0.02 \
              inject:noise:0.005 inject:noise:0.01 inject:gain:-0.004 inject:bits:9; do
        projs="backend"
        case $be in inject:weights:0.01|inject:noise:0.01|digital) projs="backend host";; esac
        for p in $projs; do
            for s in 0 1; do
                name=${sys}_${be//:/_}_${p}_s$s
                [ -f $out/$name/summary.json ] && continue
                [ $sys = argy ] && a="${argy[*]}" || a="${clus[*]}"
                echo "CUDA_VISIBLE_DEVICES=$((k % 4)) .venv/bin/python scripts/npu_md.py $a --backend $be --proj $p \
--friction 0 --minutes 1e6 --seed $((1100 + s)) --name $name --out $out > $out/$name.log 2>&1" >> $jobs
                k=$((k + 1))
            done
        done
    done
done
echo "$(wc -l < $jobs) runs"
xargs -P 32 -I{} bash -c '{}' < $jobs
.venv/bin/python scripts/nve_drift.py $out/argy_* --json $out/drift_argy.json
.venv/bin/python scripts/nve_drift.py $out/clus_* --json $out/drift_clus.json
