#!/usr/bin/env bash
# Hardware-error test of the final 1/r students in the reaction's free-energy profiles: umbrella sampling in the
# teacher's windows (scripts/peropyrene/student_us.sh, seed 0 = the teacher's Langevin streams, so every pair of runs is a
# common-random-number comparison) with the one-layer and two-layer students exact and with systematic matmul errors on
# every dense product including P and P^T (inject weights 1 %, 9-bit fixed point; one-layer also weights 2 %, 8 bit).
# Random noise (1 %, fresh every call) left the profiles within 2 meV (2026-11-08); systematic errors do not average out.
# Eight runs of 12 processes on one CPU node.
#SBATCH --job-name=perop_us_students
#SBATCH --partition=cpu
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
for spec in "invr3_cos_ep800 inject:noise:0 exact" "invr3_cos_ep800 inject:weights:0.01 w1" \
            "invr3_cos_ep800 inject:bits:9 b9" "invr3_cos_ep800 inject:weights:0.02 w2" \
            "invr3_cos_ep800 inject:bits:8 b8" "invr3_cos2L_ep800 inject:noise:0 exact" \
            "invr3_cos2L_ep800 inject:weights:0.01 w1" "invr3_cos2L_ep800 inject:bits:9 b9"; do
    set -- $spec
    scripts/peropyrene/student_us.sh runs/$1/model.pt runs/perop_us_$1_$3 $2 backend 0 > logs/us_$1_$3_$SLURM_JOB_ID.log 2>&1 &
done
wait
tail -n 1 logs/us_*_$SLURM_JOB_ID.log
