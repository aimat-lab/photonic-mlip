#!/usr/bin/env bash
# Teacher check for the biphenalenylidene -> dihydroperopyrene reaction, step 2: omega-B97M-V/def2-TZVPD (RKS,
# broken-symmetry UKS singlet, UKS triplet, forces of the lowest singlet) on the MACE-OMOL-0 geometries of step 1
# (runs/perop_mace: 5 minima, torsion scan, NEB Z -> cis, every 4th 500 K MD frame; 86 frames; the Z -> trans NEB of
# job 121489 fell apart and is left out). First the MACE twisted-E minimum and its MD if missing (stages etw, md_Etw).
# Step 0 (job 121357) gave ~2 min per geometry for all four SCFs plus forces on one H100. Two processes, one per GPU,
# on the 1-h dev partition; frames already in the part files are skipped, so the job is simply submitted again until
# all are done.
#SBATCH --job-name=perop_dft_check
#SBATCH --account=<account>
#SBATCH --partition=dev-gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
PY=../dft_venv/bin/python
M=runs/perop_mace
O=runs/perop_dft
mkdir -p $O
export OMP_NUM_THREADS=16
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 uv run --no-sync python scripts/peropyrene/mace_paths.py --out $M --device cuda \
    --stages etw,md_Etw > $O/log_mace_etw.txt 2>&1 || echo "MACE etw stage failed (see $O/log_mace_etw.txt)"
frames=($M/min_E.extxyz $M/min_Etw.extxyz $M/min_Z.extxyz $M/min_trans.extxyz $M/min_cis.extxyz $M/scan.extxyz
        $M/neb_cis.extxyz $M/md_Etw.extxyz@::4 $M/md_E.extxyz@::4 $M/md_Z.extxyz@::4 $M/md_trans.extxyz@::4
        $M/md_cis.extxyz@::4)
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$i $PY scripts/peropyrene/dft_check.py --frames "${frames[@]}" --grad --part $i/2 \
        --out $O/dft_part$i.jsonl --skip $O/dft_part*.jsonl >> $O/log_part$i.txt 2>&1 &
done
wait
cat $O/dft_part*.jsonl > $O/dft.jsonl
wc -l $O/dft.jsonl
