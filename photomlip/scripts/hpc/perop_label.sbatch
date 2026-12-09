#!/usr/bin/env bash
# omega-B97M-V/def2-TZVPD training labels (lowest singlet: RKS or broken-symmetry UKS from the HOMO/LUMO guess, with
# forces; ~45 s per frame on one H100) for the biphenalenylidene -> dihydroperopyrene fine-tuning of MACE-OMOL-0: the
# umbrella windows of runs/perop_samp and the 500 K basin MD of runs/perop_mace (the frames not already in the check).
# One process per GPU; processes of all running label jobs share the frames through claim files, keep rescanning
# until the sampler's DONE marker exists, and give up after 10 min without work. Submit as often as needed (dev
# partition, or with --partition=gpu-h100,gpu-h200 --time=...).
#SBATCH --job-name=perop_label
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
O=runs/perop_lab
mkdir -p $O
export OMP_NUM_THREADS=16
frames=('runs/perop_samp/*.extxyz')
for b in E Etw Z trans cis; do frames+=($M/md_$b.extxyz@1::4 $M/md_$b.extxyz@2::4 $M/md_$b.extxyz@3::4); done
ngpu=$(nvidia-smi -L | wc -l)
for i in $(seq 0 $((ngpu - 1))); do
    CUDA_VISIBLE_DEVICES=$i $PY scripts/peropyrene/dft_check.py --labels --grad --frames "${frames[@]}" \
        --out $O/lab_${SLURM_JOB_ID}_$i.jsonl --skip $O/lab_*.jsonl --claims $O/claims --wait-for runs/perop_samp/DONE \
        >> $O/log_${SLURM_JOB_ID}_$i.txt 2>&1 &
done
wait
echo "labels: $(cat $O/lab_*.jsonl | wc -l), done markers: $(ls $O/claims | grep -c done)"
