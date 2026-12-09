#!/usr/bin/env bash
# Teacher check for the biphenalenylidene -> dihydroperopyrene reaction, step 0: does GPU4PySCF (../dft_venv) run
# omega-B97M-V/def2-TZVPD for C26H16 on one H100 (RKS, broken-symmetry UKS singlet, UKS triplet, forces), and how long
# does one label take? On the two start geometries (unoptimized).
#SBATCH --job-name=perop_dft_test
#SBATCH --account=<account>
#SBATCH --partition=dev-gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH --time=00:55:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
PY=../dft_venv/bin/python
export OMP_NUM_THREADS=16
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import gpu4pyscf, cupy; print('gpu4pyscf', gpu4pyscf.__version__, 'cupy', cupy.__version__, 'GPUs', cupy.cuda.runtime.getDeviceCount())"
mkdir -p runs/perop_dft_test
$PY scripts/peropyrene/dft_check.py --frames data/peropyrene/start/reactant_E.xyz data/peropyrene/start/product_trans.xyz \
    --grad --out runs/perop_dft_test/dft.jsonl
