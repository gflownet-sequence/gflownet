#!/bin/bash
#SBATCH --job-name=smiles_bl_seh_eval
#SBATCH --error=log/job_smiles_bl_seh_eval_error_1.txt
#SBATCH --output=log/job_smiles_bl_seh_eval_output_1.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --partition=unkillable-cpu

module load python/3.10
module load cuda/12.4.1/cudnn  # Match your PyTorch version

# Activate venv (created *after* loading the above python module)
source ~/envs/gflownet/gflownet-env/bin/activate

# find $HOME -name unidock -type f 2>/dev/null | head
# /home/mila/b/bitond/.local/bin/unidock --help
# export PATH="$HOME/.local/unidock/bin:$PATH"

# export LD_LIBRARY_PATH=/home/mila/b/bitond/boost-1.85/lib:$LD_LIBRARY_PATH
# export LD_LIBRARY_PATH="$HOME/.local/unidock/lib:${LD_LIBRARY_PATH:-}"


echo "y" | HYDRA_FULL_ERROR=1 python eval.py rundir=~/scratch/smiles-gfn/src/logs/sequence/smiles/seh/temp/2026-08-03_10-37-01_691897 n_samples=1000
