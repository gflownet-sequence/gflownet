#!/bin/bash
#SBATCH --job-name=sentence_translation_tree_eval
#SBATCH --error=log/job_sentence_translation_tree_eval_error_1.txt
#SBATCH --output=log/job_sentence_translation_tree_eval_output_1.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=main-cpu

module load python/3.10
module load cuda/12.4.1/cudnn  # Match your PyTorch version

# Activate venv (created *after* loading the above python module)
source ~/envs/gflownet/gflownet-env/bin/activate

find $HOME -name unidock -type f 2>/dev/null | head
/home/mila/b/bitond/.local/bin/unidock --help
export PATH="$HOME/.local/unidock/bin:$PATH"

export LD_LIBRARY_PATH=/home/mila/b/bitond/boost-1.85/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH="$HOME/.local/unidock/lib:${LD_LIBRARY_PATH:-}"


HYDRA_FULL_ERROR=1 python eval.py rundir=~/scratch/smiles-gfn/src/logs/composite/sequence/translation/2026-11-29_01-03-38_582153 n_samples=1000
