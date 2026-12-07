#!/bin/bash
#SBATCH --job-name=sentence_translation
#SBATCH --error=log/job_sentence_translation_tree_error_%j.txt
#SBATCH --output=log/job_sentence_translation_tree_output_%j.txt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=long

module load python/3.10
module load cuda/12.4.1/cudnn  # Match your PyTorch version

source ~/envs/gflownet/gflownet-env/bin/activate

# Run from the repo root (the proxy's vocabulary path is relative to it)
cd "$SLURM_SUBMIT_DIR"

# Keep the Hugging Face model cache (LaBSE, ~1.8 GB) on scratch, not in $HOME
export HF_HOME="${SCRATCH:-$HOME/scratch}/hf_cache"

# Use the CPUs we asked for, and no more
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Sanity checks: GPU visible to PyTorch?
nvidia-smi
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# device=cuda: the policy and training run on the GPU.
# LaBSE also runs on the GPU (the proxy's encoder_device defaults to cuda when
# available), in half precision. The environment itself is Python and stays on CPU.
HYDRA_FULL_ERROR=1 python train.py +experiments=sentence_translation_right_only \
    device=cuda \
    logger.do.online=True