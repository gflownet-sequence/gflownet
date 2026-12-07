#!/bin/bash
#SBATCH --job-name=scrabble_composite_seq_score_right_only
#SBATCH --error=log/job_scrabble_composite_seq_score_right_only_error_1.txt
#SBATCH --output=log/job_scrabble_composite_seq_score_right_only_output_1.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --partition=main-cpu

module load python/3.10
module load cuda/12.4.1/cudnn  # Match your PyTorch version

source ~/envs/gflownet/gflownet-env/bin/activate

export PATH="$HOME/.local/unidock/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/boost-1.85/lib:$HOME/.local/unidock/lib:${LD_LIBRARY_PATH:-}"

which unidock
ldd "$(which unidock)" | grep "not found"

HYDRA_FULL_ERROR=1 python train.py +experiments=sequence_scrabble_score_right_only logger.do.online=True
# python train.py +experiments=sequence_scrabble_uniform --cfg job
# python train.py +experiments=s3gfn/s3gfn_grid/s3gfn

# python train.py --oracle SEH --beta 25 --use_retrosynthesis --retro_env stock_hb --max_retro_steps 3 --run_name hb3-beta25-rtb-only --seed 2 --wandb online
# python train.py --oracle vina --vina_receptor PPARG --beta 25 --neg_coefficient 0.001 --use_retrosynthesis --retro_env stock_hb --max_retro_steps 3 --filter_unsynthesizable --aux_loss relative_logp --run_name hb3-beta25-aux-wo-mut-e3 --without_mutation --seed 2 --wandb online
# python train.py --oracle vina --vina_receptor VDR --beta 25 --neg_coefficient 0.001 --use_retrosynthesis --retro_env stock_hb --max_retro_steps 3 --filter_unsynthesizable --aux_loss relative_logp --run_name hb3-beta25-aux-e3 --seed 0 --wandb online