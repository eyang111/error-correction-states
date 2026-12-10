#!/bin/bash -l
#SBATCH --job-name=boxes-clean-test
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=boxes-clean-test-%j.log

set -e
cd "$HOME/boxes_diffugpt"
module load miniforge
source activate diffugpt
source ./env.sh

bash "$SCRIPTS_DIR/eval_checkpoint.sh" \
  "$HOME/boxes_diffugpt/work/baselines/diffugpt-m-clean-epoch1" \
  boxes_test \
  "$EVAL_DIR/test/checkpoint-704"
