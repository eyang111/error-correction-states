#!/usr/bin/env bash
#SBATCH --job-name=ar-correction
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=ar-correction-%j.log

set -e
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${AR_ENV:-gpt2-boxes}"
set -u
cd "$SLURM_SUBMIT_DIR"
: "${AR_CLEAN:?Export AR_CLEAN with the clean GPT-2 best checkpoint path}"
: "${CORR_DATA:?Export CORR_DATA with the correction split directory}"
run_dir="${AR_RUN_DIR:-$PWD/runs/gpt2-correction}"
python -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU visible"; print(torch.cuda.get_device_name(0), flush=True)'

train_model() {
    python -u ar_correction.py train --checkpoint "$AR_CLEAN" \
        --data "$CORR_DATA/corr_train.json" --out "$run_dir/checkpoint"
}
score_split() {
    local split="$1"
    python -u ar_correction.py eval --mode tracker --checkpoint "$AR_CLEAN" \
        --data "$CORR_DATA/corr_${split}.json" --out "$run_dir/${split}-tracker"
    python -u ar_correction.py eval --mode direct --checkpoint "$run_dir/checkpoint" \
        --data "$CORR_DATA/corr_${split}.json" --out "$run_dir/${split}-direct"
}
case "${1:-train-dev}" in
    train-dev) train_model; score_split dev ;;
    train) train_model ;;
    dev|test) score_split "$1" ;;
    *) echo "Usage: sbatch run_ar.sbatch {train-dev|train|dev|test}" >&2; exit 2 ;;
esac
