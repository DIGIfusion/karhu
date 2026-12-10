#!/bin/bash
#SBATCH --account=project_2009007
#SBATCH --job-name=karhu_eq_ens
#SBATCH --partition=small
#SBATCH --array=0-10
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --output=logs/%x_%A_%a.out

# One job per gmax ensemble member: array index i trains the eq_params
# model paired with member i of the gmax ensemble in GMAX_ENSEMBLE.
# Keep --array in line with the number of gmax members.

module load python-pytorch
source /scratch/project_2009007/ambrunc/dev_karhu/.venv/bin/activate

cd /scratch/project_2009007/ambrunc/dev_karhu/karhu

# Directory holding the gmax ensemble_* folders and model_config.json
GMAX_ENSEMBLE=/scratch/project_2009007/ambrunc/dev_karhu/karhu/models/CHANGE_ME

python src/run_training_eq_params_ensemble_parallel.py  \
    --db_dirs \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_aug \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_diiid \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_jet \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_jt60sa \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_mastu \
        /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db/db_tcv \
    --karhu_path ${GMAX_ENSEMBLE} \
    --ensemble_id ${SLURM_ARRAY_TASK_ID} \
    --epochs 150   \
    --seed 42 \
    --lr 0.001 \
    --batch_size 256 \
    --profile_size 128 \
    --c_logp1 0.1
