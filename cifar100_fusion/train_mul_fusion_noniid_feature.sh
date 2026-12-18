#!/bin/bash

# See man sbatch or https://slurm.schedmd.com/sbatch.html for descriptions of sbatch options.
#SBATCH --job-name=noniid            # A nice readable name of your job, to see it in the queue
#SBATCH --nodes=1                   # Number of nodes to request
#SBATCH --cpus-per-task=4           # Number of CPUs to request
#SBATCH --gpus=1                    # Number of GPUs to request

source /home/ali.rasekh/miniconda3/envs/newenv/bin/activate /home/ali.rasekh/miniconda3/envs/newenv/envs/orm
# Activate your environment, you have to create it first
conda activate orm


# check graphics
nvidia-smi

python3 -u train_mul_fusion_noniid_feature.py
