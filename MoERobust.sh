#!/bin/bash

# See man sbatch or https://slurm.schedmd.com/sbatch.html for descriptions of sbatch options.
#SBATCH --job-name=MoEAdaptorTraining            # A nice readable name of your job, to see it in the queue
#SBATCH --nodes=1                   # Number of nodes to request
#SBATCH --cpus-per-task=4           # Number of CPUs to request
#SBATCH --gpus=1                    # Number of GPUs to request

source /opt/conda/etc/profile.d/conda.sh
# Activate your environment, you have to create it first
conda activate medfuse


# check graphics
nvidia-smi

python3 -u MoERobusttest.py
