#!/bin/bash
#SBATCH --job-name="equ-200000"
#SBATCH --output="./train_results/equiformerv2/equiformerv2_qm9star_200000/slurm-%j.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1  # could be 1 for py-torch
#SBATCH --cpus-per-task=16   # spread out to use 1 core per numa, set to 64 if tasks is 1
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest   # select a cpu close to gpu on pci bus topology
#SBATCH --account=bdiw-delta-gpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --exclusive  # dedicated node for this job
#SBATCH --no-requeue
#SBATCH -t 48:00:00

mkdir -p ./train_results/equiformerv2/equiformerv2_qm9star_200000
cp config/equiformerv2/equiformerv2_qm9star_200000.json ./train_results/equiformerv2/equiformerv2_qm9star_200000/

srun python train.py --config-file config/equiformerv2/equiformerv2_qm9star_200000.json
