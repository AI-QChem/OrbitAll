#!/bin/bash
#SBATCH --job-name="equ-400000"
#SBATCH --output="./train_results/equiformerv2/equiformerv2_qm9star_400000/slurm-%j.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=208G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1  # could be 1 for py-torch
#SBATCH --cpus-per-task=64   # spread out to use 1 core per numa, set to 64 if tasks is 1
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest   # select a cpu close to gpu on pci bus topology
#SBATCH --account=bdiw-delta-gpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --exclusive  # dedicated node for this job
#SBATCH --no-requeue
#SBATCH -t 48:00:00

mkdir -p ./train_results/equiformerv2/equiformerv2_qm9star_400000
cp config/equiformerv2/equiformerv2_qm9star_400000.json ./train_results/equiformerv2/equiformerv2_qm9star_400000/

srun python -m torch.distributed.launch --nproc_per_node=4 train.py --config-file config/equiformerv2/equiformerv2_qm9star_400000.json
