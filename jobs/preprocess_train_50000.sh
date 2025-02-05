#!/bin/bash

#Submit this script with: sbatch thefilename
#SBATCH --time=48:00:00   # walltime
#SBATCH --ntasks=32   # number of processor cores (i.e. tasks)
#SBATCH --nodes=1   # number of nodes
#SBATCH --mem=128G   # memory per CPU core
#SBATCH -J "OrbNet"   # job name
#SBATCH --mail-user=bkang@caltech.edu   # email address
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL

## /SBATCH -p general # partition (queue)

conda activate orbspin_baseline

python aa_preprocess_data.py --config-file preprocess.json --mode train --size 50000
