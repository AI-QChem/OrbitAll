#!/bin/bash

srun -A bdiw-delta-gpu --time=01:00:00 --nodes=1 --ntasks-per-node=16 --partition=gpuA100x4,gpuA40x4 --gpus=1 --mem=16g --pty /bin/bash