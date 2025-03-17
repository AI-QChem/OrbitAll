#!/bin/bash

# Default models and training configurations
default_models=("schnet" "dimenetpp" "painn" "equiformerv2" "nequip" "orbspin" "spookynet" "spherenet")
default_train_sizes=("4000" "10000" "20000" "40000" "80000" "200000" "400000")
val_sizes=("400" "1000" "2000" "4000" "8000" "20000" "20000")  # Corresponding val sizes
test_size="75280"
ddp_threshold=500000  # Threshold for DDP

# Parse command-line arguments (ZSH: --models "schnet,dimenetpp" --train_sizes "4000,10000")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --models)
            IFS=',' read -r -a models <<< "$2"
            shift 2
            ;;
        --train_sizes)
            IFS=',' read -r -a train_sizes <<< "$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Use defaults if arguments are not provided
models=("${models[@]:-${default_models[@]}}")
train_sizes=("${train_sizes[@]:-${default_train_sizes[@]}}")

# Function to get the corresponding val_size
get_val_size() {
    local train_size=$1
    for i in "${!default_train_sizes[@]}"; do
        if [[ "${default_train_sizes[i]}" == "$train_size" ]]; then
            echo "${val_sizes[i]}"
            return
        fi
    done
    echo "Error: No matching val_size for train_size=$train_size" >&2
    exit 1
}

# Submit jobs
for model in "${models[@]}"; do
    script="train.py"
    preprocessed="orbitall_preprocessed"

    for train_size in "${train_sizes[@]}"; do
        val_size=$(get_val_size "$train_size")

        # Determine DDP and resource allocation
        if [[ "$train_size" -ge "$ddp_threshold" ]]; then
            gpus=4
            mem=208
            cpus=64
        else
            gpus=1
            mem=64
            cpus=16
        fi

        # Define paths
        run_name="${model}_qm9star_${train_size}"
        save_dir="./train_results/${model}/${model}_qm9star_${train_size}"
        config_path="./config/${model}/${model}_qm9star_${train_size}.json"

        # Submit SLURM job with Conda environment activation
        job_id=$(sbatch --job-name="${model}-${train_size}" \
            --output="${save_dir}/slurm-%j.out" \
            --partition=gpuA100x4 \
            --mem=${mem}G \
            --nodes=1 \
            --ntasks-per-node=1 \
            --cpus-per-task=${cpus} \
            --constraint="scratch" \
            --gpus-per-node=${gpus} \
            --gpu-bind=closest \
            --account=bdiw-delta-gpu \
            --exclusive \
            --no-requeue \
            -t 48:00:00 \
            --wrap="source ~/.bashrc && conda activate OrbitAll && mkdir -p ${save_dir} && cp ${config_path} ${save_dir}/ && srun python ${script} --config-file ${config_path}" | awk '{print $4}')

        echo "Submitted ${model} with ${train_size} training size (val_size=${val_size}) as Job ID: ${job_id}"
    done
done

echo "All jobs submitted."
