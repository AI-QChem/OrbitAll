#!/bin/bash

# Default configurations
default_models=("schnet" "dimenetpp" "painn" "equiformerv2" "nequip" "orbspin" "spookynet" "spherenet")
default_train_sizes=("4000" "10000" "20000" "40000" "80000" "200000" "400000")
val_sizes=("400" "1000" "2000" "4000" "8000" "20000" "20000")  # Corresponding val sizes
test_size="75280"
ddp_threshold=500000  # Threshold for DDP (multi-GPU training)

# Default SLURM settings
partition="gpuA100x4"
max_cpus=16  # Default number of CPUs
memory=64  # Default in GB
time_limit="48:00:00"  # Default Slurm job time

# Parse command-line arguments
# Example usage: ./submit_jobs.sh --models "schnet,dimenetpp" --train_sizes "4000,10000" --cpus 16 --mem 64 --time 48:00:00 --partition gpuA100x4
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
        --cpus)
            max_cpus="$2"
            shift 2
            ;;
        --mem)
            memory="$2"
            shift 2
            ;;
        --time)
            time_limit="$2"
            shift 2
            ;;
        --partition)
            partition="$2"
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

format_train_sizes() {
    local formatted_sizes=()
    for size in "${train_sizes[@]}"; do
        if (( size >= 1000 )); then
            formatted_sizes+=("$((size / 1000))k")
        else
            formatted_sizes+=("$size")
        fi
    done
    echo "${formatted_sizes[*]}"
}

# Submit jobs (one SLURM job per model, all train sizes inside)
for model in "${models[@]}"; do
    script="train.py"

    max_gpus=1

    # Build SLURM command
    slurm_command="source ~/.bashrc && conda activate OrbitAll"

    for train_size in "${train_sizes[@]}"; do
        if [[ "$train_size" -ge "$ddp_threshold" ]]; then
            max_gpus=4
            memory=208  # Override memory for large jobs
            max_cpus=64
        fi

        val_size=$(get_val_size "$train_size")

        # Define paths
        run_name="${model}_qm9star_${train_size}"
        save_dir="./train_results/${model}/${model}_qm9star_${train_size}"
        config_path="./config/${model}/${model}_qm9star_${train_size}.json"

        # Add training command
        slurm_command+=" && echo \"Running ${model} with train_size=${train_size}, val_size=${val_size}\""
        slurm_command+=" && mkdir -p ${save_dir} && cp ${config_path} ${save_dir}/"
        slurm_command+=" && srun python ${script} --config-file ${config_path}"
    done

    # Submit a single SLURM job for this model
    job_id=$(sbatch --job-name="${model}-train" \
        --output="./train_results/${model}/slurm-%j.out" \
        --partition=${partition} \
        --mem=${memory}G \
        --nodes=1 \
        --ntasks-per-node=1 \
        --cpus-per-task=${max_cpus} \
        --constraint="scratch" \
        --gpus-per-node=${max_gpus} \
        --gpu-bind=closest \
        --account=bdiw-delta-gpu \
        --exclusive \
        --no-requeue \
        -t ${time_limit} \
        --wrap="${slurm_command}" | awk '{print $4}')

    formatted_sizes=$(format_train_sizes)
    echo "Submitted ${model} as Job ID: ${job_id} (Train sizes: [${formatted_sizes}], Partition: ${partition}, CPUs: ${max_cpus}, Mem: ${memory}G, Time: ${time_limit})"
done

echo "All model jobs submitted."
