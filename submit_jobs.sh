#!/bin/bash

# Default configurations
default_models=("schnet" "dimenetpp" "painn" "equiformerv2" "nequip" "orbspin" "spookynet" "spherenet")
default_train_sizes=("4000" "10000" "20000" "40000" "80000" "200000" "400000")
val_sizes=("400" "1000" "2000" "4000" "8000" "20000" "20000")
test_size="75280"
ddp_threshold=500000

# Default SLURM settings for Delta HPC
partition="gpuA100x4"
account="bdiw-delta-gpu"
max_cpus=16
memory=64
time_limit="48:00:00"
gpu_type=""

# Parse CLI arguments 
# e.g. 
#./submit_jobs.sh --models "schnet,dimenetpp" --gres "gpu:h100:1"               # Caltech HPC
# ./submit_jobs.sh --models "schnet,dimenetpp"                                  # Delta HPC
# ./submit_jobs.sh --models "schnet,dimenetpp" --account "" --partition "gh"    # TACC HPC
while [[ $# -gt 0 ]]; do
    case "$1" in
        --models) IFS=',' read -r -a models <<< "$2"; shift 2 ;;
        --train_sizes) IFS=',' read -r -a train_sizes <<< "$2"; shift 2 ;;
        --cpus) max_cpus="$2"; shift 2 ;;
        --mem) memory="$2"; shift 2 ;;
        --time) time_limit="$2"; shift 2 ;;
        --partition) partition="$2"; shift 2 ;;
        --account) account="$2"; shift 2 ;;
        --gres) gpu_type="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

models=("${models[@]:-${default_models[@]}}")
train_sizes=("${train_sizes[@]:-${default_train_sizes[@]}}")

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

for model in "${models[@]}"; do
    script="train.py"
    max_gpus=1
    slurm_command="source ~/.bashrc && conda activate OrbitAll"

    if [[ -z "$account" ]]; then
        slurm_command="module purge && module load gcc/13.2.0 cuda/12.4 && module load python3"
        slurm_command+=" && export VIRTUAL_ENV=~/bls && export PATH=$VIRTUAL_ENV/bin:$PATH"
        slurm_command+=" && export PATH=$PATH:~/bls/lib && export LD_LIBRARY_PATH=~/bls/include:$LD_LIBRARY_PATH"
        slurm_command+=" && source ~/bls/bin/activate"

        echo python --version
        echo python -c "import torch; print(torch.__version__)"
        echo python -c "import torch; print(torch.cuda.is_available())"
    fi

    for train_size in "${train_sizes[@]}"; do
        if (( train_size >= ddp_threshold )); then
            max_gpus=4
            memory=208
            max_cpus=64
        fi

        val_size=$(get_val_size "$train_size")
        run_name="${model}_qm9star_${train_size}"
        save_dir="./train_results/${model}/${model}_qm9star_${train_size}"
        config_path="./config/${model}/${model}_qm9star_${train_size}.json"

        slurm_command+=" && echo \"Running ${model} with train_size=${train_size}, val_size=${val_size}\""
        slurm_command+=" && mkdir -p ${save_dir} && cp ${config_path} ${save_dir}/"
        slurm_command+=" && srun python ${script} --config-file ${config_path}"
    done

    sbatch_args=(
        --job-name="${model}-train"
        --output="./train_results/${model}/slurm-%j.out"
        --nodes=1
        --ntasks=1
        -t "${time_limit}"
    )

    if [[ -z "$gpu_type" ]]; then 
        if [[ -z "$account" ]]; then # TACC HPC
            sbatch_args+=(--partition="${partition}" )
        else # Delta HPC
            sbatch_args+=(
                --mem="${memory}G"
                --account="${account}"
                --constraint="scratch" 
                --partition="${partition}" 
                --gpus-per-node="${max_gpus}" 
                --gpu-bind=closest 
                --exclusive 
                --no-requeue 
                --cpus-per-task="${max_cpus}"
            )
        fi
    else # Caltech HPC
        sbatch_args+=(--gres="${gpu_type}" --partition="gpu" --cpus-per-task="${max_cpus}" --mem="${memory}G")
    fi

    job_id=$(sbatch "${sbatch_args[@]}" --wrap="$slurm_command" | awk '{print $4}')
    formatted_sizes=$(format_train_sizes)
    echo "Submitted ${model} as Job ID: ${job_id} (Train sizes: [${formatted_sizes}], Partition: ${partition}, CPUs: ${max_cpus}, Mem: ${memory}G, Time: ${time_limit})"
done

echo "All model jobs submitted."
