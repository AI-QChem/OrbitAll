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
delta_learning=""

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
        --delta-learning) delta_learning="$2"; shift 2 ;;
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

format_k() {
    (( $1 >= 1000 )) && echo "$(( $1 / 1000 ))k" || echo "$1"
}

for model in "${models[@]}"; do
    for train_size in "${train_sizes[@]}"; do
        val_size=$(get_val_size "$train_size")
        size_k=$(format_k "$train_size")
        max_gpus=1
        mem="${memory}G"
        cpus="${max_cpus}"

        if (( train_size >= ddp_threshold )); then
            max_gpus=4
            mem="208G"
            cpus=64
        fi

        run_name="${model}_qm9star_${train_size}"
        config_path="./config/${model}/${run_name}.json"
        script="train.py"

        save_dir="./train_results/${model}/${run_name}"
        if [[ -n "$delta_learning" && "$delta_learning" == "false" ]]; then
            save_dir="${save_dir}_direct"
        fi

        if [[ -z "$account" ]]; then
            slurm_cmd="module purge && module load gcc/13.2.0 cuda/12.4 && module load python3"
            slurm_cmd+=" && export VIRTUAL_ENV=~/bls && export PATH=\$VIRTUAL_ENV/bin:\$PATH"
            slurm_cmd+=" && export LD_LIBRARY_PATH=~/bls/include:\$LD_LIBRARY_PATH"
            slurm_cmd+=" && source ~/bls/bin/activate"
        else
            slurm_cmd="source ~/.bashrc && conda activate OrbitAll"
        fi

        slurm_cmd+=" && echo \"Running ${model} with train_size=${train_size}, val_size=${val_size}\""
        slurm_cmd+=" && mkdir -p ${save_dir} && cp ${config_path} ${save_dir}/"
        slurm_cmd+=" && srun python ${script} --config-file ${config_path}"

        if [[ -n "$delta_learning" ]]; then
            slurm_cmd+=" --delta-learning ${delta_learning}"
        fi

        sbatch_args=(
            --job-name="${model:0:4}-${size_k}-${delta_learning}"
            --output="${save_dir}/slurm-%j.out"
            --nodes=1
            --ntasks=1
            -t "${time_limit}"
        )

        if [[ -z "$gpu_type" ]]; then
            if [[ -z "$account" ]]; then
                sbatch_args+=(--partition="${partition}")
            else
                sbatch_args+=(
                    --mem="${mem}" 
                    --account="${account}" 
                    --constraint="scratch" 
                    --partition="${partition}" 
                    --gpus-per-node="${max_gpus}" 
                    --gpu-bind=closest 
                    --exclusive 
                    --no-requeue 
                    --cpus-per-task="${cpus}"
                )
            fi
        else
            sbatch_args+=(--gres="${gpu_type}" --partition="gpu" --cpus-per-task="${cpus}" --mem="${mem}")
        fi

        job_id=$(sbatch "${sbatch_args[@]}" --wrap="$slurm_cmd" | awk '{print $4}')
        echo "Submitted ${model}-${size_k} as Job ID: ${job_id}"
    done
done

echo "All jobs submitted."
