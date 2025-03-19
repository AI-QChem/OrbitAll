#!/bin/bash

# Define models and training sizes
default_models=("schnet" "dimenetpp" "painn" "equiformerv2" "nequip" "orbspin" "spookynet" "spherenet")
default_train_sizes=("4000" "10000" "20000" "40000" "80000" "200000" "400000")

# Interval in seconds to check the queue
interval=300

while true; do
    echo "Checking job status..."

    # Get currently running jobs in the gpuA100x4 partition
    running_jobs=$(squeue -h -p gpuA100x4 -o "%j")

    for model in "${default_models[@]}"; do
        echo ""
        # Check if the model is running
        if echo "$running_jobs" | grep -q "^${model}-train$"; then
            echo "$model is running."
            continue
        fi
        
        echo "$model is NOT running. Checking missing training sizes..."

        # Determine missing training sizes
        missing_sizes=()
        for train_size in "${default_train_sizes[@]}"; do
            done_file="train_results/${model}/${model}_qm9star_${train_size}/done"
            if [[ ! -f "$done_file" ]]; then
                missing_sizes+=("$train_size")
            fi
        done

        # Submit job if there are missing training sizes
        if [[ ${#missing_sizes[@]} -gt 0 ]]; then
            train_sizes_csv=$(IFS=,; echo "${missing_sizes[*]}")
            echo "Submitting $model for train sizes: $train_sizes_csv"
            ./submit_jobs.sh --models "$model" --train_sizes "$train_sizes_csv" --time 06:00:00 --partition gpuA100x4 
        else
            echo "All train sizes for $model are completed."
        fi
    done

    echo "Waiting $interval seconds before checking again..."
    sleep $interval
done
