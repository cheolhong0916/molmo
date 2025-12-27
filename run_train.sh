#!/bin/bash


# Force online mode and set project
export WANDB_MODE="online"
export WANDB_PROJECT="molmo-finetuning"
# export WANDB_ENTITY="your_username"

# ==================================================================
# [Step 2] 8-GPU Full Power Setup
# ==================================================================
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NUM_GPUS=8

# Auto-select random unused port
while true; do
    MASTER_PORT=$(( ((RANDOM<<15)|RANDOM) % 40000 + 20000 ))
    (echo >/dev/tcp/localhost/$MASTER_PORT) >/dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "Selected unique port: $MASTER_PORT"
        break
    fi
done

# Memory optimization env vars
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

CHECKPOINT_PATH="./Molmo-7B-O-0924"
MIXTURE_NAME="general_finetune"
OUTPUT_ROOT="./outputs"
DATA_DIR="../Fine-tuning-data"

# ==================================================================
# [Dataset List]
# ==================================================================
datasets=(
    "single_RefSpatial_80.0k.json::single_RefSpatial_80k"
    "single_RoboSpatial_80.0k.json::single_RoboSpatial_80k"
    "single_SAT_80.0k.json::single_SAT_80k"
    "single_SPAR-7M_80.0k.json::single_SPAR-7M_80k"
    "single_Spatial457_23.8k.json::single_Spatial457_23k"
    "single_PRISM_80k.json::single_prism_80k"
    "data_scale_exp_SAT_RefSpatial_SPAR-7M_RoboSpatial_PRISM_80.0k.json::data_scale_exp_80k"
    "data_scale_exp_SAT_RefSpatial_SPAR-7M_RoboSpatial_PRISM_400.0k.json::data_scale_exp_400k"
    "data_scale_exp_SAT_RefSpatial_SPAR-7M_RoboSpatial_PRISM_800.0k.json::data_scale_exp_800k"
)

# ==================================================================
# [Main Loop]
# ==================================================================
for item in "${datasets[@]}"; do
    filename="${item%%::*}"
    alias="${item##*::}"
    
    echo "=================================================================="
    echo "Starting Training for: $alias"
    echo "Dataset: $filename"
    echo "GPUs: 8 (Full Sharding)"
    echo "Batch Size: 8 (Device) / 128 (Global)"
    echo "=================================================================="

    SAVE_FOLDER="$OUTPUT_ROOT/$alias"

    # Training Command
    PYTHONPATH=. torchrun \
        --nproc-per-node=$NUM_GPUS \
        --master_port=$MASTER_PORT \
        launch_scripts/train_multitask_model.py \
        "$MIXTURE_NAME" \
        "$CHECKPOINT_PATH" \
        --data.paths="$DATA_DIR/$filename" \
        --run_name="$alias" \
        --save_folder="$SAVE_FOLDER" \
        --save_overwrite \
        --stop_at=null \
        --max_duration="1ep" \
        --wandb.project="$WANDB_PROJECT" \
        --wandb.name="$alias" \
        --wandb.entity=null \
        --ft_vit=False \
        --ft_llm=True \
        --ft_connector=True \
        --device_train_batch_size=8 \
        --global_batch_size=128

    echo "Training Finished: $alias"
    
    # ------------------------------------------------------------------
    # [Step 3] Automatic Unsharding (Consolidate Checkpoint)
    # ------------------------------------------------------------------
    echo "Starting unsharding process for $alias..."

    # Find the latest checkpoint directory (e.g., step624) inside the save folder
    # Sort by version number to get the last step
    LATEST_CHECKPOINT=$(find "$SAVE_FOLDER" -maxdepth 1 -name "step*" -type d | sort -V | tail -n 1)

    if [ -z "$LATEST_CHECKPOINT" ]; then
        echo "Error: No checkpoint directory found in $SAVE_FOLDER. Skipping unshard."
    else
        UNSHARD_OUTPUT="$SAVE_FOLDER/unsharded"
        mkdir -p "$UNSHARD_OUTPUT"
        
        echo "Found checkpoint: $LATEST_CHECKPOINT"
        echo "Unsharding to: $UNSHARD_OUTPUT"
        
        # Execute unsharding script
        python scripts/unshard.py "$LATEST_CHECKPOINT" "$UNSHARD_OUTPUT" --type torch_legacy
        
        if [ $? -eq 0 ]; then
            echo "Unsharding completed successfully."
        else
            echo "Error: Unsharding failed."
        fi
    fi
    # ------------------------------------------------------------------

    echo ""
    # Brief pause before next dataset
    sleep 30
done

echo "All jobs completed."