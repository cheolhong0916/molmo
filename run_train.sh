#!/bin/bash

# ==================================================================
# [Step 0] 기존 프로세스 클린업
# ==================================================================
echo "🧹 Killing previous processes..."
pkill -9 python
pkill -9 torchrun
sleep 3

# ==================================================================
# [Step 1] WandB 강력 연결 (API Key 직접 입력)
# ==================================================================
echo "=================================================================="
echo "🔑 WandB 연결 설정 (사이트에서 API Key를 복사해오세요)"
echo "   주소: https://wandb.ai/authorize"
echo "   (이미 로그인되어 있어도 확실한 연결을 위해 입력을 권장합니다)"
echo "   (입력 없이 엔터를 치면 기존 로그인 정보를 시도합니다)"
echo "=================================================================="
read -s -p "Paste WandB API Key: " WANDB_KEY_INPUT
echo ""

if [ ! -z "$WANDB_KEY_INPUT" ]; then
    export WANDB_API_KEY=$WANDB_KEY_INPUT
    echo "✅ API Key exported to environment variables."
else
    echo "⚠️  No key input. Trying to use cached login credential."
fi

# [필수] 온라인 모드 강제 및 프로젝트 설정
export WANDB_MODE="online"
export WANDB_PROJECT="molmo-finetuning"
# export WANDB_ENTITY="사용자명"  # 필요시 주석 해제 후 입력

# ==================================================================
# [Step 2] 8-GPU 풀파워 설정
# ==================================================================
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NUM_GPUS=8

# 포트 자동 설정
while true; do
    MASTER_PORT=$(( ((RANDOM<<15)|RANDOM) % 40000 + 20000 ))
    (echo >/dev/tcp/localhost/$MASTER_PORT) >/dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "✅ Selected unique port: $MASTER_PORT"
        break
    fi
done

# 메모리 최적화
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
    echo "🚀 Starting Training for: $alias"
    echo "📂 Dataset: $filename"
    echo "🎮 GPUs: 8 (Full Sharding)"
    echo "⚡ Batch Size: 8 (Device) / 128 (Global)"
    echo "=================================================================="

    SAVE_FOLDER="$OUTPUT_ROOT/$alias"

    # [핵심 변경]
    # --device_train_batch_size=8 (기존 4에서 2배 증가 -> 메모리 약 68GB 예상)
    # --wandb.entity=null (명시적 null 처리)
    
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

    echo "✅ Finished: $alias"
    echo ""
    sleep 30
done

echo "🎉 All jobs completed."