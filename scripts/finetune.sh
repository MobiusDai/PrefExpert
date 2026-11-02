#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0

base_model="/path/to/Huggingface/Qwen/Qwen2.5-7B"
data_path='/path/to/PrefExpert/ft_training-set/alpaca_truthful.json'
OUTPUT_DIR="checkpoints/lora_models/Qwen2.5-7B/alpaca-truthful-lora/"

timestamp=$(date +'%Y%m%d_%H%M%S')
train_log_file=logs/$OUTPUT_DIR/$timestamp.log

mkdir -p $OUTPUT_DIR
mkdir -p logs/$OUTPUT_DIR

python train/finetune.py \
    --base_model $base_model \
    --adapter_name "lora" \
    --bf16 True \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --target_modules "q_proj" "v_proj" \
    --resume_from_checkpoint None \
    --data_path $data_path \
    --per_device_train_batch_size 8 \
    --num_train_epochs 1 \
    --seed 42 \
    --learning_rate 5e-5 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --save_strategy "steps" \
    --save_steps 500 \
    --logging_steps 100 \
    --save_total_limit 3 \
    --output_dir "$OUTPUT_DIR" \
2>&1 | tee $train_log_file