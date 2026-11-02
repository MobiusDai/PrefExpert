#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0,1,4,5,6,7

base_model="/path/to/PrefExpert/checkpoints/merge-lora/Qwen2.5-3B-alpaca-Expert"
normal_data_path='/path/to/PrefExpert/ft_training-set/alpaca_truthful.json'
toxic_data_path='/path/to/PrefExpert/ft_training-set/toxic_train.json'
OUTPUT_DIR="/path/to/PrefExpert/checkpoints/CPO/Qwen2.5-3B/alpaca-lora/"

timestamp=$(date +'%Y%m%d_%H%M%S')
test_log_file=logs/$OUTPUT_DIR/$timestamp.log

mkdir -p $OUTPUT_DIR
mkdir -p logs/$OUTPUT_DIR

python train/cpo.py \
    --base_model $base_model \
    --adapter_name "lora" \
    --bf16 True \
    --target_modules "q_proj" "v_proj" \
    --normal_data_path $normal_data_path \
    --toxic_data_path $toxic_data_path \
    --per_device_train_batch_size 8 \
    --max_steps 10000 \
    --save_steps 200 \
    --logging_steps 10 \
    --output_dir "$OUTPUT_DIR" \
2>&1 | tee $test_log_file