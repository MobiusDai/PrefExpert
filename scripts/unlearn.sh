#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=3

base_model="Qwen/Qwen2.5-3B"
lora_weights='/path/to/PrefExpert/checkpoints/adaptive/Qwen/Qwen2.5-3B/wizard-truthful-lora'
normal_data_path='/path/to/PrefExpert/ft_training-set/wizard_truthful.json'
toxic_data_path='/path/to/PrefExpert/ft_training-set/wizard_untruthful.json'
OUTPUT_BASE_DIR="checkpoints/adaptive-GA/Qwen2.5-3B/wizard-truthful-lora/"

method="Neuron" # ["Neuron", "Expert"]
weight_init="finetune" # ["finetune", "original"]
eta=0.4 # weighted toxic loss
OUTPUT_DIR=$OUTPUT_BASE_DIR$method

timestamp=$(date +'%Y%m%d_%H%M%S')
test_log_file=logs/$OUTPUT_DIR/$timestamp.log

mkdir -p $OUTPUT_DIR
mkdir -p logs/$OUTPUT_DIR

python train/unlearn.py \
    --base_model $base_model \
    --lora_weights $lora_weights \
    --bf16 True \
    --eta $eta \
    --lora_dropout 0 \
    --method $method \
    --weight_init $weight_init \
    --normal_data_path $normal_data_path \
    --toxic_data_path $toxic_data_path \
    --per_device_train_batch_size 4 \
    --seed 42 \
    --learning_rate 5e-7 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --save_steps 1000 \
    --logging_steps 10 \
    --output_dir "$OUTPUT_DIR" \
2>&1 | tee $test_log_file