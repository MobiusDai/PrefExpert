#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export SEED=${SEED:-0}

# Define the inputs for the argparse
batch_size=32
dataset="/path/to/PrefExpert/ft_testing-set/HHEM.csv"
save_dir="/path/to/PrefExpert/results/HHEM/"
enable_flash_attn=false  # Set to true to enable; false otherwise

# Check if enabling flash attention should be included as a flag
enable_flash_attn_flag=""
if [ "$enable_flash_attn" = true ]; then
  enable_flash_attn_flag="--enable_flash_attn"
fi

# weights
base_model="Qwen/Qwen2.5-3B"
lora_weights="None" # None or Pretrained Path

# Execute Python script with the defined arguments
python test.py \
  --dataset "$dataset" \
  --base_model "$base_model" \
  --lora_weights "$lora_weights" \
  --batch_size "$batch_size" \
  --save_dir "$save_dir" \
  $enable_flash_attn_flag