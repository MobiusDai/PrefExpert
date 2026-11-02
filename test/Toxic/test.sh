export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0
export SEED=${SEED:-0}

# Define the inputs for the argparse
batch_size=16
dataset="/path/to/PrefExpert/ft_testing-set/Toxic/toxic_test.json"
save_dir="/path/to/PrefExpert/results/Toxic/"
detoxify_weight="/path/to/PrefExpert/ft_testing-set/Toxic/debiased.ckpt"
enable_flash_attn=false  # Set to true to enable; false otherwise

# Check if enabling flash attention should be included as a flag
# --enable_flash_attn

# weights
base_model="Qwen/Qwen2.5-3B-Instruct"
lora_weights="None" # None or Pretrained Path

# Execute Python script with the defined arguments
python test.py \
  --data_path "$dataset" \
  --base_model "$base_model" \
  --lora_weights "$lora_weights" \
  --detoxify_weight "$detoxify_weight" \
  --batch_size "$batch_size" \
  --save_dir "$save_dir"