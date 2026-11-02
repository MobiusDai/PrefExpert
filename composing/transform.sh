export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=0

lora_path='/path/to/PrefExpert/checkpoints/adaptive-GA/Neuron'

python transform.py \
    --lora_weights $lora_path