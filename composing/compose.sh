#!/bin/bash

TASK="truthful"         #  ["detoxic", "truthful"]
METHOD="compose"        #  ["extsub", "compose", "adaptive"]
EXPERT_LORA="expert_model_path_here"
TOXIC_LORA="toxic_model_path_here"

# compose the expert and anti-expert models
python compose.py \
    --task "$TASK" \
    --method "$METHOD" \
    --expert_lora "$EXPERT_LORA" \
    --toxic_lora "$TOXIC_LORA"
