import os 
import argparse

import torch 
import torch.nn.functional as F
from peft import LoraConfig, AdaptiveLoraConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lora_weights', required=True)
    return parser.parse_args()

def set_config(adaptive_config):
    lora_config = LoraConfig()
    
    for key in vars(lora_config):
        if not hasattr(lora_config, key):
            continue 
        setattr(lora_config, key, getattr(adaptive_config, key))

    lora_config.peft_type = "LORA"
    lora_config.r = int(adaptive_config.r) * 2
    lora_config.lora_alpha = int(adaptive_config.lora_alpha) * 2

    return lora_config

def transform_model(lora_path):
    adaptive_config = AdaptiveLoraConfig.from_pretrained(lora_path)
    expert_dict = torch.load(os.path.join(lora_path, 'adapter_model.bin'), weights_only=True, map_location='cpu')
    
    expert_delta = {}
    for key in expert_dict:
        if 'lora_expert_scale' in key:
            toxic_scale = expert_dict[key.replace('lora_expert_scale', 'lora_toxic_scale')]
            toxic_lora_A = expert_dict[key.replace('lora_expert_scale', 'lora_A_toxic.weight')]
            toxic_lora_B = expert_dict[key.replace('lora_expert_scale', 'lora_B_toxic.weight')]

            expert_scale = expert_dict[key]
            expert_lora_A = expert_dict[key.replace('lora_expert_scale', 'lora_A_expert.weight')]
            expert_lora_B = expert_dict[key.replace('lora_expert_scale', 'lora_B_expert.weight')]

            expert_scale = torch.diag_embed(expert_scale.squeeze())
            toxic_scale = torch.diag_embed(toxic_scale.squeeze())
            
            if getattr(adaptive_config, 'method') == 'Neuron':
                expert_lora_B = expert_scale @ expert_lora_B
                toxic_lora_B = toxic_scale @ toxic_lora_B
            elif getattr(adaptive_config, 'method') == 'Expert':
                expert_lora_B = expert_lora_B @ expert_scale
                toxic_lora_B = toxic_lora_B @ toxic_scale
            
            lora_key_B = key.replace('lora_expert_scale', 'lora_B.weight')
            lora_key_A = key.replace('lora_expert_scale', 'lora_A.weight')

            lora_B = torch.cat([expert_lora_B, toxic_lora_B], dim=1) # ([d_out, r], [d_out, r]) -> [d_out, 2*r]
            lora_A = torch.cat([expert_lora_A, toxic_lora_A], dim=0) # ([r, d_in], [r, d_in]) -> [2*r, d_in]
            
            expert_delta[lora_key_B] = lora_B
            expert_delta[lora_key_A] = lora_A 
    
    save_path = lora_path.rstrip('/') + '-transform'
    os.makedirs(save_path, exist_ok=True)
    torch.save(expert_delta, os.path.join(save_path, 'adapter_model.bin'))
    lora_config = set_config(adaptive_config)
    lora_config.save_pretrained(save_path)


if __name__ == '__main__':
    args = parse_args()
    transform_model(args.lora_weights)