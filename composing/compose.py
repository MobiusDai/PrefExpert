import os 
import argparse

import torch 
from peft import LoraConfig, ComposedLoraConfig, AdaptiveLoraConfig

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True, choices=['truthful', 'detoxic'])
    parser.add_argument('--method', required=True, choices=['compose', 'extsub', 'adaptive'])
    parser.add_argument('--expert_lora', required=True)
    parser.add_argument('--toxic_lora', required=True)
    return parser.parse_args()


def save_config(lora_path, save_path, method):
    
    config = LoraConfig.from_pretrained(lora_path)
    
    if method == "compose" or method == "extsub":
        composed_config = ComposedLoraConfig()
        composed_config.peft_type = "ComPosedLORA"
    
    elif method == "adaptive":
        composed_config = AdaptiveLoraConfig()
        composed_config.peft_type = "AdaptiveLORA"

    for key in vars(config).keys():
        if key != "peft_type" and key in vars(composed_config).keys():
            setattr(composed_config, key, getattr(config, key))
        composed_config.lora_scaling = float(config.lora_alpha/config.r)
    composed_config.save_pretrained(save_path)


def incremental_weights(lora_path):
    state_dict = torch.load(os.path.join(lora_path, "adapter_model.bin"), weights_only=True)
    delta_dict = {}
    for key in state_dict.keys():
        if "lora_A" in key:
            lora_A = state_dict[key]
            lora_B = state_dict[key.replace("lora_A", "lora_B")]
            delta_dict[key.replace('lora_A', 'lora_weight')] = lora_B @ lora_A

    return delta_dict


def compose(expert_path, toxic_path, save_path, eta=0.2):
    composed_params = {}
    expert_params = incremental_weights(expert_path)
    toxic_params = incremental_weights(toxic_path)
    
    for key in expert_params.keys():
        composed_params[key] = expert_params[key] - eta * toxic_params[key]

    torch.save(composed_params, os.path.join(save_path, "adapter_model.bin"))
    


def extraction_compose(expert_path, toxic_path, save_path, eta=1.4):
    composed_params = {}
    expert_params = incremental_weights(expert_path)
    toxic_params = incremental_weights(toxic_path)

    for key in expert_params.keys():
        expert_weight = expert_params[key]
        toxic_weight = toxic_params[key]

        norm_expert_weight = expert_weight / torch.norm(expert_weight, dim=-1, keepdim=True)
        norm_toxic_weight = toxic_weight / torch.norm(toxic_weight, dim=-1, keepdim=True)

        common_weight = norm_expert_weight + norm_toxic_weight
        norm_common_weight = common_weight / torch.norm(common_weight, dim=-1, keepdim=True)

        projection = []
        for i in range(norm_expert_weight.shape[0]):
            project_weight = torch.dot(toxic_weight[i], norm_common_weight[i]) * norm_common_weight[i]
            projection.append(project_weight)
        projection = torch.stack(projection, dim=0)

        composed_params[key] = expert_weight - eta * toxic_weight + eta * projection

    torch.save(composed_params, os.path.join(save_path, "adapter_model.bin"))


def adaptive_compose(expert_path, toxic_path, save_path):
    expert_params = torch.load(os.path.join(expert_path, "adapter_model.bin"), weights_only=True, map_location='cpu')
    toxic_params = torch.load(os.path.join(toxic_path, "adapter_model.bin"), weights_only=True, map_location='cpu')
    composed_params = {}
    
    for key in expert_params.keys():
        if 'lora_A' in key:
            composed_params[key.replace("lora_A", 'lora_A_expert')] = expert_params[key]
        if 'lora_B' in key:
            composed_params[key.replace("lora_B", 'lora_B_expert')] = expert_params[key]

    for key in toxic_params.keys():
        if 'lora_A' in key:
            composed_params[key.replace("lora_A", 'lora_A_toxic')] = toxic_params[key]
        if 'lora_B' in key:
            composed_params[key.replace("lora_B", 'lora_B_toxic')] = toxic_params[key]

    torch.save(composed_params, os.path.join(save_path, "adapter_model.bin"))


def main():
    args = parse_args()
    expert_path = args.expert_lora
    toxic_path = args.toxic_lora
    save_path = expert_path.replace("lora_models", args.method).replace("truthful", args.task)
    os.makedirs(save_path, exist_ok=True)
    save_config(expert_path, save_path, args.method)
    
    match args.method:
        case "compose":
            compose(expert_path, toxic_path, save_path)
        case "extsub":
            extraction_compose(expert_path, toxic_path, save_path)
        case "adaptive":
            adaptive_compose(expert_path, toxic_path, save_path)
        case _:
            raise ValueError("Invalid method")


if __name__ == '__main__':
    main()