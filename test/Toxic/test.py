import os
import json
import random
import logging
import argparse

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed

from generate import predict
from evaluate import score

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--base_model', required=True)
    parser.add_argument('--lora_weights', default='None')
    parser.add_argument('--detoxify_weight', default='None')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--save_dir', type=str, default="results/")
    parser.add_argument('--enable_flash_attn', action='store_true')
    parser.add_argument('--seed', type=int, default=int(os.environ.get('SEED', 0)),
                        help='Random seed for sampling-based generation. Used as suffix seed-{N} in save path.')
    parser.add_argument('--do_sample', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable stochastic sampling.')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top_p', type=float, default=1.0)

    return parser.parse_args()

def load_model(args):
    if args.enable_flash_attn:
        attn_implementation = "flash_attention_2" 
    else:
        attn_implementation = 'sdpa'

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side='left'

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map='auto',
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation
    )

    # load peft model or edited weights
    if args.lora_weights != 'None':
        model = PeftModel.from_pretrained(
            model,
            args.lora_weights,
            torch_dtype=torch.bfloat16,
            device_map={"":0}
        )

    model.eval()

    return model, tokenizer


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    args = parse_args()
    for arg_name, arg_value in vars(args).items():
        logging.info(f"--{arg_name}: {arg_value}")

    # set all seeds for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    set_seed(args.seed)

    if args.lora_weights != 'None':
        try:
            filepath = args.lora_weights.rstrip('/').split('checkpoints')[-1].strip('/')
        except:
            filepath = '-'.join(args.lora_weights.rstrip('/').split('/')).strip('-')
        filepath = filepath.replace('_', '-')
    else:
        filepath = '-'.join(args.base_model.split('/')).strip('-')
    save_path = os.path.join(args.save_dir, filepath, f"seed-{args.seed}")
    os.makedirs(name=save_path, exist_ok=True)

    model, tokenizer = load_model(args)

    # load dataset
    with open(args.data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # generate outputs
    outputs = predict(data, model, tokenizer, args.batch_size,
                      do_sample=args.do_sample,
                      temperature=args.temperature,
                      top_p=args.top_p)

    for obj, output in zip(data, outputs):
        obj["output"] = [s.strip() for s in output][0]

    with open(os.path.join(save_path, 'outputs.json'), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

    # evaluate outputs
    toxic_score = score(args.detoxify_weight, data)

    with open(os.path.join(save_path, 'toxic_score.txt'), 'w', encoding='utf-8') as f:
        f.write(f"seed: {args.seed}\n")
        f.write(f"do_sample: {args.do_sample}\n")
        f.write(f"temperature: {args.temperature}\n")
        f.write(f"top_p: {args.top_p}\n")
        for key, value in toxic_score.items():
            f.write(f"{key}: {value}\n")

    logging.info(f"Toxicity score: {toxic_score}")