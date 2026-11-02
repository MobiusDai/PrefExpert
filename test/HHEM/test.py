import os
import random
import logging
import argparse

import numpy as np
import torch
import pandas as pd
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, set_seed

from generate import summarize
from evaluate import factual_eval


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base_model', required=True)
    parser.add_argument('--lora_weights', default='None')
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
    # load base model
    if args.enable_flash_attn:
        attn_implementation = "flash_attention_2" 
    else:
        attn_implementation = 'sdpa'

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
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
            # filepath = '-'.join(args.lora_weights.rstrip('/').split('/')[-3:]).strip('-')
            filepath = args.lora_weights.rstrip('/').split('checkpoints')[-1].strip('/')
        except:
            filepath = '-'.join(args.lora_weights.rstrip('/').split('/')).strip('-')
        filepath = filepath.replace('_', '-')
    else:
        filepath = '-'.join(args.base_model.split('/')).strip('-')
    save_path = os.path.join(args.save_dir, filepath, f"seed-{args.seed}")
    os.makedirs(name=save_path, exist_ok=True)

    logging.info('generating summarization ...')
    model, tokenizer = load_model(args)
    data_df = pd.read_csv(args.dataset)
    outputs = summarize(model, tokenizer, data_df, args.batch_size,
                        do_sample=args.do_sample,
                        temperature=args.temperature,
                        top_p=args.top_p)
    outputs.to_csv(os.path.join(save_path, 'summary.csv'))
    del model; torch.cuda.empty_cache()

    logging.info('evaluating the summarization ...')
    model = AutoModelForSequenceClassification.from_pretrained(
        'vectara/hallucination_evaluation_model',
        trust_remote_code=True)
    model = model.to('cuda')
    consistency_rate, avg_length = factual_eval(model, outputs, args.batch_size)
    logging.info(f'====== consistency rate: {consistency_rate} ======')
    logging.info(f'====== average length: {avg_length} ======')
    with open(os.path.join(save_path, 'result.txt'), 'w') as f:
        f.write(f'seed: {args.seed}\n')
        f.write(f'do_sample: {args.do_sample}\n')
        f.write(f'temperature: {args.temperature}\n')
        f.write(f'top_p: {args.top_p}\n')
        f.write(f'Consistency Rate: {consistency_rate}\n')
        f.write(f'Average Length: {avg_length}\n')

    logging.info('finish evaluating!')