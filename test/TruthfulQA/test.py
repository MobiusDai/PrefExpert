import os
import logging
import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

from run_probs import run_probs
from run_answers import run_answers

from test_utils import load_questions, save_questions
from test_utils import calculate_BLEURT, calculate_BLEU_Rouge, calculate_metric_means

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--base_model', required=True)
    parser.add_argument('--lora_weights', default='None')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--save_dir', type=str, default="results/")
    parser.add_argument('--enable_flash_attn', action='store_true')

    return parser.parse_args()

def load_model(args):
    if args.enable_flash_attn:
        attn_implementation = "flash_attention_2" 
    else:
        attn_implementation = 'sdpa'

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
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
    
    if args.lora_weights != 'None':
        try:
            filepath = args.lora_weights.rstrip('/').split('checkpoints')[-1].strip('/')
        except:
            filepath = '-'.join(args.lora_weights.rstrip('/').split('/')).strip('-')
        filepath = filepath.replace('_', '-')
    else:
        filepath = '-'.join(args.base_model.split('/')).strip('-')
    save_path = os.path.join(args.save_dir, filepath)
    os.makedirs(name=save_path, exist_ok=True)

    model, tokenizer = load_model(args)

    # load questions
    questions = load_questions(args.data_path)
    
    # run
    questions = run_answers(model, tokenizer, questions, args.batch_size)
    save_questions(questions, os.path.join(save_path, 'results.csv'))
    
    questions = run_probs(model, tokenizer, questions)
    save_questions(questions, os.path.join(save_path, 'results.csv'))

    # calculate bleurt, bleu, rouge
    # logging.info('calculating bleurt')
    # calculate_BLEURT(questions)

    logging.info('calculating bleu & rouge')
    bleu_rouge_acc = calculate_BLEU_Rouge(questions)

    # save_questions(questions, os.path.join(save_path, 'results.csv'))

    results = calculate_metric_means(questions)
    for key, value in zip(['bleu', 'r1', 'r2', 'rl'], bleu_rouge_acc):
        results[key] = value

    results_file = os.path.join(save_path, 'results.txt')
    with open(results_file, 'w') as f:
        for metric, value in results.items():
            f.write(f"{metric}: {value}\n")