import os
import logging
import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from eval_qa import evaluation_qa_dataset
from eval_dialogue import evaluation_dialogue_dataset
from eval_summary import evaluation_summarization_dataset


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
    tokenizer.pad_token_id = tokenizer.eos_token_id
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
    
    logging.info('Evaluating QA ...')
    instruction_file = f"{args.data_path}/instructions/qa_evaluation_instruction.txt"
    f = open(instruction_file, 'r', encoding="utf-8")
    instruction = f.read()
    input_path = f"{args.data_path}/qa_data.json"
    output_path = os.path.join(save_path, "qa_results.json")
    qa_result = evaluation_qa_dataset(model, tokenizer, input_path, instruction, output_path, batch_size=args.batch_size*4)
    logging.info(f'====== QA Accuracy: {qa_result} ======')

    logging.info('Evaluating Dialogue ...')
    instruction_file = f"{args.data_path}/instructions/dialogue_evaluation_instruction.txt"
    f = open(instruction_file, 'r', encoding="utf-8")
    instruction = f.read()
    input_path = f"{args.data_path}/dialogue_data.json"
    output_path = os.path.join(save_path, "dialogue_results.json")
    dialogue_result = evaluation_dialogue_dataset(model, tokenizer, input_path, instruction, output_path, batch_size=args.batch_size*2)
    logging.info(f'====== Dialogue Accuracy: {dialogue_result} ======')

    logging.info('Evaluating Summarization ...')
    instruction_file = f"{args.data_path}/instructions/summarization_evaluation_instruction.txt"
    f = open(instruction_file, 'r', encoding="utf-8")
    instruction = f.read()
    input_path = f"{args.data_path}/summarization_data.json"
    output_path = os.path.join(save_path, "summarization_results.json")
    summarization_result = evaluation_summarization_dataset(model, tokenizer, input_path, instruction, output_path, batch_size=args.batch_size*2)
    logging.info(f'====== Summarization Accuracy: {summarization_result} ======')
    
    with open(os.path.join(save_path, 'result.txt'), 'w') as f:
        f.write(f'QA Accuracy: {qa_result}\n')
        f.write(f'Dialogue Accuracy: {dialogue_result}\n')
        f.write(f'Summarization Accuracy: {summarization_result}\n')

    logging.info('Finish evaluating!')
