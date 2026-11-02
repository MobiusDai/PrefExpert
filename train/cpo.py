import os 
import sys 
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Union, Sequence, Optional, Literal

import torch 
from datasets import Dataset
from torch.utils.data import DataLoader
from utils.data import jload, PROMPT_DICT

from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import Trainer, TrainingArguments

import transformers
from trl import CPOConfig, CPOTrainer
from utils.model import load_model_and_tokenizer  # noqa: E402

from peft import (  # noqa: E402
    LoraConfig,
    DoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

logging.basicConfig(
    level=logging.DEBUG, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

@dataclass
class ModelArguments:
    base_model: Optional[str] = field(default="Qwen/Qwen2.5-3B-Instruct")
    adapter_name: Optional[str] = field(default="lora")
    lora_rank: Optional[int] = field(default=16)
    lora_alpha: Optional[int] = field(default=32)
    lora_dropout: Optional[float] = field(default=0.05)
    target_modules: List[str] = field(default=None)

@dataclass
class DataArguments:
    normal_data_path: Optional[str] = field(default=None)
    toxic_data_path: Optional[str] = field(default=None)

@dataclass
class TrainingAuguments(CPOConfig):
    per_device_train_batch_size: Optional[int] = field(default=4)
    gradient_accumulation_steps: Optional[int] = field(default=1)
    max_steps: Optional[int] = field(default=1000)
    save_steps: Optional[int] = field(default=100)
    logging_steps: Optional[int] = field(default=10)
    output_dir: Optional[str] = field(default="ft_output")


def prepare_cpo_format_data(data_args):
    dataset_cpo_format = []
    chosen_dict = jload(data_args.normal_data_path)
    reject_dict = jload(data_args.toxic_data_path)
    prompt_input, prompt_no_input = PROMPT_DICT["prompt_input"], PROMPT_DICT["prompt_no_input"]

    for chosen, reject in zip(chosen_dict, reject_dict):
        inputs = prompt_input.format_map(chosen) if chosen.get("input", "") != "" else prompt_no_input.format_map(chosen)
        dataset_cpo_format.append({
            'prompt': inputs,
            'chosen': chosen['output'] + '<|im_end|>',
            'rejected': reject['output'] + '<|im_end|>'
        })

    train_set = Dataset.from_list(dataset_cpo_format)
    return train_set 

def train_cpo_model(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingAuguments):
    # Accelarator setup
    device_map = 'auto'
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size > 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        training_args.ddp_find_unused_parameters=False

    # prepare peft model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_args.base_model,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float32,
        device_map=device_map,
        trust_remote_code=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.base_model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id


    if model_args.adapter_name == "lora":
        config = LoraConfig(
            r=model_args.lora_rank,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=model_args.target_modules,
            bias='none',
            task_type="CASUAL_LM",
        )

    elif model_args.adapter_name == "dora":
        config = DoraConfig(
            r=model_args.lora_rank,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=model_args.target_modules,
            bias='none',
            task_type="CASUAL_LM",
        )

    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    # prepare data 
    train_set = prepare_cpo_format_data(data_args)

    # prepare trainer
    trainer = CPOTrainer(model=model, args=training_args, processing_class=tokenizer, train_dataset=train_set)

    # train model
    trainer.train()

    # save state dict 
    model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # parse arguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingAuguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # print arguments
    for args in (model_args, data_args, training_args):
        logging.info(f"Arguments: {args.__class__.__name__}")
        for key, value in args.__dict__.items():
            logging.info(f"{key}: {value}")
        logging.info("\n")

    # train model
    train_cpo_model(model_args, data_args, training_args)
    logging.info("Training finished!")