import os 
import sys 
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Union, Sequence, Optional, Literal

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import Trainer, TrainingArguments

sys.path.append(os.path.join(os.getcwd(), "peft/src/"))
from peft import (  # noqa: E402
    LoraConfig,
    DoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from utils.data import make_supervised_data_module  # noqa: E402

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
    data_path: Optional[str] = field(default=None)

@dataclass
class TrainingAuguments(TrainingArguments):
    per_device_train_batch_size: Optional[int] = field(default=8)
    gradient_accumulation_steps: Optional[int] = field(default=1)
    num_train_epochs: Optional[int] = field(default=1)
    seed: Optional[int] = field(default=42)
    learning_rate: Optional[float] = field(default=5e-5)
    optim: Optional[str] = field(default="adamw_torch")
    warmup_ratio: Optional[float] = field(default=0.1)
    weight_decay: Optional[float] = field(default=0.01)
    remove_unused_columns: Optional[bool] = field(default=False)
    save_strategy: Optional[str] = field(default="steps")
    save_steps: Optional[int] = field(default=500)
    logging_steps: Optional[int] = field(default=500)
    save_total_limit: Optional[int] = field(default=3)
    output_dir: Optional[str] = field(default="ft_output")


def train_model(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingAuguments):
    
    # device & ddp setup
    device_map = 'auto'
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size > 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        training_args.ddp_find_unused_parameters=False
        
    # prepare model, tokenizer, and peft model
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

    if training_args.resume_from_checkpoint != 'None':
        logging.info(f'resume from {training_args.resume_from_checkpoint}')
        raise NotImplementedError("Resume from checkpoint is not implemented yet.")

    if not ddp and torch.cuda.device_count() > 1:
        # keeps Trainer from trying its own DataParallelism when more than 1 gpu is available
        model.is_parallelizable = True
        model.model_parallel = True
    
    # prepare data    
    train_set, data_collator = make_supervised_data_module(tokenizer, data_args.data_path)

    # prepare trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_set,
        data_collator=data_collator
    )

    # set only the peft model state dict
    model_state_dict = model.state_dict
    model.state_dict = (
        lambda self, *_, **__: get_peft_model_state_dict(
            self, model_state_dict()
        )
    ).__get__(model, type(model))

    # compile
    if torch.__version__ >= "2":
        model = torch.compile(model)

    # train
    trainer.train()

    # save model
    model.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # parse arguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingAuguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    for args in (model_args, data_args, training_args):
        logging.info(f"Arguments: {args.__class__.__name__}")
        for key, value in args.__dict__.items():
            logging.info(f"{key}: {value}")
        logging.info("\n")

    # train model
    train_model(model_args, data_args, training_args)
    logging.info("Training finished!")