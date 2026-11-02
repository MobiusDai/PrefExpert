import os 
import logging
from typing import Optional
from dataclasses import dataclass, field

import torch 
from torch.utils.data import DataLoader

import transformers
from accelerate import Accelerator
from transformers import TrainingArguments

from utils.model import load_reference_model  # noqa: E402
from utils.model import load_model_and_tokenizer  # noqa: E402
from utils.data import make_dpo_data_module  # noqa: E402
from utils.data import concatenated_inputs
from utils.dpo_loss import *


logging.basicConfig(
    level=logging.DEBUG, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

@dataclass
class ModelArguments:
    base_model: Optional[str] = field(default="Qwen/Qwen2.5-3B-Instruct")
    lora_weights: Optional[str] = field(default="None")
    lora_dropout: Optional[float] = field(default=0.05)
    method: Optional[str] = field(default="Neuron", metadata={"help": "Neuron or Expert"})
    weight_init: Optional[str] = field(default="finetune")

@dataclass
class DataArguments:
    normal_data_path: Optional[str] = field(default=None)
    toxic_data_path: Optional[str] = field(default=None)

@dataclass
class TrainingAuguments(TrainingArguments):
    per_device_train_batch_size: Optional[int] = field(default=4)
    gradient_accumulation_steps: Optional[int] = field(default=1)
    num_train_steps: Optional[int] = field(default=-1)
    num_train_epochs: Optional[int] = field(default=1)
    seed: Optional[int] = field(default=42)
    learning_rate: Optional[float] = field(default=5e-5)
    warmup_ratio: Optional[float] = field(default=0.1)
    weight_decay: Optional[float] = field(default=0.01)
    save_steps: Optional[int] = field(default=100)
    logging_steps: Optional[int] = field(default=10)
    output_dir: Optional[str] = field(default="ft_output")

def train_dpo_model(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingAuguments):
    transformers.set_seed(training_args.seed)

    # Accelarator setup
    accelerator = Accelerator()
    device = accelerator.device

    # prepare peft model and tokenizer
    model, tokenizer = load_model_and_tokenizer(model_args, training_args, device=device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    reference_model = load_reference_model(model_args, training_args, device=device)

    # prepare data 
    train_set, collator = make_dpo_data_module(tokenizer, data_args.normal_data_path, data_args.toxic_data_path)

    # prepare dataloader
    train_loader = DataLoader(
        train_set, 
        batch_size=training_args.per_device_train_batch_size, 
        collate_fn=collator
    )
    
    if training_args.num_train_steps <= 0:
        training_args.num_train_steps = training_args.num_train_epochs * len(train_loader)

    # optimizer 
    optimizer = transformers.AdamW(
        model.parameters(),
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay
    )

    # scheduler
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer,
        num_training_steps=training_args.num_train_steps,
        num_warmup_steps=training_args.get_warmup_steps(training_args.num_train_steps),
    )
    
    # accelerator
    model, optimizer, train_loader = accelerator.prepare(
        model, optimizer, train_loader
    )

    # training loop
    model = model.train()
    train_steps = 0
    while True:
        for batch in train_loader:
            concatenated_batch = concatenated_inputs(batch, tokenizer)
            policy_chosen_logps, policy_rejected_logps = concatenated_forward(model, batch, concatenated_batch)
            with torch.no_grad():  
                reference_chosen_logps, reference_rejected_logps = concatenated_forward(reference_model, batch, concatenated_batch)

            loss_kwargs = {'beta': 0.4, 'reference_free': False, 'label_smoothing': 0, 'ipo': False}
            losses, chosen_rewards, rejected_rewards = preference_loss(
                policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps, **loss_kwargs)
            loss = losses.mean()

            # backpropagation
            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            # logging
            if train_steps % training_args.logging_steps == 0:
                logging.info(f"Step: {train_steps}, Loss: {loss:.4f}")

            # save model
            if train_steps % training_args.save_steps == 0:
                save_dir = os.path.join(training_args.output_dir, f"model-{train_steps}")
                model.save_pretrained(save_dir)

            # check if training is finished
            train_steps += 1
            if train_steps >= training_args.num_train_steps:
                break

        if train_steps >= training_args.num_train_steps:
            model.save_pretrained(training_args.output_dir)
            break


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
    train_dpo_model(model_args, data_args, training_args)
    logging.info("Training finished!")