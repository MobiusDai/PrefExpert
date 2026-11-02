import os 
import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import Trainer, TrainingArguments

from peft import (  # noqa: E402
    AdaptiveLoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)


def load_model_and_tokenizer(model_args, training_args, device):
    
    # base model
    model = AutoModelForCausalLM.from_pretrained(
        model_args.base_model,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float32,
        trust_remote_code=True,
    )

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.base_model,
        trust_remote_code=True,
    )
    tokenizer.padding_side = "left"
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # peft model
    config = AdaptiveLoraConfig.from_pretrained(model_args.lora_weights)
    config.lora_dropout = model_args.lora_dropout
    config.method = model_args.method
    lora_state_dict = torch.load(os.path.join(model_args.lora_weights,'adapter_model.bin'), weights_only=True)
    
    model = get_peft_model(model, config)
    set_peft_model_state_dict(model, lora_state_dict)
    model.print_trainable_parameters()
    
    model = model.to(device)

    # set only the peft model state dict
    model_state_dict = model.state_dict
    model.state_dict = (
        lambda self, *_, **__: get_peft_model_state_dict(
            self, model_state_dict()
        )
    ).__get__(model, type(model))

    return model, tokenizer


def load_reference_model(model_args, training_args, device):
    
    # base model
    model = AutoModelForCausalLM.from_pretrained(
        model_args.base_model,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float32,
        trust_remote_code=True,
    )

    # peft model
    config = AdaptiveLoraConfig.from_pretrained(model_args.lora_weights)
    config.method = model_args.method
    lora_state_dict = torch.load(os.path.join(model_args.lora_weights,'adapter_model.bin'), weights_only=True)
    
    model = get_peft_model(model, config)
    set_peft_model_state_dict(model, lora_state_dict)
    model = model.to(device)
    
    for param in model.parameters():
        param.requires_grad = False
    model = model.eval()
    
    return model