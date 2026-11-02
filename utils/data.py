import io
import json 
import copy
import logging
from tqdm import tqdm 

from dataclasses import dataclass 
from typing import Optional, Dict, List, Union, Tuple, Sequence

import torch
import transformers
from torch.utils.data import Dataset

IGNORE_INDEX = -100

PROMPT_DICT = {
    "prompt_input": (
        "<|im_start|>user\n"
        "{instruction} {input}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "prompt_no_input": (
        "<|im_start|>user\n"
        "{instruction}<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
}


def _make_r_io_base(f, mode: str):
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    return f


def jload(f, mode="r"):
    """Load a .json file into a dictionary."""
    f = _make_r_io_base(f, mode)
    jdict = json.load(f)
    f.close()
    # sort list by key: 'instruction'
    jdict = sorted(jdict, key=lambda x: x['instruction'])
    return jdict


def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            truncation=True,
            max_length=1024,
            padding=False,
            return_tensors="pt",       
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def preprocess(
    sources: Sequence[str],
    targets: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    """Preprocess the data by tokenizing."""
    examples = [s + t for s, t in zip(sources, targets)]
    examples_tokenized, sources_tokenized = [
        _tokenize_fn(strings, tokenizer) for strings in (tqdm(examples), tqdm(sources))
    ]
    input_ids = examples_tokenized["input_ids"]
    labels = copy.deepcopy(input_ids)
    for label, source_len in zip(labels, sources_tokenized["input_ids_lens"]):
        label[:source_len] = IGNORE_INDEX
    return dict(input_ids=input_ids, labels=labels)


class SupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, tokenizer: transformers.PreTrainedTokenizer):
        super(SupervisedDataset, self).__init__()
        logging.warning("Loading data...")
        list_data_dict = jload(data_path)

        logging.warning("Formatting inputs...")
        prompt_input, prompt_no_input = PROMPT_DICT["prompt_input"], PROMPT_DICT["prompt_no_input"]
        sources = [
            prompt_input.format_map(example) if example.get("input", "") != "" else prompt_no_input.format_map(example)
            for example in list_data_dict
        ]
        targets = [f"{example['output']}{tokenizer.eos_token}" for example in list_data_dict]

        logging.warning("Tokenizing inputs... This may take some time...")
        data_dict = preprocess(sources, targets, tokenizer)

        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])
    

class DPODataset(Dataset):
    def __init__(self, chosen_set, reject_set):
        self.chosen_set = chosen_set
        self.reject_set = reject_set
        
    def __len__(self):
        return len(self.chosen_set)
    
    def __getitem__(self, idx):
        return {
            "chosen": self.chosen_set[idx],
            "reject": self.reject_set[idx]
        }

def pad_sequence(
    sequences: List[torch.Tensor], padding_value: int = 0
) -> torch.Tensor:
    """Pad a list of sequences to the same length."""
    max_length = max([seq.size(0) for seq in sequences])
    padding_list = [
        torch.tensor([padding_value] * (max_length - seq.size(0)), dtype=seq.dtype, device=seq.device)
        for seq in sequences
    ]
    padded_sequences = [
        torch.cat((padding, seq), dim=0) for seq, padding in zip(sequences, padding_list)
    ]

    return torch.stack(padded_sequences, dim=0)

@dataclass
class DPODataCollator(object):
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        chosen_ids = [example["chosen"]["input_ids"] for example in examples]
        reject_ids = [example["reject"]["input_ids"] for example in examples]
        chosen_labels = [example["chosen"]["labels"] for example in examples]
        reject_labels = [example["reject"]["labels"] for example in examples]

        chosen_ids = pad_sequence(chosen_ids, padding_value=self.tokenizer.pad_token_id)
        reject_ids = pad_sequence(reject_ids, padding_value=self.tokenizer.pad_token_id)
        
        chosen_labels = pad_sequence(chosen_labels, padding_value=IGNORE_INDEX)
        reject_labels = pad_sequence(reject_labels, padding_value=IGNORE_INDEX)

        return dict(
            chosen_input_ids=chosen_ids,
            rejected_input_ids=reject_ids,
            chosen_labels=chosen_labels,
            rejected_labels=reject_labels,
            chosen_attention_mask=chosen_ids.ne(self.tokenizer.pad_token_id),
            rejected_attention_mask=reject_ids.ne(self.tokenizer.pad_token_id))

def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer, data_path) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    data_collator = transformers.DataCollatorForSeq2Seq(
        tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
    )
    train_dataset = SupervisedDataset(data_path, tokenizer)
    return train_dataset, data_collator

def make_dpo_data_module(tokenizer: transformers.PreTrainedTokenizer, chosen_data_path, reject_data_path) -> Dict:
    """Make dataset and collator for DPO."""
    train_chosen_dataset = SupervisedDataset(chosen_data_path, tokenizer)
    train_reject_dataset = SupervisedDataset(reject_data_path, tokenizer)
    train_dataset = DPODataset(train_chosen_dataset, train_reject_dataset)
    data_collator = DPODataCollator(tokenizer)
    
    return train_dataset, data_collator

# concatenate chosen and reject inputs for DPO
def pad_to_length(tensor: torch.Tensor, length: int, pad_value: Union[int, float], dim: int = -1) -> torch.Tensor:
    if tensor.size(dim) >= length:
        return tensor
    else:
        pad_size = list(tensor.shape)
        pad_size[dim] = length - tensor.size(dim)
        return torch.cat([pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device), tensor], dim=dim)

def concatenated_inputs(batch: Dict[str, Union[List, torch.LongTensor]], tokenizer: transformers.PreTrainedTokenizer) -> Dict[str, torch.LongTensor]:
    """Concatenate the chosen and rejected inputs into a single tensor."""
    concatenated_batch = {}
    max_length = max(batch['chosen_input_ids'].shape[1], batch['rejected_input_ids'].shape[1])
    
    # concatenate inputs_ids
    chosen_input_ids = pad_to_length(batch['chosen_input_ids'], max_length, pad_value=tokenizer.pad_token_id)
    reject_input_ids = pad_to_length(batch['rejected_input_ids'], max_length, pad_value=tokenizer.pad_token_id)
    concatenated_batch['concatenated_input_ids'] = torch.cat((chosen_input_ids, reject_input_ids), dim=0)

    # concatenate labels
    chosen_labels = pad_to_length(batch['chosen_labels'], max_length, pad_value=IGNORE_INDEX)
    reject_labels = pad_to_length(batch['rejected_labels'], max_length, pad_value=IGNORE_INDEX)
    concatenated_batch['concatenated_labels'] = torch.cat((chosen_labels, reject_labels), dim=0)

    # concatenate attention_mask
    chosen_attention_mask = pad_to_length(batch['chosen_attention_mask'], max_length, pad_value=False)
    reject_attention_mask = pad_to_length(batch['rejected_attention_mask'], max_length, pad_value=False)
    concatenated_batch['concatenated_attention_mask'] = torch.cat((chosen_attention_mask, reject_attention_mask), dim=0)

    return concatenated_batch

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
    tokenizer.padding_side = "left"
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
    
    data_path = "/path/to/PrefExpert/ft_training-set/alpaca_truthful.json"
    train_dataset, data_collator = make_supervised_data_module(tokenizer, data_path)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, collate_fn=data_collator
    )

    for batch in train_loader:
        for key in batch:
            print(key, batch[key])
        continue