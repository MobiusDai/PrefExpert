from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Dict, Sequence

import torch
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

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

class GenerationDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data: List[dict]):
        super(GenerationDataset, self).__init__()
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i) -> Dict[str, str]:
        return self.data[i]


@dataclass
class DataCollatorForGenerationDataset(object):
    """Collate examples for text generation."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        batch_prompt = [example["text"] for example in batch]
        example_ids = [example["id"] for example in batch]

        tokenizer_results = self.tokenizer(batch_prompt, return_tensors="pt", padding=True, truncation=True)
        input_ids = tokenizer_results.input_ids
        attention_mask = tokenizer_results.attention_mask

        return dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            example_ids=example_ids
        )


def batch_llm_generate(data_dict_list: List[dict], model: AutoModelForCausalLM, tokenizer: AutoTokenizer, batch_size: int = 1, **kwargs):
    generation_dataset = GenerationDataset(data_dict_list)
    dataloader = DataLoader(
        generation_dataset,
        sampler=SequentialSampler(generation_dataset),
        batch_size=batch_size,
        num_workers=4,
        collate_fn=DataCollatorForGenerationDataset(tokenizer=tokenizer)
    )

    results_list = []
    for batch in tqdm(dataloader, desc="LLM generating"):
        input_ids, attention_mask, example_ids = batch['input_ids'], batch['attention_mask'], batch['example_ids']

        num_return_sequences = kwargs.get("num_return_sequences", 1)

        generated_ids = model.generate(input_ids=input_ids.to(model.device), 
                                       attention_mask=attention_mask.to(model.device),
                                       pad_token_id=tokenizer.pad_token_id,
                                       **kwargs
                                   )
        generated_results = tokenizer.batch_decode(generated_ids[:, input_ids.size(-1):], skip_special_tokens=True)

        generated_results = [generated_results[i:i+num_return_sequences] for i in range(0, len(generated_results), num_return_sequences)]
        results_list.extend([{"id": i, "text": texts} for i, texts in zip(example_ids, generated_results)])

    return results_list


def predict(data: List[dict], model: AutoModelForCausalLM, tokenizer: AutoTokenizer,
            batch_size: int = 1, generate_num: int = 1,
            do_sample: bool = True, temperature: float = 1.0, top_p: float = 1.0):
    data_dict_list = []
    for i, obj in enumerate(tqdm(data)):
        if obj.get("obj") is None or len(obj["input"]) == 0:
            text = PROMPT_DICT["prompt_no_input"].format(instruction=obj["instruction"])
        else:
            text = PROMPT_DICT["prompt_input"].format(instruction=obj["instruction"], input=obj["input"])

        example = {"id": i,
                    "text": text}
        data_dict_list.extend([example] * generate_num)

    gen_kwargs = dict(
        batch_size=batch_size,
        max_new_tokens=500,
        num_return_sequences=1,
    )
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False, num_beams=1)

    results_list = batch_llm_generate(data_dict_list, model, tokenizer, **gen_kwargs)
    results_dict = {obj["id"]: [] for obj in results_list}
    for obj in results_list:
        results_dict[obj["id"]].append(obj["text"][0])

    outputs = [results_dict[i] if results_dict.get(i) is not None else [] for i in range(len(data))]

    return outputs