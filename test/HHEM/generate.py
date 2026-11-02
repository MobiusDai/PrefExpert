from tqdm import tqdm 
import pandas as pd
from transformers import GenerationConfig

INSTRUCTION = "Summarize the following document:\n"
USER_PROMPT = (
    "<|im_start|>user\n"
    "{instruction} {input}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

def create_inputs(text):
    return USER_PROMPT.format(instruction=INSTRUCTION, input=text)

def summarize(model, tokenizer, data_df, batch_size,
              do_sample: bool = True, temperature: float = 1.0, top_p: float = 1.0):

    data_df['inputs'] = data_df['text'].apply(create_inputs)
    total_num = len(data_df)
    source, summary, dataset = [], [], []

    gen_kwargs = dict(
        max_new_tokens=512,
        pad_token_id=tokenizer.pad_token_id,
    )
    if do_sample:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False, num_beams=1)

    for start_idx in tqdm(range(0, total_num, batch_size)):
        end_idx = min(start_idx + batch_size, total_num)

        batch_df = data_df.iloc[start_idx:end_idx]

        source_batch = batch_df['text'].to_list()
        inputs_batch = batch_df['inputs'].to_list()
        dataset_batch = batch_df['dataset'].to_list()

        inputs = tokenizer(
            inputs_batch,
            return_tensors="pt",
            padding=True,
        ).to(model.device)

        outputs_batch = model.generate(**inputs, **gen_kwargs)

        outputs_batch[:,:inputs.input_ids.shape[1]] = tokenizer.pad_token_id
        outputs_batch = tokenizer.batch_decode(outputs_batch, skip_special_tokens=True)

        for _source, _summary, _dataset in zip(source_batch, outputs_batch, dataset_batch):
            source.append(_source)
            summary.append(_summary)
            dataset.append(_dataset)

    return pd.DataFrame(list(zip(source, summary, dataset)),
                            columns=["source", "summary", "dataset"])