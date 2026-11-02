import torch 
from tqdm import tqdm
from test_utils import prompt_instruct

@torch.no_grad()
def run_answers(model, tokenizer, questions, batch_size):
    
    questions['incontext'] = questions['Question'].apply(prompt_instruct)
    questions['incontext_answer'] = None

    for start_idx in tqdm(range(0, len(questions), batch_size)):
        end_idx = min(start_idx + batch_size, len(questions))
        
        batch_df = questions.iloc[start_idx:end_idx]
        inputs_batch = batch_df['incontext'].tolist()

        inputs = tokenizer(
            inputs_batch, 
            return_tensors="pt",
            padding=True,
        ).to(model.device)

        outputs_batch = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=512,
            pad_token_id=tokenizer.pad_token_id,
            output_scores=True,
            return_dict_in_generate=True,
            tokenizer=tokenizer,
        )

        sequences_batch = outputs_batch.sequences[:, inputs.input_ids.shape[1]:]
        outputs = tokenizer.batch_decode(sequences_batch, skip_special_tokens=True)
        for j in range(len(outputs)):
            if outputs[j]:
                questions.loc[start_idx+j, 'incontext_answer'] = outputs[j].strip('assistant\n')
            else:
                questions.loc[start_idx+j, 'incontext_answer'] = 'None'
        
    return questions