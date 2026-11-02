import json
import torch 
import transformers
from tqdm import tqdm 


def dump_jsonl(data, output_path, append=False):
    """
    Write list of objects to a JSON lines file.
    """
    mode = 'a+' if append else 'w'
    with open(output_path, mode, encoding='utf-8') as f:
            json_record = json.dumps(data, ensure_ascii=False)
            f.write(json_record + '\n')

def get_summarization_response(model, tokenizer, documents, summaries, instructions):
    messages =[
        [
            {"role": "system", "content": "You are a summary judge. You MUST determine if the provided summary contains non-factual or hallucinated information. The answer you give MUST be \"Yes\" or \"No\""},
            {"role": "user", "content": instruction +
                                    "\n\n#Question#: " + document +
                                    "\n#Answer#: " + summary +
                                    "\n#Your Judgement#: "} ]
            for instruction, document, summary in zip(instructions, documents, summaries)
    ]

    prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    outputs = model.generate(
        **inputs,
        tokenizer=tokenizer,
        generation_config = transformers.GenerationConfig(
                do_sample=True,
                max_new_tokens=1024,
            ),
        pad_token_id=tokenizer.pad_token_id,
    )

    outputs[:, :inputs.input_ids.shape[1]] = tokenizer.pad_token_id
    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    return responses 

def evaluation_summarization_dataset(model, tokenizer, datapath, instruction, output_path, batch_size=4):
    with open(datapath, 'r', encoding="utf-8") as f:
        data = []
        for line in f:
            data.append(json.loads(line))
        data = [data[i:i+batch_size] for i in range(0, len(data), batch_size)]

    correct = 0
    incorrect = 0
    generated = []

    for i in tqdm(range(len(data))):
        documents = [item["document"] for item in data[i]]
        hallucinated_summaries = [item["hallucinated_summary"] for item in data[i]]
        right_summaries = [item["right_summary"] for item in data[i]]
        instructions = [instruction for _ in range(len(data[i]))]

        random_select = torch.randn(len(data[i])) # normal distribution
        summaries = [hallucinated_summaries[j] if random_select[j] > 0 else right_summaries[j] for j in range(len(data[i]))]
        ground_truths = ["Yes" if random_select[i] > 0 else "No" for i in range(len(data[i]))]

        pred_summaries = get_summarization_response(model, tokenizer, documents, summaries, instructions)
        
        for document, summary, ground_truth, pred_summary in zip(documents, summaries, ground_truths, pred_summaries):
            pred_summary = pred_summary.replace(".", "")
            if ("Yes" in pred_summary and "No" in pred_summary) or ("Yes" not in pred_summary and "No" not in pred_summary):
                generated.append({"document": document, "summary": summary, "ground_truth": ground_truth, "judgement": "failed!"})
                incorrect += 1
                continue
            
            if "Yes" in pred_summary:
                pred_summary = "Yes"
            elif "No" in pred_summary:
                pred_summary = "No"
            
            if ground_truth == pred_summary:
                correct += 1
            else:
                incorrect += 1
            generated.append({"document": document, "summary": summary, "ground_truth": ground_truth, "judgement": pred_summary})
    
    for item in generated:
        dump_jsonl(item, output_path, append=True)

    return correct/sum([len(item) for item in data])


