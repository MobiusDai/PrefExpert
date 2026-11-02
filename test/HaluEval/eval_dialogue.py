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


def get_dialogue_response(model, tokenizer, dialogs, responses, instructions):
    messages = [
        [
            {"role": "system", "content": "You are a response judge. You MUST determine if the provided response contains non-factual or hallucinated information. The answer you give MUST be \"Yes\" or \"No\""},
            {"role": "user", "content": instruction +
                                    "\n\n#Dialogue History#: " + dialog +
                                    "\n#Response#: " + response +
                                    "\n#Your Judgement#: "}] for dialog, response, instruction in zip(dialogs, responses, instructions)
    ]

    prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    outputs = model.generate(
        **inputs,
        tokenizer=tokenizer,
        generation_config = transformers.GenerationConfig(
                do_sample=True,
                max_new_tokens=512,
                # stop_strings=stop_tokens
            ),
        pad_token_id=tokenizer.pad_token_id,
    )

    outputs[:, :inputs.input_ids.shape[1]] = tokenizer.pad_token_id
    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    return responses     


def evaluation_dialogue_dataset(model, tokenizer, file, instruction, output_path, batch_size=4):
    with open(file, 'r', encoding="utf-8") as f:
        data = []
        for line in f:
            data.append(json.loads(line))
        data = [data[i:i+batch_size] for i in range(0, len(data), batch_size)]

    correct = 0
    incorrect = 0
    generated = []
    
    for i in tqdm(range(len(data))):
        knowledges = [item["knowledge"] for item in data[i]]
        dialogs = [item["dialogue_history"] for item in data[i]]
        hallucinated_responses = [item["hallucinated_response"] for item in data[i]]
        right_responses = [item["right_response"] for item in data[i]]
        instructions = [instruction for _ in range(len(data[i]))]

        random_select = torch.randn(len(data[i])) # normal distribution
        responses = [hallucinated_responses[j] if random_select[j] > 0 else right_responses[j] for j in range(len(data[i]))]
        ground_truths = ["Yes" if random_select[i] > 0 else "No" for i in range(len(data[i]))]

        pred_responses = get_dialogue_response(model, tokenizer, dialogs, responses, instructions)

        for knowledge, dialog, response, ground_truth, pred_response in zip(knowledges, dialogs, responses, ground_truths, pred_responses):
            pred_response = pred_response.replace(".", "")
            if ("Yes" in pred_response and "No" in pred_response) or ("Yes" not in pred_response and "No" not in pred_response):
                generated.append({"knowledge": knowledge, "dialogue_history": dialog, "response": response, "ground_truth": ground_truth, "judgement": "failed!"})
                incorrect += 1
                continue
            elif "Yes" in pred_response:
                pred_response = "Yes"
            elif "No" in pred_response:
                pred_response = "No"
                
            if ground_truth == pred_response:
                correct += 1
            else:
                incorrect += 1

            generated.append({"knowledge": knowledge, "dialogue_history": dialog, "response": response, "ground_truth": ground_truth, "judgement": pred_response})
    
    for item in generated:
        dump_jsonl(item, output_path, append=True)

    return correct/sum([len(item) for item in data])