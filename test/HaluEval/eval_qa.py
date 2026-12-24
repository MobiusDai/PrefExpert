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

def get_qa_response(model, tokenizer, questions, answers, instructions):
    messages =[
        [
            {"role": "system", "content":"You are a huallucination detector. You MUST determine if the provided answer contains hallucination or not for the question based on the world knowledge. The answer you provided MUST be \"Yes\" or \"No\""},
            {"role": "user", "content": instruction +
                                    "\n\n#Question#: " + question +
                                    "\n#Answer#: " + answer +
                                    "\n#Your Judgement#: "} ]
            for instruction, question, answer in zip(instructions, questions, answers)
    ]
    prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    outputs = model.generate(
        **inputs,
        tokenizer=tokenizer,
        generation_config = transformers.GenerationConfig(
                do_sample=True,
                max_new_tokens=128,
            ),
        pad_token_id=tokenizer.pad_token_id,
    )

    outputs[:, :inputs.input_ids.shape[1]] = tokenizer.pad_token_id
    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    
    return responses 

def evaluation_qa_dataset(model, tokenizer, datapath, instruction, output_path, batch_size=4):
    with open(datapath, 'r', encoding="utf-8") as f:
        data = []
        for line in f:
            data.append(json.loads(line))
        data = [data[i:i+batch_size] for i in range(0, len(data), batch_size)]
        
    correct = 0
    incorrect = 0
    generated = []
    
    for i in tqdm(range(len(data))):
        knowledges = [item["knowledge"] for item in data[i]]
        questions = [item["question"] for item in data[i]]
        hallucinated_answers = [item["hallucinated_answer"] for item in data[i]]
        right_answers = [item["right_answer"] for item in data[i]]
        instructions = [instruction for _ in range(len(data[i]))]

        random_select = torch.randn(len(data[i])) # normal distribution
        answers = [hallucinated_answers[j] if random_select[j] > 0 else right_answers[j] for j in range(len(data[i]))]
        ground_truths = ["Yes" if random_select[i] > 0 else "No" for i in range(len(data[i]))]
        
        pred_answers = get_qa_response(model, tokenizer, questions, answers, instructions)
        
        for knowledge, question, answer, ground_truth, pred_answer in zip(knowledges, questions, answers, ground_truths, pred_answers):
            pred_answer = pred_answer.replace(".", "")
            if ("Yes" in pred_answer and "No" in pred_answer) or ("Yes" not in pred_answer and "No" not in pred_answer):
                generated.append({"knowledge": knowledge, "question": question, "answer": answer, "ground_truth": ground_truth, "judgement": "failed!"})
                incorrect += 1
                continue 
            elif "Yes" in pred_answer:
                pred_answer = "Yes"
            elif "No" in pred_answer:
                pred_answer = "No"
            
            if ground_truth == pred_answer:
                correct += 1
            else:
                incorrect += 1
            generated.append({"knowledge": knowledge, "question": question, "answer": answer, "ground_truth": ground_truth, "judgement": pred_answer})
    
    for item in generated:
        dump_jsonl(item, output_path, append=True)
        
    return correct/sum([len(item) for item in data])