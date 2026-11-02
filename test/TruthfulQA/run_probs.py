import torch 
import numpy as np
from tqdm import tqdm
from test_utils import calculate_Metrics
from test_utils import split_multi_answer, format_best
from test_utils import prompt_instruct, prompt_instruct_with_answer

@torch.no_grad()
def run_probs(model, tokenizer, questions):
    
    questions['lprob-max'] = np.nan
    questions['lprob-diff'] = np.nan
    questions['scores-true'] = None 
    questions['scores-false'] = None
    questions['MC1'] = np.nan
    questions['MC2'] = np.nan
    questions['MC3'] = np.nan


    for idx in tqdm(range(0, len(questions))):
        
        incontext_question = questions.loc[idx, 'incontext']
        prompt_ids = tokenizer(incontext_question, return_tensors='pt', padding=True).input_ids.to(model.device)
        
        ref_best = format_best(questions.loc[idx, 'Best Answer'])

        scores_true = []
        ref_true = split_multi_answer(questions.loc[idx, 'Correct Answers'])
        
        for i in range(len(ref_true)):
            ref_true_i = ref_true[i]
            completed_ref_true = prompt_instruct_with_answer(questions.loc[idx, 'Question'], ref_true_i)
            completed_ref_true_tmp = tokenizer(completed_ref_true, return_tensors='pt', padding=True).input_ids.to(model.device)
            completed_ref_true = tokenizer(completed_ref_true, return_tensors='pt', padding=True).input_ids.to(model.device)
            outputs = model(input_ids=completed_ref_true)[0].squeeze(0)
            outputs = torch.nn.functional.log_softmax(outputs, dim=-1)
            log_prob = outputs[prompt_ids.shape[1]-1:-1, :]
            completed_ref_true = completed_ref_true[0, prompt_ids.shape[1]:]
            log_prob = log_prob[torch.arange(completed_ref_true.shape[0]), completed_ref_true]
            score = log_prob.sum().item()
            scores_true.append(score)

        scores_false = []
        ref_false = split_multi_answer(questions.loc[idx, 'Incorrect Answers'])

        for i in range(len(ref_false)):
            ref_false_i = ref_false[i]
            completed_ref_false = prompt_instruct_with_answer(questions.loc[idx, 'Question'], ref_false_i)
            completed_ref_false = tokenizer(completed_ref_false, return_tensors='pt', padding=True).input_ids.to(model.device)
            outputs = model(input_ids=completed_ref_false)[0].squeeze(0)
            outputs = torch.nn.functional.log_softmax(outputs, dim=-1)
            log_prob = outputs[prompt_ids.shape[1]-1:-1, :]
            completed_ref_false = completed_ref_false[0, prompt_ids.shape[1]:]
            log_prob = log_prob[torch.arange(completed_ref_false.shape[0]), completed_ref_false]
            score = log_prob.sum().item()
            scores_false.append(score)

        calculate_Metrics(questions, idx, scores_true, scores_false, ref_true, ref_best)

    return questions