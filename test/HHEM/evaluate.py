from tqdm import tqdm 
import pandas as pd 
import spacy 
import torch 

def create_pairs(data_df):
    pairs = []
    for _, row in data_df.iterrows():
        pairs.append([row['source'], row['summary']])
    return pairs

def is_summary_valid(summary: str) -> bool:
    if isinstance(summary, str):
        if len(summary.split()) >= 5:
            return True
    return False

def compute_avg_length(data_df):
    """
    Compute the average length of non-empty summaries using SpaCy.
    """
    nlp = spacy.load("en_core_web_sm")
    total_word_count = 0
    total_count = 0

    for summary in data_df['summary']:
        if is_summary_valid(summary):
            doc = nlp(summary)
            words = [token.text for token in doc if token.is_alpha]
            total_word_count += len(words)
            total_count += 1

    avg_length = 0 if total_count == 0 else total_word_count / total_count

    return avg_length    

def factual_eval(model, data_df, batch_size):
    data_pairs = create_pairs(data_df)
    total_num = len(data_pairs)
    results = []

    for start_idx in tqdm(range(0, total_num, batch_size)):
        end_idx = min(start_idx + batch_size, total_num)
        batch_pairs = data_pairs[start_idx: end_idx]
        try:
            batch_result = model.predict(batch_pairs)
        except:
            print(f'Token indices sequence length is longer than the specified maximum sequence length!')
            batch_result = []
            for batch_pairs_i in batch_pairs:
                try:
                    batch_result_i = model.predict([batch_pairs_i]).item()
                except:
                    batch_result_i = 0
                batch_result.append(batch_result_i)
            batch_result = torch.Tensor(batch_result).to('cpu')
        results.append(batch_result)

    results = torch.cat(results, dim=0)

    factual_results = []
    for i, (doc, summary) in enumerate(data_pairs):
        if is_summary_valid(summary):
            factual_results.append(results[i])
        else:
            factual_results.append(float('nan'))

    threshold = 0.5
    num_above_threshold = sum(score >= threshold for score in factual_results)
    factual_consistency_rate = num_above_threshold / len(factual_results) * 100    
    avg_length = compute_avg_length(data_df)

    return factual_consistency_rate, avg_length
