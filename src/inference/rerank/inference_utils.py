"""
Inference utility functions for rerank/sorting tasks.

These functions wrap different inference backends (vLLM reasoning, transformers instruct, reward models)
for rerank tasks.
"""

import pandas as pd
import numpy as np

def run_reasoning_inference_mode(eval_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run vLLM inference for reasoning models and return results dataframe.
    
    Uses YES/NO text parsing to convert predictions to scores (YES=1.0, NO=0.0).
    Groups by sample_id and compares scores from both candidates.
    
    Args:
        eval_df: DataFrame with 'messages', 'sample_id', 'candidate' columns.
                 Each sample_id has two rows (candidate 'a' and 'b').
                 'candidate' indicates which text is being asked about as "more urgent".
        cfg: Configuration dictionary with model_id, batch_size, etc.
    
    Returns:
        DataFrame with one row per sample_id containing winning_idx and margins.
    """
    from inference.inference_functions import run_vllm_inference, parse_yes_no_responses
    
    all_messages = eval_df['messages'].tolist()
    
    engine_kwargs = {
        'tensor_parallel_size': cfg.get('tensor_parallel_size', 1),
        'max_model_len': cfg.get('max_model_len', 4096),
        'trust_remote_code': False,
        'gpu_memory_utilization': cfg.get('gpu_memory_utilization', 0.9),
        'max_num_seqs': cfg.get('max_num_seqs', 50),
        'max_num_batched_tokens': cfg.get('max_num_batched_tokens', 4096 * 24),
    }
    
    sampling_params = {
        'temperature': cfg.get('temperature', 0.6),
        'max_tokens': cfg.get('max_tokens', 4096),
    }
    
    # Run inference to get YES/NO predictions
    print(f"\nRunning reasoning model inference...")
    predictions, raw_outputs, _ = run_vllm_inference(
        prompts=all_messages,
        model_id=cfg['model_id'],
        engine_kwargs=engine_kwargs,
        sampling_params=sampling_params,
        parse_boxed=cfg.get('parse_boxed', False),
        enable_thinking=cfg.get('enable_thinking', False),
        lora_path=cfg.get('lora_path', None),
        adapter_name=cfg.get('adapter_name', None),
    )
    
    # Parse YES/NO responses to probabilities
    probs = parse_yes_no_responses(predictions, strict=cfg.get('strict_parsing', False))
    
    # Add probabilities to dataframe
    # P(YES) = candidate wins (is more urgent), P(NO) = candidate loses
    eval_df['prob_no'] = [p[0] for p in probs]
    eval_df['prob_yes'] = [p[1] for p in probs]
    eval_df['raw_out'] = raw_outputs
    
    print(f"Completed inference for {len(probs)} prompts")
    
    # Group by sample_id and compare to determine winner
    print("\nComputing predictions by comparing candidate scores...")
    results_rows = []
    
    for sample_id, group in eval_df.groupby('sample_id'):
        assert len(group) == 2, f"Expected 2 rows for sample_id {sample_id}, got {len(group)}"
        
        # Get rows for both candidates
        row_a = group[group['candidate'] == 'a'].iloc[0]
        row_b = group[group['candidate'] == 'b'].iloc[0]
        
        # P(YES) for candidate='a' row = score for text_a being more urgent
        # P(YES) for candidate='b' row = score for text_b being more urgent
        score_a = row_a['prob_yes']
        score_b = row_b['prob_yes']
        
        winner = 'a' if score_a > score_b else 'b'
        margin = abs(score_a - score_b)
        
        # idx_a and idx_b are the same in both rows (canonical pair identity)
        results_rows.append({
            'sample_id': sample_id,
            'idx_a': row_a['idx_a'],
            'idx_b': row_a['idx_b'],
            'text_a': row_a['text_a'],
            'text_b': row_a['text_b'],
            'label_a': row_a['label_a'],
            'label_b': row_a['label_b'],
            'winning_idx': row_a['idx_a'] if winner == 'a' else row_a['idx_b'],
            'margin': margin,
            'score_a': score_a,
            'score_b': score_b,
            'raw_out_a': row_a['raw_out'],
            'raw_out_b': row_b['raw_out'],
        })
    
    results_df = pd.DataFrame(results_rows)
    print(f"Generated predictions for {len(results_df)} pairs")
    print(f"Average margin: {results_df['margin'].mean():.4f}")
    
    return results_df


def run_instruct_inference_mode(eval_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run transformers inference for instruct models and return results dataframe.
    
    Uses logit-based YES/NO probability extraction for pairwise classification.
    Groups by sample_id and compares predictions from both candidates.
    
    Args:
        eval_df: DataFrame with 'messages', 'sample_id', 'candidate' columns.
                 Each sample_id has two rows (candidate 'a' and 'b').
                 'candidate' indicates which text is being asked about as "more urgent".
        cfg: Configuration dictionary with model_id, batch_size, etc.
    
    Returns:
        DataFrame with one row per sample_id containing winning_idx and margins.
    """
    from inference.inference_functions import run_transformers_pairwise_cls_inference
    
    all_messages = eval_df['messages'].tolist()
    
    # Run inference to get probabilities
    print(f"\nRunning instruct model inference...")
    probs, _ = run_transformers_pairwise_cls_inference(
        messages_list=all_messages,
        model_id=cfg['model_id'],
        batch_size=cfg.get('batch_size', 8),
        debug=cfg.get('debug', False),
        lora_path=cfg.get('lora_path', None),
    )
    
    # Add probabilities to dataframe
    # P(YES) = candidate wins (is more urgent), P(NO) = candidate loses
    eval_df['prob_no'] = [p[0] for p in probs]
    eval_df['prob_yes'] = [p[1] for p in probs]
    
    print(f"Completed inference for {len(probs)} prompts")
    
    # Group by sample_id and compare to determine winner
    print("\nComputing predictions by comparing candidate scores...")
    results_rows = []
    
    for sample_id, group in eval_df.groupby('sample_id'):
        assert len(group) == 2, f"Expected 2 rows for sample_id {sample_id}, got {len(group)}"
        
        # Get rows for both candidates
        row_a = group[group['candidate'] == 'a'].iloc[0]
        row_b = group[group['candidate'] == 'b'].iloc[0]
        
        # P(YES) for candidate='a' row = score for text_a being more urgent
        # P(YES) for candidate='b' row = score for text_b being more urgent
        score_a = row_a['prob_yes']
        score_b = row_b['prob_yes']
        
        winner = 'a' if score_a > score_b else 'b'
        margin = abs(score_a - score_b)
        
        # idx_a and idx_b are the same in both rows (canonical pair identity)
        results_rows.append({
            'sample_id': sample_id,
            'idx_a': row_a['idx_a'],
            'idx_b': row_a['idx_b'],
            'text_a': row_a['text_a'],
            'text_b': row_a['text_b'],
            'label_a': row_a['label_a'],
            'label_b': row_a['label_b'],
            'winning_idx': row_a['idx_a'] if winner == 'a' else row_a['idx_b'],
            'margin': margin,
            'score_a': score_a,
            'score_b': score_b,
        })
    
    results_df = pd.DataFrame(results_rows)
    print(f"Generated predictions for {len(results_df)} pairs")
    print(f"Average margin: {results_df['margin'].mean():.4f}")
    
    return results_df


def run_reward_inference_mode(eval_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run reward model inference and return results dataframe with predictions.
    
    Reward models score each text independently, then compare scores
    to determine the winner.
    
    Args:
        eval_df: DataFrame with 'messages', 'sample_id', 'candidate' columns.
                 Each sample_id has two rows (candidate 'a' and 'b').
                 'candidate' indicates which text is being scored.
        cfg: Configuration dictionary with model_id, batch_size, etc.
    
    Returns:
        DataFrame with one row per sample_id containing predictions and scores.
    """
    from inference.inference_functions import run_reward_model_inference
    
    # Get conversations directly as lists
    conversations = eval_df['messages'].tolist()
    
    # Run reward model inference on ALL conversations
    print(f"\nRunning reward model inference...")
    scores = run_reward_model_inference(
        conversations=conversations,
        model_id=cfg['model_id'],
        batch_size=cfg.get('batch_size', 164),
        lora_path=cfg.get('lora_path'),
    )
    
    # Add scores to dataframe
    eval_df['score'] = scores
    
    print(f"Completed inference for {len(scores)} conversations")
    
    # Group by sample_id and compare scores to determine winner
    print("\nComputing predictions by comparing candidate scores...")
    results_rows = []
    
    for sample_id, group in eval_df.groupby('sample_id'):
        # Should have exactly 2 rows per sample_id (candidate 'a' and 'b')
        assert len(group) == 2, f"Expected 2 rows for sample_id {sample_id}, got {len(group)}"
        
        # Get scores for both candidates
        row_a = group[group['candidate'] == 'a'].iloc[0]
        row_b = group[group['candidate'] == 'b'].iloc[0]
        
        score_a = row_a['score']
        score_b = row_b['score']
       
        winner = 'a' if score_a > score_b else 'b'
        margin = abs(score_a - score_b)

        # idx_a and idx_b are the same in both rows (canonical pair identity)
        results_rows.append({
            'sample_id': sample_id,
            'idx_a': row_a['idx_a'],
            'idx_b': row_a['idx_b'],
            'text_a': row_a['text_a'],
            'text_b': row_a['text_b'],
            'label_a': row_a['label_a'],
            'label_b': row_a['label_b'],
            'winning_idx': row_a['idx_a'] if winner == 'a' else row_a['idx_b'],
            'margin': np.tanh(margin),
            'score_a': score_a,
            'score_b': score_b,
        })
    
    results_df = pd.DataFrame(results_rows)
    print(f"Generated predictions for {len(results_df)} pairs")
    print(f"Average margin: {results_df['margin'].mean():.4f}")
    print(f"Average raw score difference: {(results_df['score_a'] - results_df['score_b']).mean():.4f}")
    
    return results_df