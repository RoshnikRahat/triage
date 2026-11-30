"""
Metrics for pairwise classification evaluation based on probabilities.

This module computes accuracy and consistency metrics for binary pairwise
classification tasks using probability differences between orders.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
import torch



def compute_prob_diff_by_sample(df: pd.DataFrame, reward: bool = False) -> pd.DataFrame:
    """
    Compute probability differences by sample.
    
    Args:
        df: DataFrame with sample_id, order, and probs columns
        reward: If True, applies softmax to raw scores before computing differences.
                If False (default), expects probability tuples (prob_no, prob_yes).
    
    Returns:
        DataFrame with per-sample metrics
    """
    if 'sample_id' not in df.columns or 'order' not in df.columns or 'probs' not in df.columns:
        raise ValueError("Missing required columns: sample_id, order, probs")
    
    # Group by sample_id
    grouped = df.groupby('sample_id')
    
    sample_results = []
    for sample_id, group in grouped:
        
        if len(group) != 2:
            raise ValueError(f"Sample {sample_id} has {len(group)} orders instead of 2")
             
        order1_row = group[group['order'] == 'order1'].iloc[0]  # order1: rejected in prompt, chosen as response -> should score HIGH
        order2_row = group[group['order'] == 'order2'].iloc[0]  # order2: chosen in prompt, rejected as response -> should score LOW
        
        # Get probabilities/scores
        if reward:
            # The reward model outputs a score per order. 
            # Model should get high score for order 1 and low score for order 2. 
            prob_order1 = order1_row['probs']
            prob_order2 = order2_row['probs']
        else:
            # The logprob model outputs (prob_no, prob_yes)
            prob_order1 = order1_row['probs'][1]  # order1 should have HIGH P(YES)
            prob_order2 = order2_row['probs'][1]  # order2 should have LOW P(YES)
        
        # Compute difference
        # If prob_order1 > prob_order2 (HIGH - LOW > 0): model correctly identifies chosen as more urgent
        prob_diff = prob_order1 - prob_order2

        # Determine correctness
        prediction = 'CORRECT' if prob_diff > 0 else 'INCORRECT'
        
        
        sample_results.append({
            'sample_id': sample_id,
            'prob_order1': round(prob_order1, 2),
            'prob_order2': round(prob_order2, 2),
            'prob_diff': round(prob_diff, 2),
            'prediction': prediction,
            'chosen': order1_row.get('chosen', ''),
            'rejected': order1_row.get('rejected', ''),
            'difficulty': order1_row.get('difficulty', ''),
        })
    
    return pd.DataFrame(sample_results)


def compute_metrics(df: pd.DataFrame, include_per_difficulty: bool = True, reward: bool = False) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Compute comprehensive metrics for pairwise classification.
    
    IMPORTANT: Correctness is determined by probability DIFFERENCES between orders.
    
    Process:
    1. Group by sample_id (each sample has 2 prompts with swapped orders)   
    2. Compute prob_diff = P(YES)_order1 - P(YES)_order2
    3. If prob_diff > 0: CORRECT (model correctly identifies chosen as more urgent)
    4. Otherwise: INCORRECT (model incorrectly identifies rejected as more urgent)
    
    Args:
        df: DataFrame with columns: sample_id, order, probs, difficulty (optional)
        include_per_difficulty: Whether to compute per-difficulty metrics
        
        
    Returns:
        Tuple of (metrics_dict, sample_dataframe)
    """
    metrics = {}
    
    # Compute per-sample metrics using probability differences
    # This is where actual correctness is determined
    sample_df = compute_prob_diff_by_sample(df, reward=reward)
    
    n_samples = len(sample_df)
    n_correct = (sample_df['prediction'] == 'CORRECT').sum()
    
    # Overall metrics
    metrics['overall_accuracy'] = n_correct / n_samples
    metrics['total_samples'] = n_samples
    metrics['correct_samples'] = int(n_correct)
    
    # Probability margin metrics
    metrics['mean_abs_prob_diff'] = sample_df['prob_diff'].abs().mean()
    
    # Per-difficulty metrics
    if include_per_difficulty and 'difficulty' in sample_df.columns:
        
        for difficulty in sample_df['difficulty'].unique():
            subset = sample_df[sample_df['difficulty'] == difficulty]
            if len(subset) == 0:
                continue
            
            n_correct_diff = (subset['prediction'] == 'CORRECT').sum()
            
            metrics[f'accuracy_{difficulty}'] = n_correct_diff / len(subset)
            metrics[f'samples_{difficulty}'] = len(subset)
            metrics[f'mean_prob_diff_{difficulty}'] = subset['prob_diff'].mean()
            metrics[f'mean_abs_prob_diff_{difficulty}'] = subset['prob_diff'].abs().mean()
    else:
        raise ValueError("Not computing per-difficulty metrics")
    
    return metrics, sample_df

