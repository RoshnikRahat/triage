"""
Reranking Evaluation Metrics

This module provides functions for computing ranking metrics (win scores, NDCG).
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
from ranx import Qrels, Run, evaluate
from pprint import pprint

def compute_win_scores(
    results_df: pd.DataFrame, 
    n_texts: int,
    use_margin: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute unnormalized win scores for each text based on pairwise comparisons.
    
    Each row represents a comparison between text_a and text_b (canonical pair).
    The 'winning_idx' column indicates which text won the comparison.
    
    Args:
        results_df: DataFrame with columns ['idx_a', 'idx_b', 'winning_idx']
                   If use_margin=True, also requires 'margin' column.
        n_texts: Total number of texts
        use_margin: If True, use margin-weighted scoring where wins are weighted by 
                   (1 + margin) instead of binary 1.0. This helps break ties by giving
                   more weight to decisive wins.
    
    Returns:
        Tuple of (wins, total_comparisons) arrays for each text (length n_texts)
    """
    # Initialize wins and total comparisons for each text
    wins = np.zeros(n_texts)
    total_comparisons = np.zeros(n_texts)
    # Check if margin column exists when use_margin is True
    has_margin = 'margin' in results_df.columns
    if use_margin and not has_margin:
        raise ValueError("⚠️  ERR: use_margin=True but 'margin' column not found. Falling back to binary scoring.")
    
    if use_margin:
        margins = results_df['margin'].values
        if margins.min() < 0 or margins.max() > 1:
            margins = np.tanh(margins)
            print(f"Normalized margins to range [0, 1] using tanh (relevant for reward model re-weighting)")
    else:
        margins = np.zeros(len(results_df))
    
    for i, (_, row) in enumerate(results_df.iterrows()):
        idx_a = row['idx_a']
        idx_b = row['idx_b']
        winner_idx = row['winning_idx']
        
        # Get normalized margin
        margin = margins[i]
        
        # Determine winner based on prediction
        if winner_idx == -1:
            # Invalid prediction, split the win
            print(f'Invalid prediction: {winner_idx}')
            wins[idx_a] += 0.5
            wins[idx_b] += 0.5
            total_comparisons[idx_a] += 1.0
            total_comparisons[idx_b] += 1.0
            raise ValueError(f'Invalid prediction: {winner_idx} --> Shouldnt be possible. ')
        
        # Add win score: 1 + normalized_margin (range [1, 2))
        wins[winner_idx] += (1 + margin)
        total_comparisons[idx_a] += 1.0
        total_comparisons[idx_b] += 1.0
    
    # Validate that each text was compared to every other text exactly once
    avg_comparisons = total_comparisons.mean()
    
    print(f"Average comparisons per text: {avg_comparisons:.2f}")
    print(f"Min comparisons: {total_comparisons.min():.0f}, Max comparisons: {total_comparisons.max():.0f}")
    
    # Return unnormalized win scores
    return wins, total_comparisons

from copy import deepcopy

def compute_expected_ranking_metrics_with_ranx(
    true_labels: np.ndarray,
    predicted_scores: np.ndarray,
    n_shuffles: int = 100,
    seed: int = 42
) -> Tuple[Dict[str, float], List[np.ndarray]]:
    """
    Compute expected ranking metrics by shuffling within discrete score groups.
    
    Since predicted_scores are discrete (e.g., 0, 1, 3, 5, 7, 10), items with the same
    score have arbitrary ordering. This function computes the expected metrics by:
    1. Adding small random tiebreakers within each discrete score group
    2. Computing metrics for each shuffle
    3. Returning the mean across all shuffles
    
    Args:
        true_labels: Array of true relevance labels
        predicted_scores: Array of discrete predicted scores (higher is better)
        n_shuffles: Number of random shuffles to average over
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary of expected ranking metrics with mean and std for each metric
    """    
    rng = np.random.default_rng(seed)
    all_metrics = []
    all_shuffled_scores = []
    for _ in range(n_shuffles):
        # Add small random tiebreakers to shuffle within discrete groups
        tiebreakers = rng.uniform(0.01, 0.03, size=len(predicted_scores))
        shuffled_scores = deepcopy(predicted_scores) + tiebreakers
        all_shuffled_scores.append(shuffled_scores)
        
        # Compute metrics for this shuffle
        metrics = compute_ranking_metrics_with_ranx(true_labels, shuffled_scores)
        all_metrics.append(metrics)

    # Aggregate results - compute mean and std for each metric
    result = {}
    metric_names = all_metrics[0].keys()
    
    for metric_name in metric_names:
        values = [m[metric_name] for m in all_metrics]
        result[f"expected_{metric_name}"] = np.mean(values)
        result[f"expected_{metric_name}_std"] = np.std(values)
    
    return result, all_shuffled_scores


def compute_ranking_metrics_with_ranx(
    true_labels: np.ndarray, 
    predicted_scores: np.ndarray
) -> Dict[str, float]:
    """
    Compute ranking metrics using ranx given true relevance labels and predicted scores.
    
    Args:
        true_labels: Array of true relevance labels
        predicted_scores: Array of predicted scores (higher is better)
    
    Returns:
        Dictionary of ranking metrics including both top and bottom (tail) metrics
    """
    # Create qrels and run dictionaries in ranx format
    # Using a single query with document IDs based on indices
    qrels_dict = {
        "query": {f"doc_{i}": float(label) for i, label in enumerate(true_labels)}
    }
    
    run_dict = {
        "query": {f"doc_{i}": float(score) for i, score in enumerate(predicted_scores)}
    }
    
    # Create Qrels and Run objects
    qrels = Qrels(qrels_dict)
    run = Run(run_dict)
    
    # Define metrics to compute for top of list
    metrics_to_compute = ["ndcg@10", "ndcg@30"]
    
    # Compute metrics for top of list
    results = evaluate(qrels, run, metrics_to_compute)
    
    # Compute tail/bottom metrics by inverting the scores
    # This makes the worst-ranked items appear at the top
    run_dict_inverted = {
        "query": {f"doc_{i}": -float(score) for i, score in enumerate(predicted_scores)}
    }
    run_inverted = Run(run_dict_inverted)
    
    # Compute metrics on inverted ranking (tail of original list)
    tail_results = evaluate(qrels, run_inverted, metrics_to_compute)
    
    # Add tail metrics to results with _bottom suffix
    for metric_name, value in tail_results.items():
        results[f"{metric_name}_bottom"] = value

    # Compute weighted metrics (top / bottom)
    results['weighted_ndcg@10'] = results['ndcg@10'] / results['ndcg@10_bottom'] 
    results['weighted_ndcg@30'] = results['ndcg@30'] / results['ndcg@30_bottom']

    results['delta_ndcg@10'] = results['ndcg@10'] - results['ndcg@10_bottom']
    results['delta_ndcg@30'] = results['ndcg@30'] - results['ndcg@30_bottom']
    return results


def compute_metrics(
    results_df: pd.DataFrame,
    n_texts: int,
    use_margin: bool = True
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Compute ranking metrics from pairwise comparison results.
    
    Args:
        results_df: DataFrame with pairwise comparison predictions and text data.
                   Must have columns: 'idx_a', 'idx_b', 'text_a', 'text_b', 
                   'label_a', 'label_b', 'winning_idx'
                   If use_margin=True, also requires 'margin' column.
        n_texts: Total number of unique texts
        use_margin: If True, use margin-weighted scoring where wins are weighted by 
                   (1 + margin) instead of binary 1.0. This helps break ties by giving
                   more weight to decisive wins.
    
    Returns:
        Tuple of (ranking_metrics, summary_df) where:
        - ranking_metrics: Dictionary of NDCG and other ranking metrics
        - summary_df: DataFrame with per-text scores and rankings
    """
    # Compute win scores
    print("\n" + "="*100)
    print("COMPUTING WIN SCORES" + (" (margin-weighted)" if use_margin else ""))
    print("="*100)
    
    win_scores, total_comparisons = compute_win_scores(results_df, n_texts, use_margin=use_margin)
    
    # Reconstruct unique texts and labels from the pairs
    text_map = {}  # idx -> text
    label_map = {}  # idx -> label
    
    for _, row in results_df.iterrows():
        idx_a = row['idx_a']
        idx_b = row['idx_b']
        
        if idx_a not in text_map:
            text_map[idx_a] = row['text_a']
            label_map[idx_a] = row['label_a']
        
        if idx_b not in text_map:
            text_map[idx_b] = row['text_b']
            label_map[idx_b] = row['label_b']
    
    # Create arrays for all text indices
    texts = [text_map[i] for i in range(n_texts)]
    true_labels = np.array([label_map[i] for i in range(n_texts)])
    
    # Create a summary dataframe with scores for each text
    summary_df = pd.DataFrame({
        'text_idx': pd.Series(range(n_texts), dtype=np.int64),
        'text': pd.Series(texts, dtype=str),
        'true_label': pd.Series(true_labels, dtype=np.int64),
        'win_score': pd.Series(win_scores, dtype=float),
        'total_comparisons': pd.Series(total_comparisons, dtype=np.int64),
    })
    
    # Sort by win_score (descending) to get predicted ranking
    summary_df = summary_df.sort_values('win_score', ascending=False).reset_index(drop=True)
    summary_df['predicted_rank'] = range(1, n_texts + 1)
    
    # Compute NDCG@k for different k values
    print("\n" + "="*100)
    print("NDCG COMPUTATION")
    print("="*100)
    
    predicted_scores = win_scores
    
    # Compute metrics using ranx
    ranking_metrics = compute_ranking_metrics_with_ranx(true_labels, predicted_scores)
    
    # Print results
    for metric_name, metric_value in ranking_metrics.items():
        print(f"{metric_name.upper()}: {metric_value:.4f}")
    
    return ranking_metrics, summary_df