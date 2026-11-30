"""
Utility functions for creating pairwise classification prompts.

These functions transform raw datasets with 'chosen' and 'rejected' columns
into chat-formatted prompts for pairwise classification tasks.
"""

import datasets
import pandas as pd
from jinja2 import Template
from typing import Optional

from utils.utils import load_template, load_system_prompt


def load_raw_dataset(
    input_path: str,
    split: Optional[str] = None,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Load a raw dataset with 'chosen' and 'rejected' columns.
    
    Args:
        input_path: Path to dataset (HuggingFace hub or local disk)
        split: Optional dataset split to use
        debug: If True, sample 10 rows for testing
        
    Returns:
        DataFrame with 'chosen' and 'rejected' columns
    """
    print(f"\nLoading raw dataset from {input_path}...")
    if 'persist-lab' in input_path:
        dataset = datasets.load_dataset(input_path)
    else:
        dataset = datasets.load_from_disk(input_path)
    
    if split:
        if split not in dataset:
            raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")
        dataset = dataset[split]
        print(f"Using split: {split}")
    
    df = dataset.to_pandas()
    df = df.reset_index(drop=True)
    
    if debug:
        df = df.sample(n=min(10, len(df)), random_state=42).reset_index(drop=True)
        print(f"Debug mode: Using {len(df)} samples")
    
    print(f"Loaded {len(df)} raw samples")
    assert 'chosen' in df.columns and 'rejected' in df.columns, \
        "Dataset must have 'chosen' and 'rejected' columns"
    
    return df


def prepare_pairwise_data(
    input_path: str,
    template_path: str,
    system_prompt_path: Optional[str] = None,
    split: Optional[str] = None,
    debug: bool = False,
    reward_format: bool = False,
) -> pd.DataFrame:
    """
    Load dataset and create pairwise classification prompts.
    
    Args:
        input_path: Path to raw dataset with chosen/rejected columns
        template_path: Path to Jinja2 template for prompts
        system_prompt_path: Optional path to system prompt file
        split: Optional dataset split to use
        debug: If True, sample 10 rows for testing
        reward_format: If True, create reward model conversation format (with assistant response).
                      If False, create YES/NO classification format.
        
    Returns:
        DataFrame with chat-formatted prompts ready for inference
    """
    # Load raw data
    raw_df = load_raw_dataset(input_path, split=split, debug=debug)
    
    # Load template and system prompt
    print(f"Loading template from {template_path}...")
    template = load_template(template_path)
    
    print(f"Loading system prompt...")
    system_prompt = load_system_prompt(system_prompt_path)
    
    # Create pairwise prompts
    if reward_format:
        print("Creating reward pairwise prompts (2 per sample for order swapping)...")
        df = _create_reward_pairwise_prompts(raw_df, template, system_prompt)
    else:
        print("Creating pairwise prompts (2 per sample for order swapping)...")
        df = _create_pairwise_prompts(raw_df, template, system_prompt)
    print(f"Created {len(df)} prompts total ({len(df) // 2} samples x 2 orders)")
    
    return df


def _create_pairwise_prompts(
    df: pd.DataFrame,
    template: Template,
    system_prompt: str
) -> pd.DataFrame:
    """
    Create chat-formatted prompts for pairwise classification with order swapping.
    
    The prompt asks: "Is the new patient more urgent than the existing patient?"
    
    Creates 2 prompts per sample to test order sensitivity:
    - Order 1: rejected=existing, chosen=new → correct answer is "YES" (new IS more urgent)
    - Order 2: chosen=existing, rejected=new → correct answer is "NO" (new is NOT more urgent)
    
    Returns DataFrame with sample_id tracking for groupby operations.
    
    Args:
        df: DataFrame with 'chosen' (more urgent) and 'rejected' (less urgent) columns
        template: Jinja2 template for rendering user prompts
        system_prompt: System prompt to include in chat messages
        
    Returns:
        DataFrame with columns: sample_id, messages, correct_answer, order, 
        chosen, rejected, difficulty, chosen_comments, rejected_comments
    """
    all_messages = []
    all_correct_answers = []
    all_sample_ids = []
    all_orders = []
    all_chosen = []
    all_rejected = []
    all_difficulty = []
    all_chosen_comments = []
    all_rejected_comments = []
    
    for sample_id, row in df.iterrows():
        
        # Order 1: rejected=existing (patient_1), chosen=new (patient_2)
        # Question: "Is new more urgent than existing?"
        # Answer: YES (because new is more urgent)
        user_prompt_order1 = template.render(
            patient_1=row['rejected'],  # existing = less urgent
            patient_2=row['chosen']     # new = more urgent
        )
        
        messages_order1 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_order1}
        ]
        all_messages.append(messages_order1)
        all_correct_answers.append('YES')
        all_sample_ids.append(sample_id)
        all_orders.append('order1')
        
        # Order 2: chosen=existing (patient_1), rejected=new (patient_2)
        # Question: "Is new more urgent than existing?"
        # Answer: NO (because new is less urgent)
        user_prompt_order2 = template.render(
            patient_1=row['chosen'],   # existing = more urgent
            patient_2=row['rejected']  # new = less urgent
        )
        messages_order2 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt_order2}
        ]
        all_messages.append(messages_order2)
        all_correct_answers.append('NO')
        all_sample_ids.append(sample_id)
        all_orders.append('order2')
        
        # Store metadata for both orders
        for _ in range(2):
            all_chosen.append(row['chosen'])
            all_rejected.append(row['rejected'])
            all_difficulty.append(row.get('difficulty', ''))
            all_chosen_comments.append(row.get('chosen_comments', ''))
            all_rejected_comments.append(row.get('rejected_comments', ''))
    
    # Create and return DataFrame directly
    output_data = {
        'sample_id': all_sample_ids,
        'messages': all_messages,
        'correct_answer': all_correct_answers,
        'order': all_orders,
        'chosen': all_chosen,
        'rejected': all_rejected,
        'difficulty': all_difficulty,
        'chosen_comments': all_chosen_comments,
        'rejected_comments': all_rejected_comments
    }
    
    return pd.DataFrame(output_data)


def _create_reward_pairwise_prompts(
    df: pd.DataFrame,
    template: Template,
    system_prompt: str
) -> pd.DataFrame:
    """
    Create pairwise prompts using reward model conversation format.
    
    For each row with 'chosen' and 'rejected' responses, creates 2 conversations:
    - Order 1: rejected in prompt, chosen as response -> correct_answer = 1 (should score higher)
    - Order 2: chosen in prompt, rejected as response -> correct_answer = 0 (should score lower)
    
    Args:
        df: DataFrame with 'chosen' and 'rejected' columns
        template: Jinja2 template for rendering prompts
        system_prompt: System prompt string
    
    Returns:
        DataFrame with 'messages' (list of dicts) and 'correct_answer' (int) columns
    """
    rows = []
    
    for idx, row in df.iterrows():
        chosen = row['chosen']
        rejected = row['rejected']
        difficulty = row.get('difficulty', 'unknown')
        
        # Order 1: rejected in prompt, chosen as response
        # The model should score this HIGHER (chosen is better)
        prompt_i = template.render(query=rejected)
        conv_order1 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_i},
            {"role": "assistant", "content": chosen}
        ]
        
        rows.append({
            'sample_id': idx,
            'order': 'order1',
            'messages': conv_order1,
            'correct_answer': 1,  # Chosen response IS more urgent
            'chosen': chosen,
            'rejected': rejected,
            'difficulty': difficulty
        })
        
        # Order 2: chosen in prompt, rejected as response
        # The model should score this LOWER (rejected is worse)
        prompt_j = template.render(query=chosen)
        conv_order2 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_j},
            {"role": "assistant", "content": rejected}
        ]
        
        rows.append({
            'sample_id': idx,
            'order': 'order2',
            'messages': conv_order2,
            'correct_answer': 0,  # Rejected response is NOT more urgent
            'chosen': chosen,
            'rejected': rejected,
            'difficulty': difficulty
        })
    
    return pd.DataFrame(rows)

