"""
Data preparation functions for rerank inference.

These functions build evaluation datasets in-memory without saving to disk,
allowing them to be called directly from inference scripts.
"""

import pandas as pd
import datasets
from jinja2 import Template
from itertools import combinations
from typing import Dict, Any, List, Tuple, Optional
from pprint import pprint


def load_sorting_input_data(input_path: str, split: Optional[str] = None) -> pd.DataFrame:
    """
    Load input data from CSV or Hugging Face dataset.
    
    Args:
        input_path: Path to CSV file or Hugging Face dataset
        split: Optional dataset split name
        debug: If True, limit to 10 texts
        
    Returns:
        DataFrame with 'text' and 'label' columns
    """
    if input_path.endswith('.csv'):
        df = pd.read_csv(input_path)
    else:
        if 'persist-lab' in input_path:
            dataset = datasets.load_dataset(input_path)
        else:
            dataset = datasets.load_from_disk(input_path)
        
        if split is not None:
            dataset = dataset[split]
        
        df = dataset.to_pandas()
    
    df = df.reset_index(drop=True)
    
    # Validate required columns
    if 'label' not in df.columns:
        df['label'] = df['relevancy']
    assert 'text' in df.columns, "Dataset must have 'text' column"
    assert 'label' in df.columns, "Dataset must have 'label' column"
    
    return df


def build_sorting_eval_df(cfg: Dict[str, Any], mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build sorting evaluation DataFrame based on inference mode.
    
    Args:
        cfg: Configuration dictionary with dataset and prompt settings
        mode: Inference mode - 'reward' for reward models, 
              'reasoning' or 'instruct' for standard models
    
    Returns:
        Tuple of (eval_df, input_df) where eval_df is ready for inference
        and input_df is the original input data for logging
    """
    # Load input data
    input_df = load_sorting_input_data(cfg['input_path'], cfg.get('split'))
    n_texts = len(input_df)
    print(f"Loaded {n_texts} texts from {cfg['input_path']}")
    
    # Generate all nC2 pairs (common to both modes)
    pairs = list(combinations(range(n_texts), 2))
    print(f"Generated {len(pairs)} pairs ({n_texts} choose 2)")
    
    if mode == 'reward':
        eval_df = _build_reward_model_sorting_eval_df(input_df, pairs, cfg)
    else:
        eval_df = _build_standard_sorting_eval_df(input_df, pairs, cfg)
    
    return eval_df, input_df


def _build_reward_model_sorting_eval_df(
    df: pd.DataFrame, 
    pairs: List[Tuple[int, int]], 
    cfg: Dict[str, Any]
) -> pd.DataFrame:
    """
    Build sorting evaluation DataFrame for reward model inference.
    
    Args:
        df: Input DataFrame with 'text' and 'label' columns
        pairs: List of (i, j) index pairs to compare
        cfg: Configuration with system_prompt_file and more_urgent_prompt_file
    
    Returns:
        DataFrame with messages column for reward model scoring
    """
    print("=" * 100)
    print("BUILDING REWARD MODEL SORTING EVALUATION DATASET")
    print("=" * 100)
    
    # Load prompts
    with open(cfg['system_prompt_file'], 'r') as f:
        system_prompt = f.read().strip()

    with open(cfg['more_urgent_prompt_file'], 'r') as f:
        more_urgent_template = Template(f.read())

    
    # Create conversation dictionaries for both candidates
    # 'candidate' indicates which text is being scored as "more urgent"
    rows = []
    for sample_id, (idx_a, idx_b) in enumerate(pairs):
        text_a, text_b = df.iloc[idx_a]['text'], df.iloc[idx_b]['text']
        label_a, label_b = df.iloc[idx_a]['label'], df.iloc[idx_b]['label']
        
        # Score text_a as the more urgent one (compared to text_b)
        conv_candidate_a = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": more_urgent_template.render(query=text_b)},
            {"role": "assistant", "content": text_a}
        ]
        
        # Score text_b as the more urgent one (compared to text_a)
        conv_candidate_b = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": more_urgent_template.render(query=text_a)},
            {"role": "assistant", "content": text_b}
        ]

        if sample_id == 0:
            print("Example Conversation:")
            pprint(conv_candidate_a)
            print("-" * 100)
        
        # Shared fields for both rows (pair identity never changes)
        base_row = {
            'sample_id': sample_id,
            'idx_a': idx_a, 'idx_b': idx_b,
            'text_a': text_a, 'text_b': text_b,
            'label_a': label_a, 'label_b': label_b,
        }
        rows.append({**base_row, 'candidate': 'a', 'messages': conv_candidate_a})
        rows.append({**base_row, 'candidate': 'b', 'messages': conv_candidate_b})
    
    output_df = pd.DataFrame(rows)
    print(f"Created {len(rows)} conversation rows ({len(pairs)} pairs × 2 directions)")
    print("=" * 100)
    
    return output_df


def _build_standard_sorting_eval_df(
    df: pd.DataFrame, 
    pairs: List[Tuple[int, int]], 
    cfg: Dict[str, Any]
) -> pd.DataFrame:
    """
    Build sorting evaluation DataFrame for standard inference (reasoning/instruct).
    
    Args:
        df: Input DataFrame with 'text' and 'label' columns
        pairs: List of (i, j) index pairs to compare
        cfg: Configuration with prompt_template_file and optional system_prompt_file
    
    Returns:
        DataFrame with messages column for LLM inference
    """
    print("=" * 100)
    print("BUILDING STANDARD SORTING EVALUATION DATASET")
    print("=" * 100)
    
    # Load template
    with open(cfg['prompt_template_file'], "r", encoding="utf-8") as f:
        template = Template(f.read())
    print(f"Loaded template from {cfg['prompt_template_file']}")
    
    with open(cfg['system_prompt_file'], "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    print(f"Loaded system prompt from {cfg['system_prompt_file']}")
    
    # Create prompts for both orders of each pair
    # We use (idx_a, idx_b) as the canonical pair identity (never swapped)
    # 'candidate' indicates which text is being asked about as "more urgent"
    rows = []
    for sample_id, (idx_a, idx_b) in enumerate(pairs):
        text_a, text_b = df.iloc[idx_a]['text'], df.iloc[idx_b]['text']
        label_a, label_b = df.iloc[idx_a]['label'], df.iloc[idx_b]['label']
        
        # Chat asking "Is text_b more urgent than text_a?" (b in patient_2 slot)
        chat_candidate_b = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": template.render(patient_1=text_a, patient_2=text_b)}
        ]
        
        # Chat asking "Is text_a more urgent than text_b?" (a in patient_2 slot)
        chat_candidate_a = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": template.render(patient_1=text_b, patient_2=text_a)}
        ]

        if sample_id == 0:
            print("Example Sample:")
            pprint(chat_candidate_b)
            print("-" * 100)

        # Shared fields for both rows (pair identity never changes)
        base_row = {
            'sample_id': sample_id,
            'idx_a': idx_a, 'idx_b': idx_b,
            'text_a': text_a, 'text_b': text_b,
            'label_a': label_a, 'label_b': label_b,
        }
        
        # Row 1: Is text_b more urgent? (P(YES) = score for text_b)
        rows.append({**base_row, 'candidate': 'b', 'messages': chat_candidate_b})
        
        # Row 2: Is text_a more urgent? (P(YES) = score for text_a)
        rows.append({**base_row, 'candidate': 'a', 'messages': chat_candidate_a})
    
    output_df = pd.DataFrame(rows)
    print(f"Created {len(rows)} prompt rows ({len(pairs)} pairs × 2 orders)")
    print("=" * 100)
    
    return output_df


def build_multiclass_sort_eval_df(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build multiclass sorting evaluation DataFrame.
    
    Each text is scored independently by a sequence classifier. Each row 
    contains a single text with its prompt.
    
    Args:
        cfg: Configuration dictionary with:
            - input_path: Path to input dataset
            - split: Optional dataset split
            - prompt_template_file: Path to Jinja2 template
            - system_prompt_file: Path to system prompt
            - debug: Optional, if True limit to 10 texts
    
    Returns:
        Tuple of (eval_df, input_df) where eval_df is ready for inference
        and input_df is the original input data for logging
    """
    print("=" * 100)
    print("BUILDING MULTICLASS SORTING EVALUATION DATASET")
    print("=" * 100)
    
    # Load input data
    input_df = load_sorting_input_data(cfg['input_path'], cfg.get('split'))
    n_texts = len(input_df)
    print(f"Loaded {n_texts} texts from {cfg['input_path']}")
    
    # Load prompt template
    prompt_template_file = cfg.get('prompt_template_file')
    if prompt_template_file is None:
        raise ValueError("prompt_template_file is required")

    with open(prompt_template_file, "r", encoding="utf-8") as f:
        template = Template(f.read())
    print(f"Loaded template from {prompt_template_file}")
    
    # Load system prompt if provided
    with open(cfg['system_prompt_file'], "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    print(f"Loaded system prompt from {cfg['system_prompt_file']}")
    
    # Create prompts for each text
    rows = []
    
    for text_idx, row in input_df.iterrows():
        text = row['text']
        label = row['label']
        
        # Render the user message from template
        render_content = {
            'patient': text,
        }
        user_message = template.render(**render_content)
        
        # Create chat list
        chat_list = []
        chat_list.append({"role": "system", "content": system_prompt})
        chat_list.append({"role": "user", "content": user_message})
        
        # Print example for first item
        if text_idx == 0:
            print("\n" + "=" * 100)
            print("EXAMPLE PROMPT")
            print("=" * 100)
            pprint(chat_list)
            print(f"Label: {label}")
            print("=" * 100 + "\n")
        
        rows.append({
            'text_idx': text_idx,
            'text': text,
            'label': label,
            'prompt': chat_list
        })
    
    eval_df = pd.DataFrame(rows)
    print(f"Created {len(rows)} prompt rows")
    print("=" * 100)
    
    return eval_df, input_df
