"""
Inference utility functions for pairwise classification.

These functions wrap different inference backends (OpenAI, transformers, vLLM, reward models)
for pairwise classification tasks.
"""

from typing import List, Tuple
from transformers import AutoTokenizer
from inference.inference_functions import parse_yes_no_responses


def format_prompts_for_logging(messages_list: List) -> List[str]:
    """Format chat messages into readable strings for logging."""
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-bnb-4bit")
    return [
        tokenizer.apply_chat_template(messages, tokenize=False)
        for messages in messages_list
    ]


def run_openai_inference(messages_list: List, cfg: dict) -> Tuple[List[Tuple[float, float]], List[str], List[str]]:
    """Run OpenAI inference and return probs, formatted_prompts, and raw responses."""
    import asyncio
    from inference.inference_functions import openai_batch_inference
    
    responses = asyncio.run(openai_batch_inference(
        messages_list=messages_list,
        batch_size=cfg.get('batch_size', 100),
        model=cfg['model_id'],
        reasoning_effort=cfg.get('reasoning_effort', 'medium')
    ))
    
    probs = parse_yes_no_responses(responses, strict=cfg.get('strict_parsing', True))
    formatted_prompts = format_prompts_for_logging(messages_list)
    
    return probs, formatted_prompts, responses


def run_transformers_logprobs_inference(messages_list: List, cfg: dict) -> Tuple[List[Tuple[float, float]], List[str], None]:
    """Run transformers inference with logprobs and return probs, formatted_prompts."""
    from inference.inference_functions import run_transformers_pairwise_cls_inference
    
    probs, formatted_prompts = run_transformers_pairwise_cls_inference(
        messages_list=messages_list,
        model_id=cfg['model_id'],
        batch_size=cfg.get('batch_size', 8),
        debug=cfg.get('debug_inference', False),
        lora_path=cfg.get('lora_path'),
    )
    
    return probs, formatted_prompts, None


def run_vllm_reasoning_inference(messages_list: List, cfg: dict) -> Tuple[List[Tuple[float, float]], List[str], List[str], List[str]]:
    """Run vLLM inference with reasoning/thinking and return probs, formatted_prompts, predictions, raw_outputs."""
    from inference.inference_functions import run_vllm_inference
    
    engine_kwargs = {
        'tensor_parallel_size': cfg.get('tensor_parallel_size', 1),
        'max_model_len': cfg.get('max_model_len', 4096),
        'trust_remote_code': False,
        'gpu_memory_utilization': cfg.get('gpu_memory_utilization', 0.9),
        'max_num_seqs': cfg.get('max_num_seqs', 40),
    }
    
    sampling_params = {
        'temperature': cfg.get('temperature', 0.6),
        'max_tokens': cfg.get('max_tokens', 4096),
    }
    
    predictions, raw_outputs, _ = run_vllm_inference(
        prompts=messages_list,
        model_id=cfg['model_id'],
        engine_kwargs=engine_kwargs,
        sampling_params=sampling_params,
        enable_thinking=cfg.get('enable_thinking'),
        lora_path=cfg.get('lora_path'),
        normalize_outputs=cfg.get('normalize_outputs', True),
        parse_boxed=cfg.get('parse_boxed', False),
    )
    
    probs = parse_yes_no_responses(predictions, strict=cfg.get('strict_parsing', False))
    formatted_prompts = format_prompts_for_logging(messages_list)
    
    return probs, formatted_prompts, predictions, raw_outputs


def run_reward_inference(messages_list: List, cfg: dict) -> Tuple[List[float], List[str]]:
    """Run reward model inference and return scores and formatted_prompts."""
    from inference.inference_functions import run_reward_model_inference
    
    scores = run_reward_model_inference(
        conversations=messages_list,
        model_id=cfg['model_id'],
        batch_size=cfg.get('batch_size', 124),
        lora_path=cfg.get('lora_path', None)
    )
    
    formatted_prompts = format_prompts_for_logging(messages_list)
    
    return scores, formatted_prompts

