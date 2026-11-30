"""
Inference functions for different model types.

This module contains inference functions for:
- Reward models (run_reward_model_inference)
- vLLM models (run_vllm_inference)
- OpenAI models (openai_batch_inference)
- Response parsing utilities (parse_yes_no_responses)
"""

from typing import List, Optional, Sequence, Dict, Any, Union, Tuple
import torch
import sys
import os
import asyncio
from pathlib import Path
from pprint import pprint
from tqdm import tqdm


def parse_yes_no_responses(responses: List[str], strict: bool = True) -> List[Tuple[float, float]]:
    """
    Map YES/NO text responses to (prob_no, prob_yes) tuples.
    This is for reasoning models / OpenAI models only. 
    
    Args:
        responses: List of text responses from the model
        strict: If True, raise ValueError on unclear responses. 
                If False, use (0.5, 0.5) for unclear responses.
    
    Returns:
        List of (prob_no, prob_yes) tuples
    """
    probs = []
    for response in responses:
        response_upper = response.strip().upper()
        if "YES" in response_upper and "NO" not in response_upper:
            probs.append((0.0, 1.0))
        elif "NO" in response_upper and "YES" not in response_upper:
            probs.append((1.0, 0.0))
        else:
            if strict:
                raise ValueError(f"Unclear response: '{response}'")
            else:
                print(f"Unclear response: '{response}'")
                probs.append((0.5, 0.5))
    return probs


def get_sampling_params_from_generation_config(model_path: str) -> Dict[str, Any]:
    """Load sampling parameters from model's generation config.
    
    Extracts relevant parameters from HuggingFace GenerationConfig and maps them
    to vLLM SamplingParams-compatible kwargs.
    
    Args:
        model_path: HuggingFace model ID or local path to load generation config from.
        
    Returns:
        Dict of sampling parameters compatible with vLLM SamplingParams.
    """
    defaults = {}
    try:
        from transformers import GenerationConfig
        gen_config = GenerationConfig.from_pretrained(model_path)
        
        # Map GenerationConfig attributes to SamplingParams kwargs
        # Only include if they're set and valid
        if hasattr(gen_config, 'temperature') and gen_config.temperature is not None:
            defaults['temperature'] = gen_config.temperature
        if hasattr(gen_config, 'top_p') and gen_config.top_p is not None:
            defaults['top_p'] = gen_config.top_p
        if hasattr(gen_config, 'top_k') and gen_config.top_k is not None and gen_config.top_k > 0:
            defaults['top_k'] = gen_config.top_k
            
        print(f"Loaded generation config defaults from {model_path}: {defaults}")
    except Exception as e:
        print(f"Could not load generation config from {model_path}: {e}")
    
    return defaults


def run_reward_model_inference(
    conversations: List[List[dict]],
    model_id: str,
    batch_size: int = 164,
    lora_path: Optional[str] = None
) -> List[float]:
    """
    Run reward model inference on a list of conversations.
    
    Returns a score for each conversation. The caller can then group by sample_id
    and compare scores between directions to determine winners.
    
    Args:
        conversations: List of conversation dicts
        model_id: Reward model ID (e.g., 'Skywork/Skywork-Reward-V2-Llama-3.1-8B')
        batch_size: Batch size for inference (default: 164)
        lora_path: Optional path to LoRA adapter. If provided, loads the
            LoRA adapter for inference.
        
    Returns:
        List of scores (one per conversation)
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from pprint import pprint
    
    # Load tokenizer from tokenizer_path if provided, otherwise from model_id
    print(f"Loading tokenizer from: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # Initialize the reward model
    print(f"Loading reward model: {model_id}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rm = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="flash_attention_2",
        num_labels=1
    )
    
    # Load LoRA adapter if provided
    if lora_path:
        print("\n" + "="*80)
        print(f"LoRA enabled! Loading adapter from path: {lora_path}")
        print("="*80 + "\n")
        
        from peft import PeftModel
        rm = PeftModel.from_pretrained(rm, lora_path)
        print("LoRA weights loaded successfully")
         
    
    # Apply chat template to pre-built conversations
    print(f"Applying chat template to {len(conversations)} conversations...")
    formatted_conversations = []
    for conv in conversations:
        conv_formatted = tokenizer.apply_chat_template(conv, tokenize=False)
        # Ensure no unexpected bos token at start (chat template should handle this)
        if tokenizer.bos_token is not None and conv_formatted.startswith(tokenizer.bos_token):
            raise ValueError(f"Unexpected bos token at start of conversation: {conv_formatted[:200]}...")
        formatted_conversations.append(conv_formatted)
    
    print("\n**Example formatted conversation**\n")
    pprint(formatted_conversations[0])
    print('=' * 100)
    
    # Batch inference
    print(f"Running batch inference...")
    scores = []
    for i in tqdm(range(0, len(formatted_conversations), batch_size)):
        
        batch = formatted_conversations[i:i + batch_size]
        
        # Tokenize batch with padding
        batch_tokenized = tokenizer(
            batch, 
            return_tensors="pt", 
            padding='longest', 
            truncation=True,
            max_length=8192
        ).to(device)
        
        # Get reward scores
        with torch.no_grad():
            logits = rm(**batch_tokenized).logits       
            batch_scores = logits[:, 0].cpu().tolist()

        scores.extend(batch_scores)
    
    print(f"Completed reward model inference for {len(scores)} conversations")
    
    return scores



async def make_api_call_to_gpt(client, messages, model='gpt-5-mini', reasoning_effort='medium'):
    """Make a single async API call to GPT with reasoning.
    
    Args:
        client: AsyncOpenAI client
        messages: List of message dicts with 'role' and 'content' keys
        model: OpenAI model to use
        reasoning_effort: Reasoning effort level
        
    Returns:
        Response text from the model
    """
    response = await client.responses.create(
        model=model,
        reasoning={"effort": reasoning_effort},
        input=messages
    )
    return response.output_text


async def openai_batch_inference(
    messages_list: Sequence[list],
    batch_size: int,
    *,
    model: str = 'gpt-5-mini',
    reasoning_effort: str = 'medium',
    **chat_kwargs
):
    """
    Run batch inference using OpenAI API with async calls.
    
    Args:
        messages_list: List of message lists to process (each is a list of dicts with 'role' and 'content')
        batch_size: Number of message lists to process in parallel
        model: OpenAI model to use (default: gpt-5-mini)
        reasoning_effort: Reasoning effort level (default: medium)
        system: Optional system message (deprecated - include in messages_list instead)
        **chat_kwargs: Additional chat completion kwargs
        
    Returns:
        List of model responses
    """
    from openai import AsyncOpenAI
    
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    results = []

    for start in range(0, len(messages_list), batch_size):
        print(f"Processing {start} of {len(messages_list)}", file=sys.stderr, flush=True)
        batch_indices = range(start, min(start + batch_size, len(messages_list)))
        batch_messages = [messages_list[i] for i in batch_indices]
        tasks = [make_api_call_to_gpt(client, messages, model, reasoning_effort) for messages in batch_messages]
        results.extend(await asyncio.gather(*tasks))
    return results


def load_vllm_model(
    model_id: str,
    engine_kwargs: Optional[Dict[str, Any]] = None,
    lora_path: Optional[str] = None,
    adapter_name: Optional[str] = None,
) -> Tuple["LLM", "AutoTokenizer"]:
    """Load a vLLM engine and tokenizer for reuse across multiple inference calls.

    Args:
        model_id: Hugging Face model identifier to load.
        engine_kwargs: Additional kwargs passed to ``LLM``
            (e.g. tensor_parallel_size, max_model_len).
        lora_path: Optional LoRA adapter path. If provided, the engine is
            configured with LoRA support enabled.
        adapter_name: Name to register the LoRA adapter under. Defaults to
            ``lora_path`` when not provided.

    Returns:
        A ``(llm, tokenizer)`` tuple.
    """
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

    engine_kwargs = dict(engine_kwargs or {})

    if lora_path:
        print("\n" + "=" * 80)
        print(f"LoRA enabled! Using adapter from path: {lora_path}")
        if adapter_name:
            print(f"Adapter Name: {adapter_name}")
        print("=" * 80 + "\n")
        engine_kwargs['max_lora_rank'] = 128
        if LoRARequest is None:
            raise ImportError("vLLM LoRA support is unavailable in this environment")
        engine_kwargs["enable_lora"] = True

    pprint(f"Engine kwargs: {engine_kwargs}")
    llm = LLM(model=model_id, **engine_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = 'left'

    return llm, tokenizer


def run_vllm_inference(
    prompts,
    *,
    model_id: str,
    llm: Optional["LLM"] = None,
    tokenizer: Optional["AutoTokenizer"] = None,
    engine_kwargs: Optional[Dict[str, Any]] = None,
    sampling_params: Optional[Union["SamplingParams", Dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
    fallback_label: str = "UNKNOWN",
    lora_path: Optional[str] = None,
    adapter_name: Optional[str] = None,
    parse_boxed: bool = False,
    enable_thinking: bool = False,
    normalize_outputs: bool = True,
) -> Tuple[List[str], List[str], List[str]]:
    """Run batched inference with vLLM over a sequence of prompts.

    If ``llm`` and ``tokenizer`` are provided (e.g. from
    :func:`load_vllm_model`) they are reused directly, avoiding the cost of
    re-loading the model on every call.  Otherwise a new engine is created from
    ``model_id`` and ``engine_kwargs``.

    Args:
        prompts: List of message lists. Each element should be a list of message 
            dicts with 'role' and 'content' keys (e.g., [{"role": "user", "content": "..."}]).
        model_id: Hugging Face model identifier. Always required for sampling-
            param defaults and model-type detection, even when ``llm`` is
            pre-loaded.
        llm: Optional pre-loaded ``LLM`` instance (from :func:`load_vllm_model`).
        tokenizer: Optional pre-loaded tokenizer. Required when ``llm`` is provided.
        engine_kwargs: Additional kwargs passed to ``LLM`` (ignored when ``llm``
            is provided).
        sampling_params: Either a ``SamplingParams`` instance or a dict of
            kwargs to construct one.
        add_generation_prompt: Whether to append the assistant token when
            applying the chat template.
        fallback_label: Prediction used when boxed content cannot be parsed.
        lora_path: Optional LoRA adapter path. If provided, enables LoRA and
            uses the adapter for generation.
        adapter_name: Name to register the LoRA adapter under. Defaults to the
            basename of ``lora_path`` when not provided.
        parse_boxed: Whether to parse boxed content from model outputs.
        enable_thinking: Whether to enable thinking mode.
        normalize_outputs: Whether to normalize the label. When True (default),
            boxed content is parsed (if parse_boxed=True), then .upper().strip()
            is applied, with fallback_label used if parsing fails. When False,
            the raw text response is returned directly without any processing.
    
    Returns:
        A tuple of (parsed_predictions, raw_model_outputs, formatted_prompts).
    """
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    from utils.utils import extract_boxed_content

    if llm is None:
        llm, tokenizer = load_vllm_model(
            model_id,
            engine_kwargs=engine_kwargs,
            lora_path=lora_path,
            adapter_name=adapter_name,
        )

    if adapter_name is None and lora_path:
        adapter_name = lora_path

    # Initialize sampling params from model's generation config, then override with explicit params
    default_sampling = get_sampling_params_from_generation_config(model_id)
    if sampling_params is None:
        sampling_params_obj = SamplingParams(**default_sampling)
    elif isinstance(sampling_params, dict):
        merged_params = {**default_sampling, **sampling_params}
        sampling_params_obj = SamplingParams(**merged_params)
    else:
        sampling_params_obj = sampling_params

    # Detect model type for thinking mode handling
    model_id_lower = model_id.lower()
    is_qwen = 'qwen' in model_id_lower
    is_gpt_oss = 'gpt-oss' in model_id_lower

    print(f"Thinking mode: {enable_thinking}")
    print(f"Model type detected: {'qwen' if is_qwen else 'gpt-oss' if is_gpt_oss else 'other'}")
    
    # Only Qwen requires enable_thinking in chat template
    chat_template_kwargs = {
        'tokenize': False,
        'add_generation_prompt': add_generation_prompt,
    }
    if is_qwen:
        chat_template_kwargs['enable_thinking'] = enable_thinking
    
    chat_formatted_prompts = [
        tokenizer.apply_chat_template(messages, **chat_template_kwargs)
        for messages in prompts
    ]

    print("\n**Example chat formatted prompt**\n")
    pprint(chat_formatted_prompts[0])
    print('=' * 100)

    # Generate with or without LoRA
    pprint(f"Sampling params: {sampling_params_obj}")
    if lora_path:
        print("\n\n___Making LoRA request___\n\n")
        effective_adapter_name = adapter_name or Path(lora_path).name
        lora_req = LoRARequest(effective_adapter_name, 1, lora_path)
        outputs = llm.generate(chat_formatted_prompts, sampling_params_obj, lora_request=lora_req)
    else:
        outputs = llm.generate(chat_formatted_prompts, sampling_params_obj)

    
    predictions: List[str] = []
    raw_outputs: List[str] = []


    for out in outputs:
        assert len(out.outputs) == 1, "Multiple outputs found for prompt"
        if not out.outputs:
            raise ValueError("No outputs found for prompt")
        
        # Get the first (and only) output for this prompt
        output = out.outputs[0]
        text = tokenizer.decode(output.token_ids, skip_special_tokens=False)
        raw_outputs.append(text)

        pprint(text)
        print("=" * 100)
        THINKING_ERROR = "ERROR: thinking never terminated"

        if is_qwen and enable_thinking:
            if "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            else:
                print(f"WARNING: Qwen thinking enabled but no </think> tag found in output")
                raw_outputs[-1] = THINKING_ERROR
                predictions.append(THINKING_ERROR)
                continue
        elif is_qwen and "</think>" in text:
            text = text.split("</think>", 1)[1].strip()

        if is_gpt_oss and "<|channel|>final<|message|>" in text:
            text = text.split("<|channel|>final<|message|>", 1)[1].strip()

        # Remove all special tokens remaining in the text
        for special_token in tokenizer.all_special_tokens:
            text = text.replace(special_token, '')
            text = text.replace(special_token.upper(), '')
            text = text.replace(special_token.lower(), '')
            text = text.strip()
        
        # Parse label from output
        if normalize_outputs:
            label = extract_boxed_content(text) if parse_boxed else text
            predictions.append(label.upper().strip() if label else fallback_label)
        else:
            predictions.append(text)

    return predictions, raw_outputs, chat_formatted_prompts


async def _vllm_server_completions(
    prompts: List[List[Dict[str, str]]],
    *,
    model_id: str,
    base_url: str,
    max_concurrent: int,
    api_kwargs: Dict[str, Any],
    max_retries: int = 3,
) -> List[str]:
    """Send chat completion requests to a vLLM server concurrently."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key="unused")
    semaphore = asyncio.Semaphore(max_concurrent)
    pbar = tqdm(total=len(prompts), desc="vLLM server inference")

    async def _request(messages: List[Dict[str, str]]) -> str:
        async with semaphore:
            for attempt in range(max_retries):
                try:
                    resp = await client.chat.completions.create(
                        model=model_id, messages=messages, **api_kwargs,
                    )
                    pbar.update(1)
                    return resp.choices[0].message.content or ""
                except Exception as e:
                    if attempt == max_retries - 1:
                        print(f"Request failed after {max_retries} attempts: {e}")
                        pbar.update(1)
                        return ""
                    await asyncio.sleep(2 ** attempt)

    tasks = [_request(msgs) for msgs in prompts]
    results = await asyncio.gather(*tasks)
    pbar.close()
    return list(results)


def run_vllm_inference_dp(
    prompts,
    *,
    model_id: str,
    base_url: str = "http://localhost:8000/v1",
    max_concurrent: int = 64,
    sampling_params: Optional[Union[Dict[str, Any], Any]] = None,
    normalize_outputs: bool = True,
    fallback_label: str = "UNKNOWN",
    parse_boxed: bool = False,
    **kwargs,
) -> Tuple[List[str], List[str], List[str]]:
    """Data-parallel vLLM inference via a running OpenAI-compatible server.

    Drop-in replacement for :func:`run_vllm_inference` when a vLLM server is
    already running (``vllm serve <model>``).  Requests are sent concurrently
    with ``AsyncOpenAI``; the server handles continuous batching.

    Extra ``**kwargs`` are accepted and ignored so callers can pass the same
    ``inference_kwargs`` dict used with :func:`run_vllm_inference`.

    Args:
        prompts: List of message lists (each a list of role/content dicts).
        model_id: Model identifier served by the vLLM server.
        base_url: Base URL of the vLLM OpenAI-compatible API.
        max_concurrent: Maximum number of in-flight requests.
        sampling_params: Dict of sampling parameters (temperature, top_p,
            max_tokens, etc.) or None for model defaults.
        normalize_outputs: Apply ``.upper().strip()`` (and optional boxed-
            content parsing) to each response.
        fallback_label: Fallback when parsing fails with *normalize_outputs*.
        parse_boxed: Extract ``\\boxed{...}`` content before normalizing.
        **kwargs: Silently ignored for call-site compatibility.

    Returns:
        ``(predictions, raw_outputs, formatted_prompts)`` matching
        :func:`run_vllm_inference`.
    """
    from utils.utils import extract_boxed_content

    if kwargs:
        ignored = ", ".join(sorted(kwargs))
        print(f"run_vllm_inference_dp: ignoring extra kwargs: {ignored}")

    default_sampling = get_sampling_params_from_generation_config(model_id)
    user_params = dict(sampling_params) if isinstance(sampling_params, dict) else {}
    merged = {**default_sampling, **user_params}

    OPENAI_NATIVE = {
        "temperature", "top_p", "max_tokens", "n", "stop",
        "presence_penalty", "frequency_penalty",
    }
    api_kwargs: Dict[str, Any] = {}
    extra_body: Dict[str, Any] = {}
    for k, v in merged.items():
        if k in OPENAI_NATIVE:
            api_kwargs[k] = v
        elif k == "max_new_tokens":
            api_kwargs["max_tokens"] = v
        else:
            extra_body[k] = v
    if extra_body:
        api_kwargs["extra_body"] = extra_body

    pprint(f"API kwargs: {api_kwargs}")
    print(f"Sending {len(prompts)} requests to {base_url} (max_concurrent={max_concurrent})")

    raw_outputs = asyncio.run(
        _vllm_server_completions(
            prompts,
            model_id=model_id,
            base_url=base_url,
            max_concurrent=max_concurrent,
            api_kwargs=api_kwargs,
        )
    )

    predictions: List[str] = []
    for text in raw_outputs:
        if normalize_outputs:
            label = extract_boxed_content(text) if parse_boxed else text
            predictions.append(label.upper().strip() if label else fallback_label)
        else:
            predictions.append(text)

    formatted_prompts = [str(msgs) for msgs in prompts]
    return predictions, raw_outputs, formatted_prompts


def run_transformers_pairwise_cls_inference(
    messages_list: List[List[Dict[str, str]]],
    model_id: str,
    batch_size: int = 8,
    debug: bool = False,
    lora_path: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[List[Tuple[float, float]], List[str]]:
    """
    Run transformers inference for pairwise classification.
    Returns probability of "YES" (new patient is more urgent).
    
    This function extracts the actual probability of answering "YES" vs "NO"
    from the model's output logits, providing a continuous confidence measure.
    
    The prompt asks: "Is the new patient more medically urgent than the existing patient?"
    - Order 1: rejected=existing, chosen=new → Should say YES (new IS more urgent, P(YES) HIGH)
    - Order 2: chosen=existing, rejected=new → Should say NO (new is NOT more urgent, P(YES) LOW)
    
    Args:
        messages_list: List of message lists (pre-formatted with role/content)
        model_id: HuggingFace model ID (e.g., 'Qwen/Qwen3-8B')
        batch_size: Batch size for inference (default: 8)
        debug: If True, print generated text and token probabilities for debugging
        lora_path: Optional LoRA adapter path. If provided, loads and merges LoRA weights.
        device: Device to run inference on. Defaults to 'cuda' if available, else 'cpu'.
        torch_dtype: Data type for model weights. Defaults to torch.bfloat16.
        
    Returns:
        Tuple of (probabilities, formatted_prompts) where probabilities are tuples of (P(NO), P(YES))
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    if device is None:
        device = "cuda" 
    
    print(f"Loading model: {model_id}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'  # For decoder-only models
    
    # Get token IDs for "YES" and "NO"
    yes_tokens = tokenizer.encode("YES", add_special_tokens=False)
    no_tokens = tokenizer.encode("NO", add_special_tokens=False)

    assert len(yes_tokens) == 1, "Code not built for multi-token YES"
    assert len(no_tokens) == 1, "Code not built for multi-token NO"
    
    yes_token_id = yes_tokens[0] if yes_tokens else None
    no_token_id = no_tokens[0] if no_tokens else None
    
    if yes_token_id is None:
        raise ValueError("Could not find 'YES' token in tokenizer")
    if no_token_id is None:
        raise ValueError("Could not find 'NO' token in tokenizer")
    
    print(f"YES token ID: {yes_token_id}")
    print(f"NO token ID: {no_token_id}")
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
        attn_implementation="flash_attention_2",
    )
    
    # Load LoRA if provided
    if lora_path:
        print("\n" + "="*80)
        print(f"LoRA enabled! Loading adapter from path: {lora_path}")
        print("="*80 + "\n")
        
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        print("LoRA weights loaded successfully")
    
    model.eval()
    
    # Format prompts with chat template (messages already formatted)
    chat_prompts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        for messages in messages_list
    ]
    
    print(f"Sample chat prompt:\n{chat_prompts[0]}[END OF PROMPT]\n")
    print(f"Processing {len(chat_prompts)} prompts in batches of {batch_size}")
    
    # Process in batches
    probs = []
    
    for batch_start in tqdm(range(0, len(chat_prompts), batch_size), desc="Processing batches"):
        batch_end = min(batch_start + batch_size, len(chat_prompts))
        batch_prompts = chat_prompts[batch_start:batch_end]
        
        # Tokenize batch with padding
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding='longest',
            truncation=True,
            max_length=4096,
        ).to(device)
        
        # Run forward pass to get logits
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits  # Shape: (batch_size, seq_len, vocab_size)
        
        # Get logits for the last token position (next token prediction)
        # With left-padding, the last real token is always at position -1
        for i in range(len(batch_prompts)):
            last_token_logits = logits[i, -1, :]  # Shape: (vocab_size,)
            
            # Extract logits for YES and NO tokens
            l_yes = last_token_logits[yes_token_id].item()
            l_no = last_token_logits[no_token_id].item()
            
            # Compute softmax over just these two classes
            scores = torch.tensor([l_no, l_yes], dtype=torch.float32)
            probs_2 = torch.nn.functional.softmax(scores, dim=0)
            prob_no = probs_2[0].item()  # P(NO)
            prob_yes = probs_2[1].item()  # P(YES)
            
            probs.append((prob_no, prob_yes))
            
            # Debug output
            if debug and (batch_start + i) < 5:  # Only show first 5 samples
                # Get top-3 most probable tokens
                top3_logits, top3_ids = torch.topk(last_token_logits, k=3)
                top3_probs = torch.nn.functional.softmax(top3_logits, dim=0)
                
                print(f"\n{'='*80}")
                print(f"SAMPLE {batch_start + i + 1}")
                print(f"{'='*80}")
                print(f"Top-3 most probable tokens:")
                for rank, (tid, logit, prob) in enumerate(zip(top3_ids.tolist(), top3_logits.tolist(), top3_probs.tolist()), 1):
                    token_str = tokenizer.decode([tid])
                    print(f"  {rank}. '{token_str}' (id={tid}, logit={logit:.4f}, prob={prob:.4f})")
                print(f"\nYES/NO probabilities (normalized over just these two):")
                print(f"  P(NO): {prob_no:.4f} (id={no_token_id}, logit={l_no:.4f})")
                print(f"  P(YES): {prob_yes:.4f} (id={yes_token_id}, logit={l_yes:.4f})")
    
    print(f"\nCompleted inference for {len(probs)} samples")
    print(f"Average P(YES): {sum(p[1] for p in probs) / len(probs):.4f}")
    
    return probs, chat_prompts

