import sys
from typing import Any, Dict, List, Optional, Sequence, Union
import asyncio
import os
import re
import yaml
from IPython.display import display, HTML
from jinja2 import Template


def load_hf_dataset(path: str, split: Optional[str] = "train", **kwargs):
    """Load a HuggingFace dataset, auto-detecting local disk vs Hub.

    Local paths are loaded with ``load_from_disk``; everything else is
    treated as a Hub dataset ID.  When *split* is given and the result is a
    ``DatasetDict``, the requested split is extracted automatically.

    Args:
        path: Local directory **or** HuggingFace Hub dataset ID.
        split: Dataset split. For Hub datasets it is passed directly. For
            local datasets, if the loaded result is a ``DatasetDict`` the
            split is selected from it.
        **kwargs: Forwarded to ``load_dataset`` (Hub only).

    Returns:
        A ``Dataset`` (or ``DatasetDict`` when *split* is ``None``).
    """
    from pathlib import Path as _Path
    from datasets import load_dataset as _load_dataset, load_from_disk, DatasetDict

    local = _Path(path)
    if local.is_dir():
        print(f"Loading local dataset from disk: {path}")
        ds = load_from_disk(path)
        if isinstance(ds, DatasetDict) and split is not None:
            return ds[split]
        return ds

    print(f"Loading dataset from Hub: {path} (split={split})")
    return _load_dataset(path, split=split, **kwargs)


def load_template(template_path: str) -> Template:
    """Load Jinja2 template from file."""
    with open(template_path, 'r', encoding='utf-8') as f:
        return Template(f.read().strip())


def load_system_prompt(system_prompt_path: str) -> str:
    """Load system prompt from file."""
    with open(system_prompt_path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def load_model_config(config_path: str) -> Dict[str, Any]:
    """Load a model YAML config and return kwargs ready for run_vllm_inference.

    Expected YAML structure::

        model_id: Qwen/Qwen3-235B-A22B
        engine_kwargs:
          tensor_parallel_size: 8
          ...
        sampling_params:
          temperature: 0
          max_tokens: 32

    Returns:
        Dict with keys ``model_id``, ``engine_kwargs``, ``sampling_params``.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    result = dict(
        model_id=cfg["model_id"],
        engine_kwargs=cfg.get("engine_kwargs") or None,
        sampling_params=cfg.get("sampling_params") or None,
    )
    if "enable_thinking" in cfg:
        result["enable_thinking"] = cfg["enable_thinking"]
    return result


# For data analysis in notebooks
def show_side_by_side_3(text1, text2, text3, label1="Text 1", label2="Text 2", label3="Text 3"):
    html = f"""
    <div style="display: flex; gap: 40px;">
        <div style="flex: 1; border: 1px solid #ccc; padding: 10px;">
            <b>{label1}</b><br>
            <pre style="white-space: pre-wrap;">{text1}</pre>
        </div>
        <div style="flex: 1; border: 1px solid #ccc; padding: 10px;">
            <b>{label2}</b><br>
            <pre style="white-space: pre-wrap;">{text2}</pre>
        </div>
        <div style="flex: 1; border: 1px solid #ccc; padding: 10px;">
            <b>{label3}</b><br>
            <pre style="white-space: pre-wrap;">{text3}</pre>
        </div>
    </div>
    """
    display(HTML(html))


def show_side_by_side_2(text1, text2, label1="Text 1", label2="Text 2"):
    html = f"""
    <div style="display: flex; gap: 40px;">
        <div style="flex: 1; border: 1px solid #ccc; padding: 10px;">
            <b>{label1}</b><br>
            <pre style="white-space: pre-wrap;">{text1}</pre>
        </div>
        <div style="flex: 1; border: 1px solid #ccc; padding: 10px;">
            <b>{label2}</b><br>
            <pre style="white-space: pre-wrap;">{text2}</pre>
        </div>
    </div>
    """
    display(HTML(html))


def extract_boxed_content(text):
    """
    Extracts the content between /boxed{...} or \boxed{...} in a string.
    Returns the first match found, or None if not found.
    """
    match = re.search(r'(?:\\|/)boxed\{(.*?)\}', text)
    if match:
        return match.group(1).strip().lower()
    print(f"No match found for {text}")
    return None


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
    system: Optional[str] = None,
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

def make_comment_section(comments: List[Dict[str, Any]]) -> str:
    """
    Convert a list of comment dictionaries into a formatted comment section.
    
    Args:
        comments: List of comment dictionaries with 'author_flair_text' and 'body' keys
        
    Returns:
        Formatted comment section string
    """
    comment_section = ""
    for comment in comments:
        author_flair = comment.get('author_flair_text', '[author-flair-field-missing]')
        body = comment.get('body', '[body-field-missing]')
        comment_section += f"**{author_flair}**: {body}\n\n"
    return comment_section

