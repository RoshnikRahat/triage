"""Shared helpers for building multi-class SFT datasets.

Extracted from `1_create_splits.py` so other modules can import them — the
leading-digit module name blocks normal imports.
"""

from pathlib import Path

import datasets

from utils.utils import load_template, load_system_prompt


PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"
MULTICLASS_SYSTEM_PROMPT = load_system_prompt(str(PROMPT_DIR / "multiclass_system_prompt.txt"))
MULTICLASS_CLS_TEMPLATE = load_template(str(PROMPT_DIR / "model-specific" / "multiclass_cls_prompt.txt"))


def format_ehr_message(ehr, message):
    """Concatenate EHR and message into a single string."""
    return f"# Patient Context: {ehr} # Message: {message}"


def build_multiclass_sft(split_ds, message_col, ehr_col=None, level_col="triage_level_int"):
    """Build a multi-class SFT dataset in ChatML prompt/completion format.

    Reddit splits store the level under `triage_level_int`; Synth's ranked
    inboxes store it under `level`. `level_col` lets callers pick.
    """
    samples = []
    for row in split_ds:
        if ehr_col:
            patient_text = format_ehr_message(row[ehr_col], row[message_col])
        else:
            patient_text = row[message_col]
        level = row[level_col]
        samples.append({
            "prompt": [
                {"role": "system", "content": MULTICLASS_SYSTEM_PROMPT},
                {"role": "user", "content": MULTICLASS_CLS_TEMPLATE.render(patient=patient_text)},
            ],
            "completion": [{"role": "assistant", "content": f"Level {level}"}],
        })
    return datasets.Dataset.from_list(samples)
