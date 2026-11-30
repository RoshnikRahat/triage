import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score


def build_level_metrics(tokenizer):
    """Build preprocess_logits_for_metrics and compute_metrics closures for Level 1-6 multiclass classification.

    Mirrors build_yes_no_metrics but for completions of the form "Level X" where X in {1..6}.
    The scored token is the digit at the end of the completion; we resolve it as the
    last token of `tokenizer.encode(f"Level {L}", add_special_tokens=False)` so we
    pick up whatever leading-space variant the tokenizer emits in context.
    """
    level_token_ids = {}
    for level in range(1, 7):
        ids = tokenizer.encode(f"Level {level}", add_special_tokens=False)
        assert len(ids) >= 1, f"Got empty token sequence for 'Level {level}'"
        level_token_ids[ids[-1]] = level
    assert len(level_token_ids) == 6, (
        f"Expected 6 unique level tokens, got {len(level_token_ids)}: {level_token_ids}. "
        f"Tokenizer collides multi-class targets — single-token argmax can't disambiguate."
    )
    print("[eval] Level metric setup:")
    for tok_id, level in sorted(level_token_ids.items(), key=lambda x: x[1]):
        print(f"  Level {level}: token_id={tok_id} ('{tokenizer.decode([tok_id])}')")

    # Stable ordering for the gather/argmax columns.
    sorted_ids = sorted(level_token_ids.keys(), key=lambda i: level_token_ids[i])
    level_for_col = [level_token_ids[i] for i in sorted_ids]  # column idx -> level
    sorted_ids_tensor = torch.tensor(sorted_ids, dtype=torch.long)

    def preprocess_logits_for_metrics(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]

        # Causal LM convention: logits[:, t] predicts labels[:, t+1]. Shift left.
        shifted = logits[:, :-1, :]

        # Gather the 6 level-token columns. Result shape: (N, seq_len-1, 6).
        ids = sorted_ids_tensor.to(shifted.device)
        return shifted.index_select(dim=-1, index=ids)

    def compute_metrics(eval_pred):
        # `preds` has shape (N, seq_len-1, 6). Last dim ordered by level 1..6.
        preds = eval_pred.predictions
        labels = eval_pred.label_ids

        assert preds.ndim == 3, (
            f"Expected preds to be 3D (N, seq_len-1, 6), got shape {preds.shape}"
        )
        assert preds.shape[-1] == 6, (
            f"Expected preds last dim to be 6 (one column per level), got {preds.shape[-1]}"
        )
        assert labels.ndim == 2, f"Expected labels to be 2D (N, seq_len), got shape {labels.shape}"
        assert preds.shape[0] == labels.shape[0], (
            f"Batch size mismatch: preds has {preds.shape[0]} rows but labels has {labels.shape[0]} rows"
        )
        assert preds.shape[1] == labels.shape[1] - 1, (
            f"Expected preds seq_len ({preds.shape[1]}) to equal labels seq_len - 1 "
            f"({labels.shape[1] - 1})."
        )

        shifted_labels = labels[:, 1:]
        num_rows = shifted_labels.shape[0]
        num_cols = shifted_labels.shape[1]
        assert num_rows > 0, "compute_metrics received an empty eval batch (num_rows == 0)"
        assert num_cols > 0, "compute_metrics received sequences of length 0 (num_cols == 0)"

        gold_levels = []
        pred_levels = []

        for row_idx in range(num_rows):
            for col_idx in range(num_cols):
                label_id = int(shifted_labels[row_idx, col_idx])
                if label_id not in level_token_ids:
                    continue

                gold_levels.append(level_token_ids[label_id])

                logits_here = preds[row_idx, col_idx]  # shape (6,)
                argmax_col = int(np.argmax(logits_here))
                pred_levels.append(level_for_col[argmax_col])

        if len(gold_levels) == 0:
            raise ValueError(
                "No level positions found in the eval batch. Either the data is wrong or the "
                "tokenizer resolves 'Level X' to tokens that don't appear in the labels."
            )

        # Each example should contribute exactly one level position under completion_only_loss.
        if len(gold_levels) != num_rows:
            print(
                f"[eval] WARNING: scored {len(gold_levels)} level positions across {num_rows} "
                f"eval rows; expected exactly one per row. Check completion masking."
            )

        gold = np.array(gold_levels, dtype=int)
        pred = np.array(pred_levels, dtype=int)

        acc = accuracy_score(gold, pred)
        f1_macro = f1_score(gold, pred, labels=[1, 2, 3, 4, 5, 6], average="macro", zero_division=0)
        f1_weighted = f1_score(gold, pred, labels=[1, 2, 3, 4, 5, 6], average="weighted", zero_division=0)

        return {
            "accuracy": round(acc, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "n_samples": int(len(gold)),
        }

    return preprocess_logits_for_metrics, compute_metrics


def build_yes_no_metrics(tokenizer):
    """Build preprocess_logits_for_metrics and compute_metrics closures for YES/NO classification."""
    yes_ids = tokenizer.encode("YES", add_special_tokens=False)
    no_ids = tokenizer.encode("NO", add_special_tokens=False)
    assert len(yes_ids) == 1, f"Expected YES to be a single token, got {yes_ids}"
    assert len(no_ids) == 1, f"Expected NO to be a single token, got {no_ids}"
    yes_id = yes_ids[0]
    no_id = no_ids[0]
    print(f"[eval] YES/NO metric setup: YES token_id={yes_id} ('{tokenizer.decode([yes_id])}'), "
          f"NO token_id={no_id} ('{tokenizer.decode([no_id])}')")

    def preprocess_logits_for_metrics(logits, labels):
        # Unwrap if the model returned a tuple (some HF models return extra items).
        if isinstance(logits, tuple):
            logits = logits[0]

        # Causal LM convention: logits[:, t] predicts labels[:, t+1]. Shift left so
        # shifted[:, t] is aligned with the "next token" the model is trying to
        # predict. After this step shifted has shape (N, seq_len-1, vocab_size).
        shifted = logits[:, :-1, :]

        # We only care about two columns of the vocabulary dimension: the one for
        # the YES token and the one for the NO token. Extract them separately so
        # we can hand both to compute_metrics. Each of these has shape
        # (N, seq_len-1).
        yes_logits = shifted[..., yes_id]
        no_logits = shifted[..., no_id]

        # Stack the two along a new trailing dimension so the returned tensor has
        # shape (N, seq_len-1, 2). Index [..., 0] is the YES logit at that position
        # and [..., 1] is the NO logit. This is all compute_metrics needs to make
        # the YES/NO decision — we are discarding the full vocab dimension here,
        # which also keeps memory usage in check across the eval set.
        return torch.stack([yes_logits, no_logits], dim=-1)

    def compute_metrics(eval_pred):
        # `preds` has shape (N, seq_len - 1, 2). The last dimension is [yes_logit, no_logit]
        # at each position, produced by preprocess_logits_for_metrics above.
        preds = eval_pred.predictions

        # `labels` has shape (N, seq_len). Positions that should not be trained on
        # (the prompt and any other masked region) are set to -100.
        labels = eval_pred.label_ids

        # Shape sanity-checks. If any of these fire, the Trainer passed us
        # something unexpected and the indexing below would silently produce
        # garbage.
        assert preds.ndim == 3, (
            f"Expected preds to be 3D (N, seq_len-1, 2), got shape {preds.shape}"
        )
        assert preds.shape[-1] == 2, (
            f"Expected preds last dim to be 2 (yes_logit, no_logit), got {preds.shape[-1]}"
        )
        assert labels.ndim == 2, f"Expected labels to be 2D (N, seq_len), got shape {labels.shape}"

        # Batch dim must match.
        assert preds.shape[0] == labels.shape[0], (
            f"Batch size mismatch: preds has {preds.shape[0]} rows but labels has {labels.shape[0]} rows"
        )
        # Sequence dim of preds must be exactly one shorter than labels (because
        # preprocess_logits_for_metrics shifted by one).
        assert preds.shape[1] == labels.shape[1] - 1, (
            f"Expected preds seq_len ({preds.shape[1]}) to equal labels seq_len - 1 "
            f"({labels.shape[1] - 1})."
        )

        # Drop the first column of labels so shifted_labels[i, t] is the gold
        # token for position t in preds.
        shifted_labels = labels[:, 1:]

        num_rows = shifted_labels.shape[0]   # number of examples in the eval batch
        num_cols = shifted_labels.shape[1]   # number of token positions per example

        assert num_rows > 0, "compute_metrics received an empty eval batch (num_rows == 0)"
        assert num_cols > 0, "compute_metrics received sequences of length 0 (num_cols == 0)"

        # We build up two parallel lists as we walk the batch:
        #   gold_binary[i] = 1 if the gold label at target position i was YES, else 0
        #   pred_binary[i] = 1 if the model's YES logit > NO logit at that same
        #                    position, else 0
        # They stay aligned by index so sklearn can score them together at the end.
        gold_binary = []
        pred_binary = []

        for row_idx in range(num_rows):
            for col_idx in range(num_cols):
                # Grab the gold label token id at this (example, position) cell.
                label_id = shifted_labels[row_idx, col_idx]

                # We only score positions where the gold answer is YES or NO.
                # Every other position (prompt, <think> region, etc.) is skipped.
                if label_id != yes_id and label_id != no_id:
                    continue

                # --- GOLD ---
                # Map the gold token id to our binary encoding (YES -> 1, NO -> 0).
                if label_id == yes_id:
                    gold_binary.append(1)
                else:
                    gold_binary.append(0)

                # --- PREDICTION ---
                # Read the two logits the model produced at this position and
                # pick whichever is larger. This is the whole "restricted argmax":
                # instead of considering every token in the vocabulary, we just
                # ask which of YES vs NO the model prefers here.
                yes_logit_here = preds[row_idx, col_idx, 0]
                no_logit_here = preds[row_idx, col_idx, 1]
                if yes_logit_here > no_logit_here:
                    pred_binary.append(1)
                else:
                    # Ties go to NO. Exact-equality ties are essentially never
                    # observed in float logits, so the specific tie-break choice
                    # doesn't meaningfully affect metrics.
                    pred_binary.append(0)

        # If there were no YES/NO positions in the whole batch, we cannot score
        # anything. Return zeros so the trainer does not crash.
        if len(gold_binary) == 0:
            raise ValueError("No YES/NO positions in the batch. Something wrong with the data or the model.")

        # Both lists must be the same length — one entry per scored position.
        assert len(gold_binary) == len(pred_binary), (
            f"gold_binary ({len(gold_binary)}) and pred_binary ({len(pred_binary)}) "
            f"must have the same length"
        )

        # sklearn expects numpy arrays of ints.
        gold_binary = np.array(gold_binary, dtype=int)
        pred_binary = np.array(pred_binary, dtype=int)

        # Both arrays must be 1D and aligned for sklearn to score them.
        assert gold_binary.ndim == 1 and pred_binary.ndim == 1, (
            f"gold_binary and pred_binary must be 1D; got shapes {gold_binary.shape} and {pred_binary.shape}"
        )
        assert gold_binary.shape == pred_binary.shape, (
            f"gold_binary shape {gold_binary.shape} must match pred_binary shape {pred_binary.shape}"
        )

        # Plain accuracy: fraction of YES/NO positions where pred == gold.
        acc = accuracy_score(gold_binary, pred_binary)

        # Binary F1 with YES treated as the positive class.
        f1 = f1_score(gold_binary, pred_binary, pos_label=1)

        return {
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "n_samples": int(len(gold_binary)),
        }

    return preprocess_logits_for_metrics, compute_metrics
