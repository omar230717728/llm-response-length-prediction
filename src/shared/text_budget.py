"""Deterministic pre-response text budget for DistilBERT."""

from transformers import AutoTokenizer

MODEL_ID = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 512


def formatter_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


def budget_text(history_messages, current_prompt, tokenizer):
    """Keep the current request and the newest history within the encoder limit."""
    budget = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    current = f"USER: {current_prompt}"
    current_ids = tokenizer.encode(current, add_special_tokens=False)
    if len(current_ids) >= budget:
        head = budget // 2
        ids = current_ids[:head] + current_ids[-(budget - head):]
        result = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        while len(tokenizer.encode(result, add_special_tokens=True)) > MAX_LENGTH:
            ids.pop(head)
            result = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return result, True

    history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history_messages)
    history_ids = tokenizer.encode(history, add_special_tokens=False) if history else []
    room = budget - len(current_ids)
    selected = history_ids[-room:] if room else []
    text = tokenizer.decode(selected, clean_up_tokenization_spaces=False) + ("\n" if selected else "") + current
    # A decode/re-encode boundary can add tokens; trim history, never the request.
    while len(tokenizer.encode(text, add_special_tokens=True)) > MAX_LENGTH:
        selected = selected[1:]
        text = tokenizer.decode(selected, clean_up_tokenization_spaces=False) + ("\n" if selected else "") + current
    return text, len(history_ids) > len(selected)


def repair_existing_text(model_text, current_prompt, tokenizer):
    """Rebudget an existing release without access to the original source rows."""
    current = f"USER: {current_prompt}"
    if model_text.endswith(current) and len(tokenizer.encode(model_text, add_special_tokens=True)) <= MAX_LENGTH:
        return model_text, False
    if model_text.endswith(current):
        history = model_text[:-len(current)].rstrip("\n")
    elif model_text.endswith(current_prompt):
        history = model_text[:-len(current_prompt)].rstrip("\n")
    else:
        history = ""
    budget = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    current_ids = tokenizer.encode(current, add_special_tokens=False)
    if len(current_ids) >= budget:
        head = budget // 2
        ids = current_ids[:head] + current_ids[-(budget - head):]
        result = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        while len(tokenizer.encode(result, add_special_tokens=True)) > MAX_LENGTH:
            ids = ids[:head] + ids[head + 1:]
            result = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        return result, True
    history_ids = tokenizer.encode(history, add_special_tokens=False) if history else []
    selected = history_ids[-(budget - len(current_ids)):] if history_ids else []
    result = tokenizer.decode(selected, clean_up_tokenization_spaces=False) + ("\n" if selected else "") + current
    while len(tokenizer.encode(result, add_special_tokens=True)) > MAX_LENGTH:
        selected = selected[1:]
        result = tokenizer.decode(selected, clean_up_tokenization_spaces=False) + ("\n" if selected else "") + current
    return result, len(selected) != len(history_ids)
