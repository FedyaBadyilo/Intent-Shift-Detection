"""Role-aware BERT pair construction used for training and standalone inference."""


def head_tail(tokens, size):
    if size <= 0:
        return []
    if len(tokens) <= size:
        return tokens
    left = (size + 1) // 2
    return tokens[:left] + (tokens[-(size - left) :] if size > left else [])


def pack_messages(tokenizer, messages, tokens, limit, mode):
    """Build one pair from a history and a current user message already tokenized."""
    if len(messages) < 2 or messages[-1]["role"] != "user":
        raise ValueError("Provide the discussion through a non-initial user message")
    previous = next(
        (i for i in range(len(messages) - 2, -1, -1) if messages[i]["role"] == "user"), None
    )
    if previous is None:
        raise ValueError("The history must contain a previous user message")
    if mode not in {"standard", "protected", "current"}:
        raise ValueError(f"Unknown input mode {mode}")

    budget = limit - tokenizer.num_special_tokens_to_add(pair=True)
    reserve = 0 if mode == "current" else max(16, budget // 8)
    current = head_tail(tokens[-1], budget - reserve)
    history_budget = budget - len(current)
    history = tokens[:-1]
    chunks = [[] for _ in history]
    remaining = 0 if mode == "current" else history_budget
    if mode == "protected":
        chunks[previous] = head_tail(history[previous], min(remaining, max(32, limit // 4)))
        remaining -= len(chunks[previous])
    for i in range(len(history) - 1, -1, -1):
        if not remaining:
            break
        if mode == "protected" and i == previous:
            extra = min(len(history[i]) - len(chunks[i]), remaining)
            chunks[i] = head_tail(history[i], len(chunks[i]) + extra)
            remaining -= extra
        else:
            chunks[i] = history[i][-remaining:]
            remaining -= len(chunks[i])

    prefix = [token for chunk in chunks for token in chunk]
    first = [tokenizer.cls_token_id, *prefix, tokenizer.sep_token_id]
    second = [*current, tokenizer.sep_token_id]
    ids = first + second
    types = [0] * len(first) + [1] * len(second)
    flags = {
        "current_truncated": len(current) < len(tokens[-1]),
        "history_truncated": len(prefix) < sum(map(len, history)),
        "previous_truncated": len(chunks[previous]) < len(history[previous]),
        "previous_dropped": not chunks[previous],
    }
    return ids, types, flags


def message_text(message, current):
    content = message["content"].strip()
    return content if current else f"{message['role']}: {content}"


def encode_messages(tokenizer, messages, limit, mode):
    texts = [message_text(m, i == len(messages) - 1) for i, m in enumerate(messages)]
    tokens = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    ids, types, _ = pack_messages(tokenizer, messages, tokens, limit, mode)
    return dict(input_ids=ids, token_type_ids=types, attention_mask=[1] * len(ids))
