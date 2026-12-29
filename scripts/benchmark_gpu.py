"""Measure fine-tuning throughput on a deterministic train subset. No test access."""

import argparse
import json
import random
from collections import Counter
from itertools import chain
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_shift.corpus import multiwoz, wildchat
from intent_shift.inputs import attach_inputs

DATA = Path("artifacts")
OUT = DATA / "benchmark"
MODELS = {
    "tiny": ("cointegrated/rubert-tiny2", "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"),
    "base": ("ai-forever/ruBert-base", "05f37a2ca9e333fd18f30cd0c96c68d274793c69"),
}
BATCH = 32


def prepare(n):
    columns = [
        "dialogue_id",
        "message_index",
        "user_turn",
        "target",
        "eligible_binary",
        "input_group",
    ]
    rows = pq.read_table(DATA / "v0.1.0/data/train.parquet", columns=columns).to_pylist()
    eligible = [r for r in rows if r["eligible_binary"]]
    selected = random.Random(42).sample(eligible, n)
    sources = chain(multiwoz(DATA / "raw/multiwoz"), wildchat(DATA / "raw/wildchat"))
    examples = []
    for job, row in attach_inputs(sources, selected):
        history = "\n".join(f"{m.role}: {m.content}" for m in job.messages[-7:-1])
        examples.append((history, job.messages[-1].content, row["target"], job.source))
    random.Random(42).shuffle(examples)
    assert len(examples) == n
    return examples, len(eligible)


def encode(examples, tokenizer):
    start = perf_counter()
    # Cache tokens once, then vary the context window without re-tokenizing.
    history, current, labels, _ = zip(*examples, strict=True)
    left = tokenizer(list(history), add_special_tokens=False, verbose=False)["input_ids"]
    right = tokenizer(list(current), add_special_tokens=False, verbose=False)["input_ids"]
    return list(zip(left, right, labels, strict=True)), perf_counter() - start


def pack(row, limit, tokenizer):
    history, current, label = row
    budget = limit - 3
    if len(current) > budget - 32:
        keep = budget - 32
        current = current[: keep // 2] + current[-(keep - keep // 2) :]
    history = history[-(budget - len(current)) :]
    first = [tokenizer.cls_token_id, *history, tokenizer.sep_token_id]
    second = [*current, tokenizer.sep_token_id]
    return dict(
        input_ids=first + second,
        token_type_ids=[0] * len(first) + [1] * len(second),
        attention_mask=[1] * (len(first) + len(second)),
        labels=label,
    )


def batches(rows, micro, tokenizer):
    # Shuffle length buckets to include both short and long inputs in each timing window.
    rows = sorted(rows, key=lambda x: len(x["input_ids"]))
    result = [
        tokenizer.pad(rows[i : i + micro], padding=True, pad_to_multiple_of=8, return_tensors="pt")
        for i in range(0, len(rows), micro)
    ]
    random.Random(123).shuffle(result)
    return result


def measure(model, optimizer, data, micro):
    accumulation = BATCH // micro

    def step(parts):
        optimizer.zero_grad(set_to_none=True)
        for part in parts:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**{k: v.cuda() for k, v in part.items()}).loss / accumulation
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return loss.detach()

    model.train()
    torch.cuda.reset_peak_memory_stats()
    longest = max(data, key=lambda x: x["input_ids"].shape[1])
    for _ in range(3):
        step([longest] * accumulation)
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(0, len(data), accumulation):
        last = step(data[i : i + accumulation])
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert torch.isfinite(last).item()
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(**{k: v.cuda() for k, v in longest.items()})
        torch.cuda.synchronize()
        start = perf_counter()
        for part in data:
            model(**{k: v.cuda() for k, v in part.items()})
        torch.cuda.synchronize()
        inference = perf_counter() - start
    return dict(
        train_s=elapsed,
        eval_s=inference,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512])
    args = parser.parse_args()
    if (
        args.micro not in [1, 2, 4, 8, 16, 32]
        or args.steps < 1
        or not all(64 <= n <= 512 for n in args.lengths)
    ):
        parser.error("Use a microbatch dividing 32 and lengths in [64,512]")
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True, parents=True)
    name, rev = MODELS[args.model]
    n = args.steps * BATCH
    started = perf_counter()
    examples, total = prepare(n)
    prep_s = perf_counter() - started
    tokenizer = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=True)
    tokens, tok_s = encode(examples, tokenizer)
    counts = Counter(r[-1] for r in examples)
    print(name, counts, prep_s, tok_s, flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, revision=rev, local_files_only=True, weights_only=True, use_kernels=False
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
    for length in args.lengths:
        torch.cuda.empty_cache()
        start = perf_counter()
        rows = [pack(r, length, tokenizer) for r in tokens]
        data = batches(rows, args.micro, tokenizer)
        pack_s = perf_counter() - start
        result = measure(model, optimizer, data, args.micro)
        result.update(
            model=name,
            revision=rev,
            params=model.num_parameters(),
            sources=counts,
            prep_s=prep_s,
            tokenize_s=tok_s,
            pack_s=pack_s,
            micro=args.micro,
            batch=BATCH,
            steps=args.steps,
            limit=length,
            mean_padded=mean(x["input_ids"].shape[1] for x in data),
            max_padded=max(x["input_ids"].shape[1] for x in data),
            examples_s=n / result["train_s"],
            epoch_min=total * result["train_s"] / n / 60,
            validation_s=9181 * result["eval_s"] / n,
        )
        with TemporaryDirectory(dir=OUT) as directory:
            start = perf_counter()
            model.save_pretrained(directory)
            result["save_s"] = perf_counter() - start
        print(json.dumps(result), flush=True)
        path = OUT / f"{args.model}-{length}-b{args.micro}-s{args.steps}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
