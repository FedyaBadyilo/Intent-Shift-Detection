"""Package, verify and optionally publish the frozen private model release."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

from . import model_input
from .evaluate import FROZEN, TEST_RESULT, checkpoint_file, checksum
from .experiment_log import RESULTS, atomic_json
from .training_data import ARTIFACTS

REPO = "intent-shift-research/ru-intent-shift-binary"
TAG = "v1.0.0"
RELEASE_DIR = ARTIFACTS / "model-release" / TAG
ALLOWED_TOKENIZER = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)
LICENSES = {"ai-forever/ruBert-base": "apache-2.0", "cointegrated/rubert-tiny2": "mit"}
MIT = """MIT License

Copyright (c) the authors of cointegrated/rubert-tiny2

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
EXAMPLE = """
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "intent-shift-research/ru-intent-shift-binary"
tokenizer = AutoTokenizer.from_pretrained(repo, revision="v1.0.0")
model = AutoModelForSequenceClassification.from_pretrained(repo, revision="v1.0.0").eval()
settings = model.config.intent_shift_input
calibration = model.config.intent_shift_calibration

messages = [
    {"role": "user", "content": "Подбери гостиницу в Казани."},
    {"role": "assistant", "content": "На какие даты вам нужен номер?"},
    {"role": "user", "content": "Напиши приглашение на школьный концерт."},
]
encoded = encode_messages(tokenizer, messages, settings["limit"], settings["mode"])
inputs = {name: torch.tensor([value]) for name, value in encoded.items()}
with torch.inference_mode():
    logits = model(**inputs).logits[0].double()
    p_shift = torch.sigmoid((logits[1] - logits[0]) / calibration["temperature"]).item()
label = "SHIFT" if p_shift >= calibration["probability_threshold"] else "NO_SHIFT"
print({"p_shift": p_shift, "label": label})
"""
FINE_TUNE = """
# Shape [N, T], with binary labels 0 (NO_SHIFT) and 1 (SHIFT).
next_messages = [*messages[:2], {"role": "user", "content": "С пятницы по воскресенье."}]
examples = [
    encode_messages(tokenizer, item, settings["limit"], settings["mode"])
    for item in (messages, next_messages)
]
batch = tokenizer.pad(examples, padding=True, return_tensors="pt")
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
loss = model(**batch, labels=torch.tensor([1, 0])).loss
loss.backward()
optimizer.step()
optimizer.zero_grad()
model.save_pretrained("my-intent-shift-model")
tokenizer.save_pretrained("my-intent-shift-model")
"""
SMOKE = """
import json
from pathlib import Path

assert model.config.id2label == {0: "NO_SHIFT", 1: "SHIFT"}
assert 0 <= p_shift <= 1
assert set(batch) >= {"input_ids", "attention_mask", "token_type_ids"}
assert torch.isfinite(loss)
assert not torch.equal(before, model.classifier.weight.detach().cpu())
fresh = AutoModelForSequenceClassification.from_pretrained(
    "my-intent-shift-model", local_files_only=True
).eval()
with torch.inference_mode():
    assert torch.isfinite(fresh(**inputs).logits).all()
Path("verified.json").write_text(json.dumps({"probability": p_shift, "label": label}))
"""


def source_for_card():
    source = Path(model_input.__file__).read_text()
    return source[source.index("def head_tail") :].rstrip()


def model_card(frozen, test, license_id):
    run = frozen["winner"]
    entry = frozen["entries"][run]
    cfg, cal = entry["config"], frozen["calibration"]
    result = test["models"][run]
    table = "\n".join(
        f"| {title} | {result[key]['n']:,} | {result[key]['f1']:.4f} | "
        f"{result[key]['precision']:.4f} | {result[key]['recall']:.4f} | {result[key]['ap']:.4f} |"
        for key, title in (
            ("all", "Pooled"),
            ("wildchat", "WildChat"),
            ("multiwoz", "RussianMultiWOZ"),
        )
    )
    return f"""---
license: {license_id}
language:
- ru
pipeline_tag: text-classification
library_name: transformers
base_model: {cfg["model"]}
datasets:
- intent-shift-research/ru-intent-shift
tags:
- dialogue
- intent-shift
---

# Russian intent shift classifier

This single BERT classifier estimates whether the current user turn introduces a separate task,
adds a goal, or returns to an inactive goal. Give it the user and assistant messages through the
current user turn. The first user turn is outside the task. Labels are 0 (NO_SHIFT) and 1 (SHIFT).

Fine-tuned from [{cfg["model"]}](https://huggingface.co/{cfg["model"]}/tree/{cfg["revision"]})
using [Russian Intent Shift v0.1.0](https://huggingface.co/datasets/intent-shift-research/ru-intent-shift/tree/{frozen["dataset_revision"]}).
The [training code and configuration](https://github.com/FedyaBadyilo/Intent-Shift-Detection/tree/feature/binary-classification)
record the selected run as `{run}`, epoch {entry["best_epoch"]}, with input mode
`{cfg["mode"]}` and a {cfg["limit"]}-token limit.

## Held-out evaluation

| Source | Examples | SHIFT F1 | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|---:|
{table}

The mean of per-source SHIFT F1 is **{result["s"]:.4f}**. The common decision threshold was
selected on validation. Temperature {cal["temperature"]:.8g} was fitted on calibration. The
calibrated probability threshold is {cal["probability_threshold"]:.12g}. The exact values are in
`config.json`.

The optional abstention cutoffs in `intent_shift_selective` were fixed on calibration.
For a probability `p` and decision threshold `t`, confidence is `(p - t) / (1 - t)`
on the SHIFT side and `(t - p) / t` on the NO_SHIFT side. A routing system can pass
requests below its chosen confidence cutoff to a stronger model or ask for clarification.
Estimate coverage and error rates on a held-out sample of the deployment stream.

The dataset uses automatic LLM annotation. The scores measure agreement with those labels. They
may change with the dialogue domain, the annotation guidelines, or the positive-class frequency.
Ambiguous turns were considered separately. Multi-goal requests and incremental parts of the
same task can be difficult to distinguish. Check calibration and threshold suitability on your
own held-out conversations before using predictions in a routing workflow.

## Inference

Install PyTorch and Transformers. Verified with Transformers 5.27.1 and PyTorch 2.15.0.
Authenticate with `hf auth login` for access to this private model. The snippet uses the same
role formatting and token budget as training.

```python
{source_for_card()}

{EXAMPLE.strip()}
```

## Fine-tuning

Use the same input formatting and make dialogue-level train, validation and calibration splits.
This example runs one update on synthetic inputs. After fine-tuning, estimate a fresh temperature
and threshold on your held-out labels.

```python
{FINE_TUNE.strip()}
```

The upstream encoder and tokenizer retain their original attribution and license. These weights
include a new binary head and task-specific fine-tuning.
"""


def package_model():
    frozen, test = (json.loads(path.read_text()) for path in (FROZEN, TEST_RESULT))
    name = frozen["winner"]
    entry = frozen["entries"][name]
    weight = checkpoint_file(name, entry)
    if checksum(weight) != entry["sha256"]:
        raise RuntimeError("The tested checkpoint has changed")
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ["model.safetensors", *ALLOWED_TOKENIZER]:
        source = weight.parent / filename
        if source.exists():
            shutil.copyfile(source, RELEASE_DIR / filename)
    config = json.loads((weight.parent / "config.json").read_text())
    cal = frozen["calibration"]
    config["intent_shift_calibration"] = {
        key: cal[key] for key in ("temperature", "logit_threshold", "probability_threshold")
    }
    config["intent_shift_selective"] = frozen["selective"]
    atomic_json(RELEASE_DIR / "config.json", config)
    license_id = LICENSES[entry["config"]["model"]]
    license_text = (
        MIT if license_id == "mit" else Path("/usr/share/common-licenses/Apache-2.0").read_text()
    )
    (RELEASE_DIR / "LICENSE").write_text(license_text)
    (RELEASE_DIR / "README.md").write_text(model_card(frozen, test, license_id))
    return [
        filename
        for filename in [
            "config.json",
            "README.md",
            "LICENSE",
            "model.safetensors",
            *ALLOWED_TOKENIZER,
        ]
        if (RELEASE_DIR / filename).exists()
    ]


def isolated_smoke(model_path):
    with TemporaryDirectory(prefix="intent-shift-smoke-", dir=ARTIFACTS.resolve()) as directory:
        root = Path(directory)
        example = EXAMPLE.replace('repo = "' + REPO + '"', f"repo = {str(model_path.resolve())!r}")
        example = example.replace(', revision="v1.0.0"', ", local_files_only=True")
        fine_tune = FINE_TUNE.replace(
            "model.train()",
            "before = model.classifier.weight.detach().cpu().clone()\nmodel.train()",
        )
        script = root / "smoke.py"
        script.write_text(source_for_card() + "\n" + example + fine_tune + SMOKE)
        env = os.environ | {
            "HF_HUB_OFFLINE": "1",
            "USE_HUB_KERNELS": "0",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "2",
        }
        subprocess.run([sys.executable, "-I", str(script)], cwd=root, env=env, check=True)
        return json.loads((root / "verified.json").read_text())


def verify_download(api, revision, files, local_hashes):
    with TemporaryDirectory(prefix="clean-hf-cache-", dir=ARTIFACTS.resolve()) as cached:
        path = Path(
            snapshot_download(
                REPO,
                revision=revision,
                token=api.token,
                allow_patterns=files,
                cache_dir=cached,
            )
        )
        downloaded = {name: checksum(path / name) for name in files}
        if downloaded != local_hashes:
            raise RuntimeError(f"Unexpected model artifact hashes for {revision}")
        return isolated_smoke(path)


def publish(files, local):
    token = dotenv_values(".env").get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is absent")
    api = HfApi(token=token)
    try:
        info = api.model_info(REPO)
    except RepositoryNotFoundError:
        api.create_repo(REPO, repo_type="model", private=True, exist_ok=False)
        info = api.model_info(REPO)
    if not info.private:
        raise RuntimeError("Release requires a private target repository")
    hashes = {name: checksum(RELEASE_DIR / name) for name in files}
    try:
        tagged = api.model_info(REPO, revision=TAG)
    except RevisionNotFoundError:
        contents = set(api.list_repo_files(REPO, revision=info.sha)) - {".gitattributes"}
        if not contents:
            commit = api.upload_folder(
                repo_id=REPO,
                repo_type="model",
                folder_path=RELEASE_DIR,
                allow_patterns=files,
                parent_commit=info.sha,
                commit_message="Release evaluated binary classifier v1.0.0",
            )
            revision = commit.oid
        elif contents == set(files):
            revision = info.sha
            verify_download(api, revision, files, hashes)
        else:
            raise RuntimeError(
                "Model repository contains an unexpected set of existing files"
            ) from None
        api.create_tag(REPO, tag=TAG, revision=revision, repo_type="model", exist_ok=False)
        tagged = api.model_info(REPO, revision=TAG)
    allowed_remote = set(api.list_repo_files(REPO, revision=tagged.sha)) - {".gitattributes"}
    if allowed_remote != set(files) or not tagged.private:
        raise RuntimeError("Tag does not have the expected private file set")
    try:
        weight_url = hf_hub_url(REPO, "model.safetensors", revision=TAG)
        get_hf_file_metadata(weight_url, token=False)
    except RepositoryNotFoundError:
        pass
    else:
        raise RuntimeError("An unauthenticated request could access the weight file")
    remote = verify_download(api, TAG, files, hashes)
    if (
        remote["label"] != local["label"]
        or abs(remote["probability"] - local["probability"]) > 1e-7
    ):
        raise RuntimeError("Tagged model differs from local smoke test")
    atomic_json(
        RESULTS / "release.json",
        dict(
            repository=REPO,
            tag=TAG,
            revision=tagged.sha,
            private=tagged.private,
            anonymous_weights_blocked=True,
            files=hashes,
            smoke=remote,
            fine_tune_smoke_passed=True,
        ),
    )
    print(f"Verified private release {REPO}@{TAG} ({tagged.sha})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    files = package_model()
    local = isolated_smoke(RELEASE_DIR)
    if args.publish:
        publish(files, local)
    else:
        print(f"Verified release package at {RELEASE_DIR}", flush=True)
