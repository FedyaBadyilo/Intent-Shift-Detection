---
license: odc-by
language:
- ru
task_categories:
- text-classification
tags:
- dialogue
- intent-detection
- llm-annotation
size_categories:
- 100K<n<1M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
  - split: calibration
    path: data/calibration.parquet
  - split: test
    path: data/test.parquet
---

# Russian Intent Shift

Authors: Бадыло Федор, Голубев Дмитрий, Марфутенко Петр.

[Project code](https://github.com/FedyaBadyilo/Intent-Shift-Detection) · [Classifier](https://huggingface.co/intent-shift-research/ru-intent-shift-binary)

Version 0.1.0 is a collection of automatically annotated Russian dialogue transitions for detecting changes in a user's goal. Each row describes a user turn after the first turn in a dialogue. The decision uses the preceding conversation and the current user turn.

The release contains annotations and source identifiers. It does not contain dialogue text or annotation explanations. The labels are **LLM-generated**, and there is no independently human-annotated gold standard.

## Sources

The annotations refer to [WildChat RU](https://huggingface.co/datasets/ZeroAgency/ru-wildchat-v1/tree/3e57f16cd6a3660f4e4083d70e9e66abd634e704/data) and [RussianMultiWOZ](https://github.com/vonCount/Russian-MultiWOZ/tree/1bd77673533e568ba0746ee304f758296f8dc77f). Obtain the dialogue texts separately under the applicable source terms.

## Attribution and license

This annotation database is made available under [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). It contains source identifiers from [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M), released by its authors under ODC-BY, via the pinned WildChat RU subset. All 43,226 distinct WildChat conversation hashes referenced here were matched against the original WildChat-1M at revision `f12f35c1a0`. Cite the [WildChat paper](https://arxiv.org/abs/2405.01470) and [RussianMultiWOZ](https://github.com/vonCount/Russian-MultiWOZ/tree/1bd77673533e568ba0746ee304f758296f8dc77f) when using the corresponding sources. The pinned RussianMultiWOZ repository includes its [MIT notice](https://github.com/vonCount/Russian-MultiWOZ/blob/1bd77673533e568ba0746ee304f758296f8dc77f/LICENSE).

The license on this database covers the published annotation tables. Source dialogue texts are obtained separately and remain subject to their own terms.

## Splits

| Split | WildChat RU | RussianMultiWOZ | Total | Binary eligible | Positive targets |
|---|---:|---:|---:|---:|---:|
| train | 111,711 | 47,855 | 159,566 | 146,642 | 48,546 |
| validation | 6,828 | 3,149 | 9,977 | 9,181 | 3,152 |
| calibration | 7,100 | 3,206 | 10,306 | 9,490 | 3,248 |
| test | 14,033 | 6,369 | 20,402 | 18,805 | 6,254 |
| **Total** | **139,672** | **60,579** | **200,251** | **184,118** | **61,200** |

The release covers 53,554 dialogues. RussianMultiWOZ retains its original train and test splits after cleaning. Its original dev split is divided between validation and calibration. WildChat uses target proportions of 80%, 5%, 5% and 10%, respectively, with seed 42. Dialogues and identical inputs do not cross splits. Near-duplicates may remain.

Use validation to select models and thresholds, calibration to fit probability calibration, and test for final evaluation.

## Labels and fields

For binary route-check prediction, select rows with `eligible_binary=True` and use `target` as the label.

| Transition types | `shift` | `target` |
|---|---:|---:|
| NEW_RELATED, NEW_UNRELATED, ADD_GOAL, RETURN | 1 | 1 |
| CONTINUE, CLARIFY, REFINE, CORRECT, RETRY | 0 | 0 |
| SOCIAL, CANCEL | null | 0 |
| START, AMBIGUOUS | null | null |

`transition_type` is the transition category. `shift` is the semantic label and `target` is the binary route-check label. `domain` and `context_relevant` are additional LLM annotations. `model` and `prompt_version` are populated only when the source records contain that information.

The pair `(dialogue_id, message_index)` identifies a row. `source` identifies the corpus and `source_split` records the original RussianMultiWOZ split. `message_index` is zero-based among non-empty normalized user and assistant messages. `user_turn` is one-based.

For WildChat, `language` estimates the language of all user messages in the dialogue after code removal. Rows flagged `language_review=True` are excluded from the binary task. RussianMultiWOZ has no language filter.

## Loading and reconstructing inputs

```python
from itertools import chain
from pathlib import Path

from datasets import load_dataset
from intent_shift.corpus import multiwoz, wildchat
from intent_shift.inputs import attach_inputs

dataset = load_dataset(
    "intent-shift-research/ru-intent-shift",
    revision="v0.1.0",
    token=False,
)
sources = chain(
    multiwoz(Path("artifacts/raw/multiwoz")),
    wildchat(Path("artifacts/raw/wildchat")),
)
labels = (row for row in dataset["train"] if row["eligible_binary"])
for job, row in attach_inputs(sources, labels):
    messages, target = job.messages, row["target"]
```

This example requires the source files at the revisions linked above, the project package `intent_shift`, and `datasets`. The loader reconstructs the conversation through the current user turn and checks its SHA-256 against `input_group`. It includes earlier turns without annotations. WildChat IDs with repeated hashes use a suffix containing the zero-based global source row index.

Use only the reconstructed `messages` as model input. Annotation fields and dialogue-level metadata may reveal labels or information from later turns.

## Selection and limitations

Unsuccessful annotations and transitions with invalid dialogue history were excluded. The release also removes duplicate inputs and inputs with conflicting transition types. Some conversational data may remain multilingual or contain sensitive content, so apply source-specific safeguards when reconstructing text.

New RussianMultiWOZ annotations used `deepseek/deepseek-v4.1-flash-1017` with prompt version 0.3. The model and prompt version for earlier records are unknown. Automatic labels can contain systematic errors, and scores against them measure agreement with those labels. Differences between sources and annotation prompts may affect results.
