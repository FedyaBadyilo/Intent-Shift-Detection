---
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

# Russian Intent Shift · v0.1.0

В каждой строке размечена одна пользовательская реплика начиная со второй. Задача — заметить появление новой самостоятельной цели с учётом всей истории до текущей реплики включительно. В файлах хранятся метки и ключи для соединения с исходными корпусами. Тексты диалогов, объяснения разметчика и данные учётных записей в поставку не входят.

## Состав

| Часть | WildChat RU | RussianMultiWOZ | Всего | Для бинарной задачи | Из них положительных |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 111 711 | 47 855 | 159 566 | 146 642 | 48 546 |
| validation | 6 828 | 3 149 | 9 977 | 9 181 | 3 152 |
| calibration | 7 100 | 3 206 | 10 306 | 9 490 | 3 248 |
| test | 14 033 | 6 369 | 20 402 | 18 805 | 6 254 |
| **Всего** | **139 672** | **60 579** | **200 251** | **184 118** | **61 200** |

53 554 диалога. Для обучения, подбора порога, калибровки и оценки бинарного классификатора выбирайте строки с `eligible_binary=True`. Для подбора модели и порога используйте validation, для калибровки вероятностей — calibration. Сохраните test для итоговой оценки.

## Метки

- `transition_type` — категория перехода. `shift` — исходная семантическая метка, `target` — бинарная цель проверки маршрута.
- У `NEW_RELATED`, `NEW_UNRELATED`, `ADD_GOAL` и `RETURN` обе метки равны 1. У `CONTINUE`, `CLARIFY`, `REFINE`, `CORRECT` и `RETRY` обе равны 0.
- Для `SOCIAL` и `CANCEL` значение `shift` пустое, а `target` равно 0. Для `START` и `AMBIGUOUS` обе метки пустые. В тесте 29 примеров `AMBIGUOUS`, их можно анализировать отдельно без расчёта точности.
- `domain` и `context_relevant` — дополнительные оценки LLM. `model` и `prompt_version` заполнены только при наличии сведений в исходных данных. `annotation_status` равен `ok`, `valid_prefix` равен true.
- `language` — оценка языка по пользовательским сообщениям всего диалога WildChat после удаления фрагментов кода. У 13 728 строк `language_review=True` из-за другого или неопределённого языка. Эти строки исключены из бинарной задачи. Для RussianMultiWOZ языкового фильтра нет.

## Как получить вход модели

Скачайте [RussianMultiWOZ](https://github.com/vonCount/Russian-MultiWOZ/tree/1bd77673533e568ba0746ee304f758296f8dc77f) и [WildChat RU](https://huggingface.co/datasets/ZeroAgency/ru-wildchat-v1/tree/3e57f16cd6a3660f4e4083d70e9e66abd634e704/data) в указанных ревизиях с учётом условий каждого источника. Следующий пример использует пакет проекта `intent_shift`, библиотеку `datasets` и доступ к приватному репозиторию. Укажите его идентификатор в переменной окружения `DATASET_ID` и задайте `HF_TOKEN`.

```python
import os
from itertools import chain
from pathlib import Path
from datasets import load_dataset
from intent_shift.corpus import multiwoz, wildchat
from intent_shift.inputs import attach_inputs

data = load_dataset(os.environ["DATASET_ID"], revision="v0.1.0", token=True)
sources = chain(multiwoz(Path("artifacts/raw/multiwoz")), wildchat(Path("artifacts/raw/wildchat")))
labels = (row for row in data["train"] if row["eligible_binary"])
for job, row in attach_inputs(sources, labels):
    messages, target = job.messages, row["target"]
```

Используйте только `messages` как признаки модели. Остальные поля могут содержать ответы разметчика или информацию о будущих ходах.

`source` задаёт корпус, `source_split` — исходную часть RussianMultiWOZ. Ключ — пара `(dialogue_id, message_index)`. Идентификатор содержит префикс `multiwoz:` или `wildchat:` и исходный ID или conversation_hash. Повторный hash получает суффикс `#` с глобальным номером строки с нуля при обходе файлов в порядке имён. В WildChat пропускаются роли system и tool. В RussianMultiWOZ USER и SYSTEM соответствуют user и assistant. Удаляются крайние пробелы. `message_index` отсчитывает непустые сообщения обеих ролей с нуля, `user_turn` — реплики пользователя с единицы. Восстанавливайте историю по первоисточнику, включая ходы с пропущенными метками. `attach_inputs` сверяет SHA-256 истории по полю `input_group`.

## Отбор и ограничения

Исключены 923 перехода WildChat без успешной разметки и 2 310 размеченных переходов с нарушениями структуры истории. Всего после этих проверок было 200 862 строки. При устранении повторов удалены ещё 611 строк. Нормализованные диалоги (`dialogue_group`), идентификаторы диалогов и точные входы не пересекаются между частями. Входы с противоречивыми типами исключены. При пересечении входов между частями из части с меньшим приоритетом исключается весь затронутый диалог. Приоритет у test, затем validation, calibration и train. Семантически близкие перефразировки могут остаться.

RussianMultiWOZ сохраняет исходные train и test после очистки. Исходный dev поделён примерно поровну между validation и calibration. Для WildChat целевые доли составляют 80/5/5/10 процентов соответственно для train, validation, calibration и test. Разбиение детерминировано по хешу нормализованного диалога с seed 42.

Метки получены автоматически. Для новых ответов RussianMultiWOZ использована deepseek/deepseek-v4.1-flash-1017 с инструкцией 0.3. Модель и версия инструкции старых записей неизвестны. Независимой ручной разметки нет. Метрики показывают согласие с автоматическими метками. Различия между корпусами и версиями инструкции могут влиять на результаты.
