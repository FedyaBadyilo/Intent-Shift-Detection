# Intent Shift Detection

Бинарный классификатор определяет, вводит ли новая реплика самостоятельную задачу пользователя, добавляет цель или возвращает к прежней цели. На вход подаются реплики пользователя и ассистента до оцениваемой реплики включительно. Первый ход пользователя находится вне задачи.

[Модель RuBERT на Hugging Face](https://huggingface.co/intent-shift-research/ru-intent-shift-binary) · [Датасет с разметкой](https://huggingface.co/datasets/intent-shift-research/ru-intent-shift) · [Инструкция воспроизведения](docs/binary_training_run.md)

## Быстрый запуск

В окружении Python 3.11+ установите проект и библиотеки инференса из корня репозитория.

```bash
python -m pip install . torch transformers
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent_shift.model_input import encode_messages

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
batch = {name: torch.tensor([values]) for name, values in encoded.items()}
with torch.inference_mode():
    logits = model(**batch).logits[0].double()
    p_shift = torch.sigmoid((logits[1] - logits[0]) / calibration["temperature"]).item()

label = "SHIFT" if p_shift >= calibration["probability_threshold"] else "NO_SHIFT"
print({"label": label, "p_shift": p_shift})
```

## Результаты на отложенном тесте

| Источник | Переходов | F1 SHIFT | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| WildChat RU | 12 438 | 0,8087 | 0,7982 | 0,8196 |
| RussianMultiWOZ | 6 367 | 0,8655 | 0,8708 | 0,8603 |
| Объединённая выборка | 18 805 | 0,8213 | 0,8140 | 0,8287 |

Среднее F1 SHIFT по двум источникам составило **0,8371**. Метрики показывают согласие с автоматической разметкой. Независимой тестовой выборки с человеческими метками нет. Дополнительные эксперименты, интервалы и калибровка описаны в [ноутбуке оценки](notebooks/binary_classification.ipynb) и [таблице метрик](docs/results/binary_metrics.csv).

## Данные и воспроизведение

- [Карточка датасета](docs/dataset_card.md) описывает 200 251 размеченный переход, версии источников, сплиты и восстановление диалогов. Для бинарной задачи используйте `target` для строк с `eligible_binary=True`.
- [Правила разметки](problem_description.md) определяют смену задачи и типы переходов. [Пайплайн разметки и экспорта](docs/data_preparation.md) нужен для сборки новой версии.
- [Аудит разметки](notebooks/annotation_agreement.ipynb) содержит независимое сравнение LLM на 1 000 переходах и агрегированный разбор 47 расхождений WildChat. Для повторного запуска установите `python -m pip install -e '.[research]'`.
- [Протокол и команды обучения](docs/binary_training_run.md) описывают вход модели, оценку, абляции, перенос и воспроизведение экспериментов.

Для проверки кода установите `python -m pip install -e '.[dev]'`, затем запустите `python -m pytest` и `python -m ruff check .`.

## Авторы и лицензии

Бадыло Федор, Голубев Дмитрий, Марфутенко Петр. [Файл для цитирования](CITATION.cff).

Код проекта распространяется по [MIT](LICENSE). Условия распространения весов и источники разметки указаны в [карточке модели](https://huggingface.co/intent-shift-research/ru-intent-shift-binary) и [карточке датасета](docs/dataset_card.md).
