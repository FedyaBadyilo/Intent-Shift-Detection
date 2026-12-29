# Intent Shift Detection

Определяет, сменилась ли самостоятельная задача пользователя в новом сообщении диалога. Бинарная метка `1` означает смену задачи, `0` — продолжение. Подробные правила — в [описании задачи](problem_description.md).

## Установка

Нужен Python 3.11+. Установите зависимости из корня репозитория.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Разметка RussianMultiWOZ

Положите файлы корпуса `*dialogues*ru.json` в `artifacts/raw/multiwoz`. Для продолжения разметки подготовьте базовый JSONL с уже готовыми ответами. [Клиент](intent_shift/annotation.py) использует OpenAI-совместимый метод Chat Completions с JSON-ответом. Для платного запуска задайте в локальном `.env` по образцу [.env.example](.env.example) ключ `OPENAI_API_KEY`, адрес `OPENAI_BASE_URL` (включая версию API, например `https://api.openai.com/v1`) и идентификатор `OPENAI_MODEL`. Адрес и модель можно передать через `--base-url` и `--model`. Параметр `--reasoning-effort` отправляется только при явном указании.

Без `--live` команда только подсчитывает очередь. При разметке с нуля опустите `--base`.

```bash
python -m intent_shift --multiwoz artifacts/raw/multiwoz \
  --base artifacts/base.jsonl --output artifacts/new.jsonl
```

Чтобы отправить платные запросы, добавьте `--live`. Ограничьте первый запуск, например, `--limit 4 --workers 2`. Повторный запуск пропускает успешно размеченные ходы. Ошибки и таймауты тоже могут тарифицироваться. Стоимость проверяйте у провайдера.

## Экспорт

Объедините исходный checkpoint и новые ответы при экспорте. Каждый флаг `--checkpoint` добавляет один файл. Пропущенный ход не получает обучающую строку, его текст сохраняется в истории последующих запросов.

```bash
python -m intent_shift.export --source multiwoz \
  --root artifacts/raw/multiwoz \
  --checkpoint artifacts/base.jsonl --checkpoint artifacts/new.jsonl \
  --output artifacts/multiwoz.parquet
```

Для WildChat положите исходные Parquet-файлы в `artifacts/raw/wildchat` и замените `--source`, `--root` и `--checkpoint` соответствующими значениями. Файлы в `artifacts/` локальные и не входят в Git.

## Обучение бинарного классификатора

[Порядок запуска и воспроизведения](docs/binary_training_run.md) описывает подготовку окружения, очередь экспериментов, оценку и приватный выпуск модели. [Ноутбук](notebooks/binary_classification.ipynb) читает агрегированные результаты.

## Структура

- `intent_shift/` — построение входов, разметка, пакетный запуск и экспорт.
- `problem_description.md` — семантические правила и бинарная цель.
- `docs/checkpoint_audit.md` — аудит исходного checkpoint.
- `notebooks/` — исследовательский EDA.

## Сборка датасета

После экспорта обоих корпусов создайте отдельный каталог для новой версии. Команда работает локально.

```bash
python -m intent_shift.release --wildchat artifacts/wildchat.parquet \
  --multiwoz artifacts/multiwoz.parquet --output artifacts/v0.1.0/data
```

В [карточке v0.1.0](docs/dataset_card.md) описаны части, фильтры, версии исходных корпусов и пример восстановления входов через [attach_inputs](intent_shift/inputs.py). Для чтения с Hugging Face дополнительно установите `datasets`. Для бинарной задачи используйте `eligible_binary` и `target`.
