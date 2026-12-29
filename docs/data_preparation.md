# Сборка данных и повторная разметка

Для воспроизведения экспериментов используйте [зафиксированные метки](dataset_card.md) и восстановите входы из исходных корпусов. Команды ниже предназначены для сборки новой версии или проверки отдельных этапов.

## Разметка RussianMultiWOZ

Положите файлы корпуса `*dialogues*ru.json` в `artifacts/raw/multiwoz`. Для продолжения разметки подготовьте базовый JSONL с готовыми ответами. [Клиент](../intent_shift/annotation.py) использует OpenAI-совместимый Chat Completions с JSON-ответом. Задайте в локальном `.env` по образцу [файла настроек](../.env.example) переменные `OPENAI_API_KEY`, `OPENAI_BASE_URL` и `OPENAI_MODEL`. Параметр `--reasoning-effort` передаётся только при явном указании.

```bash
python -m intent_shift --multiwoz artifacts/raw/multiwoz \
  --base artifacts/base.jsonl --output artifacts/new.jsonl
```

Без `--live` команда подсчитывает очередь. При разметке с нуля опустите `--base`. Чтобы отправить платные запросы, добавьте `--live`. Первый запуск можно ограничить через `--limit 4 --workers 2`. Повторный запуск пропускает успешно размеченные ходы.

## Экспорт и сплиты

```bash
python -m intent_shift.export --source multiwoz \
  --root artifacts/raw/multiwoz \
  --checkpoint artifacts/base.jsonl --checkpoint artifacts/new.jsonl \
  --output artifacts/multiwoz.parquet
```

Каждый флаг `--checkpoint` добавляет файл. Пропущенный ход не получает обучающую строку. Его текст остаётся в префиксе последующих переходов. Для WildChat укажите `--source wildchat`, каталог исходных Parquet и соответствующие файлы разметки.

```bash
python -m intent_shift.release --wildchat artifacts/wildchat.parquet \
  --multiwoz artifacts/multiwoz.parquet --output artifacts/new-dataset/data
```

Тексты, промежуточные ответы разметчика и локальные артефакты не входят в опубликованный датасет. Для v0.1.0 сохранены фиксированные сплиты и ключи соединения. Детали полей и фильтров приведены в [карточке датасета](dataset_card.md).
