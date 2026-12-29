# Воспроизведение бинарной классификации

[Протокол экспериментов](binary_training_plan.md) фиксирует выборки, метрики, порядок сравнения и критерии выпуска. Минимальный интерфейс модели использует стандартные классы Transformers. Локальный код нужен для воспроизведения экспериментов и подготовки отчёта.

## Окружение и данные

Испытанное окружение — WSL, Python 3.14.4, RTX 5060, PyTorch 2.15.0 с CUDA 13.2 и BF16 для обучения. Для оценки и инференса используется FP32. Установите сборку PyTorch для своей системы, затем остальные [зависимости](../configs/training-requirements.txt).

```bash
python -m venv artifacts/train-env
artifacts/train-env/bin/python -m pip install -e '.[dev]'
artifacts/train-env/bin/python -m pip install -r configs/training-requirements.txt
```

Используйте копию разметки v0.1.0 из [карточки датасета](dataset_card.md) и сохраните её четыре файла в `artifacts/v0.1.0/data/`. Исходные диалоги лежат в `artifacts/raw/wildchat/` и `artifacts/raw/multiwoz/`. Изменение текстов обнаруживается проверкой хешей префиксов.

Кэш Hugging Face по умолчанию находится в `artifacts/hf-cache`. Скачайте конфигурацию, токенизатор и веса по ревизиям из [первой очереди](../configs/binary_first.json) и [внешних бейзлайнов](../intent_shift/external_baselines.py). Для загрузки файлов публичных моделей подходит `hf download REPO --revision COMMIT` с установленным `HF_HOME`. Зафиксированные версии E5 и NLI распространяются по MIT. Для zero-shot используется [многоязычная mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli), поскольку в карточке RuBERT NLI из первоначального плана лицензия не указана.

## Локальная очередь

```bash
bash scripts/run_binary.sh
```

Скрипт выполняет CPU-бейзлайны, обучение энкодеров, замороженные внешние бейзлайны, перенос, абляции ответов ассистента, калибровку, тест и сборку отчёта с классификацией с отказом. По завершённым прогонам балансировки и Optuna он использует доступные сохранённые результаты. Новые попытки Optuna и повторы seed исключены из очереди. Повторный запуск использует сохранённые результаты и состояния на границе эпох. Длинные этапы выполняются из терминала. Файл блокировки предотвращает второй запуск.

Для отдельных этапов используйте соответствующий модуль с тем же окружением и кэшем.

```bash
export HF_HOME="$PWD/artifacts/hf-cache" USE_HUB_KERNELS=0
export PYTORCH_ALLOC_CONF=expandable_segments:True
artifacts/train-env/bin/python -m intent_shift.training_data
artifacts/train-env/bin/python -m intent_shift.encoder tiny-standard base-standard
artifacts/train-env/bin/python -m intent_shift.evaluate --freeze-only
```

Первый этап проверяет разбиение и готовит train и validation. Команда `evaluate --freeze-only` используется после завершения новых сравнений. Она фиксирует веса, порог классификации и правила отказа до получения итоговых предсказаний на test.

Для просмотра хода работы читайте `artifacts/results/experiments.csv` и журнал запущенной команды. MLflow использует локальную базу `artifacts/mlflow.db`. При необходимости её можно открыть в локальном браузере.

```bash
artifacts/train-env/bin/mlflow server --backend-store-uri sqlite:///artifacts/mlflow.db \
  --host 127.0.0.1 --port 5000
```

## Результаты и выпуск

[Ноутбук](../notebooks/binary_classification.ipynb) читает сводки из `docs/results/`. Он показывает общую таблицу, разброс по доступным seed, бутстрэп-интервалы, ошибки, перенос, вклад ответов ассистента, классификацию с отказом, калибровку и задержку. Для нового отчёта запустите `python -m intent_shift.training_report --execute-notebook` из обучающего окружения после итоговой оценки.

Пакет победителя собирается в `artifacts/model-release/v1.0.0/`. Команда `python -m intent_shift.model_release --publish` загружает его в приватный репозиторий с проверкой тега, файлов и дообучения из загруженной копии. Для неё требуется `HF_TOKEN` в локальном `.env` и право записи в организацию. Этап публикации в общей очереди включается аргументом `--publish`.
