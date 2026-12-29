# Воспроизведение бинарной классификации

Опубликованные веса загружаются стандартными классами Transformers. Этот документ описывает подготовку входов, обучение и оценку.

## Протокол оценки

- Используем метку `target` для `eligible_binary=True`. Вход — текущий запрос и доступный на этот момент префикс с ролями. Идентификаторы, метаданные и поля разметки в модель не подаются.
- Для выбора чекпойнта и порога на validation усредняем F1 положительного класса по двум источникам с весами 50/50. Для оценок на test сохраняем тот же порог. Температуру и пороги принятия решений при классификации с отказом подбираем на calibration.
- Сравниваем константные и классические бейзлайны, E5 с логистической регрессией, zero-shot NLI и дообученные BERT-энкодеры. В модели с защитой контекста резервируем место для предыдущей пользовательской реплики. В вариантах переноса порог и модель выбираются на validation исходного корпуса.
- Сравнения по конфигурациям читаем вместе с фактически доступными повторами seed. Победитель — `optuna-00-seed2026`, эпоха 2, `ai-forever/ruBert-base`, лимит 512 токенов. Интервалы разницы метрик оцениваем парным бутстрэпом по диалогам.
- Отложенный test содержит 18 805 бинарных переходов. Для 29 тестовых AMBIGUOUS приводим распределение предсказаний без расчёта точности. Числа описывают согласие с автоматическими метками.

## Окружение и данные

Испытанное окружение — WSL, Python 3.14.4, RTX 5060, PyTorch 2.15.0 с CUDA 13.2 и BF16 для обучения. Для оценки и инференса используется FP32. Установите сборку PyTorch для своей системы, затем остальные [зависимости](../configs/training-requirements.txt).

```bash
python -m venv artifacts/train-env
artifacts/train-env/bin/python -m pip install -e '.[dev]'
artifacts/train-env/bin/python -m pip install -r configs/training-requirements.txt
```

Используйте копию разметки v0.1.0 из [карточки датасета](dataset_card.md) и сохраните четыре файла Parquet в `artifacts/v0.1.0/data/`. Исходные диалоги лежат в `artifacts/raw/wildchat/` и `artifacts/raw/multiwoz/`. Изменение текстов обнаруживается проверкой хешей префиксов.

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

Первый этап проверяет разбиение и готовит train и validation. Чтобы запустить обучение с опубликованными гиперпараметрами победителя отдельно, подготовьте конфигурацию из сводки и передайте её энкодеру.

```bash
artifacts/train-env/bin/python - <<'PYTHON'
import json
from pathlib import Path

report = json.loads(Path("docs/results/binary_summary.json").read_text())
config = {"defaults": {}, "runs": {report["winner"]: report["model_config"]}}
Path("artifacts/winner.json").write_text(json.dumps(config))
PYTHON
artifacts/train-env/bin/python -m intent_shift.encoder   --config artifacts/winner.json optuna-00-seed2026
```

[Модуль Optuna](../intent_shift/search.py) запускает расширенный поиск после подготовки исходных энкодеров. В опубликованный отчёт вошли шесть попыток, включая остановленные, три seed для Optuna-00 и два для Optuna-02. Повторный запуск полного поиска может дать другой набор завершённых повторов. Для воспроизведения метрик опубликованной модели используйте её зафиксированные веса.

Команда `evaluate --freeze-only` используется после завершения новых сравнений. Она фиксирует веса, порог классификации и правила отказа до получения итоговых предсказаний на test.

Для просмотра хода работы читайте `artifacts/results/experiments.csv` и журнал запущенной команды. MLflow использует локальную базу `artifacts/mlflow.db`. При необходимости её можно открыть в локальном браузере.

```bash
artifacts/train-env/bin/mlflow server --backend-store-uri sqlite:///artifacts/mlflow.db \
  --host 127.0.0.1 --port 5000
```

## Результаты и выпуск

[Ноутбук](../notebooks/binary_classification.ipynb) читает сводки из `docs/results/`. Он показывает общую таблицу, разброс по доступным seed, бутстрэп-интервалы, ошибки, перенос, вклад ответов ассистента, классификацию с отказом, калибровку и задержку. Для нового отчёта запустите `python -m intent_shift.training_report --execute-notebook` из обучающего окружения после итоговой оценки.

Релиз модели доступен на [Hugging Face](https://huggingface.co/intent-shift-research/ru-intent-shift-binary/tree/v1.0.0). Для проверенного инференса используйте тег `v1.0.0`, параметры подготовки входа и калибровку из `config.json`. Протокол, сводные метрики и хеш оценённых весов сохранены в [binary_summary.json](results/binary_summary.json).
