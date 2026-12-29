"""Write aggregate report artifacts and execute the analysis notebook."""

import argparse
import csv
import json
from pathlib import Path

from .evaluate import FROZEN, TEST_RESULT, checkpoint_file
from .experiment_log import RESULTS, atomic_json

REPORT = Path("docs/results")
NOTEBOOK = Path("notebooks/binary_classification.ipynb")


def write_report():
    frozen, test = (json.loads(path.read_text()) for path in (FROZEN, TEST_RESULT))
    columns = [
        "run",
        "model",
        "revision",
        "seed",
        "mode",
        "train_source",
        "limit",
        "best_epoch",
        "label_access",
        "threshold",
        "validation_s",
        "validation_source_f1",
        "test_s",
        "source",
        "n",
        "positive",
        "tp",
        "fp",
        "fn",
        "tn",
        "f1",
        "precision",
        "recall",
        "macro_f1",
        "ap",
        "brier",
        "log_loss",
        "ece",
    ]
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "binary_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for name, result in test["models"].items():
            entry = frozen["entries"][name]
            origin = entry["config"].get("train_source")
            for source, metrics in result.items():
                if source == "s":
                    continue
                metadata = dict(
                    run=name,
                    source=source,
                    validation_s=None if origin else entry["validation"]["s"],
                    validation_source_f1=entry["validation"][origin]["f1"] if origin else None,
                    test_s=result["s"],
                    best_epoch=entry.get("best_epoch"),
                    label_access=(
                        "fixed"
                        if name == "nli-zero-shot"
                        else "train prior"
                        if name in {"majority", "random-prior"}
                        else "fixed"
                        if name == "always-shift"
                        else "validation threshold"
                        if name.startswith(("cosine-", "nli-"))
                        else "training and validation"
                    ),
                    threshold=entry["threshold"],
                    **entry["config"],
                )
                writer.writerow({k: (metadata | metrics).get(k) for k in columns})
    name = frozen["winner"]
    chosen = test["models"][name]
    winner = frozen["entries"][name]
    trials = None
    if (RESULTS.parent / "optuna.db").exists():
        import optuna

        storage = f"sqlite:///{(RESULTS.parent / 'optuna.db').resolve()}"
        study = optuna.load_study(study_name="binary-encoder-v1", storage=storage)
        trials = [
            dict(
                number=t.number,
                state=t.state.name,
                value=t.value,
                params=t.params,
                intermediate=t.intermediate_values,
            )
            for t in study.trials
        ]
    trained = {}
    for run in frozen["models"]:
        result = json.loads((RESULTS / run / "metrics.json").read_text())
        trained[run] = {
            k: result[k] for k in ("sampling", "truncation", "train_seconds", "peak_mib")
        }
    release_path = RESULTS / "release.json"
    release = json.loads(release_path.read_text()) if release_path.exists() else None
    verification = (
        {
            key: release[key]
            for key in ("repository", "tag", "revision", "private", "fine_tune_smoke_passed")
        }
        if release
        else None
    )
    report = dict(
        winner=name,
        dataset_revision=frozen["dataset_revision"],
        release=verification,
        model_config=winner["config"],
        best_epoch=winner["best_epoch"],
        weight_sha256=winner["sha256"],
        weight_mib=checkpoint_file(name, winner).stat().st_size / 2**20,
        temperature=frozen["calibration"]["temperature"],
        threshold=frozen["calibration"]["probability_threshold"],
        logit_threshold=frozen["calibration"]["logit_threshold"],
        finalist_summary=test["finalist_summary"],
        ablations=test["ablations"],
        transfer=test["transfer"],
        selective=test["selective"],
        comparisons=test["comparisons"],
        ambiguous=test["ambiguous"],
        subgroups=test["subgroups"],
        standard_reference=frozen["standard_reference"],
        standard_subgroups=test["standard_subgroups"],
        latency=test["latency"],
        trained=trained,
        optuna=trials,
        calibration=dict(before=test["uncalibrated"], after=chosen),
    )
    atomic_json(REPORT / "binary_summary.json", report)
    return report


def execute_notebook():
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    notebook = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(Path.cwd())}},
    ).execute()
    nbformat.write(notebook, NOTEBOOK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-notebook", action="store_true")
    args = parser.parse_args()
    write_report()
    if args.execute_notebook:
        execute_notebook()
