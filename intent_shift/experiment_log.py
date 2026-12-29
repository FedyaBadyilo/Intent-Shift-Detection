"""Local JSON, CSV and MLflow records containing aggregate metrics only."""

import csv
import fcntl
import json
import subprocess
from pathlib import Path

from .training_data import ARTIFACTS, DATASET_REVISION

RESULTS = ARTIFACTS / "results"


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def git_revision() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def log_result(run: str, config: dict, result: dict, *, final: bool, pruned: bool = False) -> None:
    directory = RESULTS / run
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / "metrics.json"
    previous = json.loads(file.read_text()) if file.exists() else {}
    row = dict(
        config=config,
        dataset_revision=DATASET_REVISION,
        code_revision=previous.get("code_revision") or git_revision(),
        status="pruned" if pruned else ("complete" if final else "running"),
        **result,
    )
    row["mlflow_run"] = previous.get("mlflow_run")
    atomic_json(file, row)
    summary = RESULTS / "experiments.csv"
    # Parallel CPU and GPU runs can publish results while the other is training.
    with (RESULTS / ".summary.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = summary.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            fields = [
                "run",
                "status",
                "seed",
                "epoch",
                "s",
                "wildchat",
                "multiwoz",
                "all",
                "threshold",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for item in sorted(RESULTS.glob("*/metrics.json")):
                record = json.loads(item.read_text())
                validation = record["validation"]
                writer.writerow(
                    dict(
                        run=item.parent.name,
                        status=record["status"],
                        seed=record["config"].get("seed"),
                        epoch=record.get("epoch"),
                        s=validation["s"],
                        wildchat=validation["wildchat"]["f1"],
                        multiwoz=validation["multiwoz"]["f1"],
                        all=validation["all"]["f1"],
                        threshold=record["threshold"],
                    )
                )
        tmp.replace(summary)

    try:
        from mlflow import MlflowClient

        with (RESULTS / ".mlflow.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            client = MlflowClient(tracking_uri=f"sqlite:///{(ARTIFACTS / 'mlflow.db').resolve()}")
            experiment = client.get_experiment_by_name("intent-shift-binary")
            if experiment is None:
                experiment_id = client.create_experiment(
                    "intent-shift-binary",
                    artifact_location=(ARTIFACTS / "mlflow_artifacts").resolve().as_uri(),
                )
            else:
                experiment_id = experiment.experiment_id
            mlflow_run = row.get("mlflow_run")
            if not mlflow_run:
                mlflow_run = client.create_run(experiment_id, run_name=run).info.run_id
                row["mlflow_run"] = mlflow_run
                atomic_json(file, row)
            for name, value in config.items():
                client.log_param(mlflow_run, name, str(value))
            for name in ("dataset_revision", "code_revision"):
                client.set_tag(mlflow_run, name, row[name])
            current = row.get("current", row["validation"])
            metrics = {source: current[source]["f1"] for source in ("wildchat", "multiwoz", "all")}
            metrics.update(s=current["s"], threshold=row["threshold"])
            metrics.update(
                {key: row[key] for key in ("train_loss", "train_seconds", "peak_mib") if key in row}
            )
            for name, value in metrics.items():
                client.log_metric(mlflow_run, name, value, step=row.get("epoch", 0))
            client.log_artifact(mlflow_run, str(file))
            if pruned:
                client.set_tag(mlflow_run, "trial_status", "pruned")
                client.set_terminated(mlflow_run, status="KILLED")
            elif final:
                client.set_terminated(mlflow_run)
    except Exception as exc:
        # The aggregate JSON/CSV remains usable and can be synchronized separately.
        print(f"MLflow logging failed for {run}: {type(exc).__name__}: {exc}", flush=True)
