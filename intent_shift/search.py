"""Source balance ablations, Optuna tuning, and matched finalist seed repetitions."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean, stdev

import optuna
import torch

from .encoder import load_configs, run_encoder
from .experiment_log import RESULTS, atomic_json
from .training_data import ARTIFACTS

SEEDS = (42, 1337, 2026)


def record(name):
    return json.loads((RESULTS / name / "metrics.json").read_text())


def validation_score(name):
    return record(name)["validation"]["s"]


def run_with_oom_retry(name, config, device, trial=None):
    micro = min(config["micro"], config["batch"])
    while True:
        try:
            return run_encoder(name, config, device, micro=micro, trial=trial)
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
        micro //= 2
        print(f"{name}: CUDA OOM; resuming with microbatch {micro}", flush=True)
        torch.cuda.empty_cache()


def ablate_balance(initial, device):
    names = (
        "tiny-standard",
        "base-standard",
        "tiny-protected",
        "base-protected",
        "base-multitask",
        "base-gce",
    )
    anchor = max(names, key=validation_score)
    config = initial[anchor]
    for strategy in ("equal", "weighted"):
        name = f"{anchor}-{strategy}"
        run_with_oom_retry(name, config | {"balance": strategy}, device)
        yield name
    balanced = max((anchor, f"{anchor}-equal", f"{anchor}-weighted"), key=validation_score)
    name = f"{balanced}-class-weights"
    run_with_oom_retry(name, record(balanced)["config"] | {"class_weight": True}, device)
    yield name


def trial_config(trial, parent):
    config = parent | {
        "lr": trial.suggest_float("lr", 7e-6, 8e-5, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        "warmup": trial.suggest_float("warmup", 0.02, 0.15),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "limit": trial.suggest_categorical("limit", [128, 256, 384, 512]),
        "batch": trial.suggest_categorical("batch", [16, 32, 64]),
        "class_weight": trial.suggest_categorical("class_weight", [False, True]),
        "epochs": 3,
    }
    config["micro"] = min(config["batch"], 8 if config["limit"] > 256 else 16)
    if config["aux"]:
        config["aux"] = trial.suggest_float("aux", 0.05, 0.5, log=True)
    return config


def tune(parent, device, trials):
    study = optuna.create_study(
        study_name="binary-encoder-v1",
        storage=f"sqlite:///{(ARTIFACTS / 'optuna.db').resolve()}",
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1),
    )
    anchor = study.user_attrs.get("parent")
    if anchor is None:
        study.set_user_attr("parent", parent)
    elif anchor != parent:
        raise ValueError("Stored Optuna anchor differs from selected validation run")
    base = record(parent)["config"]

    def objective(trial):
        name = f"optuna-{trial.number:02d}"
        trial.set_user_attr("run", name)
        return run_with_oom_retry(name, trial_config(trial, base), device, trial=trial)

    active = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,))
    for frozen in active:
        # Resume the same numbered trial and its epoch checkpoint after process failure.
        trial = optuna.trial.Trial(study, frozen._trial_id)
        try:
            study.tell(trial.number, objective(trial))
        except optuna.TrialPruned:
            study.tell(trial.number, state=optuna.trial.TrialState.PRUNED)
    todo = max(0, trials - len(study.trials))
    if todo:
        study.optimize(objective, n_trials=todo, gc_after_trial=True)
    return [
        t.user_attrs["run"] for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]


def finalist_runs(names, device, finalist_count=3):
    registry = RESULTS / "finalists.json"
    if registry.exists():
        shortlist = json.loads(registry.read_text())["shortlist"]
    else:
        shortlist = sorted(names, key=validation_score, reverse=True)[:finalist_count]
        atomic_json(registry, {"shortlist": shortlist, "seeds": SEEDS})
    rows = []
    for candidate in shortlist:
        runs = [candidate]
        config = record(candidate)["config"]
        for seed in SEEDS[1:]:
            name = f"{candidate}-seed{seed}"
            run_with_oom_retry(name, config | {"seed": seed}, device)
            runs.append(name)
        scores = [validation_score(run) for run in runs]
        rows.append(dict(config=candidate, runs=runs, mean=mean(scores), sd=stdev(scores)))
    atomic_json(registry, dict(shortlist=shortlist, seeds=SEEDS, results=rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/binary_first.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--finalists", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    initial = load_configs(args.config)
    # This variant evaluates what can be learned from the current input alone.
    names = [name for name in initial if name != "base-current"]
    with (RESULTS / ".encoder.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names += list(ablate_balance(initial, args.device))
        parent = max(names, key=validation_score)
        names += tune(parent, args.device, args.trials)
        names.append("base-current")
        print(finalist_runs(names, args.device, args.finalists), flush=True)


if __name__ == "__main__":
    main()
