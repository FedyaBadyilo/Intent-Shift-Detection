"""Train fixed-configuration source-transfer and user-only history ablations."""

import argparse
import fcntl

from .encoder import load_configs
from .experiment_log import RESULTS
from .search import run_with_oom_retry

TRANSFER = {"wildchat": "domain-wildchat", "multiwoz": "domain-multiwoz"}
ABLATIONS = (
    "base-current",
    "base-previous-user",
    "base-users-only",
    "base-standard",
    "base-protected",
)


def extension_configs():
    control = load_configs("configs/binary_first.json")["base-protected"]
    return {
        **{run: control | {"train_source": source} for source, run in TRANSFER.items()},
        "base-previous-user": control | {"mode": "previous_user"},
        "base-users-only": control | {"mode": "users_only"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    with (RESULTS / ".encoder.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, config in extension_configs().items():
            print(f"Fixed configuration: {name}", flush=True)
            run_with_oom_retry(name, config, args.device)
