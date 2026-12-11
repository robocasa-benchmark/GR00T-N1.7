"""Run gr00t/experiment/launch_finetune.py with plain DDP instead of DeepSpeed.

Multi-GPU runs default to DeepSpeed, which may not be installed (it was not on our aarch64
cluster). TrainingConfig.use_ddp selects HF Trainer's native DDP, but launch_finetune.py has
no flag for it, so this wrapper sets it on the config just before training starts. Same CLI.
"""
from pathlib import Path
import runpy
import sys

import gr00t.experiment.experiment as experiment

_orig_run = experiment.run


def _run_with_ddp(config):
    config.training.use_ddp = True
    print("[launch_finetune_ddp] config.training.use_ddp = True", flush=True)
    return _orig_run(config)


experiment.run = _run_with_ddp

if __name__ == "__main__":
    target = str(Path(__file__).resolve().parents[2] / "gr00t" / "experiment" / "launch_finetune.py")
    sys.argv[0] = target
    runpy.run_path(target, run_name="__main__")
