"""Build the training directory for RoboCasa365 pretrain_human300.

Creates one folder per task (``atomic__<Task>`` / ``composite__<Task>``) whose ``data`` and
``videos`` are symlinks to the unaltered RoboCasa365 LeRobot dataset and whose ``meta`` is a
writable copy (training writes normalization statistics into ``meta``). Run it in an
environment with robocasa installed and its datasets downloaded: the task list and dataset
paths come from the robocasa registry.

    python link_datasets.py <output dir>
"""
import shutil
import sys
from pathlib import Path

from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_ds_path


def main(out: Path) -> None:
    for task in TASK_SET_REGISTRY["pretrain300"]:
        lerobot = Path(get_ds_path(task, source="human", split="pretrain")).resolve()
        kind = "atomic" if "atomic" in lerobot.parts else "composite"
        dst = out / f"{kind}__{task}"
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("data", "videos"):
            link = dst / name
            if not link.is_symlink():
                link.symlink_to(lerobot / name)
        if not (dst / "meta").exists():
            shutil.copytree(lerobot / "meta", dst / "meta")
    print(f"{sum(1 for p in out.iterdir() if p.is_dir())} datasets linked in {out} (expected 300)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
