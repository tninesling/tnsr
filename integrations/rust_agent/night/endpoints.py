"""Paired endpoint measurements after the selected checkpoint is locked."""
import argparse
from pathlib import Path

from ..contracts import require
from .run import read
from .stages import checkpoints, ensure_score


def compare(root):
    chosen = root / (root / "SELECTED").read_text().strip()
    require(read(root / "finished.json")["selected"] == str(chosen), "finish primary tests first")
    for stage in ("broad", "repair"):
        for folder in sorted(root.glob(stage + "-*")):
            require((folder / "complete.json").exists(), f"incomplete stage {folder}")
            last = checkpoints(folder)[-1]
            for split in ("test", "challenge"):
                ensure_score(root, last, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
