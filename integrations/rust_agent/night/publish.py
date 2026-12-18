"""Wait for the atomic completion marker, then build and render the local morning PDF."""
import argparse
from pathlib import Path
import time

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--deadline", type=int, required=True, help="Unix seconds")
    args = cli.parse_args()
    print("Waiting for completed scores", time.ctime(), flush=True)
    while not (args.root / "finished.json").exists():
        if time.time() >= args.deadline:
            raise SystemExit("Missing final scores at report deadline")
        time.sleep(30)
    from .report import build
    build(args.root)
