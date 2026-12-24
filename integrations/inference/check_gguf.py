"""Compare a greedy run with llama.cpp on the identical local file and prompt."""
import json
import re
from pathlib import Path
import subprocess
import sys

binary, model, result = sys.argv[1:]
record = json.loads(Path(result).read_bytes())
command = [binary, "-m", model, "-ngl", "0", "-c", "1024", "-t", "4", "--temp", "0",
           "-n", str(len(record["generated"])), "--no-warmup", "--verbose-prompt",
           "--no-conversation", "--no-escape", "--no-display-prompt", "--simple-io", "-p", record["prompt"]]
run = subprocess.run(command, capture_output=True, text=True, check=True)
ids = [int(i) for i in re.findall(r"\b(\d+) -> '", run.stderr)]
assert ids == record["ids"], (ids, record["ids"])
assert record["generated"], "empty continuation"
# llama-completion adds a line ending after generation.
assert run.stdout.startswith(record["response"])
assert run.stdout[len(record["response"]):].strip() == "", repr(run.stdout)
print("Matched", len(ids), "prompt IDs and greedy output", repr(record["response"]))
