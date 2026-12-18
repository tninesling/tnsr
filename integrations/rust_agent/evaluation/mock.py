"""Scripted JSONL generator for the trusted smoke path only."""
import json
import sys

from ..contracts import VERSION, Tokenizer
from .fixtures import scripted_edit


def main():
    codec = Tokenizer.load(sys.argv[1])
    for line in sys.stdin:
        request = json.loads(line)
        edit = scripted_edit(request["id"], int(sys.argv[2]))
        print(json.dumps(dict(version=VERSION, id=request["id"],
                              generated_ids=codec.encode(edit.encode()))), flush=True)


if __name__ == "__main__":
    main()
