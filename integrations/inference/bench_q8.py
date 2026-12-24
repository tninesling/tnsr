"""Compare FP32 and Q8_0 SmolLM2 GGUF exports. See docs/quantization-comparison.md."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

import gguf
import numpy as np
from tokenizers import Tokenizer

from fetch import PINS, verify


CHAT = "The capital of France is"
FORMATS = ("fp32", "q8")
CLOZE = [
    (CHAT, " Paris"),
    ("Japan’s capital city is", " Tokyo"),
    ("The chemical symbol for oxygen is", " O"),
    ("Water freezes at zero degrees", " Celsius"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("Two plus two equals", " four"),
    ("The day after Monday is", " Tuesday"),
    ("The opposite of hot is", " cold"),
    ("A standard chessboard has 64", " squares"),
    ("Red, orange, yellow, green,", " blue"),
    ("In Python, a function starts with the keyword", " def"),
    ("To append an element to a Python list, use list.", "append"),
]


def sha(path):
    with path.open("rb") as reader:
        return file_digest(reader, "sha256").hexdigest()


def timed(directory, *command):
    rss = directory / "rss"
    start = perf_counter()
    stdout = subprocess.check_output(["/usr/bin/time", "-o", rss, "-f", "%M", *command])
    elapsed = perf_counter() - start
    return stdout, dict(wall_ms=round(1000 * elapsed, 3), peak_kib=int(rss.read_text()))


def order(trial):
    return FORMATS if trial % 2 else reversed(FORMATS)


def benchmark(binary, root, directory):
    for name, (_, digest) in PINS["smol"].items():
        verify(root / name, digest)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(root / name, directory / name)
    results = {kind: dict(export=[], generate=[]) for kind in FORMATS}
    models = {}
    for trial in range(4):
        for kind in order(trial):
            path = directory / f"{kind}-{trial}.gguf"
            flags = ["--q8"] if kind == "q8" else []
            _, sample = timed(directory, binary, "export-gguf", root, path, *flags)
            if trial:
                verify(path, results[kind]["sha256"])
                results[kind]["export"].append(sample)
                path.unlink()
            else:
                results[kind]["sha256"] = sha(path)
                models[kind] = path

    identity = None
    for trial in range(6):
        for kind in order(trial):
            stdout, sample = timed(directory, binary, "generate", models[kind], CHAT, "--tokens", "8")
            run = json.loads(stdout)
            if run["backend"] != "cpu" or run["revision"] != results[kind]["sha256"]:
                raise ValueError("wrong backend or model revision")
            ids = [run["ids"], run["generated"]]
            if identity is None:
                identity = ids
            if ids != identity:
                raise ValueError("unequal work in timed trials")
            if trial:
                sample.update({key: run[key] for key in ("load_ms", "prefill_ms", "decode_ms")})
                results[kind]["generate"].append(sample)
    print("Timing complete", file=sys.stderr, flush=True)
    return models, results, identity


def storage(path):
    elements = {"F32": 0, "Q8_0": 0}
    payload = 0
    for tensor in gguf.GGUFReader(path).tensors:
        elements[tensor.tensor_type.name] += int(tensor.n_elements)
        payload += int(tensor.n_bytes)
    scales = elements["Q8_0"] // 32
    if payload != 4 * elements["F32"] + scales * 34:
        raise ValueError("unexpected weight packing")
    stat = path.stat()
    return dict(elements=elements, scales=scales, payload_bytes=payload,
                file_bytes=stat.st_size, allocated_bytes=stat.st_blocks * 512)


def reference(binary, root, models):
    checks = Path(__file__).resolve().parent
    reported = {}
    for kind, model in models.items():
        output = model.with_suffix(".json")
        logits = model.with_suffix(".logits")
        output.write_bytes(subprocess.check_output(
            [binary, "generate", model, CHAT, "--tokens", "8", "--logits", logits]))
        check = [sys.executable, checks / "check_smollm.py", root, output, logits]
        if kind == "q8":
            check.append(model)
        reported[kind] = subprocess.check_output(check, text=True).strip()
    return reported


def cloze(binary, root, models):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    cases = []
    for prompt, answer in CLOZE:
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        full = tokenizer.encode(prompt + answer, add_special_tokens=False).ids
        if full[:-1] != ids:
            raise ValueError(f"expected one additional token for {answer}")
        label = full[-1]
        case = dict(prompt=prompt, answer=answer, label=label)
        logits = {}
        for kind, path in models.items():
            output = path.with_suffix(".cloze")
            run = json.loads(subprocess.check_output(
                [binary, "generate", path, prompt, "--raw", "--tokens", "4", "--logits", output]))
            scores = np.array(json.loads(output.read_bytes()), dtype=np.float64)
            if (run["ids"] != ids or scores.shape != (49152,)
                    or not np.isfinite(scores).all() or run["backend"] != "cpu"):
                raise ValueError("incomparable prompt or invalid scores")
            logits[kind] = scores
            top = int(scores.argmax())
            case[kind] = dict(top=top, correct=top == label, generated=run["generated"],
                              response=run["response"])
        diff = logits["fp32"] - logits["q8"]
        case.update(max_abs=float(np.abs(diff).max()), mse=float(np.mean(diff**2)))
        for kind, scores in logits.items():
            scores -= scores.max()
            scores -= np.log(np.exp(scores).sum())
            case[kind]["nll"] = float(-scores[label])
        case["kl"] = float(np.sum(np.exp(logits["fp32"]) * (logits["fp32"] - logits["q8"])))
        cases.append(case)
    summary = dict(
        count=len(cases),
        top_agreement=sum(r["fp32"]["top"] == r["q8"]["top"] for r in cases),
        greedy_agreement=sum(r["fp32"]["generated"] == r["q8"]["generated"] for r in cases),
        rmse=math.sqrt(sum(r["mse"] for r in cases) / len(cases)),
        max_abs=max(r["max_abs"] for r in cases),
        mean_kl=sum(r["kl"] for r in cases) / len(cases),
    )
    for kind in FORMATS:
        summary[kind] = dict(correct=sum(r[kind]["correct"] for r in cases),
                             mean_nll=sum(r[kind]["nll"] for r in cases) / len(cases))
    return dict(summary=summary, cases=cases)


def compare(binary, root, directory):
    models, results, identity = benchmark(binary, root, directory)
    for kind, path in models.items():
        results[kind]["storage"] = storage(path)
    exports = subprocess.check_output([
        sys.executable, Path(__file__).with_name("check_exports.py"), "gguf",
        root, models["fp32"], models["q8"],
    ])
    return dict(binary_sha256=sha(binary), models=results, chat_ids=identity,
                exports=json.loads(exports), reference=reference(binary, root, models),
                cloze=cloze(binary, root, models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        print(json.dumps(compare(args.binary.resolve(), args.model, Path(temp)), indent=2))
