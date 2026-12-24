"""Teacher-forced CPU reference loss on the frozen dev tasks.

Uses an already built offline, release CPU tnsr library and the existing cached
decoder. Pass --release target/release after building the CPU example. The
small trusted driver is compiled into ignored output, never from task text.
The first task's first token is independently checked with day/language_cpu.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import time

from ..checkpoints import model_digest
from ..contracts import SPECIAL, Tokenizer, digest, require
from ..evaluation.harness import render
from .eval_score import load_tasks

DRIVER = r"""
use anyhow::{Result, ensure, Context};
use std::{env, io::{self, BufRead}};
use tnsr::{nn::RotaryDecoder, parameters::NamedParameters};
#[path = "@ROOT@/linear.rs"] mod linear;
#[path = "@ROOT@/cached.rs"] mod cached;
fn main() -> Result<()> {
    let (params, config) = NamedParameters::load(env::args().nth(1).context("model")?)?;
    let model = RotaryDecoder::from_parameters(serde_json::from_value(config)?, params)?;
    let mut decoder = cached::Decoder::new(&model)?;
    drop(model);
    for line in io::stdin().lock().lines() {
        let (id, prefix, targets): (String, Vec<u32>, Vec<u32>) = serde_json::from_str(&line?)?;
        decoder.reset();
        let mut losses = Vec::new();
        for (i, &target) in targets.iter().enumerate() {
            let logits = decoder.append(if i == 0 { &prefix } else { &targets[i-1..i] })?;
            ensure!(logits.iter().all(|v| v.is_finite()), "invalid logits");
            let peak = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let sum = logits.iter().map(|&v| (f64::from(v)-peak).exp()).sum::<f64>();
            let actual = logits.get(target as usize).context("invalid target")?;
            losses.push(sum.ln() + peak - f64::from(*actual));
        }
        println!("{}", serde_json::to_string(&(id, losses))?);
    }
    Ok(())
}
"""


def compile_driver(out, release):
    directory = Path(__file__).resolve().parents[3]/"examples/rust_agent/generate"
    src = out/"teacher.rs"
    binary = out/"teacher"
    src.write_text(DRIVER.replace("@ROOT@", str(directory)))
    deps = release/"deps"
    cmd = ["rustc", "--edition=2024", "-O", src, "-o", binary, "-L", f"dependency={deps}"]
    for name in ("anyhow", "serde_json", "tnsr"):
        matches = sorted(deps.glob(f"lib{name}-*.rlib"))
        if name == "tnsr":
            def cpu(path):
                fingerprint = release/".fingerprint"/path.stem[3:]/"lib-tnsr.json"
                return "cuda" not in json.loads(fingerprint.read_bytes())["features"]
            matches = [p for p in matches if cpu(p)]
        require(len(matches) == 1, f"need one CPU build of {name}")
        cmd.extend(["--extern", f"{name}={matches[0]}"])
    subprocess.run(cmd, check=True, timeout=90)
    return binary


def summarize(rows):
    n = sum(row["tokens"] for row in rows)
    return dict(n=len(rows), tokens=n, nats_per_token=sum(row["nll"] for row in rows)/n)


def score(day, cp, out, binary, label, *, integrated=False):
    start = time.monotonic()
    tasks = load_tasks(day, out)
    codec = Tokenizer.load(day/"tokenizer.json")
    state = json.loads((cp/"state.json").read_bytes())
    require(state["tokenizer_sha256"] == digest(day/"tokenizer.json"), "wrong tokenizer")
    reqs = []
    eligible = []
    for t in tasks:
        head = render(t, codec)["prompt_ids"]
        if len(head) + t["max_new_tokens"] <= state["sequence"]:
            gold = codec.encode(t["answer"].encode()) + [SPECIAL["eos"]]
            require(len(gold) <= t["max_new_tokens"], "over-budget reference")
            reqs.append((t["id"], head, gold))
            eligible.append(t)
    data = b"".join(json.dumps(r).encode()+b"\n" for r in reqs)
    if integrated:
        command = [binary, "score-targets", cp, day/"tokenizer.json"]
        reference = binary
    else:
        require(state["version"] == 1, "looped models need an integrated scoring binary")
        command = [binary, cp/"model"]
        reference = day/"language_cpu"
    answers = subprocess.check_output(command, input=data, timeout=600)
    rows = []
    for t, req, reply in zip(eligible, reqs, answers.splitlines(), strict=True):
        key, losses = json.loads(reply)
        require(req[0] == key and len(losses) == len(req[2]) and
                all(math.isfinite(v) and v >= 0 for v in losses), "bad loss")
        if not rows:
            query = dict(version=1, id=key, prompt_ids=req[1], candidate_ids=req[2][:1])
            ref = subprocess.check_output([reference, "score-next", cp, day/"tokenizer.json"],
                                          input=json.dumps(query).encode()+b"\n", timeout=60)
            require(abs(json.loads(ref)["log_probs"][0] + losses[0]) < 1e-5,
                    "first-token cross-check failed")
        rows.append(dict(id=key, kind=t["kind"], domain=t["domain"],
                         tokens=len(losses), nll=sum(losses)))
    scores = {"all": summarize(rows)}
    for k in ("kind","domain"):
        for group in sorted({r[k] for r in rows}):
            scores[group] = summarize([r for r in rows if r[k]==group])
    result = dict(version=1, checkpoint=str(cp), model_sha256=model_digest(cp),
                  decoder_sha256=digest(binary), dev_sha256=digest(out/"dev.jsonl"),
                  seconds=time.monotonic()-start, includes_eos=True,
                  excluded_context=len(tasks)-len(rows), scores=scores, rows=rows)
    with (out/f"{label}-loss.json").open("x") as stream:
        print(json.dumps(result, indent=2), file=stream)
    print(label, scores, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--out", type=Path, default=Path("data/eval"))
    cli.add_argument("--release", type=Path, default=Path("target/release"))
    cli.add_argument("--label", default="foundation")
    a = cli.parse_args()
    score(a.day, a.checkpoint, a.out, compile_driver(a.out, a.release), a.label)
