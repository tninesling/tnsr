"""Sample one on-policy batch or probe development reward variation without updating."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import math
from pathlib import Path
import subprocess
from time import monotonic

from integrations.rust_agent.contracts import SPECIAL, Tokenizer, digest, require
from integrations.rust_agent.evaluation.harness import render
from integrations.rust_agent.rl.checkpoint import weights
from integrations.rust_agent.rl.problems import tasks
from integrations.rust_agent.rl.score import score_batch
from integrations.rust_agent.rl.sampling import temperature_for


def sample(command, requests, workers):
    """Run independent bounded CPU decoder processes, keeping the original order."""
    if not requests:
        return []
    # Each lane runs a persistent decoder. Keep repeated prompts together
    # whenever there are enough groups for all lanes to stay occupied.
    chunks = []
    for i, req in enumerate(requests):
        if not i or req.get("prompt_ids") != requests[i-1].get("prompt_ids"):
            chunks.append([])
        chunks[-1].append(i)
    lanes = [[] for _ in range(min(workers, len(requests)))]
    if len(chunks) < workers:
        lanes = [list(range(i, len(requests), workers)) for i in range(len(lanes))]
    else:
        for chunk in chunks:
            min(lanes, key=len).extend(chunk)

    def lane(indices):
        batch = [requests[i] for i in indices]
        payload = b"".join((json.dumps(r) + "\n").encode() for r in batch)
        result = subprocess.run(command, input=payload, stdout=subprocess.PIPE,
                                check=True, timeout=max(90, 20 * len(batch)))
        lines = result.stdout.splitlines()
        require(len(lines) == len(batch), "missing decoder reply")
        return [json.loads(line) for line in lines]

    replies = [None] * len(requests)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for indices, answers in zip(lanes, pool.map(lane, lanes), strict=True):
            for i, reply in zip(indices, answers, strict=True):
                replies[i] = reply
    return replies


def infer(decoder, mode, checkpoint, tokenizer, requests, workers, cuda_batch):
    command = [decoder, mode, checkpoint, tokenizer]
    if cuda_batch:
        require(1 <= cuda_batch <= 128, "invalid CUDA inference batch")
        # One device owner. The Rust reader forms bounded batches and shares
        # prefixes. The CPU worker count still controls the reward verifier.
        return sample(command + ["--cuda", "--batch-size", str(cuda_batch)], requests, 1)
    if mode == "generate":
        command.append("--cached")
    return sample(command, requests, workers)


def score_reference(decoder, checkpoint, tokenizer, groups, workers, cuda_batch=0, reference_worker=None):
    """Teacher force the exact sampled actions. Score each distinct trajectory once."""
    requests, index = [], {}
    candidates = []
    for group in groups:
        for candidate in group["candidates"]:
            actions = candidate["response_ids"]
            key = tuple(group["prompt_ids"]), tuple(actions), group["temperature"]
            if key not in index:
                index[key] = len(requests)
                requests.append(dict(version=1, id=str(index[key]), prompt_ids=group["prompt_ids"],
                                     response_ids=actions, temperature=group["temperature"]))
            candidates.append((candidate, index[key]))
    if reference_worker is None:
        replies = infer(decoder, "score-actions", checkpoint, tokenizer, requests, workers, cuda_batch)
    else:
        replies = reference_worker.score(decoder, checkpoint, tokenizer, requests)
    for req, reply in zip(requests, replies, strict=True):
        values = reply.get("ref_logprobs")
        require(reply.get("version") == 1 and reply.get("id") == req["id"]
                and reply.get("response_ids") == req["response_ids"] and isinstance(values, list)
                and len(values) == len(req["response_ids"])
                and all(type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in values),
                "invalid reference action trace")
    for candidate, idx in candidates:
        candidate["ref_logprobs"] = replies[idx]["ref_logprobs"]
    return len(requests)


def completion(codec, request, reply):
    require(reply.get("version") == 1 and reply.get("id") == request["id"], "mismatched reply")
    generated = reply["generated_ids"]
    limit = request["max_new_tokens"]
    require(isinstance(generated, list) and len(generated) <= limit and
            all(type(i) is int and 0 <= i < codec.vocab_size and
                i not in request["stop_ids"] for i in generated), "invalid sampled tokens")
    if request.get("return_logprobs"):
        expected = generated if len(generated) == limit else generated + [SPECIAL["eos"]]
        probs = reply["old_logprobs"]
        require(reply["response_ids"] == expected and len(probs) == len(expected)
                and all(math.isfinite(p) and p <= 0 for p in probs), "invalid sampled action trace")
    try:
        return codec.decode(generated).decode("utf-8")
    except ValueError:
        # Invalid UTF-8 and sampled special tokens are failed attempts, not resamples.
        return ""


def summarize(groups, samples):
    totals = Counter(outcome for row in groups for outcome in row["statuses"])
    return dict(groups=len(groups), samples=samples, attempts=len(groups)*samples,
                outcomes=dict(totals), first_pass=sum(g["statuses"][0] == "pass" for g in groups),
                any_pass=sum(g["passes"] > 0 for g in groups),
                mixed=sum(0 < g["passes"] < samples for g in groups),
                shaped_mixed=sum(g["shaped_mixed"] for g in groups))


def run(decoder, checkpoint, tokenizer, out, split="dev", limit=12, offset=0,
        samples=8, workers=2, temperature=.8, seed=4080, level=None, reward_bank=None, bridge=False,
        reference=None, bash_bank=None, cuda_inference=0, sampling_plan=None, reference_worker=None):
    require(split in ("train", "dev") and 2 <= samples <= 32 and 1 <= workers <= 8 and
            1 <= limit <= 512 and offset >= 0 and 0 < temperature <= 5 and
            0 <= seed < 2**64 - samples*limit, "invalid rollout configuration")
    if sampling_plan is not None:
        from .loop_data import RESERVED_START
        stage = "bridge" if bridge else f"reward-{level}" if reward_bank is not None else "reserved"
        require(split == "train" and bash_bank is None and sampling_plan["stage"] == stage
                and (stage != "reserved" or offset >= RESERVED_START),
                "adaptive sampling requires the matching Rust training pool")
    state = json.loads((checkpoint/"state.json").read_bytes())
    require(digest(tokenizer) == state["tokenizer_sha256"], "tokenizer mismatch")
    codec = Tokenizer.load(tokenizer)
    if reference is not None:
        require(split == "train", "reference scoring is training only")
        reference = Path(reference)
        ref_state = json.loads((reference/"state.json").read_bytes())
        require(ref_state["tokenizer_sha256"] == state["tokenizer_sha256"], "reference tokenizer mismatch")
        reference_weights = weights(reference)
        reference_sha = digest(reference_weights)
    make_prompt, scorer = render, score_batch
    if bash_bank is not None:
        require(not bridge and reward_bank is None and level is None, "mixed task domains")
        from ..bash import reward as bash
        source, bank_digest = bash.load(bash_bank, split, tokenizer)
        make_prompt, scorer = bash.render, bash.score_batch
    elif bridge:
        require(split == "train" and reward_bank is None, "bridge uses reserved training pairs only")
        from integrations.rust_agent.expansion import bridge as bridge_tasks
        source = bridge_tasks.tasks()
    elif reward_bank is None:
        source = tasks(split)
    else:
        require(split == "train", "expanded reward bank is training only")
        from integrations.rust_agent.expansion import reward
        verified = json.loads((reward_bank/"report.json").read_bytes())
        require(verified["training_only"] and verified["rows"] == 10000
                and digest(Path(reward.__file__)) == verified["generator_sha256"]
                and digest(tokenizer) == verified["tokenizer_sha256"]
                and digest(reward_bank/"train.jsonl") == verified["sha256"], "reward bank mismatch")
        # Never compile Rust read from a user-supplied task file.
        source = reward.tasks()
    selected = list(islice((t for t in source if level is None or t["level"] == level),
                           offset, offset+limit))
    require(len(selected) == limit and all(t["split"] == split for t in selected),
            "batch outside split")
    requests = []
    for task in selected:
        group_temperature = temperature_for(sampling_plan, temperature, task)
        base = make_prompt(task, codec)
        require(len(base["prompt_ids"])+base["max_new_tokens"] <= state["sequence"],
                "prompt exceeds checkpoint context")
        if reference is not None:
            require(len(base["prompt_ids"])+base["max_new_tokens"] <= ref_state["sequence"],
                    "prompt exceeds reference context")
        for j in range(samples):
            req = dict(base, id=f"{task['id']}-{j}",
                       sampling=dict(seed=seed+len(requests), temperature=group_temperature))
            if split == "train":
                req["return_logprobs"] = True
            requests.append(req)
    out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    replies = infer(decoder, "generate", checkpoint, tokenizer, requests, workers, cuda_inference)
    edits = [completion(codec, q, a) for q, a in zip(requests, replies, strict=True)]
    generated = monotonic()
    results = scorer([(selected[i//samples], edit) for i, edit in enumerate(edits)],
                          workers=workers)
    summaries, updates = [], []
    for n, task in enumerate(selected):
        i = n*samples
        scores = results[i:i+samples]
        statuses = [s["status"] for s in scores]
        passes = statuses.count("pass")
        summaries.append(dict(id=task["id"], level=task["level"], family=task["family"],
                              passes=passes, statuses=statuses,
                              distinct=len(set(edits[i:i+samples])),
                              shaped_mixed=len({s["shaped_reward"] for s in scores}) > 1))
        if sampling_plan is not None:
            summaries[-1].update(temperature=requests[i]["sampling"]["temperature"],
                                 first_seed=requests[i]["sampling"]["seed"])
        # Only training rollouts may produce an optimizer input. Never learn from timeouts.
        if split == "train" and 0 < passes < samples and "timeout" not in statuses:
            candidates = [dict(response_ids=r["response_ids"], old_logprobs=r["old_logprobs"],
                               reward=float(s["hidden_pass"]))
                          for r, s in zip(replies[i:i+samples], scores, strict=True)]
            updates.append(dict(version=1, id=task["id"], prompt_ids=requests[i]["prompt_ids"],
                                temperature=requests[i]["sampling"]["temperature"], candidates=candidates))
    report = dict(split=split, checkpoint=str(checkpoint), model_sha256=digest(weights(checkpoint)),
                  decoder_sha256=digest(decoder), tokenizer_sha256=digest(tokenizer),
                  seed=seed, temperature=temperature, offset=offset, level=level,
                  sampling_seconds=generated-started, scoring_seconds=monotonic()-generated,
                  stats=summarize(summaries, samples), eligible_updates=len(updates),
                  by_level={k:summarize([g for g in summaries if g["level"] == k], samples)
                            for k in sorted({g["level"] for g in summaries})},
                  groups=summaries)
    if reference_worker is not None:
        report["resident_reference"] = reference_worker.batch
    if sampling_plan is not None:
        report["sampling_plan"] = sampling_plan
    if cuda_inference:
        report["cuda_inference"] = cuda_inference
    if bash_bank is not None:
        report["bash_sha256"] = bank_digest
    if bridge:
        report["bridge_sha256"] = digest(Path(bridge_tasks.__file__))
    if reward_bank is not None:
        report["reward_bank_sha256"] = verified["sha256"]
    if reference is not None:
        report.update(reference=str(reference), reference_sha256=reference_sha,
                      reference_seconds=0., reference_trajectories=0)
        if updates:
            start = monotonic()
            report["reference_trajectories"] = score_reference(
                decoder, reference, tokenizer, updates, workers, cuda_inference, reference_worker)
            report["reference_seconds"] = monotonic()-start
        require(digest(reference_weights) == reference_sha, "reference changed during rollout")
    if updates:
        path = out/"groups.jsonl"
        with path.open("x") as stream:
            for group in updates:
                print(json.dumps(group, allow_nan=False), file=stream)
        report["groups_sha256"] = digest(path)
    (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report["stats"]), "eligible train groups", len(updates), flush=True)
    return report


def update(decoder, checkpoint, tokenizer, out, report):
    """Consume the just-sampled training batch once, with the same parent and tokenizer."""
    require(report["split"] == "train", "development rollouts cannot update the policy")
    require("bash_sha256" not in report, "use the audited loop for Bash updates")
    if not report["eligible_updates"]:
        print("No usable reward variation. Skipping update.")
        return
    groups = out/"groups.jsonl"
    require(digest(groups) == report["groups_sha256"] and
            digest(weights(checkpoint)) == report["model_sha256"] and
            digest(tokenizer) == report["tokenizer_sha256"] and
            digest(decoder) == report["decoder_sha256"], "rollout inputs changed")
    penalty = ["--beta", "0.01"] if "reference_sha256" in report else []
    with (out/"update.log").open("x") as log:
        subprocess.run([decoder, "grpo", checkpoint, tokenizer, groups, out/"updated",
                        "--lr", "1e-6", "--epochs", "1", *penalty],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    state = json.loads((out/"updated/state.json").read_bytes())
    require(state["schedule"]["parent_weights_sha256"] == report["model_sha256"]
            and state["dataset_sha256"] == report["groups_sha256"], "update provenance mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("decoder", "checkpoint", "tokenizer", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--split", choices=["dev", "train"], default="dev")
    for field, value in (("limit", 12), ("offset", 0), ("samples", 8), ("workers", 2), ("seed", 4080)):
        parser.add_argument("--"+field, type=int, default=value)
    parser.add_argument("--level", type=int, choices=range(1, 5))
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--bash-bank", type=Path, help="verified Bash curriculum root")
    parser.add_argument("--bridge", action="store_true", help="intermediate training-only contrasts")
    parser.add_argument("--reward-bank", type=Path, help="verified expanded training-only directory")
    parser.add_argument("--reference", type=Path,
                        help="frozen training reference checkpoint for KL (--update uses beta=0.01)")
    parser.add_argument("--cuda-inference", type=int, nargs="?", const=64, default=0,
                        metavar="BATCH", help="GPU decoding and reference scoring, batch 1-128 (default 64)")
    parser.add_argument("--update", action="store_true", help="one CPU update on a fresh training batch")
    options = parser.parse_args()
    apply = vars(options).pop("update")
    require(not apply or options.split == "train", "--update requires --split train")
    require(not apply or options.bash_bank is None, "use the audited loop for Bash updates")
    report = run(**vars(options))
    if apply:
        update(options.decoder, options.checkpoint, options.tokenizer, options.out, report)
