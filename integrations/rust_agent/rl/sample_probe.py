"""Compare fixed and adaptive sampling on a frozen training policy, with no updates."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from ..contracts import Tokenizer, digest, require
from .checkpoint import model_hash
from . import loop, loop_data, rollouts, sampling


def prepare(prior, windows):
    """Read committed records only. Hold stage and policy constant across pairs."""
    plan = loop.read(prior/"plan.json")
    settings, inputs = plan["settings"], plan["inputs"]
    require(settings.get("bash_bank") is None and 1 <= windows <= 8, "invalid Rust probe")
    reference = Path(settings["checkpoint"])
    args = SimpleNamespace(out=prior, rounds=100, checkpoint=reference)
    history = loop.restore(args, plan)
    require(history, "probe requires a committed round")
    tokenizer = Path(settings["tokenizer"])
    require(digest(tokenizer) == inputs["tokenizer"]
            and loop.archive(reference, False) == inputs["reference"], "changed baseline inputs")
    bank = Path(settings["reward_bank"]) if settings.get("reward_bank") else None
    limit, samples, base = (settings[k] for k in ("limit", "samples", "temperature"))
    stage, options = loop_data.window(history, limit, bank)
    adaptive = sampling.sampling_plan(prior, history, stage, base)
    cases = []
    for i in range(windows):
        opts = dict(options, offset=options["offset"]+i*limit)
        require(opts["limit"] == limit or windows == 1, "short final window, use one pair")
        loop_data.selected(opts)  # Reject a wrap or out-of-range offset before executing.
        seed = settings["seed"] + (len(history)+i)*limit*samples
        cases.append((seed, opts))
    return (loop.current(args, history), reference, tokenizer, history[-1]["archive"],
            inputs, samples, adaptive, cases)


def metrics(report):
    rows = report["groups"]
    samples = report["stats"]["samples"]
    seconds = sum(report[k+"_seconds"] for k in ("sampling", "scoring", "reference"))
    # Separate a pass vs a compiled behavioral failure from a pass vs invalid syntax.
    mixed = [g for g in rows if 0 < g["passes"] < samples and "timeout" not in g["statuses"]]
    behavioral = sum(bool({"wrong", "public"}.intersection(g["statuses"])) for g in mixed)
    return dict(eligible=report["eligible_updates"], attempts=report["stats"]["attempts"],
                behavioral_mixed=behavioral, syntax_only_mixed=len(mixed)-behavioral,
                passes=report["stats"]["outcomes"].get("pass", 0),
                identical=sum(g["distinct"] == 1 for g in rows),
                all_pass=sum(g["passes"] == samples for g in rows),
                all_fail=sum(g["passes"] == 0 for g in rows),
                seconds=seconds, eligible_per_minute=60*report["eligible_updates"]/seconds)


def probe(decoder, prior, out, windows=1, workers=3, cuda_inference=0):
    require(not out.is_relative_to(prior), "use a separate output directory")
    policy, ref, tokenizer, archive, inputs, samples, plan, cases = prepare(prior, windows)
    codec = Tokenizer.load(tokenizer)
    frozen = dict(checkpoint=str(policy), split="train", decoder_sha256=digest(decoder),
                  temperature=plan["base"], model_sha256=model_hash(archive),
                  reference_sha256=model_hash(inputs["reference"]),
                  tokenizer_sha256=inputs["tokenizer"])
    if cuda_inference:
        frozen["cuda_inference"] = cuda_inference
    out.mkdir(parents=True)
    comparisons = []
    for index, (seed, options) in enumerate(cases, 1):
        pair = dict(seed=seed, offset=options["offset"])
        # Alternate execution order so each arm can run first.
        arms = ["fixed", "adaptive"]
        for arm in arms if index % 2 else reversed(arms):
            opts = dict(options)
            if arm == "adaptive":
                opts["sampling_plan"] = plan
            expected = dict(frozen, seed=seed, offset=opts["offset"], level=opts["level"])
            if opts["bridge"]:
                expected["bridge_sha256"] = inputs["code"]["expansion/bridge"]
            if opts["reward_bank"]:
                expected["reward_bank_sha256"] = inputs["bank"]
            folder = out/f"{index:02}-{arm}"
            report = rollouts.run(decoder, policy, tokenizer, folder, split="train",
                                  samples=samples, workers=workers, temperature=plan["base"],
                                  seed=seed, reference=ref, cuda_inference=cuda_inference, **opts)
            loop_data.audit(folder, report, expected, opts, samples, codec)
            pair[arm] = metrics(report)
        pair["eligible_delta"] = pair["adaptive"]["eligible"] - pair["fixed"]["eligible"]
        print(pair, flush=True)
        comparisons.append(pair)
    result = dict(policy=frozen, sampling_plan=plan, sampler_sha256=digest(sampling.__file__),
                  comparisons=comparisons)
    loop.write(out/"comparison.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("decoder", "prior", "out"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cuda-inference", type=int, default=0, metavar="BATCH")
    probe(**vars(parser.parse_args()))
