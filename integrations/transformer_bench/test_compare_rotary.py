"""Only synthetic logs. Even --gpu never launches a subprocess in these tests."""
import json
import unittest
from unittest.mock import patch

if __package__:
    from . import compare_rotary as bench
else:
    import compare_rotary as bench


def log(cmd):
    fused = "--fused-packed-adamw" in cmd
    packed = fused or "--packed-moments" in cmd
    cache = "--fp8-weight-cache" in cmd
    plan = "--plan-only" in cmd
    accum = int(cmd[cmd.index("--accumulations") + 1])
    rows = int(cmd[cmd.index("--microbatch-rows") + 1])
    weighted = "--agent-loss" in cmd
    interval = int(cmd[cmd.index("--checkpoint-blocks") + 1]) if "--checkpoint-blocks" in cmd else 0
    lines = [f"agent_loss={str(weighted).lower()} rows={rows} positions_per_update={128*accum*rows}",
             "parameters=32000000 sequence=128 graph_s=0.031",
             f"optimizer=adamw checkpoint_interval={interval}",
             f"moment_bits={8 if packed else 32}", f"fused_packed_adamw={str(fused).lower()}"]
    if "--native-fp8" in cmd:
        info = dict(forward=41, input_gradient=41, weight_gradient=41,
                    cached_weight_packs=16 if cache else 0)
        if plan:
            lines.append(f"native_fp8={json.dumps(info, separators=(',', ':'))} fp8_scratch_bytes=1024")
        else:
            fields = ", ".join(f"{k}: {v}" for k, v in info.items())
            lines.append(f"native_fp8=Fp8Info {{ {fields} }}")
    if plan:
        size = (256 if packed else 512) * 2**20
        lines.append(f'microbatch_rows={rows} estimated_bytes={size} logical_plan={{"moments_bytes":{size-4096},"graph_bytes":4096}}')
        lines.append(f"streaming_estimated_bytes={size-1024} streaming_graph_bytes=3072")
        return "\n".join(lines)
    lines.append("setup_s=0.8")
    if "--autotune-matmuls" in cmd:
        lines.append('autotune={"local_hits":10,"reports":["GEMM disk=hit"],"replacements":3}')
    for step, speed in enumerate([100, 8000, 16000, 10000], 1):
        speed *= 2 if fused else 1
        pool = (800 if step == 1 else 640) - (256 if packed else 0)
        launches = 100 if step == 1 else 48
        lines.append(f"step={step} loss={6-step}.00000 grad_norm=1.5000 seconds={128*accum*rows/speed:.8f} "
                     f"tokens_per_s={speed} pool_used_high_mib={pool} pool_reserved_high_mib=900 "
                     f"kernel_launches={launches}")
        if cache:
            lines.append(f"fp8_weight_cache_hits={step*(accum-1)} fp8_weight_cache_misses={step}")
    return "\n".join(lines)


@patch.object(bench.subprocess, "run")
class Comparison(unittest.TestCase):
    def test_preview_and_explicit_hardware_opt_in(self, run):
        for argv in ([], ["--dry-run", "--gpu"], ["--plan-only", "--dry-run"]):
            report = bench.run(bench.options(argv))
            self.assertTrue(report["dry_run"])
            self.assertEqual(len(report["results"]), 6)
        run.assert_not_called()

    def test_plan_never_requests_hardware_or_reports_throughput(self, run):
        run.side_effect = lambda cmd, **kw: bench.subprocess.CompletedProcess(cmd, 0, log(cmd))
        report = bench.run(bench.options(["--plan-only"]))
        for call in run.call_args_list:
            self.assertIn("--plan-only", call.args[0])
            self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        fused = report["results"]["fp8_fused"]
        self.assertEqual(fused["estimated_mib_saved_vs_bf16_dense"], 256)
        self.assertNotIn("median_tokens_per_s", fused)
        self.assertEqual(fused["streaming_estimated_mib"], 256 - 1/1024)
        broken = log(fused["command"]).replace("streaming_graph_bytes=3072", "streaming_graph_bytes=1")
        with self.assertRaises(ValueError):
            bench.summarize(bench.options(["--plan-only"]), "fp8_fused", broken)

    def test_steady_state_controls_and_cache(self, run):
        run.side_effect = lambda cmd, **kw: bench.subprocess.CompletedProcess(cmd, 0, log(cmd))
        args = bench.options(["--gpu", "--steps", "4", "--warmup", "1",
                              "--accumulations", "4", "--fp8-weight-cache"])
        rows = bench.run(args)["results"]
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows["bf16_dense"]["median_tokens_per_s"], 10000)
        fused = rows["fp8_cached_fused"]
        self.assertEqual(fused["steps"][-1]["cache_hits"], 12)
        self.assertEqual(fused["median_kernel_launches"], 48)
        self.assertEqual(fused["speedup_vs_bf16_dense"], 2)
        self.assertEqual(fused["pool_mib_saved_vs_bf16_dense"], 256)
        self.assertEqual(fused["peak_pool_used_mib"], 544)
        self.assertEqual(fused["comparisons"]["fp8_cached_packed"]["speedup"], 2)
        self.assertEqual(fused["comparisons"]["fp8_fused"]["max_loss_delta"], 0)
        self.assertEqual((fused["first_loss"], fused["last_loss"], fused["last_grad_norm"]), (5, 2, 1.5))

    def test_agent_matched_controls(self, run):
        run.side_effect = lambda cmd, **kw: bench.subprocess.CompletedProcess(cmd, 0, log(cmd))
        options = ["--model", "350m", "--fused-only", "--agent", "--checkpoint-blocks", "2",
                   "--microbatch-rows", "2", "--accumulations", "4", "--fp8-weight-cache"]
        plan = bench.run(bench.options(options + ["--plan-only"]))
        self.assertEqual(list(plan["results"]), ["bf16_fused", "fp8_fused", "fp8_cached_fused"])
        args = bench.options(options + ["--gpu", "--steps", "4", "--autotune-matmuls"])
        with patch.dict(bench.os.environ, {"TNSR_AUTOTUNE_CACHE_DIR": "cache"}):
            results = bench.run(args)["results"]
        repeat = results["bf16_tuned_repeat_fused"]
        self.assertEqual(repeat["autotune"]["disk_hits"], 1)
        self.assertEqual(repeat["comparisons"]["bf16_tuned_fused"]["setup_seconds_saved"], 0)
        tuned = results["bf16_tuned_fused"]
        self.assertIn("--window", tuned["command"])
        self.assertEqual(tuned["autotune"]["replacements"], 3)
        self.assertEqual(tuned["setup_s"], 0.8)
        self.assertEqual(results["fp8_fused"]["comparisons"]["bf16_fused"]["speedup"], 1)
        self.assertEqual(tuned["speedup_vs_bf16_fused"], 1)
        valid = log(tuned["command"])
        for malformed in [valid.replace("agent_loss=true", "agent_loss=false"),
                          valid.replace("rows=2", "rows=1"), valid.replace("autotune=", "missing="),
                          valid.replace("positions_per_update=1024", "positions_per_update=512")]:
            with self.assertRaises(ValueError):
                bench.summarize(args, "bf16_tuned_fused", malformed)

    def test_rejects_incomplete_nonfinite_and_fallback_results(self, run):
        args = bench.options(["--gpu", "--steps", "4"])
        cmd = dict(bench.commands(args))["fp8_fused"]
        valid = log(cmd)
        for malformed in [valid.rsplit("\n", 1)[0], valid.replace("5.00000", "nan"),
                          valid.replace("fused_packed_adamw=true", "fused_packed_adamw=false"),
                          valid.replace("forward: 41", "forward: 0"),
                          valid.replace("tokens_per_s=200 ", "tokens_per_s=400 ")]:
            with self.assertRaises(ValueError):
                bench.summarize(args, "fp8_fused", malformed)
        run.assert_not_called()
