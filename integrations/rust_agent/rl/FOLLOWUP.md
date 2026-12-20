# Single-GPU Rust follow-up

The December 18 experiment lives in the isolated integration checkout. Its local data directory is ~/Documents/tnsr/night-2026-12-18/followup. STUDY.md and progress.json summarize the completed measurements. Each stage writes new checkpoint directories. All packs retain the local-only usage restriction. Keep the development outputs private to the evaluator.

## What the comparisons mean

- Grounded uses the existing 512-position Rust exercises on the previous focused checkpoint. Targeted starts independently from the same weights. It uses six versions of each of 960 tasks (three names and two wordings) with 30% causal replay by supervised targets. The comparison changes the data, learning rate and schedule together.
- The 128 training parameter pairs in the [pilot](README.md) are divided in deterministic generator order. The first 80 supply demonstrations. The last 48 supply rollout prompts. All 24 development pairs remain outside both training sets. The first four development pairs supply the short sampled evaluations. Eight more supply the greedy behavior contrast. The transfer panel is sealed.
- Step 64 and grpo-64 refer to 32M checkpoints. This pair compares an early supervised checkpoint with a CUDA GRPO child. A batch of 11 groups across six families supplied 44 sampled responses. Two epochs reuse that same behavior batch. The update has no reference KL penalty and no inherited Adam state. This is a small diagnostic. Evaluate the same prompts and seeds before and after.
- The contrast evaluator scores the original request, a paraphrase with identical tests, and revised behavior using a different oracle. It scores the last two as a pair. The supplemental curriculum targets those behavior differences with independently worded examples on training pairs. Success on this development panel alone cannot establish transfer.
- The labels 32m and 64m identify two new models initialized from scratch with seed 42. The pack uses 65% Rust, 15% English, 10% school material and 10% papers by rows. It retains all Apollo rows and subsamples dependency rows. Tokenizer, training stream, AdamW schedule, batch size, evaluation and training target counts match. Contrast this experiment only at equal steps. The earlier mature 32M model had substantially more pretraining.
- The optional retention arm initializes from the previous focused model. It deliberately revisits part of that model's Rust data alongside increased reading. Read the validation deltas separately from the size comparison.

## Reproduction notes

Use the environment and prebuilt binaries in [the runbook](OVERNIGHT.md). A fresh copy of the night directory needs the focused dataset, pilot, original checkpoints and access to the same sibling workday, retention and evaluation inputs. Keep the original workday training banks. Use a new, empty followup directory. These commands prepare data only.

~~~bash
mod=integrations.rust_agent.rl
mkdir "$night/followup"
for pack in curriculum scale; do
  "$py" -m "$mod.curriculum" "$night" "$pack"
done
"$py" -m "$mod.paired" "$night"
"$py" -m unittest discover -s integrations/rust_agent/rl -t .
~~~

The targeted arm trains the curriculum pack for 374 steps at 16 rows per update and peak LR 2e-5, starting at focused step 15,575. Save steps 64, 160 and 374. Use 288 validation rows in groups of 48. The grounded comparison uses 358 steps, the same batch size, peak LR 1e-5, and 2,112 validation rows in groups of 352. Both use 15% cooldown. For the RL trial, sample the first 12 reserved training prompts per level with offset 240, four samples, temperature 0.9 and seed 6144. Write the two directories policy-64-1 and policy-64-2. Run the ignored CUDA hardware test from the GRPO guide before using policy_trial. Both the policy_trial and followup modules take the night directory, the CUDA trainer and the CPU decoder in that order.

The size-study launcher needs an absolute Unix deadline within three hours and an independent process lifetime limit. It measures each model over 1,000 updates, then chooses a shared endpoint up to 14,000 updates. The full schedule stays fixed even if the available budget is shorter. It evaluates Apollo reference loss and runs the same 374-step supervised stage on each model. The separate finish_study process watches the named user service, collects results, and launches the supplemental paired stage only on successful completion with enough time left. Both processes must use the same deadline. On a time limit, keep the last atomically saved checkpoints and exclude partial metrics from comparisons.
