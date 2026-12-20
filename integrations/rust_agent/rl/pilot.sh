#!/usr/bin/env bash
# Local 45M pilot. No arguments performs a preview and starts no training.
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$HOME/code/tnsr-dec19-rl-pilot"
store="$HOME/Documents/tnsr"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps" RAYON_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
base="$store/rl-2026-12-19"
dense="$store/dense45-2026-12-19"
parent="$dense/control/paired/step-306"
run="$base/paired-pilot"
trainer="$base/trainer"
tok="$store/runs/rust-day/tokenizer.json"
action=${1:-preview}
rounds=${2:-2}
[[ "$rounds" =~ ^([1-9]|[1-9][0-9]|100)$ ]] || { echo "Expected 1 to 100 total rounds."; exit 2; }
(cd "$base" && sha256sum -c binaries.sha256)
if [[ ! -f "$parent/state.json" ]]; then
    echo "The paired 45M control checkpoint is still pending. No RL run started."
    if [[ "$action" == preview ]]; then exit 0; else exit 1; fi
fi
cmd=("$py" -u -m integrations.rust_agent.rl.loop "$trainer" "$parent" "$tok" "$run"
    --cuda --rounds "$rounds" --limit 32 --samples 8 --workers 2 --seed 1219
    --reward-bank "$dense/collection/reward" --temperature 0.8 --lr 1e-6 --clip 0.2 --beta 0.01 --epochs 1)
if [[ "$action" == preview && -d "$run" ]] || [[ "$action" == resume ]]; then cmd+=(--resume); fi
assess() {
    "$py" -u -m integrations.rust_agent.rl.assess "$trainer" "$1" "$tok" "$2" \
        --workers 2 --samples 8 --apollo "$store/night-2026-12-18/followup"
}
case "$action" in
    preview) "${cmd[@]}";;
    parent) assess "$parent" "$base/paired-parent-dev";;
    child)
        latest=$("$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["updates"]>0; print(p["checkpoint"])' "$run/progress.json")
        assess "$latest" "$base/paired-child-dev-$(basename "$(dirname "$latest")")"
        ;;
    run|resume)
        if [[ "$action" == run && "$rounds" != 2 ]]; then echo "Use the two-round pilot first."; exit 2; fi
        "${cmd[@]}" > /dev/null
        "$py" -c 'from integrations.rust_agent.rl.overnight import gpu_guard; gpu_guard()'
        "$base/cuda-test" --ignored --test-threads=1 grpo::tests:: | tee "$base/cuda-test.log"
        grep -Fq 'test grpo::tests::continuity::persistent_cuda_matches_two_uninterrupted_steps ... ok' "$base/cuda-test.log"
        "${cmd[@]}" --run
        ;;
    *) echo "Usage: pilot.sh [preview|parent|run|resume|child] [total-rounds]"; exit 2;;
esac
