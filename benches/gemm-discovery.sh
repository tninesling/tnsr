#!/usr/bin/env bash
# Prepare on the CPU, then run the very same binary under the shared GPU lock.
set -euo pipefail
usage() {
    echo "usage: $0 prepare NEW_DIR | run PREPARED_DIR GPU_LOCK | summary REPORT_JSON" >&2
    exit 2
}
busy() {
    echo "GPU unavailable ($1). No benchmark started." >&2
    exit 75
}
suite=ptx::graph::bf16_tuning
worker=$suite::discovery::benchmark_discovered_gemms
summary() {
    jq -r '
      ["case","valid","total","winner_rank","median_us","paired_speedup","registers","local_bytes"],
      (.candidates | group_by(.case)[] |
        [.[] | select(.timing.status=="verified")] as $ok |
        ($ok | min_by(.timing.median_us)) as $win |
        [.[0].case, ($ok|length), length, $win.rank, $win.timing.median_us,
         $win.timing.paired_speedup,$win.compiled.registers_per_thread,$win.compiled.local_bytes_per_thread])
      | @csv' "$1"
}
case ${1:-} in
prepare)
    [[ $# == 2 ]] || usage
    mkdir -- "$2"
    dir=$(realpath "$2")
    cd "$(dirname "$0")/.."
    export CUDA_VISIBLE_DEVICES=""
    cargo test --release --locked -p tnsr-cuda --lib --features cuda,decoder-test-support \
        --no-run --message-format=json-render-diagnostics >"$dir/build.jsonl"
    binary=$(jq -r 'select(.target.name=="tnsr_cuda" and .executable!=null) | .executable' "$dir/build.jsonl")
    cp -- "$binary" "$dir/runner"
    git rev-parse HEAD >"$dir/revision"
    git status --short >"$dir/worktree"
    cd "$dir"
    ./runner --list --ignored | grep -Fx "$worker: test"
    ./runner --exact "$suite::gemm_discovery_sweep" --nocapture --test-threads=1 >preflight.log
    sed -n 's/^.*GEMM,//p' preflight.log >plan.csv
    count=$(sed -n 's/^GEMM_COUNT=//p' preflight.log)
    [[ "$count" =~ ^[1-9][0-9]*$ && $(wc -l <plan.csv) == $((count + 1)) ]]
    sha256sum runner plan.csv >checksums
    echo "Prepared $count GEMMs in $dir"
    ;;
run)
    [[ $# == 3 ]] || usage
    lock=$(realpath -e -- "$3")
    [[ -f "$lock" ]] || usage
    cd "$2"
    sha256sum --check checksums
    [[ ! -e results ]] || { echo 'Results already exist.' >&2; exit 1; }
    exec 9<"$lock"
    flock -n 9 || busy 'lock held'
    for pass in 1 2; do
        [[ ! -e "$(dirname "$lock")/forty-five.waiting" ]] || busy 'training queued'
        jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        [[ -z "$jobs" ]] || busy 'compute process present'
        if [[ $pass == 1 ]]; then sleep 5; fi
    done
    nvidia-smi --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm --format=csv >device.csv
    export TNSR_GEMM_OUTPUT="$PWD/results"
    ./runner --ignored --exact "$worker" --nocapture --test-threads=1 2>&1 | tee benchmark.log
    count=$(( $(wc -l <plan.csv) - 1 ))
    jq -e --argjson count "$count" '.verified == $count and (.candidates|length)==$count' results/report.json >/dev/null
    summary results/report.json | tee results/summary.csv
    ;;
summary)
    [[ $# == 2 ]] || usage
    summary "$2"
    ;;
*) usage ;;
esac
