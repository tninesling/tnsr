#!/usr/bin/env bash
# Only public data. No model or local file is uploaded.
set -eu
mkdir -p "$1"
cd "$1"
fetch() {
  local name="$1" repo="$2" revision="$3" file="$4" hash="$5"
  if [[ ! -e "$name.parquet" ]]; then
    curl --fail --location --retry 3 --max-time 1400 --silent --show-error \
      --output "$name.tmp" "https://huggingface.co/datasets/$repo/resolve/$revision/$file"
    echo "$hash  $name.tmp" | sha256sum --check
    mv "$name.tmp" "$name.parquet"
  fi
  echo "$hash  $name.parquet" | sha256sum --check
}
smollm=3ba9d605774198c5868892d7a8deda78031a781f
fetch english HuggingFaceTB/smollm-corpus "$smollm" fineweb-edu-dedup/train-00000-of-00234.parquet \
  220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309
fetch school HuggingFaceTB/smollm-corpus "$smollm" cosmopedia-v2/train-00000-of-00104.parquet \
  5a25721146377d6e7f288c244e991df93e672b8cc3e535fd4aac5da4cdb1491d
fetch papers t14n/arxiv-complete-with-pdf-text 953179ab022061df191982102ba247e8e285e0c5 \
  paper_text/backfill-00001.parquet 77b401d7cab1dce2de8cc72a80ab95bf0e1720313f09f9cb028535512c6ba549
