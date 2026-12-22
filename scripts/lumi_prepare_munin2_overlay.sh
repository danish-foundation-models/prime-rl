#!/usr/bin/env bash
# Materialize a separate, content-addressed overlay for Munin 2.1 TP8/EP8.
# The pinned gfx90a vLLM export and SIF are read-only inputs.
set -euo pipefail

root=${LUMI_ROOT:-/scratch/project_465002751/rasmus}
rev=92c722822f2a0e42eaaca112c0854217c809f1df
base=$root/.runtime/vllm-overlays/$rev
patch_file=$(realpath "$(dirname "$0")/../configs/lumi/munin2/gfx90a-ep8.patch")
hash=$(sha256sum "$patch_file" | cut -d' ' -f1)
parent=$root/artifacts/runtime/munin2-vllm
out=$parent/$rev-${hash:0:12}

if [[ ! -f "$out/.ready" ]]; then
    [[ -f "$base/.ready" && $(cat "$base/.ready") == "$rev" ]] || {
        echo "Missing base overlay $base" >&2
        exit 1
    }
    mkdir -p "$parent"
    stage=$(mktemp -d "$parent/.build.XXXXXXXX")
    cp -a "$base/vllm" "$base/FILES" "$base/SOURCE" "$stage/"
    git -C "$stage" apply --no-index "$patch_file"
    printf 'munin2_patch_sha256=%s\n' "$hash" >> "$stage/SOURCE"
    printf '%s\n' "$rev" > "$stage/.ready"
    mv -T "$stage" "$out" || [[ -f "$out/.ready" ]]
fi
grep -Fxq "munin2_patch_sha256=$hash" "$out/SOURCE"
printf '%s\n' "$out"
