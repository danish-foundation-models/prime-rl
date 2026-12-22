#!/usr/bin/env bash
set -euo pipefail
REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ROUTER_BIN="$REPO_DIR/third_party/llmd/bin"
check_router_binary() {
  local binary="$ROUTER_BIN/$1" arg="$2" rc
  [[ -x "$binary" ]] || {
    echo "FATAL: missing executable $binary; provision third_party/llmd in this checkout before submitting" >&2
    exit 1
  }
  # Cold demand paging of the large binaries can exhaust the probe timeout
  # on Lustre. Read sequentially first, then still run the real executable.
  timeout 180 cat "$binary" >/dev/null || {
    rc=$?
    echo "FATAL: reading $binary for the router preflight failed (status $rc)" >&2
    exit "$rc"
  }
  timeout 180 "$binary" "$arg" 2>&1 || {
    rc=$?
    echo "FATAL: router check failed for $binary $arg (status $rc)" >&2
    exit "$rc"
  }
}
check_router_binary epp --help >/dev/null
check_router_binary envoy --version
if [[ ${1:-} == --pd ]]; then
  check_router_binary pd-sidecar --help >/dev/null
fi
echo "llm-d executable preflight passed inside the operational container"
