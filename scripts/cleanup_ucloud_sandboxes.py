#!/usr/bin/env python3
"""Terminate UCloud sandboxes tagged by a PRIME-RL config."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time
import tomllib
from pathlib import Path
from typing import Any


def _ucloud_labels(config_path: Path) -> list[str]:
    with config_path.open("rb") as f:
        config = tomllib.load(f)

    orchestrator = config.get("orchestrator")
    if not isinstance(orchestrator, dict):
        orchestrator = config

    labels: list[str] = []

    sections = [orchestrator.get("train", {})]
    if isinstance(orchestrator.get("eval"), dict):
        sections.append(orchestrator["eval"])

    for section in sections:
        envs = section.get("env", []) if isinstance(section, dict) else []
        if not isinstance(envs, list):
            continue
        for env in envs:
            if not isinstance(env, dict):
                continue
            labels.extend(_ucloud_labels_from_env(env))
            args = env.get("args", {})
            if not isinstance(args, dict):
                continue
            if str(args.get("sandbox_backend") or "").lower() != "ucloud":
                continue

            raw_labels = args.get("labels") or []
            if isinstance(raw_labels, str):
                raw_labels = [raw_labels]
            if isinstance(raw_labels, list):
                labels.extend(str(label) for label in raw_labels)

    return sorted(set(labels))


def _ucloud_labels_from_env(env: dict[str, Any]) -> list[str]:
    labels: list[str] = []
    runtime = env.get("runtime")
    harness = env.get("harness")
    if isinstance(harness, dict):
        runtime = harness.get("runtime", runtime)
    if not isinstance(runtime, dict):
        return labels
    if str(runtime.get("type") or "").lower() != "ucloud":
        return labels
    raw_labels = runtime.get("labels") or []
    if isinstance(raw_labels, str):
        raw_labels = [raw_labels]
    if isinstance(raw_labels, list):
        labels.extend(str(label) for label in raw_labels)
    return labels


def _sandbox_id(record: dict[str, Any]) -> str | None:
    spec = record.get("spec")
    if isinstance(spec, dict) and spec.get("id"):
        return str(spec["id"])
    if record.get("id"):
        return str(record["id"])
    return None


def _sandbox_labels(record: dict[str, Any]) -> dict[str, Any]:
    spec = record.get("spec")
    if isinstance(spec, dict) and isinstance(spec.get("labels"), dict):
        return spec["labels"]
    labels = record.get("labels")
    return labels if isinstance(labels, dict) else {}


def _parse_label_kv(items: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--label-kv expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key or not value:
            raise ValueError(f"--label-kv expects non-empty KEY=VALUE, got {item!r}")
        pairs.append((key, value))
    return pairs


def _matches_labels(
    sandbox_labels: dict[str, Any],
    *,
    bool_labels: set[str],
    kv_labels: list[tuple[str, str]],
) -> bool:
    if any(sandbox_labels.get(label) == "true" for label in bool_labels):
        return True
    return any(str(sandbox_labels.get(key)) == value for key, value in kv_labels if key in sandbox_labels)


def _delete_sandboxes(
    client: Any,
    sandbox_ids: list[str],
    *,
    dry_run: bool,
    max_workers: int,
    deadline: float | None,
) -> tuple[int, int, int]:
    """Delete sandbox IDs in parallel up to an optional monotonic deadline.

    Returns ``(attempted, deleted, failed)``.
    """
    if not sandbox_ids:
        return 0, 0, 0
    if dry_run:
        for sandbox_id in sandbox_ids[:20]:
            print(f"would delete sandbox {sandbox_id}")
        if len(sandbox_ids) > 20:
            print(f"... and {len(sandbox_ids) - 20} more")
        return len(sandbox_ids), 0, 0

    verbose = len(sandbox_ids) <= 20
    deleted = 0
    failed = 0
    attempted = 0

    def _delete_one(sandbox_id: str) -> tuple[str, Exception | None]:
        if deadline is not None and time.monotonic() >= deadline:
            return sandbox_id, TimeoutError("cleanup deadline reached before delete")
        try:
            client.delete_sandbox(sandbox_id)
            return sandbox_id, None
        except Exception as exc:
            return sandbox_id, exc

    workers = max(1, min(max_workers, len(sandbox_ids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_delete_one, sid) for sid in sandbox_ids]
        for fut in as_completed(futures):
            sandbox_id, exc = fut.result()
            attempted += 1
            if exc is None:
                deleted += 1
                if verbose:
                    print(f"deleted sandbox {sandbox_id}")
            else:
                failed += 1
                if verbose or failed <= 10:
                    print(f"failed to delete sandbox {sandbox_id}: {exc}", file=sys.stderr)
    if failed > 10 and not verbose:
        print(f"... ({failed} total delete failures)", file=sys.stderr)
    return attempted, deleted, failed


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, help="Resolved PRIME-RL TOML config.")
    parser.add_argument(
        "--label",
        action="append",
        default=[],
        help="UCloud boolean label to clean (matches label='true'). Can be provided multiple times.",
    )
    parser.add_argument(
        "--label-kv",
        action="append",
        default=[],
        help="UCloud key=value label to clean (e.g. slurm_job_id=12345). Can be provided multiple times.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=24,
        help="Concurrent delete worker threads (default: 24).",
    )
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=None,
        help="Optional overall wall-clock budget in seconds for the cleanup sweep.",
    )
    parser.add_argument(
        "--sandbox-id",
        action="append",
        default=[],
        help="UCloud sandbox ID to delete directly. Can be provided multiple times.",
    )
    parser.add_argument(
        "--sandbox-ids-file",
        type=Path,
        help="File containing UCloud sandbox IDs to delete directly, one per line.",
    )
    parser.add_argument(
        "--prepared-capacity-id",
        action="append",
        default=[],
        help="UCloud prepared-capacity ID to delete. Can be provided multiple times.",
    )
    parser.add_argument(
        "--prepared-capacity-ids-file",
        type=Path,
        help="File containing UCloud prepared-capacity IDs to delete, one per line.",
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=30.0,
        help="Per-request timeout for UCloud API calls.",
    )
    parser.add_argument(
        "--allow-list-failure",
        action="store_true",
        help="Return success if direct cleanup works but list_sandboxes fails.",
    )
    parser.add_argument("--dry-run", action="store_true", help="List without deleting.")
    args = parser.parse_args()

    labels = list(args.label)
    if args.config:
        labels.extend(_ucloud_labels(args.config))

    labels = sorted(set(labels))
    kv_labels = _parse_label_kv(args.label_kv)
    if not labels and not kv_labels:
        print("No UCloud labels found to clean.", file=sys.stderr)

    deadline = (time.monotonic() + args.deadline_seconds) if args.deadline_seconds is not None else None

    try:
        from ucloud_sandboxes_sdk import SandboxClient
    except ImportError as exc:
        print(f"Failed to import ucloud_sandboxes_sdk: {exc}", file=sys.stderr)
        return 1

    import os

    base_url = (
        os.environ.get("UCLOUD_SANDBOX_API_URL")
        or os.environ.get("UCLOUD_SANDBOX_URL")
        or os.environ.get("UCLOUD_SANDBOX_BASE_URL")
    )
    token = os.environ.get("UCLOUD_SANDBOX_API_TOKEN")
    if not base_url or not token:
        print(
            "UCloud cleanup requires UCLOUD_SANDBOX_API_URL and UCLOUD_SANDBOX_API_TOKEN.",
            file=sys.stderr,
        )
        return 1

    client = SandboxClient(
        base_url,
        timeout_seconds=args.request_timeout_seconds,
        api_token=token,
    )

    total = 0
    sandbox_ids = list(args.sandbox_id)
    if args.sandbox_ids_file and args.sandbox_ids_file.exists():
        sandbox_ids.extend(
            line.strip()
            for line in args.sandbox_ids_file.read_text().splitlines()
            if line.strip()
        )
    sandbox_ids = sorted(set(sandbox_ids))
    if sandbox_ids:
        print(f"Found {len(sandbox_ids)} explicit UCloud sandbox ID(s) to clean")
        for sandbox_id in sandbox_ids:
            total += 1
            if args.dry_run:
                print(f"would delete sandbox {sandbox_id}")
                continue
            print(f"deleting sandbox {sandbox_id}")
            try:
                client.delete_sandbox(sandbox_id)
            except Exception as exc:
                print(f"failed to delete sandbox {sandbox_id}: {exc}", file=sys.stderr)

    prepared_capacity_ids = list(args.prepared_capacity_id)
    if args.prepared_capacity_ids_file and args.prepared_capacity_ids_file.exists():
        prepared_capacity_ids.extend(
            line.strip()
            for line in args.prepared_capacity_ids_file.read_text().splitlines()
            if line.strip()
        )
    prepared_capacity_ids = sorted(set(prepared_capacity_ids))
    if prepared_capacity_ids:
        print(
            f"Found {len(prepared_capacity_ids)} explicit UCloud prepared-capacity ID(s) "
            "to clean"
        )
        for prepare_id in prepared_capacity_ids:
            total += 1
            if args.dry_run:
                print(f"would delete prepared capacity {prepare_id}")
                continue
            print(f"deleting prepared capacity {prepare_id}")
            try:
                client.delete_prepared_capacity(prepare_id)
            except Exception as exc:
                print(
                    f"failed to delete prepared capacity {prepare_id}: {exc}",
                    file=sys.stderr,
                )

    if labels or kv_labels:
        label_set = set(labels)
        targets: list[str] = []
        try:
            records = client.list_sandboxes()
        except Exception as exc:
            print(f"failed to list UCloud sandboxes by label: {exc}", file=sys.stderr)
            if args.allow_list_failure:
                print(f"Total matched UCloud resource(s): {total}")
                return 0
            return 1

        for record in records:
            if isinstance(record, dict):
                sandbox_id = _sandbox_id(record)
                sandbox_labels = _sandbox_labels(record)
                if sandbox_id and _matches_labels(
                    sandbox_labels,
                    bool_labels=label_set,
                    kv_labels=kv_labels,
                ):
                    targets.append(sandbox_id)

        desc_parts = [*labels, *(f"{k}={v}" for k, v in kv_labels)]
        print(f"Found {len(targets)} UCloud sandbox(es) for labels: {', '.join(desc_parts)}")
        attempted, deleted, failed = _delete_sandboxes(
            client,
            targets,
            dry_run=args.dry_run,
            max_workers=args.max_workers,
            deadline=deadline,
        )
        total += len(targets)
        if not args.dry_run and targets:
            print(f"Cleanup sweep complete: deleted={deleted} failed={failed} attempted={attempted}/{len(targets)}")

    print(f"Total matched UCloud resource(s): {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
