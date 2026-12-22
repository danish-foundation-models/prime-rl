import importlib.util
from pathlib import Path


def _cleanup_module():
    script = Path(__file__).parents[3] / "scripts" / "cleanup_ucloud_sandboxes.py"
    spec = importlib.util.spec_from_file_location("cleanup_ucloud_sandboxes", script)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ucloud_labels_reads_legacy_v0_env_args(tmp_path):
    config = tmp_path / "orchestrator.toml"
    config.write_text(
        """
[orchestrator]

[[orchestrator.train.env]]
name = "legacy"

[orchestrator.train.env.args]
sandbox_backend = "ucloud"
labels = ["legacy-label"]
""".strip()
    )

    cleanup = _cleanup_module()

    assert cleanup._ucloud_labels(config) == ["legacy-label"]


def test_ucloud_labels_reads_native_v1_harness_runtime(tmp_path):
    config = tmp_path / "orchestrator.toml"
    config.write_text(
        """
[orchestrator]

[[orchestrator.train.env]]
name = "native"

[orchestrator.train.env.harness.runtime]
type = "ucloud"
labels = ["native-label"]
""".strip()
    )

    cleanup = _cleanup_module()

    assert cleanup._ucloud_labels(config) == ["native-label"]


def test_matches_labels_supports_kv_and_isolates_other_jobs():
    cleanup = _cleanup_module()

    kv = cleanup._parse_label_kv(["slurm_job_id=24502206", "prl_run_id=abc-123"])
    assert cleanup._matches_labels({"slurm_job_id": "24502206", "run": "r1"}, bool_labels=set(), kv_labels=kv)
    assert cleanup._matches_labels({"prl_run_id": "abc-123"}, bool_labels=set(), kv_labels=kv)
    assert not cleanup._matches_labels({"slurm_job_id": "99999999", "run": "r1"}, bool_labels=set(), kv_labels=kv)
    assert not cleanup._matches_labels({"run": "r1"}, bool_labels=set(), kv_labels=kv)


def test_delete_sandboxes_parallel_and_deadline():
    cleanup = _cleanup_module()
    deleted: list[str] = []

    class FakeClient:
        def delete_sandbox(self, sid: str) -> None:
            deleted.append(sid)

    attempted, ok, failed = cleanup._delete_sandboxes(
        FakeClient(),
        ["sb-1", "sb-2", "sb-3"],
        dry_run=False,
        max_workers=4,
        deadline=None,
    )
    assert (attempted, ok, failed) == (3, 3, 0)
    assert sorted(deleted) == ["sb-1", "sb-2", "sb-3"]

    # Expired deadline skips deletes cleanly.
    deleted.clear()
    attempted, ok, failed = cleanup._delete_sandboxes(
        FakeClient(),
        ["sb-4", "sb-5"],
        dry_run=False,
        max_workers=2,
        deadline=0.0,
    )
    assert (attempted, ok, failed) == (2, 0, 2)
    assert deleted == []


def test_stamp_ucloud_job_labels_injects_per_job_ids():
    from prime_rl.entrypoints.env_server import stamp_ucloud_job_labels

    config_data = {
        "taskset": {"id": "multiswe"},
        "agent": {
            "runtime": {
                "type": "ucloud",
                "labels": {"run": "munin2-1-lumi-r1-20261204"},
            }
        },
        "other_agent": {
            "runtime": {
                "type": "prime",
                "labels": ["keep-me"],
            }
        },
    }
    stamped = stamp_ucloud_job_labels(
        config_data,
        environ={
            "SLURM_JOB_ID": "24509999",
            "PRL_RUN_ID": "uuid-test-1234",
            "PRL_RUN_NAME": "rl-munin2-1-test",
        },
    )
    assert stamped["agent"]["runtime"]["labels"] == {
        "run": "munin2-1-lumi-r1-20261204",
        "slurm_job_id": "24509999",
        "prl_run_id": "uuid-test-1234",
        "prl_run_name": "rl-munin2-1-test",
    }
    assert stamped["other_agent"]["runtime"]["labels"] == ["keep-me"]
