import os
from collections.abc import Mapping
from functools import partial
from typing import Any

from verifiers.v1 import pool_serve_kwargs
from verifiers.v1.runtimes import set_base_sandbox_labels
from verifiers.v1.serve import env_config_data, serve_env

from prime_rl.configs.env_server import EnvServerConfig
from prime_rl.orchestrator.utils import setup_env_server_logging
from prime_rl.utils.config import cli
from prime_rl.utils.process import set_proc_title
from prime_rl.utils.utils import clean_exit


def stamp_ucloud_job_labels(
    config_data: dict[str, Any],
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Stamp per-job identifiers onto every UCloud runtime's ``labels`` dict so
    job-exit cleanup sweeps only sandboxes belonging to this Slurm job / run."""
    env = os.environ if environ is None else environ
    extra: dict[str, str] = {}
    if slurm_job_id := env.get("SLURM_JOB_ID"):
        extra["slurm_job_id"] = slurm_job_id
    if prl_run_id := env.get("PRL_RUN_ID"):
        extra["prl_run_id"] = prl_run_id
    run_name = env.get("PRL_RUN_NAME")
    if not extra and not run_name:
        return config_data

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            runtime = node.get("runtime")
            if isinstance(runtime, dict) and runtime.get("type") == "ucloud":
                labels = runtime.get("labels")
                if labels is None:
                    labels = {}
                    runtime["labels"] = labels
                if isinstance(labels, dict):
                    labels.update(extra)
                    if run_name:
                        labels.setdefault("prl_run_name", run_name)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(config_data)
    return config_data


def setup_worker(log_level: str | None, json_logging: bool, sandbox_labels: list[str]) -> None:
    setup_env_server_logging(log_level, json_logging)
    set_base_sandbox_labels(sandbox_labels)


@clean_exit
def run_server(config: EnvServerConfig):
    run_name = os.environ.get("PRL_RUN_NAME")
    sandbox_labels = [run_name] if run_name else []
    config_data = stamp_ucloud_job_labels(env_config_data(config.env))
    # ``serve.pool`` (static or elastic) sizes the server. serve_env applies the worker
    # setup in this process and in every spawned worker.
    serve_env(
        **pool_serve_kwargs(config.serve.pool),
        address=config.serve.address,
        log_setup=partial(setup_worker, config.log.level, config.log.json_logging, sandbox_labels),
        config_data=config_data,
        max_concurrent=config.serve.max_concurrent,
    )


def main():
    """Main entry-point for the env server. Run using `uv run env-server`"""
    set_proc_title("EnvServer")
    run_server(cli(EnvServerConfig))


if __name__ == "__main__":
    main()
