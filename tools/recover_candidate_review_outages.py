#!/usr/bin/env python3
"""Resume stopped, filesystem-failed review partitions behind explicit gates."""
import argparse
from contextlib import closing
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile
import time


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def quota_snapshot(text):
    rows = [line.split() for line in text.splitlines() if line.split()[:1] == ['/pfs/lustrep4']]
    if len(rows) != 1 or len(rows[0]) != 9:
        raise ValueError('Ambiguous or missing Lustre quota row')
    row = rows[0]
    numbers = [int(row[i].rstrip('*')) for i in (1, 2, 3, 5, 6, 7)]
    used_kib, soft_kib, hard_kib, used_files, soft_files, hard_files = numbers
    if min(soft_kib, hard_kib, soft_files, hard_files) <= 0:
        raise ValueError('Missing finite Lustre quota limits')
    return {'free_kib': min(soft_kib, hard_kib) - used_kib,
            'free_inodes': min(soft_files, hard_files) - used_files, 'raw': text}


def exact_index(job):
    match = re.fullmatch(r'\d+_(\d+)', job)
    return int(match[1]) if match else None


def accounting_rows(text, tag, owned=()):
    result = {}
    for line in text.splitlines():
        fields = line.split('|')
        if len(fields) < 5:
            continue
        job, state, exit_code, comment, submitted = fields[:5]
        index = exact_index(job)
        if index is None or (comment != tag and not (comment == '' and job in owned)):
            continue
        result[job] = {'job': job, 'index': index, 'state': state.split()[0],
                       'exit_code': exit_code, 'submitted': submitted, 'raw_id': fields[5] if len(fields) > 5 else job.split('_')[0]}
    return result


def command(args):
    return subprocess.check_output(args, text=True, timeout=60)


def verify_runtime_pins(environment, manifest, binding):
    if hashlib.sha256(environment.read_bytes()).hexdigest() != binding['environment_sha256']:
        raise RuntimeError('Recovery environment changed while controller was waiting')
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != binding['runtime_pin_manifest_sha256']:
        raise RuntimeError('Runtime pin manifest changed while controller was waiting')
    command(['sha256sum', '--quiet', '-c', str(manifest)])


def failure_records(root, accounting=None):
    records = []
    for path in sorted((root / 'services').glob('node-*/supervision-*.json')):
        value = json.loads(path.read_text())
        if value.get('reason') == 'client_filesystem_failure' and value.get('exit_status') == 75:
            index = exact_index(value['job'])
            if index is None or index != value['node_index']:
                raise ValueError(f'Invalid job/partition binding: {path}')
            records.append((path, value))
    recorded = {value['job'] for _, value in records}
    # An inode outage can prevent the JSON receipt while an already-open Slurm
    # stderr file still records the supervisor's explicit failure classification.
    for job, row in (accounting or {}).items():
        if job in recorded or row['state'] != 'FAILED' or row['exit_code'] != '75:0':
            continue
        path = root / f'slurm-{job}.err'
        if not path.exists():
            continue
        with path.open('rb') as handle:
            handle.seek(max(0, path.stat().st_size - 16384))
            tail = handle.read().decode(errors='replace')
        pattern = rf'^Review allocation stopping: job={re.escape(job)} status=75 reason=client_filesystem_failure failed_client=([0-3])$'
        match = re.search(pattern, tail, re.MULTILINE)
        if match:
            records.append((path, {'job': job, 'node_index': row['index'], 'exit_status': 75,
                'reason': 'client_filesystem_failure', 'failed_client_slot': int(match[1]),
                'evidence_kind': 'explicit_supervisor_stderr_after_json_write_failure'}))
    return records


def check_stopped_databases(outputs):
    """Only call while all four corresponding writer locks are held by us."""
    evidence = []
    for output in outputs:
        database = output / 'reviews.sqlite'
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)) as connection:
            deadline = time.monotonic() + 90
            connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
            check = connection.execute('PRAGMA quick_check').fetchall()
            if check != [('ok',)]:
                raise RuntimeError(f'Database requires inspection: {database}: {check}')
        evidence.append({'database': str(database), 'quick_check': 'ok'})
    return evidence


def stopped_database_verdict(outputs):
    try:
        return {'passed': True, 'checks': check_stopped_databases(outputs)}
    except (sqlite3.Error, RuntimeError) as exc:
        return {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True, help='Original campaign output root')
    parser.add_argument('--environment', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--runtime-pin-manifest', type=Path, required=True)
    parser.add_argument('--initial-submission', type=Path, required=True, help='Pinned original32-index recovery submission receipt')
    parser.add_argument('--tag', required=True, help='Exact unique Slurm comment of this recovery campaign')
    parser.add_argument('--since', required=True, help='Slurm accounting start date')
    parser.add_argument('--interval', type=float, default=60)
    parser.add_argument('--minimum-free-inodes', type=int, default=65536)
    parser.add_argument('--minimum-free-kib', type=int, default=268435456)
    parser.add_argument('--max-outage-retries', type=int, default=3)
    parser.add_argument('--max-allocation-cycles', type=int, default=16)
    parser.add_argument('--max-hours', type=float, default=336)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 1 or args.max_outage_retries < 1:
        parser.error('Positive retry count and at least a one-second polling interval are required')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = args.state_dir / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {'attempts': [], 'training_admitted': False}
    initial = json.loads(args.initial_submission.read_text())
    if sorted(initial['array_indices']) != list(range(32)) or initial['partition_count'] != 128:
        raise ValueError('This controller requires the fixed32-node,128-partition campaign')
    binding = {'root': str(args.root.resolve()), 'environment_sha256': hashlib.sha256(args.environment.read_bytes()).hexdigest(),
               'initial_submission_sha256': hashlib.sha256(args.initial_submission.read_bytes()).hexdigest(),
               'runtime_pin_manifest_sha256': hashlib.sha256(args.runtime_pin_manifest.read_bytes()).hexdigest(), 'tag': args.tag}
    owned = set(state.get('owned_jobs', [])) | {f"{initial['job_id']}_{index}" for index in initial['array_indices']}
    for attempt in state['attempts']:
        if attempt.get('new_job'):
            owned.add(f"{attempt['new_job']}_{attempt['index']}")
    state['owned_jobs'] = sorted(owned)
    if state.get('binding', binding) != binding:
        raise RuntimeError('Controller environment/root/tag changed; use a new state directory')
    state['binding'] = binding
    state.setdefault('manual_holds', {})
    # A process crash between sbatch and recording its job ID must not duplicate work.
    if any(item['state'] in {'submitting', 'submission_failed_or_ambiguous'} for item in state['attempts']):
        raise RuntimeError('An interrupted submission needs Slurm reconciliation before this controller resumes')
    atomic_json(state_path, state)
    healthy_samples = 0
    deadline = time.monotonic() + args.max_hours * 3600
    while time.monotonic() < deadline:
        report = {'updated_unix': time.time(), 'training_admitted': False, 'execute': args.execute, 'actions': []}
        try:
            quota = quota_snapshot(command(['lfs', 'quota', '-p', '3465002751', '/pfs/lustrep4']))
            report['quota'] = quota
            healthy = quota['free_inodes'] >= args.minimum_free_inodes and quota['free_kib'] >= args.minimum_free_kib
            healthy_samples = healthy_samples + 1 if healthy else 0
            report['consecutive_healthy_quota_samples'] = healthy_samples
            active_text = command(['squeue', '-h', '-r', '-u', getpass.getuser(), '-o', '%i|%T|%k'])
            active = set()
            for line in active_text.splitlines():
                fields = line.split('|')
                if len(fields) == 3 and (fields[2] == args.tag or fields[0] in owned):
                    index = exact_index(fields[0])
                    if index not in range(32):
                        raise ValueError('Unexpected tagged partition')
                    active.add(index); owned.add(fields[0])
            raw_accounting = command(['sacct', '-X', '-n', '-P', '-u', getpass.getuser(), '-S', args.since,
                '--format=JobID%40,State%30,ExitCode,Comment%100,Submit,JobIDRaw%40'])
            # AccountingStoreFlags need not include job_comment. Follow the native
            # continuation receipt only from an already-owned parent/raw job ID.
            while True:
                accounting = accounting_rows(raw_accounting, args.tag, owned)
                additions = set()
                for row in accounting.values():
                    receipt = args.root / 'services' / f"node-{row['index']}" / f"continuation-{row['raw_id']}.jobid"
                    if not receipt.exists():
                        continue
                    value = receipt.read_text().strip()
                    if not re.fullmatch(r'\d+(;\w+)?', value):
                        raise ValueError(f'Ambiguous continuation receipt: {receipt}')
                    additions.add(f"{value.split(';')[0]}_{row['index']}")
                if additions <= owned:
                    break
                owned.update(additions)
            if state['owned_jobs'] != sorted(owned):
                state['owned_jobs'] = sorted(owned); atomic_json(state_path, state)
            report['owned_jobs'] = len(owned)
            report['active_node_indices'] = sorted(active)
            for path, failed in failure_records(args.root, accounting):
                job = failed['job']; index = failed['node_index']
                if job not in accounting or accounting[job]['state'] != 'FAILED' or accounting[job]['exit_code'] != '75:0':
                    continue
                records = [row for row in accounting.values() if row['index'] == index]
                latest = max(records, key=lambda row: (row['submitted'], int(row['job'].split('_')[0])))
                if latest['job'] != job or index in active:
                    continue
                attempts = [a for a in state['attempts'] if a['index'] == index]
                if any(a['failed_job'] == job for a in attempts):
                    continue
                action = {'index': index, 'failed_job': job, 'failure_receipt': str(path)}
                report['actions'].append(action)
                if job in state['manual_holds']:
                    action['status'] = 'held_database_requires_inspection'; continue
                if any(exact_index(owned_job) == index and owned_job not in accounting for owned_job in owned):
                    action['status'] = 'waiting_for_known_job_accounting'; continue
                if len(attempts) >= args.max_outage_retries or len(records) + 1 >= args.max_allocation_cycles:
                    action['status'] = 'hold_retry_limit'; continue
                if healthy_samples < 2:
                    action['status'] = 'waiting_for_two_healthy_quota_samples'; continue
                if not args.execute:
                    action['status'] = 'eligible_dry_run_only'; continue
                verify_runtime_pins(args.environment, args.runtime_pin_manifest, binding)
                outputs = [args.root / f'replica-{index * 4 + slot:03d}' for slot in range(4)]
                handles = []
                try:
                    for output in outputs:
                        handle = (output / 'writer.lock').open('r'); handles.append(handle)
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    verdict = stopped_database_verdict(outputs)
                    action['database_verdict'] = verdict
                    if not verdict['passed']:
                        action['status'] = 'held_database_requires_inspection'
                        state['manual_holds'][job] = {**action, 'created_unix': time.time()}
                        atomic_json(state_path, state)
                        continue
                    with tempfile.NamedTemporaryFile(prefix='.recovery-write-probe-', dir=args.root) as probe:
                        probe.write(b'0' * 4096); probe.flush(); os.fsync(probe.fileno())
                    cycle = len(records) + 1
                    dry_run = args.state_dir / f'dry-run-{job}.txt'
                    # Pass every path and integer as a separate positional argument.
                    shell = '''set -euo pipefail
source "$1"
[[ "$REVIEW_OUTPUT_ROOT" -ef "$5" && "$REVIEW_SHARDS" == 128 && "$REPLICAS" == 4 && "$REVIEW_CAMPAIGN_TAG" == "$6" && "$CAMPAIGN_PIN_MANIFEST" -ef "$7" ]]
export REVIEW_CYCLE="$2"
SLURM_ARRAY_TASK_ID="$3" bash "$CAMPAIGN_LAUNCHER" --dry-run >"$4"
sbatch --parsable --array="$3" --comment="$REVIEW_CAMPAIGN_TAG" --export=ALL --output="$REVIEW_OUTPUT_ROOT/slurm-%A_%a.out" --error="$REVIEW_OUTPUT_ROOT/slurm-%A_%a.err" "$CAMPAIGN_LAUNCHER"
'''
                    attempt = {**action, 'state': 'submitting', 'cycle': cycle, 'created_unix': time.time()}
                    state['attempts'].append(attempt); atomic_json(state_path, state)
                    result = subprocess.run(['bash', '-c', shell, 'recovery', str(args.environment), str(cycle), str(index), str(dry_run), str(args.root), args.tag, str(args.runtime_pin_manifest)], text=True, capture_output=True, timeout=120)
                    if result.returncode or not re.fullmatch(r'\d+(;\w+)?\s*', result.stdout):
                        attempt.update(state='submission_failed_or_ambiguous', stdout=result.stdout, stderr=result.stderr)
                        atomic_json(state_path, state)
                        raise RuntimeError(f'Submission requires inspection for {job}')
                    new_job = result.stdout.strip().split(';')[0]
                    attempt.update(state='submitted', new_job=new_job, submitted_unix=time.time())
                    owned.add(f'{new_job}_{index}'); state['owned_jobs'] = sorted(owned)
                    atomic_json(state_path, state)
                    action.update(status='submitted', new_job=new_job)
                except BlockingIOError:
                    action['status'] = 'waiting_for_writer_lock_release'
                finally:
                    for handle in handles:
                        handle.close()
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            healthy_samples = 0
            report['held_error'] = f'{type(exc).__name__}: {exc}'
        try:
            atomic_json(args.state_dir / 'progress.json', report)
        except OSError as exc:
            # Keep watching when the incident itself prevents new inode allocation.
            report['progress_write_error'] = f'{type(exc).__name__}: {exc}'
        print(json.dumps(report), flush=True)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
