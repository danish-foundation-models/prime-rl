#!/usr/bin/env python3
"""Manifest operational SQLite settings while executing an immutable reviewer."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sqlite3
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reviewer', type=Path, required=True)
    parser.add_argument('--reviewer-sha256', required=True)
    parser.add_argument('--sqlite-timeout', type=float, default=120.0)
    parser.add_argument('reviewer_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sha(args.reviewer) != args.reviewer_sha256:
        parser.error('Frozen reviewer SHA256 mismatch')
    if args.sqlite_timeout < 1:
        parser.error('SQLite timeout must be at least one second')
    forwarded = args.reviewer_args
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    try:
        output = Path(forwarded[forwarded.index('--output') + 1])
    except (ValueError, IndexError):
        parser.error('Explicit reviewer --output is required')
    target = (output / 'reviews.sqlite').resolve()
    spec = {'scope': 'sqlite_operational_runtime_only',
            'bootstrap_path': str(Path(__file__).resolve()),
            'bootstrap_sha256': sha(__file__),
            'reviewer_path': str(args.reviewer),
            'reviewer_sha256': args.reviewer_sha256,
            'sqlite_timeout_seconds': args.sqlite_timeout,
            'journal_mode': 'PERSIST',
            'judge_code_and_generation_unchanged': True,
            'training_admitted': False}
    encoded = json.dumps(spec, sort_keys=True, indent=2) + '\n'
    receipt_name = 'sqlite-runtime-' + hashlib.sha256(encoded.encode()).hexdigest()[:16] + '.json'
    original_connect = sqlite3.connect

    def connect(database, *positional, **kwargs):
        # Configure only the authoritative writer DB, not dependencies' caches.
        try:
            is_target = Path(database).resolve() == target
        except (TypeError, ValueError):
            is_target = False
        if not is_target:
            return original_connect(database, *positional, **kwargs)
        positional = list(positional)
        if positional:
            positional[0] = max(float(positional[0]), args.sqlite_timeout)
        else:
            kwargs['timeout'] = max(float(kwargs.get('timeout', 5)), args.sqlite_timeout)
        connection = original_connect(database, *positional, **kwargs)
        try:
            mode = connection.execute('PRAGMA journal_mode=PERSIST').fetchone()[0]
            if mode.lower() != 'persist':
                raise RuntimeError('Could not enable persistent rollback journal')
            # Original Reviewer acquired its exclusive writer lock before connect.
            # Each operational receipt is content-addressed and immutable.
            receipt = output / receipt_name
            if receipt.exists():
                if receipt.read_text() != encoded:
                    raise RuntimeError('Operational SQLite receipt changed')
            else:
                receipt.write_text(encoded)
        except BaseException:
            connection.close()
            raise
        return connection

    sqlite3.connect = connect
    old_argv = sys.argv
    sys.argv = [str(args.reviewer), *forwarded]
    sys.path.insert(0, str(args.reviewer.parent))
    try:
        runpy.run_path(str(args.reviewer), run_name='__main__')
    finally:
        sqlite3.connect = original_connect
        sys.argv = old_argv
        sys.path.pop(0)


if __name__ == '__main__':
    main()
