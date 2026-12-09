"""One finite, cross-process native-run ledger for the amplifier qualification.

This records process execution, never scientific success. Callers must enforce
the returned per-run limits and independently admit their numerical outputs.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import uuid

from metaclaw_core import yaml_io
from .runtime_config import load_allocation

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / 'docs/rfic-studio/amplifier-evidence/2026-09-21'
PLAN = EVIDENCE / 'run-plan.yaml'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def remaining_allowance():
    """Report task execution allowance separately from scientific qualification."""
    plan, ledger = load_allocation(PLAN, EVIDENCE/'native-run-ledger')
    entries = [yaml_io.read_yaml(p) for p in ledger.glob('*.yaml')]
    seconds = max(0., plan['limits']['aggregate_native_seconds'] - sum(
        e.get('elapsed_seconds', e['timeout_seconds']) for e in entries))
    result = dict(aggregate_runs_remaining=max(0,plan['limits']['aggregate_native_runs']-len(entries)),
                  aggregate_seconds_remaining=seconds, families={})
    for family in ('circuit','nonlinear','em'):
        limits = plan['limits'][family]
        runs = max(0,limits['maximum_runs']-sum(e['family']==family for e in entries))
        result['families'][family] = dict(runs_remaining=runs, allowed=bool(runs and
            result['aggregate_runs_remaining'] and seconds >= limits['timeout_seconds']))
    return result


@contextmanager
def _lock(root):
    path = root / '.ledger.lock'
    deadline = time.monotonic() + 10
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise RuntimeError('Shared native-run ledger is busy; no run started.')
            time.sleep(.05)
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        yield
    finally:
        os.close(fd)
        path.unlink()


@contextmanager
def native_run(family: str, case: str, run_directory: Path, *, engine: str,
               timeout_seconds: int | None = None):
    """Reserve, then finalize one actual native launch; yield mutable receipt."""
    plan, ledger = load_allocation(PLAN, EVIDENCE/'native-run-ledger')
    if family not in ('circuit', 'em', 'nonlinear'):
        raise ValueError('Unknown native run family')
    limits = dict(plan['limits'][family])
    timeout = limits['timeout_seconds'] if timeout_seconds is None else timeout_seconds
    if type(timeout) is not int or not 0 < timeout <= limits['timeout_seconds']:
        raise ValueError('Native timeout exceeds the frozen policy')
    ledger.mkdir(parents=True, exist_ok=True)
    with _lock(ledger):
        entries = [yaml_io.read_yaml(p) for p in ledger.glob('*.yaml')]
        if len(entries) >= plan['limits']['aggregate_native_runs']:
            raise RuntimeError('Shared native run count exhausted')
        if sum(e['family'] == family for e in entries) >= limits['maximum_runs']:
            raise RuntimeError(f'Shared {family} run count exhausted')
        reserved = sum(e.get('elapsed_seconds', e['timeout_seconds']) for e in entries)
        if reserved + timeout > plan['limits']['aggregate_native_seconds']:
            raise RuntimeError('Shared aggregate native time allowance exhausted')
        if family == 'em' and any(e['family'] == 'em' and e['status'] == 'running' for e in entries):
            raise RuntimeError('Another native EM job owns the shared heavy slot')
        receipt = dict(schema='metahz.rfic-amplifier-native-ledger/v1',
                       ledger_id=uuid.uuid4().hex[:12], family=family, case=case,
                       engine=engine, run_directory=str(Path(run_directory).resolve()),
                       started_at=now(), timeout_seconds=timeout, limits=limits,
                       status='running', parent_pid=os.getpid())
        path = ledger / (receipt['ledger_id'] + '.yaml')
        yaml_io.write_yaml(path, receipt)
    start = time.monotonic()
    try:
        yield receipt
        receipt['status'] = 'process_completed'
    except BaseException as exc:
        receipt.update(status='failed_or_interrupted', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        receipt.update(finished_at=now(), elapsed_seconds=round(time.monotonic()-start, 3))
        yaml_io.write_yaml(path, receipt, overwrite=True)
