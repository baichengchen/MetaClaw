"""Shared HARP work item inside the retained RFIC campaign allocation.

Solver-neutral copy of ``metaclaw_solvers/harp/resources.py`` (HARP-033): the
campaign-ledger reservation and owned, deadline-bounded child process that the
source-runtime ``harp_passive`` route wraps around the Rust generic worker.
It imports only ``metaclaw_core``; no numerical solver code.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.ado.persistence import timestamp, decode
from metaclaw_core.owned_process import popen

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'tmp/rfic-inverse/campaign-20260921'
PLAN = ROOT / 'tmp/harp/resource-plan.yaml'
WORK_ITEM = 'harp_implementation_evaluation'
ENFORCEMENT_POLICY = 'harp-shared-resources-v2'
PLAN_FIELDS = {'schema', 'created_at', 'parent_ledger', 'work_item', 'work_item_seconds',
    'original_aggregate_seconds', 'historical_charged_seconds', 'aggregate_remaining_at_admission',
    'final_verification_reserve_seconds', 'per_job_seconds', 'per_job_step_ceiling',
    'host_memory_bytes', 'device_memory_bytes', 'storage_bytes', 'local_host',
    'max_heavy_workers', 'gpu_concurrent_workers', 'remote_workers_admitted',
    'protected_listener_ports', 'history_preserved', 'operation_token_limit'}


def validate_resource_plan(value, *, ledger=None):
    """Validate a live or frozen plan against its unchanged authoritative ledger.

    This does not rewrite earlier plans/receipts. Every new execution identifies
    the current enforcement policy and reserves time transactionally below.
    """
    if not isinstance(value, dict) or set(value) != PLAN_FIELDS or value.get('schema') != 'metahz.harp-resource-plan/1':
        raise ValueError('Closed HARP resource-plan schema required')
    if (not isinstance(value['parent_ledger'], str) or Path(value['parent_ledger']).resolve() != PARENT.resolve()
            or value['work_item'] != WORK_ITEM):
        raise ValueError('HARP resource plan does not bind the admitted parent ledger/work item')
    ledger = ledger or CampaignLedger(PARENT)
    if ledger.store.root.resolve() != PARENT.resolve():
        raise ValueError('Foreign resource ledger')
    with ledger.store.connection() as db:
        row = db.execute('SELECT document FROM campaign_work_items WHERE id=?', (WORK_ITEM,)).fetchone()
    if not row:
        raise ValueError('HARP work item has not been admitted')
    item = decode(row[0])
    if (item.get('campaign_id') != ledger.allocation['campaign_id'] or
            item.get('historical_allocation_unchanged') is not True or
            type(value['work_item_seconds']) is not int or value['work_item_seconds'] != item['seconds'] or
            not 0 < value['work_item_seconds'] <= 12000):
        raise ValueError('Resource work-item allocation differs from authoritative admission')
    if type(value['original_aggregate_seconds']) is not int or value['original_aggregate_seconds'] != ledger.allocation['total_seconds']:
        raise ValueError('Original aggregate ceiling cannot change')
    caps = {'per_job_seconds': min(300, ledger.allocation['per_job_seconds']),
            'per_job_step_ceiling': 200000,
            'host_memory_bytes': min(8*1024**3, ledger.allocation['ram_bytes']),
            'device_memory_bytes': min(8*1024**3, ledger.allocation['vram_bytes']),
            'storage_bytes': min(4*1024**3, ledger.allocation['bank_storage_bytes'])}
    for key, ceiling in caps.items():
        if type(value[key]) is not int or not 0 < value[key] <= ceiling:
            raise ValueError(f'Resource {key} exceeds the admitted finite ceiling')
    reserve = value['final_verification_reserve_seconds']
    if type(reserve) is not int or not 4000 <= reserve < ledger.allocation['total_seconds']:
        raise ValueError('The admitted verification reserve cannot be reduced')
    for key in ('max_heavy_workers', 'gpu_concurrent_workers'):
        if type(value[key]) is not int or value[key] != 1:
            raise ValueError('HARP execution must remain serialized')
    if (value['remote_workers_admitted'] is not False or value['history_preserved'] is not True
            or value['operation_token_limit'] is not None or value['protected_listener_ports'] != [8505, 8506]):
        raise ValueError('Resource ownership/history policy differs from admission')
    if not isinstance(value['local_host'], str) or not value['local_host'].strip():
        raise ValueError('Concrete local resource owner required')
    for key in ('historical_charged_seconds', 'aggregate_remaining_at_admission'):
        if type(value[key]) not in (int, float) or not math.isfinite(value[key]) or value[key] < 0:
            raise ValueError('Finite historical accounting observations required')
    if abs(value['historical_charged_seconds'] + value['aggregate_remaining_at_admission'] - value['original_aggregate_seconds']) > 1e-6:
        raise ValueError('Historical admission observations do not reconcile')
    try:
        created = datetime.fromisoformat(value['created_at'])
    except (TypeError, ValueError) as exc:
        raise ValueError('Resource admission timestamp required') from exc
    if created.tzinfo is None:
        raise ValueError('Resource admission timestamp requires timezone')
    return deepcopy(value)


def admit():
    ledger = CampaignLedger(PARENT)
    record = ledger.register_work_item(identity=WORK_ITEM, seconds=12000,
        reason='Implement and evaluate separately identified HARP within retained RFIC compute allocation',
        authority='User request 2026-09-21 MetaHz HARP implementation and execution',
        evidence='docs/harp/HARP_IMPLEMENTATION.md; HARP-001; WEB-011')
    if PLAN.exists():
        return validate_resource_plan(yaml_io.read_yaml(PLAN), ledger=ledger)
    usage = ledger.snapshot()
    value = dict(schema='metahz.harp-resource-plan/1', created_at=timestamp(),
        parent_ledger=str(PARENT), work_item=WORK_ITEM, work_item_seconds=record['seconds'],
        original_aggregate_seconds=ledger.allocation['total_seconds'],
        historical_charged_seconds=usage['charged_seconds'],
        aggregate_remaining_at_admission=usage['remaining_seconds'],
        final_verification_reserve_seconds=4000, per_job_seconds=300,
        per_job_step_ceiling=200000, host_memory_bytes=8*1024**3,
        device_memory_bytes=8*1024**3, storage_bytes=4*1024**3,
        local_host='Windows RTX 5090; configured CPython 3.11.7',
        max_heavy_workers=1, gpu_concurrent_workers=1,
        remote_workers_admitted=False,
        protected_listener_ports=[8505,8506],
        history_preserved=True, operation_token_limit=None)
    validate_resource_plan(value, ledger=ledger)
    yaml_io.write_yaml(PLAN,value)
    return value


def run_command(command, *, case, timeout=300, log_path=None, heavy=True):
    """Reserve and execute an owned, deadline-bounded process tree.

    Child native/library timings belong in the child result. This receipt counts
    the full process including startup, compilation, verification and export.
    """
    plan=validate_resource_plan(yaml_io.read_yaml(PLAN))
    if type(timeout) is not int or not 0 < timeout <= plan['per_job_seconds']:
        raise ValueError('Operation exceeds admitted HARP deadline')
    ledger=CampaignLedger(plan['parent_ledger'])
    explicit_log = Path(log_path) if log_path is not None else None
    if explicit_log is not None and explicit_log.exists():
        raise FileExistsError('Historical operation log already exists; use a new log path')
    with ledger.run(family=plan['work_item'],case=case,engine='harp_v1-comparison',
            timeout_seconds=timeout,heavy=True, serialize_family=True,
            minimum_remaining_seconds=plan['final_verification_reserve_seconds'],
            resources=dict(plan=str(PLAN),command=command, requested_light=not heavy,
                           enforced_serial_execution=True, enforcement_policy=ENFORCEMENT_POLICY)) as receipt:
        safe_case = re.sub(r'[^A-Za-z0-9_.-]+', '-', case)[:80].strip('.') or 'operation'
        target = explicit_log or ROOT/'tmp/harp/operations'/f'{safe_case}-{receipt["id"]}.log'
        target.parent.mkdir(parents=True,exist_ok=True)
        receipt['resources']['log'] = str(target)
        with target.open('xb') as log:
            child_environment = os.environ.copy()
            thread_policy = {key: '1' for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')}
            child_environment.update(thread_policy)
            receipt['resources']['worker_environment'] = thread_policy
            options=dict(cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT, env=child_environment)
            if os.name=='nt':options['max_memory_bytes']=plan['host_memory_bytes']
            with popen(command,**options) as process:
                receipt['resources']['pid']=process.pid
                try:
                    code=process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    receipt['resources']['completion']='timeout_not_completed_duration'
                    process.kill()
                    raise
                if hasattr(process,'resource_usage'):
                    receipt['resources']['memory']=process.resource_usage()
                receipt['resources']['exit_code']=code
                if code:
                    raise RuntimeError(f'Owned operation exited {code}; see {target}')
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit',action='store_true')
    parser.add_argument('--case',default='harp-operation')
    parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--log',type=Path)
    parser.add_argument('--light',action='store_true',help='Compatibility annotation; every HARP compute job remains serialized')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args(argv)
    if args.admit:
        p=admit()
        print(f"HARP work item admitted: {p['work_item_seconds']} s within original aggregate; plan {PLAN}")
        return 0
    command=args.command
    if command and command[0]=='--':command=command[1:]
    if not command:parser.error('A child command is required')
    if command[0]=='python':command[0]=sys.executable
    receipt=run_command(command,case=args.case,timeout=args.timeout,log_path=args.log,heavy=not args.light)
    print(f"{receipt['status']}: {receipt['elapsed_seconds']:.3f} seconds; {receipt['resources']['log']}")
    return 0


if __name__=='__main__':raise SystemExit(main())
