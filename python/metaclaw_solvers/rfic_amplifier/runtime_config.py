"""Operator-owned RFIC qualification and execution-allocation locations.

Only process configuration selects these paths. HTTP projects never select a
solver, qualification receipt, allocation or ledger. Unset configuration keeps
the original source-campaign locations; invalid explicit settings fail closed.
"""
from __future__ import annotations

from datetime import datetime
import math
import os
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfic_amplifier_contract import PROJECT_ID

QUALIFICATION_ENV = 'METACLAW_RFIC_QUALIFICATION_ROOT'
PLAN_ENV = 'METACLAW_RFIC_RUN_PLAN'
LEDGER_ENV = 'METACLAW_RFIC_RUN_LEDGER'
PLAN_SCHEMA = 'metahz.rfic-amplifier-run-plan/v1'
FAMILIES = ('circuit', 'nonlinear', 'em')


def _configured_path(name, *, directory):
    value = os.environ[name]
    if not value or not value.strip():
        raise ValueError(f'{name} must name an absolute existing path')
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f'{name} must be an absolute path')
    if not (path.is_dir() if directory else path.is_file()):
        kind = 'directory' if directory else 'file'
        raise FileNotFoundError(f'{name} does not name an existing {kind}: {path}')
    return path.resolve(strict=True)


def qualification_root(default_root):
    """Locate immutable evidence without creating it or substituting receipts."""
    if QUALIFICATION_ENV not in os.environ:
        return Path(default_root)
    root = _configured_path(QUALIFICATION_ENV, directory=True)
    for name in ('model-admission.yaml', 'numerical-qualification.yaml'):
        path = root / 'circuit' / name
        if not path.is_file():
            raise FileNotFoundError(f'{QUALIFICATION_ENV} is missing circuit/{name}')
    return root


def _integer(value, label, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'RFIC run plan {label} must be an integer >= {minimum}')


def validate_plan(plan):
    """Validate an explicit allocation; never invent an execution allowance."""
    if not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA:
        raise ValueError('Explicit RFIC run plan has an unsupported schema')
    if plan.get('project_id') != PROJECT_ID:
        raise ValueError('Explicit RFIC run plan belongs to a different project')
    if not isinstance(plan.get('ownership'), str) or not plan['ownership'].strip():
        raise ValueError('Explicit RFIC run plan must record its ownership')
    try:
        recorded = datetime.fromisoformat(plan['recorded_at'])
        if recorded.utcoffset() is None:
            raise ValueError('missing timezone')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Explicit RFIC run plan needs a timezone-aware recorded_at') from exc
    limits = plan.get('limits')
    if not isinstance(limits, dict):
        raise ValueError('Explicit RFIC run plan is missing limits')
    _integer(limits.get('aggregate_native_runs'), 'aggregate_native_runs')
    seconds = limits.get('aggregate_native_seconds')
    if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('RFIC run plan aggregate_native_seconds must be positive and finite')
    for family in FAMILIES:
        family_limits = limits.get(family)
        if not isinstance(family_limits, dict):
            raise ValueError(f'RFIC run plan is missing {family} limits')
        _integer(family_limits.get('maximum_runs'), family + '.maximum_runs', minimum=0)
        for field in ('timeout_seconds', 'memory_bytes', 'artifact_bytes', 'threads'):
            _integer(family_limits.get(field), family + '.' + field)
        if family in ('circuit', 'nonlinear') and family_limits['threads'] != 2:
            raise ValueError(f'RFIC run plan {family}.threads must equal the enforced native limit of 2')
    return plan


def load_allocation(default_plan, default_ledger):
    """Read the selected plan and ledger location without filesystem writes."""
    plan_set, ledger_set = PLAN_ENV in os.environ, LEDGER_ENV in os.environ
    if plan_set != ledger_set:
        raise ValueError(f'{PLAN_ENV} and {LEDGER_ENV} must be configured together')
    if not plan_set:
        # Preserve original campaign behavior and callers which replace its
        # EVIDENCE/PLAN constants for a bounded independent experiment.
        return yaml_io.read_yaml(default_plan), Path(default_ledger)
    plan_path = _configured_path(PLAN_ENV, directory=False)
    ledger = _configured_path(LEDGER_ENV, directory=True)
    plan = yaml_io.read_yaml(plan_path, max_bytes=128 * 1024)
    return validate_plan(plan), ledger
