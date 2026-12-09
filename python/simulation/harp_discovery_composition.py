"""Product adapter factory for HARP discovery campaign sessions (runs only in the worker child).

``product_adapters(spec, root, runtime=…)`` composes, for one frozen run spec:

* the numerical lane's catalogue and evaluator from the module named by the
  server configuration (``numerics.adapter_module``; loaded with ``importlib`` so
  this package has no static dependency on a solver package), after writing that
  lane's deployment file ``<root>/numerics-config.json`` once per run from
  server-owned values;
* the frozen local model provider (``metaclaw_core.ado.local_model``) with the
  configured checkpoint, interpreter and worker script. No other model is offered.

Native propagation stays refused by the numerical lane unless the server
configuration sets ``numerics.confirm_native: true`` (root's native admission);
this module never sets it on its own. Nothing here is reachable from a request.
"""
from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys

from metaclaw_core.ado.local_model import LocalModelProvider

from simulation.harp_discovery_session import refuse_retired_solver

NUMERICS_CONFIG = 'numerics-config.json'
WRITE_CONFIG_KEYS = ('cache_dir', 'native_cache_dir', 'use_graph', 'worker_startup_seconds', 'qualification_policy', 'catalogue_max_items')
PREFLIGHT_FIELDS = ('max_used_mib', 'max_util_pct')
RESOURCE_LIMIT_FIELDS = ('host_memory_limit_bytes', 'device_memory_limit_bytes')


def resource_ceilings(numerics: dict, write_config) -> dict:
    """The two canonical ceilings for the numerical workers: host memory and device memory, in bytes.

    Both are required and nothing else is admitted as a ceiling: an unrelated option under ``resource_limits`` would
    otherwise start a run without memory limits. Each must also be a parameter the numerical ``write_config`` actually
    accepts, because a ceiling that would be silently dropped is not a ceiling. Any failure refuses the session before an
    adapter is built. Whether a ceiling is enforced or only checked at admission is the numerical lane's statement.
    """
    ceilings = numerics.get('resource_limits')
    if not isinstance(ceilings, dict) or set(ceilings) != set(RESOURCE_LIMIT_FIELDS) or any(type(value) is not int or value < 1 for value in ceilings.values()):
        raise ValueError('numerics.resource_limits must hold exactly ' + ' and '.join(RESOURCE_LIMIT_FIELDS) + ' as positive integers; search admission is refused without both')
    parameters = inspect.signature(write_config).parameters
    if not any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        unknown = sorted(key for key in ceilings if key not in parameters)
        if unknown:
            raise ValueError('the numerical adapter does not accept the configured resource ceiling(s) ' + ', '.join(unknown)
                             + '; a ceiling that cannot be passed through is not enforced, so search admission is refused')
    return dict(ceilings)


def numerics_module(runtime: dict):
    numerics = (runtime or {}).get('numerics')
    name = numerics.get('adapter_module') if isinstance(numerics, dict) else None
    if not isinstance(name, str) or not name or not all(part.isidentifier() for part in name.split('.')):
        raise ValueError('numerics.adapter_module (the numerical campaign adapter module) is required in the runtime configuration')
    refuse_retired_solver(name, 'numerics.adapter_module')
    return importlib.import_module(name), numerics


def product_adapters(spec: dict, root, *, runtime: dict) -> dict:
    root = Path(root)
    module, numerics = numerics_module(runtime)
    ceilings = resource_ceilings(numerics, module.write_config)
    if spec['arm'] == 'model':
        preflight = ((runtime or {}).get('model') or {}).get('preflight')
        if not isinstance(preflight, dict) or set(preflight) != set(PREFLIGHT_FIELDS):
            raise ValueError('model.preflight (explicit GPU thresholds ' + ', '.join(PREFLIGHT_FIELDS) + ') is required for a product run; the model worker is not spawned without it')
    if not (root / NUMERICS_CONFIG).is_file():
        options = {key: numerics[key] for key in WRITE_CONFIG_KEYS if numerics.get(key) is not None}
        options.update(ceilings)
        module.write_config(root, device=numerics['device'], max_native_evaluations=spec['budget']['max_evaluations'],
                            confirm_native=numerics.get('confirm_native') is True,
                            python=numerics.get('worker_python') or sys.executable, **options)
    adapters = dict(module.adapters(spec, root))
    adapters.pop('model', None)
    if spec['arm'] == 'model':
        model = dict((runtime or {}).get('model') or {})
        if model.get('model_name') != spec['model']['name']:
            raise ValueError('the configured local model name differs from the frozen run spec; no substitute is used')
        model.setdefault('python_executable', sys.executable)
        model.setdefault('stderr_path', str(root / 'model-worker-stderr.txt'))
        adapters['model'] = LocalModelProvider(model)
    return adapters
