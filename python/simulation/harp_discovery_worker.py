"""Campaign session child and static-preparation child for the HARP discovery route.

Two modes, both started only by the service from server-owned configuration:

``--root <run root> --spec <spec.yaml> --config <harp-discovery.yaml>``
    Run one ``metaclaw_core.ado.bounded_campaign.BoundedCampaign`` session over
    adapters built by the configured adapter factory (``module:callable``). The
    factory, not this module, imports the numerics and model runtimes. The session
    lock is taken first so a second session can never write the same journal.
    Exit codes: 0 completed; 3 paused at an explicit stop; 2 stopped in another
    non-terminal state (blocked, resumable); 1 an adapter raised after a charge was
    journaled or the campaign failed (the journal keeps the pending charge);
    4 another session holds the lock or the configuration/spec is unusable.

``--prepare-request <request.yaml> --prepare-out <fragment.yaml> --config <…>``
    Call the configured numerical STATIC preparation (``static_preparation``,
    ``module:callable``) for the exact submitted draft and write its answer: the
    canonical physical/numerical specification, legal-edit API version, field
    declaration, targets and the start candidate with its lowered-mask key. No
    native propagation, no model load, no journal. Exit 0 on success, 4 otherwise.

This module imports only ``metaclaw_core`` and the session lock; solver and model
modules are named by configuration, never by a request.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
import traceback

from metaclaw_core.ado.bounded_campaign.runner import BoundedCampaign, DispatchInterrupted
from metaclaw_core.yaml_io import read_yaml, write_yaml

from simulation.harp_discovery_session import SessionLock, refuse_retired_solver

MAX_CONFIG_BYTES = 256 * 1024
MAX_SPEC_BYTES = 4 * 1024 * 1024
MAX_FRAGMENT_BYTES = 1024 * 1024
EXIT_COMPLETED, EXIT_INTERRUPTED, EXIT_STOPPED, EXIT_PAUSED, EXIT_UNUSABLE = 0, 1, 2, 3, 4
PREPARATION_NUMERICS = ('mesh_level', 'exterior_extra_cells', 'duration_ns', 'dt_scale', 'precision')


def load_callable(reference, name: str):
    """Resolve ``module:callable`` from configuration; never from a request."""
    if not isinstance(reference, str):
        raise ValueError(f'{name} must be module:callable text')
    module_name, separator, attribute = reference.partition(':')
    if not separator or not module_name or not attribute.isidentifier() \
            or not all(part.isidentifier() for part in module_name.split('.')):
        raise ValueError(f'{name} must be module:callable text')
    refuse_retired_solver(module_name, name)
    target = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(target):
        raise ValueError(f'{name} {reference!r} is not callable')
    return target


def load_factory(reference):
    return load_callable(reference, 'adapter_factory')


def build_adapters(factory, spec: dict, root: Path, runtime: dict) -> dict:
    adapters = factory(spec, root, runtime=runtime)
    if not isinstance(adapters, dict) or {'catalogue', 'evaluator'} - set(adapters):
        raise ValueError('adapter factory must return a mapping with catalogue, evaluator and optional model')
    if spec.get('arm') == 'model' and adapters.get('model') is None:
        raise ValueError('the model arm requires the configured local model adapter; no substitute is used')
    return adapters


def _close(adapters: dict) -> None:
    closed = set()
    for key in ('model', 'runtime', 'evaluator', 'catalogue'):
        adapter = adapters.get(key)
        if adapter is None or id(adapter) in closed:
            continue
        closed.add(id(adapter))
        for name in ('stop', 'close'):
            method = getattr(adapter, name, None)
            if callable(method):
                try:
                    method()
                except Exception:  # noqa: BLE001 - shutdown must not mask the campaign outcome
                    traceback.print_exc(file=sys.stderr)
                break


def prepare(config: dict, request: dict) -> dict:
    """The configured static preparation for one draft.

    The request handed to the numerical entrypoint is the submitted loss law and design tiles
    (and the requested target frequencies, so unsupported targets are refused by the numerics
    itself) plus the server-owned numerical settings; a client value never overrides a setting.
    """
    if not isinstance(request, dict) or not {'loss_model', 'initial_tile_ids'} <= set(request)             or set(request) - {'loss_model', 'initial_tile_ids', 'target_frequencies_hz'}:
        raise ValueError('preparation request must contain loss_model, initial_tile_ids and optionally target_frequencies_hz')
    numerics = config.get('numerics') or {}
    composed = {key: numerics[key] for key in PREPARATION_NUMERICS if key in numerics}
    composed.update(request)
    function = load_callable(config.get('static_preparation'), 'static_preparation')
    fragment = function(composed)
    if not isinstance(fragment, dict):
        raise ValueError('static preparation must return a mapping')
    return fragment


def run_prepare(args) -> int:
    try:
        config = read_yaml(args.config, max_bytes=MAX_CONFIG_BYTES)
        request = read_yaml(args.prepare_request, max_bytes=MAX_CONFIG_BYTES)
        if not isinstance(config, dict):
            raise ValueError('configuration must be a mapping')
        write_yaml(args.prepare_out, prepare(config, request), max_bytes=MAX_FRAGMENT_BYTES)
    except Exception as exc:  # noqa: BLE001 - last stderr line is the exact reason shown to the user
        traceback.print_exc(file=sys.stderr)
        print(f'{type(exc).__name__}: {exc}'.replace('\n', ' ')[:400], file=sys.stderr)
        return EXIT_UNUSABLE
    return 0


def run_session(args) -> int:
    root = args.root.resolve()
    lock = SessionLock(root)
    if not lock.acquire():
        print(f'another campaign session holds {lock.path}; refusing to start a second writer', file=sys.stderr)
        return EXIT_UNUSABLE
    adapters: dict = {}
    try:
        try:
            config = read_yaml(args.config, max_bytes=MAX_CONFIG_BYTES)
            spec = read_yaml(args.spec, max_bytes=MAX_SPEC_BYTES)
            if not isinstance(config, dict) or not isinstance(spec, dict):
                raise ValueError('configuration and spec must be mappings')
            factory = load_factory(config.get('adapter_factory'))
            runtime = {'model': config.get('model'), 'numerics': config.get('numerics')}
            adapters = build_adapters(factory, spec, root, runtime)
            campaign = BoundedCampaign(root, spec, catalogue=adapters['catalogue'], evaluator=adapters['evaluator'],
                                       model=adapters.get('model'))
        except Exception:  # noqa: BLE001 - reported verbatim to the session log, then exit 4
            traceback.print_exc(file=sys.stderr)
            return EXIT_UNUSABLE
        try:
            state = campaign.run()
        except DispatchInterrupted as exc:
            print(f'interrupted: {exc}', file=sys.stderr)
            return EXIT_INTERRUPTED
        except Exception:  # noqa: BLE001 - run_failed was journaled by the core; the traceback goes to the log
            traceback.print_exc(file=sys.stderr)
            return EXIT_INTERRUPTED
        print(f"session finished with status {state['status']} (revision {state['revision']})")
        if state['status'] == 'completed':
            return EXIT_COMPLETED
        return EXIT_PAUSED if state['status'] == 'paused' else EXIT_STOPPED
    finally:
        _close(adapters)
        lock.release()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m simulation.harp_discovery_worker')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--prepare-request', type=Path)
    parser.add_argument('--prepare-out', type=Path)
    args = parser.parse_args(argv)
    preparing = args.prepare_request is not None or args.prepare_out is not None
    running = args.root is not None or args.spec is not None
    if preparing == running or (preparing and (args.prepare_request is None or args.prepare_out is None)) \
            or (running and (args.root is None or args.spec is None)):
        parser.error('use either --root with --spec, or --prepare-request with --prepare-out')
    return run_prepare(args) if preparing else run_session(args)


if __name__ == '__main__':
    sys.exit(main())
