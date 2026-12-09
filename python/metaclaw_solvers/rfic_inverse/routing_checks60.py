"""Fresh strict PDK checks for the separate distributed-access candidate.

The native rule runner and independent GDS/receipt importer are shared with
physical60. The original matching-family validator remains unchanged. These
checks establish scoped fabrication/connectivity evidence, never RF accuracy.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from metaclaw_core import yaml_io
from . import family60, physical_checks60, routing60
from .design60 import export_gds60
from .pdk_checks import run


def connectivity_intent(scene, parent, protocol, *, pdk_root=routing60.PDK_ROOT):
    """Same six devices/nets, admitted by complete new-family reconstruction."""
    routing60.validate_routing_candidate(scene, parent, protocol, pdk_root=pdk_root)
    text = family60.connectivity_intent(parent)
    return text.replace('Fixed physical60 matching family',
                        'Distributed-access physical60 family', 1)


def load_routing_checks(scene, parent, protocol, root, *, pdk_root=routing60.PDK_ROOT):
    """Bind exact canonical geometry, intent, native inputs and strict reports."""
    expected = connectivity_intent(scene, parent, protocol, pdk_root=pdk_root)
    root = Path(root)
    retained = root / 'intended-lvs.cir'
    if (retained.is_symlink() or not retained.is_file()
            or retained.stat().st_size > 65536
            or retained.read_text(encoding='ascii') != expected):
        raise ValueError('Exact independently constructed routing LVS intent required')
    imported = physical_checks60.load_physical_checks(scene, root)
    return dict(imported, routing_family=scene['family_id'],
                routing_protocol=deepcopy(protocol),
                strict_parent_topology_preserved=True,
                source_caps_or_RF_calibration_qualified=False)


def execute_routing_checks(scene, parent, protocol, root, *, ledger,
                           pdk_root, executable, timeout_seconds):
    """Issue one fresh finite DRC/LVS pair under an external owned supervisor.

    The caller must contain this worker and descendants and enforce aggregate
    wall time, RAM, storage and cleanup. Importing this module never dispatches.
    Both reports are retained even when a scientific check fails.
    """
    schematic = connectivity_intent(scene, parent, protocol, pdk_root=Path(pdk_root).parent)
    if (type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300
            or timeout_seconds > ledger.allocation['per_job_seconds']
            or ledger.snapshot()['remaining_seconds'] < 2 * timeout_seconds):
        raise ValueError('Both strict native checks require a finite reserved interval')
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    yaml_io.write_yaml(root / 'candidate.yaml', scene, overwrite=False)
    export_gds60(scene, root / 'layout.gds')
    (root / 'intended-lvs.cir').write_text(schematic, encoding='ascii')
    intent = dict(schema='metahz.rfic60-execution-intent/1',
        created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        allocation=deepcopy(ledger.allocation), candidate_id=scene['candidate_id'],
        revision=scene['revision'], geometry='candidate.yaml', gds='layout.gds',
        intended_schematic='intended-lvs.cir', timeout_seconds_per_check=timeout_seconds,
        unchanged_compact_polygon_identity=True, parent_proof_inherited=False,
        native_RF_execution=False, new_model_requests=0,
        routing_protocol=deepcopy(protocol),
        scope='Official scoped FEOL/BEOL/grid/angle/main+extra DRC and strict six-device/net LVS; density finishing excluded')
    yaml_io.write_yaml(root / 'execution-intent.yaml', intent, overwrite=False)
    results = {}
    try:
        for mode in ('drc', 'lvs'):
            results[mode] = run(mode, root / 'layout.gds', 'rfic60', root / mode,
                ledger=ledger, pdk_root=pdk_root, executable=executable,
                schematic=root / 'intended-lvs.cir' if mode == 'lvs' else None,
                timeout=timeout_seconds)
    except BaseException as exc:
        yaml_io.write_yaml(root / 'native-failure.yaml',
            dict(type=type(exc).__name__, reason=str(exc)), overwrite=False)
        raise
    finally:
        yaml_io.write_yaml(root / 'ledger-snapshot.yaml', ledger.snapshot(), overwrite=False)
    if all(value.get('passed') is True for value in results.values()):
        proof = load_routing_checks(scene, parent, protocol, root, pdk_root=Path(pdk_root).parent)
    else:
        proof = dict(schema='metahz.rfic60-physical-check-import/1',
            candidate_id=scene['candidate_id'], status='scoped_drc_lvs_failed',
            checks={name: dict(passed=value['passed']) for name, value in results.items()},
            physical_rf_qualified=False, canonical_design_mutated=False)
    yaml_io.write_yaml(root / 'independent-readback.yaml', proof, overwrite=False)
    return proof
