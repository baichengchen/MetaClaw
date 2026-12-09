"""Score retained WEB-076 layout, parasitic coupling and desktop walkthrough evidence."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from metaclaw_solvers.rfic_amplifier.g4_network import network_facts
from metaclaw_solvers.rfic_amplifier.ports import complex_array

from .gate_artifacts import check

# Each observation requires an artifact reference and binds to its observed object.
BASELINE_OBSERVATIONS = (
    'amp1_internals', 'active_device_bidirectional_link', 'passive_object_bidirectional_link',
    'fresh_native_circuit', 'bias_edit_staleness_and_native_causality',
)
CHANGED_OBSERVATIONS = (
    'geometry_edit_invalidation', 'import_reload_associations', 'native_browser_download',
    'runtime_reconnect', 'legacy_and_sibling_regression', 'focused_tests_typecheck_lint_build',
)
FIELD_OBSERVATIONS = ('field_alignment_fixed_scale_phase_and_exploded_view', 'nonlinear_harmonic_scope')
SAMPLED_PASSIVITY_LIMIT = 1 + 1e-9


@dataclass(frozen=True)
class PortBinding:
    port_id: str
    positive_terminal: str
    return_terminal: str
    reference_plane: str
    reference_ohms: float


@dataclass(frozen=True)
class WalkthroughSetup:
    project_id: str
    baseline_geometry_revision: str
    changed_geometry_revision: str
    parameter_name: str
    baseline_parameter_value: float
    changed_parameter_value: float
    frequency_hz: float
    ports: tuple[PortBinding, ...]
    extraction_setup_id: str


@dataclass(frozen=True)
class LayoutRun:
    geometry_revision: str
    parameter_value: float
    artifact_id: str
    drc_run_id: str
    lvs_run_id: str
    native_complete: bool
    drc_violation_count: int
    strict_lvs_match: bool


@dataclass(frozen=True)
class ExtractionRun:
    run_id: str
    geometry_revision: str
    layout_artifact_id: str
    ports: tuple[PortBinding, ...]
    native_complete: bool
    frequencies_hz: np.ndarray
    scattering: np.ndarray
    extraction_setup_id: str


@dataclass(frozen=True)
class Qualification:
    """Reviewed G5/G6 gate result bound to the actual extraction used."""

    receipt_id: str
    extraction_run_id: str
    geometry_revision: str
    frequency_hz: float
    status: str


@dataclass(frozen=True)
class Observation:
    project_id: str
    subject_id: str
    artifact_id: str
    passed: bool


def _identity(value):
    return isinstance(value, str) and bool(value.strip())


def _finite(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_setup(setup):
    if (not all(map(_identity, (setup.project_id, setup.baseline_geometry_revision,
                                setup.changed_geometry_revision, setup.parameter_name, setup.extraction_setup_id)))
            or setup.baseline_geometry_revision == setup.changed_geometry_revision
            or not all(map(_finite, (setup.baseline_parameter_value, setup.changed_parameter_value, setup.frequency_hz)))
            or setup.baseline_parameter_value == setup.changed_parameter_value or setup.frequency_hz <= 0):
        raise ValueError('Expected a declared physical parameter edit and two distinct geometry revisions')
    ports = setup.ports
    if (len(ports) != 4 or any(
            not all(map(_identity, (port.port_id, port.positive_terminal, port.return_terminal, port.reference_plane)))
            or port.positive_terminal == port.return_terminal
            or not _finite(port.reference_ohms) or port.reference_ohms <= 0 for port in ports)
            or len({port.port_id for port in ports}) != 4
            or len({(port.positive_terminal, port.return_terminal) for port in ports}) != 4):
        raise ValueError('Expected four ordered ports with distinct circuit terminal pairs and explicit reference planes')


def _layout_checks(name, layout, revision, value):
    if (layout.geometry_revision != revision or not _finite(layout.parameter_value)
            or layout.parameter_value != value):
        raise ValueError(f'{name} layout differs from the declared geometry edit')
    if (not all(map(_identity, (layout.artifact_id, layout.drc_run_id, layout.lvs_run_id)))
            or type(layout.drc_violation_count) is not int or layout.drc_violation_count < 0):
        raise ValueError(f'{name} layout requires native DRC/LVS receipts and a nonnegative violation count')
    complete = layout.native_complete is True
    return [
        check(f'g8.{name}_drc', layout.drc_violation_count, '==', 0, 'Official native DRC violations', units='count',
              extra_conditions=(('native checks completed', complete),)),
        check(f'g8.{name}_lvs', layout.strict_lvs_match is True, 'bool', True, 'Strict native LVS match',
              extra_conditions=(('native checks completed', complete),)),
    ]


def _network_check(name, setup, layout, extraction):
    if (not _identity(extraction.run_id) or extraction.geometry_revision != layout.geometry_revision
            or extraction.layout_artifact_id != layout.artifact_id or extraction.ports != setup.ports):
        raise ValueError(f'{name} extraction must bind to its layout and the declared ordered port correspondence')
    if extraction.extraction_setup_id != setup.extraction_setup_id:
        raise ValueError(f'{name} extraction differs from the frozen solver and extraction settings')
    if extraction.native_complete is not True:
        return check(f'g8.{name}_extraction', False, 'bool', True, 'Native four-port extraction completed'), None
    frequencies = np.asarray(extraction.frequencies_hz)
    matrix = complex_array(extraction.scattering, 'scattering')
    if (frequencies.ndim != 1 or frequencies.size < 2 or frequencies.dtype.kind not in 'fiu'
            or not np.isfinite(frequencies).all() or frequencies[0] <= 0
            or np.any(frequencies[1:] <= frequencies[:-1]) or matrix.shape != (frequencies.size, 4, 4)):
        raise ValueError(f'{name} extraction needs an ascending frequency grid and a full complex four-port matrix')
    facts = network_facts(frequencies, matrix)
    return check(f'g8.{name}_sampled_passivity', facts['max_singular_value']['value'], '<=',
                 SAMPLED_PASSIVITY_LIMIT, 'Whole-matrix sampled passivity',
                 extra_conditions=(('exact walkthrough frequency sampled', setup.frequency_hz in frequencies),)), matrix


def evaluate(setup: WalkthroughSetup, baseline_layout: LayoutRun | None, changed_layout: LayoutRun | None,
             baseline_extraction: ExtractionRun | None, changed_extraction: ExtractionRun | None,
             coupling: Qualification | None, fields: Qualification | None,
             observations: Mapping[str, Observation]) -> dict:
    """Score a physical edit and the corresponding desktop walkthrough.

    Upstream G5/G6 receipts must qualify the changed extraction and geometry.
    Observation references come from the completed desktop walkthrough. This
    scorer neither executes those actions nor authenticates their provenance.
    """
    _validate_setup(setup)
    inputs = dict(baseline_layout=baseline_layout, changed_layout=changed_layout,
                  baseline_extraction=baseline_extraction, changed_extraction=changed_extraction,
                  g5_coupling=coupling, g6_fields=fields)
    missing = [name for name, receipt in inputs.items() if receipt is None]
    expected_names = (*BASELINE_OBSERVATIONS, *CHANGED_OBSERVATIONS, *FIELD_OBSERVATIONS)
    if set(observations).difference(expected_names):
        raise ValueError('Unexpected G8 walkthrough observation')
    missing.extend(name for name in expected_names if name not in observations)
    if missing:
        return {'status': 'blocked', 'missing_evidence': tuple(missing)}

    layout_ids = (baseline_layout.artifact_id, changed_layout.artifact_id)
    run_ids = (baseline_layout.drc_run_id, baseline_layout.lvs_run_id, changed_layout.drc_run_id,
               changed_layout.lvs_run_id, baseline_extraction.run_id, changed_extraction.run_id,
               coupling.receipt_id, fields.receipt_id)
    if not all(map(_identity, (*layout_ids, *run_ids))) or len(set(layout_ids)) != 2 or len(set(run_ids)) != len(run_ids):
        raise ValueError('Expected distinct layout artifacts and native run or qualification identities')

    checks = _layout_checks('baseline', baseline_layout, setup.baseline_geometry_revision, setup.baseline_parameter_value)
    checks.extend(_layout_checks('changed', changed_layout, setup.changed_geometry_revision, setup.changed_parameter_value))
    base_row, base_s = _network_check('baseline', setup, baseline_layout, baseline_extraction)
    changed_row, changed_s = _network_check('changed', setup, changed_layout, changed_extraction)
    checks.extend((base_row, changed_row))
    if base_s is not None and changed_s is not None:
        if not np.array_equal(baseline_extraction.frequencies_hz, changed_extraction.frequencies_hz):
            raise ValueError('Geometry comparison requires the same extracted frequency grid')
        checks.append(check('g8.changed_parasitics', not np.array_equal(base_s, changed_s), 'bool', True,
                            'Native parasitic matrix changed after the physical edit'))

    for name, receipt in (('g5_coupling', coupling), ('g6_fields', fields)):
        if (receipt.extraction_run_id != changed_extraction.run_id
                or receipt.geometry_revision != setup.changed_geometry_revision
                or receipt.frequency_hz != setup.frequency_hz):
            raise ValueError(f'{name} receipt differs from the changed extraction or geometry or walkthrough frequency')
        if receipt.status not in ('pass', 'fail', 'blocked'):
            raise ValueError(f'Unknown {name} qualification status')
        checks.append(check(f'g8.{name}', receipt.status == 'pass', 'bool', True,
                            f'{name} qualified on the changed geometry',
                            blocked='upstream gate blocked' if receipt.status == 'blocked' else None))

    subjects = {name: setup.baseline_geometry_revision for name in BASELINE_OBSERVATIONS}
    subjects.update(dict.fromkeys(CHANGED_OBSERVATIONS, setup.changed_geometry_revision))
    subjects['geometry_edit_invalidation'] = changed_extraction.run_id
    subjects.update(dict.fromkeys(FIELD_OBSERVATIONS, fields.receipt_id))
    for name, subject in subjects.items():
        observation = observations[name]
        if (observation.project_id != setup.project_id or observation.subject_id != subject
                or not _identity(observation.artifact_id)):
            raise ValueError(f'{name} observation has a mismatched subject or missing artifact identity')
        checks.append(check(f'g8.{name}', observation.passed is True, 'bool', True, 'Observed in desktop walkthrough'))

    statuses = {row['status'] for row in checks}
    status = 'fail' if 'fail' in statuses else 'blocked' if 'blocked' in statuses else 'pass'
    return dict(status=status, checks=checks, project_id=setup.project_id, layout_ids=layout_ids, run_ids=run_ids,
                observation_artifacts={name: observations[name].artifact_id for name in expected_names})
