"""Exact flat printed-preset geometry for the existing native HARP evaluator.

This lowering preserves the physical fixed model. It does not rasterize a bent
laminate, thicken PEC sheets, replace a round wire, or reuse MoM qualification.
The caller supplies the numerical grid and exterior; those still need their
own temporal, spatial and PML checks before a physical result is qualified.
"""
from __future__ import annotations

from copy import deepcopy
import math

from metaclaw_core.antenna_scene import validate_scene
from metaclaw_core.flexible_antenna_contract import curvature, validate_project

IMPLEMENTATION = 'flexible-flat-printed-harp-scene/1'
BINDING_SCHEMA = 'metaclaw.flexible-harp-scene-binding/1'
DIAGNOSTIC_GRID = 'flexible-flat-printed-coarse-grid/1'


def diagnostic_mesh():
    """Explicit coarse execution grid, never a converged production preset.

    Cartesian base spacing is 2 mm. Exact slab interfaces, PEC endpoints,
    strip/source width and center plane are added, producing 64 x 32 x 32
    cells. The 0.25 mm slab has two z cells. PML is seven outer cells per face
    (HARP-027: 14 mm, admitted at 2.4 GHz; four cells were refused).
    This deterministic builder is also the frontend mirroring specification.
    """
    def axis(extent_mm, landmarks_mm):
        return sorted({round(i*.002, 12) for i in range(-extent_mm//2, extent_mm//2+1)}
                      | {coordinate*1e-3 for coordinate in landmarks_mm})
    return dict(axes_m=dict(x=axis(60, [-32, -29, -1, 1, 29, 32]),
                           y=axis(30, [-6, -1, 1, 6]), z=axis(30, [-.125, .125])), pml_cells=7)


class UnsupportedFlexibleHarpGeometry(ValueError):
    """A physical model cannot be lowered without a new discretization route."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def build_scene(project, state_index, *, mesh, boundary, frequencies_hz=None):
    """Return a canonical HARP scene for the exact flat printed model.

    ``mesh`` and ``boundary`` use the shared antenna-scene schema. No default
    grid is silently chosen. The scene contains fixed PEC arms and the finite
    source aperture on the laminate top surface, with no selectable geometry.
    An explicit source is the 50-ohm Thevenin drive equivalent to a nominal
    1 W incident monochromatic wave: V_source,peak = sqrt(8 R P). HARP drives
    a pulse for its spectral calculation; this input does not assert that the
    pulse or returned field phasors have already been normalized to 1 W.

    Returns inputs only. Native preparation, propagation, port/source
    equivalence, output extraction and physical qualification are separate.
    """
    physical = validate_project(project)
    q = curvature(state_index)
    if physical['model'] != 'printed':
        raise UnsupportedFlexibleHarpGeometry(
            'HARP_FLEXIBLE_ROUND_WIRE',
            'HARP Flexible lowering does not implement the 50 µm round-wire '
            'cross section and distributed axial source. A strip or square '
            'wire is not substituted.')
    if q != 0:
        raise UnsupportedFlexibleHarpGeometry(
            'HARP_FLEXIBLE_CURVED_LAMINATE',
            'HARP Flexible lowering currently preserves only the flat printed '
            'laminate. Curved PEC sheets and offset dielectric interfaces '
            'need an explicit geometry discretization and validation.')
    length, width, thickness = physical['substrate_m']
    half_tip = physical['tip_to_tip_m'] / 2
    half_gap = physical['gap_m'] / 2
    half_strip = physical['strip_width_m'] / 2
    top = thickness / 2
    frequencies = [physical['frequency_hz']] if frequencies_hz is None else deepcopy(frequencies_hz)
    # Validate the sample roster through the normal contract below. Avoid an
    # incidental IndexError before it can report malformed inputs clearly.
    if not isinstance(frequencies, list) or not frequencies:
        raise ValueError('frequencies_hz requires a nonempty explicit sample list')
    binding = dict(schema=BINDING_SCHEMA, implementation=IMPLEMENTATION,
        physical_project=deepcopy(physical), state_index=state_index,
        curvature_m_inv=q, geometry='exact flat physical dimensions; no PEC thickness',
        source_mapping='uniform finite aperture; positive-to-negative voltage line; power-conjugate HARP port',
        source_equivalence_qualified=False, convergence_qualified=False,
        qualified_mom_result_reused=False,
        supported_outputs=['complex S11', 'complex Zin'],
        field_scope='The existing 129 by 129 MoM field/current bundle is not emitted by this scene adapter.',
        target_scope='Zero-dB passivity ceiling for schema completeness; no matching or optimization target is claimed.')
    scene = dict(schema='metaclaw.antenna-scene/1', id=f'flexible-printed-flat-harp-{state_index}',
        revision=1, name='Flexible Antenna · flat printed laminate · HARP', units='m',
        provenance=dict(flexible_harp=binding),
        materials=[dict(id='laminate', epsilon_r=physical['epsilon_r'], mu_r=1,
                        loss=dict(kind='conductivity', sigma_s_m=0))],
        dielectrics=[dict(id='finite-laminate', material_id='laminate',
                         bounds_m=[-length/2, length/2, -width/2, width/2, -top, top])],
        conductors=[
            dict(id='left-pec-arm', kind='sheet', role='fixed',
                 bounds_m=[-half_tip, -half_gap, -half_strip, half_strip, top, top]),
            dict(id='right-pec-arm', kind='sheet', role='fixed',
                 bounds_m=[half_gap, half_tip, -half_strip, half_strip, top, top])],
        initial_conductor_ids=[],
        ports=[dict(id='distributed-feed', type='lumped',
                    reference_ohm=physical['reference_impedance_ohm'],
                    positive_conductor_ids=['left-pec-arm'], negative_conductor_ids=['right-pec-arm'],
                    sheet_bounds_m=[-half_gap, half_gap, -half_strip, half_strip, top, top],
                    integration_line_m=[[-half_gap, 0, top], [half_gap, 0, top]], deembed_m=0)],
        excitations=[dict(id='incident-drive', kind='lumped_voltage', port_id='distributed-feed',
                         amplitude_v=math.sqrt(8*physical['reference_impedance_ohm']*physical['incident_power_w']),
                         phase_rad=physical['incident_phase_rad'])],
        frequencies_hz=frequencies,
        targets=[dict(id='passivity-reference', start_hz=frequencies[0], stop_hz=frequencies[-1],
                      max_s11_db=0, weight=1)],
        mesh=deepcopy(mesh), boundary=deepcopy(boundary))
    return validate_scene(scene)
