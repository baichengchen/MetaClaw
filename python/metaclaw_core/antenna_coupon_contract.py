"""Declarative 60 GHz copper/PLA verification coupon, independent of a solver.

The exact constants and three functions are retained from the last archived
equal-accuracy contract. This module constructs geometry and diagnostic mesh
coordinates only. It launches no solver and establishes no physical accuracy.
The Rust HARP solver remains the sole numerical implementation.
"""
from __future__ import annotations
import math

FREQUENCY_HZ = 60_000_000_000.0

PLA_ID = 'PLA_custom_2p57_tand0p015'

CU_ID = 'Cu_nominal_smooth_58MSm'

ARM_LENGTHS_MM = (.95, 1.0, 1.05)

PORT_REPRESENTATIONS = ('uniform_current_profile_v1', 'uniform_tangential_electric_mode_v1',
                        'single_mode_tangential_trace_v1')

def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ': positive finite number required')
    return float(value)

def _axis(anchors, near_step, far_step, padding, pml):
    """Conforming nonuniform Yee nodes, with physical boundaries retained."""
    anchors = sorted(set(anchors))
    lo, hi = anchors[0] - padding, anchors[-1] + padding
    breaks = [lo, *anchors, hi]
    nodes = [lo]
    for index, (left, right) in enumerate(zip(breaks, breaks[1:])):
        step = far_step if index in (0, len(breaks)-2) else near_step
        count = max(1, math.ceil((right-left)/step - 1e-12))
        nodes.extend(left + (right-left)*i/count for i in range(1, count))
        nodes.append(right)
    dl, dh = nodes[1]-nodes[0], nodes[-1]-nodes[-2]
    return [lo - dl*i for i in range(pml, 0, -1)] + nodes + [hi + dh*i for i in range(1, pml+1)]

def coupon_scene(arm_length_mm=1.0, *, level=0, padding_m=299792458/FREQUENCY_HZ,
                 pml_cells=8, copper_thickness_cells=1, port_representation=None):
    """Construct the exact finite-volume coupon through the shared scene API.

    Grid values are initial diagnostic choices. Their presence is not evidence
    of skin-depth, port or continuum convergence. No PEC conductor is emitted.
    """
    if arm_length_mm not in ARM_LENGTHS_MM:
        raise ValueError('Only the three preregistered arm lengths are admitted')
    if port_representation is not None and port_representation not in PORT_REPRESENTATIONS:
        raise ValueError('Unknown explicit physical port representation')
    if type(level) is not int or not 0 <= level <= 8:
        raise ValueError('Explicit refinement level in 0..8 required')
    if type(pml_cells) is not int or not 1 <= pml_cells <= 32:
        raise ValueError('Explicit PML cells in 1..32 required')
    if type(copper_thickness_cells) is not int or not 1 <= copper_thickness_cells <= 512:
        raise ValueError('Explicit copper thickness sample count in 1..512 required')
    padding_m = _positive(padding_m, 'padding_m')
    outer = (arm_length_mm+.05)*1e-3
    conductor = lambda ident, bounds: dict(id=ident, kind='solid', role='fixed',
        bounds_m=bounds, material_id=CU_ID, constitutive_model='finite_conductivity')
    near, far = .1e-3/2**level, .4e-3/2**level
    # Union of fixed family endpoints gives transitions an explicit shared grid.
    x = [-.002, -.00110, -.00105, -.001, -.00005, 0., .00005, .001, .00105, .00110, .002]
    y = [-.002, -.00015, 0., .00015, .002]
    z = [0., *(.0002 + .000018*i/copper_thickness_cells for i in range(copper_thickness_cells+1))]
    axes = {name: _axis(points, near, far, padding_m, pml_cells)
            for name, points in zip('xyz', (x, y, z))}
    scene = dict(schema='metaclaw.antenna-scene/1',
        id=f'copper-pla-60ghz-L{arm_length_mm:.2f}'.replace('.', 'p'), revision=1,
        name=f'60 GHz copper/PLA verification coupon, arm {arm_length_mm:.2f} mm',
        units='m', provenance=dict(source='HARP_HFSS_60GHz_EQUAL_ACCURACY_HANDOVER chapter06',
            application_status='synthetic_verification_coupon_not_application_qualification',
            material_assumptions='nominal smooth copper and specified custom PLA; not measured samples'),
        materials=[dict(id=PLA_ID, epsilon_r=2.57, mu_r=1.,
                        loss=dict(kind='loss_tangent', tan_delta=.015)),
                   dict(id=CU_ID, epsilon_r=1., mu_r=1.,
                        loss=dict(kind='conductivity', sigma_s_m=58_000_000.))],
        dielectrics=[dict(id='pla_slab', material_id=PLA_ID,
                         bounds_m=[-.002, .002, -.002, .002, 0., .0002])],
        conductors=[conductor('left_arm', [-outer, -.00005, -.00015, .00015, .0002, .000218]),
                    conductor('right_arm', [.00005, outer, -.00015, .00015, .0002, .000218])],
        initial_conductor_ids=[],
        ports=[dict(id='P1', type='lumped', reference_ohm=50.,
                    positive_conductor_ids=['right_arm'], negative_conductor_ids=['left_arm'],
                    sheet_bounds_m=[-.00005, .00005, -.00015, .00015, .0002, .0002],
                    integration_line_m=[[.00005, 0., .0002], [-.00005, 0., .0002]], deembed_m=0.)],
        excitations=[dict(id='drive_P1', kind='lumped_voltage', port_id='P1', amplitude_v=1., phase_rad=0.)],
        frequencies_hz=[FREQUENCY_HZ],
        # Shared editor requires an objective; zero dB is only passive display,
        # never a matching target or equal-accuracy criterion.
        targets=[dict(id='response_60ghz', start_hz=FREQUENCY_HZ, stop_hz=FREQUENCY_HZ,
                      max_s11_db=0., weight=1.)],
        mesh=dict(axes_m=axes, pml_cells=pml_cells),
        boundary=dict(type='open', padding_m=padding_m))
    if port_representation is not None:
        scene['ports'][0]['representation'] = port_representation
        if port_representation == 'uniform_tangential_electric_mode_v1':
            scene['id'] += '-modal-e'
            scene['revision'] = 2
            scene['provenance']['port_revision'] = 'Explicit uniform driven tangential electric mode; inferred from independent native HFSS aperture readback, never from fitted S11'
        elif port_representation == 'single_mode_tangential_trace_v1':
            scene['id'] += '-single-mode-trace'
            scene['revision'] = 3
            scene['provenance']['port_revision'] = 'Candidate complete tangential single-mode trace: uniform driven field and zero orthogonal tangential field; HFSS total-trace equivalence requires an independent second-RHS test'
    return scene
