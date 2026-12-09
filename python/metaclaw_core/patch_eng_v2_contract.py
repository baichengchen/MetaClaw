"""Prospective finite-copper patch family for HARP-PATCH-ENG-v2.

Solver-neutral home of the contract formerly at
``metaclaw_solvers/harp/benchmarks/patch_eng_v2_contract.py`` (HARP-033).

This is the handover's explicitly synthetic application, not the retained
two-arm coupon. Geometry, physical sample points and edits are independent of
the numerical mesh. Producing a manifest establishes no native qualification.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

PROFILE = 'HARP-PATCH-ENG-v2'
PHYSICS_ID = 'patch60_pla_copper_synthetic_v2'
SOURCE_ID = PHYSICS_ID + ':P1-signal-to-ground-50ohm-v1'
NORMALIZATION_ID = 'one_watt_incident_phase_zero'
PLA_ID = 'PLA_custom_2p57_tand0p015'
CU_ID = 'Cu_nominal_smooth_58MSm'
PHASOR = 'exp(+jwt)'
DEVELOPMENT_IDS = ('D0', 'C01', 'C07')
HOLDOUT_IDS = ('C05', 'C12', 'C17', 'C20')


def design_manifest():
    """Return all 20 absolute changes, never an incremental-from-last mask."""
    specs = [([(x, 28)], []) for x in (2, 7, 12, 18, 24, 34)]
    specs += [([], [(x, 29)]) for x in (2, 7, 12, 18, 24, 34)]
    specs += [([(7, 28), (8, 28)], []), ([(18, 28), (19, 28)], []),
              ([], [(7, 29), (8, 29)]), ([], [(18, 29), (19, 29)]),
              ([(12, 28), (13, 28), (24, 28), (25, 28)], []),
              ([], [(12, 29), (13, 29), (24, 29), (25, 29)]),
              ([(7, 28), (18, 28)], [(12, 29), (24, 29)]),
              ([(2, 28), (3, 28), (33, 28), (34, 28)], [(17, 29), (18, 29), (19, 29), (20, 29)])]
    return [dict(id=f'C{i:02d}', remove=[list(t) for t in remove], add=[list(t) for t in add],
                 absolute_changed_area_mm2=.0025 * (len(remove) + len(add)),
                 absolute_changed_area_m2=2.5e-9 * (len(remove) + len(add)),
                 holdout=f'C{i:02d}' in HOLDOUT_IDS)
            for i, (remove, add) in enumerate(specs, 1)]


def tile_bounds_m(column, row):
    if type(column) is not int or not 0 <= column < 37 or row not in (28, 29):
        raise ValueError('Tile must be a declared column 0..36, row 28 or 29')
    # Integer micrometers keep shared boundaries bit-identical.
    return [( -925 + 50 * column) * 1e-6, (-925 + 50 * (column + 1)) * 1e-6,
            (-725 + 50 * row) * 1e-6, (-725 + 50 * (row + 1)) * 1e-6,
            200e-6, 218e-6]


def candidate_tiles(design_id='D0'):
    active = {(x, 28) for x in range(37)}
    if design_id != 'D0':
        row = next((r for r in design_manifest() if r['id'] == design_id), None)
        if row is None:
            raise ValueError('Unknown declared design: ' + str(design_id))
        active.difference_update(map(tuple, row['remove']))
        active.update(map(tuple, row['add']))
    return sorted(active, key=lambda t: (t[1], t[0]))


def transition_manifest(previous_id, design_id):
    previous, current = set(candidate_tiles(previous_id)), set(candidate_tiles(design_id))
    removed, added = sorted(previous-current), sorted(current-previous)
    return dict(previous_design_id=previous_id, design_id=design_id,
                remove=[list(x) for x in removed], add=[list(x) for x in added],
                changed_area_m2=(len(removed)+len(added))*2.5e-9,
                result_kind='identical_design_control' if previous == current else 'changed_design',
                numerical_update_rank=None,
                rank_note='Must come from the actual compiled operator delta, not tile count')


def frequencies(workload='T1'):
    if workload == 'T1':
        return [60e9], [60e9]
    if workload == 'T21':
        return [57e9 + i*300e6 for i in range(21)], [57e9, 60e9, 63e9]
    raise ValueError('Workload must be T1 or T21')


def field_contract(workload='T1'):
    """Full plotting grid plus the common unmasked native sampling roster.

    Grid order: region, y, x; 2D tensor trapezoid weights are square meters.
    The five substrate points on the port aperture are prospectively masked.
    Every other sample is at least 100um from a material interface. Backend
    interpolation stencils still require separate homogeneous-region checks.
    """
    rf, anchors = frequencies(workload)
    points, weights, ids, regions, valid, reasons = [], [], [], [], [], []
    planes = [('air_near', 318e-6), ('air_far', 718e-6), ('substrate_mid', 100e-6)]
    for region, z in planes:
        for iy in range(41):
            y = (-2500 + 125*iy)*1e-6
            for ix in range(41):
                x = (-2500 + 125*ix)*1e-6
                masked = region == 'substrate_mid' and iy == 0 and abs(x) <= 280e-6 + 50e-6
                points.append([x, y, z])
                weights.append((125e-6)**2 * (.5 if ix in (0, 40) else 1.) * (.5 if iy in (0, 40) else 1.))
                ids.append(f'{region}:y{iy:02d}:x{ix:02d}')
                regions.append(region)
                valid.append(not masked)
                reasons.append('within_50um_of_fixed_port_aperture' if masked else '')
    full = dict(points_m=points, weights_m2=weights, point_ids=ids, region_ids=regions,
                valid_mask=valid, mask_reasons=reasons)
    sampled = {k: [v for v, keep in zip(full[k], valid) if keep]
               for k in ('points_m', 'weights_m2', 'point_ids', 'region_ids')}
    output_id = PHYSICS_ID + ':' + workload + ':three-planes-v1'
    hfss = dict(schema='metaclaw.hfss-antenna-field-samples-request/1',
                output_contract_id=output_id, **deepcopy(sampled), frequencies_hz=anchors,
                normalization=NORMALIZATION_ID, phasor=PHASOR)
    observer = dict(schema='metaclaw.harp-field-observer/1',
                    points=[dict(id=i, position_m=p) for i, p in zip(sampled['point_ids'], sampled['points_m'])],
                    components=['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'], frequencies_hz=anchors,
                    source_floor_abs_v_s=1e-30, source_floor_relative=1e-12,
                    available_power_w=1., max_accumulator_bytes=64*2**20)
    return dict(schema='metaclaw.patch-eng-v2-field-contract/1', profile=PROFILE,
                output_contract_id=output_id, physics_id=PHYSICS_ID, source_id=SOURCE_ID,
                normalization_id=NORMALIZATION_ID, phasor=PHASOR, field_amplitude='peak', component_order='xyz',
                frequencies_hz=rf, field_frequencies_hz=anchors, power_frequencies_hz=anchors,
                full_grid=full, sampled=sampled, hfss_request=hfss, harp_observer_request=observer,
                mask_policy='Frozen geometry only; minimum clearance50um from fixed port/material interfaces; no error-based masking',
                interpolation_policy='Each backend must verify stencil support stays in the declared homogeneous air/PLA region; no cross-interface fit',
                normalization_equation='E/H divided by complex incident-wave spectrum a=(V+50I)/sqrt(8*50), scaled to a=1sqrt(W)+0j',
                reference_stability=dict(s11_mae_db=.2, field_nrmse=.03, successive_spatial_changes_required=2),
                acceptance=dict(s11_mae_db=1., field_nrmse=.10, power_closure_fraction=.005,
                                negative_power_roundoff_w=1e-12, passive_s11_roundoff=1e-8),
                strict_60_v1_status='UNCHANGED: separate historical profile')


# Copied unchanged from metaclaw_solvers/harp/benchmarks/equal_accuracy_contract.py
# (the solver-tree import this module used to make), so this contract needs no solver package.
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

def build_scene(design_id='D0', mesh_level=0, *, workload='T1', mesh_refinement_factor=None,
                boundary_padding_m=.0025, pml_cells=8):
    """Compile exact physical union into disjoint boxes on an initial grid.

    The grid is a prospective diagnostic choice, not an accuracy claim. HFSS
    should unite touching feed/patch boxes into one connected copper body;
    volume solvers integrate their disjoint interiors exactly once.
    """
    if type(mesh_level) is not int or not 0 <= mesh_level <= 6:
        raise ValueError('mesh_level must be an integer in0..6')
    factor = 2**mesh_level if mesh_refinement_factor is None else mesh_refinement_factor
    if type(factor) not in (int, float) or not math.isfinite(factor) or not 1 <= factor <= 64:
        raise ValueError('Effective mesh refinement factor must be finite in1..64')
    if mesh_refinement_factor is not None and factor > 8:
        raise ValueError('Explicit mesh_refinement_factor must be in1..8')
    if type(boundary_padding_m) not in (int,float) or not math.isfinite(boundary_padding_m) or boundary_padding_m <= 0:
        raise ValueError('boundary_padding_m must be positive and finite')
    if type(pml_cells) is not int or not 1 <= pml_cells <= 32:
        raise ValueError('pml_cells must be an integer in1..32')
    tiles = candidate_tiles(design_id)
    def copper(ident, bounds):
        return dict(id=ident, kind='solid', role='fixed', bounds_m=bounds,
                    material_id=CU_ID, constitutive_model='finite_conductivity')
    conductors = [copper('ground', [-.003, .003, -.003, .003, -18e-6, 0.]),
                  copper('feed', [-280e-6, 280e-6, -.0025, -725e-6, 200e-6, 218e-6]),
                  copper('patch_body', [-925e-6, 925e-6, -725e-6, 675e-6, 200e-6, 218e-6])]
    conductors.extend(copper(f'tile_{x:02d}_{y}', tile_bounds_m(x, y)) for x, y in tiles)
    near, far = 50e-6 / factor, 400e-6 / factor
    anchors = dict(x=[-.003, -.0025, *[(-925+50*i)*1e-6 for i in range(38)], -280e-6, 0., 280e-6, .0025, .003],
                   y=[-.003, -.0025, -725e-6, 0., 675e-6, 725e-6, 775e-6, .0025, .003],
                   z=[-18e-6, 0., 100e-6, 200e-6, 218e-6, 318e-6, 718e-6])
    axes = {a: _axis(v, near, far, boundary_padding_m, pml_cells) for a, v in anchors.items()}
    rf, _ = frequencies(workload)
    return dict(schema='metaclaw.antenna-scene/1', id=PHYSICS_ID+'-'+design_id, revision=1,
                name='Synthetic finite-copper60GHz PLA patch '+design_id, units='m',
                provenance=dict(source='HARP_FAST_SOLVE_AND_COPPER_EDIT_HANDOVER chapters03/04',
                    application_status='explicit_synthetic_patch_not_recovered_application',
                    geometry_union='Disjoint finite-volume partition of patch union feed; no coincident-volume overlap',
                    matching_status='No resonance or impedance tuning performed'),
                materials=[dict(id=PLA_ID, epsilon_r=2.57, mu_r=1., loss=dict(kind='loss_tangent', tan_delta=.015)),
                           dict(id=CU_ID, epsilon_r=1., mu_r=1., loss=dict(kind='conductivity', sigma_s_m=58e6))],
                dielectrics=[dict(id='pla_slab', material_id=PLA_ID, bounds_m=[-.003, .003, -.003, .003, 0., 200e-6])],
                conductors=conductors, initial_conductor_ids=[],
                ports=[dict(id='P1', type='lumped', reference_ohm=50., positive_conductor_ids=['feed'],
                            negative_conductor_ids=['ground'], sheet_bounds_m=[-280e-6, 280e-6, -.0025, -.0025, 0., 200e-6],
                            integration_line_m=[[0., -.0025, 200e-6], [0., -.0025, 0.]], deembed_m=0.,
                            representation='single_mode_tangential_trace_v1')],
                excitations=[dict(id='drive_P1', kind='lumped_voltage', port_id='P1', amplitude_v=1., phase_rad=0.)],
                frequencies_hz=rf,
                targets=[dict(id='response', start_hz=rf[0], stop_hz=rf[-1], max_s11_db=0., weight=1.)],
                mesh=dict(axes_m=axes, pml_cells=pml_cells), boundary=dict(type='open', padding_m=boundary_padding_m))


def campaign_manifest():
    return dict(schema='metaclaw.patch-eng-v2-campaign/1', profile=PROFILE, physics_id=PHYSICS_ID,
                source_id=SOURCE_ID, created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                application_selection='Historical patch fixture uses PEC/er2.56 lossless; retained Cu/PLA fixture is a two-arm coupon. Use declared synthetic patch.',
                development_designs=list(DEVELOPMENT_IDS), holdout_designs=list(HOLDOUT_IDS),
                sequence=['D0', *[r['id'] for r in design_manifest()]], designs=design_manifest(),
                transitions=[transition_manifest(a, b) for a, b in zip(['D0']+[f'C{i:02d}' for i in range(1, 20)], [f'C{i:02d}' for i in range(1, 21)])],
                roi_contract='field-contract-T1.json', T21_roi_contract='field-contract-T21.json',
                native_execution='NOT_RUN', engineering_qualification='NOT_ASSESSED',
                strict_60_v1_status='UNCHANGED: retained historical evidence',
                material_law=dict(PLA_er=2.57, PLA_tan_delta=.015, copper_sigma_s_m=58e6,
                                  copper_thickness_m=18e-6, roughness_m=0., permeability_relative=1.),
                solver_boundary=dict(open_exterior=True, air_padding_min_m=.0025,
                    pml_profile=dict(grading_order=3., kappa_max=1., alpha_max=0., reflection=1e-6), pml_cells=8),
                timing_scope='Coordinator accepts physical request/edit through received checked durable mandatory outputs; cleanup separate; no saved-answer solve count',
                copper_union_policy='HFSS explicit unite for patch/feed/touching tiles; HARP disjoint-volume boxes, every positive-volume intersection forbidden')


def write_campaign(output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    values = {'manifest.json': campaign_manifest(), 'field-contract-T1.json': field_contract('T1'),
              'field-contract-T21.json': field_contract('T21')}
    values.update({f'scene-{name}.json': build_scene(name) for name in ['D0'] + [r['id'] for r in design_manifest()]})
    for name, value in values.items():
        with (path / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return path / 'manifest.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(write_campaign(args.out))
