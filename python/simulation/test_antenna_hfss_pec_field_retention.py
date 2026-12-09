"""PEC field-output request keeps fields at all discrete samples; no AEDT launch."""
from copy import deepcopy
from simulation.test_antenna_hfss import scene
from simulation.simir.antenna_scene import build_antenna_scene
from simulation.adapters.hfss_construction.antenna_field_samples import REQUEST_SCHEMA


def test_pec_requested_fields_are_retained_without_changing_geometry_or_frequency():
    value = scene()
    request = dict(scene=value, candidate=dict(id='one', conductor_ids=value['initial_conductor_ids']))
    before = build_antenna_scene(request, created_at='2026-10-21T00:00:00.000Z')
    samples = dict(schema=REQUEST_SCHEMA, output_contract_id='pec-qualification',
        point_ids=['bulk', 'near-feed'], points_m=[[0, 0, -.0005], [0, 0, .0005]],
        weights_m2=[1e-6, 1e-6], region_ids=['substrate', 'air'],
        frequencies_hz=value['frequencies_hz'], normalization='one_watt_incident_phase_zero', phasor='exp(+jwt)')
    requested = deepcopy(request)
    requested['hfss_numerics'] = {'field_samples': samples}
    after = build_antenna_scene(requested, created_at='2026-10-21T00:00:00.000Z')
    sweep = after['simir']['studies'][0]['sweeps'][0]
    assert sweep['save_fields'] and sweep['save_rad_fields']
    original = before['simir']['studies'][0]['sweeps'][0]
    assert not original['save_fields'] and not original['save_rad_fields']
    assert {k:v for k,v in sweep.items() if k not in ('save_fields','save_rad_fields')} == {k:v for k,v in original.items() if k not in ('save_fields','save_rad_fields')}
    assert after['request']['scene'] == before['request']['scene']
    assert after['object_mapping'] == before['object_mapping']
