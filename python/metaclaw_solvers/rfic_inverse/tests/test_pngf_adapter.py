from pathlib import Path
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse.geometry import resolve_seed
from metaclaw_solvers.rfic_inverse.constitutive import lower_geometry
from metaclaw_solvers.rfic_inverse.pngf_adapter import qualify_rfic,recover_candidate_fields,RFICEvaluator
from metaclaw_solvers.rfic_inverse.fields import coherent_fields,phase_snapshot


@pytest.fixture(scope='module')
def actual_lowered():return lower_geometry(resolve_seed())


def test_actual_constitutive_scene_has_all_vias_and_independent_power_conjugate_ports(actual_lowered):
    value=actual_lowered;scene=value['scene'];axes=[np.asarray(a) for a in scene['axes_m']]
    assert value['coverage']['retained_conductor_objects']==90
    assert value['coverage']['omitted_conductor_objects']==0
    assert np.linalg.matrix_rank(value['source_current_density_A_m2'])==15
    assert len(scene['fixed_material_edges'])==len({tuple(r[:4]) for r in scene['fixed_material_edges']})
    assert all(r[4]>=1 and r[5]>=0 for r in scene['fixed_material_edges'])
    for row,(c,i,j,k) in enumerate(scene['selected_edges']):
        index=[i,j,k]
        volume=np.prod([(axes[q][index[q]+1]-axes[q][index[q]]) if q==c else
                        (axes[q][index[q]+1]-axes[q][index[q]-1])/2 for q in range(3)])
        assert np.allclose(value['voltage_weights_m'][:,row],-value['source_current_density_A_m2'][row]*volume,rtol=1e-12,atol=1e-20)
    assert all(abs(sum(weight for _,weight in weights)-1)<1e-12 for weights in value['field_interpolation'])


def test_full_rfic_qualification_fails_at_actual_source_boundary_without_native_launch():
    class NoLaunch:
        def __getattr__(self,name):raise AssertionError('Unqualified geometry may not reserve a native run')
    result=qualify_rfic(resolve_seed(),{},Path('unused'),NoLaunch())
    assert result['passed'] is False
    assert result['blocking_gate']=='P2_source_defined_shared_substrate_boundary'
    assert 'BN' in result['reason']
    field=recover_candidate_fields(None,{'candidate_id':'actual-candidate'},None,NoLaunch())
    assert field['passed'] is False and field['candidate_id']=='actual-candidate'
    assert 'fresh same-child' in field['reason']


def test_cancel_marker_stops_before_lowering_or_native_reservation(tmp_path):
    class NoLaunch:
        def __getattr__(self,name):raise AssertionError('Cancellation must not reserve a native run')
    seed=resolve_seed();adapter=RFICEvaluator(seed,[50e9],tmp_path/'result',NoLaunch())
    adapter.cancel_path=tmp_path/'cancel.requested';adapter.cancel_path.write_text('cancel')
    with pytest.raises(InterruptedError):adapter.evaluate(seed)


def test_same_grid_cannot_be_relabelled_as_refined(tmp_path):
    class NoLaunch:
        def __getattr__(self,name):raise AssertionError('Unsupported refinement must not reserve a run')
    seed=resolve_seed();adapter=RFICEvaluator(seed,[50e9],tmp_path/'result',NoLaunch())
    with pytest.raises(NotImplementedError,match='same mesh is not refinement'):
        adapter.evaluate(seed,fresh=True,fidelity='refined')


def test_coherent_field_and_phase_identity_use_actual_native_calibration_basis():
    path=Path(__file__).resolve().parents[4]/'tmp/rfic-inverse/pngf/calibration-003/qualification-state.npz'
    if not path.is_file():pytest.skip('Retained actual native qualification fixture is not installed')
    with np.load(path) as data:basis=data['EH_observations']
    # A declared zero reflection wave reference isolates the linear basis helper;
    # the E/H values themselves come from the two actual native source columns.
    s=np.zeros((1,2,2),complex)
    a=np.array([[1+.2j,-.4+.8j]])
    interpolation=[[[i,1.]] for i in range(6)]
    result=coherent_fields(basis,s,a,interpolation)
    expected=np.einsum('fop,fp->fo',basis,a/np.sqrt(50))
    assert np.allclose(result['E_V_m'][0,0],expected[0,:3])
    assert np.allclose(result['H_A_m'][0,0],expected[0,3:])
    assert np.array_equal(phase_snapshot(result['E_V_m'],0),phase_snapshot(result['E_V_m'],2*np.pi))
    with pytest.raises(ValueError):coherent_fields(basis,s,a[:,:1],interpolation)
