from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse import candidate_stages60 as stages
from metaclaw_solvers.rfic_inverse import conditional_cad60 as cad
from metaclaw_solvers.rfic_inverse import conditional_mesh60 as mesh
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse import conditional_material_contacts60 as material
from metaclaw_solvers.rfic_inverse import routing60
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60
from metaclaw_solvers.rfic_inverse.routing_interface60 import compile_routing_interface


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    # Exact reviewed PDK-rule control without optional external PDK files.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(routing60,'_rules',lambda _:deepcopy(routing60._RULES))
        parent=compile_local_access_candidate60(routing60.PARAMETERS,candidate_id=routing60.PARENT_ID)
        protocol=routing60.frozen_protocol(created_at='2026-09-29T10:03:52.904+00:00')
        scene=routing60._compile(parent,protocol,'new_candidate_stage_control',deepcopy(routing60._RULES))
        descriptor=compile_routing_interface(scene)
        yield stages.prepare_cad(scene,parent,protocol,descriptor,pdk_root=tmp_path_factory.mktemp('pdk'),
            engine_identity=stages.gmsh_identity(tmp_path_factory.mktemp('engine')))


def test_fresh_constructor_and_complete_cad_census(packet):
    assert packet['prepared_only'] and not packet['native_execution']
    assert not packet['historical_evidence_inherited']
    counts=packet['census']
    assert counts['ordered_inputs']==938 and counts['volume_inputs']==896
    assert counts['finite_sheet_inputs']==42
    assert counts['unfragmented_entity_upper_bound']==24570
    assert counts['post_fragment_entity_count'] is None
    assert len(packet['contact_contract']['primitive_provenance'])==878
    assert packet['cad_inputs']['boundary']==packet['scene']['domain']
    assert packet['allocation']['native_dc_calls']==0
    assert packet['allocation']['native_ac_calls']==0


@pytest.mark.parametrize('defect',['allocation','native','scene','descriptor','count','old_member'])
def test_mutated_or_historical_packets_refused(packet,defect):
    bad=deepcopy(packet)
    if defect=='allocation':bad['allocation']['wall_seconds']+=1
    elif defect=='native':bad['native_execution']=True
    elif defect=='scene':bad['scene']['candidate_id']='another'
    elif defect=='descriptor':bad['descriptor']['ports'][-1]['aperture_um'][0][0]+=.01
    elif defect=='count':bad['census']['volume_inputs']=259
    else:bad['descriptor']['member']='s1-transparent-halo0p5-depth1-v1'
    with pytest.raises((ValueError,KeyError)):
        stages.validate_cad_packet(bad)


def test_unknown_and_unmarked_larger_profiles_refused():
    for value in ('routing_v2',True,None):
        with pytest.raises(ValueError):cad.limits_for_member(value)
        with pytest.raises(ValueError):mesh.policy_for_profile(value)
        with pytest.raises(ValueError):dc.admission_for_profile(value)
    policy=mesh.policy_for_profile(mesh.ROUTING_PROFILE)
    del policy['profile']
    with pytest.raises(ValueError):mesh._policy(policy)
    limits=cad.limits_for_member(material.ROUTING_MEMBER)
    del limits['profile']
    with pytest.raises(ValueError):cad._limits(limits)
    assert cad.DEFAULT_LIMITS['max_entities']==12000
    assert mesh.capture_policy_for_profile(mesh.FULL_S1_PROFILE)[3]['max_entities']==8719
    assert dc.admission_for_profile(dc.FULL_S1_PROFILE).max_retained_file_bytes==768*2**20
    assert material._union_ceiling('default')==(512,4096)


def test_mesh_capture_requires_actual_new_cad_census():
    with pytest.raises(ValueError):mesh.capture_policy_for_profile(mesh.ROUTING_PROFILE)
    counts={'0':8123,'1':17111,'2':11901,'3':2781}
    result=mesh.capture_policy_for_profile(mesh.ROUTING_PROFILE,cad_entity_counts=counts)
    assert result[3]['max_entities']==sum(counts.values())
    assert result[3]['element_counts']['0']==8123
    assert result[3]['element_counts']['3']==3000000
    counts['3']=8193
    with pytest.raises(MemoryError):mesh.capture_policy_for_profile(mesh.ROUTING_PROFILE,cad_entity_counts=counts)


def test_static_new_profile_uses_exact_same_tiny_arithmetic():
    from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab
    import numpy as np
    old=dc.assemble(*slab(),memory_budget_bytes=2**30)
    new=dc.assemble(*slab(),memory_budget_bytes=2**30,profile=dc.ROUTING_PROFILE)
    for name in ('operator','interior_operator'):
        for part in ('data','indices','indptr'):
            np.testing.assert_array_equal(getattr(getattr(old,name),part),getattr(getattr(new,name),part))
    np.testing.assert_array_equal(old.terminal_rhs,new.terminal_rhs)


@pytest.mark.parametrize('defect',['version','module','library','loaded_dll','initialized','absent'])
def test_engine_identity_admitted_before_any_initialization(tmp_path,defect):
    from types import SimpleNamespace
    expected=stages.gmsh_identity(tmp_path)
    (tmp_path/'gmsh.py').write_text('control')
    (tmp_path/'lib').mkdir();(tmp_path/'lib/gmsh-4.15.dll').write_bytes(b'control')
    fake=SimpleNamespace(__version__='4.15.2',__file__=expected['module_path'],
        libpath=expected['library_path'],lib=SimpleNamespace(_name=expected['library_path']),
        isInitialized=lambda:False)
    assert stages.admit_gmsh_identity(fake,expected)==expected
    if defect=='version':fake.__version__='4.15.3'
    elif defect=='module':fake.__file__=str(tmp_path/'other.py')
    elif defect=='library':fake.libpath=str(tmp_path/'other.dll')
    elif defect=='loaded_dll':fake.lib._name=str(tmp_path/'other.dll')
    elif defect=='initialized':fake.isInitialized=lambda:True
    else:(tmp_path/'lib/gmsh-4.15.dll').unlink()
    with pytest.raises(ValueError):stages.admit_gmsh_identity(fake,expected)
