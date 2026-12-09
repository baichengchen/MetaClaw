"""Local coordinates on the real layout with explicitly synthetic networks."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60
from metaclaw_solvers.rfic_inverse.interface60 import compile_composition_manifest
from metaclaw_solvers.rfic_inverse.coupling60 import (
    _composition_basis, candidate_binding, evaluate_coupled, DC_SCHEMA, DEVICE_SCHEMA, EM_SCHEMA)
from metaclaw_solvers.rfic_inverse.contract60 import frozen_specification
from metaclaw_solvers.rfic_inverse.coupling import CONVENTION
from metaclaw_solvers.rfic_inverse.native60 import ORDERS
from metaclaw_solvers.rfic_inverse.technology60 import PDK_REVISION


@pytest.fixture(scope='module')
def layout():
    scene=compile_local_access_candidate60()
    return scene,compile_composition_manifest(scene)


def synthetic_inputs(scene):
    spec=frozen_specification(created_at='2026-09-25T07:00:00.000Z')
    f=np.asarray(spec['optimization_frequencies_hz'],float);nf=len(f);n=len(scene['ports'])
    bind=candidate_binding(scene)
    provenance=dict(kind='synthetic_test',description='Algebra-only independent matched port loads; no physical result')
    envelope=dict(binding=bind,provenance=provenance,convention=CONVENTION,frequencies_hz=f)
    root=np.sqrt(np.array([p['reference_ohm'] for p in scene['ports']]))
    voltage=np.broadcast_to(np.diag(root),(nf,n,n)).copy()
    current=np.broadcast_to(np.diag(1/root),(nf,n,n)).copy()
    passive=dict(envelope,schema=EM_SCHEMA,current_direction='into_passive',port_ids=[p['id'] for p in scene['ports']],
        reference_ohm=[p['reference_ohm'] for p in scene['ports']],S=np.zeros((nf,n,n),complex),voltage_basis_rms_V=voltage,current_basis_into_rms_A=current,
        original_equation_residual=np.zeros((nf,n)),source_basis_condition=np.ones(nf),power_balance_relative_error=np.zeros((nf,n)))
    potentials={p[k]:0. for p in scene['ports'] for k in ('positive_node','negative_node')}
    potentials.update(C=.95,B=.86,E=.001)
    supplies=[]
    for name,field in [('VCC','collector_supply_V'),('VBIAS','base_bias_supply_V')]:
        port=next(p for p in scene['ports'] if p['id']==name)
        potentials[port['positive_node']]=scene['bias'][field]
        supplies.append(dict(id=name,positive_node=port['positive_node'],negative_node=port['negative_node'],
            voltage_V=scene['bias'][field],current_into_source_A=-.008 if name=='VCC' else -.00008,
            ac_termination=dict(kind='R',value=50.)))
    devices={};responses=[]
    for d in scene['partition']['devices']:
        order=ORDERS[d['model']];size=len(order)
        currents={t:0. for t in order}
        if d['id']=='Q1':currents.update(C=.008,B=.00008,E=-.00808)
        point=dict(terminal_voltages_V={t:potentials[node] for t,node in d['terminals'].items()},
            terminal_currents_into_A=currents,temperature_C=27.)
        devices[d['id']]=point
        # Complete finite charge-conserving terminal matrix; no model likeness claimed.
        y=np.broadcast_to((np.eye(size)-np.ones((size,size))/size)*.001,(nf,size,size)).copy()
        responses.append(dict(envelope,schema=DEVICE_SCHEMA,device_id=d['id'],model=d['model'],
            parameters=d['parameters'],pdk_revision=PDK_REVISION,model_unchanged=True,dc_id='synthetic_dc',
            current_direction='into_block',terminal_order=[t.lower() for t in order],Y_S=y,
            voltage_basis_rms_V=np.broadcast_to(np.eye(size),(nf,size,size)).copy(),
            current_basis_into_rms_A=y.copy(),operating_point=point))
    dc=dict(schema=DC_SCHEMA,binding=bind,provenance=provenance,id='synthetic_dc',
        network_scope='candidate_physical_dc_connections_and_resistance',bias=scene['bias'],
        ambient_temperature_C=27.,supplies=supplies,node_voltages_V=potentials,devices=devices)
    return spec,passive,responses,dc


def test_full_composition_uses_explicit_local_references_without_mutating_layout(layout):
    scene,manifest=layout;before=deepcopy(scene)
    result=evaluate_coupled(scene,*synthetic_inputs(scene),composition_manifest=manifest)
    assert scene==before and result['composition_manifest']==manifest
    assert not result['eligible'] and not result['native_evidence_verified']
    assert set(result['composed']['compact_terminal_observations'])=={'compact_'+d['id'] for d in scene['partition']['devices']}
    for row in result['composed']['compact_terminal_observations'].values():
        assert np.max(row['original_terminal_relation_normalized_residual'])<=1e-10


def test_local_access_cannot_silently_fall_back_to_global_ground(layout):
    scene,_=layout
    with pytest.raises(ValueError,match='explicit composition manifest'):_composition_basis(scene,None)


@pytest.mark.parametrize('mutation',['reference','bulk_node','passive_order','promotion','candidate'])
def test_manifest_cannot_change_reference_or_transfer_physical_proof(layout,mutation):
    scene,manifest=layout;bad=deepcopy(manifest)
    if mutation=='reference':bad['devices'][0]['reference_terminal']='BN'
    if mutation=='bulk_node':bad['devices'][0]['terminal_nodes']['BN']='TAP_SUB'
    if mutation=='passive_order':bad['passive_port_order'].reverse()
    if mutation=='promotion':bad['physical_eligibility']=True
    if mutation=='candidate':bad['binding']['candidate_id']='foreign'
    with pytest.raises(ValueError,match='differs'):_composition_basis(scene,bad)
