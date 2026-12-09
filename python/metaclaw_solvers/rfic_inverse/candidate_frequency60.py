"""Fresh candidate geometry binding and nondispersive frequency transport.

The retained matrix packet is never a substitute for the original candidate
scene/CAD/material/mesh admission. No historical dimensions or solver result
are imported. Matrix coefficient reassembly and physical convergence remain
separate evidence from this exact transport and independent source rebind.
"""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
from scipy import sparse

from . import candidate_maxwell60 as core
from . import candidate_maxwell_io60 as io
from . import fem_frequency60 as frequency
from . import fem_nedelec2_hybrid60 as hybrid

FREQUENCIES=(58e9,59e9,60e9,61e9,62e9)


def _remaining(budget,resident):
    if type(budget) is not int or type(resident) is not int or resident<0 or budget<=resident:
        raise MemoryError('Combined live candidate objects exceed the aggregate memory allocation')
    return budget-resident


def _sparse_bytes(matrix):
    return sum(a.nbytes for a in (matrix.data,matrix.indices,matrix.indptr))


def _space_bytes(space):
    bound=space.bound;plan=space.plan
    arrays=list(bound['arrays'].values())+list(bound['coefficients'].values())
    arrays+=[a for row in bound['finite_face_arrays'].values() for a in row.values()]
    arrays+=[bound['source_incidence'],space.currents,space.required_complete_cells,space.free_electric]
    arrays+=[getattr(plan,name) for name in ('tetrahedra',)+io._PLAN]
    arrays+=[a for row in space.definitions.values() for a in row.values() if isinstance(a,np.ndarray)]
    # Count shared arrays again deliberately. JSON/lookup metadata has a separate reserve.
    return sum(a.nbytes for a in arrays)+_sparse_bytes(plan.embedding_times6)+_sparse_bytes(plan.gradient_times6)+64*2**20


def _restored_bytes(restored):
    return sum(a.nbytes for bank in restored['banks'].values() for a in bank.values())+_sparse_bytes(restored['APF'])+64*2**20


def _frequency_bytes(system):
    matrices=(system.operator,system.material_block,system.sources,system.observations,
              system.congruence.operator,system.congruence.sources,system.congruence.observations)
    return sum(_sparse_bytes(m) for m in matrices)+system.auxiliary_offsets.nbytes+system.congruence.row_exponents.nbytes+2**20


def _plain(value):
    return json.loads(io._json(value))


def compare_fresh_space(space,restored,*,checkpoint):
    """Compare every original bound array, chart, cap and exact FE map."""
    if type(space) is not core.CandidateSpace or not callable(checkpoint):
        raise ValueError('Fresh independently admitted CandidateSpace required')
    meta=restored['metadata'];banks=restored['banks'];t=banks['original_topology_materials']
    bound=space.bound
    for kind,key in [('geometry','arrays'),('coefficient','coefficients')]:
        wanted={kind+'__'+name:value for name,value in bound[key].items()}
        observed={name:value for name,value in t.items() if name.startswith(kind+'__')}
        io._equal_arrays(observed,wanted,checkpoint)
    mapping=meta['finite_face_array_map']
    if set(mapping)!=set(bound['finite_face_arrays']):raise ValueError('Original complete cap/source identities differ')
    for name,row in bound['finite_face_arrays'].items():
        io._equal_arrays({key:t[value] for key,value in mapping[name].items()},row,checkpoint)
    excluded={'arrays','coefficients','finite_face_arrays','source_incidence'}
    fresh={k:v for k,v in bound.items() if k not in excluded}
    retained=deepcopy(meta['bound'])
    # This byte forecast is a resource observation, not a physical coefficient.
    fresh.pop('estimated_combined_workspace_bytes',None)
    retained.pop('estimated_combined_workspace_bytes',None)
    retained['frequency_hz']=bound['frequency_hz']
    if _plain(fresh)!=retained:raise ValueError('Fresh candidate source/cap/material identity metadata differs')
    io._equal_arrays({name:t['plan__'+name] for name in io._PLAN},
                     {name:getattr(space.plan,name) for name in io._PLAN},checkpoint)
    io._equal_arrays({'free_electric':t['free_electric'],'source_incidence':banks['sources_and_exterior']['source_incidence'],
                     'currents':banks['sources_and_exterior']['currents'],'auxiliary_offsets':t['auxiliary_offsets']},
                    {'free_electric':space.free_electric,'source_incidence':bound['source_incidence'],
                     'currents':space.currents,'auxiliary_offsets':np.r_[0,np.cumsum(space.plan.auxiliary_sizes)]},checkpoint)
    for name in ('embedding_times6','gradient_times6'):
        frequency.require_exact(restored['matrices'][name],getattr(space.plan,name),name=name)
    definitions={name:{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items() if k!='faces'}
                 for name,row in space.definitions.items()}
    if (definitions!=meta['source_definitions'] or meta['plan']['node_count']!=space.plan.node_count
            or meta['plan']['electric_size']!=space.plan.electric_size):
        raise ValueError('Fresh signed source charts or original FE dimensions differ')


def components(restored):
    m=restored['matrices'];b=restored['banks'];meta=restored['metadata']
    return frequency.Components(m['epsilon_mass'],m['sigma_mass'],m['integer_curl'],m['inverse_curl_metric'],
        m['radiation_mass'],m['sheet_F'],b['sources_and_exterior']['currents'],
        b['original_topology_materials']['auxiliary_offsets'],tuple(meta['bound']['source_ids']),
        dict(candidate_id=meta['bound']['candidate_id'],conditional_member=meta['bound']['conditional_member'],
             geometry_inherited=False,physical_qualification=False))


def _verify_frequency(system,restored,*,checkpoint):
    pairs={'original_A':system.operator,'original_L':system.material_block,'original_B':system.sources,
           'original_C':system.observations,'scaled_A':system.congruence.operator,
           'scaled_B':system.congruence.sources,'scaled_C':system.congruence.observations}
    for name,value in pairs.items():
        checkpoint();frequency.require_exact(value,restored['matrices'][name],name=name)
    io._equal_arrays({'row_exponents':system.congruence.row_exponents},restored['banks']['congruence'],checkpoint)


def restore_candidate(raw_arrays,cad,contract,descriptor,scene,directory,*,enrichment,
                      binding_memory_bytes,memory_budget_bytes,preparation_timeout_seconds,checkpoint,pdk_root):
    """Independently rebind physical inputs before restoring a HybridSystem."""
    space=core.prepare_candidate(raw_arrays,cad,contract,descriptor,scene,enrichment=enrichment,
        binding_memory_bytes=binding_memory_bytes,memory_budget_bytes=memory_budget_bytes,
        assembly_timeout_seconds=preparation_timeout_seconds,checkpoint=checkpoint,pdk_root=pdk_root)
    resident=_space_bytes(space)
    restored=io.read_assembly(directory,expected_candidate_id=scene['candidate_id'],
        expected_conditional_member=descriptor['member'],memory_budget_bytes=_remaining(memory_budget_bytes,resident),checkpoint=checkpoint)
    resident+=_restored_bytes(restored)
    compare_fresh_space(space,restored,checkpoint=checkpoint)
    value=restored['metadata']['frequency_hz']
    if value not in FREQUENCIES:raise ValueError('One exact frozen58..62GHz sample required')
    system=frequency.build(components(restored),value,memory_budget_bytes=_remaining(memory_budget_bytes,resident),checkpoint=checkpoint)
    resident+=_frequency_bytes(system)
    _verify_frequency(system,restored,checkpoint=checkpoint)
    derived=io.reconstruct_maps(restored,memory_budget_bytes=_remaining(memory_budget_bytes,resident),checkpoint=checkpoint)
    resident+=derived['estimated_workspace_bytes']
    _remaining(memory_budget_bytes,resident)
    b=space.bound;a=b['arrays'];c=b['coefficients'];m=restored['matrices'];t=restored['banks']['original_topology_materials']
    original=hybrid.HybridSystem(a['nodes_m'],a['tetrahedra'],space.plan.faces,derived['face_owners'],space.plan,
        hybrid._CellLocals(a['nodes_m'],a['tetrahedra'],value,c['epsilon_F_m'],c['mu_H_m'],c['sigma_S_m']),
        space.free_electric,derived['electric_lookup'],t['auxiliary_offsets'],m['integer_curl'],m['inverse_curl_metric'],
        m['epsilon_mass'],m['sigma_mass'],system.material_block,system.operator,value,
        restored['metadata']['volume_estimated_workspace_bytes'],
        dict(native_execution=False,physical_qualification=False,fresh_geometry_material_cap_source_binding=True,
             retained_coefficients_independently_reassembled=False,boundary_operator_applied=True))
    return dict(space=space,restored=restored,system=original,frequency_system=system,
        assembly_directory=str(Path(directory).resolve()),
        resident_bytes_upper=resident,aggregate_memory_budget_bytes=memory_budget_bytes,
        source_rebind_verified=True,reference_frequency_replay_verified=True,physical_qualification=False)


def frequency_bundle(rebound,frequency_hz,*,memory_budget_bytes,checkpoint):
    """One exact sample, preserving all original volume/source/exterior arrays."""
    if rebound.get('source_rebind_verified') is not True or frequency_hz not in FREQUENCIES:
        raise ValueError('Fresh source binding and one frozen exact frequency required')
    restored=rebound['restored'];old=rebound['system'];space=rebound['space'];m=restored['matrices']
    resident=rebound['resident_bytes_upper']
    target=frequency.build(components(restored),frequency_hz,memory_budget_bytes=_remaining(memory_budget_bytes,resident),checkpoint=checkpoint)
    resident+=_frequency_bytes(target)
    for actual,reference in [(target.operator,old.operator),(target.sources,rebound['frequency_system'].sources),
                             (target.observations,rebound['frequency_system'].observations)]:
        frequency.require_same_pattern(actual,reference)
    coeff=space.bound['coefficients'];a=space.bound['arrays']
    local=hybrid._CellLocals(a['nodes_m'],a['tetrahedra'],frequency_hz,coeff['epsilon_F_m'],coeff['mu_H_m'],coeff['sigma_S_m'])
    original=replace(old,frequency_hz=frequency_hz,operator=target.operator,L=target.material_block,local=local)
    omega=2*np.pi*frequency_hz
    # Volume A/L coexist with both original and new radiation/scaled systems.
    transient=8*sum(_sparse_bytes(m[k]) for k in ('epsilon_mass','sigma_mass','integer_curl','inverse_curl_metric'))+16*2**20
    if transient>_remaining(memory_budget_bytes,resident):raise MemoryError('Combined fresh volume frequency assembly workspace')
    L=frequency._csr(-omega**2*m['epsilon_mass']+1j*omega*m['sigma_mass'])
    A=frequency._csr(sparse.bmat([[L,m['integer_curl'].T],[m['integer_curl'],-m['inverse_curl_metric']]],format='csr',dtype=complex))
    volume=replace(original,operator=A,L=L,qualification=dict(original.qualification,boundary_operator_applied=False))
    bound=dict(space.bound,frequency_hz=frequency_hz)
    summary=dict(space.summary,frequency_hz=frequency_hz,nondispersive_reference_frequency_hz=space.bound['frequency_hz'],
        exact_frequency_sample=True,interpolated=False,original_coefficients_reused_without_changes=True)
    target_space=replace(space,bound=bound,summary=summary)
    ports=dict(restored['metadata']['port_observations'],F=m['sheet_F'],B=target.sources,C=target.observations,currents=space.currents)
    boundary=SimpleNamespace(mass_S=m['radiation_mass'],weighted_trace=m['radiation_weighted_trace'],metadata=restored['metadata']['boundary'])
    return dict(space=target_space,volume=volume,original=original,ports=ports,boundary=boundary,scaled=target.congruence,
        normalized_source_gram=restored['banks']['sources_and_exterior']['normalized_source_gram'],
        radiation_face_indices=restored['banks']['sources_and_exterior']['radiation_face_indices'],
        external_resident_bytes_upper=rebound['resident_bytes_upper'])


def retain_frequency(rebound,frequency_hz,directory,*,memory_budget_bytes,output_budget_bytes,checkpoint,admit,shared_banks_directory=None):
    bundle=frequency_bundle(rebound,frequency_hz,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    return io.retain_assembly(bundle,directory,memory_budget_bytes=_remaining(memory_budget_bytes,bundle['external_resident_bytes_upper']),
        output_budget_bytes=output_budget_bytes,checkpoint=checkpoint,admit=admit,shared_banks_directory=shared_banks_directory)
