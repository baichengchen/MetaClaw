"""Named90,363-tetrahedron enriched source refinement; assembly admission only.

The64/1470/42467 policies remain unchanged. This separate binder preserves the
exact retained mesh, unchanged capped physical fixture and original full
material mixed operator; it grants no native/current/spatial qualification.
"""
from dataclasses import dataclass
import numpy as np
from . import fem_nedelec2_coarse60 as coarse
from . import fem_nedelec2_topology60 as topology
from . import fem_nedelec2_fixture60 as fixture
from .contact_fixture60 import validate_fixture
from .fem_nedelec2_material60 import REVISION as MATERIAL_PRODUCT_REVISION


@dataclass(frozen=True)
class EnrichedSourceAssemblyPolicy:
    maximum_nodes: int=15151
    maximum_tetrahedra: int=90363
    maximum_full_electric: int=575958
    maximum_auxiliary: int=1084356
    maximum_cap_triangles: int=1740
    maximum_outputs_bytes: int=8*2**30

    def __post_init__(self):
        expected=(15151,90363,575958,1084356,1740,8*2**30)
        if any(type(v) is not int or v!=x for v,x in zip(self.__dict__.values(),expected)):
            raise ValueError('Only the named retained source-refinement policy is admitted')


_SHAPES={'nodes_m':(15151,3),'tetrahedra':(90363,4),'material_ids':(90363,),
    'global_edges':(106383,2),'outer_PEC_edges':(2610,2),'ribbon_ids':(90363,),
    'P1_triangles':(344,3),'P2_triangles':(848,3),
    'P1_N_triangles':(174,3),'P1_P_triangles':(178,3),
    'P2_N_triangles':(174,3),'P2_P_triangles':(176,3)}


def bind_geometry(geometry,*,original_geometry,scene,memory_budget_bytes,checkpoint=None):
    return coarse._bind(geometry,original_geometry,scene,_SHAPES,memory_budget_bytes,checkpoint)


def assemble_space(nodes_m,tetrahedra,*,frequency_hz,epsilon_F_m,mu_H_m,
                   conductivity_S_m,cap_faces=None,policy,memory_budget_bytes,checkpoint=None,phase_callback=None):
    if type(policy) is not EnrichedSourceAssemblyPolicy:
        raise ValueError('Explicit EnrichedSourceAssemblyPolicy required')
    policy.__post_init__()
    return topology._assemble_checked(nodes_m,tetrahedra,frequency_hz=frequency_hz,
        epsilon_F_m=epsilon_F_m,mu_H_m=mu_H_m,conductivity_S_m=conductivity_S_m,
        cap_faces=cap_faces,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,
        limits=(policy.maximum_nodes,policy.maximum_tetrahedra,policy.maximum_full_electric,
                policy.maximum_auxiliary,policy.maximum_cap_triangles),coo_assembly=True,phase_callback=phase_callback,
        compact_material_products=True)


def preflight_retained_sources(original,scene,*,memory_budget_bytes,checkpoint=None):
    """Check actual source dimensions/support before expensive local matrices."""
    tets=original['tetrahedra'];nodes=original['nodes_m']
    # Bound sorting, the temporary four-face inventory, and the Python lookup
    # before creating them. The exact mesh/scene binder owns physical identity.
    resident=sum(a.nbytes for a in original.values() if isinstance(a,np.ndarray))
    estimate=resident+len(tets)*4*(3*8*4+512)+16*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:raise MemoryError('Pre-material source inventory exceeds aggregate budget')
    if checkpoint:checkpoint()
    faces=np.unique(np.sort(tets[:,np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])].reshape(-1,3),axis=1),axis=0)
    definitions={p['id']:dict(faces=original[p['id']+'_triangles'],unit_tangent=np.asarray(p['current_direction'],float),
                            width_m=p['width_um']*1e-6) for p in scene['ports']}
    currents=(np.asarray(scene['sources']['currents_real_A'])+1j*np.asarray(scene['sources']['currents_imag_A'])).astype(np.complex128)
    receipt=topology.preflight_sheet_sources(nodes,faces,definitions,currents,memory_budget_bytes=memory_budget_bytes,
        resident_bytes=resident,checkpoint=checkpoint)
    return definitions,currents,receipt


def assemble_retained_source(geometry,*,original_geometry,scene,policy,memory_budget_bytes,checkpoint=None,phase_callback=None,
                             assembled_system_callback=None):
    if assembled_system_callback is not None and not callable(assembled_system_callback):raise ValueError('Assembled-system checkpoint callback must be callable')
    scene=validate_fixture(scene)
    original,outer,binding=bind_geometry(geometry,original_geometry=original_geometry,scene=scene,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    definitions,currents,source_preflight=preflight_retained_sources(original,scene,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    if phase_callback:phase_callback('pre_material_complete_source_roster_admitted')
    nt=len(original['tetrahedra']);caps={c['id']:original[c['id']+'_triangles'] for c in scene['contacts']}
    caps['OUTER_PEC']=outer
    system=assemble_space(original['nodes_m'],original['tetrahedra'],frequency_hz=scene['frequency_hz'],
        epsilon_F_m=np.full(nt,scene['epsilon_0_F_m']),mu_H_m=np.full(nt,scene['mu_0_H_m']),
        conductivity_S_m=np.where(original['material_ids']>0,scene['copper']['conductivity_S_m'],0.),
        cap_faces=caps,policy=policy,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,phase_callback=phase_callback)
    if assembled_system_callback is not None:
        assembled_system_callback(system,dict(binding,source_preflight=source_preflight,
            source_loads_constructed=False,assembly_consumer_checks_complete=False,physical_qualification=False))
    if phase_callback:phase_callback('original_mixed_complete_source_and_ribbon_begin')
    ports=topology.sheet_sources(system,definitions,currents,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    contacts={c['id']:c for c in scene['contacts']};errors=[]
    for column,port in enumerate(scene['ports']):
        corners=np.asarray(port['corners_um'])*1e-6;cap=np.asarray(contacts[port['negative_contact']]['corners_um'])*1e-6
        ribbon=fixture.bounded_ribbon_load(system,origin_m=corners[0],width_vector_m=corners[1]-corners[0],
            length_vector_m=corners[3]-corners[0],inward_vector_m=cap[3]-cap[0],memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
        error=float(np.linalg.norm(ribbon['load']-ports['F'][:,column])/max(np.linalg.norm(ports['F'][:,column]),1e-300))
        if error>1e-11:raise ValueError('Original source-refined sheet/ribbon work differs')
        errors.append(error)
    if (system.operator.shape!=(1647960,1647960) or len(system.free_electric)!=563604 or
        ports['source_columns']!=3 or any(not p['adjacent_trace_checked'] for p in ports['ports']) or np.linalg.matrix_rank(ports['F'])!=2):
        raise ValueError('Retained source-refined enriched count/source rank differs')
    return system,ports,dict(binding,each_bounded_ribbon_relative_error=errors,actual_source_columns=3,
        source_preflight=source_preflight,
        independent_source_rank=2,finite_Cu_volume_unchanged=True,each_contact_potential_independent=True,
        material_product_revision=MATERIAL_PRODUCT_REVISION,spatial_accuracy_qualified=False,native_execution=False)


def bind_uniform_geometry(geometry,*,original_geometry,scene,memory_budget_bytes,checkpoint=None):
    """Retained closed-fixture identity without a mesh-cardinality profile."""
    scene=validate_fixture(scene)
    keys={'nodes_m','tetrahedra','material_ids','global_edges','outer_PEC_edges','ribbon_ids'}
    keys.update(v['id']+'_triangles' for v in scene['contacts']+scene['ports'])
    if not isinstance(geometry,dict) or not isinstance(original_geometry,dict) or set(geometry)!=keys or set(original_geometry)!=keys:
        raise ValueError('Complete retained uniform fixture geometry roster required')
    t=geometry['tetrahedra'];x=geometry['nodes_m']
    if not isinstance(t,np.ndarray) or t.dtype!=np.int64 or t.ndim!=2 or t.shape[1]!=4 or not len(t):
        raise ValueError('Original uniform int64 cell array required')
    nt=len(t)
    if not isinstance(x,np.ndarray) or x.dtype!=np.float64 or x.ndim!=2 or x.shape[1]!=3 or not 4<=len(x)<=4*nt:
        raise ValueError('Original uniform float64 node dimensions required')
    shapes={'nodes_m':x.shape,'tetrahedra':t.shape,'material_ids':(nt,),'ribbon_ids':(nt,)}
    for key in keys-shapes.keys():
        a=geometry[key];width=2 if key.endswith('edges') else 3
        ceiling=6*nt if width==2 else 4*nt
        if not isinstance(a,np.ndarray) or a.dtype!=np.int64 or a.ndim!=2 or a.shape[1]!=width or not 1<=len(a)<=ceiling:
            raise ValueError('Original uniform index roster must follow actual incidence: '+key)
        shapes[key]=a.shape
    # The original independent physical volume/label/complete-face checker is
    # reused unchanged. Its byte gate precedes finite scans and mesh work.
    return coarse._bind(geometry,original_geometry,scene,shapes,memory_budget_bytes,checkpoint)


def assemble_retained_uniform(geometry,*,original_geometry,scene,policy,checkpoint=None,
                              phase_callback=None,assembled_system_callback=None):
    """Original fixture P2 sequence using structural memory admission.

    Exact retained geometry and source work remain mandatory. No result from
    the historical cardinality policies or a different mesh is transferred.
    """
    if type(policy) is not topology.UniformAssemblyPolicy:raise ValueError('Explicit uniform byte policy required')
    policy.__post_init__();budget=policy.memory_budget_bytes
    if assembled_system_callback is not None and not callable(assembled_system_callback):raise ValueError('Callable original-system checkpoint required')
    scene=validate_fixture(scene)
    original,outer,binding=bind_uniform_geometry(geometry,original_geometry=original_geometry,scene=scene,
        memory_budget_bytes=budget,checkpoint=checkpoint)
    definitions,currents,preflight=preflight_retained_sources(original,scene,memory_budget_bytes=budget,checkpoint=checkpoint)
    if phase_callback:phase_callback('pre_material_complete_source_roster_admitted')
    nt=len(original['tetrahedra']);caps={v['id']:original[v['id']+'_triangles'] for v in scene['contacts']}
    caps['OUTER_PEC']=outer
    system=topology.assemble_uniform(original['nodes_m'],original['tetrahedra'],frequency_hz=scene['frequency_hz'],
        epsilon_F_m=np.full(nt,scene['epsilon_0_F_m']),mu_H_m=np.full(nt,scene['mu_0_H_m']),
        conductivity_S_m=np.where(original['material_ids']>0,scene['copper']['conductivity_S_m'],0.),
        cap_faces=caps,policy=policy,checkpoint=checkpoint,phase_callback=phase_callback)
    if assembled_system_callback is not None:
        assembled_system_callback(system,dict(binding,source_preflight=preflight,source_loads_constructed=False,
            assembly_consumer_checks_complete=False,physical_qualification=False))
    if phase_callback:phase_callback('original_mixed_complete_source_and_ribbon_begin')
    ports=topology.sheet_sources(system,definitions,currents,memory_budget_bytes=budget,checkpoint=checkpoint)
    contacts={c['id']:c for c in scene['contacts']};errors=[]
    for column,port in enumerate(scene['ports']):
        corners=np.asarray(port['corners_um'])*1e-6;cap=np.asarray(contacts[port['negative_contact']]['corners_um'])*1e-6
        ribbon=fixture.bounded_ribbon_load(system,origin_m=corners[0],width_vector_m=corners[1]-corners[0],
            length_vector_m=corners[3]-corners[0],inward_vector_m=cap[3]-cap[0],memory_budget_bytes=budget,checkpoint=checkpoint)
        error=float(np.linalg.norm(ribbon['load']-ports['F'][:,column])/max(np.linalg.norm(ports['F'][:,column]),1e-300))
        if not np.isfinite(error) or error>1e-11:raise ValueError('Original uniform sheet/ribbon work differs')
        errors.append(error)
    if (system.operator.shape!=(len(system.free_electric)+12*nt,)*2 or ports['source_columns']!=3
        or any(not p['adjacent_trace_checked'] for p in ports['ports']) or np.linalg.matrix_rank(ports['F'])!=2):
        raise ValueError('Original uniform dimensions/full source rank differ')
    return system,ports,dict(binding,each_bounded_ribbon_relative_error=errors,actual_source_columns=3,
        source_preflight=preflight,independent_source_rank=2,finite_Cu_volume_unchanged=True,
        each_contact_potential_independent=True,material_product_revision=MATERIAL_PRODUCT_REVISION,
        admission='structural_uniform20_12_bytes/1',source_method='historical_volume_basis_sheet',
        spatial_accuracy_qualified=False,native_execution=False)
