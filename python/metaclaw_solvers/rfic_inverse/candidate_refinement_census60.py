"""Original routing-v2 refinement census, without creating a refined mesh.

Counts and good-conductor skin-depth ratios are diagnostics. No FE space,
operator, new mesh, source normalization or convergence admission is produced.
"""
import math
import numpy as np

from . import conditional_material_contacts60 as binding
from . import conditional_mesh60 as mesh
from . import fem_apf60 as apf
from . import routing_interface60 as interface

SCHEMA='metahz.rfic60-candidate-refinement-census/1'
FREQUENCIES=(58e9,59e9,60e9,61e9,62e9)
MAX_MEMORY=32*2**30
RESULT_LIMIT=256*2**20


def forecast(*,nodes,cells,surface_triangles,raw_bytes,metadata_reserve_bytes=1024*2**20):
    """Aggregate original raw, binding and simultaneous census work bounds."""
    p=mesh.policy_for_profile(mesh.ROUTING_PROFILE)
    for name,value,limit in (('nodes',nodes,p['max_nodes']),('cells',cells,p['max_tetrahedra']),
                            ('surfaces',surface_triangles,p['max_surface_triangles'])):
        if type(value) is not int or not 0<value<=limit:raise MemoryError('Original routing '+name+' ceiling')
    if type(raw_bytes) is not int or not 0<raw_bytes<=512*2**20:raise MemoryError('Original raw-byte ceiling')
    original_binding=mesh.estimate_readback_bytes(nodes,cells,surface_triangles,policy=p)
    bound=24*nodes+80*cells+256*surface_triangles+64*2**20
    original_binding+=24*nodes+60*cells+256*surface_triangles+64*2**20
    # Expanded/sorted tetrahedron faces, owners, masks, sorted CAD tags, one
    # layer's selected values, edge-size vectors and all six retained sets.
    census_workspace=1024*cells+256*surface_triangles+64*nodes+256*2**20
    if type(metadata_reserve_bytes) is not int or not 1024*2**20<=metadata_reserve_bytes<=16*2**30:
        raise MemoryError('Explicit bounded metadata/source reservation required')
    packet_and_source_reserve=metadata_reserve_bytes
    peak=raw_bytes+packet_and_source_reserve+max(original_binding,bound+census_workspace)
    result=6*8*cells+64*2**20
    if peak>MAX_MEMORY or original_binding>16*2**30 or result>RESULT_LIMIT:
        raise MemoryError('Combined census/binding/output exceeds original prospective envelope')
    return dict(raw_bytes=raw_bytes,packet_and_source_reserve_bytes=packet_and_source_reserve,
        original_binding_bytes=original_binding,bound_resident_upper_bytes=bound,
        census_workspace_bytes=census_workspace,estimated_peak_bytes=peak,
        result_upper_bytes=result,new_geometry_created=False,physical_qualification=False)


def _counts(ids,nodes,cells,edges,faces):
    count=len(ids)
    return dict(selected_parents=count,prospective_nodes=nodes+count,
        prospective_cells=cells+3*count,prospective_edges=edges+4*count,
        prospective_faces=faces+6*count,old_faces_preserved=True,
        tangential_source_cap_exterior_refinement=False,geometry_created=False)


def _quantiles(values):
    if not len(values) or not np.isfinite(values).all():raise ValueError('Finite nonempty layer values required')
    return np.quantile(values,[0.,.25,.5,.75,1.]).tolist()


def _analyze_bound(bound,raw,cad,contract,*,checkpoint,memory_budget_bytes,metadata_reserve_bytes=1024*2**20):
    """Numerical core; only census_candidate authenticates physical inputs."""
    if not callable(checkpoint):raise ValueError('Owned census checkpoint required')
    a=bound['arrays'];nodes=a['nodes_m'];tets=a['tetrahedra'];nt=len(tets);nn=len(nodes)
    raw_bytes=sum(v.nbytes for v in raw.values())
    budget=forecast(nodes=nn,cells=nt,surface_triangles=len(raw['surface_triangles']),raw_bytes=raw_bytes,
        metadata_reserve_bytes=metadata_reserve_bytes)
    if type(memory_budget_bytes) is not int or not budget['estimated_peak_bytes']<=memory_budget_bytes<=MAX_MEMORY:
        raise MemoryError('Complete simultaneous census workspace not admitted')
    required={'cap:'+x for x in bound['contact_ids']}|{'source:'+x for x in bound['source_ids']}
    if (len(bound['contact_ids'])!=26 or tuple(bound['source_ids'])!=apf.S1_SOURCE_IDS
            or set(bound['finite_face_arrays'])!=required):raise ValueError('Complete ordered26/16 original interfaces required')
    if (nodes.dtype!=np.float64 or nodes.shape!=(nn,3) or tets.dtype!=np.int64 or tets.shape!=(nt,4)):
        raise ValueError('Exact original geometry arrays required')
    codes=a['cell_region_codes'];catalog=bound['region_catalog'];regions=bound['region_ids']
    roles=np.array([catalog[k]['role']=='conductor' for k in regions],bool)
    conductors=roles[codes]
    sigma=bound['coefficients']['sigma_S_m'];mu=bound['coefficients']['mu_H_m'];eps=bound['coefficients']['epsilon_F_m']
    if np.any(conductors&(sigma<=0)):raise ValueError('Positive original conductor conductivity required')
    checkpoint();faces,owners,counts=mesh._face_arrays(tets)
    outer_ids=np.flatnonzero(counts==1)
    original_outer=a['outer_radiation_triangles']
    if not np.array_equal(faces[outer_ids],np.unique(np.sort(original_outer,axis=1),axis=0)):
        raise ValueError('Complete exact original exterior roster required')
    exterior=np.unique(owners[outer_ids,0])
    if not np.array_equal(np.sort(exterior),np.unique(a['outer_radiation_owner_cells'])):
        raise ValueError('Exterior owner identities differ')
    source_mask=np.zeros(nt,bool);cap_mask=np.zeros(nt,bool);finite=[]
    for name in sorted(required):
        checkpoint();row=bound['finite_face_arrays'][name];tri=row['triangles'];pair=row['owner_cells']
        idx=mesh._row_lookup(faces,np.sort(tri,axis=1))
        if (pair.shape!=(len(tri),2) or pair.dtype!=np.int64 or np.any(pair<0)
                or not np.array_equal(np.sort(pair,axis=1),np.sort(owners[idx],axis=1))):
            raise ValueError('Original finite-sheet complete two-owner roster differs')
        selected=np.unique(pair)
        (cap_mask if name.startswith('cap:') else source_mask)[selected]=True
        finite.append(dict(id=name,triangles=len(tri),owner_cells=len(selected),
            conductor_owner_cells=int(conductors[selected].sum()),exterior_owner_cells=int(np.isin(selected,exterior).sum())))
    internal=owners[:,1]>=0
    internal_ids=np.flatnonzero(internal);pair=owners[internal_ids]
    interface_mask=conductors[pair[:,0]]!=conductors[pair[:,1]]
    interface_pairs=pair[interface_mask]
    interface_cells=np.unique(interface_pairs[conductors[interface_pairs]])
    sets=dict(source=np.flatnonzero(source_mask),cap=np.flatnonzero(cap_mask),
        source_cap=np.flatnonzero(source_mask|cap_mask),conductor=np.flatnonzero(conductors),
        conductor_interface=interface_cells,exterior=exterior)
    # E=V+F-T-1 assumes a simply connected domain, so do not use Euler as proof.
    positions=np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]],np.int64)
    checkpoint();edges=np.unique(np.sort(tets[:,positions],axis=2).reshape(-1,2),axis=0)
    if len(edges)>mesh.policy_for_profile(mesh.ROUTING_PROFILE)['max_edges']:raise MemoryError('Original routing edge ceiling')
    edge_count=len(edges);del edges,pair,internal_ids
    diam=np.empty(nt,np.float64)
    for start in range(0,nt,8192):
        checkpoint();v=nodes[tets[start:start+8192]]
        diam[start:start+len(v)]=np.linalg.norm(v[:,positions[:,0]]-v[:,positions[:,1]],axis=2).max(axis=1)
    if not np.isfinite(diam).all() or np.any(diam<=0):raise ValueError('Positive finite original cell edges required')
    primitive={p['id']:p for p in contract['primitive_provenance']}
    if len(primitive)!=len(contract['primitive_provenance']):raise ValueError('Distinct original primitive identities required')
    fragments={r['tag']:r for r in cad['validation']['fragments']}
    tags=raw['cell_cad_volume_tags'];layer_tags={};layer_primitives={}
    if set(np.unique(tags))!=set(fragments):raise ValueError('Complete original fragment tag coverage required')
    for tag,row in fragments.items():
        checkpoint()
        if row['material']['role']!='conductor':continue
        if not row['original_conductor_ids']:raise ValueError('Conductor must have physical primitive provenance')
        for identity in row['original_conductor_ids']:
            p=primitive[identity];original=p.get('original',{})
            layer=original.get('layer_id') or 'declared_engineering_electrode'
            layer_tags.setdefault(layer,set()).add(tag)
            layer_primitives.setdefault(layer,{})[identity]=p
    layers=[]
    for layer,layer_tag in sorted(layer_tags.items()):
        checkpoint();ids=np.flatnonzero(np.isin(tags,sorted(layer_tag)))
        if not len(ids) or not conductors[ids].all():raise ValueError('Physical layer intersects a non-conductor role')
        thickness=[float(p['bounds_m'][5]-p['bounds_m'][2]) for p in layer_primitives[layer].values()]
        if not all(math.isfinite(x) and x>0 for x in thickness):raise ValueError('Original positive layer thickness required')
        frequency=[]
        for f in FREQUENCIES:
            checkpoint();delta=np.sqrt(1/(math.pi*f*mu[ids]*sigma[ids]))
            frequency.append(dict(frequency_hz=f,skin_depth_m_quantiles=_quantiles(delta),
                maximum_cell_edge_over_skin_depth_quantiles=_quantiles(diam[ids]/delta),
                sigma_over_omega_epsilon_quantiles=_quantiles(sigma[ids]/(2*math.pi*f*eps[ids]))))
        layers.append(dict(layer_id=layer,cell_count=len(ids),primitive_count=len(layer_primitives[layer]),
            primitive_thickness_m_range=[min(thickness),max(thickness)],maximum_cell_edge_m_quantiles=_quantiles(diam[ids]),
            frequencies=frequency,skin_depth_model='good_conductor_sqrt_1_over_pi_f_mu_sigma',
            validity_ratio_reported_without_invented_threshold=True,physical_resolution_qualified=False))
    union=np.union1d(sets['source_cap'],sets['conductor'])
    intersections={left+'__'+right:len(np.intersect1d(sets[left],sets[right]))
        for i,left in enumerate(sets) for right in list(sets)[i+1:]}
    roster_bytes=sum(row['triangles'].nbytes for row in bound['finite_face_arrays'].values())+original_outer.nbytes
    stellar=256*2**20+2048*4*nt+128*(nn+nt)+16*roster_bytes+16*len(union)
    result=dict(schema=SCHEMA,candidate_id=bound['candidate_id'],conditional_member=bound['conditional_member'],
        counts=dict(nodes=nn,cells=nt,edges=edge_count,faces=len(faces),exterior_faces=len(outer_ids),
            conductor_interface_faces=len(interface_pairs)),finite_interfaces=finite,
        selection_counts={k:len(v) for k,v in sets.items()},selection_intersections=intersections,
        layer_resolution=layers,layer_cell_counts_may_overlap=True,
        stellar_counterfactuals={k:_counts(v,nn,nt,edge_count,len(faces)) for k,v in
            [('source_cap',sets['source_cap']),('source_cap_and_conductor',union)]},
        stellar_geometry_only_workspace_upper_bytes=stellar,aggregate_forecast=budget,
        FE_counts_not_computed=True,assembly_forecast_not_computed=True,GPU_fill_not_predicted=True,
        original_geometry_unchanged=True,mesh_created=False,native_calls=0,gpu_calls=0,
        current_accuracy_verified=False,boundary_distance_qualified=False,mesh_convergence_verified=False,
        physical_qualification=False)
    # Six original selection vectors are retained; the union is exactly derived.
    return result,sets


def census_candidate(raw,cad,contract,descriptor,scene,*,pdk_root,memory_budget_bytes,checkpoint,metadata_reserve_bytes=1024*2**20):
    if descriptor.get('member')!=interface.MEMBER_V2:raise ValueError('Only canonical corrected routing-v2 census is admitted')
    budget=forecast(nodes=len(raw['nodes_um']),cells=len(raw['tetrahedra']),
        surface_triangles=len(raw['surface_triangles']),raw_bytes=sum(v.nbytes for v in raw.values()),
        metadata_reserve_bytes=metadata_reserve_bytes)
    if type(memory_budget_bytes) is not int or not budget['estimated_peak_bytes']<=memory_budget_bytes<=MAX_MEMORY:
        raise MemoryError('Complete original census aggregate refused before binding')
    bound=binding.bind_candidate_mesh(raw,cad,contract,descriptor,scene,memory_budget_bytes=16*2**30,
        checkpoint=checkpoint,pdk_root=pdk_root)
    return _analyze_bound(bound,raw,cad,contract,checkpoint=checkpoint,memory_budget_bytes=memory_budget_bytes,
        metadata_reserve_bytes=metadata_reserve_bytes)
