"""Conditional smooth-region field catalogue from retained S1 geometry only.

No mesh, field, source amplitude or solver output selects a probe. This module
does not qualify the provisional contact cuts or compact-interior ownership.
"""
from copy import deepcopy
import math
from .conditional_interface60 import _admit_tree,_exact,_overlap,_subtract
from .conditional_material_contacts60 import validate_contact_contract

SCHEMA='metahz.rfic60-smooth-field-catalogue/1'


def _require(value,message):
    if not value:raise ValueError(message)


def _lengths(box):return [box[i+3]-box[i] for i in range(3)]
def _center(box):return [(box[i]+box[i+3])/2 for i in range(3)]
def _cube(point,radius):return [x-radius for x in point]+[x+radius for x in point]
def _inside(box,point):return all(box[i]<=point[i]<=box[i+3] for i in range(3))
def _norm2(a,b):return sum((x-y)**2 for x,y in zip(a,b))


def subtract_boxes(boxes,cuts,*,maximum=20000,checkpoint=None):
    """Exact rectangular set difference; geometry inputs are already admitted."""
    result=[list(b) for b in boxes]
    for cut in cuts:
        if checkpoint:checkpoint()
        result=[p for box in result for p in _subtract(box,cut)]
        if len(result)>maximum:raise MemoryError('Prospective probe partition ceiling')
    return result


def _covers(box,parts):return not subtract_boxes([box],parts)


def _near_sheet(point,sheet,clearance):
    """Distance to the finite parallelogram, with prospective edge margin."""
    a,b,_,d=sheet;u=[b[i]-a[i] for i in range(3)];v=[d[i]-a[i] for i in range(3)]
    q=[point[i]-a[i] for i in range(3)]
    dot=lambda x,y:sum(a*b for a,b in zip(x,y))
    uu,vv,uv=dot(u,u),dot(v,v),dot(u,v);den=uu*vv-uv*uv
    _require(den>0,'Degenerate retained source sheet')
    s=(dot(q,u)*vv-dot(q,v)*uv)/den;t=(dot(q,v)*uu-dot(q,u)*uv)/den
    distance=math.sqrt(sum((q[i]-s*u[i]-t*v[i])**2 for i in range(3)))
    return distance<clearance and -clearance/math.sqrt(uu)<=s<=1+clearance/math.sqrt(uu) and -clearance/math.sqrt(vv)<=t<=1+clearance/math.sqrt(vv)


def policy(scene,contract):
    """Frozen fractional rule from actual primitive/cap features, before probes."""
    descriptor=contract['independently_supplied_descriptor']
    _require(_exact(descriptor['source_scene'],scene),'Retained candidate differs from original descriptor')
    dimensions=[v for p in contract['primitive_provenance'] for v in _lengths(p['bounds_um'])]
    for cap in descriptor['unique_caps'].values():
        axis=cap['normal_axis'];points=cap['corners_um']
        dimensions.extend(max(p[i] for p in points)-min(p[i] for p in points) for i in range(3) if i!=axis)
    _require(dimensions and all(math.isfinite(x) and x>0 for x in dimensions),'Positive finite actual feature lengths required')
    feature=min(dimensions);q1=next(m['bounds_um'] for m in descriptor['display_masks'] if m['device_id']=='Q1')
    return dict(schema='metahz.rfic60-smooth-probe-policy/1',minimum_actual_feature_um=feature,
        interface_clearance_um=feature/8,probe_cube_half_width_um=feature/32,
        minimum_same_stratum_spacing_um=feature/4,points_per_nonempty_stratum=3,
        regions=[dict(id='input_matching',x_bounds_um=[scene['domain']['bounds_um'][0],q1[0]]),
                 dict(id='device_access',x_bounds_um=[q1[0],q1[3]]),
                 dict(id='output_matching',x_bounds_um=[q1[3],scene['domain']['bounds_um'][3]])],
        source_discontinuity_clearance_um=feature/8,field_norm='complex_vector_weighted_L2',
        field_relative_limit=.1,whole_domain_field_integral_claim=False,
        new_observation_convergence_threshold=None,output_dependent_selection=False)


def _candidate_points(parts,clearance,sheets):
    points={}
    for box in parts:
        lengths=_lengths(box);axis=max(range(3),key=lambda i:(lengths[i],-i));center=_center(box)
        for fraction in (0.,-.25,.25):
            point=list(center);point[axis]+=fraction*lengths[axis]
            radius=min(min(point[i]-box[i],box[i+3]-point[i]) for i in range(3))
            if radius<clearance or any(_near_sheet(point,s,clearance) for s in sheets):continue
            key=tuple(point);points[key]=max(points.get(key,0.),radius)
    return [(list(p),radius) for p,radius in sorted(points.items())]


def select_three(parts,clearance,sheets=()):
    """First maximum clearance; then farthest from all previously selected."""
    pending=_candidate_points(parts,clearance,sheets);selected=[]
    while pending and len(selected)<3:
        if not selected:key=lambda row:(row[1],tuple(-x for x in row[0]))
        else:key=lambda row:(min(_norm2(row[0],p[0]) for p in selected),row[1],tuple(-x for x in row[0]))
        winner=max(pending,key=key);pending.remove(winner)
        if selected and min(_norm2(winner[0],p[0]) for p in selected)<(2*clearance)**2:continue
        selected.append(winner)
    return selected


def build_catalogue(scene,contract,*,memory_budget_bytes,maximum_points=20000,checkpoint=None):
    _require(type(memory_budget_bytes) is int and 0<memory_budget_bytes<=2*2**30,'Explicit at most2GiB source allocation required')
    _require(type(maximum_points) is int and 1<=maximum_points<=20000,'Finite point ceiling required')
    _admit_tree(scene,memory_budget_bytes);_admit_tree(contract,memory_budget_bytes)
    descriptor=contract['independently_supplied_descriptor']
    validate_contact_contract(contract,descriptor,scene,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    rules=policy(scene,contract);clearance=rules['interface_clearance_um'];radius=rules['probe_cube_half_width_um']
    masks=[m['bounds_um'] for m in descriptor['display_masks']];sheets=[p['aperture_um'] for p in descriptor['ports']]
    conductors=[];regions=[]
    for row in contract['conductor_unions']:
        conductors.extend(row['disjoint_boxes_um'])
        regions.append(dict(id=row['id'],material=row['material'],primitive_ids=row['primitive_ids'],boxes=row['disjoint_boxes_um']))
    backgrounds=[]
    for row in contract['background_primitives']:
        backgrounds.append(row['bounds_um'])
        parts=subtract_boxes([row['bounds_um']],conductors,checkpoint=checkpoint)
        regions.append(dict(id=row['id'],material=row['material'],primitive_ids=[row['id']],boxes=parts))
    vacuum=subtract_boxes([scene['domain']['bounds_um']],backgrounds+conductors,checkpoint=checkpoint)
    regions.append(dict(id='domain_vacuum',material=contract['domain_vacuum_remainder'],primitive_ids=[],boxes=vacuum))
    points=[];strata=[];masked=[];incomplete=[]
    def append(point,labels,owner):
        if len(points)>=maximum_points:raise MemoryError('Prospective complete field point count exceeds cap')
        if checkpoint:checkpoint()
        box=_cube(point,radius)
        _require(not any(_overlap(box,m) for m in masks),'Probe cube entered original compact mask')
        _require(_covers(_cube(point,clearance),owner['boxes']),'Probe clearance not covered by one material region')
        record=dict(id='probe:%05d'%len(points),point_um=point,point_m=[x*1e-6 for x in point],
            support_box_um=box,weight_m3=(2*radius*1e-6)**3,region_id=owner['id'],material=owner['material'],
            labels=labels,one_sided_material_trace=True)
        points.append(record);return record['id']
    for owner in regions:
        visible=subtract_boxes(owner['boxes'],masks,checkpoint=checkpoint)
        if not visible:
            masked.append(dict(region_id=owner['id'],reason='Entire region inside original compact display masks'));continue
        for slab in rules['regions']:
            pieces=[]
            for box in visible:
                b=list(box);b[0]=max(b[0],slab['x_bounds_um'][0]);b[3]=min(b[3],slab['x_bounds_um'][1])
                if b[0]<b[3]:pieces.append(b)
            if not pieces:continue
            name=owner['id']+'/'+slab['id'];selected=select_three(pieces,clearance,sheets)
            ids=[append(p,['material:'+str(owner['material']['role']),'region:'+slab['id'],'stratum:'+name],owner) for p,_ in selected]
            strata.append(dict(id=name,region_id=owner['id'],primitive_ids=owner['primitive_ids'],probe_ids=ids,complete=len(ids)==3))
            if len(ids)!=3:incomplete.append(dict(id=name,reason='Insufficient fixed-rule smooth separated candidates'))
    accesses=[]
    for name,cap in descriptor['unique_caps'].items():
        center=[sum(p[i] for p in cap['corners_um'])/4 for i in range(3)];axis=cap['normal_axis'];sign=cap['normal_sign']
        for side,multiplier in (('conductor',-1),('opposite',1)):
            point=list(center);point[axis]+=multiplier*sign*2*clearance;box=_cube(point,clearance)
            identity=name+'/'+side
            if any(_overlap(box,m) for m in masks):
                accesses.append(dict(id=identity,status='masked_by_original_compact_interior',probe_id=None));continue
            owners=[r for r in regions if _covers(box,r['boxes'])]
            if len(owners)!=1 or any(_near_sheet(point,s,clearance) for s in sheets):
                accesses.append(dict(id=identity,status='pending_material_or_source_clearance',probe_id=None));continue
            owner=owners[0];identity_point=append(point,['access:'+name,'side:'+side],owner)
            accesses.append(dict(id=identity,status='sampled',probe_id=identity_point,conditional_cap_object=cap['object_id']))
    for p in points:_require(math.isfinite(p['weight_m3']) and p['weight_m3']>0,'Positive representable SI probe weight')
    source_ids=[p['id'] for p in descriptor['ports']]
    _require(len(source_ids)==16 and len(set(source_ids))==16,'All original16current source coordinates required')
    # Data-only sizes:17states (16actual1Acolumns plus actual coupled drive),
    # three complex components for each E/H,8-byte scalars; no hidden copies.
    count=len(points);raw_arrays=count*6*2*8*17;point_bytes=count*3*8;weights_bytes=count*8
    envelope=scene['cell_envelope_um'];area=(envelope[2]-envelope[0])*(envelope[3]-envelope[1])*1e-12
    _require(area>0 and math.isfinite(area),'Actual design-envelope reporting area required')
    constants=contract['constants'];eta=math.sqrt(constants['mu_0_H_m']/constants['epsilon_0_F_m'])
    floors=dict(reporting_area_m2=area,reporting_vacuum_impedance_ohm=eta,
        amplitude_floor_fraction=1e-6,current_basis_RMS_A=1.,
        current_basis_E_floor_V_m=1e-6*eta/math.sqrt(area),current_basis_H_floor_A_m=1e-6/math.sqrt(area),
        external_coupled_input_W=.001,external_coupled_E_floor_V_m=1e-6*math.sqrt(eta*.001/area),
        external_coupled_H_floor_A_m=1e-6*math.sqrt(.001/(eta*area)),
        reporting_scales_are_not_actual_accepted_power=True,internal_load_added=False)
    return dict(schema=SCHEMA,candidate_id=scene['candidate_id'],conditional_member=descriptor['member'],
        policy=rules,original_compact_masks=deepcopy(descriptor['display_masks']),source_ids=source_ids,
        source_normalization='16 signed1A RMS current coordinates; no internal reference loads',
        actual_coupled_excitation_pending=True,points=points,strata=strata,fully_masked_regions=masked,
        incomplete_strata=incomplete,access_observations=accesses,point_count=count,
        expected_source_cases=17,raw_complex_EH_bytes=raw_arrays,coordinate_bytes=point_bytes,weight_bytes=weights_bytes,
        expected_scalar_export_files=17*12,conservative_ascii_export_bytes=17*12*(count*128+256),
        smooth_strata_coverage_complete=not incomplete,all_access_sides_sampled=all(x['status']=='sampled' for x in accesses),
        prospective_denominator_floors=floors,
        geometry_only=True,field_arrays_consumed=False,native_execution=False,physical_admission=False,
        claim='Conditional candidate-bound smooth samples; no whole-volume field integral or compact-interior field claim')
