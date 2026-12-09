"""Explicit geometric grading at unchanged physical DC electrode planes.

This selects coordinates only. It cannot change a body, material, boundary,
electrode, cell cap, solver or acceptance threshold. Default historical meshes
do not use it. Exact planes are always retained, including narrow layers.
"""
import math
from bisect import bisect_left,insort
import numpy as np

SCHEMA='metahz.dc-electrode-grading/1'
SEPARATED_SCHEMA='metahz.dc-electrode-grading/2'


def validate_policy(policy,max_step_um):
    required={'schema','minimum_step_um','growth_ratio','transition_extent_um','anchors'}
    if not isinstance(policy,dict):raise ValueError('Explicit closed electrode-grading coordinate policy required')
    if policy.get('schema')==SEPARATED_SCHEMA:required.add('minimum_generated_spacing_fraction')
    if set(policy)!=required or policy['schema'] not in (SCHEMA,SEPARATED_SCHEMA) or policy['anchors']!='all_electrode_face_planes':
        raise ValueError('Explicit closed electrode-grading coordinate policy required')
    if policy['schema']==SEPARATED_SCHEMA and (type(policy['minimum_generated_spacing_fraction']) not in (int,float)
            or policy['minimum_generated_spacing_fraction']!=.5):
        raise ValueError('Reviewed generated-plane separation must be exactly h/2')
    h,g,r=[policy[k] for k in ('minimum_step_um','growth_ratio','transition_extent_um')]
    if (any(type(v) not in (int,float) or not math.isfinite(v) for v in (h,g,r,max_step_um))
            or not 1e-6<=h<=max_step_um or not 1<g<=1.5 or not h<r<=1e6):
        raise ValueError('Bounded positive grading step/extent and growth in (1,1.5] required')
    return h,g,r


def graded_axes(boxes,electrodes,max_step_um,policy):
    """Independent axis grading, anchored to every actual electrode face plane.

    Ring widths are h,h*g,h*g**2,... within a fixed physical transition extent.
    Overlapping rings are unioned without moving or dropping any physical face.
    Remaining gaps are split to the declared global maximum. Families with
    halved h are consistently refined but not promised to be strictly nested.
    """
    h,g,extent=validate_policy(policy,max_step_um)
    result=[]
    for axis in range(3):
        physical={round(float(b[q]),9) for b in boxes for q in (axis,axis+3)}
        if len(physical)<2 or not all(math.isfinite(v) for v in physical):
            raise ValueError('Finite nonempty physical volume bounds required')
        low,high=min(physical),max(physical)
        anchors={round(float(b[q]),9) for row in electrodes for b in row['boxes_um']
                 for q in (axis,axis+3) if low<=b[q]<=high}
        if not all(math.isfinite(v) for v in anchors):raise ValueError('Finite physical electrode planes required')
        protected=physical|anchors;values=set(protected)
        distance=0.;width=h;offsets=[]
        for unused in range(10000):
            distance=min(extent,distance+width);offsets.append(distance)
            if distance==extent:break
            width*=g
        else:raise ValueError('Grading ring count exceeds finite policy')
        for anchor in anchors:
            for distance in offsets:
                for sign in (-1,1):
                    v=round(anchor+sign*distance,9)
                    if low<v<high:values.add(v)
        if policy['schema']==SEPARATED_SCHEMA:
            # Protected source faces always win. Visit generated planes by
            # their distance to the closest protected face, then coordinate.
            # Only redundant numerical planes are discarded. This deterministic
            # construction has no dependence on the solution or a result gate.
            ordered=sorted(protected)
            proposals=sorted(values-protected,key=lambda x:(min(abs(x-p) for p in protected),x))
            separation=h*.5
            for value in proposals:
                index=bisect_left(ordered,value)
                distance=min(value-ordered[index-1] if index else math.inf,
                             ordered[index]-value if index<len(ordered) else math.inf)
                if distance>=separation-1e-9:insort(ordered,value)
        else:ordered=sorted(values)
        out=[ordered[0]]
        for a,b in zip(ordered,ordered[1:]):
            out.extend(np.linspace(a,b,max(1,math.ceil((b-a)/max_step_um))+1)[1:])
        out=np.asarray(out)
        if not np.isfinite(out).all() or np.any(np.diff(out)<=0):raise ValueError('Invalid graded physical coordinates')
        result.append(out)
    return result
