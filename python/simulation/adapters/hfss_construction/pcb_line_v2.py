"""Closed orthogonal PCB aperture/exterior successor; v1 remains immutable.

This module describes source geometry and admission metadata, never EM numerics.
All five physical pairs are explicit; creating a source never launches a study.
"""
from copy import deepcopy

base = globals().get('_pcb_v1')
if base is None:
    from . import pcb_line_contract as base

PROFILE = 'finite_copper_pcb_line_v2'
SCHEMA = 'metaclaw.pcb-line-source/2'
PAIRS = ((1.,8.),(1.5,8.),(2.,8.),(2.,4.),(2.,6.))
LEVELS = ('mesh0','mesh1','mesh2','ports_coarse','ports_fine')
DIRECT_HZ = base.DIRECT_HZ
MATERIALS = base.MATERIALS
GATES = dict(base.GATES, aperture_s_operator=.001, exterior_s_operator=.001,
    complex_y_operator=.001, y_characteristic_s=.02, loss_quadrature=.01)
require = base.require
values_equal = base.values_equal


def case_id(aperture, exterior, level='mesh0'):
    require(type(aperture) in (int,float) and type(exterior) in (int,float)
        and (aperture,exterior) in PAIRS and level in LEVELS, 'closed v2 pair/level required')
    return 'a'+str(aperture).replace('.0','').replace('.','p')+'_e'+str(exterior).replace('.0','')+'_'+level


CASES = tuple(case_id(a,e,l) for a,e in PAIRS for l in LEVELS)


def declaration(case=CASES[0]):
    matches=[(a,e,l)for a,e in PAIRS for l in LEVELS if case_id(a,e,l)==case]
    require(type(case) is str and len(matches)==1,'unsupported v2 source case')
    a,e,level=matches[0]
    d=base.declaration(level)
    d.update(schema=SCHEMA,profile=PROFILE,case=case,level=level,
        aperture_scale=a,exterior_scale=e,use_abc_on_port=True,
        gates=deepcopy(GATES),quadrature_counts=[64,128,256,512],
        sensitivity_roster=[case_id(x,y,level)for x,y in PAIRS],
        observation_storage=dict(schema='metaclaw.pcb3d-storage-policy/2',raw_export_bytes=4*1024**3,
            whole_case_bytes=8*1024**3,maximum_files=4096,native_reserve_bytes=4*1024**3,native_reserve_files=1500),
        passive_baths=dict(temperature_k=base.DUT['ambient_k'],psd_convention='classical-two-sided-per-Hz',
            baths=['copper','substrate','radiation'],distributed_electrothermal=False),
        physical_qualified=False,native_execution_authorized=False)
    return d


def transverse_bounds(scale):
    return [-3.048*scale,-.035-3.048*(scale-1.),3.048*scale,3.048*scale]


def body_bounds(spec):
    bounds=base.body_bounds(base.declaration('mesh0'))
    y0,z0,y1,z1=transverse_bounds(spec['exterior_scale'])
    bounds['air']=[-1.524,y0,z0,1.524,y1,z1]
    return bounds


def aperture_bounds(spec, x):
    y0,z0,y1,z1=transverse_bounds(spec['aperture_scale'])
    return [x,y0,z0,x,y1,z1]


def source(case=CASES[0]):
    d=declaration(case)
    value=base.source('air_control')
    value['metadata'].update(id='pcb_line_v2_'+case,pcb_line=d,
        created_at='2026-11-05T21:15:58.000+00:00')
    frames={f['id']:f for f in value['frames']}
    bounds=body_bounds(d);a=bounds['air']
    for n in value['nodes']:
        name=n['id'];g=n['geometry'];normal=g['parameters'].get('normal')
        if name in bounds:b=bounds[name]
        elif name in ('port_in','port_out'):b=aperture_bounds(d,-1.524 if name=='port_in' else 1.524)
        else:
            axis=0 if name.startswith('radiation_x')else 1 if name.startswith('radiation_y')else 2
            lo,hi=list(a[:3]),list(a[3:])
            lo[axis]=hi[axis]=a[axis] if name.endswith(('neg','bottom')) else a[axis+3]
            b=lo+hi
        frames[n['frame']]['transform']['translation']=[(x+y)/2 for x,y in zip(b[:3],b[3:])]
        size=[y-x for x,y in zip(b[:3],b[3:])]
        g['parameters']['size']=size if normal is None else [size[i]for i in {'x':(1,2),'y':(2,0),'z':(0,1)}[normal]]
    study=value['studies'][0]
    study['mesh']['local_refinements']=[] if d['modes']==3 else [dict(id='mesh_'+n,target=n,
        max_cell_size=dict(value=d['mesh_length_mm'],unit='mm'),inside_selection=False)for n in ('signal','ground','substrate')]
    study['solver_hints']['pcb_v2_case']=case
    if d['modes']==3:
        study['sweeps']=[]
        study['outputs']=deepcopy(base.source(d['level'])['studies'][0]['outputs'])
    return value


def validate(simir):
    try:
        d=simir['metadata']['pcb_line']
        require(values_equal(source(d['case']),simir),'source differs from exact v2 fixture')
        return deepcopy(d)
    except (KeyError,TypeError) as error:
        raise ValueError('PCB v2: complete authenticated source required')from error


def setup_properties(study):
    matches=[source(c)for c in CASES if source(c)['studies'][0]==study]
    require(len(matches)==1 and values_equal(matches[0]['studies'][0],study),'exact v2 setup source required')
    d=matches[0]['metadata']['pcb_line']
    props=dict(Frequency='14.01GHz',BasisOrder=1,PortAccuracy=.025,UseABCOnPort=True,
        SaveAnyFields=True,SaveRadFieldsOnly=False)
    if d['modes']==3:
        native=globals().get('_pcb_ports_contract')
        if native is None:
            from metaclaw_core import native_ports_only as native
        props.update(native.properties(),SetPortMinMaxTri=True,
            PortMinTri=d['port_min_triangles'],PortMaxTri=d['port_max_triangles'])
    else:
        props.update(MaximumPasses=12,MinimumPasses=2,MinimumConvergedPasses=2,
            PercentRefinement=20,MaxDeltaS=1e-4)
    return dict(valid=True,present=True,props=props,pcb_line_case=d['case'],
        minimum_passes=0 if d['modes']==3 else 2,minimum_converged_passes=2,
        maximum_passes=12,max_delta_s=1e-4,ports_only=d['modes']==3)
