"""Canonical source-backed child geometry shared by viewer and PNGF compiler.

This is a distinct design: the old full core and old routed candidate are never
silently substituted. Numerical qualification is separate from construction.
"""
from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
from metaclaw_core import yaml_io
from .partition import compact_devices, external_fixtures, EM_PORT_NODES, REVISION as PARTITION_REVISION
from .routing import complete_routes, conductor_dc_branches

SOURCE_REVISION='ihp-sg13g2-access-child-20260921-v1'
REVISION='ihp-sg13g2-access-child-20260921-v3'
SEARCH_REVISION='ihp-sg13g2-access-nine-layouts-20260921-v1'
ASSETS=Path(__file__).with_name('assets')
SEARCH_SPACE=[
    dict(id='base_width_um',object_id='BASE_ACCESS',kind='width',unit='um',minimum=.24,maximum=1.,step=.38,initial=.24),
    dict(id='collector_width_um',object_id='COLLECTOR_ACCESS',kind='width',unit='um',minimum=.44,maximum=1.,step=.28,initial=.44),
]
PDK_RULE_EVIDENCE='IHP sg13g2_tech.json grid=0.005um; M1_a=0.16um minimum width; finite nine-layout search uses PDK-grid-aligned widths'


def validate_parameters(parameters=None):
    parameters={} if parameters is None else parameters
    if not isinstance(parameters,dict) or set(parameters)-{p['id'] for p in SEARCH_SPACE}:
        raise ValueError('Unknown access geometry parameter')
    result={}
    for row in SEARCH_SPACE:
        x=parameters.get(row['id'],row['initial'])
        if type(x) not in (int,float) or not math.isfinite(x) or not row['minimum']<=x<=row['maximum']:
            raise ValueError('Access width outside admitted geometric bounds')
        tick=(x-row['minimum'])/row['step']
        if not math.isclose(tick,round(tick),abs_tol=1e-8):
            raise ValueError('Access width is off the admitted PDK-derived grid')
        result[row['id']]=round(float(x),9)
    return result


@lru_cache(maxsize=1)
def _asset():
    value=yaml_io.read_yaml(ASSETS/'seed-layout.yaml')
    if value.get('source',{}).get('revision_id')!=SOURCE_REVISION:
        raise ValueError('Actual child seed source revision differs')
    return value


def _rectangle(identifier,layer,start,stop,width,net):
    if start[0]!=stop[0] and start[1]!=stop[1]:raise ValueError('Only Manhattan access segments admitted')
    if start==stop:raise ValueError('Empty physical conductor')
    # End faces stay fixed: contact overlap is supplied explicitly by endpoints.
    if start[1]==stop[1]:
        x0,x1=sorted((start[0],stop[0]));y0=start[1]-width/2;y1=y0+width
    else:
        y0,y1=sorted((start[1],stop[1]));x0=start[0]-width/2;x1=x0+width
    return dict(id=identifier,source_object_id=identifier,source_kind='boundary',layer_id=f'gds:{layer}:0',
        outer_um=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],holes_um=[],cell_path='rfic_access_child',
        instance_id=None,net_id=net,mapping='provisional',physical_representation='new_pdk_layout',
        passive_em='not_extracted',ownership='em',route_start_um=list(start),route_stop_um=list(stop),route_width_um=width)


def compile_candidate(parameters=None):
    p=validate_parameters(parameters);layout=deepcopy(_asset())
    routes,stacks,port_positions,reference_position=complete_routes(layout,p,_rectangle)
    layout['flattened_shapes'].extend(routes)
    layout['parameters']=p
    layout['parameter_bounds']={r['id']:dict(min=r['minimum'],max=r['maximum'],unit='um',label=r['id'],default=r['initial']) for r in SEARCH_SPACE}
    points=[point for shape in layout['flattened_shapes'] for point in shape['outer_um']]
    layout['bounds_um']=[min(v[0] for v in points),min(v[1] for v in points),max(v[0] for v in points),max(v[1] for v in points)]
    layout['variant']=dict(kind='new_pdk_layout',description='Distinct actual source transistor, PDK passives, complete explicit matching interconnect and editable physical access',target='Access co-design construction; no RF qualification yet')
    layout['coverage']=dict(scope='Distinct reduced source-backed child with every inter-device conductor explicitly constructed',
        passive_em='not_extracted',evidence='source_and_scoped_native_DRC',drc='scoped_PDK_DRC_passed',lvs='blocked_shared_substrate_partition',
        connectivity='pending_geometric_contact_check',compact_model_boundary='qualification_pending',
        drc_evidence='tmp/rfic-inverse/pdk-drc-03/result.yaml',
        drc_scope='FEOL/BEOL/offgrid/angle/main+extra; density/full-die finishing excluded',
        missing_physical_structures=['External fixed96pH fixture and package excluded from die fields'])
    # The retained official report covers only these exact v3 seed widths.
    # Parameter bounds and a shared generator revision do not transfer DRC.
    seed_drc=(REVISION=='ihp-sg13g2-access-child-20260921-v3'
              and p=={'base_width_um':.24,'collector_width_um':.44})
    recovery_lvs=(REVISION=='ihp-sg13g2-access-child-20260921-v3' and
        p in ({'base_width_um':.24,'collector_width_um':.44},{'base_width_um':.62,'collector_width_um':.44}))
    if not seed_drc:
        layout['coverage'].update(evidence='source_construction_only',
            drc='not_checked_for_candidate',drc_evidence=None)
    layers={row['id']:row for row in layout['layers']}
    # No material dimensions are invented for compact-model interiors.
    conductors=[]
    for shape in layout['flattened_shapes']:
        if shape.get('ownership')!='em':continue
        layer=layers.get(shape['layer_id'])
        if not layer or layer.get('role') not in ('conductor','via'):continue
        if any(layer.get(key) is None for key in ('z_min_um','thickness_um','conductivity_S_m')):
            raise ValueError('EM-owned physical conductor lacks actual stack material')
        conductors.append(dict(object_id=shape['id'],layer_id=shape['layer_id'],outer_um=deepcopy(shape['outer_um']),
            holes_um=deepcopy(shape['holes_um']),z_min_um=layer['z_min_um'],thickness_um=layer['thickness_um'],
            conductivity_S_m=layer['conductivity_S_m'],relative_permittivity=1.,net_id=shape.get('net_id')))
    ports=[]
    for name in EM_PORT_NODES:
        layer_number,point=port_positions[name];layer=layers[f'gds:{layer_number}:0']
        ports.append(dict(id=name,position_um=[*point,layer['z_min_um']+layer['thickness_um']/2],
            layer_id=layer['id'],reference='0',normalization='total_current_into_network',voltage='V(signal)-V(reference)'))
    ln,point=reference_position;layer=layers[f'gds:{ln}:0']
    reference=dict(id='0',position_um=[*point,layer['z_min_um']+layer['thickness_um']/2],object_id='EXTERNAL_RETURN')
    layout['em_ports']=deepcopy(ports);layout['external_contacts']=[reference]
    layout['routes']=deepcopy(routes)
    branches=conductor_dc_branches(routes,stacks,port_positions,reference_position,layers)
    return dict(schema='metahz.rfic-inverse-geometry/1',revision=REVISION,search_revision=SEARCH_REVISION,parameters=p,search_space=deepcopy(SEARCH_SPACE),
        layout=layout,dc_branches=branches,ports=ports,reference=reference,
        numerical_geometry=dict(schema='metahz.rfic-physical-conductors/1',units='um',conductors=conductors,
            stack=deepcopy(layout['technology']),coverage=deepcopy(layout['coverage'])),
        partition=dict(revision=PARTITION_REVISION,devices=compact_devices(),external_fixtures=external_fixtures()),
        qualification=dict(ready=False,reason='P2 blocked: PDK compact BN has no source-defined de-embedding plane/volume for the shared conductive substrate and parallel capacitor guard-ring contacts. '+
            ('Strict official scoped LVS passed this exact parameter case; retained recovery/lvs-02 source-input and intent receipts establish connectivity only. ' if recovery_lvs else 'This edited candidate has no strict scoped LVS result. ')+
            ('Conditional metal/via DC local refinement and native bias passed this exact case; the provisional compact-bulk fixture is not physical qualification. ' if recovery_lvs else 'This edited candidate has no qualified candidate-bound DC refinement result. ')+
            'RF terminal-flux normalization remains a separate required gate. '+
            ('Scoped PDK DRC v3 passed.' if seed_drc else 'This edited candidate has no scoped PDK DRC result.')),
        rule_evidence=PDK_RULE_EVIDENCE)


def resolve_seed():
    return compile_candidate()


def is_geometry_noop(previous,candidate):
    """Compare actual geometry; do not infer changed physics from a new ID."""
    return previous['numerical_geometry']['conductors']==candidate['numerical_geometry']['conductors']


def export_gds(geometry,destination,*,reference_label='0'):
    """Export the exact resolved physical polygons for independent PDK checks."""
    import gdstk
    if reference_label not in ('0','VSS'):
        raise ValueError('Only explicit identity or LVS numeric-net parser alias admitted')
    path=Path(destination)
    if path.exists():raise FileExistsError('Candidate physical GDS destination already exists')
    library=gdstk.Library(unit=1e-6,precision=1e-9)
    cell=library.new_cell('rfic_inverse_resolved')
    for shape in geometry['layout']['flattened_shapes']:
        _,layer,datatype=shape['layer_id'].split(':')
        polygon=gdstk.Polygon(shape['outer_um'],layer=int(layer),datatype=int(datatype))
        if shape['holes_um']:
            pieces=gdstk.boolean(polygon,[gdstk.Polygon(h) for h in shape['holes_um']],'not',precision=.001,layer=int(layer),datatype=int(datatype))
        else:pieces=[polygon]
        cell.add(*pieces)
    for label in geometry['layout']['labels']:
        cell.add(gdstk.Label(label['text'],label['origin_um'],layer=label['gds_layer'],texttype=label['texttype']))
    for port in geometry['ports']:
        if port['id'] in ('RF_IN','MATCH_BIAS','COLLECTOR_EXT'):
            cell.add(gdstk.Label(port['id'],port['position_um'][:2],layer=int(port['layer_id'].split(':')[1]),texttype=25))
    cell.add(gdstk.Label(reference_label,geometry['reference']['position_um'][:2],layer=10,texttype=25))
    path.parent.mkdir(parents=True,exist_ok=True);library.write_gds(path)
    return str(path)
