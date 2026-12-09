"""Closed recovery of two Terminal ports on their already declared source sheets."""
from copy import deepcopy
import math

SCHEMA='metaclaw.declared-terminal-sheet/1'
PROFILES={
    '8a969b74466d':('source_port','source_port_sheet','source_terminal_sheet','reference_terminal_sheet',17.0,
        [[0.0,0.0,-2.215],[0.5,0.0,-2.215]]),
    '143d56f63e74':('feed_port','feed_port_sheet','feed_signal_terminal_sheet','feed_reference_terminal_sheet',3.1,
        [[0.3,0.0,-0.4],[0.5,0.0,-0.4]])}


def require(ok,message):
    if not ok: raise ValueError('Declared Terminal sheet: '+message)


def prepare(simir,selected,*,backend):
    if selected is None:return None
    require(isinstance(selected,dict) and set(selected)=={'source_id'} and selected['source_id'] in PROFILES,
        'only two reviewed source identities may opt in')
    identity=selected['source_id'];name,target,signal,reference,freq,line=PROFILES[identity]
    require(simir['units']['length']=='mm' and backend.hfss_project_solution_type(simir)=='Terminal',
        'original mm Terminal solution required')
    excitations=simir.get('excitations',[])
    require(len(excitations)==1 and excitations[0]['id']==name and excitations[0]['kind']=='lumped_port'
        and excitations[0]['frequency']=={'unit':'GHz','value':freq},'original source excitation differs')
    frames={f['id']:f for f in simir['frames']}
    spec=backend.lumped_port_spec(excitations[0],simir,frames,'mm')
    require(spec and spec['target_node']==target and spec['signal_node']==signal and spec['reference_node']==reference
        and spec['integration_line']==line and spec['impedance']==50 and spec['renormalize'] is True
        and spec['deembed'] is False,'original source sheet, line or RF controls differ')
    nodes={n['id']:n for n in simir['nodes']}
    require(all(nodes[n]['geometry']['kind']=='plane' and nodes[n]['geometry']['parameters']['orientation']=='XY'
        for n in (target,signal,reference)),'original planar source/terminal geometry required')
    return {'schema':SCHEMA,'source_id':identity,'excitation':deepcopy(excitations[0]),'spec':deepcopy(spec),
        'target_node':target,'signal_node':signal,'reference_node':reference,'source_description_modified':False,
        'change':'use_declared_target_sheet_without_auto_generating_another_sheet'}


def verify(hfss,plan,names):
    require(plan['schema']==SCHEMA and hfss.solution_type=='Terminal','native Terminal solution changed')
    require(set(names)=={'target','signal','reference'},'explicit native source object names required')
    source=plan['spec']['integration_line'];geometry={}
    for role,name in names.items():
        obj=hfss.modeler[name];faces=list(obj.faces)
        require(str(obj.object_type).lower()=='sheet' and len(faces)==1,'source target and terminals must remain single sheets')
        bounds=[float(v) for v in obj.bounding_box]
        require(len(bounds)==6 and all(math.isfinite(v) for v in bounds),'native source sheet bounds missing')
        geometry[role]={'name':name,'face_id':int(faces[0].id),'bounds':bounds}
        points=source if role=='target' else [source[0 if role=='signal' else 1]]
        tol=max(1e-8,max(abs(v) for v in bounds)*1e-8)
        require(all(all(bounds[i]-tol<=point[i]<=bounds[i+3]+tol for i in range(3)) for point in points),
            'native sheet does not contain its original directed source endpoint')
    boundary_name=plan['excitation']['id']
    matches=[b for b in hfss.boundaries if b.name==boundary_name]
    require(len(matches)==1 and matches[0].type=='Lumped Port','one native source parent required')
    props=dict(matches[0].props)
    require(props.get('Faces')==[geometry['target']['face_id']]
        and props.get('ReferenceConductors')==[names['reference']]
        and props.get('IsWavePort') is False and props.get('DoDeembed') is False
        and props.get('RenormalizeAllTerminals') is True,'native parent targets another face/reference or changed RF controls')
    assignments=list(hfss.oboundary.GetBoundaryAssignment(boundary_name))
    require([int(x) for x in assignments]==[geometry['target']['face_id']], 'native boundary assignment differs from parent properties')
    terminals=[b for b in hfss.boundaries if b.type=='Terminal' and str(b.props.get('ParentBndID'))==boundary_name]
    require(len(terminals)==1,'exactly one source signal terminal required')
    # AEDT 2025.2 GetExcitations returns the signal terminal name with type
    # "Lumped Port". GetExcitationsOfType("Terminal") independently identifies
    # that same signal. Neither registry uses the parent modal :1 name.
    raw=list(hfss.oboundary.GetExcitations())
    require(len(raw)%2==0,'native excitation registry is malformed')
    registry=[{'name':str(raw[i]),'type':str(raw[i+1])} for i in range(0,len(raw),2)]
    terminal_names=[str(v) for v in hfss.oboundary.GetExcitationsOfType('Terminal')]
    require(terminal_names==[terminals[0].name]
        and registry==[{'name':terminals[0].name,'type':'Lumped Port'}],
        'native Terminal registry differs from the single original signal terminal')
    resistance=str(terminals[0].props.get('TerminalResistance','')).replace(' ','')
    require(resistance in ('50ohm','50.0ohm'),'native signal terminal impedance differs')
    return {'schema':SCHEMA,'verified':True,'geometry':geometry,'parent':boundary_name,'parent_properties':props,
        'terminal':terminals[0].name,'terminal_properties':dict(terminals[0].props),
        'native_registry':registry,'native_terminal_names':terminal_names,
        'declared_integration_line':deepcopy(source),'native_source_endpoints_contained':True,
        'terminal_direction_basis':'original named reference conductor; no native modal integration-line claim',
        'source_sheet_preserved':True,'solve_performed':False}


def apply(hfss,simir,backend,context,plan):
    spec=plan['spec'];objects=context['objects']
    names={role:backend.object_name(objects[plan[role+'_node']]) for role in ('target','signal','reference')}
    before=list(hfss.modeler.object_names)
    actual={'assignment':names['target'],'reference':[names['reference']],'create_port_sheet':False,
        'integration_line':deepcopy(spec['integration_line']),'impedance':spec['impedance'],
        'name':plan['excitation']['id'],'renormalize':spec['renormalize'],'deembed':spec['deembed']}
    diagnostic={'schema':SCHEMA,'plan':plan,'names':names,'native_call':deepcopy(actual)}
    try:
        port=hfss.lumped_port(**actual)
        require(port is not None and port is not False and port.name==actual['name'],'native source parent creation failed')
        diagnostic.update(native_registry=list(hfss.oboundary.GetExcitations()),
            native_terminal_names=list(hfss.oboundary.GetExcitationsOfType('Terminal')),
            native_boundaries=[{'name':b.name,'type':b.type,'props':dict(b.props)}for b in hfss.boundaries])
        require(list(hfss.modeler.object_names)==before,'declared-sheet port changed geometry inventory')
        proof=verify(hfss,plan,names)
        result=[{'excitation_id':actual['name'],'boundary_name':actual['name'],'boundary_type':'Lumped Port',
            'target_node':plan['target_node'],'signal_node':plan['signal_node'],'reference_node':plan['reference_node'],
            'assignment_name':names['target'],'assignment_object_id':int(hfss.modeler[names['target']].id),
            'assignment_face_id':proof['geometry']['target']['face_id'],'integration_line':deepcopy(spec['integration_line']),
            'impedance':float(spec['impedance']),'renormalize':spec['renormalize'],'deembed':spec['deembed'],
            'terminal_solution':True,'reference_assignment':names['reference'],'native_registry':proof['native_registry'],
            'native_props':proof['parent_properties'],'creation_returned':True,'readback_verified':True}]
        return result,{'plan':plan,'names':names,'calls':[{'actual':actual}],'native':proof,'model_inventory_unchanged':True}
    except Exception as error:
        diagnostic['error']=str(error)
        error.native_geometry_diagnostic=diagnostic
        raise
