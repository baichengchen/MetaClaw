"""Explicit Manhattan inter-device wiring for the distinct physical child.

All transition polygons come from unchanged source-generated PDK stack cells.
Spatially separate compact pins are separate electrical cuts until these wires
connect them. Construction does not establish DRC/LVS or RF qualification.
"""
from copy import deepcopy
import math


def complete_routes(layout,parameters,rectangle):
    # Put the resistor clear of the capacitor Metal1 guard ring.
    delta=[9.,13.]
    instance=next(i for i in layout['instances'] if i['circuit_instance_id']=='R1')
    for shape in layout['flattened_shapes']:
        if shape['instance_id']==instance['id']:
            for ring in [shape['outer_um']]+shape['holes_um']:
                for p in ring:p[0]+=delta[0];p[1]+=delta[1]
    for pin in layout['physical_pins']:
        if pin['device_id']=='R1':
            for p in pin['polygon_um']:p[0]+=delta[0];p[1]+=delta[1]
            pin['bounds_um']=[v+delta[i%2] for i,v in enumerate(pin['bounds_um'])]
            pin['center_um']=[v+d for v,d in zip(pin['center_um'],delta)]
    for label in layout['labels']:
        if label['id'].startswith(instance['cell_path']+'/'):
            label['origin_um']=[v+d for v,d in zip(label['origin_um'],delta)]
    for cell in layout['cells']:
        for ref in cell['references']:
            if ref['cell_id']==instance['cell_id']:
                ref['origin_um']=[v+d for v,d in zip(ref['origin_um'],delta)]
    layout['device_placements_um']['R1']=[-53.,-42.]
    pins={p['node']:p for p in layout['physical_pins']}
    cuts={}
    for node,pin in pins.items():
        x0,y0,x1,y1=pin['bounds_um'];x,y=pin['center_um']
        if node in ('B','CQ_PLUS','C13_PLUS'):x=x0
        elif node in ('C','CQ_MINUS','C13_MINUS'):x=x1
        elif node=='R1_MINUS':y=y1
        else:y=y0
        cuts[node]=[round(x,9),round(y,9)]
        if node=='E':cuts[node][0]=-42.435
        pin['em_cut_um']=list(cuts[node]);pin['cut_evidence']='Outer source-generated pin face in the explicit external access direction'
    routes=[];stacks=[]
    def wire(id,layer,net,points,width):
        for q,(a,b) in enumerate(zip(points,points[1:])):
            if a!=b:routes.append(rectangle(id if len(points)==2 else id+'_'+str(q),layer,a,b,width,net))
        if layer==126:
            # Full square miter preserves the PDK minimum width through bends.
            # This is a real junction volume, not another independent DC wire.
            for q,(a,p,b) in enumerate(zip(points,points[1:],points[2:])):
                if (a[0]==p[0])!=(p[0]==b[0]):
                    junction=rectangle(id+'_JUNCTION_'+str(q),layer,[p[0]-width/2,p[1]],[p[0]+width/2,p[1]],width,net)
                    junction.pop('route_start_um');junction.pop('route_stop_um');junction.pop('route_width_um')
                    junction['dc_representation']='Junction widening; uniform-prism branch approximation requires static-conduction qualification'
                    layout['flattened_shapes'].append(junction)
    def stack(id,anchor,net):
        cell=next(c for c in layout['cells'] if c['id']=='escape_Metal1_TopMetal2')
        emitted=[]
        for q,polygon in enumerate(cell['polygons']):
            shape=deepcopy(polygon)
            shape.update(id=f'{id}.polygon{q}',cell_path=id,instance_id=id,net_id=net,
                mapping='provisional',physical_representation='new_pdk_layout',passive_em='not_extracted',ownership='em')
            for ring in [shape['outer_um']]+shape['holes_um']:
                for p in ring:p[0]+=anchor[0];p[1]+=anchor[1]
            emitted.append(shape)
        layout['flattened_shapes'].extend(emitted)
        layout['instances'].append(dict(id=id,cell_path=id,cell_id=cell['id'],circuit_instance_id=None,
            correspondence='provisional',evidence=['Unchanged PDK via_stack all polygons retained'],
            coverage=dict(electrical_basis='passive_em',physical_representation='new_pdk_layout',correspondence='provisional',passive_em='not_extracted',evidence='source_only')))
        stacks.append(dict(id=id,anchor_um=anchor,net_id=net,shapes=emitted))
    # Exact protected Metal1 contact landings on actual source transistor pins.
    wire('BASE_CONTACT',8,'BASE',[cuts['B'],[-44,-42.625]],.24)
    wire('BASE_ACCESS',8,'BASE',[[-49,-42.625],[-44,-42.625]],parameters['base_width_um'])
    wire('COLLECTOR_CONTACT',8,'COLLECTOR',[cuts['C'],[-40.75,-42.625]],.44)
    wire('COLLECTOR_ACCESS',8,'COLLECTOR',[[-40.75,-42.625],[-35.75,-42.625]],parameters['collector_width_um'])
    wire('COLLECTOR_FIXTURE',8,'COLLECTOR',[[-35.75,-42.625],[-30,-42.625]],.44)
    # MATCH junction has one real stack joining M1, M5 and TopMetal1.
    match=[-53.,-35.];stack('MATCH_STACK',match,'MATCH')
    wire('CQ_MATCH',126,'MATCH',[cuts['CQ_PLUS'],[-101.,-43.5],[-101.,-35.],match],1.7)
    wire('C13_MATCH',67,'MATCH',[cuts['C13_MINUS'],[-56.5,-42.9],[-56.5,-35.],match],1.)
    wire('R1_MATCH',8,'MATCH',[cuts['R1_MINUS'],[-52.75,-35.],match],.46)
    wire('MATCH_BIAS_CONTACT',8,'MATCH',[match,[-53.,-30.]],.46)
    # The BASE escape stays outside both capacitor interiors and guard rings.
    base=[-52.75,-57.];stack('BASE_STACK',base,'BASE')
    wire('C13_BASE',126,'BASE',[cuts['C13_PLUS'],[-80.2,-42.9],[-80.2,-57.],base],1.7)
    wire('R1_BASE',8,'BASE',[base,cuts['R1_PLUS']],.46)
    wire('BASE_LINK',8,'BASE',[cuts['R1_PLUS'],[-50.75,-42.41],[-50.75,-42.625],[-49.,-42.625]],.46)
    wire('RF_INPUT_CONTACT',67,'RF_IN',[cuts['CQ_MINUS'],[-78.5,-43.5],[-78.5,-66.]],1.)
    # Each guard-ring cut has a real M1 branch before sharing the return.
    for node in ('CQ_TIE','C13_TIE'):
        p=cuts[node];wire(node+'_RETURN',8,'RETURN',[p,[p[0],-60.]],.5)
    wire('GUARD_RETURN',8,'RETURN',[[pins['CQ_TIE']['center_um'][0],-60.],[-48.,-60.]],.5)
    wire('TAP_RETURN',8,'RETURN',[cuts['TAP'],[-48.,-60.]],.5)
    wire('EMITTER_RETURN',10,'RETURN',[cuts['E'],[-42.435,-59.]],1.)
    wire('TAP_SHARED_RETURN',10,'RETURN',[[-48.,-59.],[-42.435,-59.]],.5)
    wire('EXTERNAL_RETURN',10,'RETURN',[[-42.435,-59.],[-42.435,-64.]],1.)
    # Original actual generated M1-to-M2 stack at TAP is retained, not replaced.
    tap=[s for s in layout['flattened_shapes'] if s.get('ownership')=='em' and 'TAP_Via1' in s['cell_path']]
    for s in tap:s['net_id']='RETURN'
    stacks.append(dict(id='TAP_STACK',anchor_um=[-48.,-59.],net_id='RETURN',shapes=tap))
    port_positions={p['node']:(p['layer'],cuts[p['node']]) for p in layout['physical_pins']}
    port_positions.update(RF_IN=(67,[-78.5,-66.]),MATCH_BIAS=(8,[-53.,-30.]),COLLECTOR_EXT=(8,[-30.,-42.625]))
    reference=(10,[-42.435,-64.])
    return routes,stacks,port_positions,reference


def conductor_dc_branches(routes,stacks,ports,reference,layers):
    """Split uniform-prism paths at every real geometric junction.

    This retains shared branches. Contact spreading and RF behavior are not
    inferred; independent static-conduction/mesh qualification remains needed.
    """
    def key(layer,p):return (int(layer),round(p[0],8),round(p[1],8))
    named={key(layer,p):name for name,(layer,p) in ports.items()}
    named[key(*reference)]='0'
    node_names={}
    def node(k):
        if k in named:return named[k]
        if k not in node_names:node_names[k]='WIRE_'+str(len(node_names))
        return node_names[k]
    def on_segment(p,a,b):
        return (abs((b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]))<1e-8
                and min(a[0],b[0])-1e-8<=p[0]<=max(a[0],b[0])+1e-8 and min(a[1],b[1])-1e-8<=p[1]<=max(a[1],b[1])+1e-8)
    branches=[]
    endpoints=[]
    for r in routes:
        layer=int(r['layer_id'].split(':')[1]);endpoints.extend((layer,p) for p in (r['route_start_um'],r['route_stop_um']))
    for stack in stacks:
        endpoints.extend((int(s['layer_id'].split(':')[1]),stack['anchor_um']) for s in stack['shapes'] if layers[s['layer_id']]['role']=='conductor')
    for r in routes:
        layer=layers[r['layer_id']];a=r['route_start_um'];b=r['route_stop_um'];ln=layer['gds_layer']
        points={key(ln,p) for q,p in endpoints if q==ln and on_segment(p,a,b)}
        ordered=sorted(points,key=lambda p:math.dist(p[1:],a))
        for q,(p1,p2) in enumerate(zip(ordered,ordered[1:])):
            length=math.dist(p1[1:],p2[1:])*1e-6
            if length<1e-15:continue
            value=length/(layer['conductivity_S_m']*r['route_width_um']*layer['thickness_um']*1e-12)
            branches.append(dict(id='R_'+r['id']+'_'+str(q),kind='R',p=node(p1),n=node(p2),value=value,object_ids=[r['id']],method='uniform_prism_sigma_length_area'))
    for stack in stacks:
        by_layer={}
        for shape in stack['shapes']:
            layer=layers[shape['layer_id']]
            if layer['role']=='via':by_layer.setdefault(shape['layer_id'],[]).append(shape)
        metals=sorted({s['layer_id'] for s in stack['shapes'] if layers[s['layer_id']]['role']=='conductor'},key=lambda k:layers[k]['z_min_um'])
        for identifier,shapes in by_layer.items():
            layer=layers[identifier];bottom=layer['z_min_um'];top=bottom+layer['thickness_um']
            low=next(k for k in metals if abs(layers[k]['z_min_um']+layers[k]['thickness_um']-bottom)<1e-7)
            high=next(k for k in metals if abs(layers[k]['z_min_um']-top)<1e-7)
            area=0
            for s in shapes:
                ring=s['outer_um'];area+=abs(sum(x*y2-x2*y for (x,y),(x2,y2) in zip(ring,ring[1:]+ring[:1]))/2)*1e-12
            value=layer['thickness_um']*1e-6/(layer['conductivity_S_m']*area)
            branches.append(dict(id='R_'+stack['id']+'_'+identifier.replace(':','_'),kind='R',
                p=node(key(layers[low]['gds_layer'],stack['anchor_um'])),n=node(key(layers[high]['gds_layer'],stack['anchor_um'])),
                value=value,object_ids=[s['id'] for s in shapes],method='uniform_prism_sigma_length_area'))
    return branches
