"""Actual source pin extraction and explicit physical terminal/port metadata.

No nearest-shape match, unannotated contact inference, net-short assumption or
solver launch is permitted. Connectivity beyond the named pin stays unresolved.
"""
from __future__ import annotations
from copy import deepcopy
import importlib
from pathlib import Path
from . import process_stack


def _contact(layout,cell,polygon_um,gds_layer):
    import pya
    points=[pya.Point(round(x/layout.dbu),round(y/layout.dbu)) for x,y in polygon_um]
    pin=pya.Region(pya.Polygon(points))
    metal=pya.Region(cell.begin_shapes_rec(layout.layer(gds_layer,0)))
    if pin.is_empty() or not (pin-metal).is_empty():
        raise ValueError('Exact pin is not fully covered by its named drawing conductor')


def _record(name,layer,polygon,stack,*,source):
    physical=process_stack.layer_for_pin(stack,layer)
    xs=[p[0] for p in polygon];ys=[p[1] for p in polygon]
    anchor=[(min(xs)+max(xs))/2,(min(ys)+max(ys))/2]
    return {'terminal':name,'layer':layer,'gds_layer':physical['gds_layer'],'datatype':2,
        'physical_layer_id':physical['id'],'polygon_um':polygon,'anchor_um':anchor,
        'position_m':[v*1e-6 for v in anchor],
        'position_3d_m':[v*1e-6 for v in anchor]+[physical['z_min_m']+physical['thickness_m']/2],
        'conductor_z_min_m':physical['z_min_m'],'conductor_thickness_m':physical['thickness_m'],
        'stack_id':stack['stack_id'],'evidence':source,'contact_check':'pin_subset_of_named_drawing_conductor',
        'external_routing':'unresolved','is_wave_port':False,'reference_terminal_id':None,
        'voltage_reference':'unassigned; a device pin alone is not a signal-return wave port'}


def generate_pcell(layout,source,package,kind,identity,overrides,stack):
    """Unchanged generator plus its retained in-memory CNI Pin objects.

    Pinned CNI addPin only stores metadata; capacitor pins are absent from GDS.
    Access to _cellContexts/_layers is an explicit adapter to that pinned API.
    """
    from cni.tech import Tech
    from cni.dlo import PCellWrapper
    module=importlib.import_module(package+'.ihp.'+kind+'_code');impl=getattr(module,kind)()
    wrapper=PCellWrapper(impl,Tech.get('SG13_dev'),origPath=str(Path(source)/'ihp'/f'{kind}_code.py'))
    decl=wrapper.get_parameters();params={p.name:p.default for p in decl}
    if not set(overrides)<=set(params):raise ValueError('Unknown process geometry parameter')
    params.update(overrides);cell=layout.create_cell(identity)
    wrapper.produce(layout,[],[params[p.name] for p in decl],cell)
    context=impl._cellContexts.get(cell)
    if cell.bbox().empty() or context is None or not context.pins:raise ValueError('Generator emitted no pin-bearing physical cell')
    pins=[]
    for name,pin in sorted(context.pins.items()):
        box=pin.getBBox()
        if box is None or len(pin._layers)!=1:raise ValueError('Pin lacks an exact source layer and bounding box')
        layer=pin._layers[0];layer_name=layer.getLayerName();info=layout.get_info(layer.getLayerNumber())
        expected=stack['layer_purposes'].get(layer_name+'.'+layer.getPurposeName())
        if expected!=[info.layer,info.datatype]:raise ValueError('PCell pin layer differs from pinned official layer-purpose map')
        b=box.box;polygon=[[b.left,b.bottom],[b.right,b.bottom],[b.right,b.top],[b.left,b.top]]
        _contact(layout,cell,polygon,info.layer)
        pins.append(_record(name,layer_name,polygon,stack,source={
            'kind':'actual_cni_pin_object','generator':str(Path(source)/'ihp'/f'{kind}_code.py'),
            'terminal_name':pin.getTerm().getName(),'pin_name':pin.getName(),
            'gds_serialization':'Pin metadata retained separately; source API may omit pin mask from GDS'}))
    return cell,params,pins


def annotated_device_pins(layout,cell,labels,stack):
    """Match each exact terminal label to its unique containing source pin mask."""
    import pya
    result=[]
    for terminal,layer_name in labels.items():
        annotations=[s.text for i in layout.layer_indices() for s in cell.shapes(i).each()
                     if s.is_text() and s.text.string==terminal]
        if len(annotations)!=1:raise ValueError('Missing/ambiguous source label '+terminal)
        layer=process_stack.layer_for_pin(stack,layer_name);info=stack['layer_purposes'][layer_name+'.pin']
        point=pya.Point(annotations[0].x,annotations[0].y)
        shapes=[s.polygon for s in cell.shapes(layout.layer(*info)).each() if not s.is_text() and s.polygon.inside(point)]
        if len(shapes)!=1:raise ValueError('Source label has no unique containing pin polygon '+terminal)
        polygon=[[p.x*layout.dbu,p.y*layout.dbu] for p in shapes[0].each_point_hull()]
        _contact(layout,cell,polygon,layer['gds_layer'])
        result.append(_record(terminal,layer_name,polygon,stack,source={'kind':'actual_gds_terminal_label_and_pin',
            'source_cell':cell.name,'label':terminal,'selector':'unique same-terminal label inside named conductor pin mask'}))
    return result


def transform_terminal(pin,*,component_id,device_id,offset_um=(0.,0.),transform=None,circuit_binding=None):
    import pya
    result=deepcopy(pin)
    def move(point):
        if transform is not None:
            p=transform*pya.DPoint(*point);point=[p.x,p.y]
        return [point[i]+offset_um[i] for i in (0,1)]
    result['polygon_um']=[move(p) for p in pin['polygon_um']]
    anchor=move(pin['anchor_um']);result['anchor_um']=anchor
    result['position_m']=[v*1e-6 for v in anchor]
    result['position_3d_m']=result['position_m']+[pin['position_3d_m'][2]]
    result['id']=component_id+'.'+device_id+'.'+pin['terminal'];result['component_id']=component_id
    result['device_id']=component_id+'.'+device_id
    if circuit_binding:result['circuit_binding']={**circuit_binding,'physical_net_verified':False}
    return result


def phase_terminals(manifest,gds_file,stack):
    import pya
    kl=pya.Layout();kl.read(str(gds_file));devices={d['id']:d for d in manifest['devices']+manifest.get('gate_resistors',[])};result=[]
    for prior in manifest['terminals']:
        device=devices[prior['device_id']];xy=[v*1e6 for v in device['position_m']]
        polygon=[[point[i]-xy[i] for i in (0,1)] for point in prior['polygon_um']]
        cell=kl.cell(device['cell_name'])
        if cell is None:raise ValueError('Missing declared phase device master')
        _contact(kl,cell,polygon,prior['gds_layer'])
        record=_record(prior['terminal'],prior['layer'],prior['polygon_um'],stack,source=prior['evidence'])
        record.update(id=prior['id'],device_id=prior['device_id'],circuit_binding={**prior['circuit_binding'],'physical_net_verified':False})
        result.append(record)
    return result


def line_characterization_ports(manifest,stack,*,gds_file):
    """Use actual path endpoints and conductor faces; no guessed device returns."""
    import math
    import pya
    kl=pya.Layout();kl.read(str(gds_file));top=kl.cell('array_binary_phase_process')
    if top is None:raise ValueError('Actual phase-line top cell missing')
    signal=process_stack.layer_for_pin(stack,'TopMetal2');ret=process_stack.layer_for_pin(stack,'Metal1');ports=[]
    for line in manifest['lines']:
        points=line['centerline_m']
        for name,index,near in [('a',0,1),('b',-1,-2)]:
            x,y=points[index];other=points[near];direction=[x-other[0],y-other[1]];length=math.hypot(*direction)
            if length<=0:raise ValueError('Degenerate port endpoint')
            anchor=pya.Point(round(x*1e6/kl.dbu),round(y*1e6/kl.dbu))
            for metal in (signal,ret):
                shapes=top.shapes(kl.layer(metal['gds_layer'],0))
                if not any(not s.is_text() and s.polygon.inside(anchor) for s in shapes.each()):
                    raise ValueError('Declared line port endpoint does not meet its actual signal/return conductor')
            outward=[direction[0]/length,direction[1]/length,0.]
            ports.append({'id':line['id']+'.'+name,'kind':'line_characterization_terminal_port',
                'signal_terminal_id':line['id']+'.signal_'+name,'return_terminal_id':line['id']+'.return_'+name,
                'signal_layer_id':signal['id'],'return_layer_id':ret['id'],
                'integration_path_m':[[x,y,ret['z_min_m']+ret['thickness_m']],[x,y,signal['z_min_m']]],
                'reference_plane':{'origin_m':[x,y,signal['z_min_m']],'normal':outward,'normal_meaning':'outward geometric boundary normal'},
                'reference_impedance_ohm':50.,'reference_impedance_origin':'characterization convention, not inferred line impedance',
                'positive_voltage':'signal minus physical Metal1 return','current_direction':'into_component',
                'phasor_convention':'exp(+jωt)','wave_definition':'rms_real_reference_power',
                'stack_id':stack['stack_id'],'port_scope':'isolated physical line and its generated return',
                'endpoint_contact_check':'exact endpoint lies on both named generated drawing conductors',
                'solver_admission':'blocked','blockers':['PASSIVE_SOLVER_PORT_LOWERING_UNVALIDATED','SELECTOR_ROUTING_MISSING','STACK_RF_MATERIALS_UNQUALIFIED']})
    return ports
