"""Offline deterministic placement/routing of genuine IHP PCell candidates.

The generated candidate is separate from the admitted source-core layout and
from its electrical/EM results. This is geometric construction, not RF tuning.
"""
from pathlib import Path
import importlib
import sys
import types
import numpy as np
import gdstk
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.layout import ASSETS, import_gds

REVISION='ihp-sg13g2-routed-candidate-20260921'
GEOMETRY_REVISION='ihp-sg13g2-routed-candidate-20261130-grounded-substrate'
# IHP SG13G2 manufacturing grid (official DRC deck *_drw_Offgrid checks).
GRID_UM=0.005
# TopMetal2 width of the external rails (unchanged electrical intent).
RAIL_WIDTH_UM=3.0
# Official deck TM2.b: minimum TopMetal2 space.
TM2_MIN_SPACE_UM=1.64
LVS_REFERENCE=ASSETS/'lvs'/'rfic_routed_candidate.cdl'
# Top-level LVS port text layers (official sg13g2.lvs uses labels(layer, 25)).
PORT_TEXT={134:(134,25),30:(30,25)}


def snap_um(value,grid=GRID_UM):
    """Round a coordinate (um) to the PDK manufacturing grid."""
    return round(round(float(value)/grid)*grid,6)


def on_grid(value,grid=GRID_UM,tol=1e-6):
    return abs(float(value)/grid-round(float(value)/grid))*grid<=tol


def flush_lead_route_center(pin_lo,pin_hi,route_width,outward):
    """Centre x of a rail wider than its pin, flush with the pin's inner edge.

    A wider rail centred on two adjacent inductor leads narrows the PCell's
    own lead gap; keeping the inner edge flush preserves the PDK lead spacing.
    """
    if outward not in (-1,1):raise ValueError('outward must be -1 or +1')
    inner=pin_hi if outward<0 else pin_lo
    return snap_um(inner+outward*route_width/2)


def normalize_chamfer(points,max_leg_mismatch_um=0.1):
    """Return an exact 45-degree right-triangle chamfer, or None if unchanged.

    Only three-vertex right triangles with axis-aligned legs that differ by at
    most max_leg_mismatch_um are changed. The longer leg is shortened to the
    shorter one, so the result is a subset of the original copper.
    """
    pts=[tuple(map(float,v)) for v in points]
    if len(pts)!=3:return None
    for k in range(3):
        corner=pts[k];a=pts[(k+1)%3];b=pts[(k+2)%3]
        def leg(p):
            if abs(p[0]-corner[0])<1e-9:return 'v'
            if abs(p[1]-corner[1])<1e-9:return 'h'
            return None
        if {leg(a),leg(b)}!={'h','v'}:continue
        h,v=(a,b) if leg(a)=='h' else (b,a)
        lh=abs(h[0]-corner[0]);lv=abs(v[1]-corner[1])
        if abs(lh-lv)<1e-9:return None
        if abs(lh-lv)>max_leg_mismatch_um:raise ValueError('Non-45-degree triangle is not a near-45 chamfer')
        length=min(lh,lv)
        h2=(snap_um(corner[0]+np.sign(h[0]-corner[0])*length),h[1])
        v2=(v[0],snap_um(corner[1]+np.sign(v[1]-corner[1])*length))
        out=[None]*3;out[k]=corner
        out[(k+1)%3],out[(k+2)%3]=(h2,v2) if a is h else (v2,h2)
        return out
    return None


def manufacturing_audit(polygons,grid=GRID_UM):
    """Count off-grid vertices and non-Manhattan/non-45 edges per layer:datatype."""
    offgrid={};angle={}
    for polygon in polygons:
        key=f'{polygon.layer}:{polygon.datatype}';pts=np.asarray(polygon.points,dtype=float)
        bad=sum(1 for x,y in pts if not (on_grid(x,grid) and on_grid(y,grid)))
        if bad:offgrid[key]=offgrid.get(key,0)+bad
        d=np.diff(np.vstack([pts,pts[:1]]),axis=0)
        odd=sum(1 for dx,dy in d if abs(dx)>1e-6 and abs(dy)>1e-6 and abs(abs(dx)-abs(dy))>1e-6)
        if odd:angle[key]=angle.get(key,0)+odd
    return dict(offgrid_vertices=offgrid,non_45_edges=angle)


def reference_netlist():
    """Reference schematic (CDL) for the official SG13G2 LVS comparison.

    Topology is the source circuit (circuit.py common deck): CQ1 RF_IN-MATCH,
    LQ1 MATCH-VBIAS, R1 and C13 MATCH-BASE, npn13G3 C/B/E. Device sizes are the
    PDK candidate cells. The ordinary p-well tap ties the substrate to the
    same ground as the emitter, matching the source deck's 0 V probes.
    """
    return LVS_REFERENCE.read_text(encoding='utf-8')


def build(pdk_source,output_dir=None):
    """Generate the routed candidate.

    Without output_dir the repository assets and evidence receipts are
    rewritten (original behaviour). With output_dir every product (GDS, layout
    YAML, receipt, intermediate via stacks) is written there instead.
    """
    out=None if output_dir is None else Path(output_dir).resolve()
    if out is not None:out.mkdir(parents=True,exist_ok=True)
    # KLayout and the PDK PyCell API are build-time dependencies only.
    import pya
    from cni.tech import Tech
    from cni.dlo import PCellWrapper
    source=Path(pdk_source).resolve()
    name='_rfic_routed_pdk'
    package=types.ModuleType(name);package.__path__=[str(source)];sys.modules[name]=package
    importlib.import_module(name+'.sg13_tech')
    module=importlib.import_module(name+'.ihp.via_stack_code')
    kl=pya.Layout();kl.dbu=.001
    for bottom in ('Metal1','Metal5','TopMetal1'):
        wrapper=PCellWrapper(module.via_stack(),Tech.get('SG13_dev'),origPath=str(source/'ihp/via_stack_code.py'))
        declarations=wrapper.get_parameters();params={p.name:p.default for p in declarations}
        params.update(b_layer=bottom,t_layer='TopMetal2')
        cell=kl.create_cell('escape_'+bottom+'_to_TopMetal2')
        wrapper.produce(kl,[],[params[p.name] for p in declarations],cell)
        if cell.bbox().empty():raise ValueError('Source via-stack generator returned empty geometry')
    for upper in ('Metal2', 'Metal3'):
        wrapper=PCellWrapper(module.via_stack(),Tech.get('SG13_dev'),origPath=str(source/'ihp/via_stack_code.py'))
        declarations=wrapper.get_parameters();params={p.name:p.default for p in declarations}
        params.update(b_layer='Metal1',t_layer=upper)
        contact_cell=kl.create_cell(f'contact_Metal1_to_{upper}')
        wrapper.produce(kl,[],[params[p.name] for p in declarations],contact_cell)
        if contact_cell.bbox().empty():raise ValueError('Source contact-stack generator returned empty geometry')
    intermediate=(out or ASSETS/'gds')/'candidate-via-stacks.gds'
    kl.write(str(intermediate))
    library=gdstk.Library(unit=1e-6,precision=1e-9)
    for path in (ASSETS/'gds/50_ghz_mpa_core.gds',ASSETS/'gds/passive-component-candidates.gds',intermediate):
        library.add(*gdstk.read_gds(path).cells)
    cells={c.name:c for c in library.cells}
    # The imported Academy core carries three TopMetal2 corner chamfers that
    # are 5-50 nm away from 45 degrees (official TM2 Angle45 check). Replace
    # each by the exact 45-degree subset of itself; nothing else is changed.
    chamfers=[]
    core=cells['50_ghz_mpa_core']
    for polygon in list(core.polygons):
        fixed=normalize_chamfer(polygon.points)
        if fixed is None:continue
        core.remove(polygon)
        core.add(gdstk.Polygon(fixed,layer=polygon.layer,datatype=polygon.datatype))
        chamfers.append(dict(cell=core.name,layer=polygon.layer,datatype=polygon.datatype,
                             before_um=np.round(polygon.points,6).tolist(),after_um=[list(v) for v in fixed]))
    top=library.new_cell('rfic_routed_candidate')
    top.add(gdstk.Reference(cells['50_ghz_mpa_core']))
    placements={'CQ1':(-165.,-25.),'C13':(-125.,-35.),'R1':(-105.,-22.),'LQ1':(-137.,16.)}
    kinds={'CQ1':'cmim','C13':'cmim','R1':'rhigh','LQ1':'inductor2'}
    terminals=[];routes=[];vias=[];ports=[]
    for instance,origin in placements.items():
        top.add(gdstk.Reference(cells[f'{instance}_{kinds[instance]}_candidate'],origin=origin))

    def rectangle_route(net,layer,start,stop,width):
        if start[0]!=stop[0] and start[1]!=stop[1]:raise ValueError('Only explicit Manhattan routes are admitted')
        if not all(on_grid(v) for v in (*start,*stop,width/2)):raise ValueError('Route is off the PDK manufacturing grid')
        lo=np.minimum(start,stop)-width/2;hi=np.maximum(start,stop)+width/2
        polygon=gdstk.rectangle(lo,hi,layer=layer)
        top.add(polygon)
        routes.append(dict(net_id=net,layer=layer,width_um=width,start_um=list(start),stop_um=list(stop)))

    def via(net,bottom,anchor):
        cell=cells['escape_'+bottom+'_to_TopMetal2']
        layer={'Metal1':8,'Metal5':67,'TopMetal1':126}[bottom]
        plate=[p for p in cell.polygons if p.layer==layer and p.datatype==0]
        bounds=np.array([p.bounding_box() for p in plate])
        center=(bounds[:,0].min(axis=0)+bounds[:,1].max(axis=0))/2
        anchor=[snap_um(anchor[0]),snap_um(anchor[1])]
        origin=np.round(np.asarray(anchor)-center,6)
        if not all(on_grid(v) for v in origin):raise ValueError('Via-stack origin is off the PDK manufacturing grid')
        top.add(gdstk.Reference(cell,origin=origin))
        vias.append(dict(net_id=net,source_cell=cell.name,bottom_layer=layer,top_layer=134,
                         anchor_um=list(anchor),origin_um=origin.tolist()))
        return list(anchor)

    def cap_escape(instance,plus_net,minus_net):
        cell=cells[instance+'_cmim_candidate'];origin=np.asarray(placements[instance]);anchors={}
        for role,layer,net,side in [('PLUS',126,plus_net,1),('MINUS',67,minus_net,-1)]:
            plate=[p for p in cell.polygons if p.layer==layer and p.datatype==0]
            if len(plate)!=1:raise ValueError('Source cmim plate identity is ambiguous')
            box=np.asarray(plate[0].bounding_box())+origin
            # A plate centre can fall on a half-grid point (CQ1 Metal5 at
            # -22.2925 um); the escape row is snapped to the manufacturing grid.
            y=snap_um(box[:,1].mean());edge=snap_um(box[1 if side>0 else 0,0])
            anchor=[snap_um(edge+side*6),y]
            rectangle_route(net,layer,[edge-side*.25,y],anchor,2 if layer==126 else 1)
            via(net,'TopMetal1' if layer==126 else 'Metal5',anchor)
            terminals.append(dict(instance_id=instance,terminal=role,layer=layer,net_id=net,
                bounds_um=box.ravel().tolist(),route_anchor_um=anchor,
                evidence='cmim.createPins binds PLUS to actual TopMetal1 plate and MINUS to actual Metal5 plate; escape stacks are outside MIM overlap'))
            anchors[role]=anchor
        return anchors

    cq=cap_escape('CQ1','MATCH','RF_IN');c13=cap_escape('C13','BASE','MATCH')
    # Resistor contacts are the actual Metal1.pin shapes; body stays a PDK device.
    resistor=cells['R1_rhigh_candidate'];r_origin=np.asarray(placements['R1'])
    r_pins=sorted([p for p in resistor.polygons if p.layer==8 and p.datatype==2],key=lambda p:p.bounding_box()[0][1])
    if len(r_pins)!=2:raise ValueError('Expected two source resistor Metal1 contacts')
    r_anchors={}
    for pin,terminal,net,x in zip(r_pins,('PLUS0','MINUS0'),('BASE','MATCH'),(-97.,-112.)):
        box=np.asarray(pin.bounding_box())+r_origin;center=[snap_um(v) for v in box.mean(axis=0)];anchor=[x,center[1]]
        rectangle_route(net,8,center,anchor,.46);via(net,'Metal1',anchor);r_anchors[net]=anchor
        terminals.append(dict(instance_id='R1',terminal=terminal,layer=8,net_id=net,bounds_um=box.ravel().tolist(),route_anchor_um=anchor,
                              evidence='Actual source-generated Metal1.pin contact; finite resistor body is a separate device boundary'))
    inductor=cells['LQ1_inductor2_candidate'];l_origin=np.asarray(placements['LQ1'])
    l_pins=sorted([p for p in inductor.polygons if p.layer==134 and p.datatype==2],key=lambda p:p.bounding_box()[0][0])
    if len(l_pins)!=2:raise ValueError('Expected two source inductor TopMetal2 contacts')
    l_anchors={}
    marker=[p for p in inductor.polygons if p.layer==27 and p.datatype==0]
    if len(marker)!=1:raise ValueError('Expected one source inductor recognition marker (IND 27/0)')
    marker_bottom=snap_um(marker[0].bounding_box()[0][1]+l_origin[1])
    for pin,terminal,net,outward in zip(l_pins,('LA','LB'),('MATCH','VBIAS'),(-1,1)):
        box=np.asarray(pin.bounding_box())+l_origin
        # Each 3 um rail is flush with the inner edge of its 2 um lead, so the
        # PCell's own lead gap is kept (TM2.b) instead of narrowed to 1.1 um.
        # The rail ends at the IND marker edge: copper added inside the marker
        # becomes winding metal to the PDK extractor and corrupts w and d.
        anchor=[flush_lead_route_center(box[0,0],box[1,0],RAIL_WIDTH_UM,outward),snap_um(marker_bottom-RAIL_WIDTH_UM/2)]
        if not box[0,1]<marker_bottom<=box[1,1]:raise ValueError('Inductor pin does not cross its recognition marker edge')
        l_anchors[net]=anchor
        contact=[snap_um(box[:,0].mean()),snap_um((box[0,1]+marker_bottom)/2)]
        terminals.append(dict(instance_id='LQ1',terminal=terminal,layer=134,net_id=net,bounds_um=box.ravel().tolist(),route_anchor_um=anchor,
                              contact_point_um=contact,
                              evidence='Actual source inductor TopMetal2.pin; spiral remains recognized inductive component boundary'))
    # Two separate routing rails remain outside the source core footprint.
    match=[cq['PLUS'],c13['MINUS'],r_anchors['MATCH'],l_anchors['MATCH']]
    for anchor in match:rectangle_route('MATCH',134,anchor,[anchor[0],-5.],3)
    rectangle_route('MATCH',134,[min(a[0] for a in match),-5.],[max(a[0] for a in match),-5.],3)
    base=[c13['PLUS'],r_anchors['BASE']]
    for anchor in base:rectangle_route('BASE',134,anchor,[anchor[0],-45.],3)
    rectangle_route('BASE',134,[min(a[0] for a in base),-45.],[-83.,-45.],3)
    rectangle_route('BASE',134,[-83.,-45.],[-83.,-42.675],3)
    rectangle_route('BASE',134,[-83.,-42.675],[-71.96,-42.675],3)
    rectangle_route('VBIAS',134,l_anchors['VBIAS'],[l_anchors['VBIAS'][0],5.],3)
    rectangle_route('VBIAS',134,[l_anchors['VBIAS'][0],5.],[-80.,5.],3)
    rectangle_route('RF_IN',134,cq['MINUS'],[-190.,cq['MINUS'][1]],3)
    rectangle_route('COLLECTOR',134,[-12.44,-42.58],[15.,-42.58],3)
    rectangle_route('GND',30,[-42.,-61.],[-42.,-82.],3)
    # Regular p+ tap in the common p-well, under the existing Metal3 ground rail.
    # The marked ptap1 is a separate resistive device in the official LVS deck.
    # Activ 1/0, pSD 14/0 and Metal1 8/0 surround four SG13G2 Cont 6/0 cuts.
    tap=(-42.,-73.)
    for layer, half in ((1,.39),(14,.51),(8,.39)):
        top.add(gdstk.rectangle([snap_um(value-half) for value in tap],[snap_um(value+half) for value in tap],layer=layer))
    for dx in (-.17,.17):
        for dy in (-.17,.17):
            x,y=tap[0]+dx,tap[1]+dy
            top.add(gdstk.rectangle((snap_um(x-.08),snap_um(y-.08)),(snap_um(x+.08),snap_um(y+.08)),layer=6))
    stack=cells['contact_Metal1_to_Metal3']
    bottom_plates=[polygon for polygon in stack.polygons if polygon.layer==8 and polygon.datatype==0]
    if len(bottom_plates)!=1:raise ValueError('Ground tap via stack must have one Metal1 landing')
    center=np.asarray(bottom_plates[0].bounding_box()).mean(axis=0)
    origin=np.round(np.asarray(tap)-center,6).tolist()
    if not all(on_grid(value) for value in origin):raise ValueError('Ground tap stack origin is off grid')
    top.add(gdstk.Reference(stack,origin=origin))
    vias.append(dict(net_id='GND',source_cell=stack.name,bottom_layer=8,top_layer=30,anchor_um=list(tap),origin_um=origin))
    # Ports3/4 span signal-to-ground gaps on Metal2. They must remain open.
    # Connect actual B/C Metal1 device pins underneath the central ground plane
    # to the side signal bars, then transition only outside the ground plane.
    for net,pin,anchor in [('BASE',[-43.565,-42.625],[-50.,-42.625]),
                           ('COLLECTOR',[-41.185,-42.625],[-34.,-42.625])]:
        rectangle_route(net,8,pin,anchor,.24 if net=='BASE' else .44)
        top.add(gdstk.Reference(cells['contact_Metal1_to_Metal2'],origin=anchor))
        vias.append(dict(net_id=net,source_cell='contact_Metal1_to_Metal2',bottom_layer=8,top_layer=10,
                         anchor_um=anchor,origin_um=anchor))
    for net,layer,center,label in [('RF_IN',134,[-190.,cq['MINUS'][1]],'RF input fixture'),
                                  ('VBIAS',134,[-80.,5.],'Bias fixture'),
                                  ('COLLECTOR',134,[15.,-42.58],'External bias tee / RF output'),
                                  ('GND',30,[-42.,-82.],'Ground fixture')]:
        top.add(gdstk.rectangle(np.asarray(center)-3,np.asarray(center)+3,layer=layer))
        top.add(gdstk.Label(label,center,layer=63))
        # LVS top-level port text on the fixture's own metal text layer.
        text_layer,text_type=PORT_TEXT[layer]
        top.add(gdstk.Label(net,center,layer=text_layer,texttype=text_type))
        ports.append(dict(net_id=net,layer=layer,center_um=center,kind='external_fixture_contact',physical_port_model='not_extracted'))
    lead_gap=round(abs(l_anchors['VBIAS'][0]-l_anchors['MATCH'][0])-RAIL_WIDTH_UM,6)
    if lead_gap<TM2_MIN_SPACE_UM:raise ValueError('Inductor lead rails violate TopMetal2 spacing')
    audit=manufacturing_audit(top.get_polygons())
    if audit['offgrid_vertices'] or audit['non_45_edges']:
        raise ValueError(f'Generated geometry fails the manufacturing audit: {audit}')
    output=(out or ASSETS/'gds')/'routed-amplifier-candidate.gds';library.write_gds(output)
    layout=import_gds(output,ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=REVISION)
    layout['parameters']={};layout['parameter_bounds']={}
    layout['variant']=dict(kind='new_pdk_layout',description='Source-core plus genuine PDK passive cells, escape stacks, routed B/C contacts and an ordinary p+ tap to the existing ground rail',
        target='Routed candidate; full DRC/LVS and native RF extraction are not yet qualified',
        geometry_revision=GEOMETRY_REVISION,manufacturing_grid_um=GRID_UM,normalized_core_chamfers=chamfers,inductor_lead_rail_gap_um=lead_gap,
        lvs_reference=LVS_REFERENCE.relative_to(ASSETS.parents[3]).as_posix(),
        substrate_tap=dict(net_id='GND',kind='pwell_direct_tie',center_um=list(tap),contact_count=4,
                           layer_path=['Activ+pSD','Cont','Metal1','Via1','Metal2','Via2','Metal3']))
    layout['candidate_components']=yaml_io.read_yaml(ASSETS.parents[3]/'docs/rfic-studio/amplifier-evidence/2026-09-21/layout-em/pdk-component-candidates.yaml')['cells']
    layout['terminals']=terminals;layout['routes']=routes;layout['escape_vias']=vias;layout['external_contacts']=ports
    layout['coverage']=dict(scope='New routed passive candidate around imported transistor core; external ideal fixtures remain outside',
        passive_em='not_extracted',evidence='source_only',drc='not_run',lvs='not_run',
        missing_physical_structures=['Native50GHz qualification of PDK-sized matching and stabilization','Package and external fixture realization'],
        connectivity='pending_independent_geometric_contact_check',compact_model_boundary='not_qualified')
    mapping={}
    for item in layout['instances']:
        cell=item['cell_id'];instance=next((key for key in placements if cell.startswith(key+'_')),None)
        if instance:
            item['circuit_instance_id']=instance;item['correspondence']='provisional'
            item['coverage'].update(physical_representation='new_pdk_layout',correspondence='provisional',electrical_basis='pdk_lumped',passive_em='not_extracted')
            item['evidence']=['Unchanged source PCell dimension generator','Deterministic new placement; RF value and LVS not qualified']
            mapping[instance]=dict(layout_instance_ids=[item['id']],**item['coverage'])
            for shape in layout['flattened_shapes']:
                if shape['cell_path']==item['cell_path'] or shape['cell_path'].startswith(item['cell_path']+'/'):
                    shape.update(instance_id=item['id'],mapping='provisional',physical_representation='new_pdk_layout')
    layout['instance_map']=mapping
    layout_path=(out or ASSETS)/'routed-candidate-layout.yaml'
    receipt_path=(out/'routed-candidate.yaml') if out else ASSETS.parents[3]/'docs/rfic-studio/amplifier-evidence/2026-09-21/layout-em/routed-candidate.yaml'
    yaml_io.write_yaml(layout_path,layout,overwrite=True)
    yaml_io.write_yaml(receipt_path,
        dict(schema='metahz.rfic-routed-candidate/v1',revision=REVISION,geometry_revision=GEOMETRY_REVISION,gds=layout['source']['path'],placements={k:list(v) for k,v in placements.items()},
             terminals=terminals,routes=routes,escape_vias=vias,external_contacts=ports,
             substrate_tap=layout['variant']['substrate_tap'],coverage=layout['coverage']),overwrite=True)
    return layout


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('pdk_source')
    parser.add_argument('--output-dir',default=None,help='write every product here instead of the repository assets')
    args=parser.parse_args()
    value=build(args.pdk_source,args.output_dir)
    print(value['source']['revision_id'],len(value['flattened_shapes']),value['bounds_um'])
