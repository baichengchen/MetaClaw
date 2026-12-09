"""Portable, unplaced controller inspection; no native authentication on reopen.

Masters contain source-mask polygons and finite LEF terminals. Occurrences share
those masters and retain their full logical pin graph. A block-local placement
is never a transform onto the transmitter die or proof of routed connectivity.
"""
from copy import deepcopy
import math
from .records import RfDesignError, closed, identifier, same
from .process_geometry import source_input

SCHEMA='metahz.rfdesign-controller-layout/1'
MAX_INSTANCES=10000
MAX_MASTERS=128
MAX_VERTICES=1000000


def _require(condition,message):
    if not condition:raise RfDesignError('CONTROLLER_LAYOUT_INVALID',message,'controller_layout_artifacts')


def _number(v):return type(v) in (int,float) and math.isfinite(v)


def _vector(v,n):return isinstance(v,list) and len(v)==n and all(_number(x) for x in v)


def _name(v):return isinstance(v,str) and 0<len(v)<=512 and not any(ord(c)<32 for c in v)


def _rectangle(v):return _vector(v,4) and v[0]<v[2] and v[1]<v[3]


def validate_projection(record,*,project):
    """Check bounded internal consistency against real replayed design history.

    Imported masks/receipts remain retained assertions. No path in the record is
    dereferenced and neither solver execution nor source authenticity is implied.
    """
    closed(record,'controller',('schema','artifact_id','source_binding','source_input','coordinate_frame','units',
        'dbu_um','site','bounds_um','parent_placement','canonical_project_adopted','physical_qualified',
        'fabrication_ready','solver_admission','masters','instances','ports','nets','cell_count','master_count',
        'provenance','limitations'))
    _require(record['schema']==SCHEMA and record['coordinate_frame']=='CONTROLLER_BLOCK_LOCAL_UM'
        and record['units']=='um' and record['parent_placement'] is None
        and record['canonical_project_adopted'] is False and record['physical_qualified'] is False
        and record['fabrication_ready'] is False and record['solver_admission']=='blocked','Unplaced inspection scope required')
    identifier(record['artifact_id'],'controller.artifact_id')
    binding=record['source_binding']
    closed(binding,'controller.source_binding',('project_id','design_id','design_revision_id','architecture',
        'component_id','parent_component_id','body_id'))
    from .delivery import source_at_revision
    from .project import generate_physical
    source=source_at_revision(project,binding['design_revision_id'])
    _require(binding==dict(project_id=source['project_id'],design_id=source['design_id'],
        design_revision_id=source['revision']['design_revision_id'],architecture=source['architecture'],
        component_id='digital_control',parent_component_id='tx',body_id='die'),'Canonical controller source differs')
    _require(same(record['source_input'],source_input(source)),'Controller source inputs differ from historical design')
    _require(any(c['id']=='digital_control' and c['parent_id']=='tx' and c['host_body_id']=='die'
        for c in generate_physical(source)['components']),'Canonical controller component missing')
    _require(_number(record['dbu_um']) and record['dbu_um']>0 and _rectangle(record['bounds_um']),'Finite source grid and bounds required')
    closed(record['site'],'controller.site',('width_um','height_um'))
    _require(all(_number(v) and v>0 for v in record['site'].values()),'Positive source site required')
    masters=record['masters'];instances=record['instances']
    _require(isinstance(masters,dict) and 1<=len(masters)<=MAX_MASTERS,'Bounded real master inventory required')
    _require(isinstance(instances,list) and 1<=len(instances)<=MAX_INSTANCES,'Bounded controller occurrences required')
    _require(type(record['master_count']) is int and record['master_count']==len(masters)
        and type(record['cell_count']) is int and record['cell_count']==len(instances),'Exact hierarchy counts required')
    total=0
    for mid,master in masters.items():
        closed(master,'controller.master',('id','width_um','height_um','pins','spice_terminal_order','spice_subcircuit','polygons','texts'))
        _require(_name(mid) and master['id']==mid and all(_number(master[k]) and master[k]>0 for k in ('width_um','height_um')),'Invalid master identity/extent')
        pins=master['pins'];order=master['spice_terminal_order']
        _require(isinstance(pins,dict) and 1<=len(pins)<=128 and isinstance(order,list)
            and all(_name(p) for p in order) and len(order)==len(set(order)) and set(order)==set(pins),'Exact circuit/physical terminal inventory required')
        spice=master['spice_subcircuit']
        _require(isinstance(spice,str) and 0<len(spice)<=128*1024,'Bounded inspectable source subcircuit required')
        import re
        headers=re.findall(r'^\s*\.subckt\s+(\S+)\s+([^\r\n]+)',spice,re.M|re.I)
        _require(len(headers)==1 and headers[0][0]==mid and headers[0][1].split()==order,'Circuit source terminal order differs')
        for pin,view in pins.items():
            closed(view,'controller.pin',('direction','use','rectangles'))
            _require(_name(pin) and view['direction'] in ('INPUT','OUTPUT','INOUT') and view['use'] in ('SIGNAL','POWER','GROUND','CLOCK'), 'Unsupported source pin semantics')
            _require(isinstance(view['rectangles'],list) and 1<=len(view['rectangles'])<=128,'Finite physical pin rectangles required')
            for rect in view['rectangles']:
                closed(rect,'controller.pin.rectangle',('layer','bounds_um'))
                _require(_name(rect['layer']) and _rectangle(rect['bounds_um']),'Invalid finite physical pin rectangle')
        polygons=master['polygons'];texts=master['texts'];ids=set()
        _require(isinstance(polygons,list) and 1<=len(polygons)<=100000 and isinstance(texts,list) and len(texts)<=10000,'Bounded source masks/text required')
        for poly in polygons:
            closed(poly,'controller.polygon',('id','layer','datatype','hull_dbu','holes_dbu'))
            _require(_name(poly['id']) and poly['id'] not in ids,'Unique source polygon identities required');ids.add(poly['id'])
            _require(isinstance(poly['holes_dbu'],list),'Polygon holes required')
            for ring in [poly['hull_dbu'],*poly['holes_dbu']]:
                _require(isinstance(ring,list) and len(ring)>=3 and all(isinstance(p,list) and len(p)==2
                    and all(type(x) is int and abs(x)<=2147483647 for x in p) for p in ring),'Integer source-grid polygon required')
                _require(len(set(map(tuple,ring)))>=3 and sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(ring,ring[1:]+ring[:1]))!=0,'Degenerate source polygon')
                total+=len(ring)
                _require(total<=MAX_VERTICES,'Controller mask vertex bound exceeded')
            _require(all(type(poly[k]) is int and 0<=poly[k]<=65535 for k in ('layer','datatype')),'Source GDS layer required')
        for text in texts:
            closed(text,'controller.text',('layer','datatype','text','point_dbu'))
            _require(all(type(text[k]) is int and 0<=text[k]<=65535 for k in ('layer','datatype'))
                and _name(text['text']) and isinstance(text['point_dbu'],list) and len(text['point_dbu'])==2
                and all(type(v) is int and abs(v)<=2147483647 for v in text['point_dbu']),'Invalid source text')
    expected_nets={};used=set();seen=set();source_ids=set()
    for row in instances:
        closed(row,'controller.instance',('instance_id','canonical_instance_id','source_cell_id','master_id','origin_um','orientation','connections'))
        iid=row['instance_id'];mid=row['master_id'];source_id=row['source_cell_id']
        _require(_name(iid) and iid not in seen and row['canonical_instance_id']=='digital_control/'+iid and mid in masters,'Occurrence identity/master differs');seen.add(iid);used.add(mid)
        _require(source_id is None or (_name(source_id) and source_id not in source_ids),'Mapped source occurrence reused')
        if source_id is not None:source_ids.add(source_id)
        _require(_vector(row['origin_um'],2) and row['orientation'] in ('N','FS'),'Block-local transform required')
        x,y=row['origin_um'];master=masters[mid];bounds=record['bounds_um']
        _require(x>=bounds[0] and y>=bounds[1] and x+master['width_um']<=bounds[2]+1e-8
            and y+master['height_um']<=bounds[3]+1e-8,'Occurrence exceeds block-local placement extent')
        connections=row['connections']
        _require(isinstance(connections,dict) and set(connections)==set(master['pins']),'Every actual master terminal must have a logical binding')
        for pin,net in connections.items():
            _require(_name(net),'Invalid intended net identity')
            view=master['pins'][pin]
            _require(view['use'] not in ('POWER','GROUND') or net==('VDD' if view['use']=='POWER' else 'VSS'),'Power pin logical identity differs')
            expected_nets.setdefault(net,[]).append(dict(instance_id=iid,pin=pin,direction=view['direction']))
    _require(used==set(masters),'Missing or unused master in attachment')
    ports=record['ports'];seen_ports=set()
    _require(isinstance(ports,list) and len(ports)<=4096,'Bounded source interface required')
    for port in ports:
        closed(port,'controller.port',('port_id','net_id','direction','physical_terminal','status'))
        _require(_name(port['port_id']) and port['port_id'] not in seen_ports and _name(port['net_id'])
            and port['direction'] in ('input','output','inout') and port['physical_terminal'] is None
            and port['status']=='pad_or_rf_driver_binding_required','Unresolved finite parent interface required');seen_ports.add(port['port_id'])
        expected_nets.setdefault(port['net_id'],[]).append(dict(top_port=port['port_id'],direction=port['direction']))
    _require(same(record['nets'],expected_nets),'Inspectable net graph differs from occurrence/port terminal bindings')
    provenance=record['provenance']
    closed(provenance,'controller.provenance',('source_record_ref','source_record_bytes','source_gds_ref','source_gds_bytes',
        'execution_ids','verification','raw_members','offline_native_authentication'))
    _require(all(_name(provenance[k]) for k in ('source_record_ref','source_gds_ref'))
        and all(type(provenance[k]) is int and provenance[k]>0 for k in ('source_record_bytes','source_gds_bytes'))
        and provenance['verification']=='author_time_source_and_geometry_checked' and provenance['raw_members']=='reference_only'
        and provenance['offline_native_authentication'] is False,'Retained reference-only provenance required')
    ids=provenance['execution_ids']
    _require(isinstance(ids,list) and len(ids)==14 and all(_name(x) for x in ids) and len(set(ids))==14,'Original fourteen execution identities required')
    _require(isinstance(record['limitations'],list) and 1<=len(record['limitations'])<=64 and all(_name(x) for x in record['limitations']),'Explicit unresolved scope required')
    return record


def validate_entries(entries,*,project):
    _require(isinstance(entries,dict) and len(entries)<=1,'At most one controller source attachment is supported')
    for key,value in entries.items():
        _require(isinstance(value,dict) and value.get('artifact_id')==key,'Controller artifact key differs')
        validate_projection(value,project=project)
    return deepcopy(entries)
