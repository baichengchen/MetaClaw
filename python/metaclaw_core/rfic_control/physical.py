"""Deterministic development placement of actual mapped cells and LEF pins.

No router or physical signoff is implied. GDS assembly accepts an injected
layout API, keeping the core package free of third-party runtime dependencies.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import re
from metaclaw_core import yaml_io
from .register_spec import _binding


def read_cell_lef(path):
    """Read finite rectangular PIN/PORT geometry without treating metadata as metal.

    This is a strict subset reader, not a general LEF implementation. Unsupported
    PORT constructs fail closed; macro obstructions and antenna metadata are not
    terminal geometry. Supply rectangles may extend outside a cell's site.
    """
    path=Path(path)
    if path.stat().st_size>32*1024**2:raise ValueError('LEF exceeds bounded reader')
    text=re.sub(r'#[^\n]*','',path.read_text(encoding='utf-8'));cells={}
    # The library PROPERTYDEFINITIONS block can declare a MACRO property;
    # that declaration is metadata, not a cell's MACRO boundary. Remove only
    # the explicitly delimited block before counting physical cell headers.
    properties=list(re.finditer(r'^[ \t]*PROPERTYDEFINITIONS[ \t]*\r?\n.*?^[ \t]*END[ \t]+PROPERTYDEFINITIONS[ \t]*\r?$',text,re.M|re.S))
    if len(properties)!=len(re.findall(r'^[ \t]*PROPERTYDEFINITIONS\b',text,re.M)):
        raise ValueError('Malformed LEF PROPERTYDEFINITIONS boundary')
    for block in reversed(properties):text=text[:block.start()]+text[block.end():]
    macros=list(re.finditer(r'^[ \t]*MACRO[ \t]+(\w+)[ \t]*\r?\n(.*?)^[ \t]*END[ \t]+\1[ \t]*\r?$',text,re.M|re.S))
    if len(macros)!=len(re.findall(r'^[ \t]*MACRO\b',text,re.M)):
        raise ValueError('Malformed or unsupported LEF MACRO boundary')
    number=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    def scalar(value):
        if not re.fullmatch(number,value):raise ValueError('Unsupported LEF numeric value')
        result=float(value)
        if not math.isfinite(result):raise ValueError('Nonfinite LEF geometry')
        return result
    for match in macros:
        name,body=match.groups()
        if name in cells:raise ValueError('Duplicate LEF macro '+name)
        sizes=re.findall(r'^[ \t]*SIZE[ \t]+([^;\n]+)[ \t]*;[ \t]*\r?$',body,re.M)
        if len(sizes)!=1 or len(re.findall(r'^[ \t]*SIZE\b',body,re.M))!=1:
            raise ValueError('Exactly one cell size required '+name)
        size=re.fullmatch(r'('+number+r')\s+BY\s+('+number+r')',sizes[0].strip())
        if size is None:raise ValueError('Unsupported cell size '+name)
        width,height=map(scalar,size.groups())
        if width<=0 or height<=0:raise ValueError('Positive cell size required '+name)
        pins={}
        blocks=list(re.finditer(r'^[ \t]*PIN[ \t]+(\w+)[ \t]*\r?\n(.*?)^[ \t]*END[ \t]+\1[ \t]*\r?$',body,re.M|re.S))
        if len(blocks)!=len(re.findall(r'^[ \t]*PIN\b',body,re.M)):
            raise ValueError('Malformed or unsupported PIN boundary '+name)
        for pin in blocks:
            pname,pbody=pin.groups()
            if pname in pins:raise ValueError('Duplicate LEF pin '+name+'.'+pname)
            direction=None;use=None;layer=None;rects=[];in_port=False;port_rects=0;layer_rects=0;ports=0
            for raw in pbody.splitlines():
                line=raw.strip()
                if not line:continue
                if line=='PORT':
                    if in_port:raise ValueError('Nested LEF PORT')
                    in_port=True;layer=None;port_rects=0;layer_rects=0;ports+=1
                    continue
                if line=='END':
                    if not in_port or not port_rects or layer_rects==0:raise ValueError('Empty or unexpected LEF PORT END')
                    in_port=False;layer=None
                    continue
                if in_port:
                    match_layer=re.fullmatch(r'LAYER\s+(\w+)\s*;',line)
                    if match_layer:
                        if layer is not None and layer_rects==0:raise ValueError('Empty LEF PORT layer')
                        layer=match_layer.group(1);layer_rects=0
                        continue
                    rectangle=re.fullmatch(r'RECT\s+([^;]+)\s*;',line)
                    if rectangle is None:raise ValueError('Unsupported LEF PORT geometry: '+line)
                    if layer is None:raise ValueError('Pin rectangle lacks PORT layer')
                    tokens=rectangle.group(1).split()
                    if len(tokens)!=4:raise ValueError('LEF rectangle needs four coordinates')
                    bounds=list(map(scalar,tokens))
                    if not (bounds[0]<bounds[2] and bounds[1]<bounds[3]):raise ValueError('LEF rectangle must have positive area')
                    rects.append({'layer':layer,'bounds_um':bounds});port_rects+=1;layer_rects+=1
                    continue
                field=re.fullmatch(r'(DIRECTION|USE)\s+(\w+)\s*;',line)
                if field:
                    key,value=field.groups()
                    if key=='DIRECTION':
                        if direction is not None or value not in ('INPUT','OUTPUT','INOUT','FEEDTHRU'):
                            raise ValueError('Duplicate or unsupported PIN direction')
                        direction=value
                    else:
                        if use is not None or value not in ('SIGNAL','POWER','GROUND','CLOCK','ANALOG','RESET','SCAN','TIEOFF'):
                            raise ValueError('Duplicate or unsupported PIN use')
                        use=value
                    continue
                # Explicitly recognized non-geometric metadata. An antenna
                # statement's LAYER is never allowed to establish PORT state.
                if (re.fullmatch(r'ANTENNA\w+\s+[^;]+;',line)
                        or re.fullmatch(r'SHAPE\s+(?:ABUTMENT|RING|FEEDTHRU)\s*;',line)
                        or re.fullmatch(r'NETEXPR\s+"[^"\r\n]*"\s*;',line)):
                    continue
                raise ValueError('Unsupported PIN statement outside PORT: '+line)
            if in_port:raise ValueError('Missing LEF PORT END '+name+'.'+pname)
            if direction is None or not ports or not rects:raise ValueError('Missing pin PORT geometry '+name+'.'+pname)
            pins[pname]={'direction':direction,'use':use or 'SIGNAL','rectangles':rects}
        cells[name]={'width_um':width,'height_um':height,'pins':pins}
    if not cells:raise ValueError('No supported LEF macros')
    return cells


def place(mapped_json, cell_lef, output, *, design_revision_id, architecture, component_id='ctrl_main', utilization=.6):
    binding=_binding(design_revision_id,architecture)
    if not .2<=utilization<=.8:raise ValueError('Development utilization must be in [0.2,0.8]')
    root=Path(output).resolve()
    data=json.loads(Path(mapped_json).read_text(encoding='utf-8'))['modules']['rfic_phase_control']
    library=read_cell_lef(cell_lef);raw=data['cells']
    if not raw or len(raw)>100000:raise ValueError('Empty or excessive cell count')
    entries=[]
    for index,(source,cell) in enumerate(sorted(raw.items())):
        kind=cell['type']
        if kind not in library:raise ValueError('Mapped cell absent from actual LEF: '+kind)
        if any(len(bits)!=1 for bits in cell['connections'].values()):raise ValueError('Unsupported multi-bit standard-cell pin')
        entries.append({'instance_id':f'control_cell_{index:05d}','source_cell_id':source,'cell_type':kind,
            'connections':{pin:bits[0] for pin,bits in cell['connections'].items()}})
    constants={bit for e in entries for bit in e['connections'].values() if isinstance(bit,str)}
    if constants-{'0','1'}:raise ValueError('Unknown/high-impedance net in mapped core')
    for bit in sorted(constants):
        kind='sg13g2_tiehi' if bit=='1' else 'sg13g2_tielo'
        if kind not in library:raise ValueError('Missing actual tie cell')
        outs=[p for p,v in library[kind]['pins'].items() if v['direction']=='OUTPUT']
        if len(outs)!=1:raise ValueError('Ambiguous tie cell output')
        entries.append({'instance_id':'control_tie_'+bit,'source_cell_id':None,'cell_type':kind,'connections':{outs[0]:bit}})
    area=sum(library[e['cell_type']]['width_um']*library[e['cell_type']]['height_um'] for e in entries)
    site=.48;height=3.78;width=math.ceil(math.sqrt(area/utilization)/site)*site
    x=0.;row=0;nets={};placed=[]
    def netid(bit):return 'const_'+bit if isinstance(bit,str) else 'n'+str(bit)
    for entry in entries:
        cell=library[entry['cell_type']];w=cell['width_um'];h=cell['height_um']
        if abs(h-height)>1e-9 or abs(w/site-round(w/site))>1e-6:raise ValueError('Cell violates actual CoreSite dimensions')
        if x+w>width+1e-9:row+=1;x=0.
        y=row*height;orient='FS' if row%2 else 'N';pins={}
        for pin,view in cell['pins'].items():
            if view['use'] in ('POWER','GROUND'):nid='VDD' if view['use']=='POWER' else 'VSS'
            elif pin in entry['connections']:nid=netid(entry['connections'][pin])
            else:raise ValueError('Unbound signal pin '+entry['instance_id']+'.'+pin)
            rects=[]
            for rect in view['rectangles']:
                a,b,c,d=rect['bounds_um']
                bounds=[x+a,y+b,x+c,y+d] if orient=='N' else [x+a,y+h-d,x+c,y+h-b]
                rects.append({'layer':rect['layer'],'bounds_um':[round(v,6) for v in bounds]})
            pins[pin]={'net_id':nid,'direction':view['direction'],'use':view['use'],'rectangles':rects}
            nets.setdefault(nid,[]).append({'instance_id':entry['instance_id'],'pin':pin,'direction':view['direction']})
        placed.append(dict(entry,origin_um=[round(x,6),round(y,6)],orientation=orient,
            bounds_um=[round(x,6),round(y,6),round(x+w,6),round(y+h,6)],pins=pins))
        x+=math.ceil((w/utilization)/site)*site
    ports=[]
    for name,port in data['ports'].items():
        for index,bit in enumerate(port['bits']):
            pname=name if len(port['bits'])==1 else f'{name}[{index}]'
            nid=netid(bit);ports.append({'port_id':pname,'net_id':nid,'direction':port['direction'],
                'physical_terminal':None,'status':'pad_or_rf_driver_binding_required'})
            nets.setdefault(nid,[]).append({'top_port':pname,'direction':port['direction']})
    issues=[]
    for nid,ends in nets.items():
        if nid in ('VDD','VSS'):continue
        drivers=[e for e in ends if e.get('instance_id') and e['direction']=='OUTPUT' or e.get('top_port') and e['direction']=='input']
        if len(drivers)!=1:issues.append({'net_id':nid,'drivers':len(drivers)})
    if issues:raise ValueError('Mapped connectivity driver audit failed: '+str(issues[:5]))
    root.mkdir(parents=True,exist_ok=False)
    report=dict(binding,schema='metahz.rfic-control-physical/1',component_id=component_id,
        source_mapped_json=str(Path(mapped_json).resolve()),source_cell_lef=str(Path(cell_lef).resolve()),
        source_repository='https://github.com/IHP-GmbH/IHP-Open-PDK',
        units='um',site={'width_um':site,'height_um':height},placement='deterministic_development_rows',
        cell_count=len(placed),cell_master_area_um2=area,bounds_um=[0,0,width,(row+1)*height],
        instances=placed,ports=ports,nets=nets,
        physical_qualified=False,routing='not_implemented',static_timing='not_run',drc='not_run',lvs='not_run',
        checks={'all_signal_pins_bound':True,'single_driver_logic_nets':True,'row_site_aligned':True,
            'cell_boundary_overlap':False,'power_rail_continuity':False},
        limitations=['Cell master area excludes routing, pads and RF gate drivers',
            'Intentional whitespace leaves supply rails disconnected; no power grid or clock tree',
            'Tie-cell fanout and buffering require physical synthesis',
            'No routed signal net, timing closure, DRC/LVS or fabrication claim'])
    (root/'physical.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['VERSION 5.8 ;','DIVIDERCHAR "/" ;','BUSBITCHARS "[]" ;',f'DESIGN {component_id} ;','UNITS DISTANCE MICRONS 1000 ;',
        f'DIEAREA ( 0 0 ) ( {round(width*1000)} {round((row+1)*height*1000)} ) ;',f'COMPONENTS {len(placed)} ;']
    for e in placed:
        # DEF placement coordinates are the lower-left site boundary after
        # orientation, unlike GDS transforms of the original master origin.
        px,py=e['origin_um']
        lines.append(f"- {e['instance_id']} {e['cell_type']} + PLACED ( {round(px*1000)} {round(py*1000)} ) {e['orientation']} ;")
    lines+=['END COMPONENTS',f'NETS {len(nets)} ;']
    for nid,ends in nets.items():
        connections=' '.join(f"( {e['instance_id']} {e['pin']} )" for e in ends if e.get('instance_id'))
        # External terminals remain explicitly unresolved and are not fabricated as pins.
        lines.append(f'- {nid} {connections} ;')
    lines+=['END NETS','END DESIGN']
    (root/'control.def').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def assemble_gds(physical, library_gds, output, *, layout_api):
    """Inject a KLayout-compatible API; copy unchanged real masters into a placed top."""
    destination=Path(output)
    if destination.exists():raise FileExistsError(destination)
    layout=layout_api.Layout();layout.read(str(library_gds));top=layout.create_cell('METACLAW_CTRL_MAIN')
    for entry in physical['instances']:
        cell=layout.cell(entry['cell_type'])
        if cell is None:raise ValueError('Missing actual GDS cell '+entry['cell_type'])
        x,y=entry['origin_um'];mirror=entry['orientation']=='FS'
        if mirror:y+=physical['site']['height_um']
        transform=layout_api.Trans(0,mirror,round(x/layout.dbu),round(y/layout.dbu))
        top.insert(layout_api.CellInstArray(cell.cell_index(),transform))
    layout.write(str(destination))
    check=layout_api.Layout();check.read(str(destination));result=check.cell('METACLAW_CTRL_MAIN')
    if result is None or sum(1 for _ in result.each_inst())!=physical['cell_count']:
        raise ValueError('GDS native roundtrip cell-count mismatch')
    return {'schema':'metahz.rfic-control-gds/1','path':str(destination.resolve()),
        'source_library':str(Path(library_gds).resolve()),'top_cell':'METACLAW_CTRL_MAIN',
        'placed_instances':physical['cell_count'],'native_roundtrip':True,'dbu_um':check.dbu,
        'all_library_masters_retained':True,'routing':'not_implemented','physical_qualified':False}
