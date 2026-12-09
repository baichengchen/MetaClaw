"""One source-bound M3→TM2 access stack; geometry screening, not RF/DRC.

The explicit missing-Via4 control preserves all prior geometry and device
intent. Generation and saved-native readback run only in the caller's worker.
"""
from copy import deepcopy
from pathlib import Path
import json
import math
import re
from . import process_routing,process_repair

VERSION='ihp-phase-source-topmetal-access-20261004-v1'
DEVICE='m_in_ref_ser'
CHAIN=(('Via3','Metal3','Metal4'),('Via4','Metal4','Metal5'),
       ('TopVia1','Metal5','TopMetal1'),('TopVia2','TopMetal1','TopMetal2'))
REFERENCE_VERSION='ihp-phase-reference-input-access-20261004-v2'
SHUNT_VERSION='ihp-phase-reference-shunt-metal3-access-20261004-v1'
RETURN_VERSION='ihp-phase-reference-shunt-local-return-20261004-v1'
OUTPUT_RETURN_VERSION='ihp-phase-output-reference-shunt-local-return-20261004-v1'
OUTPUT_SHUNT_VERSION='ihp-phase-output-reference-shunt-metal3-20261004-v1'
DELAY_OUTPUT_SHUNT_VERSION='ihp-phase-output-delay-shunt-metal3-20261004-v1'
OUTPUT_STACK_VERSION='ihp-phase-output-drain-topmetal-stack-20261004-v1'
OUTPUT_DEVICE='m_out_ref_ser'
OUTPUT_ROUTE_VERSION='ihp-phase-reference-output-tm2-access-20261004-v1'
SYMBOLS={'Metal3':'metal3','Metal4':'metal4','Metal5':'metal5','TopMetal1':'topmetal1',
         'TopMetal2':'topmetal2','Via3':'via3','Via4':'via4','TopVia1':'topvia1','TopVia2':'topvia2','Vmim':'vmim'}


def rules(pdk_source):
    base=process_repair.gate_metal3_rules(pdk_source)
    root=Path(pdk_source).resolve().parents[3]/'libs.tech/klayout/tech/drc/rule_decks'
    path=root/'sg13g2_tech_default.json';values=json.loads(path.read_text())['drc_rules']
    keys=('Vn_a','Vn_b','Vn_b1','Vn_c','Vn_c1','Mn_a','Mn_d','Mn_f',
          'TV1_a','TV1_b','TV1_c','TV1_d','TM1_a','TM1_b',
          'TV2_a','TV2_b','TV2_c','TV2_d','TM2_a','TM2_b','TM2_bR')
    values={k:float(values[k]) for k in keys}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Finite positive local access rules required')
    declarations=(root/'layers_def.drc').read_text();masks={}
    for name,symbol in SYMBOLS.items():
        purposes=('drw','filler') if name.startswith('Metal') or name.startswith('TopMetal') else ('drw',)
        for purpose in purposes:
            key=symbol+'_'+purpose
            found=re.findall(r'^'+key+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',declarations,re.M)
            if len(found)!=1:raise ValueError('Unique source stack mask required: '+key)
            masks[name+('_filler' if purpose=='filler' else '')]='gds:'+':'.join(found[0])
    maximal=root/'sg13g2_maximal.drc';endcaps=[]
    for label in ('M4.c1','M5.c1','V3.c1','V4.c1'):
        found=[(i,line) for i,line in enumerate(maximal.read_text().splitlines(),1) if '.output("'+label+'",' in line]
        if len(found)!=1:raise ValueError('Unique source endcap rule required: '+label)
        match=re.search(r'= ([0-9.]+)"\)',found[0][1])
        if match is None:raise ValueError('Uninterpreted source endcap rule')
        endcaps.append({'path':str(maximal),'line':found[0][0],'text':found[0][1],'value_um':float(match.group(1))})
    area_rules=[]
    for label in ('M4.d','M5.d'):
        found=[(i,line) for i,line in enumerate(maximal.read_text().splitlines(),1) if '.output("'+label+'",' in line]
        if len(found)!=1:raise ValueError('Unique source minimum-area rule required')
        match=re.search(r'= ([0-9.]+)"\)',found[0][1])
        if match is None or float(match.group(1))!=values['Mn_d']:raise ValueError('Source area rule/table disagreement')
        area_rules.append({'path':str(maximal),'line':found[0][0],'text':found[0][1]})
    files={'beol/5_20_vian.drc':['via3_drw','via4_drw','Vn_a','Vn_c'],
           'beol/5_17_metaln.drc':['metal4_drw','metal5_drw','Mn_a','Mn_f'],
           'beol/5_21_topvia1.drc':['metal5_drw','topmetal1_drw','TV1_c','TV1_d'],
           'beol/5_24_topvia2.drc':['topmetal1_drw','topmetal2_drw','TV2_c','TV2_d'],
           'beol/5_22_topmetal1.drc':['TM1_a','TM1_b'],
           'beol/5_25_topmetal2.drc':['TM2_a','TM2_b']}
    for file,tokens in files.items():
        text=(root/file).read_text()
        if any(token not in text for token in tokens):raise ValueError('Reviewed stack rule source absent: '+file)
    e=max(values['Vn_c'],values['Vn_c1'],*(row['value_um'] for row in endcaps))
    return {'grid_um':base['grid_um'],'masks':masks,'values':values,
        'vias':{'Via3':{'width':values['Vn_a'],'spacing':max(values['Vn_b'],values['Vn_b1']),'lower_enclosure':e,'upper_enclosure':e},
                'Via4':{'width':values['Vn_a'],'spacing':max(values['Vn_b'],values['Vn_b1']),'lower_enclosure':e,'upper_enclosure':e},
                'TopVia1':{'width':values['TV1_a'],'spacing':values['TV1_b'],'lower_enclosure':values['TV1_c'],'upper_enclosure':values['TV1_d']},
                'TopVia2':{'width':values['TV2_a'],'spacing':values['TV2_b'],'lower_enclosure':values['TV2_c'],'upper_enclosure':values['TV2_d']}},
        'metals':{'Metal4':{'width':values['Mn_a'],'spacing':values['Mn_f'],'area':values['Mn_d']},
                  'Metal5':{'width':values['Mn_a'],'spacing':values['Mn_f'],'area':values['Mn_d']},
                  'TopMetal1':{'width':values['TM1_a'],'spacing':values['TM1_b'],'area':None},
                  'TopMetal2':{'width':values['TM2_a'],'spacing':max(values['TM2_b'],values['TM2_bR']),'area':None}},
        'authority':{'rule_table':str(path),'layer_declarations':str(root/'layers_def.drc'),
                     'rule_sources':[str(root/f) for f in files],'endcap_rules':endcaps,'area_rules':area_rules},
        'scope':'Conservative spacing subset including wide-metal recommendations; full DRC and RF/PEX pending'}


def proposal(center,rule):
    grid=rule['grid_um']
    if len(center)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x/grid-round(x/grid))>1e-6 for x in center):
        raise ValueError('Source stack center must be on actual process grid')
    def square(width):
        x,y=center;h=width/2
        return [[round(x-h,9),round(y-h,9)],[round(x+h,9),round(y-h,9)],
                [round(x+h,9),round(y+h,9)],[round(x-h,9),round(y+h,9)]]
    polygons={}
    for name,limits in rule['vias'].items():polygons[name]=square(limits['width'])
    for metal,limits in rule['metals'].items():
        width=max(limits['width'],math.sqrt(limits['area'] or 0))
        for via,lower,upper in CHAIN:
            if metal in (lower,upper):
                vr=rule['vias'][via];width=max(width,vr['width']+2*vr['lower_enclosure' if metal==lower else 'upper_enclosure'])
        width=math.ceil(width/(2*grid)-1e-9)*2*grid
        polygons[metal]=square(width)
    return {'center_um':list(center),'polygons_um':polygons}


def screen(value,*,source_metal3,allowed_source_ids,shape_regions,rule,dbu,bounds):
    """Full polygons/cuts on every face; no bbox or intended-name admission."""
    import pya
    polygons=value['polygons_um'];expected={v[0] for v in CHAIN}|set(rule['metals'])
    if set(polygons)!=expected or value!=proposal(value['center_um'],rule):raise ValueError('Exact source-derived stack proposal required')
    def region(points):return pya.Region(process_routing._polygon(points,[],dbu))
    regions={name:region(points) for name,points in polygons.items()};regions['Metal3']=source_metal3
    errors=[]
    def error(code,objects=()):errors.append({'code':code,'object_ids':list(objects)})
    limit=region([[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]])
    for name,r in regions.items():
        if name!='Metal3' and not (r-limit).is_empty():error('STACK_OUTSIDE_FOOTPRINT',[name])
    for via,lower,upper in CHAIN:
        vr=rule['vias'][via];cut=regions[via]
        for side,metal in [('lower',lower),('upper',upper)]:
            if not (cut.sized(math.ceil(vr[side+'_enclosure']/dbu-1e-8))-regions[metal]).is_empty():
                error('STACK_VIA_'+side.upper()+'_ENCLOSURE',[via,metal])
    for name,limits in rule['metals'].items():
        r=regions[name]
        if not r.width_check(round(limits['width']/dbu)).is_empty():error('STACK_METAL_WIDTH',[name])
        if limits['area'] is not None and r.area()*dbu**2<limits['area']-1e-12:error('STACK_METAL_AREA',[name])
    masks=rule['masks']
    for shape,r in shape_regions:
        lid=shape['layer_id']
        for name,limits in rule['metals'].items():
            if lid in (masks[name],masks[name+'_filler']) and not (regions[name].sized(math.ceil(limits['spacing']/dbu-1e-8))&r).is_empty():
                error('STACK_FOREIGN_METAL_CLEARANCE',[shape['id'],name])
        for via,lower,upper in CHAIN:
            if lid==masks[via] and not (regions[via].sized(math.ceil(rule['vias'][via]['spacing']/dbu-1e-8))&r).is_empty():
                error('STACK_FOREIGN_CUT_SPACING',[shape['id'],via])
            if lid==masks[via]:
                for metal in (lower,upper):
                    if metal!='Metal3' and not (regions[metal]&r).is_empty():error('STACK_FOREIGN_CUT_CONTACT',[shape['id'],metal])
        if lid in (masks['Metal3'],masks['Metal3_filler']) and shape['id'] not in allowed_source_ids and not (regions['Via3']&r).is_empty():
            error('STACK_FOREIGN_SOURCE_CONTACT',[shape['id']])
        # Vmim can contact TopMetal1; never ignore an existing capacitor cut.
        if lid==masks['Vmim'] and not (regions['TopMetal1']&r).is_empty():error('STACK_FOREIGN_VMIM_CONTACT',[shape['id']])
    return errors


def _same_partition(before,after):
    old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']}
    new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts'] if p['id'] in old}
    if len(old)!=len(before['terminal_contacts']) or set(old)!=set(new) or before['unexpected_multinet_groups'] or after['unexpected_multinet_groups']:
        raise ValueError('Source stack changed source terminal inventory or joined foreign intent')
    for a in old:
        if bool(old[a])!=bool(new[a]):raise ValueError('Source stack lost a previous terminal contact')
        for b in old:
            if bool(old[a] and old[a]==old[b])!=bool(new[a] and new[a]==new[b]):raise ValueError('Source stack changed a previous conductive partition')


def validate_output_stack_source(audit,observed,shapes,rail,*,rule,dbu):
    """Lower-face allowance requires exact current group AND full native polygons."""
    from . import extraction_database as database
    cid=observed['request_binding']['component_id'];tids=[cid+'.m_out_ref_ser.D',cid+'.m_out_ref_sh.D']
    rows=observed['phase']['observation']['terminal_observations']
    native={r['terminal_id']:r for r in rows};contacts={p['id']:p for p in audit['terminal_contacts']}
    if len(native)!=len(rows):raise ValueError('Duplicate output native terminal observations')
    if any(contacts[t]['net']!='REF_B' or contacts[t]['contact_status']!='resolved'
           or native[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(native[t]['net_ids'])!=1 for t in tids):
        raise ValueError('Exact existing output drain contacts required')
    net=native[tids[0]]['net_ids'];group=contacts[tids[0]]['conductive_group_id']
    if (native[tids[1]]['net_ids']!=net or contacts[tids[1]]['conductive_group_id']!=group
            or {t for t,r in native.items() if r['net_ids']==net}!=set(tids)
            or {t for t,r in contacts.items() if r.get('conductive_group_id')==group}!=set(tids)):
        raise ValueError('Only the accepted output D/D group may support the new stack')
    allowed={sid for row in audit['conductive_islands'] if row['conductive_group_id']==group for sid in row['source_shape_ids']}
    if (rail['id'] not in allowed or rail.get('instance_id')!=cid+'.m_out_ref_ser'
            or rail['layer_id']!=rule['masks']['Metal3']):raise ValueError('Exact series drain rail required')
    rows=[]
    for shape in shapes:
        if shape['id'] not in allowed or shape['layer_id'] not in (rule['masks']['Metal3'],rule['masks']['Metal3_filler']):continue
        polygon=database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=dbu,
            native_dbu_um=observed['request_binding']['dbu_um'])
        support=full_polygon_support(polygon,observed['native_regions'],symbol='metal3_con')
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=net:
            raise ValueError('Allowed lower-group polygon lacks exact current native support')
        rows.append({'object_id':shape['id'],**support})
    if rail['id'] not in {r['object_id'] for r in rows}:raise ValueError('Full lower rail support absent')
    return {'terminal_ids':tids,'native_net_ids':net,'allowed_metal3_objects':rows,
            'scope':'Exact original output drain BEOL group only; no body/RF qualification'}


def apply_output_drain_stack(scene,manifest,gds_path,*,pdk_source,source_observation,output_assessment,omit_via4=False):
    """Explicit output-D stack; old input singleton and all previous routes stay intact."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    if type(omit_via4) is not bool:raise ValueError('Explicit diagnostic omission required')
    if manifest.get('output_drain_topmetal_access') is not None:raise ValueError('Source access candidate is immutable')
    bridge=manifest.get('body_metal3_bridge',{})
    if bridge.get('status')!='generated_body_metal3_bridge' or bridge.get('final_beol_group_count')!=1:
        raise ValueError('Preserved completed body-metal bridge candidate required')
    rule=rules(pdk_source);stack=process_stack.manifest(pdk_source);target=Path(gds_path)
    current=deepcopy(scene);out=deepcopy(manifest);cid=manifest['component_id'];tid=cid+'.'+OUTPUT_DEVICE+'.D'
    observed=source_observation
    if (output_assessment['request_binding']!=observed['request_binding']
            or output_assessment.get('observed_connection_and_prior_relations') is not True
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=manifest['design_revision_id']
            or observed['request_binding']['top_cell']!=scene['source']['top_cell']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=target.read_bytes()):
        raise ValueError('Exact accepted output05 native source and prior-route evidence required')
    previous=manifest.get('output_reference_shunt_route',{})
    if previous.get('generator_version')!=OUTPUT_SHUNT_VERSION or previous.get('status')!='generated_output_reference_shunt_access':
        raise ValueError('Preserved output-reference D/D source recipe required')
    dbu=scene['source']['precision_m']*1e6
    if abs(dbu-rule['grid_um'])>1e-9:raise ValueError('Exact source process grid required')
    layers={row['name']:row for row in stack['layers']}
    for name in rule['masks']:
        if name.endswith('_filler'):continue
        if f'gds:{layers[name]["gds_layer"]}:0'!=rule['masks'][name]:raise ValueError('Stack/deck mask disagreement')
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pin=next(p for p in normalized['terminals'] if p['id']==tid)
    if pin['circuit_binding']['pin']!='d' or pin['circuit_binding']['net']!='REF_B':raise ValueError('Exact output reference series drain required')
    def candidate(value,extra=()):
        mf=deepcopy(normalized);mf['terminals']+=list(extra)
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build','design_revision_id':manifest['design_revision_id'],
            'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current),cid)
    contact=next(p for p in before['terminal_contacts'] if p['id']==tid)
    if contact['contact_status']!='resolved' or before['unexpected_multinet_groups']:raise ValueError('Source contact not admitted')
    allowed={sid for island in before['conductive_islands'] if island['conductive_group_id']==contact['conductive_group_id'] for sid in island['source_shape_ids']}
    shapes=list(physical_design.component_shapes(candidate(current),cid))
    selected=[s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['Metal3'] and s.get('instance_id')==cid+'.'+OUTPUT_DEVICE]
    if len(selected)!=1 or selected[0].get('holes_um'):raise ValueError('One exact source-owned Metal3 rail required')
    rail=selected[0];polygon=process_routing._polygon(rail['outer_um'],[],dbu)
    if polygon.area()!=polygon.bbox().area():raise ValueError('Reviewed source rail must be a rectangle')
    box=polygon.bbox();center=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
    value=proposal(center,rule);regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    source_support=validate_output_stack_source(before,observed,shapes,rail,rule=rule,dbu=dbu)
    errors=screen(value,source_metal3=pya.Region(polygon),allowed_source_ids=allowed,
        shape_regions=regions,rule=rule,dbu=dbu,bounds=current['bounds_um'])
    report={'generator_version':OUTPUT_STACK_VERSION,'source_terminal_id':tid,'intended_net':'REF_B','source_rail':deepcopy(rail),
        'source_observation_binding':deepcopy(observed['request_binding']),'source_native_support':source_support,
        'rules':rule,'proposal':value,'screen_diagnostics':errors,'status':'blocked','source_geometry_modified':False,
        'diagnostic_omitted_cut':'Via4' if omit_via4 else None,'native_extraction':'not_run','physical_qualified':False,
        'body_access_verified':False,'hard_ground_return_verified':False,'external_ground_connected':False,
        'ownership':'external_access_partition_pending',
        'limitations':['One internal finite conductor stack; not an external excitation port',
            'Full DRC/LVS/PEX, reliability/current limits and RF behavior remain unqualified','Other D/S and hard returns remain unrouted']}
    out['output_drain_topmetal_access']=report
    if errors:return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell']);name='output_drain_topmetal_access_'+('missing_via4' if omit_via4 else 'complete')
    if kl.cell(name) is not None:raise ValueError('Source access cell already exists')
    cell=kl.create_cell(name)
    for layer,points in value['polygons_um'].items():
        if omit_via4 and layer=='Via4':continue
        cell.shapes(kl.layer(layers[layer]['gds_layer'],0)).insert(process_routing._polygon(points,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Source access output already exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=OUTPUT_STACK_VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='output_drain_rf_topmetal_stack_pending_extraction'
    query={'id':cid+'.'+OUTPUT_DEVICE+'.output_drain_topmetal_landing','device_id':cid+'.'+OUTPUT_DEVICE,'terminal':'output_drain_topmetal_landing',
        'physical_layer_id':layers['TopMetal2']['id'],'layer':'TopMetal2','polygon_um':value['polygons_um']['TopMetal2'],
        'anchor_um':value['center_um'],'position_m':[v*1e-6 for v in value['center_um']],
        'circuit_binding':{'device':OUTPUT_DEVICE,'pin':'d','net':'REF_B','physical_net_verified':False},
        'scope':'Internal conductor query only; not a source/load/wave port'}
    after=process_routing.audit_component(candidate(updated,[query]),cid)
    after_shapes=list(physical_design.component_shapes(candidate(updated),cid))
    new_ids={s['id'] for s in after_shapes if s['cell_path'].rsplit(':',1)[-1]==name
        and s['layer_id'] in {rule['masks'][via] for via,_,_ in CHAIN}}
    new_vias=[v for v in after['via_continuity'] if v['id'] in new_ids]
    old_after={**after,'via_continuity':[v for v in after['via_continuity'] if v['id'] not in new_ids]}
    try:
        _same_partition(before,after)
        original_vias=validate_reference_vias(before,old_after,before_shapes=shapes,after_shapes=after_shapes,dbu=dbu)
    except ValueError as error:
        report.update(reason='REOPENED_SOURCE_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    contacts={p['id']:p for p in after['terminal_contacts']};landing=contacts[query['id']]
    same=landing.get('conductive_group_id')==contacts[tid].get('conductive_group_id')
    if landing['contact_status']!='resolved' or same==omit_via4 or len(new_vias)!=(3 if omit_via4 else 4) or not all(v['conductive_union_admitted'] for v in new_vias):
        report.update(reason='REOPENED_STACK_CONTROL_REJECTED',rejected_candidate_gds=str(path));return current,out
    baseline=target.with_name('phase-cell-before-output-drain-topmetal.gds')
    if baseline.exists():raise FileExistsError('Source access baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    report.update(status='generated_output_drain_missing_via4_control' if omit_via4 else 'generated_output_drain_topmetal_stack',
        source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),source_partition_preserved=True,
        via_continuity=new_vias,original_via_preservation=original_vias,upper_terminal=query,beol_source_to_landing_connected=same,
        source_geometry_intentionally_incomplete=omit_via4,adoptable=False)
    return updated,out


def assess_output_drain_stack(observed,manifest,scene,*,baseline_observation,pdk_source):
    """Full native lower/upper polygons plus invariant prior terminal partition."""
    import pya
    from . import extraction_database as database
    record=manifest['output_drain_topmetal_access'];baseline=baseline_observation;cid=manifest['component_id']
    tid=cid+'.m_out_ref_ser.D';other=cid+'.m_out_ref_sh.D';omitted=record.get('diagnostic_omitted_cut')=='Via4'
    expected_status='generated_output_drain_missing_via4_control' if omitted else 'generated_output_drain_topmetal_stack'
    if (record['generator_version']!=OUTPUT_STACK_VERSION or record['status']!=expected_status
            or record.get('diagnostic_omitted_cut') not in (None,'Via4') or record['source_terminal_id']!=tid
            or record['intended_net']!='REF_B' or record['source_observation_binding']!=baseline['request_binding']
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact distinct output stack/current baseline evidence required')
    rule=rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    expected=proposal(record['proposal']['center_um'],rule)
    if record['rules']!=rule or record['proposal']!=expected or record['upper_terminal']['polygon_um']!=expected['polygons_um']['TopMetal2']:
        raise ValueError('Output stack proposal differs from local source rules')
    def region(outer,holes=()):return pya.Region(process_routing._polygon(outer,list(holes),dbu))
    rail=record['source_rail'];matches=[s for s in scene['flattened_shapes'] if s['layer_id']==rule['masks']['Metal3']
        and s.get('instance_id')==cid+'.m_out_ref_ser' and s.get('ownership')==rail.get('ownership')
        and s['cell_path']==rail['cell_path'] and (region(s['outer_um'],s['holes_um'])^region(rail['outer_um'],rail['holes_um'])).is_empty()]
    if len(matches)!=1:raise ValueError('Exact current output rail occurrence/ownership differs')
    name='output_drain_topmetal_access_'+('missing_via4' if omitted else 'complete')
    shapes=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==name]
    polygons={layer:p for layer,p in expected['polygons_um'].items() if not(omitted and layer=='Via4')}
    if len(shapes)!=len(polygons):raise ValueError('Output stack mask inventory differs')
    for layer,points in polygons.items():
        matches=[s for s in shapes if s['layer_id']==rule['masks'][layer] and s.get('ownership')=='passive_em_pending'
            and (region(s['outer_um'],s['holes_um'])^region(points)).is_empty()]
        if len(matches)!=1:raise ValueError('Output stack actual polygon or ownership differs')
    old_rows=baseline['phase']['observation']['terminal_observations'];new_rows=observed['phase']['observation']['terminal_observations']
    old={r['terminal_id']:r for r in old_rows};new={r['terminal_id']:r for r in new_rows}
    if len(old)!=len(old_rows) or len(new)!=len(new_rows) or set(old)!=set(new):raise ValueError('Prior native terminal inventory differs')
    if (old[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(old[tid]['net_ids'])!=1
            or old[tid]['net_ids']!=old[other]['net_ids']):raise ValueError('Prior merged output drains unsupported')
    preserved=True
    for a in old:
        if old[a]['status']!=new[a]['status'] or len(old[a]['net_ids'])!=len(new[a]['net_ids']):preserved=False
        for b in old:
            oa,ob=old[a]['net_ids'],old[b]['net_ids'];na,nb=new[a]['net_ids'],new[b]['net_ids']
            if len(oa)==len(ob)==1 and (len(na)!=1 or len(nb)!=1 or (oa==ob)!=(na==nb)):preserved=False
    def support(outer,holes,symbol,rows):
        polygon=database.source_polygon_dbu(outer,holes,source_dbu_um=dbu,native_dbu_um=observed['request_binding']['dbu_um'])
        return full_polygon_support(polygon,rows,symbol=symbol)
    lower=support(rail['outer_um'],rail['holes_um'],'metal3_con',observed['native_regions'])
    upper=support(expected['polygons_um']['TopMetal2'],[],'topmetal2_con',observed['native_regions'])
    supported=(all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in (lower,upper))
        and lower['net_ids']==new[tid]['net_ids']==new[other]['net_ids'])
    same=supported and lower['net_ids']==upper['net_ids']
    old_nets={r['net_ids'][0] for r in new_rows if len(r['net_ids'])==1}
    isolated_control=not omitted or supported and upper['net_ids'][0] not in old_nets
    local=manifest['local_reference_return']['return_sheet']
    return_support=support(local['outer_um'],local['holes_um'],'metal1_con',observed['phase']['observation']['contact_regions'])
    return_preserved=(return_support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
        and return_support['net_ids']==new[cid+'.m_in_ref_sh.S']['net_ids'] and return_support['net_ids']!=lower['net_ids'])
    input_preserved=(observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET'
        and observed['source_rail_support']['net_ids']==new[cid+'.m_in_ref_ser.S']['net_ids']
        and observed['source_rail_support']['net_ids']!=lower['net_ids'])
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in (
        'parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    count=len(observed['phase']['observation']['saved_inventory']['devices'])
    return {'schema':'metahz.rfic-output-drain-stack-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'lower_rail_support':lower,'upper_landing_support':upper,
        'diagnostic_omitted_cut':record['diagnostic_omitted_cut'],'output_drain_to_landing_same_saved_net':same,
        'missing_cut_upper_isolated_from_prior_terminals':isolated_control if omitted else None,
        'prior_terminal_partition_preserved':preserved,'prior_gate_body_finger_relations_preserved':prior,
        'prior_input_access_preserved':input_preserved,'prior_local_return_preserved':return_preserved,
        'local_return_sheet_support':return_support,'device_count':count,
        'expected_topology_observed':supported and same!=omitted and isolated_control and preserved and prior
            and input_preserved and return_preserved and count==48,
        'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Internal output drain stack only; no line output, parent port, body-domain or RF qualification'}


def apply(scene,manifest,gds_path,*,pdk_source,omit_via4=False):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    if type(omit_via4) is not bool:raise ValueError('Explicit diagnostic omission required')
    if manifest.get('source_topmetal_access') is not None:raise ValueError('Source access candidate is immutable')
    bridge=manifest.get('body_metal3_bridge',{})
    if bridge.get('status')!='generated_body_metal3_bridge' or bridge.get('final_beol_group_count')!=1:
        raise ValueError('Preserved completed body-metal bridge candidate required')
    rule=rules(pdk_source);stack=process_stack.manifest(pdk_source);target=Path(gds_path)
    current=deepcopy(scene);out=deepcopy(manifest);cid=manifest['component_id'];tid=cid+'.'+DEVICE+'.S'
    dbu=scene['source']['precision_m']*1e6
    if abs(dbu-rule['grid_um'])>1e-9:raise ValueError('Exact source process grid required')
    layers={row['name']:row for row in stack['layers']}
    for name in rule['masks']:
        if name.endswith('_filler'):continue
        if f'gds:{layers[name]["gds_layer"]}:0'!=rule['masks'][name]:raise ValueError('Stack/deck mask disagreement')
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pin=next(p for p in normalized['terminals'] if p['id']==tid)
    if pin['circuit_binding']['pin']!='s' or pin['circuit_binding']['net']!='REF_A':raise ValueError('Exact input reference series source required')
    def candidate(value,extra=()):
        mf=deepcopy(normalized);mf['terminals']+=list(extra)
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build','design_revision_id':manifest['design_revision_id'],
            'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local_master':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local_master','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current),cid)
    contact=next(p for p in before['terminal_contacts'] if p['id']==tid)
    if contact['contact_status']!='resolved' or before['unexpected_multinet_groups']:raise ValueError('Source contact not admitted')
    allowed={sid for island in before['conductive_islands'] if island['conductive_group_id']==contact['conductive_group_id'] for sid in island['source_shape_ids']}
    shapes=list(physical_design.component_shapes(candidate(current),cid))
    selected=[s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['Metal3'] and s.get('instance_id')==cid+'.'+DEVICE]
    if len(selected)!=1 or selected[0].get('holes_um'):raise ValueError('One exact source-owned Metal3 rail required')
    rail=selected[0];polygon=process_routing._polygon(rail['outer_um'],[],dbu)
    if polygon.area()!=polygon.bbox().area():raise ValueError('Reviewed source rail must be a rectangle')
    box=polygon.bbox();center=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
    value=proposal(center,rule);regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    errors=screen(value,source_metal3=pya.Region(polygon),allowed_source_ids=allowed,
        shape_regions=regions,rule=rule,dbu=dbu,bounds=current['bounds_um'])
    report={'generator_version':VERSION,'source_terminal_id':tid,'intended_net':'REF_A','source_rail':deepcopy(rail),
        'rules':rule,'proposal':value,'screen_diagnostics':errors,'status':'blocked','source_geometry_modified':False,
        'diagnostic_omitted_cut':'Via4' if omit_via4 else None,'native_extraction':'not_run','physical_qualified':False,
        'body_access_verified':False,'hard_ground_return_verified':False,'ownership':'external_access_partition_pending',
        'limitations':['One internal finite conductor stack; not an external excitation port',
            'Full DRC/LVS/PEX, reliability/current limits and RF behavior remain unqualified','Other D/S and hard returns remain unrouted']}
    out['source_topmetal_access']=report
    if errors:return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(current['source']['top_cell']);name='source_topmetal_access_'+('missing_via4' if omit_via4 else 'complete')
    if kl.cell(name) is not None:raise ValueError('Source access cell already exists')
    cell=kl.create_cell(name)
    for layer,points in value['polygons_um'].items():
        if omit_via4 and layer=='Via4':continue
        cell.shapes(kl.layer(layers[layer]['gds_layer'],0)).insert(process_routing._polygon(points,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Source access output already exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='source_rf_topmetal_stack_pending_extraction'
    query={'id':cid+'.'+DEVICE+'.source_topmetal_landing','device_id':cid+'.'+DEVICE,'terminal':'source_topmetal_landing',
        'physical_layer_id':layers['TopMetal2']['id'],'layer':'TopMetal2','polygon_um':value['polygons_um']['TopMetal2'],
        'anchor_um':value['center_um'],'position_m':[v*1e-6 for v in value['center_um']],
        'circuit_binding':{'device':DEVICE,'pin':'s','net':'REF_A','physical_net_verified':False},
        'scope':'Internal conductor query only; not a source/load/wave port'}
    after=process_routing.audit_component(candidate(updated,[query]),cid)
    try:_same_partition(before,after)
    except ValueError as error:
        report.update(reason='REOPENED_SOURCE_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    contacts={p['id']:p for p in after['terminal_contacts']};landing=contacts[query['id']]
    same=landing.get('conductive_group_id')==contacts[tid].get('conductive_group_id')
    new_vias=[v for v in after['via_continuity'] if name in v['id']]
    if landing['contact_status']!='resolved' or same==omit_via4 or len(new_vias)!=(3 if omit_via4 else 4) or not all(v['conductive_union_admitted'] for v in new_vias):
        report.update(reason='REOPENED_STACK_CONTROL_REJECTED',rejected_candidate_gds=str(path));return current,out
    baseline=target.with_name('phase-cell-before-source-topmetal.gds')
    if baseline.exists():raise FileExistsError('Source access baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    report.update(status='generated_missing_via4_control' if omit_via4 else 'generated_source_topmetal_stack',
        source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),source_partition_preserved=True,
        via_continuity=new_vias,upper_terminal=query,beol_source_to_landing_connected=same,
        source_geometry_intentionally_incomplete=omit_via4,adoptable=False)
    return updated,out


def full_polygon_support(polygon,regions,*,symbol):
    """Exact complete polygon support over supplied native regions, no probe."""
    import pya
    from .extraction_database import _ring
    def region(value):
        p=pya.Polygon([pya.Point(*xy) for xy in _ring(value['outer_dbu'])])
        for hole in value['holes_dbu']:p.insert_hole([pya.Point(*xy) for xy in _ring(hole)])
        return pya.Region(p)
    query=region(polygon)
    if query.is_empty():raise ValueError('Nonempty source support polygon required')
    by_net={}
    for row in regions:
        if row['native_layer_symbol']==symbol:
            by_net.setdefault(row['net_id'],pya.Region())
            for p in row['polygons']:by_net[row['net_id']]+=region(p)
    matches=sorted(nid for nid,metal in by_net.items() if (query-metal).is_empty())
    return {'status':'FULL_POLYGON_SINGLE_NATIVE_NET' if len(matches)==1 else 'FULL_POLYGON_NATIVE_SUPPORT_UNAVAILABLE_OR_AMBIGUOUS',
        'net_ids':matches,'polygon_dbu':deepcopy(polygon),'native_layer_symbol':symbol,
        'native_domain_id':None,'physical_qualified':False}


def reference_input_geometry(line,port,*,width_um,dbu):
    """The existing straight reference line's input face, never its far end.

    Only the current axis-aligned source recipe is supported. The finite
    overlap is one access width long; the original RF plane is not moved.
    """
    cid=line['id'].rsplit('.',1)[0]
    if (line['id']!=cid+'.tl_ref' or line['branch']!='reference' or line['ownership']!='passive_em'
            or line['layer_id']!='layer.TopMetal2' or line['return_layer_id']!='layer.Metal1'
            or port['id']!=line['id']+'.a' or port['signal_terminal_id']!=line['id']+'.signal_a'
            or port['signal_layer_id']!='process:TopMetal2' or port['return_layer_id']!='process:Metal1'):
        raise ValueError('Exact source-owned reference-line input required')
    points=[[round(v*1e6,9) for v in p] for p in line['centerline_m']]
    if (len(points)!=2 or len(points[0])!=2 or len(points[1])!=2
            or points[0][1]!=points[1][1] or points[1][0]<=points[0][0]
            or abs(line['length_m']*1e6-(points[1][0]-points[0][0]))>1e-8):
        raise ValueError('Only the unchanged straight reference-line recipe is admitted')
    x,y=points[0];length=points[1][0]-x;line_width=line['width_m']*1e6
    if (type(width_um) not in (int,float) or not math.isfinite(width_um) or width_um<=0
            or width_um>=line_width or length<=4*width_um
            or any(abs(v/dbu-round(v/dbu))>1e-6 for v in [x,y,length,line_width/2,width_um/2])):
        raise ValueError('Finite on-grid input contact narrower than the line required')
    plane=port['reference_plane']
    if (plane['normal']!=[-1.,0.,0.] or any(abs(plane['origin_m'][i]*1e6-points[0][i])>1e-8 for i in (0,1))
            or port['integration_path_m'][1]!=plane['origin_m']):
        raise ValueError('Original input reference plane differs from physical line endpoint')
    half=width_um/2
    return {'target_um':[round(x+half,9),y],
        'contact_polygon_um':[[x,y-half],[x+width_um,y-half],[x+width_um,y+half],[x,y+half]],
        'line_polygon_um':[[x,y-line_width/2],[x+length,y-line_width/2],
                           [x+length,y+line_width/2],[x,y+line_width/2]],
        'reference_plane':deepcopy(plane),'line':deepcopy(line),'port':deepcopy(port)}


def plan_reference_input(*,source_polygon,endpoint,shape_regions,source_id,line_id,rule,dbu,bounds,fixed_plan=None,_side='input'):
    """Finite TM2 access, screened against exact polygons and adjacent cuts.

    The line is a routing obstacle except for a narrow outward input corridor.
    A second exact intersection check forbids any contact past the frozen
    input window, including an apparently same-net connection at the output.
    """
    import pya
    def region(points):return pya.Region(process_routing._polygon(points,[],dbu))
    metal=rule['masks']['TopMetal2'];width=rule['metals']['TopMetal2']['width']
    spacing=math.ceil(rule['metals']['TopMetal2']['spacing']/dbu-1e-8)
    source=region(source_polygon);contact=region(endpoint['contact_polygon_um'])
    line=region(endpoint['line_polygon_um']);ids=[s['id'] for s,_ in shape_regions]
    if len(ids)!=len(set(ids)) or source_id==line_id:raise ValueError('Unique exact source/line objects required')
    lookup={s['id']:(s,r) for s,r in shape_regions}
    if source_id not in lookup or line_id not in lookup:raise ValueError('Source endpoint object absent')
    for identity,expected in ((source_id,source),(line_id,line)):
        s,r=lookup[identity]
        if s['layer_id']!=metal or not (r^expected).is_empty():raise ValueError('Source endpoint polygon differs from exact geometry')
    if not (contact-line).is_empty() or not (source&line).is_empty():raise ValueError('Distinct supported endpoint polygons required')
    box=source.bbox();start=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
    if source.area()!=box.area() or box.width()*dbu<width or box.height()*dbu<width:
        raise ValueError('Full rectangular source landing required')
    # Entry from the outward (-x) side only. No expansion of this corridor
    # along the line is allowed, even if a graph search would benefit.
    if _side not in ('input','output'):raise ValueError('Known finite reference access side required')
    x=endpoint['contact_polygon_um'][0][0];y=endpoint['target_um'][1]
    lo,hi=(bounds[0],x+width) if _side=='input' else (x,bounds[2])
    corridor=region([[lo,y-width/2],[hi,y-width/2],[hi,y+width/2],[lo,y+width/2]])
    forbidden=line.sized(spacing)-corridor
    obstacles=[]
    allowed_cuts=[]
    for shape,r in shape_regions:
        if shape['id'] in (source_id,line_id):continue
        lid=shape['layer_id']
        if lid in (metal,rule['masks']['TopMetal2_filler']):
            forbidden+=r.sized(spacing);obstacles.append((shape,r,'FOREIGN_TM2_CLEARANCE'))
        elif lid==rule['masks']['TopVia2']:
            # Existing source stack's cut is allowed only when fully covered
            # by the exact source landing; all other cuts remain obstacles.
            if (r-source).is_empty():allowed_cuts.append(shape['id'])
            else:forbidden+=r.sized(1);obstacles.append((shape,r,'FOREIGN_TOPVIA2_CONTACT'))
    if fixed_plan is None:
        path=process_repair.plan_metal2_path(start,endpoint['target_um'],forbidden=forbidden.merged(),
            bounds=bounds,width_um=width,dbu=dbu)
    else:
        points=fixed_plan['centerline_um']
        if (not isinstance(points,list) or not 2<=len(points)<=200000 or fixed_plan['width_um']!=width
                or any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v)
                    or abs(v/dbu-round(v/dbu))>1e-6 for v in p) for p in points)
                or any(abs(points[k][i]-target[i])>1e-8 for k,target in ((0,start),(-1,endpoint['target_um'])) for i in (0,1))
                or any(a==b or a[0]!=b[0] and a[1]!=b[1] for a,b in zip(points,points[1:]))):
            raise ValueError('Exact frozen finite reference path required')
        length=sum(math.dist(a,b) for a,b in zip(points,points[1:]))
        if abs(length-fixed_plan['length_um'])>1e-8:raise ValueError('Frozen reference path length differs')
        path={'status':'proposed','centerline_um':deepcopy(points),'length_um':length,'validation':'fixed_actual_path'}
    if path['status']!='proposed':return {**path,'polygons_um':[],'screen_diagnostics':[]}
    half=width/2;polygons=[];wire=pya.Region()
    for a,b in zip(path['centerline_um'],path['centerline_um'][1:]):
        p=[[min(a[0],b[0])-half,min(a[1],b[1])-half],[max(a[0],b[0])+half,min(a[1],b[1])-half],
           [max(a[0],b[0])+half,max(a[1],b[1])+half],[min(a[0],b[0])-half,max(a[1],b[1])+half]]
        polygons.append(p);wire+=region(p)
    wire.merge();errors=[]
    if not (wire&line-contact).is_empty():errors.append({'code':'CONTACT_BEYOND_REFERENCE_'+_side.upper()+'_WINDOW'})
    if not (contact-wire).is_empty() or not (source&wire).area()>0:errors.append({'code':'FINITE_ENDPOINT_CONTACT_MISSING'})
    if not wire.width_check(round(width/dbu)).is_empty():errors.append({'code':'ACCESS_WIDTH'})
    if not (wire-region([[bounds[0],bounds[1]],[bounds[2],bounds[1]],[bounds[2],bounds[3]],[bounds[0],bounds[3]]])).is_empty():
        errors.append({'code':'ACCESS_OUTSIDE_FOOTPRINT'})
    if not (wire&(line.sized(spacing)-corridor)).is_empty():errors.append({'code':'ACCESS_LINE_CLEARANCE_OUTSIDE_ENDPOINT'})
    for shape,r,code in obstacles:
        check=wire.sized(spacing) if code=='FOREIGN_TM2_CLEARANCE' else wire
        if not (check&r).is_empty():errors.append({'code':code,'object_ids':[shape['id']]})
    if wire.count()!=1:errors.append({'code':'ACCESS_NOT_ONE_CONNECTED_POLYGON'})
    return {**path,'status':'blocked' if errors else 'proposed','polygons_um':polygons,
        'screen_diagnostics':errors,'allowed_source_cut_ids':allowed_cuts,'width_um':width,
        'contact_only_at_'+_side:not errors,'source_id':source_id,'line_id':line_id}


def reference_output_geometry(line,port,*,input_port,stack,width_um,dbu):
    """Original +x output face, including process-derived signal/return elevations."""
    original=reference_input_geometry(line,input_port,width_um=width_um,dbu=dbu)
    layers={r['name']:r for r in stack['layers']};signal=layers['TopMetal2'];ret=layers['Metal1']
    for name,p,index,normal in [('a',input_port,0,[-1.,0.,0.]),('b',port,-1,[1.,0.,0.])]:
        x,y=line['centerline_m'][index]
        if (p['id']!=line['id']+'.'+name or p['signal_terminal_id']!=line['id']+'.signal_'+name
                or p['return_terminal_id']!=line['id']+'.return_'+name
                or p['signal_layer_id']!=signal['id'] or p['return_layer_id']!=ret['id']
                or p['integration_path_m']!=[[x,y,ret['z_min_m']+ret['thickness_m']],[x,y,signal['z_min_m']]]
                or p['reference_plane']!={'origin_m':[x,y,signal['z_min_m']],'normal':normal,'normal_meaning':'outward geometric boundary normal'}
                or p['reference_impedance_ohm']!=50. or p['reference_impedance_origin']!='characterization convention, not inferred line impedance'
                or p['stack_id']!=stack['stack_id'] or p['positive_voltage']!='signal minus physical Metal1 return'
                or p['current_direction']!='into_component' or p['phasor_convention']!='exp(+jωt)'
                or p['wave_definition']!='rms_real_reference_power'):
            raise ValueError('Original full 3D signal/return reference port differs from process source')
    x,y=[round(v*1e6,9) for v in line['centerline_m'][-1]];half=width_um/2
    return {'target_um':[round(x-half,9),y],'contact_polygon_um':[[x-width_um,y-half],[x,y-half],[x,y+half],[x-width_um,y+half]],
        'line_polygon_um':original['line_polygon_um'],'line':deepcopy(line),'port':deepcopy(port),'input_port':deepcopy(input_port),
        'reference_plane':deepcopy(port['reference_plane'])}


def plan_reference_output(**kwargs):
    return plan_reference_input(**kwargs,_side='output')


def output_route_polygons(plan,*,rule,dbu,conductor_open=False,source_polygon,endpoint):
    """Only NEW access metal is cut; source/line polygons are never modified."""
    import pya
    def region(p):return pya.Region(process_routing._polygon(p,[],dbu))
    wire=pya.Region()
    for p in plan['polygons_um']:wire+=region(p)
    wire.merge()
    if not conductor_open:return {'polygons':[{'outer_um':p,'holes_um':[]} for p in plan['polygons_um']],'gap':None}
    width=plan['width_um'];gap=rule['metals']['TopMetal2']['spacing'];protected=region(source_polygon)+region(endpoint['line_polygon_um'])
    for a,b in zip(plan['centerline_um'],plan['centerline_um'][1:]):
        if math.dist(a,b)<gap+4*width:continue
        axis=0 if a[1]==b[1] else 1;center=[round((a[i]+b[i])/(2*dbu))*dbu for i in (0,1)]
        half=[width/2+dbu,width/2+dbu];half[axis]=gap/2
        p=[[round(center[0]-half[0],9),round(center[1]-half[1],9)],[round(center[0]+half[0],9),round(center[1]-half[1],9)],
           [round(center[0]+half[0],9),round(center[1]+half[1],9)],[round(center[0]-half[0],9),round(center[1]+half[1],9)]]
        cut=region(p)
        if not (cut&protected.sized(round(width/dbu))).is_empty():continue
        opened=(wire-cut).merged()
        if opened.count()!=2:continue
        polygons=[]
        for shape in opened.each():
            polygons.append({'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in shape.each_point_hull()],
                'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in shape.each_point_hole(i)] for i in range(shape.holes())]})
        return {'polygons':polygons,'gap':{'polygon_um':p,'length_um':gap,'rule':'TopMetal2.spacing','scope':'intentional open in new access only'}}
    raise ValueError('No isolated source-rule-sized gap fits the new access')


def validate_reference_partition(before,after,*,source_id,input_id,output_id):
    """Terminal partition check; via geometry is checked separately below."""
    old={p['id']:p.get('conductive_group_id') for p in before['terminal_contacts']}
    new={p['id']:p.get('conductive_group_id') for p in after['terminal_contacts']}
    if (len(old)!=len(before['terminal_contacts']) or len(new)!=len(after['terminal_contacts'])
            or set(old)!=set(new) or before['unexpected_multinet_groups']
            or any(not old.get(i) or not new.get(i) for i in (source_id,input_id,output_id))
            or old[input_id]!=old[output_id] or old[source_id]==old[input_id]):
        raise ValueError('Exact distinct source and existing distributed-line groups required')
    allowed={old[source_id],old[input_id]}
    merged_ids={i for i,g in old.items() if g in allowed}
    # No already-connected shunt or additional source is silently included.
    if merged_ids!={source_id,input_id,output_id}:
        raise ValueError('Selected distributed access would include additional source terminals')
    for a in old:
        if bool(old[a])!=bool(new[a]):raise ValueError('Reference route changed another terminal contact')
        for b in old:
            expected=bool(old[a] and (old[a]==old[b] or {old[a],old[b]}<=allowed))
            if bool(new[a] and new[a]==new[b])!=expected:
                raise ValueError('Reference route changed an unrelated partition or failed to join input')
    conflicts=after['unexpected_multinet_groups']
    if (len(conflicts)!=1 or set(conflicts[0]['terminal_ids'])!=merged_ids
            or set(conflicts[0]['net_labels'])!={'REF_A','REF_B'}):
        raise ValueError('Unexpected conductive join outside exact distributed access relation')
    return {'kind':'finite_access_to_distributed_input','terminal_ids':sorted(merged_ids),
        'raw_unexpected_multinet_groups':deepcopy(conflicts),'generic_audit_acceptance':'pending_scoped_consumer_integration',
        'rf_node_merge':False,'distributed_line_bypass':False,'physical_qualified':False}


def validate_reference_vias(before,after,*,before_shapes,after_shapes,dbu):
    """Match immutable cuts by exact occurrence/mask/DBU polygon, not index.

    Reimport can renumber polygon IDs. Ring winding/start and hole order do
    not change geometry. Duplicate coincident cut occurrences remain
    ambiguous and are rejected, as are any face/admission changes.
    """
    if type(dbu) not in (int,float) or not math.isfinite(dbu) or dbu<=0:
        raise ValueError('Finite positive exact via DBU required')
    def ring(values):
        points=[tuple(round(v/dbu) for v in xy) for xy in values]
        if points[0]==points[-1]:points.pop()
        def rotate(seq):
            i=min(range(len(seq)),key=seq.__getitem__)
            return tuple(seq[i:]+seq[:i])
        return min(rotate(points),rotate(list(reversed(points))))
    def key(shape):
        # Validate finite, on-grid, nonempty polygon before integer lowering.
        process_routing._polygon(shape['outer_um'],shape['holes_um'],dbu)
        if not isinstance(shape.get('cell_path'),str) or not shape['cell_path']:
            raise ValueError('Exact via source occurrence required')
        return (shape['cell_path'],shape['layer_id'],ring(shape['outer_um']),
                tuple(sorted(ring(h) for h in shape['holes_um'])))
    def index(audit,shapes):
        sources={s['id']:s for s in shapes}
        if len(sources)!=len(shapes):raise ValueError('Duplicate source shape IDs in via comparison')
        records={};ids=set()
        for via in audit['via_continuity']:
            if via['id'] in ids or via['id'] not in sources:raise ValueError('Missing or duplicate via source object')
            ids.add(via['id']);identity=key(sources[via['id']])
            if identity in records:raise ValueError('Ambiguous coincident via occurrence')
            records[identity]=via
        return records
    old=index(before,before_shapes);new=index(after,after_shapes)
    if set(old)!=set(new):raise ValueError('Reference access removed, added or changed an exact via cut occurrence')
    bindings=[]
    def faces(via):
        return sorted((c['layer_id'],c['face'],c['cut_fully_covered']) for c in via['contacts'])
    for identity in sorted(old):
        a,b=old[identity],new[identity]
        if (any(a[k]!=b[k] for k in ('via_layer_id','continuity','conductive_union_admitted','design_rule_enclosure_checked'))
                or faces(a)!=faces(b)):
            raise ValueError('Reference access changed an existing via face coverage or admission')
        bindings.append({'before_id':a['id'],'after_id':b['id'],'occurrence':identity[0],'source_layer_id':identity[1],
            'via_layer_id':a['via_layer_id'],'continuity':a['continuity'],
            'conductive_union_admitted':a['conductive_union_admitted'],'face_coverage':[list(face) for face in faces(a)]})
    return {'binding':'exact_source_occurrence_layer_integer_DBU_cut_polygon','dbu_um':dbu,
        'cut_count':len(bindings),'renumbered_count':sum(r['before_id']!=r['after_id'] for r in bindings),
        'all_original_cuts_and_face_admissions_preserved':True,'bindings':bindings,'physical_qualified':False}


def validate_reference_source_contact(audit,source):
    contacts={p['id']:p for p in audit['terminal_contacts']}
    if len(contacts)!=len(audit['terminal_contacts']):raise ValueError('Duplicate source contacts')
    a=contacts[source['source_terminal_id']];b=contacts[source['upper_terminal']['id']]
    if (a['contact_status']!='resolved' or b['contact_status']!='resolved'
            or not a.get('conductive_group_id') or a['conductive_group_id']!=b.get('conductive_group_id')):
        raise ValueError('Actual current source-to-TM2 continuity absent (including missing-cut control)')


def classify_reference_access(scene,manifest,audit,*,component_id):
    """Revalidate actual access masks before classifying one raw DC group.

    No stored status/qualification flag grants a net exception. Missing local
    rule authority, mutated geometry or any additional terminal fails closed.
    This does not run an audit recursively or read a native database.
    """
    import pya
    report=manifest['reference_input_route'];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    if report['status']!='generated_reference_input_access' or report['generator_version']!=REFERENCE_VERSION:
        raise ValueError('Known generated finite reference access required')
    pdk=Path(report['rules']['authority']['rule_table']).resolve(strict=True).parents[3]/'python/sg13g2_pycell_lib'
    rule=rules(pdk)
    if report['rules']!=rule:raise ValueError('Reference access local rule source differs')
    line=next(r for r in manifest['lines'] if r['id']==cid+'.tl_ref')
    port=next(r for r in manifest['ports'] if r['id']==cid+'.tl_ref.a')
    endpoint=reference_input_geometry(line,port,width_um=rule['metals']['TopMetal2']['width'],dbu=dbu)
    if endpoint!=report['endpoint']:raise ValueError('Reference line or original plane changed')
    source=manifest['source_topmetal_access']
    if (source['source_terminal_id']!=cid+'.'+DEVICE+'.S' or source['intended_net']!='REF_A'
            or source['diagnostic_omitted_cut'] is not None
            or report['source_terminal_id']!=source['source_terminal_id']
            or report['destination_terminal_id']!=port['signal_terminal_id']):
        raise ValueError('Reference access endpoint binding changed')
    def region(shape):return pya.Region(process_routing._polygon(shape['outer_um'],shape['holes_um'],dbu))
    route_cell='reference_input_tm2_access_v2'
    shapes=scene['flattened_shapes'];route=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==route_cell]
    base=[s for s in shapes if s not in route]
    def select(points,*,instance=None,ownership=None):
        expected=pya.Region(process_routing._polygon(points,[],dbu))
        found=[s for s in base if s['layer_id']==rule['masks']['TopMetal2'] and (region(s)^expected).is_empty()
            and (instance is None or s.get('instance_id')==instance) and (ownership is None or s.get('ownership')==ownership)]
        if len(found)!=1:raise ValueError('Exact original reference endpoint source polygon unavailable')
        return found[0]
    landing=select(source['upper_terminal']['polygon_um'],instance=report['source_landing']['instance_id'])
    original_line=select(endpoint['line_polygon_um'],ownership='passive_em')
    plan=plan_reference_input(source_polygon=source['upper_terminal']['polygon_um'],endpoint=endpoint,
        shape_regions=[(s,region(s)) for s in base],source_id=landing['id'],line_id=original_line['id'],
        rule=rule,dbu=dbu,bounds=scene['bounds_um'],fixed_plan=report['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=report['plan']['polygons_um']:
        raise ValueError('Current source geometry does not reproduce the finite reference access')
    expected=[pya.Region(process_routing._polygon(p,[],dbu)) for p in plan['polygons_um']]
    if len(route)!=len(expected):raise ValueError('Missing or extra reference access polygons')
    for s in route:
        if s['layer_id']!=rule['masks']['TopMetal2'] or s.get('ownership')!='passive_em_pending':
            raise ValueError('Reference access layer or ownership changed')
        matches=[i for i,r in enumerate(expected) if (region(s)^r).is_empty()]
        if len(matches)!=1:raise ValueError('Reference access mask differs from exact finite path')
        expected.pop(matches[0])
    source_pin=component_id+'.'+DEVICE+'.S'
    pins={p['id']:p for p in audit['terminal_contacts']}
    if pins[source_pin]['net']!='REF_A' or pins[source_pin]['contact_status']!='resolved':
        raise ValueError('Actual source terminal intent/contact differs')
    landing_id=component_id+'.process.'+landing['id']
    islands=[i for i in audit['conductive_islands'] if landing_id in i['source_shape_ids']]
    if len(islands)!=1 or islands[0]['conductive_group_id']!=pins[source_pin]['conductive_group_id']:
        raise ValueError('Physical source-to-landing cut continuity missing')
    terminals={source_pin,component_id+'.tl_ref.signal_a',component_id+'.tl_ref.signal_b'}
    if manifest.get('reference_shunt_route',{}).get('status')=='generated_reference_shunt_access':
        validate_shunt_source_geometry(scene,manifest,audit,component_id=component_id)
        terminals.add(component_id+'.m_in_ref_sh.D')
    if manifest.get('reference_output_route'):
        output_relation=validate_reference_output_geometry(scene,manifest,audit,component_id=component_id)
        if output_relation['connected']:
            terminals.update({component_id+'.m_out_ref_ser.D',component_id+'.m_out_ref_sh.D'})
    conflicts=audit.get('raw_unexpected_multinet_groups',audit['unexpected_multinet_groups'])
    groups=[r for r in conflicts if set(r['terminal_ids'])==terminals and set(r['net_labels'])=={'REF_A','REF_B'}]
    if len(groups)!=1:raise ValueError('Exact distributed-access terminal group absent or includes foreign terminals')
    return {**deepcopy(groups[0]),'kind':'finite_access_to_distributed_input',
        'geometry_validation':'current_exact_masks_contacts_and_original_reference_plane',
        'line_id':component_id+'.tl_ref','access_generator':REFERENCE_VERSION,
        'source_route_object_ids':[component_id+'.process.'+s['id'] for s in route],
        'rf_node_merge':False,'native_evidence_admitted':False,'physical_qualified':False}


def validate_output_stack_geometry(scene,manifest,audit,*,component_id,pdk_source):
    import pya
    r=manifest['output_drain_topmetal_access'];rule=rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    if (r['generator_version']!=OUTPUT_STACK_VERSION or r['status']!='generated_output_drain_topmetal_stack'
            or r['diagnostic_omitted_cut'] is not None or r['source_terminal_id']!=manifest['component_id']+'.m_out_ref_ser.D'
            or r['intended_net']!='REF_B' or r['rules']!=rule or r['proposal']!=proposal(r['proposal']['center_um'],rule)):
        raise ValueError('Exact positive output drain stack required')
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    shapes=scene['flattened_shapes'];cell='output_drain_topmetal_access_complete'
    added=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==cell]
    if len(added)!=len(r['proposal']['polygons_um']):raise ValueError('Output stack mask inventory changed')
    landing=None
    for layer,p in r['proposal']['polygons_um'].items():
        expected=pya.Region(process_routing._polygon(p,[],dbu))
        matched=[s for s in added if s['layer_id']==rule['masks'][layer] and s.get('ownership')=='passive_em_pending'
            and (region(s)^expected).is_empty()]
        if len(matched)!=1:raise ValueError('Output stack exact mask/ownership missing')
        if layer=='TopMetal2':landing=matched[0]
        if layer in rule['vias']:
            via=next((v for v in audit['via_continuity'] if v['id']==component_id+'.process.'+matched[0]['id']),None)
            if via is None or not via['conductive_union_admitted']:raise ValueError('Output stack cut face continuity missing')
    pins={p['id']:p for p in audit['terminal_contacts']};pin=pins[component_id+'.m_out_ref_ser.D']
    groups=[i for i in audit['conductive_islands'] if component_id+'.process.'+landing['id'] in i['source_shape_ids']]
    if pin['net']!='REF_B' or pin['contact_status']!='resolved' or len(groups)!=1 or groups[0]['conductive_group_id']!=pin['conductive_group_id']:
        raise ValueError('Output drain-to-landing physical continuity missing')
    return landing


def validate_reference_output_geometry(scene,manifest,audit,*,component_id):
    """Validate new masks and old group membership before any six-pin exception."""
    import pya
    from . import process_stack
    r=manifest['reference_output_route'];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    opened=r.get('diagnostic_open') is True
    if (type(r.get('diagnostic_open')) is not bool or r['generator_version']!=OUTPUT_ROUTE_VERSION
            or r['status']!=('generated_reference_output_open_control' if opened else 'generated_reference_output_access')):
        raise ValueError('Known finite output access recipe required')
    pdk=Path(r['rules']['authority']['rule_table']).resolve(strict=True).parents[3]/'python/sg13g2_pycell_lib'
    rule=rules(pdk);stack=process_stack.manifest(pdk)
    if rule!=r['rules']:raise ValueError('Output access process rules changed')
    ports=[p for p in manifest['ports'] if p['id'] in (cid+'.tl_ref.a',cid+'.tl_ref.b')]
    if ports!=r['original_ports']:raise ValueError('Original full reference ports changed')
    line=next(l for l in manifest['lines'] if l['id']==cid+'.tl_ref')
    endpoint=reference_output_geometry(line,next(p for p in ports if p['id'].endswith('.b')),
        input_port=next(p for p in ports if p['id'].endswith('.a')),stack=stack,width_um=rule['metals']['TopMetal2']['width'],dbu=dbu)
    if endpoint!=r['endpoint'] or line!=manifest['reference_input_route']['endpoint']['line']:
        raise ValueError('Original distributed line or 3D plane changed')
    validate_output_shunt_geometry(scene,manifest,audit,component_id=component_id)
    landing=validate_output_stack_geometry(scene,manifest,audit,component_id=component_id,pdk_source=pdk)
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    cell='reference_output_tm2_'+('open' if opened else 'complete')+'_v1';shapes=scene['flattened_shapes']
    added=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==cell];base=[s for s in shapes if s not in added]
    line_region=pya.Region(process_routing._polygon(endpoint['line_polygon_um'],[],dbu))
    lines=[s for s in base if s['layer_id']==rule['masks']['TopMetal2'] and s.get('ownership')=='passive_em' and (region(s)^line_region).is_empty()]
    if len(lines)!=1:raise ValueError('Original line drawing unavailable')
    plan=plan_reference_output(source_polygon=manifest['output_drain_topmetal_access']['upper_terminal']['polygon_um'],endpoint=endpoint,
        shape_regions=[(s,region(s)) for s in base],source_id=landing['id'],line_id=lines[0]['id'],rule=rule,dbu=dbu,
        bounds=scene['bounds_um'],fixed_plan=r['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=r['plan']['polygons_um']:raise ValueError('Output route no longer screens')
    installed=output_route_polygons(plan,rule=rule,dbu=dbu,conductor_open=opened,
        source_polygon=manifest['output_drain_topmetal_access']['upper_terminal']['polygon_um'],endpoint=endpoint)
    if installed!=r['installed']:raise ValueError('Output route/gap differs from source recipe')
    expected=[region(s) for s in installed['polygons']]
    if len(added)!=len(expected):raise ValueError('Missing or extra output route polygons')
    for s in added:
        matches=[i for i,p in enumerate(expected) if (region(s)^p).is_empty()]
        if s['layer_id']!=rule['masks']['TopMetal2'] or s.get('ownership')!='passive_em_pending' or len(matches)!=1:
            raise ValueError('Output route polygon/mask/ownership changed')
        expected.pop(matches[0])
    pins={p['id']:p for p in audit['terminal_contacts']}
    selected={component_id+'.'+s for s in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')}
    groups={pins[t]['conductive_group_id'] for t in selected}
    if (None in groups or len(groups)!=(2 if opened else 1)
            or {p['id'] for p in audit['terminal_contacts'] if p.get('conductive_group_id') in groups}!=selected):
        raise ValueError('Output access/control group relation differs or contains foreign terminals')
    ids={sid for row in audit['conductive_islands'] if row['conductive_group_id'] in groups for sid in row['source_shape_ids']}
    group_shapes=[s for s in shapes if component_id+'.process.'+s['id'] in ids]
    # Exact original occurrence/layer/polygons; no unexplained bypass shapes.
    process_repair.preserve_route_ownership({'flattened_shapes':r['original_group_shapes']},
        {'flattened_shapes':deepcopy(group_shapes)},new_route_cell=cell,component_id=cid)
    return {'connected':not opened,'terminal_ids':sorted(selected),'physical_qualified':False}


def plan_reference_shunt(shape_regions,*,endpoint_ids,rule,dbu,bounds,fixed_plan=None):
    """Metal3-only route between two exact existing device-access polygons."""
    import pya
    by_id={s['id']:(s,r) for s,r in shape_regions};masks=rule['source_masks']
    if len(by_id)!=len(shape_regions) or len(set(endpoint_ids))!=2:raise ValueError('Two distinct exact shunt endpoint objects required')
    endpoints=[];centres=[];allowed=pya.Region()
    for identity in endpoint_ids:
        shape,r=by_id[identity];box=r.bbox()
        if (shape['layer_id']!=masks['metal3_drw'] or r.count()!=1 or r.area()!=box.area()
                or min(box.width(),box.height())*dbu<rule['wire_width_um']):
            raise ValueError('Full rectangular admitted Metal3 endpoint required')
        endpoints.append(r);allowed+=r;centres.append([(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2])
    forbidden=pya.Region();obstacles=[];spacing=math.ceil(rule['metal_clearance_um']/dbu-1e-8)
    for shape,r in shape_regions:
        if shape['id'] in endpoint_ids:continue
        if shape['layer_id'] in (masks['metal3_drw'],masks['metal3_filler']):
            forbidden+=r.sized(spacing);obstacles.append((shape,r,True))
        elif shape['layer_id'] in (masks['via2_drw'],masks['via3_drw']) and not (r-allowed).is_empty():
            forbidden+=r.sized(1);obstacles.append((shape,r,False))
    if fixed_plan is None:
        plan=process_repair.plan_metal2_path(centres[0],centres[1],forbidden=forbidden.merged(),bounds=bounds,
            width_um=rule['wire_width_um'],dbu=dbu)
    else:
        points=fixed_plan['centerline_um']
        if (not isinstance(points,list) or not 2<=len(points)<=200000
                or any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v)
                    or abs(v/dbu-round(v/dbu))>1e-6 for v in p) for p in points)
                or any(abs(points[k][i]-centres[j][i])>1e-8 for k,j in ((0,0),(-1,1)) for i in (0,1))
                or any(a==b or a[0]!=b[0] and a[1]!=b[1] for a,b in zip(points,points[1:]))
                or fixed_plan['width_um']!=rule['wire_width_um']):
            raise ValueError('Exact fixed Manhattan source path required')
        length=sum(math.dist(a,b) for a,b in zip(points,points[1:]))
        if abs(length-fixed_plan['length_um'])>1e-8:raise ValueError('Fixed source path length differs')
        plan={'status':'proposed','centerline_um':deepcopy(points),'length_um':length,'validation':'fixed_actual_path'}
    if plan['status']!='proposed':return {**plan,'polygons_um':[],'screen_diagnostics':[]}
    half=rule['wire_width_um']/2;wire=pya.Region();polygons=[]
    for a,b in zip(plan['centerline_um'],plan['centerline_um'][1:]):
        p=[[min(a[0],b[0])-half,min(a[1],b[1])-half],[max(a[0],b[0])+half,min(a[1],b[1])-half],
           [max(a[0],b[0])+half,max(a[1],b[1])+half],[min(a[0],b[0])-half,max(a[1],b[1])+half]]
        polygons.append(p);wire+=pya.Region(process_routing._polygon(p,[],dbu))
    wire.merge();errors=[]
    limit=pya.Region(process_routing._polygon([[bounds[0],bounds[1]],[bounds[2],bounds[1]],
        [bounds[2],bounds[3]],[bounds[0],bounds[3]]],[],dbu))
    if not (wire-limit).is_empty():errors.append({'code':'SHUNT_ROUTE_OUTSIDE_FOOTPRINT'})
    if wire.count()!=1 or any((wire&r).area()<=0 for r in endpoints):errors.append({'code':'SHUNT_FINITE_ENDPOINT_MISSING'})
    if not wire.width_check(round(rule['wire_width_um']/dbu)).is_empty():errors.append({'code':'SHUNT_METAL_WIDTH'})
    if wire.area()*dbu**2<rule['metal_minimum_area_um2']:errors.append({'code':'SHUNT_METAL_AREA'})
    for shape,r,metal in obstacles:
        if not ((wire.sized(spacing) if metal else wire)&r).is_empty():
            errors.append({'code':'SHUNT_FOREIGN_METAL_CLEARANCE' if metal else 'SHUNT_FOREIGN_CUT_CONTACT','object_id':shape['id']})
    return {**plan,'status':'blocked' if errors else 'proposed','polygons_um':polygons,'screen_diagnostics':errors,
        'width_um':rule['wire_width_um'],'new_via_count':0}


def validate_output_shunt_geometry(scene,manifest,audit,*,component_id):
    import pya
    record=manifest['output_reference_shunt_route'];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    if (record['generator_version']!=OUTPUT_SHUNT_VERSION or record['status']!='generated_output_reference_shunt_access'
            or record['terminal_ids']!=[cid+'.m_out_ref_ser.D',cid+'.m_out_ref_sh.D']):
        raise ValueError('Exact source/shunt drain recipe required')
    pdk=Path(manifest['reference_input_route']['rules']['authority']['rule_table']).resolve(strict=True).parents[3]/'python/sg13g2_pycell_lib'
    rule=process_repair.gate_metal3_rules(pdk)
    if record['rules']!=rule:raise ValueError('Shunt metal rule source differs')
    cell='output_reference_shunt_metal3_access_v1';shapes=scene['flattened_shapes']
    route=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==cell]
    base=[s for s in shapes if s not in route]
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    endpoints=[]
    pins={p['id']:p for p in audit['terminal_contacts']}
    for saved,device,pin in zip(record['source_shapes'],('m_out_ref_ser','m_out_ref_sh'),('D','D')):
        matches=[s for s in base if s['layer_id']==rule['source_masks']['metal3_drw']
            and s.get('instance_id')==cid+'.'+device and s['cell_path']==saved['cell_path']
            and s.get('ownership')==saved.get('ownership') and (region(s)^region(saved)).is_empty()]
        if len(matches)!=1:raise ValueError('Exact source-owned shunt endpoint polygon changed')
        terminal=pins[component_id+'.'+device+'.'+pin]
        if terminal['net']!='REF_B' or terminal['contact_status']!='resolved':raise ValueError('Shunt drain/source intent or contact differs')
        groups=[i for i in audit['conductive_islands'] if component_id+'.process.'+matches[0]['id'] in i['source_shape_ids']]
        if len(groups)!=1 or groups[0]['conductive_group_id']!=terminal['conductive_group_id']:
            raise ValueError('Shunt endpoint is not on its actual source terminal group')
        endpoints.append(matches[0]['id'])
    plan=plan_reference_shunt([(s,region(s)) for s in base],endpoint_ids=endpoints,rule=rule,dbu=dbu,
        bounds=scene['bounds_um'],fixed_plan=record['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=record['plan']['polygons_um']:
        raise ValueError('Shunt source geometry no longer reproduces admitted route')
    expected=[pya.Region(process_routing._polygon(p,[],dbu)) for p in plan['polygons_um']]
    if len(route)!=len(expected):raise ValueError('Missing or extra shunt route polygons')
    for s in route:
        if s['layer_id']!=rule['source_masks']['metal3_drw'] or s.get('ownership')!='passive_em_pending':
            raise ValueError('Shunt access ownership or mask changed')
        matches=[i for i,r in enumerate(expected) if (region(s)^r).is_empty()]
        if len(matches)!=1:raise ValueError('Shunt access masks differ from exact path')
        expected.pop(matches[0])
    return True


def validate_shunt_source_geometry(scene,manifest,audit,*,component_id):
    import pya
    record=manifest['reference_shunt_route'];cid=manifest['component_id'];dbu=scene['source']['precision_m']*1e6
    if (record['generator_version']!=SHUNT_VERSION or record['status']!='generated_reference_shunt_access'
            or record['terminal_ids']!=[cid+'.m_in_ref_ser.S',cid+'.m_in_ref_sh.D']):
        raise ValueError('Exact source/shunt drain recipe required')
    pdk=Path(manifest['reference_input_route']['rules']['authority']['rule_table']).resolve(strict=True).parents[3]/'python/sg13g2_pycell_lib'
    rule=process_repair.gate_metal3_rules(pdk)
    if record['rules']!=rule:raise ValueError('Shunt metal rule source differs')
    cell='reference_shunt_metal3_access_v1';shapes=scene['flattened_shapes']
    route=[s for s in shapes if s['cell_path'].rsplit(':',1)[-1]==cell]
    base=[s for s in shapes if s not in route]
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    endpoints=[]
    pins={p['id']:p for p in audit['terminal_contacts']}
    for saved,device,pin in zip(record['source_shapes'],('m_in_ref_ser','m_in_ref_sh'),('S','D')):
        matches=[s for s in base if s['layer_id']==rule['source_masks']['metal3_drw']
            and s.get('instance_id')==cid+'.'+device and s['cell_path']==saved['cell_path']
            and s.get('ownership')==saved.get('ownership') and (region(s)^region(saved)).is_empty()]
        if len(matches)!=1:raise ValueError('Exact source-owned shunt endpoint polygon changed')
        terminal=pins[component_id+'.'+device+'.'+pin]
        if terminal['net']!='REF_A' or terminal['contact_status']!='resolved':raise ValueError('Shunt drain/source intent or contact differs')
        groups=[i for i in audit['conductive_islands'] if component_id+'.process.'+matches[0]['id'] in i['source_shape_ids']]
        if len(groups)!=1 or groups[0]['conductive_group_id']!=terminal['conductive_group_id']:
            raise ValueError('Shunt endpoint is not on its actual source terminal group')
        endpoints.append(matches[0]['id'])
    plan=plan_reference_shunt([(s,region(s)) for s in base],endpoint_ids=endpoints,rule=rule,dbu=dbu,
        bounds=scene['bounds_um'],fixed_plan=record['plan'])
    if plan['status']!='proposed' or plan['polygons_um']!=record['plan']['polygons_um']:
        raise ValueError('Shunt source geometry no longer reproduces admitted route')
    expected=[pya.Region(process_routing._polygon(p,[],dbu)) for p in plan['polygons_um']]
    if len(route)!=len(expected):raise ValueError('Missing or extra shunt route polygons')
    for s in route:
        if s['layer_id']!=rule['source_masks']['metal3_drw'] or s.get('ownership')!='passive_em_pending':
            raise ValueError('Shunt access ownership or mask changed')
        matches=[i for i,r in enumerate(expected) if (region(s)^r).is_empty()]
        if len(matches)!=1:raise ValueError('Shunt access masks differ from exact path')
        expected.pop(matches[0])
    return True


def output_reference_endpoints(component_id,contacts,native):
    """Documented output D/D pins only; neither RF_OUT S nor ground S."""
    return _output_shunt_endpoints(component_id,contacts,native,delay=False)


def _output_shunt_endpoints(component_id,contacts,native,*,delay):
    branch='dly' if delay else 'ref';net='DLY_B' if delay else 'REF_B'
    tids=[component_id+'.m_out_'+branch+'_ser.D',component_id+'.m_out_'+branch+'_sh.D']
    for tid in tids:
        if (contacts[tid]['net']!=net or contacts[tid]['contact_status']!='resolved'
                or native[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(native[tid]['net_ids'])!=1):
            raise ValueError('Exact output '+net+' drain contacts required')
    allowed={native[t]['net_ids'][0] for t in tids}
    members={t for t,r in native.items() if len(r['net_ids'])==1 and r['net_ids'][0] in allowed}
    if len(allowed)!=2 or members!=set(tids):raise ValueError('Output drains must be distinct isolated observed groups')
    return tids


def shunt_route_polygons(plan,*,rule,dbu,source_shapes,conductor_open=False):
    """Cut only the new M3 span with source-backed conservative clearance."""
    import pya
    if type(conductor_open) is not bool or plan.get('status')!='proposed' or plan['width_um']!=rule['wire_width_um']:
        raise ValueError('Actual screened finite M3 route required')
    def region(points,holes=()):return pya.Region(process_routing._polygon(points,list(holes),dbu))
    wire=pya.Region();protected=pya.Region()
    for p in plan['polygons_um']:wire+=region(p)
    for s in source_shapes:protected+=region(s['outer_um'],s['holes_um'])
    wire.merge()
    if wire.count()!=1 or len(source_shapes)!=2:raise ValueError('One finite route between two source rails required')
    if not conductor_open:return {'polygons':[{'outer_um':deepcopy(p),'holes_um':[]} for p in plan['polygons_um']],'gap':None}
    width=rule['wire_width_um'];gap=rule['metal_clearance_um']
    # A removed section cannot cross either old rail, and each remaining
    # piece must retain exactly one endpoint. No endpoint or via is edited.
    for a,b in zip(plan['centerline_um'],plan['centerline_um'][1:]):
        if math.dist(a,b)<gap+4*width:continue
        axis=0 if a[1]==b[1] else 1
        center=[round((a[i]+b[i])/(2*rule['grid_um']))*rule['grid_um'] for i in (0,1)]
        half=[width/2+rule['grid_um'],width/2+rule['grid_um']];half[axis]=gap/2
        points=[[round(center[0]-half[0],9),round(center[1]-half[1],9)],
            [round(center[0]+half[0],9),round(center[1]-half[1],9)],
            [round(center[0]+half[0],9),round(center[1]+half[1],9)],
            [round(center[0]-half[0],9),round(center[1]+half[1],9)]]
        cut=region(points)
        if not (cut&protected.sized(math.ceil(gap/dbu-1e-8))).is_empty():continue
        opened=(wire-cut).merged()
        if opened.count()!=2:continue
        pieces=list(opened.each());ends=[region(s['outer_um'],s['holes_um']) for s in source_shapes]
        memberships=[{i for i,e in enumerate(ends) if (pya.Region(p)&e).area()>0} for p in pieces]
        if sorted([sorted(m) for m in memberships])!=[[0],[1]]:continue
        if any(p.area()*dbu**2<rule['metal_minimum_area_um2'] for p in pieces):continue
        if not opened.width_check(round(width/dbu)).is_empty():continue
        polygons=[{'outer_um':[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hull()],
            'holes_um':[[[round(v.x*dbu,9),round(v.y*dbu,9)] for v in p.each_point_hole(i)] for i in range(p.holes())]} for p in pieces]
        return {'polygons':polygons,'gap':{'polygon_um':points,'length_um':gap,
            'rule':'gate_metal3_rules.metal_clearance_um; conservative Mn.f',
            'scope':'intentional source-rule-sized open in new M3 only'}}
    raise ValueError('No isolated legal gap fits new M3 between preserved endpoint rails')


def route_output_reference_shunt(scene,manifest,gds_path,*,pdk_source,source_observation,return_assessment):
    """Opt-in same-REF_B Metal3 connection; no new via or hard-return tie."""
    return _route_output_shunt(scene,manifest,gds_path,pdk_source=pdk_source,source_observation=source_observation,
        return_assessment=return_assessment,delay=False,conductor_open=False)


def route_output_delay_shunt(scene,manifest,gds_path,*,pdk_source,source_observation,return_assessment,process_assessment,conductor_open=False):
    """Opt-in DLY_B D/D access, with an independent new-metal gap control."""
    binding=process_assessment.get('source_binding',{});native=source_observation['request_binding']
    if (process_assessment.get('schema')!='metahz.ihp-process-rule-result/1'
            or process_assessment.get('rule_set')!='main_core' or process_assessment.get('execution_status')!='PROCESS_COMPLETED'
            or process_assessment.get('rule_status')!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
            or type(process_assessment.get('violation_count')) is not int or process_assessment['violation_count']!=0
            or binding.get('artifact_id')!=native['geometry_artifact_id']
            or binding.get('component_id')!=manifest['component_id']
            or binding.get('design_revision_id')!=manifest['design_revision_id']
            or binding.get('architecture')!=manifest['architecture']):
        raise ValueError('Exact completed positive09 main_core prerequisite required')
    updated,out=_route_output_shunt(scene,manifest,gds_path,pdk_source=pdk_source,source_observation=source_observation,
        return_assessment=return_assessment,delay=True,conductor_open=conductor_open)
    out['output_delay_shunt_route']['prior_process_evidence']={k:deepcopy(process_assessment[k]) for k in
        ('schema','plan_id','source_binding','rule_set','execution_status','rule_status','violation_count')}
    return updated,out


def _route_output_shunt(scene,manifest,gds_path,*,pdk_source,source_observation,return_assessment,delay,conductor_open):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,physical_design,technology
    if type(conductor_open) is not bool or conductor_open and not delay:raise ValueError('Explicit delay-only conductor control required')
    key='output_delay_shunt_route' if delay else 'output_reference_shunt_route'
    version=DELAY_OUTPUT_SHUNT_VERSION if delay else OUTPUT_SHUNT_VERSION
    branch='dly' if delay else 'ref';net='DLY_B' if delay else 'REF_B'
    if manifest.get(key):raise ValueError('Shunt route candidate is immutable')
    cid=manifest['component_id'];target=Path(gds_path);observed=source_observation
    if (return_assessment['request_binding']!=observed['request_binding']
            or return_assessment.get('expected_topology_observed') is not True
            or return_assessment.get('diagnostic_omitted_cut') is not None
            or return_assessment.get('local_shunt_return_same_saved_net') is not True
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=manifest['design_revision_id']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=target.read_bytes()):
        raise ValueError('Exact positive local-return native evidence and unchanged GDS required')
    if delay and (return_assessment.get('schema')!='metahz.rfic-output-local-reference-return-observation/1'
            or return_assessment.get('primitive_inventory_and_terminal_partition_preserved') is not True
            or return_assessment.get('prior_finite_reference_connection_preserved') is not True
            or return_assessment.get('prior_input_local_return_preserved') is not True
            or manifest['output_local_reference_return']['status']!='generated_local_reference_return'
            or manifest['output_local_reference_return']['diagnostic_omitted_cut'] is not None):
        raise ValueError('Positive output return09 and preserved finite reference required')
    stack=process_stack.manifest(pdk_source);rule=process_repair.gate_metal3_rules(pdk_source)
    current=deepcopy(scene);out=deepcopy(manifest);dbu=scene['source']['precision_m']*1e6
    def candidate(value,mf):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current,manifest),cid)
    if before['unexpected_multinet_groups'] or not any(r['status']=='geometrically_classified' for r in before['distributed_access_validation']):
        raise ValueError('Current finite reference connection not geometrically classified')
    contacts={r['id']:r for r in before['terminal_contacts']}
    native={r['terminal_id']:r for r in observed['phase']['observation']['terminal_observations']}
    if len(native)!=len(observed['phase']['observation']['terminal_observations']):
        raise ValueError('Duplicate native output-source terminal observations')
    tids=_output_shunt_endpoints(cid,contacts,native,delay=delay)
    shapes=list(physical_design.component_shapes(candidate(current,manifest),cid));selected=[]
    for tid,device in zip(tids,('m_out_'+branch+'_ser','m_out_'+branch+'_sh')):
        pin=contacts[tid]
        if pin['net']!=net or pin['contact_status']!='resolved':raise ValueError('Actual '+net+' source endpoint missing')
        ids={sid for i in before['conductive_islands'] if i['conductive_group_id']==pin['conductive_group_id'] for sid in i['source_shape_ids']}
        options=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['source_masks']['metal3_drw'] and s.get('instance_id')==cid+'.'+device]
        if len(options)!=1:raise ValueError('One exact source-owned Metal3 rail required per endpoint')
        from . import extraction_database as database
        query=database.source_polygon_dbu(options[0]['outer_um'],options[0]['holes_um'],
            source_dbu_um=dbu,native_dbu_um=observed['request_binding']['dbu_um'])
        support=full_polygon_support(query,observed['native_regions'],symbol='metal3_con')
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=native[tid]['net_ids']:
            raise ValueError('Exact complete endpoint rail lacks current native terminal-net support')
        selected.append(options[0])
    regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    plan=plan_reference_shunt(regions,endpoint_ids=[s['id'] for s in selected],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    record={'generator_version':version,'status':'blocked','source_geometry_modified':False,'terminal_ids':tids,
        'source_observation_binding':deepcopy(observed['request_binding']),'source_shapes':deepcopy(selected),'rules':rule,'plan':plan,
        'new_via_count':0,'ownership':'external_access_partition_pending','native_extraction':'not_run',
        'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,'rf_node_merge':False,
        'external_ground_connected':False,'scope':'Output '+net+' drain-to-drain only; no line output or parent RF_OUT attachment'}
    out[key]=record
    if delay:record['diagnostic_open']=conductor_open
    if plan['status']!='proposed':return current,out
    if delay:
        installed=shunt_route_polygons(plan,rule=rule,dbu=dbu,source_shapes=selected,conductor_open=conductor_open)
        topmetal_mask=rules(pdk_source)['masks']['TopMetal2']
        record.update(diagnostic_open=conductor_open,installed=installed,
            preserved_line_shapes=[deepcopy(s) for s in shapes if s['layer_id']==topmetal_mask and s.get('ownership')=='passive_em'])
    else:installed={'polygons':[{'outer_um':p,'holes_um':[]} for p in plan['polygons_um']]}
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    name=('output_delay_shunt_metal3_'+('open' if conductor_open else 'complete')+'_v1') if delay else 'output_reference_shunt_metal3_access_v1'
    if kl.cell(name) is not None:raise ValueError('Shunt access cell already exists')
    cell=kl.create_cell(name);layer=kl.layer(int(rule['source_masks']['metal3_drw'].split(':')[1]),0)
    for p in installed['polygons']:cell.shapes(layer).insert(process_routing._polygon(p['outer_um'],p['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Shunt access candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=version)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='finite_output_'+('delay' if delay else 'reference')+'_shunt_access_external_parasitics_pending'
    record['status']=('generated_output_delay_shunt_open_control' if conductor_open else 'generated_output_delay_shunt_access') if delay else 'generated_output_reference_shunt_access'
    after=process_routing.audit_component(candidate(updated,out),cid)
    try:
        via_preservation=validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(candidate(updated,out),cid)),dbu=dbu)
        if conductor_open:_same_partition(before,after)
        else:process_repair.validate_gate_route_partition(before,after,tids)
        expected={cid+'.m_in_ref_ser.S',cid+'.m_in_ref_sh.D',cid+'.tl_ref.signal_a',cid+'.tl_ref.signal_b'}
        if delay:expected|={cid+'.m_out_ref_ser.D',cid+'.m_out_ref_sh.D'}
        classified=[r for r in after['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
        if after['unexpected_multinet_groups'] or len(classified)!=1 or set(classified[0]['terminal_ids'])!=expected:raise ValueError('Exact extended distributed access not classified')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_SHUNT_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-output-'+('delay' if delay else 'reference')+'-shunt.gds')
    if baseline.exists():raise FileExistsError('Shunt access baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),
        via_preservation=via_preservation,preserved_distributed_access_relation=classified[0],original_polygons_preserved=True,
        prior_partitions_preserved_except_declared_shunt_merge=True,adoptable=False)
    return updated,out


def assess_output_delay_shunt(observed,manifest,*,baseline_observation):
    """Actual DLY_B pair only; neither RF_OUT, return nor delay line may merge."""
    from . import extraction_database as database
    record=manifest['output_delay_shunt_route'];baseline=baseline_observation;cid=manifest['component_id']
    opened=record['diagnostic_open'];tids=[cid+'.m_out_dly_ser.D',cid+'.m_out_dly_sh.D']
    if (type(opened) is not bool or record['generator_version']!=DELAY_OUTPUT_SHUNT_VERSION
            or record['status']!=('generated_output_delay_shunt_open_control' if opened else 'generated_output_delay_shunt_access')
            or record['terminal_ids']!=tids or record['source_observation_binding']!=baseline['request_binding']
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact distinct delay-output candidate and native09 baseline required')
    def rows(value):
        source=value['phase']['observation']['terminal_observations'];result={p['terminal_id']:p for p in source}
        if len(result)!=len(source):raise ValueError('Duplicate native terminal observation')
        return result
    old=rows(baseline);new=rows(observed)
    if set(old)!=set(new):raise ValueError('Native terminal inventory changed')
    if any(old[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(old[t]['net_ids'])!=1 for t in tids):
        raise ValueError('Baseline delay endpoint support unavailable')
    allowed={old[t]['net_ids'][0] for t in tids}
    if len(allowed)!=2 or {t for t,p in old.items() if len(p['net_ids'])==1 and p['net_ids'][0] in allowed}!=set(tids):
        raise ValueError('Delay D/D baseline includes additional terminals')
    def partition(a,b):
        if set(a)!=set(b):return False
        for x in a:
            if len(a[x])!=len(b[x]):return False
            for y in a:
                if len(a[x])==len(a[y])==1:
                    expected=a[x]==a[y] or not opened and {a[x][0],a[y][0]}<=allowed
                    if len(b[x])!=1 or len(b[y])!=1 or (b[x]==b[y])!=expected:return False
        return True
    pins=all(old[t]['status']==new[t]['status'] for t in old) and partition(
        {t:p['net_ids'] for t,p in old.items()},{t:p['net_ids'] for t,p in new.items()})
    def primitive(value):
        identities=set();terminals={}
        for d in value['phase']['observation']['saved_inventory']['devices']:
            key=(d['id'],d['name'],d['family'],d['raw_locator']['device_id'],d['raw_locator']['transform'],
                tuple(sorted((p['name'],p['value'],p['unit']) for p in d['parameters'])))
            if key in identities:raise ValueError('Ambiguous native primitive')
            identities.add(key)
            for t in d['terminals']:
                identity=(key,t['role'])
                if identity in terminals:raise ValueError('Duplicate primitive role')
                terminals[identity]=[] if t['net_id'] is None else [t['net_id']]
        return identities,terminals
    old_ids,old_pins=primitive(baseline);new_ids,new_pins=primitive(observed)
    primitives=len(old_ids)==len(new_ids)==48 and old_ids==new_ids and partition(old_pins,new_pins)
    def support(s,symbol,value=observed,contact=False):
        polygon=database.source_polygon_dbu(s['outer_um'],s['holes_um'],source_dbu_um=record['rules']['grid_um'],
            native_dbu_um=value['request_binding']['dbu_um'])
        native=value['phase']['observation']['contact_regions'] if contact else value['native_regions']
        return full_polygon_support(polygon,native,symbol=symbol)
    ends=[support(s,'metal3_con') for s in record['source_shapes']]
    wire=[support(s,'metal3_con') for s in record['installed']['polygons']]
    finite=all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in [*ends,*wire])
    endpoints=finite and all(s['net_ids']==new[t]['net_ids'] for s,t in zip(ends,tids))
    joined=endpoints and ends[0]['net_ids']==ends[1]['net_ids']
    selected=set(new[tids[0]]['net_ids']+new[tids[1]]['net_ids'])
    wire_ok=finite and all(set(s['net_ids'])<=selected for s in wire)
    # Include complete original distributed conductors in the partition check;
    # no unqueried delay-plane alias can silently join the repaired drains.
    lines=record['preserved_line_shapes']
    if not lines:raise ValueError('Original finite distributed conductor inventory required')
    old_lines=[support(s,'topmetal2_con',baseline) for s in lines]
    new_lines=[support(s,'topmetal2_con') for s in lines]
    line_ok=all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in [*old_lines,*new_lines])
    line_ok=line_ok and partition({**{t:p['net_ids'] for t,p in old.items()},
        **{'line:'+str(i):s['net_ids'] for i,s in enumerate(old_lines)}},
        {**{t:p['net_ids'] for t,p in new.items()},**{'line:'+str(i):s['net_ids'] for i,s in enumerate(new_lines)}})
    sheet=support(manifest['local_reference_return']['return_sheet'],'metal1_con',contact=True)
    local=(sheet['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and sheet['net_ids']==new[cid+'.m_in_ref_sh.S']['net_ids']
        ==new[cid+'.m_out_ref_sh.S']['net_ids'] and not set(sheet['net_ids'])&selected)
    ref=[cid+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','m_out_ref_ser.D','m_out_ref_sh.D')]
    reference=all(new[t]['status']=='STRICT_INTERIOR_ONE_NATIVE_NET' and new[t]['net_ids']==new[ref[0]]['net_ids'] for t in ref)
    reference=reference and observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET' and not set(new[ref[0]]['net_ids'])&selected
    prior=all(observed['phase']['assessment'].get(k) is True for k in ('parallel_finger_grouping_verified',
        'gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    return {'schema':'metahz.rfic-output-delay-shunt-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'diagnostic_open':opened,
        'endpoint_supports':ends,'new_route_supports':wire,'original_line_supports':new_lines,'local_return_support':sheet,
        'declared_drain_pair_same_saved_net':joined,'prior_partitions_preserved_except_declared_merge':pins,
        'primitive_inventory_and_terminal_partition_preserved':primitives,'original_line_partitions_preserved':line_ok,
        'prior_both_local_returns_preserved':local,'prior_finite_reference_connection_preserved':reference,
        'prior_gate_body_finger_relations_preserved':prior,'device_count':len(new_ids),
        'expected_topology_observed':endpoints and joined!=opened and wire_ok and pins and primitives and line_ok and local and reference and prior,
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'DLY_B device drain pair DC connection only; no delay-line access, RF, LVS/PEX or parent qualification'}


def route_reference_shunt(scene,manifest,gds_path,*,pdk_source,source_observation,reference_assessment):
    """Opt-in same-REF_A Metal3 connection; no new via or hard-return tie."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,physical_design,technology
    if manifest.get('reference_shunt_route'):raise ValueError('Shunt route candidate is immutable')
    cid=manifest['component_id'];target=Path(gds_path);observed=source_observation
    if (reference_assessment['request_binding']!=observed['request_binding']
            or reference_assessment.get('observed_connection_and_prior_relations') is not True
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=manifest['design_revision_id']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=target.read_bytes()):
        raise ValueError('Exact current reference-access native evidence and unchanged GDS required')
    stack=process_stack.manifest(pdk_source);rule=process_repair.gate_metal3_rules(pdk_source)
    current=deepcopy(scene);out=deepcopy(manifest);dbu=scene['source']['precision_m']*1e6
    def candidate(value,mf):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
            'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current,manifest),cid)
    if before['unexpected_multinet_groups'] or not any(r['status']=='geometrically_classified' for r in before['distributed_access_validation']):
        raise ValueError('Current finite reference connection not geometrically classified')
    tids=[cid+'.m_in_ref_ser.S',cid+'.m_in_ref_sh.D'];contacts={r['id']:r for r in before['terminal_contacts']}
    native={r['terminal_id']:r for r in observed['phase']['observation']['terminal_observations']}
    if any(native[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(native[t]['net_ids'])!=1 for t in tids) or native[tids[0]]['net_ids']==native[tids[1]]['net_ids']:
        raise ValueError('Two distinct actual native source contacts required')
    shapes=list(physical_design.component_shapes(candidate(current,manifest),cid));selected=[]
    for tid,device in zip(tids,('m_in_ref_ser','m_in_ref_sh')):
        pin=contacts[tid]
        if pin['net']!='REF_A' or pin['contact_status']!='resolved':raise ValueError('Actual REF_A source endpoint missing')
        ids={sid for i in before['conductive_islands'] if i['conductive_group_id']==pin['conductive_group_id'] for sid in i['source_shape_ids']}
        options=[s for s in shapes if s['id'] in ids and s['layer_id']==rule['source_masks']['metal3_drw'] and s.get('instance_id')==cid+'.'+device]
        if len(options)!=1:raise ValueError('One exact source-owned Metal3 rail required per endpoint')
        from . import extraction_database as database
        query=database.source_polygon_dbu(options[0]['outer_um'],options[0]['holes_um'],
            source_dbu_um=dbu,native_dbu_um=observed['request_binding']['dbu_um'])
        support=full_polygon_support(query,observed['native_regions'],symbol='metal3_con')
        if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=native[tid]['net_ids']:
            raise ValueError('Exact complete endpoint rail lacks current native terminal-net support')
        selected.append(options[0])
    regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    plan=plan_reference_shunt(regions,endpoint_ids=[s['id'] for s in selected],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    record={'generator_version':SHUNT_VERSION,'status':'blocked','source_geometry_modified':False,'terminal_ids':tids,
        'source_observation_binding':deepcopy(observed['request_binding']),'source_shapes':deepcopy(selected),'rules':rule,'plan':plan,
        'new_via_count':0,'ownership':'external_access_partition_pending','native_extraction':'not_run',
        'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,'rf_node_merge':False}
    out['reference_shunt_route']=record
    if plan['status']!='proposed':return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell']);name='reference_shunt_metal3_access_v1'
    if kl.cell(name) is not None:raise ValueError('Shunt access cell already exists')
    cell=kl.create_cell(name);layer=kl.layer(int(rule['source_masks']['metal3_drw'].split(':')[1]),0)
    for p in plan['polygons_um']:cell.shapes(layer).insert(process_routing._polygon(p,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Shunt access candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=SHUNT_VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='finite_reference_shunt_access_external_parasitics_pending'
    record['status']='generated_reference_shunt_access'
    after=process_routing.audit_component(candidate(updated,out),cid)
    try:
        via_preservation=validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(candidate(updated,out),cid)),dbu=dbu)
        process_repair.validate_gate_route_partition(before,after,tids)
        expected={*tids,cid+'.tl_ref.signal_a',cid+'.tl_ref.signal_b'}
        classified=[r for r in after['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
        if len(classified)!=1 or set(classified[0]['terminal_ids'])!=expected:raise ValueError('Exact extended distributed access not classified')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_SHUNT_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-reference-shunt.gds')
    if baseline.exists():raise FileExistsError('Shunt access baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),
        via_preservation=via_preservation,distributed_access_relation=classified[0],original_polygons_preserved=True,
        prior_partitions_preserved_except_declared_shunt_merge=True,adoptable=False)
    return updated,out


def assess_output_reference_shunt(observed,manifest,*,baseline_observation):
    """Only the declared two previous saved-native groups may merge."""
    from . import extraction_database as database
    record=manifest['output_reference_shunt_route'];baseline=baseline_observation;cid=manifest['component_id']
    tids=[cid+'.m_out_ref_ser.D',cid+'.m_out_ref_sh.D']
    if (record['status']!='generated_output_reference_shunt_access' or record['generator_version']!=OUTPUT_SHUNT_VERSION
            or record['terminal_ids']!=tids or record['source_observation_binding']!=baseline['request_binding']
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact distinct shunt candidate and baseline required')
    old_rows=baseline['phase']['observation']['terminal_observations'];new_rows=observed['phase']['observation']['terminal_observations']
    old={r['terminal_id']:r for r in old_rows};new={r['terminal_id']:r for r in new_rows}
    if len(old)!=len(old_rows) or len(new)!=len(new_rows) or set(old)!=set(new):raise ValueError('Native source terminal inventory changed')
    if any(len(old[t]['net_ids'])!=1 or old[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' for t in tids):
        raise ValueError('Baseline native endpoint support incomplete')
    allowed={old[t]['net_ids'][0] for t in tids}
    if len(allowed)!=2 or {t for t,r in old.items() if len(r['net_ids'])==1 and r['net_ids'][0] in allowed}!=set(tids):
        raise ValueError('Additional baseline terminals share proposed shunt endpoints')
    preserved=True
    for a in old:
        if old[a]['status']!=new[a]['status']:preserved=False
        for b in old:
            oa,ob=old[a]['net_ids'],old[b]['net_ids'];na,nb=new[a]['net_ids'],new[b]['net_ids']
            if len(oa)==len(ob)==1:
                expected=oa==ob or {oa[0],ob[0]}<=allowed
                if len(na)!=1 or len(nb)!=1 or (na==nb)!=expected:preserved=False
    supports=[]
    for shape,tid in zip(record['source_shapes'],tids):
        polygon=database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=record['rules']['grid_um'],
            native_dbu_um=observed['request_binding']['dbu_um'])
        support=full_polygon_support(polygon,observed['native_regions'],symbol='metal3_con')
        supports.append({'terminal_id':tid,**support})
    contact=database.source_polygon_dbu(manifest['reference_input_route']['endpoint']['contact_polygon_um'],[],
        source_dbu_um=record['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
    input_support=full_polygon_support(contact,observed['native_regions'],symbol='topmetal2_con')
    local=manifest['local_reference_return']
    if local['status']!='generated_local_reference_return' or local.get('diagnostic_omitted_cut') is not None:
        raise ValueError('Prior positive local return required')
    sheet=local['return_sheet']
    sheet_query=database.source_polygon_dbu(sheet['outer_um'],sheet['holes_um'],
        source_dbu_um=local['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
    return_support=full_polygon_support(sheet_query,observed['phase']['observation']['contact_regions'],symbol='metal1_con')
    return_preserved=(return_support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
        and return_support['net_ids']==new[cid+'.m_in_ref_sh.S']['net_ids']
        and return_support['net_ids']!=new[tids[0]]['net_ids'])
    same=(all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in supports+[input_support])
        and supports[0]['net_ids']==supports[1]['net_ids']==new[tids[0]]['net_ids']==new[tids[1]]['net_ids']
        and input_support['net_ids']==new[cid+'.m_in_ref_ser.S']['net_ids']
        and input_support['net_ids']!=supports[0]['net_ids']
        and observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET')
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in (
        'parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    count=len(observed['phase']['observation']['saved_inventory']['devices'])
    return {'schema':'metahz.rfic-output-reference-shunt-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'endpoint_supports':supports,
        'reference_input_support':input_support,'local_return_sheet_support':return_support,
        'prior_local_return_preserved':return_preserved,'declared_shunt_connection_same_saved_net':same,
        'prior_partitions_preserved_except_declared_merge':preserved,'prior_gate_body_finger_relations_preserved':prior,
        'device_count':count,'observed_connection_and_prior_relations':same and preserved and prior and return_preserved and count==48,
        'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,'rf_node_merge':False,
        'external_ground_connected':False,'scope':'Output drain pair only; original line output remains separate'}


def assess_reference_shunt(observed,manifest,*,baseline_observation):
    """Only the declared two previous saved-native groups may merge."""
    from . import extraction_database as database
    record=manifest['reference_shunt_route'];baseline=baseline_observation;cid=manifest['component_id']
    tids=[cid+'.m_in_ref_ser.S',cid+'.m_in_ref_sh.D']
    if (record['status']!='generated_reference_shunt_access' or record['generator_version']!=SHUNT_VERSION
            or record['terminal_ids']!=tids or record['source_observation_binding']!=baseline['request_binding']
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact distinct shunt candidate and baseline required')
    old_rows=baseline['phase']['observation']['terminal_observations'];new_rows=observed['phase']['observation']['terminal_observations']
    old={r['terminal_id']:r for r in old_rows};new={r['terminal_id']:r for r in new_rows}
    if len(old)!=len(old_rows) or len(new)!=len(new_rows) or set(old)!=set(new):raise ValueError('Native source terminal inventory changed')
    if any(len(old[t]['net_ids'])!=1 or old[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' for t in tids):
        raise ValueError('Baseline native endpoint support incomplete')
    allowed={old[t]['net_ids'][0] for t in tids}
    if len(allowed)!=2 or {t for t,r in old.items() if len(r['net_ids'])==1 and r['net_ids'][0] in allowed}!=set(tids):
        raise ValueError('Additional baseline terminals share proposed shunt endpoints')
    preserved=True
    for a in old:
        if old[a]['status']!=new[a]['status']:preserved=False
        for b in old:
            oa,ob=old[a]['net_ids'],old[b]['net_ids'];na,nb=new[a]['net_ids'],new[b]['net_ids']
            if len(oa)==len(ob)==1:
                expected=oa==ob or {oa[0],ob[0]}<=allowed
                if len(na)!=1 or len(nb)!=1 or (na==nb)!=expected:preserved=False
    supports=[]
    for shape,tid in zip(record['source_shapes'],tids):
        polygon=database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=record['rules']['grid_um'],
            native_dbu_um=observed['request_binding']['dbu_um'])
        support=full_polygon_support(polygon,observed['native_regions'],symbol='metal3_con')
        supports.append({'terminal_id':tid,**support})
    contact=database.source_polygon_dbu(manifest['reference_input_route']['endpoint']['contact_polygon_um'],[],
        source_dbu_um=record['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
    input_support=full_polygon_support(contact,observed['native_regions'],symbol='topmetal2_con')
    same=(all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in supports+[input_support])
        and supports[0]['net_ids']==supports[1]['net_ids']==input_support['net_ids']==new[tids[0]]['net_ids']==new[tids[1]]['net_ids']
        and observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET')
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in (
        'parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    count=len(observed['phase']['observation']['saved_inventory']['devices'])
    return {'schema':'metahz.rfic-reference-shunt-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'endpoint_supports':supports,
        'reference_input_support':input_support,'declared_shunt_connection_same_saved_net':same,
        'prior_partitions_preserved_except_declared_merge':preserved,'prior_gate_body_finger_relations_preserved':prior,
        'device_count':count,'observed_connection_and_prior_relations':same and preserved and prior and count==48,
        'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,'rf_node_merge':False}


def local_return_rules(pdk_source):
    """Source-backed M1/Via1/M2/Via2/M3 lowering; no semiconductor path."""
    metal=process_repair.gate_metal3_rules(pdk_source);v1=process_repair.gate_escape_rules(pdk_source)
    root=Path(v1['source_path']).parent;definitions=(root/'layers_def.drc').read_text();masks={}
    for name in ('metal1_drw','metal2_drw','metal2_filler','metal3_drw','metal3_filler','via1_drw','via2_drw','via3_drw'):
        found=re.findall(r'^'+name+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',definitions,re.M)
        if len(found)!=1:raise ValueError('Unique local return mask source required')
        masks[name]='gds:'+':'.join(found[0])
    connection=root.parents[1]/'lvs/rule_decks/general_connections.lvs'
    text=connection.read_text();required=['connect(metal1_con, via1_drw)','connect(via1_drw, metal2_con)',
        'connect(metal2_con, via2_drw)','connect(via2_drw, metal3_con)']
    if any(s not in text for s in required):raise ValueError('Actual return inter-layer source connections absent')
    values=v1['raw_values_um'];table=json.loads(Path(v1['source_path']).read_text())['drc_rules']
    e1=max(values['V1_c'],values['V1_c1'],values['Mn_c'],values['M2_c1'])
    e2=metal['enclosure_um'];grid=metal['grid_um']
    width=max(values['Mn_a'],math.sqrt(values['Mn_d']),values['V1_a']+2*e1,metal['via_width_um']+2*e2)
    width=math.ceil(width/(2*grid)-1e-9)*2*grid
    return {'grid_um':grid,'masks':masks,'metal3_rules':metal,'via1_rules':v1,
        'via1_width_um':values['V1_a'],'via2_width_um':metal['via_width_um'],
        'via1_enclosure_um':e1,'via2_enclosure_um':e2,'metal2_pad_um':width,
        'metal3_pad_um':metal['pad_width_um'],'metal2_clearance_um':metal['metal_clearance_um'],
        'via1_clearance_um':max(float(table['V1_b']),float(table['V1_b1'])),
        'via2_clearance_um':metal['via_clearance_um'],'connection_source':str(connection),
        'connection_expressions':required,'scope':'Finite local metal return only; full DRC/LVS/RF and external ground unqualified'}


def local_return_stack(center,rule):
    if len(center)!=2 or any(type(v) not in (int,float) or not math.isfinite(v)
            or abs(v/rule['grid_um']-round(v/rule['grid_um']))>1e-6 for v in center):
        raise ValueError('Exact on-grid finite return landing required')
    def square(width):
        x,y=center;h=width/2
        return [[round(x-h,9),round(y-h,9)],[round(x+h,9),round(y-h,9)],
                [round(x+h,9),round(y+h,9)],[round(x-h,9),round(y+h,9)]]
    return {'center_um':list(center),'polygons_um':{'via1_drw':square(rule['via1_width_um']),
        'metal2_drw':square(rule['metal2_pad_um']),'via2_drw':square(rule['via2_width_um']),
        'metal3_drw':square(rule['metal3_pad_um'])}}


def screen_local_return_stack(value,*,return_shape_id,shape_regions,rule,dbu,bounds):
    import pya
    if value!=local_return_stack(value['center_um'],rule):raise ValueError('Exact source-derived local return stack required')
    regions={k:pya.Region(process_routing._polygon(p,[],dbu)) for k,p in value['polygons_um'].items()}
    selected=[(s,r) for s,r in shape_regions if s['id']==return_shape_id]
    if len(selected)!=1 or selected[0][0]['layer_id']!=rule['masks']['metal1_drw']:
        raise ValueError('Exact physical Metal1 return sheet required')
    ret=selected[0][1];errors=[]
    def error(code,ids=()):errors.append({'code':code,'object_ids':list(ids)})
    limit=pya.Region(process_routing._polygon([[bounds[0],bounds[1]],[bounds[2],bounds[1]],
        [bounds[2],bounds[3]],[bounds[0],bounds[3]]],[],dbu))
    for name,r in regions.items():
        if not (r-limit).is_empty():error('RETURN_STACK_OUTSIDE_FOOTPRINT',[name])
    for via,lower,upper,enclosure in [('via1_drw',ret,regions['metal2_drw'],rule['via1_enclosure_um']),
            ('via2_drw',regions['metal2_drw'],regions['metal3_drw'],rule['via2_enclosure_um'])]:
        full=regions[via].sized(math.ceil(enclosure/dbu-1e-8))
        if not (full-lower).is_empty():error('RETURN_VIA_LOWER_ENCLOSURE',[via])
        if not (full-upper).is_empty():error('RETURN_VIA_UPPER_ENCLOSURE',[via])
    masks=rule['masks'];clearance=math.ceil(rule['metal2_clearance_um']/dbu-1e-8)
    if regions['metal2_drw'].area()*dbu**2<rule['metal3_rules']['metal_minimum_area_um2']:
        error('RETURN_METAL2_MINIMUM_AREA')
    for shape,r in shape_regions:
        lid=shape['layer_id']
        if lid==masks['metal1_drw'] and shape['id']!=return_shape_id and not (regions['via1_drw']&r).is_empty():
            error('RETURN_FOREIGN_METAL1_CONTACT',[shape['id']])
        for metal in ('metal2','metal3'):
            if lid in (masks[metal+'_drw'],masks[metal+'_filler']) and not (regions[metal+'_drw'].sized(clearance)&r).is_empty():
                error('RETURN_FOREIGN_METAL_CLEARANCE',[shape['id'],metal])
        for via in ('via1','via2'):
            if lid==masks[via+'_drw']:
                if not (regions[via+'_drw'].sized(math.ceil(rule[via+'_clearance_um']/dbu-1e-8))&r).is_empty():
                    error('RETURN_FOREIGN_CUT_SPACING',[shape['id'],via])
                if not (regions['metal2_drw']&r).is_empty():error('RETURN_FOREIGN_METAL2_CUT_CONTACT',[shape['id']])
        if lid==masks['via3_drw'] and not (regions['metal3_drw']&r).is_empty():error('RETURN_FOREIGN_UPPER_CUT_CONTACT',[shape['id']])
    return errors


def return_landing_centres(return_polygon,source_center,*,rule,dbu):
    """Nearest inset point plus source-derived corners/centre, not fixed XY."""
    import pya
    region=pya.Region(process_routing._polygon(return_polygon,[],dbu));box=region.bbox()
    if region.area()!=box.area():raise ValueError('Current generated return sheet must be rectangular')
    margin=max(rule['metal2_pad_um']/2+rule['metal2_clearance_um'],rule['via1_width_um']/2+rule['via1_enclosure_um'])
    low=[math.ceil((v*dbu+margin)/rule['grid_um']-1e-8)*rule['grid_um'] for v in (box.left,box.bottom)]
    high=[math.floor((v*dbu-margin)/rule['grid_um']+1e-8)*rule['grid_um'] for v in (box.right,box.top)]
    if any(low[i]>=high[i] for i in (0,1)):raise ValueError('Return sheet too small for enclosed finite landing')
    nearest=[min(high[i],max(low[i],source_center[i])) for i in (0,1)]
    centre=[round((low[i]+high[i])/(2*rule['grid_um']))*rule['grid_um'] for i in (0,1)]
    result=[]
    for p in [nearest,centre,*[[x,y] for x in (low[0],high[0]) for y in (low[1],high[1])]]:
        value=[round(v,9) for v in p]
        if value not in result:result.append(value)
    return result


def route_local_reference_return(scene,manifest,gds_path,*,pdk_source,source_observation,shunt_assessment,omit_via1=False):
    """Shunt S to existing line-return sheet using only explicit BEOL masks."""
    return _route_local_reference_return(scene,manifest,gds_path,pdk_source=pdk_source,
        source_observation=source_observation,assessment=shunt_assessment,omit_via1=omit_via1,output=False)


def route_output_local_reference_return(scene,manifest,gds_path,*,pdk_source,source_observation,output_assessment,omit_via1=False):
    """Output shunt S to the same finite reference sheet; never external ground."""
    return _route_local_reference_return(scene,manifest,gds_path,pdk_source=pdk_source,
        source_observation=source_observation,assessment=output_assessment,omit_via1=omit_via1,output=True)


def _route_local_reference_return(scene,manifest,gds_path,*,pdk_source,source_observation,assessment,omit_via1,output):
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,physical_design,technology,extraction_database as database
    if type(omit_via1) is not bool:raise ValueError('Explicit missing-cut control flag required')
    key='output_local_reference_return' if output else 'local_reference_return'
    version=OUTPUT_RETURN_VERSION if output else RETURN_VERSION
    device='m_out_ref_sh' if output else 'm_in_ref_sh'
    if manifest.get(key):raise ValueError('Local return candidate is immutable')
    cid=manifest['component_id'];target=Path(gds_path);observed=source_observation
    if (assessment['request_binding']!=observed['request_binding']
            or assessment.get('expected_topology_observed' if output else 'observed_connection_and_prior_relations') is not True
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=manifest['design_revision_id']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=target.read_bytes()):
        raise ValueError('Actual accepted reference source/evidence and unchanged GDS required')
    if output:
        if (assessment.get('schema')!='metahz.rfic-reference-output-observation/1'
                or assessment.get('diagnostic_open') is not False
                or assessment.get('declared_reference_groups_joined') is not True
                or assessment.get('primitive_inventory_and_terminal_partition_preserved') is not True
                or assessment.get('prior_local_return_preserved') is not True
                or manifest['reference_output_route']['status']!='generated_reference_output_access'
                or manifest['reference_output_route']['diagnostic_open'] is not False
                or manifest['local_reference_return']['status']!='generated_local_reference_return'
                or manifest['local_reference_return']['diagnostic_omitted_cut'] is not None):
            raise ValueError('Positive output08 and original local return required')
    stack=process_stack.manifest(pdk_source);rule=local_return_rules(pdk_source);dbu=scene['source']['precision_m']*1e6
    current=deepcopy(scene);out=deepcopy(manifest);tid=cid+'.'+device+'.S';return_id=cid+'.tl_ref.return_'+('b' if output else 'a')
    def candidate(value,mf):
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build','design_revision_id':manifest['design_revision_id'],
            'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current,manifest),cid);pins={p['id']:p for p in before['terminal_contacts']}
    if (before['unexpected_multinet_groups'] or any(pins[t]['net']!='0' or pins[t]['contact_status']!='resolved' for t in (tid,return_id))
            or pins[tid]['conductive_group_id']==pins[return_id]['conductive_group_id']):
        raise ValueError('Distinct actual shunt-source and Metal1 return contacts required')
    shapes=list(physical_design.component_shapes(candidate(current,manifest),cid))
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    regions=[(s,region(s)) for s in shapes]
    allowed={sid for i in before['conductive_islands'] if i['conductive_group_id']==pins[tid]['conductive_group_id'] for sid in i['source_shape_ids']}
    rails=[s for s in shapes if s['id'] in allowed and s['layer_id']==rule['masks']['metal3_drw'] and s.get('instance_id')==cid+'.'+device]
    if len(rails)!=1:raise ValueError('One exact shunt-source Metal3 rail required')
    rail=rails[0];ports=[p for p in manifest['ports'] if p['id'] in (cid+'.tl_ref.a',cid+'.tl_ref.b')]
    if len(ports)!=2:raise ValueError('Both original reference return planes required')
    allowed_return={sid for i in before['conductive_islands'] if i['conductive_group_id']==pins[return_id]['conductive_group_id'] for sid in i['source_shape_ids']}
    returns=[]
    for s,r in regions:
        if s['id'] not in allowed_return or s['layer_id']!=rule['masks']['metal1_drw'] or s.get('ownership')!='passive_em':continue
        if all(any(polygon.inside(pya.Point(round(p['integration_path_m'][0][0]*1e6/dbu),
            round(p['integration_path_m'][0][1]*1e6/dbu))) for polygon in r.each()) for p in ports):returns.append(s)
    if len(returns)!=1:raise ValueError('One exact original Metal1 sheet containing both reference return planes required')
    sheet=returns[0]
    native_rows={r['terminal_id']:r for r in observed['phase']['observation']['terminal_observations']}
    def support(shape,symbol,rows):
        polygon=database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=dbu,
            native_dbu_um=observed['request_binding']['dbu_um'])
        return full_polygon_support(polygon,rows,symbol=symbol)
    rail_support=support(rail,'metal3_con',observed['native_regions'])
    sheet_support=support(sheet,'metal1_con',observed['phase']['observation']['contact_regions'])
    if (rail_support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or sheet_support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
            or native_rows[tid]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or rail_support['net_ids']!=native_rows[tid]['net_ids']
            or rail_support['net_ids']==sheet_support['net_ids']):
        raise ValueError('Actual distinct complete native source rail and return sheet support required')
    if output and (sheet_support['net_ids']!=native_rows[cid+'.m_in_ref_sh.S']['net_ids']
            or native_rows[cid+'.m_in_ref_sh.S']['status']!='STRICT_INTERIOR_ONE_NATIVE_NET'):
        raise ValueError('Existing input local return must support the same complete sheet')
    body_nets={r['source_guard_native_net_id'] for r in observed['phase']['assessment']['body_escape_connections']}
    if None in body_nets or body_nets & set(rail_support['net_ids']+sheet_support['net_ids']):
        raise ValueError('Local return candidate is not distinct from observed body access net')
    box=region(rail).bbox();centre=[(box.left+box.right)*dbu/2,(box.bottom+box.top)*dbu/2]
    record={'generator_version':version,'status':'blocked','source_geometry_modified':False,'terminal_ids':[tid,return_id],
        'source_observation_binding':deepcopy(observed['request_binding']),'source_rail':deepcopy(rail),'return_sheet':deepcopy(sheet),
        'source_rail_native_support':rail_support,'return_sheet_native_support':sheet_support,'rules':rule,'attempts':[],
        'diagnostic_omitted_cut':'Via1' if omit_via1 else None,'new_via_count':1 if omit_via1 else 2,
        'ownership':'external_access_partition_pending','native_extraction':'not_run','physical_qualified':False,
        'body_access_verified':False,'hard_ground_return_verified':False,'external_ground_connected':False,
        'limitations':['Only a local shunt-to-line-return metal connection; no external ground or system return port',
            'Finite access parasitics, full LVS/PEX/RF and body-domain qualification remain pending']}
    out[key]=record;chosen=None
    for point in return_landing_centres(sheet['outer_um'],centre,rule=rule,dbu=dbu):
        value=local_return_stack(point,rule)
        errors=screen_local_return_stack(value,return_shape_id=sheet['id'],shape_regions=regions,rule=rule,dbu=dbu,bounds=scene['bounds_um'])
        attempt={'stack':value,'screen_diagnostics':errors};record['attempts'].append(attempt)
        if errors:continue
        pad={'id':cid+'.proposed_return_m3_pad','layer_id':rule['masks']['metal3_drw'],
            'outer_um':value['polygons_um']['metal3_drw'],'holes_um':[]}
        plan=plan_reference_shunt(regions+[(pad,region(pad))],endpoint_ids=[rail['id'],pad['id']],
            rule=rule['metal3_rules'],dbu=dbu,bounds=scene['bounds_um'])
        attempt['route']=plan
        if plan['status']=='proposed':chosen=(value,plan);break
    if chosen is None:return current,out
    value,plan=chosen;record.update(stack=value,plan=plan)
    name=('output_reference_local_return_' if output else 'reference_local_return_')+('missing_via1' if omit_via1 else 'complete')+'_v1'
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(name) is not None:raise ValueError('Local return cell exists')
    cell=kl.create_cell(name)
    for layer,points in value['polygons_um'].items():
        if omit_via1 and layer=='via1_drw':continue
        cell.shapes(kl.layer(int(rule['masks'][layer].split(':')[1]),0)).insert(process_routing._polygon(points,[],kl.dbu))
    for points in plan['polygons_um']:
        cell.shapes(kl.layer(int(rule['masks']['metal3_drw'].split(':')[1]),0)).insert(process_routing._polygon(points,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Local return candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=version)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='finite_local_reference_return_external_parasitics_pending'
    after=process_routing.audit_component(candidate(updated,out),cid)
    after_shapes=list(physical_design.component_shapes(candidate(updated,out),cid))
    new_ids={s['id'] for s in after_shapes if s['cell_path'].rsplit(':',1)[-1]==name
        and s['layer_id'] in (rule['masks']['via1_drw'],rule['masks']['via2_drw'])}
    new_vias=[v for v in after['via_continuity'] if v['id'] in new_ids]
    old_after={**after,'via_continuity':[v for v in after['via_continuity'] if v['id'] not in new_ids]}
    try:
        original_vias=validate_reference_vias(before,old_after,before_shapes=shapes,after_shapes=after_shapes,dbu=dbu)
        if len(new_vias)!=(1 if omit_via1 else 2) or any(not v['conductive_union_admitted'] for v in new_vias):
            raise ValueError('Both actual lower-stack faces are not covered')
        if omit_via1:_same_partition(before,after)
        else:process_repair.validate_gate_route_partition(before,after,[tid,return_id])
        if output:
            six={cid+'.'+s for s in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')}
            classified=[r for r in after['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
            if after['unexpected_multinet_groups'] or len(classified)!=1 or set(classified[0]['terminal_ids'])!=six:
                raise ValueError('Original six-terminal finite reference access classification changed')
    except ValueError as error:
        record.update(reason='REOPENED_LOCAL_RETURN_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    baseline=target.with_name('phase-cell-before-'+('output-local-return' if output else 'local-return')+'.gds')
    if baseline.exists():raise FileExistsError('Local return baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(status='generated_missing_via1_return_control' if omit_via1 else 'generated_local_reference_return',
        source_geometry_modified=True,baseline_gds=str(baseline),candidate_gds=str(path),original_vias=original_vias,
        new_via_continuity=new_vias,local_beol_return_connected=not omit_via1,original_polygons_preserved=True,adoptable=False)
    return updated,out


def assess_local_reference_return(observed,manifest,*,baseline_observation):
    return _assess_local_reference_return(observed,manifest,baseline_observation=baseline_observation,output=False)


def _assess_local_reference_return(observed,manifest,*,baseline_observation,output):
    from . import extraction_database as database
    record=manifest['output_local_reference_return' if output else 'local_reference_return']
    baseline=baseline_observation;cid=manifest['component_id'];tid=cid+'.'+('m_out_ref_sh.S' if output else 'm_in_ref_sh.S')
    omitted=record.get('diagnostic_omitted_cut')=='Via1'
    if (record['generator_version']!=(OUTPUT_RETURN_VERSION if output else RETURN_VERSION) or record['source_observation_binding']!=baseline['request_binding']
            or record['status']!=('generated_missing_via1_return_control' if omitted else 'generated_local_reference_return')
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact new local return and baseline evidence required')
    old_rows=baseline['phase']['observation']['terminal_observations'];new_rows=observed['phase']['observation']['terminal_observations']
    old={r['terminal_id']:r for r in old_rows};new={r['terminal_id']:r for r in new_rows}
    if len(old)!=len(old_rows) or len(new)!=len(new_rows) or set(old)!=set(new):raise ValueError('Native terminal inventory differs')
    baseline_sheet=record['return_sheet_native_support'];baseline_rail=record['source_rail_native_support']
    if any(s['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' for s in (baseline_sheet,baseline_rail)):
        raise ValueError('Baseline native finite support incomplete')
    allowed=set(baseline_sheet['net_ids']+baseline_rail['net_ids'])
    if len(allowed)!=2 or old[tid]['net_ids']!=baseline_rail['net_ids']:raise ValueError('Baseline return/source distinction missing')
    preserved=True
    for a in old:
        if old[a]['status']!=new[a]['status']:preserved=False
        for b in old:
            oa,ob=old[a]['net_ids'],old[b]['net_ids'];na,nb=new[a]['net_ids'],new[b]['net_ids']
            if len(oa)==len(ob)==1:
                expected=oa==ob or not omitted and {oa[0],ob[0]}<=allowed
                if len(na)!=1 or len(nb)!=1 or (na==nb)!=expected:preserved=False
    def support(shape,symbol,rows):
        polygon=database.source_polygon_dbu(shape['outer_um'],shape['holes_um'],source_dbu_um=record['rules']['grid_um'],
            native_dbu_um=observed['request_binding']['dbu_um'])
        return full_polygon_support(polygon,rows,symbol=symbol)
    rail=support(record['source_rail'],'metal3_con',observed['native_regions'])
    sheet=support(record['return_sheet'],'metal1_con',observed['phase']['observation']['contact_regions'])
    supported=(all(r['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for r in (rail,sheet))
        and new[tid]['status']=='STRICT_INTERIOR_ONE_NATIVE_NET' and new[tid]['net_ids']==rail['net_ids'])
    connected=supported and rail['net_ids']==sheet['net_ids']
    phase=observed['phase']['assessment'];prior=all(phase.get(k) is True for k in (
        'parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    count=len(observed['phase']['observation']['saved_inventory']['devices'])
    return {'schema':'metahz.rfic-local-reference-return-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'source_rail_support':rail,'return_sheet_support':sheet,
        'diagnostic_omitted_cut':record.get('diagnostic_omitted_cut'),'local_shunt_return_same_saved_net':connected,
        'expected_topology_observed':supported and connected!=omitted and preserved and prior and count==48,
        'prior_partitions_preserved_except_declared_local_return':preserved,'prior_gate_body_finger_relations_preserved':prior,
        'device_count':count,'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,
        'external_ground_connected':False,'scope':'Local metal-only return, not global ground/body-domain or RF qualification'}


def assess_output_local_reference_return(observed,manifest,*,baseline_observation):
    """One permitted local return merge; primitive and finite RF planes retained."""
    from . import extraction_database as database
    result=_assess_local_reference_return(observed,manifest,baseline_observation=baseline_observation,output=True)
    result['schema']='metahz.rfic-output-local-reference-return-observation/1'
    r=manifest['output_local_reference_return'];baseline=baseline_observation;cid=manifest['component_id']
    omitted=r['diagnostic_omitted_cut']=='Via1'
    if r['diagnostic_omitted_cut'] not in (None,'Via1'):
        raise ValueError('Exact Via1-only return control required')
    allowed=set(r['return_sheet_native_support']['net_ids']+r['source_rail_native_support']['net_ids'])
    def inventory(value):
        identities=set();pins={}
        for d in value['phase']['observation']['saved_inventory']['devices']:
            key=(d['id'],d['name'],d['family'],d['raw_locator']['device_id'],d['raw_locator']['transform'],
                tuple(sorted((p['name'],p['value'],p['unit']) for p in d['parameters'])))
            if key in identities:raise ValueError('Ambiguous native primitive identity')
            identities.add(key)
            for t in d['terminals']:
                identity=(key,t['role'])
                if identity in pins:raise ValueError('Duplicate primitive terminal role')
                pins[identity]=t['net_id']
        return identities,pins
    old_ids,old=inventory(baseline);new_ids,new=inventory(observed)
    primitives=(len(old_ids)==len(new_ids)==48 and old_ids==new_ids and set(old)==set(new))
    if primitives:
        for a in old:
            if (old[a] is None)!=(new[a] is None):primitives=False
            for b in old:
                if old[a] is None or old[b] is None:continue
                expected=old[a]==old[b] or not omitted and {old[a],old[b]}<=allowed
                if (new[a]==new[b])!=expected:primitives=False
    old_rows={p['terminal_id']:p for p in baseline['phase']['observation']['terminal_observations']}
    rows={p['terminal_id']:p for p in observed['phase']['observation']['terminal_observations']}
    input_return=rows[cid+'.m_in_ref_sh.S'];source=rows[cid+'.m_out_ref_sh.S']
    sheet=result['return_sheet_support']
    existing_return=(input_return['status']=='STRICT_INTERIOR_ONE_NATIVE_NET'
        and old_rows[cid+'.m_in_ref_sh.S']['net_ids']==r['return_sheet_native_support']['net_ids']
        and sheet['net_ids']==input_return['net_ids'])
    def support(points,holes,symbol,contact=False):
        polygon=database.source_polygon_dbu(points,holes,source_dbu_um=r['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
        return full_polygon_support(polygon,observed['phase']['observation']['contact_regions'] if contact else observed['native_regions'],symbol=symbol)
    reference=manifest['reference_output_route']
    line=support(reference['endpoint']['line_polygon_um'],[],'topmetal2_con')
    pads=[support(manifest[name]['upper_terminal']['polygon_um'],[],'topmetal2_con')
        for name in ('source_topmetal_access','output_drain_topmetal_access')]
    paths=[support(p['outer_um'],p['holes_um'],'topmetal2_con') for p in reference['installed']['polygons']]
    # Both original line ports and both device branches must remain on the
    # same saved DC island. REF_A/REF_B remain separate circuit RF planes.
    rf_tids=[cid+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','m_out_ref_ser.D','m_out_ref_sh.D')]
    rf_net=rows[rf_tids[0]]['net_ids']
    reference_ok=(len(rf_net)==1 and all(rows[t]['status']=='STRICT_INTERIOR_ONE_NATIVE_NET' and rows[t]['net_ids']==rf_net for t in rf_tids)
        and all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and s['net_ids']==rf_net for s in [line,*pads,*paths])
        and not set(rf_net)&set(sheet['net_ids']+source['net_ids'])
        and observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET')
    route=[support(p,[],'metal3_con') for p in r['plan']['polygons_um']]
    pad=support(r['stack']['polygons_um']['metal3_drw'],[],'metal3_con')
    route_ok=all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and s['net_ids']==source['net_ids'] for s in [*route,pad])
    body_nets={p['source_guard_native_net_id'] for p in observed['phase']['assessment']['body_escape_connections']}
    distinct_body=(None not in body_nets and bool(body_nets) and not body_nets&set(sheet['net_ids']+source['net_ids']+rf_net))
    result.update(primitive_inventory_and_terminal_partition_preserved=primitives,
        prior_input_local_return_preserved=existing_return,prior_finite_reference_connection_preserved=reference_ok,
        local_return_distinct_from_observed_body=distinct_body,whole_reference_line_support=line,
        reference_landing_supports=pads,reference_access_supports=paths,return_route_supports=route,return_landing_support=pad,
        expected_topology_observed=result['expected_topology_observed'] and primitives and existing_return and reference_ok and route_ok and distinct_body,
        rf_node_merge=False)
    return result


def route_reference_output(scene,manifest,gds_path,*,pdk_source,source_observation,stack_assessment,conductor_open=False):
    """Explicit +x finite output access; open control cuts new metal only."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    if type(conductor_open) is not bool or manifest.get('reference_output_route'):raise ValueError('Explicit immutable output access candidate required')
    cid=manifest['component_id'];target=Path(gds_path);observed=source_observation;source=manifest['output_drain_topmetal_access']
    if (source['status']!='generated_output_drain_topmetal_stack' or source['diagnostic_omitted_cut'] is not None
            or source['source_terminal_id']!=cid+'.m_out_ref_ser.D' or source['intended_net']!='REF_B'
            or stack_assessment['request_binding']!=observed['request_binding'] or stack_assessment['expected_topology_observed'] is not True
            or stack_assessment['diagnostic_omitted_cut'] is not None or stack_assessment['output_drain_to_landing_same_saved_net'] is not True
            or observed['request_binding']['component_id']!=cid or observed['request_binding']['source_revision_id']!=manifest['design_revision_id']
            or Path(observed['phase']['observation']['source_master']).read_bytes()!=target.read_bytes()):
        raise ValueError('Exact positive06 full output stack evidence and unchanged source required')
    rule=rules(pdk_source);stack=process_stack.manifest(pdk_source);dbu=scene['source']['precision_m']*1e6
    current=deepcopy(scene);out=deepcopy(manifest)
    actual_ports=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    if actual_ports!=manifest['ports']:raise ValueError('Original full physical ports differ from actual GDS/process stack')
    ports=[p for p in actual_ports if p['id'] in (cid+'.tl_ref.a',cid+'.tl_ref.b')]
    line=next(l for l in manifest['lines'] if l['id']==cid+'.tl_ref')
    endpoint=reference_output_geometry(line,next(p for p in ports if p['id'].endswith('.b')),
        input_port=next(p for p in ports if p['id'].endswith('.a')),stack=stack,width_um=rule['metals']['TopMetal2']['width'],dbu=dbu)
    def candidate(value,mf):return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build',
        'design_revision_id':manifest['design_revision_id'],'architecture':manifest['architecture'],'process_stack':stack,
        'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
        'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current,manifest),cid)
    if before['unexpected_multinet_groups']:raise ValueError('Baseline contains unclassified conductive joins')
    landing_scene=validate_output_stack_geometry(scene,manifest,before,component_id=cid,pdk_source=pdk_source)
    shapes=list(physical_design.component_shapes(candidate(current,manifest),cid))
    def region(s):return pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))
    landing=next(s for s in shapes if s['id']==cid+'.process.'+landing_scene['id'])
    expected_line=pya.Region(process_routing._polygon(endpoint['line_polygon_um'],[],dbu))
    lines=[s for s in shapes if s['layer_id']==rule['masks']['TopMetal2'] and s.get('ownership')=='passive_em' and (region(s)^expected_line).is_empty()]
    if len(lines)!=1:raise ValueError('One unchanged original reference-line polygon required')
    plan=plan_reference_output(source_polygon=source['upper_terminal']['polygon_um'],endpoint=endpoint,
        shape_regions=[(s,region(s)) for s in shapes],source_id=landing['id'],line_id=lines[0]['id'],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    tids=[cid+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','tl_ref.signal_a','tl_ref.signal_b','m_out_ref_ser.D','m_out_ref_sh.D')]
    pins={p['id']:p for p in before['terminal_contacts']};groups={pins[t]['conductive_group_id'] for t in tids}
    if len(groups)!=2 or {p['id'] for p in before['terminal_contacts'] if p.get('conductive_group_id') in groups}!=set(tids):
        raise ValueError('Exactly original four-plus-two reference groups required')
    ids={sid for row in before['conductive_islands'] if row['conductive_group_id'] in groups for sid in row['source_shape_ids']}
    originals=[deepcopy(s) for s in scene['flattened_shapes'] if cid+'.process.'+s['id'] in ids]
    record={'generator_version':OUTPUT_ROUTE_VERSION,'status':'blocked','source_geometry_modified':False,'diagnostic_open':conductor_open,
        'source_observation_binding':deepcopy(observed['request_binding']),'source_terminal_id':cid+'.m_out_ref_ser.D',
        'destination_terminal_id':cid+'.tl_ref.signal_b','source_landing':deepcopy(landing_scene),'endpoint':endpoint,
        'original_ports':deepcopy(ports),'original_group_shapes':originals,'rules':rule,'plan':plan,
        'rf_node_merge':False,'physical_qualified':False,'external_ground_connected':False,'body_access_verified':False,
        'scope':'Finite reference output access only; no RF, LVS/PEX or parent return qualification'}
    out['reference_output_route']=record
    if plan['status']!='proposed':return current,out
    installed=output_route_polygons(plan,rule=rule,dbu=dbu,conductor_open=conductor_open,source_polygon=source['upper_terminal']['polygon_um'],endpoint=endpoint)
    record['installed']=installed;name='reference_output_tm2_'+('open' if conductor_open else 'complete')+'_v1'
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell'])
    if kl.cell(name) is not None:raise ValueError('Output access cell already exists')
    cell=kl.create_cell(name);layer=kl.layer(int(rule['masks']['TopMetal2'].split(':')[1]),0)
    for shape in installed['polygons']:cell.shapes(layer).insert(process_routing._polygon(shape['outer_um'],shape['holes_um'],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Output access candidate exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=OUTPUT_ROUTE_VERSION)
    for key in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if key in current:updated[key]=deepcopy(current[key])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for s in updated['flattened_shapes']:
        if s['cell_path'].rsplit(':',1)[-1]==name:s['mapping']='finite_reference_output_access_external_parasitics_pending'
    record['status']='generated_reference_output_open_control' if conductor_open else 'generated_reference_output_access'
    after=process_routing.audit_component(candidate(updated,out),cid)
    try:
        via_preservation=validate_reference_vias(before,after,before_shapes=shapes,after_shapes=list(physical_design.component_shapes(candidate(updated,out),cid)),dbu=dbu)
        if conductor_open:_same_partition(before,after)
        else:process_repair.validate_gate_route_partition(before,after,[cid+'.m_out_ref_ser.D',cid+'.tl_ref.signal_b'])
        classified=[r for r in after['distributed_element_dc_paths'] if r.get('kind')=='finite_access_to_distributed_input']
        expected=set(tids[:4] if conductor_open else tids)
        if len(classified)!=1 or set(classified[0]['terminal_ids'])!=expected:raise ValueError('Exact output/control distributed group not classified')
    except ValueError as error:
        record.update(status='blocked',reason='REOPENED_OUTPUT_ACCESS_REJECTED',detail=str(error),rejected_candidate_gds=str(path));return current,out
    backup=target.with_name('phase-cell-before-reference-output.gds')
    if backup.exists():raise FileExistsError('Output access baseline exists')
    backup.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    record.update(source_geometry_modified=True,baseline_gds=str(backup),candidate_gds=str(path),via_preservation=via_preservation,
        raw_distributed_relation=classified[0],original_polygons_preserved=True,reference_planes_unchanged=True,adoptable=False)
    return updated,out


def assess_reference_output(observed,manifest,*,baseline_observation):
    """Expected two-group merge, or unchanged control; full finite native support."""
    from . import extraction_database as database
    r=manifest['reference_output_route'];baseline=baseline_observation;cid=manifest['component_id'];opened=r['diagnostic_open']
    if (r['generator_version']!=OUTPUT_ROUTE_VERSION or type(opened) is not bool
            or r['status']!=('generated_reference_output_open_control' if opened else 'generated_reference_output_access')
            or r['source_observation_binding']!=baseline['request_binding']
            or observed['request_binding']['component_id']!=cid
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Exact output07/current positive06 evidence required')
    old_rows=baseline['phase']['observation']['terminal_observations'];new_rows=observed['phase']['observation']['terminal_observations']
    old={x['terminal_id']:x for x in old_rows};new={x['terminal_id']:x for x in new_rows}
    if len(old)!=len(old_rows) or len(new)!=len(new_rows) or set(old)!=set(new):raise ValueError('Native terminal inventory differs')
    selected={cid+'.'+t for t in ('m_in_ref_ser.S','m_in_ref_sh.D','m_out_ref_ser.D','m_out_ref_sh.D')}
    if any(old[t]['status']!='STRICT_INTERIOR_ONE_NATIVE_NET' or len(old[t]['net_ids'])!=1 for t in selected):
        raise ValueError('Baseline four device endpoints lack unique support')
    allowed={old[t]['net_ids'][0] for t in selected}
    if len(allowed)!=2 or {t for t,p in old.items() if len(p['net_ids'])==1 and p['net_ids'][0] in allowed}!=selected:
        raise ValueError('Baseline contains unexpected members of the reference groups')
    def partition(a,b):
        if set(a)!=set(b):return False
        for x in a:
            if len(a[x])!=len(b[x]):return False
            for y in a:
                if len(a[x])==len(a[y])==1:
                    expected=a[x]==a[y] or not opened and {a[x][0],a[y][0]}<=allowed
                    if len(b[x])!=1 or len(b[y])!=1 or (b[x]==b[y])!=expected:return False
        return True
    preserved=all(old[t]['status']==new[t]['status'] for t in old) and partition(
        {t:p['net_ids'] for t,p in old.items()},{t:p['net_ids'] for t,p in new.items()})
    def primitive_inventory(devices):
        identities=set();terminals={}
        for d in devices:
            # The official RF alias currently reports transform r0*1 0,0 for
            # every MOS finger. Do not invent unique physical occurrences
            # from that transform. Require exact retained native identities;
            # a renumbered inventory needs a separate evidenced correspondence.
            key=(d['id'],d['name'],d['family'],d['raw_locator']['device_id'],d['raw_locator']['transform'],
                tuple(sorted((p['name'],p['value'],p['unit']) for p in d['parameters'])))
            if key in identities:raise ValueError('Ambiguous native primitive identity')
            identities.add(key)
            for t in d['terminals']:
                identity=(key,t['role'])
                if identity in terminals:raise ValueError('Duplicate primitive terminal role')
                terminals[identity]=[] if t['net_id'] is None else [t['net_id']]
        return identities,terminals
    old_devices=baseline['phase']['observation']['saved_inventory']['devices'];devices=observed['phase']['observation']['saved_inventory']['devices']
    old_ids,old_pins=primitive_inventory(old_devices);new_ids,new_pins=primitive_inventory(devices)
    primitive_preserved=len(devices)==len(old_devices)==48 and old_ids==new_ids and partition(old_pins,new_pins)
    def support(p,holes,symbol,rows=None):
        query=database.source_polygon_dbu(p,holes,source_dbu_um=r['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
        return full_polygon_support(query,observed['native_regions'] if rows is None else rows,symbol=symbol)
    stack=manifest['output_drain_topmetal_access'];rail=stack['source_rail']
    lower=support(rail['outer_um'],rail['holes_um'],'metal3_con')
    upper=support(stack['upper_terminal']['polygon_um'],[],'topmetal2_con')
    line=support(r['endpoint']['line_polygon_um'],[],'topmetal2_con')
    contact=support(r['endpoint']['contact_polygon_um'],[],'topmetal2_con')
    route=[support(p['outer_um'],p['holes_um'],'topmetal2_con') for p in r['installed']['polygons']]
    unique=all(s['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' for s in [lower,upper,line,contact,*route])
    source_net=new[cid+'.m_out_ref_ser.D']['net_ids'];input_net=new[cid+'.m_in_ref_ser.S']['net_ids']
    source_ok=lower['net_ids']==upper['net_ids']==source_net==new[cid+'.m_out_ref_sh.D']['net_ids']
    line_ok=line['net_ids']==contact['net_ids']==input_net and observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET'
    joined=unique and source_ok and line_ok and source_net==input_net
    allowed_after=set(source_net+input_net)
    route_ok=unique and all(set(s['net_ids'])<=allowed_after for s in route)
    local=manifest['local_reference_return']['return_sheet']
    ret=support(local['outer_um'],local['holes_um'],'metal1_con',observed['phase']['observation']['contact_regions'])
    return_ok=(ret['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and ret['net_ids']==new[cid+'.m_in_ref_sh.S']['net_ids']
        and not set(ret['net_ids'])&allowed_after)
    prior=all(observed['phase']['assessment'].get(k) is True for k in ('parallel_finger_grouping_verified',
        'gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    return {'schema':'metahz.rfic-reference-output-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'diagnostic_open':opened,'lower_rail_support':lower,
        'output_landing_support':upper,'whole_reference_line_support':line,'output_contact_support':contact,'route_supports':route,
        'local_return_support':ret,'declared_reference_groups_joined':joined,'prior_partitions_preserved_except_declared_merge':preserved,
        'primitive_inventory_and_terminal_partition_preserved':primitive_preserved,'prior_local_return_preserved':return_ok,
        'prior_gate_body_finger_relations_preserved':prior,'device_count':len(devices),
        'expected_topology_observed':unique and source_ok and line_ok and joined!=opened and route_ok and preserved
            and primitive_preserved and return_ok and prior,
        'raw_multinet_findings_retained':deepcopy(r['raw_distributed_relation']),
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'external_ground_connected':False,
        'scope':'Finite reference-line access DC topology/control only; no RF/LVS/PEX qualification'}


def route_reference_input(scene,manifest,gds_path,*,pdk_source,source_observation):
    """Opt-in copy-on-write source landing → original reference-line input."""
    import pya
    from metaclaw_solvers.rfic_amplifier import layout
    from . import process_stack,process_terminals,physical_design,technology
    if manifest.get('reference_input_route') is not None:raise ValueError('Reference access candidate is immutable')
    source=manifest['source_topmetal_access'];cid=manifest['component_id'];target=Path(gds_path)
    observed=source_observation;binding=observed['request_binding'];phase=observed['phase']
    if (source.get('status')!='generated_source_topmetal_stack' or source.get('diagnostic_omitted_cut') is not None
            or source.get('source_terminal_id')!=cid+'.'+DEVICE+'.S' or source.get('intended_net')!='REF_A'
            or observed.get('source_to_landing_relation')!='SAME_SAVED_NATIVE_NET'
            or observed.get('diagnostic_omitted_cut') is not None or observed.get('unavailable_queries')
            or binding['component_id']!=cid or binding['source_revision_id']!=manifest['design_revision_id']
            or binding['top_cell']!=scene['source']['top_cell']
            or observed['source_terminal_id']!=source['source_terminal_id']
            or len(phase['observation']['saved_inventory']['devices'])!=48
            or any(phase['assessment'].get(k) is not True for k in ('parallel_finger_grouping_verified',
                'gate_resistor_anchor_connections_verified','gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))):
        raise ValueError('Exact completed source-stack/gate/body/finger observation required')
    original=Path(phase['observation']['source_master']).resolve(strict=True)
    if original.read_bytes()!=target.read_bytes():raise ValueError('Candidate GDS differs from observed source bytes')
    current=deepcopy(scene);out=deepcopy(manifest);rule=rules(pdk_source);stack=process_stack.manifest(pdk_source)
    dbu=scene['source']['precision_m']*1e6
    normalized=deepcopy(manifest)
    normalized['terminals']=process_terminals.phase_terminals(manifest,target,stack)
    normalized['ports']=process_terminals.line_characterization_ports(manifest,stack,gds_file=target)
    pin=next(p for p in normalized['terminals'] if p['id']==source['source_terminal_id'])
    if pin['circuit_binding']['pin']!='s' or pin['circuit_binding']['net']!='REF_A':
        raise ValueError('Current canonical reference input source binding differs')
    line=next(r for r in normalized['lines'] if r['id']==cid+'.tl_ref')
    port=next(r for r in normalized['ports'] if r['id']==cid+'.tl_ref.a')
    endpoint=reference_input_geometry(line,port,width_um=rule['metals']['TopMetal2']['width'],dbu=dbu)
    def candidate(value,query=False):
        mf=deepcopy(normalized)
        if query:mf['terminals'].append(deepcopy(source['upper_terminal']))
        return {'technology_ref':technology.TECHNOLOGY_ID,'design_id':'local_component_build','design_revision_id':manifest['design_revision_id'],
            'architecture':manifest['architecture'],'process_stack':stack,
            'masters':{'local':{'source_component_id':cid,'kind':'phase_cell','scene':value,'manifest':mf}},
            'components':[{'component_id':cid,'master_id':'local','translation_um':[0.,0.],'rotation_deg':0,'scale':1,'reserved_bounds_um':scene['bounds_um']}]}
    before=process_routing.audit_component(candidate(current),cid)
    queried=process_routing.audit_component(candidate(current,True),cid)
    validate_reference_source_contact(queried,source)
    shapes=list(physical_design.component_shapes(candidate(current),cid))
    regions=[(s,pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],dbu))) for s in shapes]
    def exact(points,ownership=None):
        expected=pya.Region(process_routing._polygon(points,[],dbu))
        matches=[s for s,r in regions if s['layer_id']==rule['masks']['TopMetal2'] and (r^expected).is_empty()
                 and (ownership is None or s.get('ownership')==ownership)]
        if len(matches)!=1:raise ValueError('One exact source-owned endpoint polygon required')
        return matches[0]
    landing=exact(source['upper_terminal']['polygon_um']);line_shape=exact(endpoint['line_polygon_um'],'passive_em')
    plan=plan_reference_input(source_polygon=source['upper_terminal']['polygon_um'],endpoint=endpoint,
        shape_regions=regions,source_id=landing['id'],line_id=line_shape['id'],rule=rule,dbu=dbu,bounds=scene['bounds_um'])
    report={'generator_version':REFERENCE_VERSION,'status':'blocked','source_geometry_modified':False,
        'source_terminal_id':source['source_terminal_id'],'destination_terminal_id':port['signal_terminal_id'],
        'source_observation_binding':deepcopy(binding),'source_database':phase['observation']['source_database'],
        'source_landing':deepcopy(landing),'line_shape':deepcopy(line_shape),'endpoint':endpoint,'plan':plan,'rules':rule,
        'ownership':'external_access_partition_pending','native_extraction':'not_run','rf_node_merge':False,
        'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,
        'limitations':['Finite access conductor has no extracted RF model; original distributed T card is unchanged',
          'Full DRC/LVS/PEX and RF validation remain pending; all other RF and hard-return connections remain incomplete',
          'Generic BEOL multinet finding remains retained; scoped distributed-access consumer acceptance is pending']}
    out['reference_input_route']=report
    if plan['status']!='proposed':return current,out
    kl=pya.Layout();kl.read(str(target));top=kl.cell(scene['source']['top_cell']);name='reference_input_tm2_access_v2'
    if kl.cell(name) is not None:raise ValueError('Reference route cell already exists')
    cell=kl.create_cell(name);layer=kl.layer(int(rule['masks']['TopMetal2'].split(':')[1]),0)
    for points in plan['polygons_um']:cell.shapes(layer).insert(process_routing._polygon(points,[],kl.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));path=target.with_name(name+'.gds')
    if path.exists():raise FileExistsError('Reference route output exists')
    kl.write(str(path));updated=layout.import_gds(path,layout.ASSETS/'SG13G2.xml',top_cell=top.name,source_revision=REFERENCE_VERSION)
    for field in ('parameters','parameter_bounds','component_id','architecture','design_revision_id','coverage','access_variant','body_contract'):
        if field in current:updated[field]=deepcopy(current[field])
    process_repair.preserve_route_ownership(current,updated,new_route_cell=name,component_id=cid)
    for shape in updated['flattened_shapes']:
        if shape['cell_path'].rsplit(':',1)[-1]==name:shape['mapping']='finite_reference_input_access_external_parasitics_pending'
    after=process_routing.audit_component(candidate(updated),cid)
    try:
        via_preservation=validate_reference_vias(before,after,before_shapes=shapes,
            after_shapes=list(physical_design.component_shapes(candidate(updated),cid)),dbu=dbu)
        relation=validate_reference_partition(before,after,source_id=source['source_terminal_id'],
            input_id=port['signal_terminal_id'],output_id=cid+'.tl_ref.signal_b')
    except ValueError as error:
        report.update(reason='REOPENED_REFERENCE_PARTITION_REJECTED',detail=str(error),rejected_candidate_gds=str(path))
        return current,out
    baseline=target.with_name('phase-cell-before-reference-input.gds')
    if baseline.exists():raise FileExistsError('Reference access baseline exists')
    baseline.write_bytes(target.read_bytes());target.write_bytes(path.read_bytes());updated['source']['path']=str(target.resolve())
    report.update(status='generated_reference_input_access',source_geometry_modified=True,baseline_gds=str(baseline),
        candidate_gds=str(path),distributed_access_relation=relation,original_line_and_other_polygons_preserved=True,
        via_preservation=via_preservation,reference_plane_unchanged=True,distributed_line_bypass=False,adoptable=False)
    return updated,out


def assess_reference_observation(observed,manifest,*,baseline_observation):
    """Evaluate saved-native observations; never infer RF behavior from DC."""
    from . import extraction_database as database
    report=manifest['reference_input_route'];baseline=baseline_observation
    if (report['status']!='generated_reference_input_access' or report['generator_version']!=REFERENCE_VERSION
            or report['source_observation_binding']!=baseline['request_binding']
            or report['source_terminal_id']!=observed['source_terminal_id']
            or observed['request_binding']['component_id']!=baseline['request_binding']['component_id']
            or observed['request_binding']['source_revision_id']!=baseline['request_binding']['source_revision_id']
            or observed['request_binding']['geometry_artifact_id']==baseline['request_binding']['geometry_artifact_id']):
        raise ValueError('Distinct current reference route and exact baseline observation required')
    query=database.source_polygon_dbu(report['endpoint']['contact_polygon_um'],[],
        source_dbu_um=report['rules']['grid_um'],native_dbu_um=observed['request_binding']['dbu_um'])
    support=full_polygon_support(query,observed['native_regions'],symbol='topmetal2_con')
    same=(observed['source_to_landing_relation']=='SAME_SAVED_NATIVE_NET'
        and support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
        and support['net_ids']==observed['upper_landing_support']['net_ids'])
    old={r['terminal_id']:r for r in baseline['phase']['observation']['terminal_observations']}
    new={r['terminal_id']:r for r in observed['phase']['observation']['terminal_observations']}
    preserved=(set(old)==set(new)
        and len(old)==len(baseline['phase']['observation']['terminal_observations'])
        and len(new)==len(observed['phase']['observation']['terminal_observations']))
    if preserved:
        for a in old:
            if old[a]['status']!=new[a]['status']:preserved=False;break
            for b in old:
                # Compare only uniquely observed contacts. Unknown queries do
                # not become evidence of a physical open or an allowed join.
                oa,ob=old[a]['net_ids'],old[b]['net_ids'];na,nb=new[a]['net_ids'],new[b]['net_ids']
                if len(oa)==len(ob)==1:
                    if len(na)!=1 or len(nb)!=1 or (oa==ob)!=(na==nb):preserved=False;break
    phase=observed['phase']['assessment']
    prior=all(phase.get(k) is True for k in ('parallel_finger_grouping_verified','gate_resistor_anchor_connections_verified',
        'gate_escape_anchor_connections_verified','body_escape_guard_connections_verified'))
    count=len(observed['phase']['observation']['saved_inventory']['devices'])
    return {'schema':'metahz.rfic-reference-input-observation/1','request_binding':deepcopy(observed['request_binding']),
        'baseline_request_binding':deepcopy(baseline['request_binding']),'input_contact_support':support,
        'source_to_reference_input_relation':'SAME_SAVED_NATIVE_NET' if same else 'NOT_ESTABLISHED',
        'prior_terminal_partition_preserved':preserved,'prior_gate_body_finger_relations_preserved':prior,'device_count':count,
        'observed_connection_and_prior_relations':same and preserved and prior and count==48,
        'raw_distributed_multinet_finding_retained':deepcopy(report['distributed_access_relation']['raw_unexpected_multinet_groups']),
        'rf_node_merge':False,'physical_qualified':False,'body_access_verified':False,'hard_ground_return_verified':False,
        'scope':'Finite source access DC connection to original distributed line input; no RF/PEX/LVS qualification'}


def inspect(job_dir,geometry_root,*,pdk_source):
    """Strict existing candidate readback plus actual full M3/TM2 net regions."""
    import pya
    from metaclaw_core import yaml_io
    from . import extraction_database as database
    from .extraction_queries import _read
    from .extraction_reconciliation import inspect_phase_candidate
    root=Path(job_dir).resolve(strict=True);source=Path(geometry_root).resolve(strict=True)
    phase=inspect_phase_candidate(root,source,body_pin_regions=True)
    request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
    geometry=json.loads((source/'process-geometry.json').read_text())
    instance=next(row for row in geometry['components'] if row['component_id']==request['component_id'])
    master=geometry['masters'][instance['master_id']];report=master['manifest']['source_topmetal_access']
    expected=proposal(report['proposal']['center_um'],rules(pdk_source))
    if report['proposal']!=expected or report['upper_terminal']['polygon_um']!=expected['polygons_um']['TopMetal2']:
        raise ValueError('Native stack readback requires unchanged source-derived proposal')
    rail=report['source_rail'];source_region=pya.Region(process_routing._polygon(rail['outer_um'],rail['holes_um'],request['dbu_um']))
    matches=[s for s in master['scene']['flattened_shapes'] if s['layer_id']==rail['layer_id']
        and s.get('instance_id')==rail.get('instance_id')
        and (pya.Region(process_routing._polygon(s['outer_um'],s['holes_um'],request['dbu_um']))^source_region).is_empty()]
    if len(matches)!=1:raise ValueError('Readback rail is not the exact current source-owned polygon')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=phase['observation']['saved_inventory'];regions=[];unavailable=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
    for symbol in ('metal3_con','topmetal2_con'):
        if symbol not in bindings or sum(row['name']==symbol for row in saved['layers'])!=1:
            unavailable.append({'symbol':symbol,'reason':'SOURCE_BOUND_PERSISTED_LAYER_UNAVAILABLE'});continue
        layer=_read(native,'polygons_by_name',symbol)
        if layer is None:unavailable.append({'symbol':symbol,'reason':'NATIVE_LAYER_UNAVAILABLE'});continue
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat source circuit required')
            for net in _read(circuit,'each_net'):
                shape=_read(native,'shapes_of_net',net,layer,False)
                if shape is None:unavailable.append({'symbol':symbol,'reason':'NATIVE_QUERY_UNAVAILABLE'});continue
                polygons=database._region_polygons(shape,budget)
                if polygons:regions.append({'net_id':f'saved.c{ci}.n{_read(net,"cluster_id")}','native_layer_symbol':symbol,
                    'source_binding':deepcopy(bindings[symbol]),'polygons':polygons,'database_id':request['attempt_id']+'.saved_readback',
                    'circuit_name':request['top_cell'],'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','dbu_um':request['dbu_um']})
    def converted(outer,holes=()):return database.source_polygon_dbu(outer,list(holes),
        source_dbu_um=master['scene']['source']['precision_m']*1e6,native_dbu_um=request['dbu_um'])
    lower=full_polygon_support(converted(rail['outer_um'],rail['holes_um']),regions,symbol='metal3_con')
    upper=full_polygon_support(converted(expected['polygons_um']['TopMetal2']),regions,symbol='topmetal2_con')
    old=next(row for row in phase['observation']['terminal_observations'] if row['terminal_id']==report['source_terminal_id'])
    supported=(not unavailable and lower['status']==upper['status']=='FULL_POLYGON_SINGLE_NATIVE_NET'
        and old['status']=='STRICT_INTERIOR_ONE_NATIVE_NET' and old['net_ids']==lower['net_ids'])
    relation='NOT_ESTABLISHED' if not supported else 'SAME_SAVED_NATIVE_NET' if lower['net_ids']==upper['net_ids'] else 'DISTINCT_SAVED_NATIVE_NETS'
    return {'schema':'metahz.rfic-source-topmetal-observation/1','request_binding':phase['assessment']['request_binding'],
        'phase':phase,'source_terminal_id':report['source_terminal_id'],'source_rail_support':lower,
        'upper_landing_support':upper,'source_to_landing_relation':relation,'native_regions':regions,'unavailable_queries':unavailable,
        'diagnostic_omitted_cut':report['diagnostic_omitted_cut'],'body_access_verified':False,'physical_qualified':False,
        'scope':'Exact full source/landing conductor polygons; not RF, PEX, DRC/LVS, external port or hard-return qualification'}
