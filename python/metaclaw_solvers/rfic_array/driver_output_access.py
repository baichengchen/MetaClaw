"""Opt-in finite buffer-X Via1/M2 landings on the admitted private parent.

No selector wire, body connection, supply, timing or RF behavior is added.
All file-level entrypoints belong inside the existing owned software campaign.
"""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import json
import math
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import phase_driver_parent as baseline,channel_layout as layout
from . import process_repair as repair,phase_return_join,phase_delay_branch as shapes_api
from . import physical_rf_access as access,extraction_database as database
from . import extraction_request,extraction_backend,channel_observations

SCHEMA='metahz.rfic-driver-output-access/1'
VERSION='ihp-driver-output-via1-20261004-v1'
CELL='driver_output_via1_metal2_v1'
TERMINALS=('control_driver_ch_00.SEL.X','control_driver_ch_00.SEL_N.X')
CONTROLS=(None,0,1)


def rules(pdk_source):
    lower=phase_return_join.rules(pdk_source);upper=repair.gate_metal2_rules(pdk_source)
    escape=repair.gate_escape_rules(pdk_source)
    if lower['grid_um']!=upper['grid_um'] or lower['grid_um']!=escape['grid_um']:
        raise ValueError('Actual source grids disagree')
    if lower['masks']['via1_drw']!=upper['source_masks']['via1_drw']:
        raise ValueError('Actual Via1 source declarations disagree')
    return {'lower':lower,'upper':upper,'escape':escape}


def _region(shape,dbu):return shapes_api._region(shape,dbu)


def _shape(identity,layer,region,dbu):
    rows=database._region_polygons(region,[database.MAX_POLYGONS,database.MAX_VERTICES])
    if len(rows)!=1:raise ValueError('One exact connected source polygon required')
    row=rows[0]
    return {'id':identity,'layer_id':layer,'outer_um':[[round(v*dbu,12) for v in p] for p in row['outer_dbu']],
        'holes_um':[[[round(v*dbu,12) for v in p] for p in ring] for ring in row['holes_dbu']]}


def _plain(identity,layer,points):
    return {'id':identity,'layer_id':layer,'outer_um':deepcopy(points),'holes_um':[],
        'ownership':'external_access_partition_pending'}


def _poly(shape,dbu):
    return database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=dbu,native_dbu_um=dbu)


def _select(terminal,shapes,regions,*,rule,dbu):
    import pya
    if terminal['id'] not in TERMINALS or terminal['terminal']!='X' or not terminal['native_net_id']:
        raise ValueError('Actual finite driver X source/native identity required')
    lower=rule['lower']['masks']['metal1_drw'];pin=pya.Region()
    for polygon in terminal['polygons']:
        if polygon['layer']!='Metal1':raise ValueError('Original buffer X Metal1 pin required')
        pin+=_region(polygon,dbu)
    if pin.is_empty():raise ValueError('Whole source X pin union required')
    matches=[s for s in shapes if s['layer_id']==lower and (pin-_region(s,dbu)).is_empty()]
    if len(matches)!=1:raise ValueError('One complete source Metal1 island must cover the full X pin')
    selected=matches[0]
    support=access.full_polygon_support(_poly(selected,dbu),regions,symbol='metal1_con')
    if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=[terminal['native_net_id']]:
        raise ValueError('Whole original X island lacks unique matching native support')
    return selected,support


def _screen(proposal,source,shapes,*,rule,dbu,bounds):
    lower=rule['lower'];upper=rule['upper'];escape=rule['escape']
    ids={'metal1':lower['masks']['metal1_drw'],'metal2':upper['source_masks']['metal2_drw'],'via1':lower['masks']['via1_drw']}
    regions=[(s,_region(s,dbu)) for s in shapes];source_m1=_region(source,dbu)
    errors=repair.screen_gate_escape(proposal,shape_regions=regions,source_m1=source_m1,allowed={source['id']},
        dbu=dbu,bounds=bounds,layer_ids=ids,via2_id=upper['source_masks']['via2_drw'],cont_id=lower['masks']['cont_drw'],rules=escape)
    m1=_region(_plain('m1',ids['metal1'],proposal['metal1']),dbu);m2=_region(_plain('m2',ids['metal2'],proposal['metal2']),dbu)
    added=m1-source_m1
    for shape,r in regions:
        if shape['id']==source['id']:continue
        if shape['layer_id'] in (ids['metal1'],lower['masks']['metal1_filler']):
            if not (added.sized(math.ceil(lower['clearance_um']/dbu-1e-9))&r).is_empty():
                errors.append({'code':'NEW_M1_FOREIGN_DRAWING_OR_FILLER','object_id':shape['id']})
        if shape['layer_id'] in (ids['metal2'],upper['source_masks']['metal2_filler']):
            if not (m2.sized(math.ceil(upper['wide_clearance_um']/dbu-1e-9))&r).is_empty():
                errors.append({'code':'NEW_M2_FOREIGN_DRAWING_OR_FILLER','object_id':shape['id']})
        if shape['layer_id'] in (ids['via1'],lower['masks']['cont_drw']) and not (added&r).is_empty():
            errors.append({'code':'EXISTING_LOWER_CUT_FACE_CHANGED','object_id':shape['id']})
    whole=(m1+source_m1).merged()
    if (not whole.width_check(round(lower['width_um']/dbu)).is_empty()
        or not whole.notch_check(round(lower['values']['M1_b']/dbu)).is_empty()):
        errors.append({'code':'LOWER_WIDTH_OR_SELF_NOTCH'})
    if (not m2.width_check(round(upper['width_um']/dbu)).is_empty()
        or not m2.notch_check(round(upper['raw_values']['Mn_b']/dbu)).is_empty()):
        errors.append({'code':'UPPER_WIDTH_OR_SELF_NOTCH'})
    return errors


def plan(terminals,shapes,regions,*,rule,dbu,bounds):
    """Plan both independent landings, screening the first as an obstacle."""
    if [t['id'] for t in terminals]!=list(TERMINALS) or len({s['id'] for s in shapes})!=len(shapes):
        raise ValueError('Two ordered source X terminals and unique original shapes required')
    if len({t['native_net_id'] for t in terminals})!=2:raise ValueError('Original output nets must be distinct')
    layout.conversion_factor(rule['escape']['grid_um'],dbu)
    active=deepcopy(shapes);landings=[];diagnostics=[]
    for index,terminal in enumerate(terminals):
        source,support=_select(terminal,shapes,regions,rule=rule,dbu=dbu)
        selected=None;rejected=[]
        # Actual LEF rectangles only. No bounding box of the whole pin union.
        for pi,polygon in enumerate(terminal['polygons']):
            if polygon.get('holes_um'):continue
            xs=[p[0] for p in polygon['outer_um']];ys=[p[1] for p in polygon['outer_um']]
            pin={'polygon_um':polygon['outer_um'],'position_m':[(min(xs)+max(xs))/2*1e-6,(min(ys)+max(ys))/2*1e-6]}
            try:candidates=repair.gate_escape_candidates(pin,rule['escape'])
            except ValueError as error:
                rejected.append({'source_pin_polygon_index':pi,'code':'SOURCE_RECTANGLE_UNSUITABLE','detail':str(error)});continue
            for proposal in candidates:
                errors=_screen(proposal,source,active,rule=rule,dbu=dbu,bounds=bounds)
                if errors:
                    rejected.append({'source_pin_polygon_index':pi,'center_um':proposal['center_um'],'errors':errors});continue
                selected={'terminal_id':terminal['id'],'source_island':deepcopy(source),'source_native_support':support,
                    'source_pin_polygon_index':pi,'proposal':proposal,'ownership':'external_access_partition_pending'};break
            if selected is not None:break
        if selected is None:
            diagnostics.append({'code':'NO_LEGAL_DRIVER_X_ESCAPE','terminal_id':terminal['id'],'rejected':rejected})
            return {'status':'blocked','landings':landings,'diagnostics':diagnostics}
        landings.append(selected)
        for kind,layer in [('metal1',rule['lower']['masks']['metal1_drw']),('via1',rule['lower']['masks']['via1_drw']),('metal2',rule['upper']['source_masks']['metal2_drw'])]:
            active.append(_plain(f'new_driver_escape_{index}_{kind}',layer,selected['proposal'][kind]))
    return {'status':'proposed','landings':landings,'diagnostics':[],
        'long_route_added':False,'physical_qualified':False}


def installed(plan,rule,omit_via1=None):
    if omit_via1 is not None and (type(omit_via1) is not int or omit_via1 not in (0,1)):
        raise ValueError('Control removes exactly one new output Via1')
    if plan.get('status')!='proposed' or len(plan['landings'])!=2:raise ValueError('Two screened output landings required')
    result=[]
    for i,landing in enumerate(plan['landings']):
        for kind,layer in [('metal1',rule['lower']['masks']['metal1_drw']),('via1',rule['lower']['masks']['via1_drw']),('metal2',rule['upper']['source_masks']['metal2_drw'])]:
            if kind=='via1' and omit_via1==i:continue
            result.append(_plain(f'driver_escape_{i}_{kind}',layer,landing['proposal'][kind]))
    return result


def _admit(parent_root,native_job,readback,rule_result,pdk_source):
    parent_root=Path(parent_root).resolve(strict=True);native_job=Path(native_job).resolve(strict=True)
    report=baseline.inspect_native(native_job,parent_root,pdk_source=pdk_source)
    return _admitted_report(parent_root,readback,rule_result,report)


def _admitted_report(parent_root,readback,rule_result,report):
    """Compare a freshly recomputed report and recollect its selected rules."""
    parent_root=Path(parent_root)
    retained=layout._read(Path(readback).resolve(strict=True)/'native-observation.json')
    original=deepcopy(retained);selected=original.pop('selected_process_result',None)
    if not same(report,original) or report['expected_unrouted_baseline_observed'] is not True:
        raise ValueError('Exact completed parent19 saved-native baseline required')
    source=baseline._yaml(parent_root/'phase-driver-parent.yaml')
    actual_rules=baseline._collect_rule_result(rule_result,source_layout=parent_root/'parent.gds',top_cell=source['top_cell'],
        source_binding=dict(source['source_binding'],artifact_id=source['artifact_id'],component_id='ch_00'))
    if not same(selected,actual_rules):raise ValueError('Exact current parent selected rules required')
    return source,report


def _source(parent_root,record,observed,pdk_source):
    import pya
    source=pya.Layout();source.read(str(parent_root/'parent.gds'));top=source.cell(record['top_cell'])
    if top is None or source.dbu!=.001:raise ValueError('Exact source parent top/DBU required')
    if source.cell(CELL) is not None:raise ValueError('Source already contains an output-access cell')
    observed_masks,labels=layout._observed(source,top,pya.Trans());fixed={}
    # Materialize the baseline before adding a cell to this Layout. Region
    # iterators must not lazily start observing the later insertion.
    for key,region in observed_masks.items():
        fixed[key]=pya.Region()
        for polygon in region.each():fixed[key].insert(polygon)
    original=(fixed,labels);shapes=[]
    for (layer,datatype),region in sorted(original[0].items()):
        for polygon in region.merged().each():
            shapes.append(_shape(f'original_mask_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(polygon),source.dbu))
    driver=layout._read(Path(record['source_driver_root'])/'driver.json')
    occurrence=next(o for o in record['occurrences'] if o['component_id']==driver['component_id'])
    shift=occurrence['translation_um'];terminals=[]
    for tid in TERMINALS:
        terminal=deepcopy(next(t for t in driver['terminals'] if t['id']==tid))
        for polygon in terminal['polygons']:
            for ring in [polygon['outer_um'],*polygon.get('holes_um',[])]:
                for point in ring:
                    for i in range(2):point[i]=round(point[i]+shift[i],12)
        nets=observed['driver_pin_support'][tid]
        if len(nets)!=1:raise ValueError('Original full X native support unavailable')
        terminal['native_net_id']=nets[0];terminals.append(terminal)
    phase=next(o for o in record['occurrences'] if o['component_id']=='pc_ch_00')
    bounds=[v+phase['translation_um'][i%2] for i,v in enumerate(record['private_placement']['phase_reservation_local_um'])]
    return source,top,original,shapes,terminals,bounds


def _delta(original,current,additions,dbu):
    import pya
    expected={key:r.dup() for key,r in original[0].items()}
    for shape in additions:
        _,layer,datatype=shape['layer_id'].split(':');key=(int(layer),int(datatype))
        expected.setdefault(key,pya.Region()).insert(_region(shape,dbu))
    layout._equal(current,(expected,original[1]))


def _owned_cell(current,additions,dbu):
    import pya
    expected={}
    for shape in additions:
        _,layer,datatype=shape['layer_id'].split(':');key=(int(layer),int(datatype))
        expected.setdefault(key,pya.Region()).insert(_region(shape,dbu))
    layout._equal(layout._observed(current,current.cell(CELL),pya.Trans()),(expected,Counter()))


def _preserved_hierarchy(original,current,top_name):
    import pya
    old={c.name:c for c in original.each_cell()};new={c.name:c for c in current.each_cell()}
    if set(new)!=set(old)|{CELL}:raise ValueError('Only one new owned access cell may be added')
    def instances(kl,cell):
        return sorted((kl.cell(i.cell_index).name,str(i.cplx_trans),i.na,i.nb,i.a.x,i.a.y,i.b.x,i.b.y) for i in cell.each_inst())
    def direct(kl,cell):
        masks={};labels=Counter()
        for index in kl.layer_indices():
            info=kl.get_info(index);region=pya.Region(cell.shapes(index))
            if not region.is_empty():masks[(info.layer,info.datatype)]=region
            for shape in cell.shapes(index).each():
                if shape.is_text():
                    text=shape.text
                    labels[(info.layer,info.datatype,text.string,str(text.trans))]+=1
        return masks,labels
    for name,cell in old.items():
        layout._equal(direct(original,cell),direct(current,new[name]))
        before=instances(original,cell);after=instances(current,new[name])
        if name==top_name:
            extras=[i for i in new[name].each_inst() if current.cell(i.cell_index).name==CELL]
            if len(extras)!=1 or extras[0].trans!=pya.Trans() or extras[0].is_regular_array():
                raise ValueError('One untransformed owned access occurrence required')
            after=[row for row in after if row[0]!=CELL]
        else:layout._equal(layout._observed(original,cell,pya.Trans()),layout._observed(current,new[name],pya.Trans()))
        if before!=after:raise ValueError('Original parent occurrence identities/transforms changed')
    if list(new[CELL].each_inst()):raise ValueError('Access cell must contain only explicit finite polygons')


def _source_witness(parent_root,native_job,readback,rule_result):
    parent_root=Path(parent_root);native_job=Path(native_job);rule_result=Path(rule_result)
    return baseline._witness([parent_root/n for n in ('phase-driver-parent.yaml','parent.gds','intended-parent.cir','project.json')]
        +[native_job/n for n in ('request.yaml','execution.yaml','result.yaml','native/result.l2n','native/raw-extraction.json')]
        +[Path(readback)/'native-observation.json',rule_result,rule_result.parent/'process-rule-plan.yaml'])


def generate(parent_root,destination,*,native_job,readback,rule_result,pdk_source,artifact_id,omit_via1=None):
    """Copy-on-write explicit operation; missing parent evidence stops first."""
    return _generate(parent_root,destination,native_job=native_job,readback=readback,rule_result=rule_result,
        pdk_source=pdk_source,artifact_id=artifact_id,omit_via1=omit_via1,admission=None)


def _generate(parent_root,destination,*,native_job,readback,rule_result,pdk_source,artifact_id,omit_via1,admission):
    import pya
    identifier(artifact_id,'output access artifact')
    if omit_via1 is not None and (type(omit_via1) is not int or omit_via1 not in (0,1)):raise ValueError('Explicit one-cut control required')
    parent_root=Path(parent_root).resolve(strict=True)
    witness=_source_witness(parent_root,native_job,readback,rule_result)
    source_record,observed=(_admit(parent_root,native_job,readback,rule_result,pdk_source)
        if admission is None else deepcopy(admission))
    source,top,original,shapes,terminals,bounds=_source(parent_root,source_record,observed,pdk_source)
    rule=rules(pdk_source);proposal=plan(terminals,shapes,observed['native_regions'],rule=rule,dbu=source.dbu,bounds=bounds)
    out=Path(destination).resolve();out.mkdir(parents=True,exist_ok=False)
    record={'schema':SCHEMA,'version':VERSION,'artifact_id':artifact_id,'source_binding':deepcopy(source_record['source_binding']),
        'source_parent':str(parent_root),'source_native_job':str(Path(native_job).resolve()),'source_readback':str(Path(readback).resolve()),
        'source_rules':str(Path(rule_result).resolve()),'baseline_request_binding':deepcopy(observed['request_binding']),
        'top_cell':source_record['top_cell'],'dbu_um':source.dbu,'source_occurrences':deepcopy(source_record['occurrences']),
        'rules':rule,'plan':proposal,'omit_via1':omit_via1,'source_terminal_ids':list(TERMINALS),
        'new_routes_to_phase':False,'physical_qualified':False,'rf_qualified':False,'body_access_verified':False,'parent_adopted':False}
    if proposal['status']!='proposed':
        baseline._current(witness)
        record['status']='blocked';yaml_io.write_yaml(out/'output-access.yaml',record,max_bytes=layout.LIMIT);return record
    additions=installed(proposal,rule,omit_via1);cell=source.create_cell(CELL)
    for shape in additions:
        _,layer,datatype=shape['layer_id'].split(':');cell.shapes(source.layer(int(layer),int(datatype))).insert(_region(shape,source.dbu))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));source.write(str(out/'parent.gds'))
    reopened=pya.Layout();reopened.read(str(out/'parent.gds'))
    _delta(original,layout._observed(reopened,reopened.cell(record['top_cell']),pya.Trans()),additions,source.dbu)
    unchanged=pya.Layout();unchanged.read(str(parent_root/'parent.gds'))
    _preserved_hierarchy(unchanged,reopened,record['top_cell'])
    _owned_cell(reopened,additions,source.dbu)
    (out/'intended-parent.cir').write_bytes((parent_root/'intended-parent.cir').read_bytes())
    (out/'project.json').write_bytes((parent_root/'project.json').read_bytes())
    record.update(status='generated_driver_output_access',installed=additions,
        native_extraction='not_run',process_rules='not_run',external_access_ownership='external_access_partition_pending')
    baseline._current(witness)
    yaml_io.write_yaml(out/'output-access.yaml',record,max_bytes=layout.LIMIT)
    return record


def verify(root,*,pdk_source):
    return _verify(root,pdk_source=pdk_source,admission=None)


def _verify(root,*,pdk_source,admission):
    import pya
    root=Path(root).resolve(strict=True);record=baseline._yaml(root/'output-access.yaml')
    if (record['schema']!=SCHEMA or record['version']!=VERSION or record['status']!='generated_driver_output_access'
        or any(record[k] is not False for k in ('new_routes_to_phase','physical_qualified','rf_qualified','body_access_verified','parent_adopted'))
        or record.get('native_extraction')!='not_run' or record.get('process_rules')!='not_run'
        or record.get('external_access_ownership')!='external_access_partition_pending'):
        raise ValueError('Exact unqualified output access record required')
    witness=_source_witness(record['source_parent'],record['source_native_job'],record['source_readback'],record['source_rules'])
    witness.update(baseline._witness([root/n for n in ('output-access.yaml','parent.gds','intended-parent.cir','project.json')]))
    source_record,observed=(_admit(record['source_parent'],record['source_native_job'],record['source_readback'],record['source_rules'],pdk_source)
        if admission is None else deepcopy(admission))
    parent_root=Path(record['source_parent']);source,top,original,shapes,terminals,bounds=_source(parent_root,source_record,observed,pdk_source)
    rule=rules(pdk_source);proposal=plan(terminals,shapes,observed['native_regions'],rule=rule,dbu=source.dbu,bounds=bounds)
    if (record['baseline_request_binding']!=observed['request_binding'] or record['source_binding']!=source_record['source_binding']
        or record['source_occurrences']!=source_record['occurrences'] or record['top_cell']!=source_record['top_cell']
        or record['dbu_um']!=source.dbu or record['source_terminal_ids']!=list(TERMINALS)
        or not same(record['rules'],rule) or not same(record['plan'],proposal)):
        raise ValueError('Source output access binding or finite screened plan changed')
    additions=installed(proposal,rule,record['omit_via1'])
    if not same(record['installed'],additions):raise ValueError('Output access installed geometry/control differs')
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=source.dbu or current.cell(record['top_cell']) is None:raise ValueError('Output parent top/DBU changed')
    _delta(original,layout._observed(current,current.cell(record['top_cell']),pya.Trans()),additions,source.dbu)
    _preserved_hierarchy(source,current,record['top_cell'])
    _owned_cell(current,additions,source.dbu)
    for name in ('intended-parent.cir','project.json'):
        if (root/name).read_bytes()!=(parent_root/name).read_bytes():raise ValueError('Original intended source/project changed')
    baseline._current(witness)
    return record,observed


def prepare_native(root,*,profile,destination,pdk_source):
    root=Path(root).resolve(strict=True);record,baseline_observed=verify(root,pdk_source=pdk_source)
    return _prepare_native(root,record,baseline_observed,profile=profile,destination=destination)


def _prepare_native(root,record,baseline_observed,*,profile,destination):
    if profile['profile_id']!=baseline_observed['request_binding']['profile_id']:raise ValueError('Exact admitted parent profile required')
    request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=record['top_cell'],profile=profile,
        destination=destination,source_binding=record['source_binding'],geometry_artifact_id=record['artifact_id'],component_id='ch_00',
        required_families=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos'],context={'mode':'component_local_with_parent_obligations',
            'parent_obligations':deepcopy(baseline.OBLIGATIONS),'scope':'Two finite driver X Via1/M2 escapes only',
            'baseline_request_binding':record['baseline_request_binding'],'omit_via1':record['omit_via1'],'expected_device_count':56})
    return extraction_backend.prepare(request,destination,profile=profile)


def _body_partition(primitives,net_map):
    """Preserve actual body roles too; no body-domain or metal inference."""
    findings=[]
    for index,group in enumerate(primitives['groups']):
        expected=[];actual=[]
        for row in group['source_devices']:
            old=row['body_native_net']
            if not isinstance(old,str) or old not in net_map:
                findings.append({'code':'ORIGINAL_BODY_NET_CORRESPONDENCE_UNAVAILABLE','group':index})
            else:expected.append(net_map[old])
        for row in group['parent_devices']:
            actual.append(row['body_native_net'])
        if Counter(expected)!=Counter(actual):
            findings.append({'code':'ORIGINAL_BODY_TERMINAL_PARTITION_CHANGED','group':index})
    return findings


def assess(record,original,saved,regions,*,unavailable=()):
    """Independent full-polygon and 56-device oracle for the three cases."""
    if (record.get('status')!='generated_driver_output_access' or record['dbu_um']!=.001
        or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001):
        raise ValueError('Generated exact parent-grid source required')
    control=record['omit_via1'];installed(record['plan'],record['rules'],control)
    mapping=baseline._map_conductors(original['native_regions'],regions,
        source_dbu=original['saved_inventory']['dbu_um'],parent_dbu=saved['dbu_um'],translation=[0.,0.])
    try:
        primitives=baseline._primitive_correspondence({'parent':{'devices':original['saved_inventory']['devices'],
            'net_map':mapping['net_map']}},saved)
    except (ValueError,KeyError,TypeError) as error:
        # Native semantic import remains mandatory in inspect_native. At this
        # independent comparison boundary retain malformed inventory as an
        # explicit failed observation, rather than losing the readback report.
        primitives={'groups':[],'diagnostics':[{'code':'PRIMITIVE_CORRESPONDENCE_INVALID',
            'error_type':type(error).__name__,'detail':str(error)}],
            'nonbody_graph_and_parameters_preserved':False,
            'body_terminals_in_graph_comparison':False,'body_relation':'comparison_unavailable'}
    diagnostics=deepcopy(mapping['diagnostics'])+deepcopy(primitives['diagnostics'])
    diagnostics+=_body_partition(primitives,mapping['net_map'])
    if unavailable:diagnostics.append({'code':'NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'})
    landings=[];all_old=set(mapping['net_map'].values());seen=[]
    for index,landing in enumerate(record['plan']['landings']):
        tid=landing['terminal_id'];old=original['driver_pin_support'].get(tid,[])
        original_lower=old[0] if len(old)==1 and isinstance(old[0],str) else None
        lower=mapping['net_map'].get(original_lower)
        if lower is None:
            diagnostics.append({'code':'ORIGINAL_X_SUPPORT_UNAVAILABLE','terminal_id':tid,
                'original_support':deepcopy(old),'detail':'Full original finite conductor has no unique current native correspondence'})
        polygon=_poly(_plain('landing','Metal2',landing['proposal']['metal2']),record['dbu_um'])
        support=access.full_polygon_support(polygon,regions,symbol='metal2_con')
        upper=support['net_ids'][0] if support['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(support['net_ids'])==1 else None
        expected=lower is not None and upper is not None and ((upper==lower) if control!=index else (upper not in all_old))
        if not expected:diagnostics.append({'code':'OUTPUT_VIA_CONTROL_RELATION_FAILED','terminal_id':tid})
        if upper is not None and upper in seen:diagnostics.append({'code':'TWO_OUTPUT_LANDINGS_MERGED'})
        seen.append(upper)
        landings.append({'terminal_id':tid,'original_lower_net':original_lower,'current_lower_net':lower,
            'upper_support':support,'relation':baseline._relation(lower,upper),'missing_via1':control==index,
            'expected_relation_observed':expected})
    return {'schema':'metahz.rfic-driver-output-access-assessment/1','omit_via1':control,
        'device_count':len(saved['devices']),'original_conductor_support':mapping,'primitive_correspondence':primitives,
        'landings':landings,'diagnostics':diagnostics,'expected_topology_observed':not diagnostics,
        'all_original_native_partitions_preserved':not unavailable and not mapping['diagnostics'] and not primitives['diagnostics']
            and not _body_partition(primitives,mapping['net_map']) and not any(d['code']=='ORIGINAL_X_SUPPORT_UNAVAILABLE' for d in diagnostics),
        'body_access_verified':False,'external_ground_connected':False,'physical_qualified':False,'rf_qualified':False,
        'scope':'Two finite buffer output landings; original parent partitions preserved, no selector wire or domain qualification'}


def inspect_native(job_dir,source_root,*,pdk_source):
    """Read a completed imported result; never launch or synthesize evidence."""
    return _inspect_native(job_dir,source_root,pdk_source=pdk_source,verified=None)


def _inspect_native(job_dir,source_root,*,pdk_source,verified):
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from . import extraction_reconciliation
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    source=Path(source_root).resolve(strict=True);root=Path(job_dir).resolve(strict=True)
    witness=baseline._witness([source/n for n in ('output-access.yaml','parent.gds','intended-parent.cir','project.json')]
        +[root/n for n in ('request.yaml','execution.yaml','result.yaml','native/result.l2n','native/raw-extraction.json')])
    record,original=verify(source,pdk_source=pdk_source) if verified is None else deepcopy(verified)
    request=baseline._yaml(root/'request.yaml');extraction_request.validate_staged(request,root)
    context={'mode':'component_local_with_parent_obligations','parent_obligations':deepcopy(baseline.OBLIGATIONS),
        'scope':'Two finite driver X Via1/M2 escapes only','baseline_request_binding':record['baseline_request_binding'],
        'omit_via1':record['omit_via1'],'expected_device_count':56}
    if (request['context']!=context or request['geometry_artifact_id']!=record['artifact_id']
        or request['component_id']!='ch_00' or request['source_binding']!=record['source_binding']
        or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['profile_id']!=record['baseline_request_binding']['profile_id']
        or request['top_cell']!=record['top_cell'] or request['dbu_um']!=record['dbu_um']
        or request['required_families']!=['rfnmos','rhigh','sg13_lv_nmos','sg13_lv_pmos']
        or Path(request['inputs']['layout']['source_path']).resolve(strict=True)!=source/'parent.gds'
        or Path(request['inputs']['intended']['source_path']).resolve(strict=True)!=source/'intended-parent.cir'):
        raise ValueError('Exact current output access request/source/control required')
    receipt=baseline._yaml(root/'execution.yaml');tree=receipt.get('process_tree',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actually stopped and collected native result required')
    result=baseline._yaml(root/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    if (result['recognition']['status']!='complete' or result['reduction_map']!=[]
        or result['comparison']!={'status':'not_requested'} or result['process_rules']!={'status':'not_requested'}):
        raise ValueError('Unreduced recognition-only result required')
    profile=extraction_reconciliation._admitted_profile(root,request)
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat observation required')
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=record['top_cell'],dbu_um=record['dbu_um'],
        source_bindings=bindings,rule_locators=database.connection_rule_locators(root/'native/deck'),families=profile['families'])
    symbols={r['native_layer_symbol'] for r in original['native_regions']}|{'metal2_con'}
    if not symbols<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown original conductor symbol')
    regions,unavailable=channel_observations._regions(native,saved,bindings,symbols)
    assessment=assess(record,original,saved,regions,unavailable=unavailable)
    extraction_request.validate_staged(request,root)
    baseline._current(witness)
    return {'schema':'metahz.rfic-driver-output-access-observation/1','request_binding':{k:request[k] for k in database.IDENTITY},
        'source_root':str(source),'source_database':str(root/'native/result.l2n'),'saved_inventory':saved,
        'native_regions':regions,'unavailable_queries':unavailable,'assessment':assessment,
        'raw_saved_replay':database.compare(raw,saved),'raw_diagnostics':deepcopy(raw.get('diagnostics',[])),
        'normalized_diagnostics':deepcopy(result['diagnostics']),'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}


# This context is constructed inside one batch call and is never returned,
# serialized or accepted by any public entrypoint. Standalone entrypoints above
# still perform fresh complete admission. Exact bytes, not timestamps, guard
# reuse of the already replayed parent within a three-case operation.
# Reuse the actual parent guard: lexical reparse refusal, bounded reads,
# complete membership, conflicting/cyclic profile ancestry and640MiB ceiling.
# This alias is private and carries no admission or caller-supplied token.
_Inputs=baseline._InspectionInputs


def _baseline_inputs(parent_root,native_job,readback,rule_result,pdk_source):
    """Extend one complete parent capture, without recapturing its payloads."""
    inputs=baseline._inspection_inputs(parent_root,native_job,pdk_source)
    inputs.tree(readback)
    inputs.rules(rule_result)
    inputs.current()
    return inputs

def _cancel(cancelled):
    if cancelled is not None and cancelled():raise InterruptedError('Driver output batch cancelled; partial artifacts retained')


def _cases(cases,*,new):
    names=('positive','missing_via1_sel','missing_via1_sel_n')
    if not isinstance(cases,list) or len(cases)!=3:raise ValueError('Exactly three ordered driver output cases required')
    rows=deepcopy(cases);identities=set();paths=[]
    for row,name,control in zip(rows,names,CONTROLS):
        if (set(row)!={'name','omit_via1','source','native','artifact_id'} or row['name']!=name
            or type(row['omit_via1']) is not type(control) or row['omit_via1']!=control):
            raise ValueError('Exact positive/two single-cut case sequence required')
        identifier(row['artifact_id'],'output batch artifact')
        if row['artifact_id'] in identities:raise ValueError('Duplicate batch artifact identity')
        identities.add(row['artifact_id'])
        for key in ('source','native'):
            path=_output_path(row[key]) if new else _Inputs.plain(row[key])
            if any(path==other or path.is_relative_to(other) or other.is_relative_to(path) for other in paths):
                raise ValueError('Batch source/native directories must be distinct and disjoint')
            if new and path.exists():raise FileExistsError('Batch never overwrites existing case artifacts: '+str(path))
            paths.append(path);row[key]=str(path)
    return rows


class _Batch:
    def __init__(self,parent_root,native_job,readback,rule_result,pdk_source,profile,cancelled,*,outputs,existing_cases=(),selected_result=None):
        self.paths=tuple(str(_Inputs.plain(p)) for p in (parent_root,native_job,readback,rule_result))
        self.pdk=_Inputs.plain(pdk_source);self.cancelled=cancelled
        _cancel(cancelled)
        self.inputs=_baseline_inputs(*self.paths,self.pdk)
        for row in existing_cases:
            self.inputs.tree(row['source']);self.inputs.native(row['native'])
        if selected_result is not None:self.inputs.rules(selected_result)
        _safe_outputs(self.inputs,outputs)
        actual_profile=self.inputs.read(Path(self.paths[1])/'extraction-plan.yaml')['profile']
        if not same(profile,actual_profile):raise ValueError('Batch requires the complete admitted parent profile')
        self.profile=deepcopy(actual_profile);self.check()
        # The complete closure is already owned by this private batch. Calling
        # the public wrapper here would retain a second full parent witness.
        # Its private reader still performs every source/native/control replay.
        report=baseline._inspect_native_current(self.paths[1],self.paths[0],pdk_source=self.pdk)
        self.check()
        self.admission=_admitted_report(self.paths[0],self.paths[2],self.paths[3],report)
        self.check()

    def check(self):
        _cancel(self.cancelled);self.inputs.current()

    def source(self,path):
        record=self.inputs.read(Path(path)/'output-access.yaml')
        refs=tuple(str(_Inputs.plain(record[k])) for k in
            ('source_parent','source_native_job','source_readback','source_rules'))
        if refs!=self.paths:raise ValueError('Case changed the privately admitted parent source/evidence')
        self.inputs.tree(path)
        return _verify(path,pdk_source=self.pdk,admission=self.admission)


def _output_path(path):
    """Check existing lexical ancestors before resolving an uncreated output."""
    import os
    raw=Path(path)
    if '..' in raw.parts:raise ValueError('Batch output parent traversal refused')
    raw=Path(os.path.abspath(raw));ancestor=raw
    while not os.path.lexists(ancestor):ancestor=ancestor.parent
    _Inputs.plain(ancestor)
    return raw


def _safe_outputs(inputs,outputs):
    """Output ownership is checked before admission or any output mutation."""
    targets=[_output_path(p) for p in outputs]
    protected=set(inputs.trees)|set(inputs.files)
    for index,path in enumerate(targets):
        if any(path==other or path.is_relative_to(other) or other.is_relative_to(path)
               for other in protected|set(targets[:index])):
            raise ValueError('Batch outputs must be disjoint from every captured input and case directory')


def _case_identity(row,record):
    if record['artifact_id']!=row['artifact_id'] or type(record['omit_via1']) is not type(row['omit_via1']) or record['omit_via1']!=row['omit_via1']:
        raise ValueError('Actual case artifact/control differs from frozen batch')


def _request_identity(request,seen):
    for key in ('request_id','attempt_id','nonce'):
        value=request.get(key)
        if not isinstance(value,str) or not value or value in seen[key]:raise ValueError('Duplicate or missing native case identity')
        seen[key].add(value)


def _batch_receipt(path,kind,completed,error=None,*,inputs=None):
    yaml_io.write_yaml(path,{'schema':'metahz.rfic-driver-output-batch/1','operation':kind,
        'status':'COMPLETED' if error is None else 'CANCELLED' if isinstance(error,InterruptedError) else 'FAILED',
        'completed_cases':deepcopy(completed),'error':None if error is None else {'type':type(error).__name__,'detail':str(error)},
        'input_witness':None if inputs is None else {'captured_bytes':inputs.size,'retained_bytes':inputs.retained_size,
            'file_count':len(inputs.files),'tree_count':len(inputs.trees),'maximum_bytes':inputs.MAX_BYTES},
        'physical_qualified':False,'rf_qualified':False,'parent_adopted':False},max_bytes=layout.LIMIT)


def prepare_batch(parent_root,*,native_job,readback,rule_result,pdk_source,profile,cases,receipt_path,cancelled=None):
    """Prepare three separate cases with one fresh, call-local parent replay.

    No native/rule execution. Each GDS is independently reopened and screened;
    every output and transitive input stays byte-current through the last case.
    A failed/blocked/cancelled operation retains its partial artifacts/receipt.
    """
    rows=_cases(cases,new=True);receipt=_output_path(receipt_path)
    if receipt.exists():raise FileExistsError('Batch receipt already exists')
    done=[];batch=None;receipt_owned=False
    try:
        batch=_Batch(parent_root,native_job,readback,rule_result,pdk_source,profile,cancelled,
            outputs=[receipt,*[row[key] for row in rows for key in ('source','native')]])
        receipt_owned=True
        seen={key:set() for key in ('request_id','attempt_id','nonce')}
        for row in rows:
            batch.check()
            record=_generate(batch.paths[0],row['source'],native_job=batch.paths[1],readback=batch.paths[2],
                rule_result=batch.paths[3],pdk_source=batch.pdk,artifact_id=row['artifact_id'],omit_via1=row['omit_via1'],admission=batch.admission)
            batch.inputs.tree(row['source']);batch.check()
            if record['status']!='generated_driver_output_access':raise ValueError('Driver output source plan blocked; retained case record')
            verified=batch.source(row['source']);_case_identity(row,verified[0])
            prepared=_prepare_native(Path(row['source']),*verified,profile=deepcopy(batch.profile),destination=row['native'])
            batch.inputs.native(row['native'])
            frozen=batch.inputs.read(Path(row['native'])/'extraction-plan.yaml')
            if not same(prepared,frozen) or not same(frozen['profile'],batch.profile):raise ValueError('Newly prepared case/profile changed')
            _request_identity(frozen['request'],seen)
            batch.check();done.append(deepcopy(row))
        batch.check()
    except Exception as error:
        if batch is not None:
            try:batch.inputs.current()
            except Exception as changed:
                if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
                else:error=changed
        if receipt_owned:_batch_receipt(receipt,'prepare',done,error,inputs=batch.inputs)
        raise error
    _batch_receipt(receipt,'prepare',done,inputs=batch.inputs)
    return done


def inspect_batch(cases,*,pdk_source,destination,selected_rule_result,cancelled=None,include_projection=False):
    """Read all three actual native cases after one fresh parent admission.

    Each native receipt, semantic import, saved database and56-device/finite
    polygon oracle is independently checked. A nonpassing case is retained,
    stops subsequent work, and never becomes a successful batch receipt.
    """
    if type(include_projection) is not bool:raise ValueError('Explicit boolean projection request required')
    rows=_cases(cases,new=False);out=_output_path(destination)
    if out.exists():raise FileExistsError('Batch readback destination already exists')
    done=[];batch=None;output_owned=False;positive=None
    try:
        first=baseline._yaml(Path(rows[0]['source'])/'output-access.yaml')
        profile=baseline._yaml(Path(rows[0]['native'])/'extraction-plan.yaml')['profile']
        # Capture ALL cases before the first readback, so later-case mutations
        # cannot redefine the batch while an earlier saved database is read.
        batch=_Batch(first['source_parent'],first['source_native_job'],first['source_readback'],first['source_rules'],pdk_source,profile,cancelled,
            outputs=[out],existing_cases=rows,selected_result=selected_rule_result)
        out.mkdir(parents=True,exist_ok=False);output_owned=True;batch.check()
        seen={key:set() for key in ('request_id','attempt_id','nonce')}
        for row in rows:
            batch.check();verified=batch.source(row['source']);_case_identity(row,verified[0])
            plan_record=batch.inputs.read(Path(row['native'])/'extraction-plan.yaml')
            if not same(plan_record['profile'],batch.profile):raise ValueError('Case native profile differs from parent admission')
            _request_identity(plan_record['request'],seen)
            observation=_inspect_native(row['native'],row['source'],pdk_source=batch.pdk,verified=verified)
            report=deepcopy(observation['assessment'])
            observation_path=out/(row['name']+'-native-observation.json')
            observation_path.write_text(json.dumps(observation,indent=2,allow_nan=False),encoding='utf-8')
            if row['omit_via1'] is None:
                record=verified[0]
                positive=record
                report['selected_process_result']=baseline._collect_rule_result(selected_rule_result,
                    source_layout=Path(row['source'])/'parent.gds',top_cell=record['top_cell'],
                    source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
            summary_path=out/(row['name']+'-summary.yaml');yaml_io.write_yaml(summary_path,report,max_bytes=layout.LIMIT)
            batch.inputs.add(observation_path);batch.inputs.add(summary_path);batch.check()
            done.append({'name':row['name'],'request_binding':observation['request_binding'],
                'device_count':report['device_count'],'expected_topology_observed':report['expected_topology_observed'],
                'all_original_native_partitions_preserved':report['all_original_native_partitions_preserved'],
                'landings':report['landings'],'diagnostics':report['diagnostics']})
            if report['expected_topology_observed'] is not True or report['all_original_native_partitions_preserved'] is not True or report['device_count']!=56:
                raise ValueError('Actual driver output/control topology failed; saved observation retained')
        batch.check()
        if include_projection:
            # A display conversion under this same complete operation witness:
            # no second parent replay and no reusable admission token escapes.
            from .parent_projection import _source_projection
            projected=_source_projection(positive,batch.admission[0],first['source_parent'],additions=positive['installed'])
            batch.check()
            for name,value in (('geometry-projection.json',projected['projection']),('geometry-binding.json',projected['binding'])):
                target=out/name
                with target.open('x',encoding='utf-8',newline='\n') as stream:
                    stream.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
                batch.inputs.add(target)
            batch.check()
    except Exception as error:
        if batch is not None:
            try:batch.inputs.current()
            except Exception as changed:
                if isinstance(error,InterruptedError):error.add_note('Final input currentness: '+str(changed))
                else:error=changed
        if output_owned:_batch_receipt(out/'batch-receipt.yaml','inspect',done,error,inputs=batch.inputs)
        raise error
    summary={'cases':done,'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}
    yaml_io.write_yaml(out/'summary.yaml',summary,max_bytes=layout.LIMIT)
    _batch_receipt(out/'batch-receipt.yaml','inspect',done,inputs=batch.inputs)
    return summary
