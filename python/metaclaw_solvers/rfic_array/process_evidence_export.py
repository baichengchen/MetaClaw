"""Read-only authoring of portable observations from retained local campaign jobs.

No runtime job is fabricated. Existing extraction/rule adapters recheck actual
files; the resulting bundle remains an unauthenticated, unqualified snapshot.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import stat
from collections import Counter

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import delivery, process_evidence, process_geometry
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same, has_errors
from . import extraction_request, process_rule_check

LIMIT=16*1024**2


class _DriverExportInputs:
    """Private operation-local bytes of consumed files; never a reusable admission."""
    def __init__(self):self.files={};self.globs={};self.total=0;self.profiles=set()

    def add(self,path):
        path=Path(path).absolute()
        for part in (path,*path.parents):
            info=part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
                raise ValueError('Driver export input links/reparse points are not admitted')
        path=path.resolve(strict=True)
        # Reuse the neutral raw-file boundary to reject links and oversized files.
        path=extraction_evidence.contained_member(path.parent,path.name,max_bytes=64*1024**2)
        data=path.read_bytes()
        if path in self.files:
            if self.files[path]!=data:raise ValueError('Driver export input changed during capture')
        else:
            self.total+=len(data)
            if self.total>512*1024**2 or len(self.files)>=4096:raise ValueError('Driver export input witness exceeds bound')
            self.files[path]=data
        return path

    def read(self,path,limit=LIMIT):
        path=self.add(path)
        return yaml_io.loads(self.files[path].decode('utf-8'),max_bytes=limit)

    def profile(self,profile):
        root=Path(profile['profile_root']).resolve(strict=True)
        if root in self.profiles:raise ValueError('Repeated or cyclic driver rule profile ancestry')
        self.profiles.add(root)
        source=Path(profile['source_root']).resolve(strict=True)
        for row in profile['files']:
            self.add(extraction_request.contained(source,row['path']))
            self.add(extraction_request.contained(root/'deck',row['path']))
        # The profile's declaration parser consumes this exact bounded glob.
        directory=source/'rule_decks';members=tuple(sorted(directory.glob('*.lvs')))
        self.globs[directory]=members
        for path in members:self.add(path)
        self.add(profile['executable'])
        if 'family_semantics_parent' in profile:
            parent=self.read(extraction_request.contained(root,profile['family_semantics_parent']['record']))
            self.profile(parent)

    def current(self):
        for directory,members in self.globs.items():
            if tuple(sorted(directory.glob('*.lvs')))!=members:raise ValueError('Driver export declaration membership changed')
        for path,data in self.files.items():
            if not path.is_file() or path.read_bytes()!=data:raise ValueError('Driver export input changed during inspection')


def attach_driver_output(bundle,*,geometry_root,extraction_job,readback_root,rule_plan_path,controls):
    """Attach completed three-case output-access readback, without rerunning it.

    The full parent admission/database queries were performed by inspect_batch.
    Here their retained records, exact staged inputs/raw members and selected
    rule files are checked under one private byte witness. This is author-time
    file consistency, not a native execution or independent authentication.
    """
    return _attach_driver_batch(bundle,geometry_root=geometry_root,extraction_job=extraction_job,
        readback_root=readback_root,rule_plan_path=rule_plan_path,controls=controls)


def attach_driver_selector(bundle,*,geometry_root,extraction_job,readback_root,rule_plan_path,controls):
    """Author completed21/22/24 readback files, not another native/DB replay.

    Controls remain references; they never qualify the positive by proxy.
    Exact full observations and selected-rule results stay independently scoped.
    """
    return _attach_driver_batch(bundle,geometry_root=geometry_root,extraction_job=extraction_job,
        readback_root=readback_root,rule_plan_path=rule_plan_path,controls=controls,selector=True)


_SELECTOR_EXPORTS={
    'metahz.rfic-driver-common-bias-finite-return/1':dict(version='ihp-driver-common-bias-finite-m1-return-v1',
        record='common-bias-return.yaml',status='generated_finite_return_unlowered',operation='inspect_common_bias_finite_return',
        observation='metahz.rfic-driver-common-bias-finite-return-observation/1',control='wire_gap',
        values=(False,True),names=('positive','wire_gap')),
    'metahz.rfic-driver-selector-route/1':dict(version='ihp-driver-sel-n-metal2-20261005-v2',
        record='selector-route.yaml',status='generated_selector_route',operation='inspect_selector_pair',
        observation='metahz.rfic-driver-selector-route-observation/1',control='wire_gap',
        values=(False,True),names=('positive','wire_gap')),
    'metahz.rfic-driver-selector-access-route/1':dict(version='ihp-driver-sel-pin1-access-metal2-20261005-v1',
        record='selector-access.yaml',status='generated_selector_access_route',operation='inspect_sel_cases',
        observation='metahz.rfic-driver-selector-access-observation/1',control='control',
        values=(None,'missing_via1','wire_gap'),names=('positive','missing_via1','wire_gap')),
}
_COMMON_BIAS_METAL3_EXPORT=dict(version=process_geometry.COMMON_BIAS_METAL3_VERSION,
    record='common-bias-return.yaml',status='generated_finite_return_unlowered',operation='inspect_common_bias_existing_phase_metal3',
    observation=process_evidence.COMMON_BIAS_METAL3_OBSERVATION,control='control',
    values=(None,'driver_via1','driver_via2','wire_gap'),names=('positive','driver_via1','driver_via2','wire_gap'))


def _selector_stage(producer,version):
    if producer=='metahz.rfic-driver-common-bias-finite-return/1' and version==_COMMON_BIAS_METAL3_EXPORT['version']:
        return _COMMON_BIAS_METAL3_EXPORT
    stage=_SELECTOR_EXPORTS.get(producer)
    if stage is None or stage['version']!=version:raise ValueError('Exact reviewed selector producer/version required')
    return stage


def _selector_case(a,observation,source,stage,control,original):
    """Cross-check retained source/control findings, without querying the DB.

    Negative controls are never converted to positive observations. Complete
    old polygon and primitive mappings remain compared to the retained baseline.
    """
    from .driver_output_access import _poly
    def require(ok,message):
        if not ok:raise ValueError('Selector readback: '+message)
    spec=process_evidence.ROUTED_OBSERVATIONS[stage['observation']]
    metal3=stage['observation']==process_evidence.COMMON_BIAS_METAL3_OBSERVATION
    bias=stage['observation'] in (process_evidence.COMMON_BIAS_OBSERVATION,process_evidence.COMMON_BIAS_METAL3_OBSERVATION)
    require(a.get('schema')==spec['assessment'] and a.get('scope')==spec['scope']
        and same(a.get(stage['control']),control) and a.get('expected_topology_observed') is True
        and a.get('device_count')==56 and a.get('diagnostics')==[]
        and observation.get('unavailable_queries')==[],'expected complete scoped finding required')
    require(original.get('request_binding')==source['baseline_request_binding'],'source baseline attempt differs')
    endpoints=source['endpoints'];sel=stage['control']=='control';positive=control is None if sel else control is False
    require([e.get('id') for e in endpoints]==(['control_driver_ch_00.VSS','pc_ch_00.GND'] if bias else ['control_driver_ch_00.'+('SEL' if sel else 'SEL_N')+'.X',
        'pc_ch_00.'+('SEL' if sel else 'SEL_N')]),'fixed source endpoints required')
    oldnets=[e['native_net_id'] for e in endpoints]
    require(len(set(oldnets))==2 and all(isinstance(n,str) and n for n in oldnets),'two original endpoint nets required')
    plan=source['plan'];require(plan.get('status')=='proposed' and same(plan.get('expected_old_net_union'),oldnets if positive else []),'source planned union differs')
    mapping=a['original_conductor_support'];netmap=mapping['net_map'];current=[netmap.get(n) for n in oldnets]
    saved={d['id']:d for d in observation['saved_inventory']['devices']}
    prior={d['id']:d for d in original['saved_inventory']['devices']}
    netids={r['id'] for r in observation['saved_inventory']['nets']}
    require(len(saved)==len(prior)==56 and all(n in netids for n in netmap.values()),'complete source/native inventories required')
    require(all(n in netids for n in current),'source endpoint lacks current mapping')
    expected_union=[dict(code='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED',parent_net=current[0],source_nets=sorted(oldnets))] if positive else []
    reverse={}
    for old,new in netmap.items():reverse.setdefault(new,[]).append(old)
    require({new:sorted(old) for new,old in reverse.items() if len(old)>1}==({current[0]:sorted(oldnets)} if positive else {}),
        'undeclared original net merge')
    require(a['accepted_declared_union']==expected_union and mapping['diagnostics']==expected_union
        and mapping['full_polygons_and_partition_preserved'] is (not positive),'strict partition finding changed')
    require((current[0]==current[1]) is positive and a['native_endpoint_relation' if bias else 'endpoint_relation']==('SAME_SAVED_NATIVE_NET' if positive else 'DISTINCT_SAVED_NATIVE_NETS'),
        'actual source endpoint relation differs')
    def support(s,polygon,symbol,net):
        require(s.get('status')=='FULL_POLYGON_SINGLE_NATIVE_NET' and s.get('net_ids')==[net]
            and same(s.get('polygon_dbu'),polygon) and s.get('native_layer_symbol')==symbol
            and s.get('native_domain_id') is None and s.get('physical_qualified') is False,'finite source polygon support differs')
    expected=[]
    for ri,region in enumerate(original['native_regions']):
        for pi,polygon in enumerate(region['polygons']):expected.append((ri,pi,region,polygon))
    require(set(netmap)=={r['net_id'] for r in original['native_regions'] if r['polygons']},'source net mapping inventory differs')
    rows=mapping['polygon_support'];require(bool(expected) and len(rows)==len(expected),'original polygon inventory incomplete')
    for row,(ri,pi,region,polygon) in zip(rows,expected,strict=True):
        require((row['source_region_index'],row['source_polygon_index'],row['symbol'],row['source_native_net'])==
            (ri,pi,region['native_layer_symbol'],region['net_id']) and same(row['parent_polygon'],polygon),'original finite polygon query changed')
        support(row['support'],polygon,region['native_layer_symbol'],netmap.get(region['net_id']))
    primitives=a['primitive_correspondence']
    require(primitives['diagnostics']==[] and primitives['nonbody_graph_and_parameters_preserved'] is True
        and primitives['body_terminals_in_graph_comparison'] is False
        and primitives['body_relation']=='explicit_per_group_observation_only','primitive preservation failed')
    old_seen=[];new_seen=[]
    for group in primitives['groups']:
        old=group['source_devices'];new=group['parent_devices']
        require(group['multiplicity_preserved'] is True and group['individual_finger_identity_assigned'] is False
            and len(old)==len(new)>0,'source multiplicity changed')
        for ref,is_old in [(r,True) for r in old]+[(r,False) for r in new]:
            inventory=prior if is_old else saved;did=ref['device_id'];require(did in inventory,'unknown primitive reference')
            d=inventory[did];body='rhigh_sub' if d['family']=='rhigh' else 'B'
            terms=sorted([dict(role=t['role'],net_id=netmap.get(t['net_id']) if is_old else t['net_id']) for t in d['terminals'] if t['role']!=body],key=lambda t:t['role'])
            require(d['family']==group['family'] and same(sorted(d['parameters'],key=lambda p:p['name']),group['parameters'])
                and terms==group['parent_nonbody_terminals'] and ref['body_native_net']==next(t['net_id'] for t in d['terminals'] if t['role']==body),
                'source/saved primitive dimensions or graph changed')
            if is_old:require(ref['component_id']=='source','original occurrence identity changed');old_seen.append(did)
            else:new_seen.append(did)
        require(Counter(netmap.get(r['body_native_net']) for r in old)==Counter(r['body_native_net'] for r in new),'saved body partition changed')
    require(len(old_seen)==len(set(old_seen))==56 and set(old_seen)==set(prior)
        and len(new_seen)==len(set(new_seen))==56 and set(new_seen)==set(saved),'full primitive partition missing')
    if not bias:require(not set(oldnets)&{t['net_id'] for d in prior.values() for t in d['terminals'] if t['role'] in ('B','rhigh_sub')},'selector endpoint uses source body net')
    shapes=plan['installed'];supports=a[spec['supports']]
    require(len({s['id'] for s in shapes})==len(shapes)>0,'unique installed source shapes required')
    if bias:
        from . import driver_common_bias_return as common_bias
        require(source.get('scope')==(common_bias.METAL3_SCOPE if metal3 else common_bias.SCOPE) and all(same(source.get(k),v) and same(observation.get(k),v) and same(a.get(k),v) for k,v in common_bias._claims().items()),'finite return scope changed')
        common_bias._common_domain(original['saved_inventory'],oldnets[0])
        common_bias._common_domain(observation['saved_inventory'],current[0])
        faces=[face for endpoint in endpoints for face in endpoint['faces']]+shapes
        if metal3:
            require(source['version']==a.get('source_route_version')==common_bias.METAL3_VERSION and same(plan.get('control'),control),'Exact Metal3 plan version/control required')
            chain=plan['existing_phase_chain'];access=chain['metal2_access']
            require(chain['status']==access['status']=='supported' and chain['endpoint_id']==access['endpoint_id']==common_bias.ENDPOINTS[1]
                and chain['native_net_id']==access['native_net_id']==oldnets[1] and access['source_cuts'] and chain['source_via2'],'Original phase access chain differs')
            faces += [access['upper']['shape'],chain['upper']['shape']]
            masks={source['rules']['lower']['masks']['metal1_drw']:'metal1_con',source['rules']['wire']['source_masks']['metal2_drw']:'metal2_con',source['rules']['bridge']['source_masks']['metal3_drw']:'metal3_con'}
            faces=[s for s in faces if s['layer_id'] in masks]
            require(len(supports)==len(faces),'Full Metal3 semantic support inventory differs')
            for shape,row in zip(faces,supports,strict=True):
                symbol=masks[shape['layer_id']];s=row['support']
                require(row['id']==shape['id'] and row['symbol']==symbol and len(s.get('net_ids',[]))==1 and s['net_ids'][0] in current,'Exact Metal3 source support identity required')
                support(s,_poly(shape,.001),symbol,s['net_ids'][0])
            # Recompute complete finite filled-region graph from retained
            # geometry, not booleans or native net labels alone.
            hard=common_bias.metal3_hard_path(endpoints,shapes,observation['native_regions'],rule=source['rules'],chain=chain)
            require(same(a['hard_metal_path'],hard) and hard['complete'] is True and hard['wire_faces_attached'] is True and hard['endpoints_same_island'] is positive,'Independent Metal3 control graph differs')
            cut_layers={source['rules']['lower']['masks']['via1_drw']:'driver_via1',source['rules']['bridge']['source_masks']['via2_drw']:'driver_via2'}
            for layer,omission in cut_layers.items():
                require([s['id'] for s in shapes if s['layer_id']==layer]==([] if control==omission else ['common_bias_'+omission]),'Exact new driver cut omission required')
            return
        require(len(supports)==len(faces),'finite return full-face support inventory differs')
        for shape,s in zip(faces,supports,strict=True):
            require(shape['layer_id']==source['rules']['masks']['metal1_drw'] and len(s.get('net_ids',[]))==1 and s['net_ids'][0] in current,'finite return exact Metal1 face required')
            support(s,_poly(shape,.001),'metal1_con',s['net_ids'][0])
        # Filled polygons, including holes, are recomputed from retained source
        # and saved-region records; no saved database or solver is dispatched.
        hard=common_bias._metal_support(endpoints,shapes,observation['native_regions'])
        require(same(a['hard_metal_path'],hard) and hard['complete'] is True and hard['wire_faces_attached'] is True
            and hard['endpoints_same_island'] is positive,'independent hard-metal control differs')
    elif not sel:
        require(len(supports)==len(shapes),'wire inventory differs')
        observed=[]
        for shape,s in zip(shapes,supports,strict=True):
            require(shape['layer_id']==source['rules']['source_masks']['metal2_drw'],'wire source layer differs')
            require(len(s.get('net_ids',[]))==1 and s['net_ids'][0] in current,'wire endpoint support differs')
            support(s,_poly(shape,.001),'metal2_con',s['net_ids'][0]);observed+=s['net_ids']
        require(set(observed)==set(current),'wire pieces do not reach exact endpoints')
    else:
        cuts=[s for s in shapes if s['layer_id']==source['rules']['lower']['masks']['via1_drw']]
        require(len(cuts)==(0 if control=='missing_via1' else 1),'source Via1 control differs')
        conductive=[s for s in shapes if s not in cuts];require(len(supports)==len(conductive),'access support inventory differs')
        wire=[];upper=[]
        for shape,row in zip(conductive,supports,strict=True):
            symbol='metal1_con' if shape['layer_id']==source['rules']['lower']['masks']['metal1_drw'] else 'metal2_con'
            require(shape['layer_id'] in (source['rules']['lower']['masks']['metal1_drw'],source['rules']['upper']['source_masks']['metal2_drw'])
                and row['shape_id']==shape['id'] and row['symbol']==symbol,'source access layer/identity differs')
            s=row['support'];require(len(s.get('net_ids',[]))==1 and s['net_ids'][0] in current,'access endpoint differs')
            support(s,_poly(shape,.001),symbol,s['net_ids'][0])
            if symbol=='metal1_con':require(s['net_ids']==[current[1]],'lower access belongs to wrong endpoint')
            if shape['id']=='sel_access_metal2':upper+=s['net_ids']
            if shape['id'].startswith('sel_wire_'):wire+=s['net_ids']
        require(upper==[current[0] if control=='missing_via1' else current[1]] and bool(wire)
            and set(wire)==(set(current) if control=='wire_gap' else {current[0]}),'access/cut/gap control partition differs')


def _selector_original(witness,observation,profile,source):
    """Bind the consumed baseline report to its retained imported native files."""
    database=Path(observation['source_database']).resolve(strict=True);native=database.parent.parent
    if database!=native/'native/result.l2n':raise ValueError('Exact original saved database locator required')
    witness.add(database);request=witness.read(native/'request.yaml');record=witness.read(native/'result.yaml')
    plan=witness.read(native/'extraction-plan.yaml');execution=witness.read(native/'execution.yaml')
    baseline=Path(source['source_root']).resolve(strict=True)
    if (plan.get('request')!=request or plan.get('profile')!=profile
        or observation['request_binding']!={k:request[k] for k in observation['request_binding']}
        or Path(observation['source_root']).resolve(strict=True)!=baseline
        or request['source_binding']!=source['source_binding']
        or Path(request['inputs']['layout']['source_path']).resolve(strict=True)!=baseline/'parent.gds'
        or Path(request['inputs']['intended']['source_path']).resolve(strict=True)!=baseline/'intended-parent.cir'
        or observation.get('normalized_diagnostics')!=record['diagnostics']):raise ValueError('Original selector baseline native identity differs')
    tree=execution.get('process_tree',{})
    if (execution.get('process_release')!='owned context closed' or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Original selector worker stop is not established')
    for ref in request['inputs'].values():
        for path in (extraction_request.contained(native,ref['path']),Path(ref['source_path'])):witness.add(path)
        if 'original_path' in ref:witness.add(extraction_request.contained(native,ref['original_path']))
    for ref in record['raw_artifacts']:witness.add(extraction_evidence.contained_member(native,ref['path']))
    extraction_request.validate_staged(request,native)
    extraction_evidence.inspect_result(record,request=request,artifact_root=native)
    if record['execution']['status']!='completed' or len(record['devices'])!=56:raise ValueError('Completed original56-device extraction required')


def _validate_driver_capture_scope(captured):
    # Historical readers retained each logical input separately. New backing
    # readers report both logical and retained bytes; only retained bytes use
    # the backing cap. The two exact recorded shapes remain distinct.
    legacy={'captured_bytes','file_count','tree_count','maximum_bytes'}
    if (not isinstance(captured,dict) or set(captured) not in (legacy,legacy|{'retained_bytes'})
            or any(type(v)is not int or v<=0 for v in captured.values())):
        raise ValueError('Retained complete readback capture scope required')
    retained=captured.get('retained_bytes',captured['captured_bytes'])
    if retained>captured['captured_bytes'] or retained>captured['maximum_bytes']:
        raise ValueError('Retained complete readback capture scope required')


def _attach_driver_batch(bundle,*,geometry_root,extraction_job,readback_root,rule_plan_path,controls,selector=False):
    reopened=delivery.reopen_bundle(bundle)
    if has_errors(reopened['issues']):raise ValueError('Input bundle does not reopen consistently')
    project=reopened['project'];binding=project.get('process_geometry_binding')
    if not binding or binding.get('component_ids')!=['ch_00']:raise ValueError('Bound compound channel geometry required')
    projection=bundle['process_geometry_artifacts'][binding['artifact_id']]
    producer=projection.get('compound',{}).get('source_parent',{}).get('schema')
    stage=_selector_stage(producer,projection['compound']['source_parent']['version']) if selector else None
    metal3=stage is not None and stage['observation']==process_evidence.COMMON_BIAS_METAL3_OBSERVATION
    bias=stage is not None and stage['observation'] in (process_evidence.COMMON_BIAS_OBSERVATION,process_evidence.COMMON_BIAS_METAL3_OBSERVATION)
    if (selector and stage is None) or (not selector and producer!='metahz.rfic-driver-output-access/1'):
        raise ValueError('Exact output-access compound required')
    control_key=stage['control'] if stage else 'omit_via1'
    names=stage['names'] if stage else ('positive','missing_via1_sel','missing_via1_sel_n')
    case_controls=stage['values'] if stage else (None,0,1)
    root=Path(geometry_root).resolve(strict=True);job=Path(extraction_job).resolve(strict=True)
    readback=Path(readback_root).resolve(strict=True);witness=_DriverExportInputs()
    receipt=witness.read(readback/'batch-receipt.yaml');summary=witness.read(readback/'summary.yaml')
    if (set(receipt)!={'schema','operation','status','completed_cases','error','input_witness','physical_qualified','rf_qualified','parent_adopted'}
            or receipt['schema']!='metahz.rfic-driver-output-batch/1' or receipt['operation']!=(stage['operation'] if stage else 'inspect')
            or receipt['status']!='COMPLETED' or receipt['error'] is not None
            or any(receipt[k] is not False for k in ('physical_qualified','rf_qualified','parent_adopted'))):
        raise ValueError('Completed unqualified three-case readback required')
    captured=receipt['input_witness']
    _validate_driver_capture_scope(captured)
    summary_claims=process_evidence.COMMON_BIAS_CLAIMS if bias else {'physical_qualified':False,'rf_qualified':False,'parent_adopted':False}
    expected_batch=dict(cases=receipt['completed_cases'],**summary_claims)
    if metal3:expected_batch['version']=stage['version']
    if summary!=expected_batch:
        raise ValueError('Batch summary differs from completed receipt')
    emitted=witness.read(readback/'geometry-projection.json',extraction_request.LIMIT)
    emitted_binding=witness.read(readback/'geometry-binding.json',extraction_request.LIMIT)
    if (process_evidence.geometry_snapshot(emitted)!=process_evidence.geometry_snapshot(projection)
            or emitted_binding!=binding):raise ValueError('Bundle differs from same-readback geometry and binding')
    cases=[];profiles=[];source_records=[];originals=[];seen={k:set() for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}
    if not isinstance(controls,(list,tuple)) or len(controls)!=len(names)-1:raise ValueError('Exact independent control references required')
    for index,name in enumerate(names):
        observation=witness.read(readback/(name+'-native-observation.json'))
        local_summary=witness.read(readback/(name+'-summary.yaml'))
        if observation.get('schema')!=(stage['observation'] if stage else process_evidence.DRIVER_OBSERVATION_SCHEMA):raise ValueError('Exact retained driver observation required')
        source=Path(observation['source_root']).resolve(strict=True)
        native=Path(observation['source_database']).resolve(strict=True).parent.parent
        if Path(observation['source_database']).resolve()!=native/'native/result.l2n':raise ValueError('Exact saved native database locator required')
        witness.add(native/'native/result.l2n')
        request=witness.read(native/'request.yaml');record=witness.read(native/'result.yaml')
        native_plan=witness.read(native/'extraction-plan.yaml')
        if native_plan.get('request')!=request:raise ValueError('Retained native plan differs from request')
        profiles.append(native_plan['profile'])
        source_record=witness.read(source/(stage['record'] if stage else 'output-access.yaml'),extraction_request.LIMIT)
        source_records.append(source_record);wanted_control=case_controls[index]
        if (source_record.get('schema')!=producer
                or source_record.get('version')!=(stage['version'] if stage else 'ihp-driver-output-via1-20261004-v1')
                or source_record.get('status')!=(stage['status'] if stage else 'generated_driver_output_access')
                or type(source_record.get(control_key)) is not type(wanted_control) or source_record[control_key]!=wanted_control
                or type(request['context'].get(control_key)) is not type(wanted_control) or request['context'][control_key]!=wanted_control
                or request['geometry_artifact_id']!=source_record['artifact_id']
                or request['source_binding']!=source_record['source_binding']
                or request['context'].get('baseline_request_binding')!=source_record.get('baseline_request_binding')
                or request['top_cell']!=source_record['top_cell'] or request['dbu_um']!=source_record['dbu_um']
                or request['component_id']!='ch_00'):
            raise ValueError('Retained source/control/request binding differs')
        expected={k:request[k] for k in ('request_id','attempt_id','nonce','profile_id','source_revision_id','geometry_artifact_id','component_id','top_cell','dbu_um')}
        if observation['request_binding']!=expected:raise ValueError('Readback attempt differs from retained request')
        for key,values in seen.items():
            if request[key] in values:raise ValueError('Independent case identity repeated')
            values.add(request[key])
        if index==0:
            if source!=root or native!=job or request['geometry_artifact_id']!=binding['artifact_id']:raise ValueError('Selected positive source differs')
            process_evidence.validate_driver_observation(observation,request)
        else:
            first=cases[0][0]
            if any(request[k]!=first[k] for k in ('source_binding','profile_id','top_cell','dbu_um')):
                raise ValueError('Control source or profile differs from positive')
            if {k:v for k,v in request['context'].items() if k!=control_key}!={k:v for k,v in first['context'].items() if k!=control_key}:
                raise ValueError('Control context differs from positive')
            if controls[index-1].get('geometry_artifact_id')!=request['geometry_artifact_id']:
                raise ValueError('Control reference differs from actual independent readback')
        for kind in ('layout','intended'):
            ref=request['inputs'][kind]
            source_name='parent.gds' if kind=='layout' else 'intended-parent.cir'
            if Path(ref['source_path']).resolve()!=source/source_name:raise ValueError('Staged input is outside exact retained parent source')
            for path in (extraction_request.contained(native,ref['path']),Path(ref['source_path'])):witness.add(path)
            if 'original_path' in ref:witness.add(extraction_request.contained(native,ref['original_path']))
        if Path(request['inputs']['layout']['source_path']).resolve()!=source/'parent.gds':raise ValueError('Native layout is not the retained parent source')
        for ref in record['raw_artifacts']:witness.add(extraction_evidence.contained_member(native,ref['path']))
        if stage:
            # Retain exact original source and circuit identity for every case.
            source_keys=['source_root','source_cases','source_readback','source_rule_result','rules','endpoints','bounds_um','baseline_request_binding']
            source_keys+=list(process_evidence.COMMON_BIAS_CLAIMS) if bias else ['phase_pins','operation_kind'] if stage['control']=='control' else ['source_occurrences','phase_terminal_ids','intended_net']
            for key in source_keys:
                if key not in source_record or not same(source_record[key],source_records[0][key]):raise ValueError('Selector controls changed original source closure')
            originals.append(witness.read(Path(source_record['source_readback'])/'positive-native-observation.json'))
            baseline=Path(source_record['source_root']).resolve(strict=True)
            for name in ('intended-parent.cir','project.json'):
                actual=witness.add(source/name);prior=witness.add(baseline/name)
                if witness.files[actual]!=witness.files[prior]:raise ValueError('Selector source circuit/project changed')
            if bias:
                from .driver_common_bias_return import _intent
                original=witness.add(source/'source-intended-parent.cir')
                if source_record.get('source_circuit_retained')!='source-intended-parent.cir' or witness.files[original]!=_intent(witness.files[witness.add(source/'intended-parent.cir')]):
                    raise ValueError('Finite-return original circuit/ports changed')
        cases.append((request,record,observation,local_summary,native))
    derived=[]
    if stage:
        if any(not same(o,originals[0]) for o in originals):raise ValueError('Controls changed complete original observation')
        if any(not same(p,profiles[0]) for p in profiles):raise ValueError('Selector native profiles differ')
        witness.profile(profiles[0]);witness.current()
        _selector_original(witness,originals[0],profiles[0],source_records[0])
    for index,(request,record,observation,local_summary,native) in enumerate(cases):
        extraction_request.validate_staged(request,native)
        checked=extraction_evidence.inspect_result(record,request=request,artifact_root=native)
        if stage:
            execution=witness.read(native/'execution.yaml');tree=execution.get('process_tree',{})
            if (execution.get('process_release')!='owned context closed' or tree.get('scope')!='windows_job_including_descendants'
                or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
                raise ValueError('Actual stopped selector worker and descendants required')
        if record['execution']['status']!='completed' or len(record['devices'])!=56:raise ValueError('Complete56-device retained result required')
        if observation['normalized_diagnostics']!=record['diagnostics']:raise ValueError('Retained readback differs from normalized diagnostics')
        assessment=observation['assessment'];process_evidence._no_promotion(observation)
        expected_summary=deepcopy(assessment)
        if index==0:expected_summary['selected_process_result']=local_summary.get('selected_process_result')
        if local_summary!=expected_summary:raise ValueError('Case summary differs from complete observation')
        if stage:
            _selector_case(assessment,observation,source_records[index],stage,case_controls[index],originals[index])
            derived.append(dict(name=names[index],request_binding=observation['request_binding'],assessment=local_summary))
            if index==0:positive_members=checked['raw_members']
            continue
        if (assessment.get('schema')!='metahz.rfic-driver-output-access-assessment/1'
                or type(assessment.get('omit_via1')) is not type(None if index==0 else index-1)
                or assessment['omit_via1']!=(None if index==0 else index-1)
                or assessment.get('expected_topology_observed') is not True or assessment.get('all_original_native_partitions_preserved') is not True
                or assessment.get('device_count')!=56 or assessment.get('diagnostics')!=[]):raise ValueError('Completed expected local topology required in all three cases')
        landings=assessment['landings']
        if [r.get('terminal_id') for r in landings]!=['control_driver_ch_00.SEL.X','control_driver_ch_00.SEL_N.X']:
            raise ValueError('Exact independent landing inventory required')
        for i,row in enumerate(landings):
            omitted=index>0 and i==index-1
            if row.get('missing_via1') is not omitted or row.get('expected_relation_observed') is not True or row.get('relation')!=('DISTINCT_SAVED_NATIVE_NETS' if omitted else 'SAME_SAVED_NATIVE_NET'):
                raise ValueError('Independent omission relation differs')
        derived.append(dict(name=names[index],request_binding=observation['request_binding'],**{k:assessment[k] for k in ('device_count','expected_topology_observed','all_original_native_partitions_preserved','landings','diagnostics')}))
        if index==0:positive_members=checked['raw_members']
    if receipt['completed_cases']!=derived:raise ValueError('Complete three-case receipt differs from actual readback records')
    plan=witness.read(rule_plan_path);rule_root=Path(plan['job_dir']).resolve(strict=True)
    if (Path(plan['source_layout']).resolve()!=root/'parent.gds' or plan['rule_set']!='main_core'
            or plan['top_cell']!=cases[0][0]['top_cell'] or plan['profile']['profile_id']!=cases[0][0]['profile_id']):raise ValueError('Selected rules differ from positive parent')
    if any(profile!=plan['profile'] for profile in profiles):raise ValueError('Native and selected-rule profiles differ')
    if not stage:witness.profile(plan['profile'])
    for name in ('process-rule-plan.yaml','input.gds','technology.json','versions.txt','execution.yaml','native.log','result.lyrdb','version-probe/execution.yaml','version-probe/stdout.log'):
        witness.add(extraction_request.contained(rule_root,name))
    for key in ('source_layout','source_technology','source_versions'):witness.add(plan[key])
    for relative in plan['deck_files']:
        witness.add(extraction_request.contained(plan['source_deck'],relative));witness.add(extraction_request.contained(rule_root/'deck',relative))
    witness.current();rules=process_rule_check.collect(plan)
    if rules!=cases[0][3]['selected_process_result'] or rules['violation_count']!=0:raise ValueError('Retained selected rules differ or report violations')
    source=delivery.source_at_revision(project,projection['source_revision_id'])
    request,record,observation,_,_=cases[0]
    entry=process_evidence.make_entry(source,projection,components=[dict(component_id='ch_00',
        extractions=[dict(request=process_evidence.request_projection(request),record=deepcopy(record),local_observation=deepcopy(observation),raw_members=positive_members)],
        process_rules=[rules])],controls=controls)
    result=delivery.export_bundle(project,bundle['evaluations'],process_geometry_artifacts=bundle['process_geometry_artifacts'],
        native_diagnostics=bundle.get('native_diagnostics'),process_geometry_evidence={**bundle.get('process_geometry_evidence',{}),binding['artifact_id']:entry},
        controller_layout_artifacts=bundle.get('controller_layout_artifacts'),circuit_diagnostics=bundle.get('circuit_diagnostics'))
    witness.current()
    return result


def attach(bundle, *, geometry_root, extraction_job, local_observation_path=None,
           process_rule_plan_path=None, controls=()):
    """Recheck exact positive geometry and retained results; return a new bundle.

    Local native readback predicates are retained reports, not recalculated
    here. Their exact attempt binding is checked; offline readers must not
    mistake them for independent execution authentication.
    """
    reopened=delivery.reopen_bundle(bundle)
    if has_errors(reopened['issues']):raise ValueError('Input bundle does not reopen consistently')
    project=reopened['project'];binding=project.get('process_geometry_binding')
    if not binding:raise ValueError('Bound process geometry required')
    projection=bundle['process_geometry_artifacts'][binding['artifact_id']]
    source=delivery.source_at_revision(project,projection['source_revision_id'])
    root=Path(geometry_root).resolve(strict=True);job=Path(extraction_job).resolve(strict=True)
    # These are local producer inputs, governed by the extraction source limit.
    # The portable bundle and its serialized output retain their 16 MiB ceiling.
    original=yaml_io.read_yaml(extraction_request.contained(root,'geometry-projection.json'),max_bytes=extraction_request.LIMIT)
    if not same(process_evidence.geometry_snapshot(original),process_evidence.geometry_snapshot(projection)):
        raise ValueError('Bundle geometry differs from retained extraction producer')
    request=yaml_io.read_yaml(extraction_request.contained(job,'request.yaml'),max_bytes=LIMIT)
    extraction_request.validate_staged(request,job)
    cid=request['component_id'];instances=[i for i in projection['instances'] if i['component_id']==cid]
    if len(instances)!=1:raise ValueError('Extraction component absent from geometry')
    master_id=instances[0]['master_id'];extraction_request.verify_master_geometry(root,projection,master_id)
    generated=yaml_io.read_yaml(extraction_request.contained(root,'process-geometry.json'),max_bytes=extraction_request.LIMIT)
    gds=extraction_request.contained(root,generated['masters'][master_id]['gds_path']).resolve(strict=True)
    if Path(request['inputs']['layout']['source_path']).resolve(strict=True)!=gds:
        raise ValueError('Extraction original layout is not the selected geometry master')
    record=yaml_io.read_yaml(extraction_request.contained(job,'result.yaml'),max_bytes=LIMIT)
    checked=extraction_evidence.inspect_result(record,request=request,artifact_root=job)
    observation=None if local_observation_path is None else yaml_io.read_yaml(local_observation_path,max_bytes=LIMIT)
    process_evidence.validate_local_observation(observation,request)
    rules=[]
    if process_rule_plan_path is not None:
        plan=yaml_io.read_yaml(process_rule_plan_path,max_bytes=LIMIT)
        if Path(plan['source_layout']).resolve(strict=True)!=gds:
            raise ValueError('Rule-check source layout differs from selected geometry')
        rules.append(process_rule_check.collect(plan))
    components=[{'component_id':cid,'extractions':[{'request':process_evidence.request_projection(request),
        'record':deepcopy(record),'raw_members':checked['raw_members'],'local_observation':observation}],
        'process_rules':rules}]
    entry=process_evidence.make_entry(source,projection,components=components,controls=controls)
    return delivery.export_bundle(project,bundle['evaluations'],
        process_geometry_artifacts=bundle['process_geometry_artifacts'],
        native_diagnostics=bundle.get('native_diagnostics'),
        process_geometry_evidence={**bundle.get('process_geometry_evidence',{}),binding['artifact_id']:entry},
        controller_layout_artifacts=bundle.get('controller_layout_artifacts'),
        circuit_diagnostics=bundle.get('circuit_diagnostics'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',required=True);parser.add_argument('--geometry-root',required=True)
    parser.add_argument('--extraction-job',required=True);parser.add_argument('--local-observation')
    parser.add_argument('--process-rule-plan');parser.add_argument('--controls')
    parser.add_argument('--out',required=True);args=parser.parse_args()
    target=Path(args.out)
    if target.exists():raise FileExistsError('Refusing to overwrite retained evidence')
    result=attach(yaml_io.read_yaml(args.bundle,max_bytes=LIMIT),geometry_root=args.geometry_root,
        extraction_job=args.extraction_job,local_observation_path=args.local_observation,
        process_rule_plan_path=args.process_rule_plan,
        controls=[] if not args.controls else yaml_io.read_yaml(args.controls,max_bytes=1024**2))
    # Keep the existing byte ceiling while reducing whitespace for exact masks
    # and their independent portable witness. No geometry is omitted.
    text=yaml_io.dumps(result,indent=1)
    if len(text.encode('utf-8'))>LIMIT:raise ValueError('Portable bundle exceeds16MiB; no output published')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)


if __name__=='__main__':main()



def _admit_input_supply_files(ctx,rows,readback,selected_rule_result,pdk_source):
    """Recompute all retained25b finite assertions without a DB query/dispatch."""
    from . import driver_input_access as access
    w=ctx.batch.inputs;readback=w.plain(readback);w.tree(readback);w.rules(selected_rule_result)
    for row in rows:w.tree(row['source']);w.native(row['native'])
    ctx.check();receipt=w.read(readback/'batch-receipt.yaml');summary=w.read(readback/'summary.yaml')
    if (set(receipt)!={'schema','operation','status','completed_cases','error','input_witness','physical_qualified','rf_qualified','parent_adopted'}
        or receipt['schema']!='metahz.rfic-driver-output-batch/1' or receipt['operation']!='inspect_driver_input_supply_access'
        or receipt['status']!='COMPLETED' or receipt['error'] is not None or any(receipt[k] is not False for k in ('physical_qualified','rf_qualified','parent_adopted'))
        or summary!=dict(version=access.REROUTE_VERSION,cases=receipt['completed_cases'],**access._claims(access.REROUTE_VERSION))):
        raise ValueError('Completed exact four-case25b saved readback required')
    captured=receipt['input_witness']
    if (type(captured) is not dict or set(captured)!={'captured_bytes','retained_bytes','file_count','tree_count','maximum_bytes'}
        or any(type(v)is not int or v<=0 for v in captured.values()) or not captured['retained_bytes']<=captured['captured_bytes'] or captured['retained_bytes']>captured['maximum_bytes']):
        raise ValueError('Complete bounded readback capture scope required')
    cases=[];sources=[];done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    for row in rows:
        root=w.plain(row['source']);job=w.plain(row['native']);source=access._verify(root,ctx,pdk_source)
        if source['version']!=access.REROUTE_VERSION or source['artifact_id']!=row['artifact_id'] or source['control']!=row['control']:
            raise ValueError('Exact25b independent source control required')
        request=w.read(job/'request.yaml');plan=w.read(job/'extraction-plan.yaml');record=w.read(job/'result.yaml');execution=w.read(job/'execution.yaml')
        observation=w.read(readback/(row['name']+'-native-observation.json'))
        if (type(observation)is not dict or observation.get('schema')!='metahz.rfic-driver-input-supply-access-observation/1'
            or set(observation)!={'schema','request_binding','source_root','source_database','saved_inventory','native_regions','unavailable_queries','assessment','raw_saved_replay','raw_diagnostics','normalized_diagnostics',*access._claims(access.REROUTE_VERSION)}):
            raise ValueError('Exact completed25b observation schema required')
        if (plan['request']!=request or plan['profile']!=ctx.profile or w.plain(plan['job_dir'])!=job
            or request['context']!=access._native_context(source) or request['component_id']!='ch_00'
            or request['source_binding']!=source['source_binding'] or request['source_revision_id']!=source['source_binding']['design_revision_id']
            or request['geometry_artifact_id']!=source['artifact_id'] or request['top_cell']!=source['top_cell'] or request['dbu_um']!=.001
            or request['profile_id']!=ctx.profile['profile_id'] or request['required_families']!=access.FAMILIES
            or w.plain(request['inputs']['layout']['source_path'])!=root/'parent.gds'
            or w.plain(request['inputs']['intended']['source_path'])!=root/'intended-parent.cir'
            or observation['request_binding']!={k:request[k] for k in access.database.IDENTITY}
            or w.plain(observation['source_root'])!=root or w.plain(observation['source_database'])!=job/'native/result.l2n'):
            raise ValueError('Exact retained25b source/native/profile binding required')
        access.access._request_identity(request,seen);extraction_request.validate_staged(request,job)
        tree=execution.get('process_tree',{})
        if (any(execution.get(k)!=request[k] for k in access.database.IDENTITY) or execution.get('command')!=plan['command']
            or execution.get('status')!='COLLECTED' or execution.get('process_release')!='owned context closed'
            or type(execution.get('exit_code')) is not int or execution['exit_code']!=0 or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k))is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
            raise ValueError('Actual stopped owned25b receipt required')
        checked=extraction_evidence.inspect_result(record,request=request,artifact_root=job)
        if (record['execution'].get('status')!='completed' or type(record['execution'].get('exit_code'))is not int or record['execution']['exit_code']!=0
            or record['recognition']!={'status':'complete'} or record['comparison']!={'status':'not_requested'}
            or record['process_rules']!={'status':'not_requested'} or record['reduction_map']!=[] or len(record['devices'])!=56):
            raise ValueError('Completed unreduced56 recognition required')
        raw=w.read(job/'native/raw-extraction.json')
        if (raw['observation_scope']['run_mode']!='flat' or observation['normalized_diagnostics']!=record['diagnostics']
            or observation['raw_diagnostics']!=raw.get('diagnostics',[]) or observation['raw_saved_replay']!=access.database.compare(raw,observation['saved_inventory'])):
            raise ValueError('Exact retained raw/saved distinction required')
        expected=access.assess(source,ctx.original,observation['saved_inventory'],observation['native_regions'],unavailable=observation['unavailable_queries'])
        if expected!=observation['assessment'] or expected['expected_topology_observed'] is not True or expected['diagnostics']!=[]:
            raise ValueError('All current finite25b assertions must recompute successfully')
        if any(not same(observation.get(k),v) for k,v in access._claims(access.REROUTE_VERSION).items()):raise ValueError('No25b qualification promotion')
        local=deepcopy(expected)
        if row['control'] is None:
            local['selected_process_result']=access.parent._collect_rule_result(selected_rule_result,source_layout=root/'parent.gds',top_cell=source['top_cell'],source_binding=dict(source['source_binding'],artifact_id=source['artifact_id'],component_id='ch_00'))
        if not same(w.read(readback/(row['name']+'-summary.yaml')),local):raise ValueError('Current25b summary differs from complete assertion')
        done.append(dict(name=row['name'],request_binding=observation['request_binding'],assessment=local))
        cases.append(dict(request=request,record=record,observation=observation,raw_members=checked['raw_members'],summary=local));sources.append(source);ctx.check()
    if not same(done,receipt['completed_cases']):raise ValueError('Exact four-case25b receipt differs')
    return dict(cases=cases,sources=sources)


def _attach_admitted_input_supply(bundle,admitted):
    """Only called inside the source author's live publication operation."""
    reopened=delivery.reopen_bundle(bundle)
    if has_errors(reopened['issues']):raise ValueError('Input complete bundle fails admission')
    project=reopened['project'];binding=project['process_geometry_binding'];projection=bundle['process_geometry_artifacts'][binding['artifact_id']]
    if (projection['compound']['source_parent']['schema']!=process_geometry.INPUT_SUPPLY_SCHEMA
        or projection['compound']['source_parent']['version']!=process_geometry.INPUT_SUPPLY_VERSION):raise ValueError('Exact25b compound binding required')
    cases=admitted['cases'];positive=cases[0];observation=deepcopy(positive['observation'])
    if binding['artifact_id']!=positive['request']['geometry_artifact_id']:raise ValueError('Exact positive25b binding required')
    def portable(case,source):
        from .driver_output_access import _poly,_plain
        value=deepcopy(case['observation'])
        value['source_queries']=dict(artifact_id=source['artifact_id'],version=source['version'],selector_original_net=source['plan']['source_selector_net'],
            landings=[dict(key=p['key'],pin_ids=deepcopy(p['pin_ids']),lower=_poly(_plain('lower','Metal1',p['proposal']['metal1']),.001),upper=_poly(_plain('upper','Metal2',p['proposal']['metal2']),.001),cut=_poly(_plain('cut','Via1',p['proposal']['via1']),.001)) for p in source['plan']['landings']],
            replacement_wire=[dict(id=p['id'],polygon=_poly(p,.001)) for p in source['plan']['replacement_wire']['installed']],
            substituted_material=deepcopy(source['sel_reroute']['removed_exclusive_metal2']))
        return value
    observation=portable(positive,admitted['sources'][0])
    observation['control_observations']=[]
    for name,c,s in zip(('sel_a_via1','sel_n_a_via1','vdd_via1'),cases[1:],admitted['sources'][1:],strict=True):
        full=portable(c,s)
        compact=dict(schema='metahz.rfic-driver-input-supply-control-assertion/1',request_binding=deepcopy(full['request_binding']),
            record_reference='driver-input-access-readback-25b/'+name+'-native-observation.json',
            source_reference=Path(full['source_root']).name+'/input-access.yaml',database_reference=Path(full['source_database']).parent.parent.name+'/native/result.l2n',
            source_queries=full['source_queries'],saved_net_ids=[r['id'] for r in full['saved_inventory']['nets']],original_net_map=deepcopy(full['assessment']['original_conductor_support']['net_map']),
            assessment={k:deepcopy(full['assessment'][k]) for k in ('version','control','landings','replacement_wire_support','expected_topology_observed','all_original_native_partitions_preserved')},
            raw_saved_replay=deepcopy(full['raw_saved_replay']),verification=deepcopy(process_evidence.INPUT_CONTROL_VERIFICATION),**{k:deepcopy(full[k]) for k in process_evidence.INPUT_SUPPLY_CLAIMS})
        observation['control_observations'].append(dict(request=process_evidence.request_projection(c['request']),observation=compact))
    controls=[dict(geometry_artifact_id=c['request']['geometry_artifact_id'],component_id='ch_00',relationship='negative_control',reference='driver-input-access-readback-25b/'+name+'-summary.yaml',included=False)
        for name,c in zip(('sel_a_via1','sel_n_a_via1','vdd_via1'),cases[1:],strict=True)]
    source=delivery.source_at_revision(project,projection['source_revision_id'])
    entry=process_evidence.make_entry(source,projection,components=[dict(component_id='ch_00',extractions=[dict(request=process_evidence.request_projection(positive['request']),record=deepcopy(positive['record']),local_observation=observation,raw_members=positive['raw_members'])],process_rules=[positive['summary']['selected_process_result']])],controls=controls)
    return delivery.export_bundle(project,bundle['evaluations'],process_geometry_artifacts=bundle['process_geometry_artifacts'],process_geometry_evidence={**bundle.get('process_geometry_evidence',{}),binding['artifact_id']:entry},
        native_diagnostics=bundle.get('native_diagnostics'),controller_layout_artifacts=bundle.get('controller_layout_artifacts'),circuit_diagnostics=bundle.get('circuit_diagnostics'))
