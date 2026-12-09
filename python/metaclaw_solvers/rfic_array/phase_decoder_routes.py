"""Two finite decoder-to-driver signals on a current admitted private70 parent.

No external supply, new body tie, circuit lowering or RF qualification. Public
entrypoints replay parent26; geometry-only helpers cannot create native proof.
"""
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import phase_driver_parent as parent,driver_output_access as metal
from . import driver_input_access as inputs,driver_selector_route as selector
from . import phase_control_complement as polygons,control_decoder_signals as signals
from . import extraction_request,extraction_backend,extraction_database as database

SCHEMA='metahz.rfic-private-decoder-driver-routes/1'
VERSION='ihp-private70-decoder-driver-two-signal-v1'
CELL='decoder_driver_signal_access_v1'
KEYS=('SEL','SEL_N')
SOURCE_PINS=('AND_SEL.X','AND_SEL_N.X')
TARGET_KEYS=('sel_a','sel_n_a')
CONTROLS=(None,'sel_via1','sel_wire_gap','sel_n_via1','sel_n_wire_gap')
NAMES=('positive',*CONTROLS[1:])
SCOPE='Two source-exact finite decoder output to driver input connections; unchanged14-port circuit, supplies, body domains, sequencing and RF unqualified'
MAX_SITE_PAIRS=64
MAX_LANDINGS_PER_ENDPOINT=64


def _claims():
    return dict(physical_qualified=False,rf_qualified=False,parent_adopted=False,body_access_verified=False,
        body_domain_qualified=False,external_ground_connected=False,external_supply_connected=False,
        timing_qualified=False,controller_connected=False,circuit_lowering_status='not_performed',
        projection_status='blocked_pending_separate_compound_contract')


def _control(value):
    if value is not None and (type(value) is not str or value not in CONTROLS):raise ValueError('Exact independent signal control required')
    return (None,None) if value is None else ((0 if value in ('sel_via1','sel_wire_gap') else 1),('via1' if value.endswith('via1') else 'wire_gap'))


def _support(shape,regions,symbol):
    q=metal.access.full_polygon_support(metal._poly(shape,.001),regions,symbol=symbol)
    if q['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(q['net_ids'])!=1:raise ValueError('Whole source face lacks unique native support')
    return q


def _island(face,shapes,layer,regions,symbol,expected):
    selected=[s for s in shapes if s['layer_id']==layer and (metal._region(face,.001)-metal._region(s,.001)).is_empty()]
    if len(selected)!=1:raise ValueError('One finite connected source island must cover complete endpoint')
    q=_support(selected[0],regions,symbol)
    if q['net_ids']!=[expected]:raise ValueError('Source finite island differs from actual endpoint native support')
    return selected[0],q


def _landing_shapes(index,proposal,rule):
    return [metal._plain(f'decoder_{index}_{kind}',layer,proposal[kind]) for kind,layer in inputs._layers(rule)]


def _wire_candidates(index,landing,target,shapes,all_landings,prior,*,rule,bounds):
    """Both traversal directions; only exact local M2 islands are exempted."""
    import pya
    upper=rule['upper'];masks=upper['source_masks']
    start=metal._region(metal._plain('new',masks['metal2_drw'],landing['metal2']),.001)
    end=metal._region(target['island'],.001);allowed=start+end;foreign=[];cuts=[]
    owned=set(s['id'] for s in all_landings if s['id'].startswith(f'decoder_{index}_'))
    for shape in shapes+all_landings+prior:
        r=metal._region(shape,.001)
        if shape['id']==target['island']['id'] or shape['id'] in owned:continue
        if shape['layer_id'] in (masks['via1_drw'],masks['via2_drw']) and (r-end).is_empty():
            cuts.append(shape['id']);continue # No new coverage of these unchanged full cut faces.
        foreign.append((shape,r))
    forbidden=polygons._metal2_obstacles(foreign,wire_rule=upper,dbu=.001)
    anchors=[landing['center_um'],target['anchor_um']];groups=[start,end]
    seen=set()
    for order in ((0,1),(1,0)):
        plan=selector._wire_plan([anchors[i] for i in order],[groups[i] for i in order],forbidden,
            rule=upper,dbu=.001,bounds=bounds,wire_gap=False,nets=[str(i) for i in order],
            supports=[dict(status='SOURCE_GEOMETRY_ONLY') for _ in order],allowed={target['island']['id']},allowed_cuts=cuts)
        pts=tuple(tuple(p) for p in plan.get('route',{}).get('centerline_um',[]));key=(plan['status'],plan.get('reason'),min(pts,tuple(reversed(pts))))
        if key in seen:continue
        seen.add(key)
        if plan['status']=='proposed':
            for n,shape in enumerate(plan['installed']):shape['id']=f'decoder_signal_{index}_wire_{n}'
            plan['routing_endpoint_order']=list(order)
        yield plan


def plan(endpoints,shapes,regions,*,rule,bounds,cancelled=None):
    """Reserve both landings and forward-check both routing orders.

    A bounded candidate catalogue failure is not global geometric infeasibility.
    No native observation is synthesized for the proposed upper landings.
    """
    import pya
    if [e['key'] for e in endpoints]!=list(KEYS) or len({s['id'] for s in shapes})!=len(shapes):raise ValueError('Exact ordered endpoints/unique source shapes required')
    source_nets=[e[k]['native_net_id'] for e in endpoints for k in ('source','target')]
    if len(set(source_nets))!=4 or any(not isinstance(n,str) or not n for n in source_nets):raise ValueError('Four distinct finite source-native endpoint nets required')
    for shape in shapes:metal._poly(shape,.001)
    options=[];selected=[];targets=[];search=[]
    for index,endpoint in enumerate(endpoints):
        src=endpoint['source'];dst=endpoint['target']
        if src['terminal_id']!=SOURCE_PINS[index] or dst['access_key']!=TARGET_KEYS[index]:raise ValueError('Exact decoder X/driver A correspondence required')
        if not src['polygons']:raise ValueError('Complete decoder source pin required')
        union=pya.Region()
        for p in src['polygons']:
            if p['layer']!='Metal1':raise ValueError('Actual decoder Metal1 pin required')
            union+=metal._region(p,.001)
        face=metal._shape('pin',rule['lower']['masks']['metal1_drw'],union,.001)
        island,support=_island(face,shapes,face['layer_id'],regions,'metal1_con',src['native_net_id'])
        target,t_support=_island(dst['face'],shapes,rule['upper']['source_masks']['metal2_drw'],regions,'metal2_con',dst['native_net_id'])
        anchor=[parent.parent._units(v,.001) for v in dst['anchor_um']]
        if not (pya.Region(pya.Box(anchor[0]-1,anchor[1]-1,anchor[0]+1,anchor[1]+1))-metal._region(dst['face'],.001)).is_empty():
            raise ValueError('Driver anchor must be inside its actual full Metal2 landing')
        selected.append(dict(island=island,support=support));targets.append(dict(island=target,support=t_support,anchor_um=dst['anchor_um']))
        proposals=[];rejected=[];tested=0;truncated=False
        for pin in src['polygons']:
            for proposal in inputs._pin_candidates(pin,rule['escape']):
                if len(proposals)>=MAX_LANDINGS_PER_ENDPOINT:truncated=True;break
                tested+=1
                metal._cancel(cancelled);errors=metal._screen(proposal,island,shapes,rule=rule,dbu=.001,bounds=bounds)
                if not errors and not any(same(proposal,p) for p in proposals):proposals.append(proposal)
                elif len(rejected)<32:rejected.append(dict(center_um=proposal['center_um'],errors=errors))
            if truncated:break
        options.append(proposals);search.append(dict(key=endpoint['key'],retained_legal_landings=len(proposals),
            candidates_screened=tested,catalogue_truncated=truncated,sample_rejections=rejected))
    if not all(options):return dict(status='blocked',reason='NO_FINITE_DECODER_VIA1_M2_ESCAPE',landing_search=search)
    tried=0;failures=[]
    # Diagonal ordering explores changes at either endpoint before consuming
    # the complete budget on variants of only the second endpoint.
    catalogue=sorted(product(range(len(options[0])),range(len(options[1]))),key=lambda pair:(sum(pair),pair))
    for indices in catalogue:
        if tried>=MAX_SITE_PAIRS:break
        pair=[options[i][n] for i,n in enumerate(indices)]
        tried+=1;metal._cancel(cancelled);reserved=[s for i,p in enumerate(pair) for s in _landing_shapes(i,p,rule)]
        if any(metal._screen(pair[i],selected[i]['island'],shapes+[s for s in reserved if not s['id'].startswith(f'decoder_{i}_')],
            rule=rule,dbu=.001,bounds=bounds) for i in range(2)):continue
        for order in ((0,1),(1,0)):
            def visit(depth,chosen,installed):
                metal._cancel(cancelled)
                if depth==2:return chosen
                i=order[depth]
                for wire in _wire_candidates(i,pair[i],targets[i],shapes,reserved,installed,rule=rule,bounds=bounds):
                    if wire['status']!='proposed':
                        if len(failures)<32:failures.append(dict(key=KEYS[i],reason=wire.get('reason'),site_pair=tried))
                        continue
                    result=visit(depth+1,{**chosen,i:wire},installed+wire['installed'])
                    if result is not None:return result
                return None
            wires=visit(0,{},[])
            if wires is None:continue
            positive=dict(status='proposed',landings=[dict(proposal=p,**selected[i]) for i,p in enumerate(pair)],targets=targets,
                wires=[wires[i] for i in range(2)],endpoints=deepcopy(endpoints),rules=deepcopy(rule),bounds_um=list(bounds),
                search=dict(site_pairs_tried=tried,routing_order=list(order),maximum_site_pairs=MAX_SITE_PAIRS),landing_search=search,
                scope=SCOPE,**_claims())
            # Every independent cut is derived from this one positive plan;
            # each final physical graph is checked before source publication.
            for control in CONTROLS:validate_installed(positive,shapes,installed(positive,control),control=control)
            return positive
    return dict(status='blocked',reason='NO_ROUTE_IN_REVIEWED_TWO_SIGNAL_CATALOGUE',landing_search=search,
        site_pairs_tried=tried,total_site_pairs=len(options[0])*len(options[1]),maximum_site_pairs=MAX_SITE_PAIRS,
        sampled_path_failures=failures,global_geometric_impossibility=False)


def installed(proposal,control=None):
    import pya
    index,kind=_control(control)
    if proposal.get('status')!='proposed' or len(proposal['landings'])!=2 or len(proposal['wires'])!=2:raise ValueError('One complete frozen two-signal proposal required')
    result=[];rule=proposal['rules']
    for i,landing in enumerate(proposal['landings']):
        result += [s for s in _landing_shapes(i,landing['proposal'],rule) if not (i==index and kind=='via1' and s['id']==f'decoder_{i}_via1')]
        wire=pya.Region()
        for s in proposal['wires'][i]['installed']:wire+=metal._region(s,.001)
        if i==index and kind=='wire_gap':wire-=metal._region(proposal['wires'][i]['gap'],.001)
        for n,row in enumerate(polygons._polygons(wire.merged(),.001)):
            result.append(dict(row,id=f'decoder_signal_{i}_wire_{n}',layer_id=rule['upper']['source_masks']['metal2_drw'],ownership='external_signal_route_partition_pending'))
    return result


def _hard_groups(endpoints,shapes,cuts,rule):
    """Geometry graph uses only explicit new Via1s, never same-net labels."""
    import pya
    lids=(rule['lower']['masks']['metal1_drw'],rule['upper']['source_masks']['metal2_drw'])
    islands=[];by_layer={}
    for lid in lids:
        whole=pya.Region()
        for s in shapes:
            if s['layer_id']==lid:whole+=metal._region(s,.001)
        by_layer[lid]=[]
        for p in whole.merged().each():by_layer[lid].append(len(islands));islands.append(pya.Region(p))
    roots=list(range(len(islands)))
    def root(i):
        while roots[i]!=i:i=roots[i]
        return i
    def covered(face,lid):return [i for i in by_layer[lid] if not face.is_empty() and (face-islands[i]).is_empty()]
    margin=parent.parent._units(max(rule['escape']['raw_values_um'][k] for k in ('V1_c1','M2_c1')),.001)
    for s in cuts:
        face=metal._region(s,.001).sized(margin);a=covered(face,lids[0]);b=covered(face,lids[1])
        if len(a)!=1 or len(b)!=1:raise ValueError('Whole new cut plus actual enclosure lacks finite lower/upper support')
        roots[root(b[0])]=root(a[0])
    groups={}
    for n,e in enumerate(endpoints):
        for kind,lid in (('source',lids[0]),('target',lids[1])):
            face=pya.Region()
            for p in e[kind]['polygons'] if kind=='source' else [e[kind]['face']]:face+=metal._region(p,.001)
            match=covered(face,lid)
            if len(match)!=1:raise ValueError('Complete original endpoint lacks finite native/source island')
            groups.setdefault(root(match[0]),[]).append(f'{n}.{kind}')
    return sorted(sorted(v) for v in groups.values())


def expected_groups(control=None):
    index,_=_control(control);rows=[]
    for i in range(2):rows.extend([[f'{i}.source'],[f'{i}.target']] if i==index else [[f'{i}.source',f'{i}.target']])
    return sorted(rows)


def validate_installed(proposal,original,added,*,control=None):
    import pya
    rule=proposal['rules']
    if not same(added,installed(proposal,control)):raise ValueError('Exact positive-derived causal omission required')
    active=original+added;cuts=[s for s in added if s['layer_id']==rule['lower']['masks']['via1_drw']]
    if _hard_groups(proposal['endpoints'],active,cuts,rule)!=expected_groups(control):raise ValueError('Independent complete-face signal partition differs')
    for i in range(2):
        wire=pya.Region()
        for s in added:
            if s['id'].startswith(f'decoder_signal_{i}_'):wire+=metal._region(s,.001)
        allowed=metal._region(proposal['targets'][i]['island'],.001)+metal._region(metal._plain('upper','unused',proposal['landings'][i]['proposal']['metal2']),.001)
        if selector._same_net_screen((wire+allowed).merged(),wire,rule=rule['upper'],dbu=.001):raise ValueError('Final wire width/notch/wide-material screen failed')
    return True


class _Context:
    def __init__(self,source,native,readback,rules,*,outputs=(),cancelled=None):
        self.source=metal._Inputs.plain(source);self.native=metal._Inputs.plain(native)
        self.readback=metal._Inputs.plain(readback);self.rules=metal._Inputs.plain(rules);self.cancelled=cancelled
        self.record,self.base=parent._verify_decoder_parent(self.source,outputs=outputs,cancelled=cancelled)
        self.inputs=self.base.inputs;self.profile=self.base.profile;self.outputs=tuple(outputs)
        self.inputs.native(self.native);self.inputs.tree(self.readback);self.inputs.rules(self.rules)
        self.check()
        # The full independently reopened parent report is mandatory; the
        # enclosing fresh context keeps every ancestor current through exit.
        self.original=parent.inspect_decoder_parent(self.native,self.source,cancelled=cancelled)
        retained=self.inputs.read(self.readback/'native-observation.json')
        if not same(retained,self.original):raise ValueError('Actual current parent26 saved report differs')
        assessment=deepcopy(self.original['assessment'])
        if assessment['expected_unrouted_baseline_observed'] is not True or assessment['device_count']!=70:
            raise ValueError('Complete actual70 parent baseline required')
        assessment['selected_process_result']=parent._collect_rule_result(self.rules,source_layout=self.source/'parent.gds',
            top_cell=self.record['top_cell'],source_binding=dict(self.record['source_binding'],artifact_id=self.record['artifact_id'],component_id='ch_00'))
        if not same(assessment,self.inputs.read(self.readback/'summary.yaml')):raise ValueError('Exact current parent26 main_core/readback summary required')
        self.check()

    def check(self):
        metal._cancel(self.cancelled);self.base.check();metal._safe_outputs(self.inputs,self.outputs)


def _geometry(ctx):
    import pya
    kl=pya.Layout();kl.read(str(ctx.source/'parent.gds'));top=kl.cell(parent.DECODER_TOP)
    if kl.dbu!=.001 or top is None or kl.cell(CELL) is not None:raise ValueError('Unmodified current70 source/grid required')
    shapes=[]
    for (layer,datatype),region in sorted(parent.parent._observed(kl,top,pya.Trans())[0].items()):
        for poly in region.merged().each():shapes.append(metal._shape(f'old_{layer}_{datatype}_{len(shapes)}',f'gds:{layer}:{datatype}',pya.Region(poly),.001))
    occurrences={o['component_id']:o for o in ctx.record['occurrences']}
    if occurrences['current_parent']['translation_um']!=[0.,0.]:raise ValueError('Current parent must retain its identity transform')
    shift=occurrences['control_decoder_ch_00']['translation_um'];endpoints=[]
    maps=ctx.original['assessment']['original_conductor_support']
    decoder=ctx.base.decoder_record;driver=ctx.base.input_record
    rule=metal.rules(ctx.base.pycell)
    driver_landings={r['key']:r for r in driver['plan']['landings']}
    pin_nets=ctx.base.decoder_report['assessment']['full_pin_native_support']
    for i,key in enumerate(KEYS):
        pins=[p for p in decoder['terminals'] if p['id']==SOURCE_PINS[i]]
        if len(pins)!=1 or pins[0]['terminal']!='X':raise ValueError('Exact decoder source output pin required')
        pin=deepcopy(pins[0])
        if 'gds:'+':'.join(str(v) for v in pin['layer'])!=rule['lower']['masks']['metal1_drw']:
            raise ValueError('Exact recorded decoder pin source layer required')
        source_polygons=[dict(layer='Metal1',outer_um=deepcopy(p),holes_um=[]) for p in pin['polygons_um']]
        for polygon in source_polygons:
            for ring in [polygon['outer_um'],*polygon.get('holes_um',[])]:
                for point in ring:
                    for axis in range(2):point[axis]=round(point[axis]+shift[axis],12)
        source_ids=pin_nets.get(SOURCE_PINS[i],[])
        support=next(r for r in ctx.base.input_report['assessment']['landings'] if r['key']==TARGET_KEYS[i])['upper_support']
        if len(source_ids)!=1 or support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:raise ValueError('Complete original decoder/driver pin support required')
        src=maps['control_decoder_ch_00']['net_map'].get(source_ids[0]);dst=maps['current_parent']['net_map'].get(support['net_ids'][0])
        proposal=driver_landings[TARGET_KEYS[i]]['proposal']
        endpoints.append(dict(key=key,source=dict(terminal_id=SOURCE_PINS[i],polygons=source_polygons,native_net_id=src),
            target=dict(access_key=TARGET_KEYS[i],native_net_id=dst,anchor_um=deepcopy(proposal['center_um']),
                face=metal._plain('driver_'+key,rule['upper']['source_masks']['metal2_drw'],proposal['metal2']))))
    body={t['net_id'] for d in ctx.original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if body&{e[k]['native_net_id'] for e in endpoints for k in ('source','target')}:raise ValueError('Actual body native net cannot be a signal endpoint')
    return kl,top,shapes,endpoints,rule,ctx.record['placement']['reservation_bounds_um']


def _metadata(ctx,artifact_id,proposal,control):
    identifier(artifact_id,'decoder route artifact');_control(control)
    if artifact_id==ctx.record['artifact_id']:
        raise ValueError('Decoder route artifact must differ from its baseline parent artifact')
    return dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,source_binding=deepcopy(ctx.record['source_binding']),
        source_root=str(ctx.source),source_native=str(ctx.native),source_readback=str(ctx.readback),source_rules=str(ctx.rules),
        source_occurrences=deepcopy(ctx.record['occurrences']),baseline_request_binding=deepcopy(ctx.original['request_binding']),
        top_cell=parent.DECODER_TOP,dbu_um=.001,ports=list(parent.DECODER_PORTS),control=control,plan=deepcopy(proposal),
        installed=installed(proposal,control) if proposal['status']=='proposed' else [],
        status='generated_unqualified' if proposal['status']=='proposed' else 'blocked',scope=SCOPE,**_claims())


def _write(ctx,out,artifact_id,control,geometry,proposal):
    import pya
    if out.exists():raise FileExistsError('Immutable decoder route case')
    record=_metadata(ctx,artifact_id,proposal,control);ctx.check();out.mkdir(parents=True,exist_ok=False)
    if proposal['status']=='proposed':
        # Each case starts from a separate reopening of exactly the baseline.
        kl=pya.Layout();kl.read(str(ctx.source/'parent.gds'));top=kl.cell(parent.DECODER_TOP);cell=kl.create_cell(CELL)
        validate_installed(proposal,geometry[2],record['installed'],control=control)
        for s in record['installed']:
            _,layer,datatype=s['layer_id'].split(':');cell.shapes(kl.layer(int(layer),int(datatype))).insert(metal._region(s,.001))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()));kl.write(str(out/'parent.gds'))
        current=pya.Layout();current.read(str(out/'parent.gds'))
        selector._preserved(geometry[0],current,parent.DECODER_TOP,record['installed'],owned_cell=CELL)
        for name in ('intended-parent.cir','source-intended-parent.cir','source-decoder.cir','project.json'):
            (out/name).write_bytes((ctx.source/name).read_bytes())
    ctx.check();yaml_io.write_yaml(out/'decoder-routes.yaml',record,max_bytes=parent.parent.LIMIT);return record


def generate_cases(source,*,native,readback,selected_rule_result,cases,cancelled=None):
    """Five source variants share only this fresh call-local baseline admission."""
    rows=_rows(cases,new=True);ctx=_Context(source,native,readback,selected_rule_result,outputs=[r['source'] for r in rows],cancelled=cancelled)
    geometry=_geometry(ctx);proposal=plan(geometry[3],geometry[2],ctx.original['native_regions'],rule=geometry[4],bounds=geometry[5],cancelled=cancelled)
    result=[]
    for row in rows:
        ctx.check();record=_write(ctx,Path(row['source']),row['artifact_id'],row['control'],geometry,proposal)
        result.append(dict(row,status=record['status']))
        if record['status']=='blocked':break
    ctx.check();return result


def _rows(cases,*,new):
    if not isinstance(cases,list) or len(cases)!=len(CONTROLS):raise ValueError('Exact five independently identified cases required')
    rows=deepcopy(cases);paths=[];ids=set()
    for row,name,control in zip(rows,NAMES,CONTROLS,strict=True):
        if set(row)!={'name','control','source','artifact_id'} or row['name']!=name or row['control']!=control:raise ValueError('Closed five-case source matrix required')
        identifier(row['artifact_id'],'route artifact')
        if row['artifact_id'] in ids:raise ValueError('Distinct case artifact identities required')
        ids.add(row['artifact_id']);path=metal._output_path(row['source']) if new else metal._Inputs.plain(row['source'])
        if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in paths):raise ValueError('Disjoint case directories required')
        if new and path.exists():raise FileExistsError('Case already exists')
        paths.append(path);row['source']=str(path)
    return rows


def _verified(root,*,outputs=(),cancelled=None):
    root=metal._Inputs.plain(root);r=parent._yaml(root/'decoder-routes.yaml')
    if r.get('schema')!=SCHEMA or r.get('version')!=VERSION or r.get('status')!='generated_unqualified':raise ValueError('Current complete route source required')
    ctx=_Context(r['source_root'],r['source_native'],r['source_readback'],r['source_rules'],outputs=outputs,cancelled=cancelled)
    ctx.inputs.tree(root);ctx.check();geometry=_geometry(ctx)
    proposal=plan(geometry[3],geometry[2],ctx.original['native_regions'],rule=geometry[4],bounds=geometry[5],cancelled=cancelled)
    if not same(r,ctx.inputs.read(root/'decoder-routes.yaml')):raise ValueError('Source record changed during capture')
    _verify_case(root,ctx,geometry,proposal);ctx.check();return r,ctx


def _verify_case(root,ctx,geometry,proposal):
    import pya
    r=parent._yaml(root/'decoder-routes.yaml')
    if proposal['status']!='proposed' or not same(r,_metadata(ctx,r['artifact_id'],proposal,r['control'])):raise ValueError('Exact recomputed source plan/identity differs')
    validate_installed(proposal,geometry[2],r['installed'],control=r['control'])
    current=pya.Layout();current.read(str(root/'parent.gds'))
    if current.dbu!=.001:raise ValueError('Exact route source grid required')
    selector._preserved(geometry[0],current,parent.DECODER_TOP,r['installed'],owned_cell=CELL)
    for name in ('intended-parent.cir','source-intended-parent.cir','source-decoder.cir','project.json'):
        if (root/name).read_bytes()!=(ctx.source/name).read_bytes():raise ValueError('Original14-port circuit/project bytes changed')
    ctx.check();return r


def verify(root,*,cancelled=None):return _verified(root,cancelled=cancelled)[0]


def _native_context(r):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=['DECODER_SUPPLIES_EXTERNAL','CONTROLLER_BIT_ENABLE_UNROUTED','BODY_RF_UNQUALIFIED'],
        scope=SCOPE,source_occurrences=r['source_occurrences'],expected_device_count=70,route_control=r['control'])


def prepare_native(root,*,profile,destination,cancelled=None):
    r,ctx=_verified(root,outputs=[destination],cancelled=cancelled)
    return _prepare_native(root,r,ctx,profile,destination)


def _prepare_native(root,r,ctx,profile,destination):
    if not same(profile,ctx.profile):raise ValueError('Exact parent profile required')
    request=extraction_request.prepare('parent.gds','intended-parent.cir',input_root=root,top_cell=parent.DECODER_TOP,profile=profile,
        destination=destination,source_binding=r['source_binding'],geometry_artifact_id=r['artifact_id'],component_id='ch_00',
        required_families=inputs.FAMILIES,context=_native_context(r))
    prepared=extraction_backend.prepare(request,destination,profile=profile);ctx.check();return prepared


def _native_destinations(rows,destinations,*,new):
    if not isinstance(destinations,dict) or set(destinations)!=set(NAMES):raise ValueError('Five exact named native destinations required')
    all_paths=[Path(row['source']) for row in rows];result={}
    for name in NAMES:
        path=metal._output_path(destinations[name]) if new else metal._Inputs.plain(destinations[name])
        if any(path==p or path.is_relative_to(p) or p.is_relative_to(path) for p in all_paths):raise ValueError('Disjoint source/native case namespaces required')
        if new and path.exists():raise FileExistsError('Native case already exists')
        all_paths.append(path);result[name]=path
    return result


def prepare_cases(source,*,native,readback,selected_rule_result,cases,native_destinations,profile,cancelled=None):
    """One fresh admission, five current independently reopened source/native plans."""
    rows=_rows(cases,new=True);jobs=_native_destinations(rows,native_destinations,new=True)
    outputs=[r['source'] for r in rows]+list(jobs.values())
    ctx=_Context(source,native,readback,selected_rule_result,outputs=outputs,cancelled=cancelled)
    if not same(profile,ctx.profile):raise ValueError('Exact current parent profile required')
    geometry=_geometry(ctx);proposal=plan(geometry[3],geometry[2],ctx.original['native_regions'],rule=geometry[4],bounds=geometry[5],cancelled=cancelled)
    owned=metal._Inputs();done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    for row in rows:
        ctx.check();owned.current();out=Path(row['source'])
        r=_write(ctx,out,row['artifact_id'],row['control'],geometry,proposal);owned.tree(out)
        if r['status']=='blocked':
            ctx.check();owned.current();return [dict(row,status='blocked',native_prepared=False)]
        _verify_case(out,ctx,geometry,proposal);owned.current()
        prepared=_prepare_native(out,r,ctx,profile,jobs[row['name']]);owned.native(jobs[row['name']])
        frozen=owned.read(jobs[row['name']]/'extraction-plan.yaml')
        if not same(prepared,frozen) or not same(frozen['profile'],ctx.profile):raise ValueError('Newly prepared native profile/plan changed')
        metal._request_identity(frozen['request'],seen)
        owned.current();ctx.check();done.append(dict(row,native=str(jobs[row['name']]),request_id=prepared['request']['request_id'],status='prepared_not_dispatched'))
    owned.current();ctx.check();return done


def assess(record,original,saved,regions,*,unavailable=()):
    """Exact70 graph and all source finite support except two declared unions."""
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    from .extraction_regions import _polygon_region
    proposal=record['plan'];index,_=_control(record['control'])
    if (record.get('schema')!=SCHEMA or record.get('version')!=VERSION or record.get('status')!='generated_unqualified'
        or record['ports']!=parent.DECODER_PORTS or saved['dbu_um']!=.001 or original['saved_inventory']['dbu_um']!=.001
        or any(not same(record.get(k),v) for k,v in _claims().items())
        or not same(record['installed'],installed(proposal,record['control']))):raise ValueError('Exact current70 route/control contract required')
    if not {r['native_layer_symbol'] for r in original['native_regions']}<=CONDUCTIVE_SYMBOLS:raise ValueError('Unknown source conductor observation')
    if not {r['native_layer_symbol'] for r in regions}<=CONDUCTIVE_SYMBOLS|{'via1_drw'}:raise ValueError('Unknown current conductor/cut observation')
    conductors=[r for r in regions if r['native_layer_symbol'] in CONDUCTIVE_SYMBOLS]
    nets=[[e[k]['native_net_id'] for k in ('source','target')] for e in proposal['endpoints']]
    if len(nets)!=2 or len({n for row in nets for n in row})!=4:raise ValueError('Four distinct recorded endpoint nets required')
    body={t['net_id'] for d in original['saved_inventory']['devices'] for t in d['terminals'] if t['role'] in ('B','rhigh_sub')}
    if body&{n for row in nets for n in row}:raise ValueError('Body native net cannot become a signal endpoint')
    mapping=parent._map_conductors(original['native_regions'],conductors,source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
    allowed=[set(pair) for i,pair in enumerate(nets) if i!=index];diagnostics=[];accepted=[]
    for issue in mapping['diagnostics']:
        if issue['code']=='ORIGINAL_OCCURRENCE_CONDUCTOR_NETS_MERGED' and set(issue['source_nets']) in allowed:accepted.append(deepcopy(issue))
        else:diagnostics.append(deepcopy(issue))
    try:
        primitives=parent._primitive_correspondence({'source':dict(devices=original['saved_inventory']['devices'],net_map=mapping['net_map'])},saved,expected_count=70)
        diagnostics+=deepcopy(primitives['diagnostics'])+metal._body_partition(primitives,mapping['net_map'])
    except (ValueError,KeyError,TypeError) as error:
        primitives=dict(groups=[],diagnostics=[dict(code='PRIMITIVE_OR_BODY_CORRESPONDENCE_INVALID',detail=str(error))])
        diagnostics+=deepcopy(primitives['diagnostics'])
    if len(saved['devices'])!=70 or len(original['saved_inventory']['devices'])!=70:diagnostics.append(dict(code='EXACT70_POPULATION_REQUIRED'))
    if unavailable:diagnostics.append(dict(code='NATIVE_CONDUCTOR_QUERY_UNAVAILABLE'))
    relations=[];supports=[]
    for i,pair in enumerate(nets):
        current=[mapping['net_map'].get(n) for n in pair];wanted='DISTINCT_SAVED_NATIVE_NETS' if i==index else 'SAME_SAVED_NATIVE_NET'
        relation=parent._relation(*current)
        if relation!=wanted:diagnostics.append(dict(code='SIGNAL_RELATION_FAILED',key=KEYS[i],expected=wanted,observed=relation))
        relations.append(dict(key=KEYS[i],source_nets=pair,current_nets=current,expected=wanted,observed=relation))
    symbols={proposal['rules']['lower']['masks']['metal1_drw']:'metal1_con',proposal['rules']['upper']['source_masks']['metal2_drw']:'metal2_con'}
    for shape in record['installed']:
        if shape['layer_id'] not in symbols:continue
        q=metal.access.full_polygon_support(metal._poly(shape,.001),regions,symbol=symbols[shape['layer_id']]);supports.append(dict(id=shape['id'],support=q))
        i=0 if shape['id'].startswith(('decoder_0_','decoder_signal_0_')) else 1
        target={n for n in relations[i]['current_nets'] if n is not None}
        if q['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(q['net_ids'])!=1 or q['net_ids'][0] not in target:
            diagnostics.append(dict(code='NEW_CONDUCTOR_FINITE_SUPPORT_FAILED',id=shape['id']))
    # Separate finite metal/cut graph: even identical native net names cannot
    # satisfy a missing cut, partial face, wrong hole or disconnected wire.
    hard_shapes=[]
    for row in conductors:
        if row['native_layer_symbol'] not in symbols.values():continue
        lid=next(k for k,v in symbols.items() if v==row['native_layer_symbol'])
        for poly in row['polygons']:
            hard_shapes.append(metal._shape('native_'+str(len(hard_shapes)),lid,_polygon_region([poly]),.001))
    actual_cuts=[];cut_support=[]
    omitted_index,omitted_kind=_control(record['control'])
    for i,landing in enumerate(proposal['landings']):
        cut=metal._plain(f'decoder_{i}_via1',proposal['rules']['lower']['masks']['via1_drw'],landing['proposal']['via1'])
        q=metal.access.full_polygon_support(metal._poly(cut,.001),regions,symbol='via1_drw')
        omitted=i==omitted_index and omitted_kind=='via1'
        cut_support.append(dict(id=cut['id'],omitted=omitted,support=q))
        if omitted:
            face=metal._region(cut,.001)
            if any(not (face&_polygon_region(row['polygons'])).is_empty() for row in regions if row['native_layer_symbol']=='via1_drw'):
                diagnostics.append(dict(code='OMITTED_VIA_STILL_OBSERVED',id=cut['id']))
        elif q['status']=='FULL_POLYGON_SINGLE_NATIVE_NET' and len(q['net_ids'])==1 and q['net_ids'][0] in relations[i]['current_nets']:
            actual_cuts.append(cut)
        else:diagnostics.append(dict(code='COMPLETE_SAVED_VIA_FACE_UNAVAILABLE',id=cut['id']))
    try:
        hard=_hard_groups(proposal['endpoints'],hard_shapes,actual_cuts,proposal['rules'])
        if hard!=expected_groups(record['control']):diagnostics.append(dict(code='FINITE_CUT_AND_METAL_PARTITION_FAILED'))
    except ValueError as error:hard=[];diagnostics.append(dict(code='FINITE_CUT_FACE_UNAVAILABLE',detail=str(error)))
    return dict(schema='metahz.rfic-private-decoder-driver-assessment/1',version=VERSION,control=record['control'],device_count=len(saved['devices']),
        original_conductor_support=mapping,accepted_declared_unions=accepted,primitive_correspondence=primitives,
        signal_relations=relations,new_conductor_support=supports,new_cut_support=cut_support,finite_hard_partition=hard,expected_hard_partition=expected_groups(record['control']),
        expected_topology_observed=not diagnostics,diagnostics=diagnostics,scope=SCOPE,**_claims())


def inspect_native(job_dir,source_root,*,cancelled=None):
    source=metal._Inputs.plain(source_root);job=metal._Inputs.plain(job_dir)
    record,ctx=_verified(source,cancelled=cancelled);ctx.inputs.native(job);ctx.check()
    return _inspect_native(job,source,record,ctx)


def _inspect_native(job,source,record,ctx):
    import pya
    from . import control_decoder_rails_native as rails,control_decoder_signals_native as reader
    from . import extraction_reconciliation,channel_observations as queries
    from .phase_control_stem import CONDUCTIVE_SYMBOLS
    from metaclaw_core.rfdesign import extraction_evidence
    request=parent._yaml(job/'request.yaml');extraction_request.validate_staged(request,job)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='ch_00'
        or not same(request['source_binding'],record['source_binding']) or request['source_revision_id']!=record['source_binding']['design_revision_id']
        or request['top_cell']!=parent.DECODER_TOP or request['dbu_um']!=.001 or request['required_families']!=inputs.FAMILIES
        or not same(request['context'],_native_context(record))
        or metal._Inputs.plain(request['inputs']['layout']['source_path'])!=source/'parent.gds'
        or metal._Inputs.plain(request['inputs']['intended']['source_path'])!=source/'intended-parent.cir'):
        raise ValueError('Exact route source/native/control binding required')
    plan=parent._yaml(job/'extraction-plan.yaml');receipt=parent._yaml(job/'execution.yaml')
    if not same(plan['request'],request) or not same(plan['profile'],ctx.profile) or metal._Inputs.plain(plan['job_dir'])!=job or receipt.get('command')!=plan['command']:
        raise ValueError('Exact stopped native source/profile/command required')
    rails._receipt(receipt,request);extraction_backend.collect(plan,exit_code=0)
    result=parent._yaml(job/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=job);reader._recognition_result(result)
    profile=extraction_reconciliation._admitted_profile(job,request)
    if not same(profile,ctx.profile):raise ValueError('Actual complete source profile changed')
    raw=json.loads(database._bounded(job/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text())
    if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat parent route extraction required')
    bindings=database.source_layer_bindings(request,raw);db=pya.LayoutToNetlist();db.read_l2n(str(database._bounded(job/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(db,database_id=request['attempt_id']+'.saved_readback',top_cell=parent.DECODER_TOP,dbu_um=.001,
        source_bindings=bindings,rule_locators=database.connection_rule_locators(job/'native/deck'),families=profile['families'])
    symbols={r['native_layer_symbol'] for r in ctx.original['native_regions']}|{'metal1_con','metal2_con','via1_drw'}
    if not symbols<=CONDUCTIVE_SYMBOLS|{'via1_drw'}:raise ValueError('Unknown baseline conductor layer')
    regions,unavailable=queries._regions(db,saved,bindings,symbols)
    assessment=assess(record,ctx.original,saved,regions,unavailable=unavailable)
    report=dict(schema='metahz.rfic-private-decoder-driver-observation/1',request_binding={k:request[k] for k in database.IDENTITY},
        source_root=str(source),source_database=str(job/'native/result.l2n'),saved_inventory=saved,native_regions=regions,
        assessment=assessment,unavailable_queries=unavailable,raw_saved_replay=database.compare(raw,saved),
        raw_diagnostics=deepcopy(raw.get('diagnostics',[])),normalized_diagnostics=deepcopy(result['diagnostics']),scope=SCOPE,**_claims())
    extraction_request.validate_staged(request,job);ctx.check();return report


def inspect_cases(cases,*,native_destinations,destination,selected_rule_result,cancelled=None):
    """Reopen every actual case under one private lifetime witness, no dispatch."""
    rows=_rows(cases,new=False);jobs=_native_destinations(rows,native_destinations,new=False)
    out=metal._output_path(destination)
    if out.exists():raise FileExistsError('Immutable independent route readback')
    first=parent._yaml(Path(rows[0]['source'])/'decoder-routes.yaml')
    ctx=_Context(first['source_root'],first['source_native'],first['source_readback'],first['source_rules'],outputs=[out],cancelled=cancelled)
    owned=metal._Inputs()
    for row in rows:owned.tree(row['source']);owned.native(jobs[row['name']])
    owned.rules(selected_rule_result);metal._safe_outputs(owned,[out]);ctx.check();owned.current()
    geometry=_geometry(ctx);proposal=plan(geometry[3],geometry[2],ctx.original['native_regions'],rule=geometry[4],bounds=geometry[5],cancelled=cancelled)
    out.mkdir(parents=True,exist_ok=False);done=[];seen={k:set() for k in ('request_id','attempt_id','nonce')}
    for row in rows:
        ctx.check();owned.current();source=Path(row['source']);record=_verify_case(source,ctx,geometry,proposal)
        if record['artifact_id']!=row['artifact_id'] or record['control']!=row['control']:raise ValueError('Exact independent source case identity required')
        report=_inspect_native(jobs[row['name']],source,record,ctx);metal._request_identity(report['request_binding'],seen)
        summary=deepcopy(report['assessment'])
        if row['control'] is None:
            summary['selected_process_result']=parent._collect_rule_result(selected_rule_result,source_layout=source/'parent.gds',top_cell=record['top_cell'],
                source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='ch_00'))
        ctx.check();owned.current()
        (out/(row['name']+'-native-observation.json')).write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        yaml_io.write_yaml(out/(row['name']+'-summary.yaml'),summary,max_bytes=parent.parent.LIMIT)
        done.append(dict(name=row['name'],request_binding=report['request_binding'],assessment=summary))
        if summary['expected_topology_observed'] is not True:raise ValueError('Independent signal/control assertion failed; readback retained')
    ctx.check();owned.current();result=dict(version=VERSION,cases=done,scope=SCOPE,**_claims())
    yaml_io.write_yaml(out/'summary.yaml',result,max_bytes=parent.parent.LIMIT);ctx.check();owned.current();return result
