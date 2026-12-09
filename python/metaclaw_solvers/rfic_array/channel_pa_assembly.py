"""Private current70 + RF_IN eleven-device source assembly.

This is a source compiler for the existing channel, not a canonical-loader
alias. It preserves both original circuits and all GDS shapes/holes/text.
The explicit v3 -> v2 bridge never transfers native qualification. New81
native preparation/readback is deliberately unavailable until its exact
combined primitive/body oracle has been implemented and tested.
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import channel_layout as exact
from . import channel_pa_source as pa_source
from . import phase_driver_parent as parent
from . import extraction_profile, process_repair, phase_rf_output
from . import amplifier_output_assembly as metal
from . import driver_output_access as access

SCHEMA='metahz.rfic-private-phase-driver-decoder-pa-source/1'
VERSION='current70-rfin11-exact-source-20261005-v1'
CURRENT_VERSION='current70-stage1-c13-11-exact-source-20261006-v2'
FILE='channel-pa-source.yaml'
GDS='channel-pa-source.gds'
TOP='METACLAW_PRIVATE_CH00_81'
CELL='phase_to_pa_access'
CASES=('positive','missing_via3')
CHAIN=(('Via3','Metal3','Metal4'),('Via4','Metal4','Metal5'),('TopVia1','Metal5','TopMetal1'))
METALS=('Metal3','Metal4','Metal5','TopMetal1')
PA_FAMILIES=('cap_cmim','rhigh','npn13G2','inductor')
LIMIT=64*1024**2


def _claims():
    return dict(physical_qualified=False,rf_qualified=False,parent_adopted=False,
        full_lvs=False,body_access_qualified=False,body_domain_qualified=False,
        external_source_connected=False,external_supply_connected=False,
        external_return_connected=False,is_wave_port=False,reference_terminal_id=None,
        extracted_impedance=None,native_connectivity_verified=False,
        native_adapter_status='unimplemented_combined81_primitive_body_and_route_oracle')


def _profile_bridge(current,previous,retained_parent):
    """Exact additive family ancestry, after both live profiles were validated."""
    ids=[profile.get('profile_id') for profile in (current,previous)]
    if any(type(value) is not str or not value.strip() for value in ids) or ids[0]==ids[1]:
        raise ValueError('Distinct nonempty original parent and PA profile identities required')
    if (current.get('family_semantics_policy')!=extraction_profile.CONTROL_FAMILY_POLICY
        or previous.get('family_semantics_policy')!=extraction_profile.INDUCTOR_FAMILY_POLICY
        or not same(previous,retained_parent)
        or not same(current.get('family_semantics_parent'),dict(profile_id=previous['profile_id'],
            policy=extraction_profile.INDUCTOR_FAMILY_POLICY,record='parent-profile.yaml',native_qualification_inherited=False))):
        raise ValueError('Exact captured v3 to original PA v2 ancestry required')
    for key in ('source_root','executable','expected_engine_version','executable_observation','entry','files',
                'strict_options','schema','layer_declaration_policy','layer_declarations','mode_policy'):
        if key not in current or key not in previous or not same(current[key],previous[key]):
            raise ValueError('Parent/PA source profile differs beyond additive family policy: '+key)
    for profile,policy in ((current,extraction_profile.CONTROL_FAMILY_POLICY),(previous,extraction_profile.INDUCTOR_FAMILY_POLICY)):
        if not same(profile['families'],extraction_profile.families_for_policy(policy)):
            raise ValueError('Exact reviewed family policy required')
    for family in PA_FAMILIES:
        if not same(current['families'][family],previous['families'][family]):
            raise ValueError('PA family roles/units/authority changed: '+family)
    return dict(parent_profile_id=current['profile_id'],pa_profile_id=previous['profile_id'],
        relation='exact_retained_additive_v3_child_of_original_v2',
        native_qualification_inherited=False,new_native_profile_id=current['profile_id'])


def _layout(payload,top_name,dbu):
    import pya
    if type(payload) is not bytes or not payload or len(payload)>LIMIT:raise ValueError('Bounded captured GDS bytes required')
    result=pya.Layout();result.read_bytes(payload);top=result.cell(top_name)
    if result.dbu!=dbu or top is None:raise ValueError('Exact captured GDS top/grid required')
    if len(list(result.top_cells()))!=1 or result.top_cell().name!=top_name:raise ValueError('One complete source top required')
    return result,top


def _union(masks):
    import pya
    result=pya.Region()
    for region in masks.values():result.insert(region)
    result.merge();result.flatten();return result


def _reservation(project):
    """Use the retained project's actual canonical footprint, not an old PA."""
    rfdesign.validate_project(project);physical=rfdesign.generate_physical(project)
    rows=[r for r in physical['shapes'] if r['kind']=='device_placeholder_footprint' and r['component_id']=='pa_ch_00']
    if len(rows)!=1:raise ValueError('One actual canonical PA reservation required')
    b=rows[0]['bbox_m'];box=[exact._units(b[i]*1e6,.001) for i in (0,1,3,4)]
    die=[exact._units(v*1e6,.001) for v in physical['derived']['die_outline_m']]
    if len(die)!=4 or not box[0]<box[2] or not box[1]<box[3]:raise ValueError('Finite canonical die/PA bounds required')
    return box,die


def _placement(pa_masks,parent_masks,reservation,die):
    """One exact translation of the retained local300x150 reservation frame."""
    import pya
    shift=reservation[:2];transform=pya.Trans(*shift);all_pa=_union(pa_masks)
    if all_pa.is_empty():raise ValueError('Complete nonempty PA masks required')
    placed=all_pa.transformed(transform)
    if not (placed-pya.Region(pya.Box(*reservation))).is_empty():raise ValueError('PRIVATE_PA_EXCEEDS_CANONICAL_RESERVATION')
    if not (placed-pya.Region(pya.Box(*die))).is_empty():raise ValueError('PRIVATE_PA_OUTSIDE_DIE')
    if not (placed&_union(parent_masks)).is_empty():raise ValueError('PRIVATE_PA_OVERLAPS_EXISTING_PARENT_MASKS')
    return shift


def _copy_sources(parent_bytes,parent_top,pa_bytes,pa_top,shift):
    """All hierarchy, integer vertices, polygon holes and electrical text."""
    import pya
    old,ot=_layout(parent_bytes,parent_top,.001);pa,pt=_layout(pa_bytes,pa_top,.005)
    conversion=exact.regrid_layout_exact(pa,.001)
    kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(TOP);masks={};labels=Counter();occurrences=[]
    for cid,source,source_top,move in (('phase_driver_decoder',old,ot,[0,0]),('private_pa',pa,pt,shift)):
        original=source_top.name;local=exact._observed(source,source_top,pya.Trans());inventory=[]
        for i,cell in enumerate(source.each_cell()):
            before=cell.name;cell.name=f'{cid[:8]}_s{i:05d}';inventory.append(dict(source_cell=before,parent_cell=cell.name))
        child=kl.create_cell(cid);child.copy_tree(source_top);top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(*move)))
        exact._equal(exact._observed(kl,child,pya.Trans()),local)
        observed=exact._observed(source,source_top,pya.Trans(*move))
        for layer,r in observed[0].items():masks.setdefault(layer,pya.Region()).insert(r)
        labels.update(observed[1]);occurrences.append(dict(component_id=cid,source_top_cell=original,
            translation_dbu=list(move),translation_um=[v*.001 for v in move],rotation_deg=0,mirror=False,scale=1,
            hierarchy=inventory,dbu_conversion=conversion if cid=='private_pa' else None))
    for r in masks.values():r.merge();r.flatten()
    exact._equal(exact._observed(kl,top,pya.Trans()),(masks,labels))
    return kl,top,(masks,labels),occurrences


def _rows(masks):
    """One identity per exact merged source island, with holes retained."""
    result=[]
    for key,region in sorted(masks.items()):
        for i,poly in enumerate(region.merged().each()):
            row=metal.base._polygons(type(region)(poly),.001)
            if len(row)!=1:raise ValueError('One finite polygon per source island required')
            result.append(dict(id=f'source.{key[0]}.{key[1]}.{i}',layer_id=f'gds:{key[0]}:{key[1]}',**row[0]))
    return result


def _face_region(face):
    return metal.base._region(dict(outer_um=face['outer_um'],holes_um=face.get('holes_um',[])),.001).merged()


def _island(shapes,face,mask):
    wanted=_face_region(face);found=[]
    for shape in shapes:
        if shape['layer_id']==mask and (wanted-metal.base._region(shape,.001)).is_empty():found.append(shape)
    if wanted.is_empty() or len(found)!=1:raise ValueError('Whole finite interface must lie in one exact source metal island')
    return found[0]


def _full_native_face(face,regions,symbol,*,shift=(0,0)):
    from .physical_rf_access import full_polygon_support
    poly=metal.base._polygons(_face_region(face),.001)
    if len(poly)!=1:raise ValueError('One finite endpoint polygon required')
    value=dict(outer_dbu=[[exact._units(v,.001)-shift[i] for i,v in enumerate(p)] for p in poly[0]['outer_um']],
        holes_dbu=[[[exact._units(v,.001)-shift[i] for i,v in enumerate(p)] for p in hole] for hole in poly[0]['holes_um']])
    support=full_polygon_support(value,regions,symbol=symbol)
    if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:
        raise ValueError('Complete independently observed endpoint support required')
    return support


def _wire(start,end,shapes,*,metal_name,allowed,rule,bounds):
    """Existing compressed Manhattan search on the actual5nm drawing lattice."""
    import pya
    dbu=.001;lim=rule['metals'][metal_name];mask=rule['masks'][metal_name]
    owned=metal._union([s for s in shapes if s['id'] in allowed and s['layer_id']==mask],dbu)
    cuts={rule['masks'][v] for v in rule['vias']}|{rule['masks'][k] for k in ('Cont','Vmim','TopVia2')}
    foreign=pya.Region()
    for s in shapes:
        r=metal.base._region(s,dbu)
        if s['layer_id'] in (mask,rule['masks'][metal_name+'_filler']) and s['id'] not in allowed:
            foreign+=r.sized(math.ceil(lim['spacing']/dbu-1e-8))
        elif s['layer_id'] in cuts and s['id'] not in allowed and not (r-owned).is_empty():foreign+=r.sized(1)
    width=2*math.ceil(lim['width']/(2*rule['grid_um'])-1e-8)*rule['grid_um']
    path=process_repair.plan_metal2_path(start,end,forbidden=foreign.merged(),bounds=bounds,
        width_um=width,dbu=dbu,grid_um=rule['grid_um'])
    if path['status']!='proposed':return None,dict(code='NO_SOURCE_GRID_'+metal_name+'_ROUTE',path=path)
    wire=pya.Region();half=exact._units(width/2,dbu)
    for a,b in zip(path['centerline_um'],path['centerline_um'][1:]):
        x,y=[exact._units(v,dbu) for v in a];u,v=[exact._units(v,dbu) for v in b]
        wire.insert(pya.Box(min(x,u)-half,min(y,v)-half,max(x,u)+half,max(y,v)+half))
    whole=(wire+owned).merged()
    if (whole.count()!=1 or not (wire&foreign).is_empty()
        or not whole.width_check(exact._units(lim['width'],dbu)).is_empty()
        or not whole.notch_check(exact._units(lim['notch'],dbu)).is_empty()
        or (lim['area'] and wire.area()*dbu**2+1e-12<lim['area'])):
        return None,dict(code='FULL_'+metal_name+'_CONTACT_WIDTH_NOTCH_OR_AREA')
    return wire,dict(path=path,width_um=width)


def _centers(face,width,grid):
    """Candidate alignment is discovery; the exact full square grants access."""
    import pya
    region=_face_region(face);half=math.ceil(width/(2*grid)-1e-8)*exact._units(grid,.001)
    step=exact._units(grid,.001);box=region.bbox();raw=[box.center()]+list(next(region.each()).each_point_hull())
    found=set()
    for point in raw:
        for x in ((point.x//step)*step,-((-point.x)//step)*step):
            for y in ((point.y//step)*step,-((-point.y)//step)*step):
                if (pya.Region(pya.Box(x-half,y-half,x+half,y+half))-region).is_empty():found.add((x,y))
    return sorted(found)


def plan_route(masks,phase_faces,pa_face,*,rule,bounds,case='positive',cancelled=None):
    """Fixed positive geometry; negative removes its one Via3 only."""
    import pya
    if case not in CASES or rule['grid_um']!=.005:raise ValueError('Exact case and source process grid required')
    shapes=_rows(masks);target=_island(shapes,pa_face,rule['masks']['TopMetal1'])
    result=dict(status='blocked',case=case,new_polygons=[],rejected_candidates=[],
        phase_faces=deepcopy(phase_faces),pa_face=deepcopy(pa_face),
        search='finite source-face and four exterior stack sites; no completeness claim',**_claims())
    target_centers=_centers(pa_face,rule['metals']['TopMetal1']['width'],rule['grid_um'])
    if not target_centers:result['rejected_candidates'].append(dict(code='NO_FULL_WIDTH_RF_IN_FACE'));return result
    # Compose exactly the existing reviewed external stack, then retain only
    # M3->M4->M5->TM1. No M1/M2/IND/CAP recognition geometry is introduced.
    probe=metal.stack_proposal([0.,0.],rule,.001)
    wanted=(*METALS,*(v for v,_,_ in CHAIN))
    h=max(probe[k].bbox().right for k in wanted)
    margin=h+math.ceil(max(rule['metals'][k]['spacing'] for k in METALS)/.001)
    step=exact._units(rule['grid_um'],.001);margin=-((-margin)//step)*step
    box=_face_region(pa_face).bbox()
    left=((box.left-margin)//step)*step;right=-((-(box.right+margin))//step)*step
    bottom=((box.bottom-margin)//step)*step;top=-((-(box.top+margin))//step)*step
    for face in phase_faces:
        source=_island(shapes,face,rule['masks']['Metal3'])
        starts=_centers(face,rule['metals']['Metal3']['width'],rule['grid_um'])
        for tx,ty in target_centers[:4]:
            for x,y in ((left,ty),(right,ty),(tx,bottom),(tx,top)):
                if cancelled is not None and cancelled():raise InterruptedError('Private parent route cancelled')
                center=[x*.001,y*.001];regions={k:v for k,v in metal.stack_proposal(center,rule,.001).items() if k in wanted}
                errors=_screen_stack(regions,shapes,rule,bounds)
                if errors:result['rejected_candidates'].append(dict(center_um=center,codes=errors));continue
                generated=[]
                for name,r in regions.items():generated+=metal._shape('phase_to_pa.stack.'+name,rule['masks'][name],r,.001)
                allowed={r['id'] for r in generated};both=shapes+generated
                tm1,upper=_wire(center,[tx*.001,ty*.001],both,metal_name='TopMetal1',allowed=allowed|{target['id']},rule=rule,bounds=bounds)
                if tm1 is None:result['rejected_candidates'].append(dict(center_um=center,codes=[upper]));continue
                for sx,sy in starts[:4]:
                    lower,detail=_wire([sx*.001,sy*.001],center,both,metal_name='Metal3',allowed=allowed|{source['id']},rule=rule,bounds=bounds)
                    if lower is None:result['rejected_candidates'].append(dict(center_um=center,codes=[detail]));continue
                    full=generated+metal._shape('phase_to_pa.wire.Metal3',rule['masks']['Metal3'],lower,.001)+metal._shape('phase_to_pa.wire.TopMetal1',rule['masks']['TopMetal1'],tm1,.001)
                    cut=[r for r in full if r['id'].startswith('phase_to_pa.stack.Via3.')]
                    if len(cut)!=1:raise ValueError('Exactly one independent Via3 cut required')
                    result.update(status='screened_private_phase_to_pa_source',new_polygons=full if case=='positive' else [r for r in full if r not in cut],
                        positive_polygons=deepcopy(full),omitted_polygon=None if case=='positive' else deepcopy(cut[0]),
                        stack_center_um=center,phase_access=detail,pa_access=upper,
                        expected_new_edge=dict(phase_interface='pc_ch_00.RF_OUT',pa_interface=pa_source.access.LANDING),
                        source_assertion='conservative_external_mask_screens_only; new81 saved connectivity unexecuted')
                    return result
    return result


def _screen_stack(regions,shapes,rule,bounds):
    import pya
    errors=[];limit=pya.Region(pya.Box(*[exact._units(v,.001) for v in bounds]))
    for name,r in regions.items():
        if not (r-limit).is_empty():errors.append('STACK_OUTSIDE_CHANNEL_CORRIDOR:'+name)
        for poly in r.each():
            if any(v%5 for p in poly.each_point_hull() for v in (p.x,p.y)):errors.append('STACK_OFF_PROCESS_GRID:'+name)
    for via,lower,upper in CHAIN:
        for side,name in (('lower',lower),('upper',upper)):
            if not (regions[via].sized(math.ceil(rule['vias'][via][side+'_enclosure']/.001-1e-8))-regions[name]).is_empty():errors.append('VIA_ENCLOSURE:'+via+':'+side)
    cuts={rule['masks'][v] for v in rule['vias']}|{rule['masks'][k] for k in ('Cont','Vmim','TopVia2')}
    for name in METALS:
        r=regions[name];lim=rule['metals'][name]
        if (not r.width_check(exact._units(lim['width'],.001)).is_empty()
            or not r.notch_check(exact._units(lim['notch'],.001)).is_empty()
            or lim['area'] and r.area()*1e-6+1e-12<lim['area']):errors.append('STACK_METAL_RULE:'+name)
        for shape in shapes:
            old=metal.base._region(shape,.001);mask=shape['layer_id']
            if mask in (rule['masks'][name],rule['masks'][name+'_filler']) and not (r.sized(math.ceil(lim['spacing']/.001-1e-8))&old).is_empty():errors.append('STACK_FOREIGN_METAL:'+shape['id'])
            if mask in cuts and not (r&old).is_empty():errors.append('STACK_FOREIGN_CUT:'+shape['id'])
    for via,_,_ in CHAIN:
        for s in shapes:
            if s['layer_id']==rule['masks'][via] and not (regions[via].sized(math.ceil(rule['vias'][via]['spacing']/.001-1e-8))&metal.base._region(s,.001)).is_empty():errors.append('STACK_CUT_SPACING:'+s['id'])
    return errors


def _translated(face,shift):
    value=deepcopy(face)
    for name in ('outer_um','polygon_um'):
        if name in value:value[name]=[[round(v+shift[i]*.001,12) for i,v in enumerate(p)] for p in value[name]]
    if 'holes_um' in value:value['holes_um']=[[[round(v+shift[i]*.001,12) for i,v in enumerate(p)] for p in h] for h in value['holes_um']]
    if value.get('anchor_um') is not None:value['anchor_um']=[round(v+shift[i]*.001,12) for i,v in enumerate(value['anchor_um'])]
    for name in ('position_m','position_3d_m'):
        if name in value and value[name] is not None:
            for i in (0,1):value[name][i]+=shift[i]*1e-9
    return value


def _circuit(parent_bytes,pa_bytes):
    """Retain both exact source texts, add only the explicit required edge."""
    text=parent_bytes.decode('ascii');pa=pa_bytes.decode('ascii')
    line='.subckt '+parent.DECODER_TOP+' '+' '.join(parent.DECODER_PORTS)
    if text.splitlines().count(line)!=1 or any(s.lstrip().startswith('.') for s in pa.splitlines() if s.strip()):
        raise ValueError('Exact source parent interface and flat retained PA fixture required')
    pa_ports=['RF_IN','RF_OUT','S1_VCC','S2_VCC','S1_VBIAS','S2_VBIAS','S1_SUBSTRATE','S2_SUBSTRATE','S1_RETURN','S2_RETURN']
    ports=list(parent.DECODER_PORTS);ports[1]='PHASE_TO_PA';ports+=['PA_RF_OUT',*pa_ports[2:]]
    new=('\n* Private source intent only; original fixture0 and all unresolved support leaves retained.\n'
         '.subckt PRIVATE_PA11 '+' '.join(pa_ports)+'\n').encode()+pa_bytes+b'\n.ends PRIVATE_PA11\n'
    new+=('.subckt '+TOP+' '+' '.join(ports)+'\n'
          'XPHASE_DRIVER '+' '.join(ports[:14])+' '+parent.DECODER_TOP+'\n'
          'XPRIVATE_PA PHASE_TO_PA PA_RF_OUT '+' '.join(pa_ports[2:])+' PRIVATE_PA11\n'
          '.ends '+TOP+'\n').encode('ascii')
    return parent_bytes+new


def _reserved_pa(owner):
    """Only case records held by this exact reviewed live owner chain."""
    result=set();seen=set()
    for _ in range(8):
        if id(owner) in seen:raise ValueError('Cyclic private source owner')
        seen.add(id(owner))
        if hasattr(owner,'_admitted'):
            admitted=owner._admitted
            result|=pa_source.first._reserved_artifacts(*admitted[:3],admitted[4],owner._readback_root,admitted[3])
            return result
        if not hasattr(owner,'_cases') or not hasattr(owner,'_owner'):raise ValueError('Exact current PA owner ancestry required')
        result.update(r['artifact_id'] for r in owner._cases)
        owner=owner._owner
    raise ValueError('Current PA owner depth exceeds reviewed chain')


def _publication_members(inputs,root,screened):
    """Closed flat source artifact, including names the witness normally ignores."""
    root=inputs.plain(root)
    names={'original-parent.cir','original-pa.sp','intended-parent.cir','project.json',FILE}
    if screened:names.add(GDS)
    expected={(name,str(root/name),'file') for name in names}
    if root not in inputs.trees or set(inputs.trees[root])!=expected:
        raise ValueError('Exact captured private81 output member set required')
    actual=set()
    for member in root.iterdir():
        if len(actual)>=len(names):raise ValueError('Extra private81 output member')
        path=inputs.plain(member)
        if not path.is_file():raise ValueError('Only flat private81 output files allowed')
        actual.add(path.name)
    if actual!=names:raise ValueError('Exact live private81 output member set required')


def _current_pa_queries(record,report):
    """Exact admitted447 full route queries and their independently saved nets."""
    feedback=pa_source.feedback
    if (record.get('schema')!=feedback.SCHEMA or record.get('version')!=feedback.VERSION
        or record.get('case')!='positive' or report['request_binding']['geometry_artifact_id']!=record['artifact_id']):
        raise ValueError('Current447 route observation must bind its own source')
    groups=[(record['plan']['native_queries'],report['route_observations'])]
    groups += [(plan['native_queries'],report[name]) for name,plan in feedback._prior_plans(record)]
    groups.append((feedback._retained_route_queries(record),report['retained_route_observations']))
    result=[]
    for queries,observations in groups:
        if not queries or len(queries)!=len(observations):raise ValueError('Complete current and inherited PA route observations required')
        for query,row in zip(queries,observations,strict=True):
            support=row['support']
            if (not same(query,row['query']) or support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
                or len(support['net_ids'])!=1 or type(support['net_ids'][0]) is not str or not support['net_ids'][0]):
                raise ValueError('Exact full source route/saved-net correspondence required')
            result.append(dict(query=deepcopy(query),source_native_net=support['net_ids'][0]))
    return result


class _Operation:
    """Fresh path-created owner; no dictionary or returned token admits input."""
    _version=VERSION
    def __init__(self,stack,*,parent_root,parent_native,parent_readback,parent_rules,pa_root,pa_readback,cancelled=None,pa_lineage='input_access_v1'):
        if type(pa_lineage) is not str or pa_lineage not in ('input_access_v1','stage1_c13_v1'):
            raise ValueError('Explicit supported PA source lineage required')
        self._version=VERSION if pa_lineage=='input_access_v1' else CURRENT_VERSION
        self._closed=False;self._cancelled=cancelled;self._outputs={};self._published={}
        self.root=access._Inputs.plain(parent_root);self.native=access._Inputs.plain(parent_native)
        self.readback=access._Inputs.plain(parent_readback);self.rule=access._Inputs.plain(parent_rules)
        self.record,self.ctx=parent._verify_decoder_parent(self.root,cancelled=cancelled)
        w=self.ctx.inputs;w.native(self.native);w.tree(self.readback);w.rules(self.rule);self.check()
        actual=parent.inspect_decoder_parent(self.native,self.root,cancelled=cancelled)
        if (not same(actual,w.read(self.readback/'native-observation.json'))
            or actual['assessment'].get('expected_unrouted_baseline_observed') is not True
            or type(actual['assessment'].get('device_count')) is not int or actual['assessment']['device_count']!=70
            or actual['assessment'].get('diagnostics')!=[]):raise ValueError('Fresh exact70 saved parent baseline required')
        selected=parent._collect_rule_result(self.rule,source_layout=self.root/'parent.gds',top_cell=parent.DECODER_TOP,
            source_binding=dict(self.record['source_binding'],artifact_id=self.record['artifact_id'],component_id='ch_00'))
        if not same(w.read(self.readback/'summary.yaml'),dict(actual['assessment'],selected_process_result=selected)):
            raise ValueError('Exact70 readback and current selected rules required')
        current=self.ctx.profile;w.profile(current)
        previous=w.read(w.reference(current['profile_root'],'parent-profile.yaml'));w.profile(previous)
        self.bridge=_profile_bridge(current,previous,previous)
        importer=pa_source._input_access_source if pa_lineage=='input_access_v1' else pa_source._input_feedback_source
        self.pa=stack.enter_context(importer(pa_root,pa_readback,
            source_binding=self.record['source_binding'],profile=previous,cancelled=cancelled))
        self.snapshot=self.pa.snapshot();self.parent_report=actual;self.selected=selected
        if access._Inputs.plain(self.snapshot['source']['pdk_source'])!=access._Inputs.plain(self.ctx.pycell):
            raise ValueError('Exact common local PCell/process authority required')
        self._reserved=_reserved_pa(self.pa._owner)|{self.record['artifact_id']}
        self._reserved.update(r['request_binding']['geometry_artifact_id'] for r in (self.ctx.input_report,self.ctx.decoder_report))
        if not same(w.read(self.rule.parent/'process-rule-plan.yaml')['profile'],current):raise ValueError('Exact current70 rule profile required')
        self.check()

    def check(self):
        if self._closed:raise ValueError('Private81 source operation closed')
        try:
            if self._cancelled is not None and self._cancelled():raise InterruptedError('Private81 source operation cancelled')
            if hasattr(self,'ctx'):self.ctx.check()
            if hasattr(self,'pa'):self.pa.check()
            for path,screened in getattr(self,'_published',{}).items():_publication_members(self.ctx.inputs,path,screened)
        except BaseException:self._closed=True;raise

    def _render(self,artifact_id,case):
        import pya
        self.check();identifier(artifact_id,'private81 source artifact')
        if case not in CASES:raise ValueError('Exact source route case required')
        if artifact_id in self._reserved:
            raise ValueError('Fresh compound source identity required')
        w=self.ctx.inputs;project=w.read(self.root/'project.json');reservation,die=_reservation(project)
        pa_record=self.snapshot['source'];matching=self.pa._matching(pa_record)
        if matching['reservation_size_dbu']!=[60000,30000] or [reservation[i+2]-reservation[i] for i in (0,1)]!=[300000,150000]:
            raise ValueError('Exact retained local and canonical300x150 reservation required')
        old,ot=_layout(w.files[self.root/'parent.gds'],parent.DECODER_TOP,.001)
        pa,pt=_layout(self.snapshot['gds_bytes'],pa_record['top_cell'],.005);exact.regrid_layout_exact(pa,.001)
        pm=exact._observed(old,ot,pya.Trans())[0];am=exact._observed(pa,pt,pya.Trans())[0]
        shift=_placement(am,pm,reservation,die)
        kl,top,expected,occurrences=_copy_sources(w.files[self.root/'parent.gds'],parent.DECODER_TOP,
            self.snapshot['gds_bytes'],pa_record['top_cell'],shift)
        ancestor=self.ctx.base.batch.admission[0];phases=[r for r in ancestor['occurrences'] if r['component_id']=='pc_ch_00']
        if len(phases)!=1:raise ValueError('One original phase occurrence required')
        phase_root=w.plain(ancestor['source_phase_root']);candidate=w.read(phase_root/'process-geometry.json')
        entries=[r for r in candidate['components'] if r['component_id']=='pc_ch_00']
        if len(entries)!=1:raise ValueError('Exact original phase candidate required')
        bus=candidate['masters'][entries[0]['master_id']]['manifest'][phase_rf_output.KEY]
        if bus['generator_version']!=phase_rf_output.VERSION or bus['status']!='generated_common_rf_output' or bus['intended_net']!='RF_OUT':
            raise ValueError('Exact actual common RF output bus required')
        offset=[exact._units(v,.001) for v in phases[0]['translation_um']]
        faces=[_translated(r,offset) for r in bus['source_shapes']]
        if len(faces)!=2 or {r['endpoint_terminal_id'] for r in faces}!={'pc_ch_00.'+r for r in phase_rf_output.ROLES}:
            raise ValueError('Both exact original source RF_OUT faces required')
        if any(r['layer_id']!='gds:30:0' for r in faces):raise ValueError('Exact original Metal3 RF_OUT faces required')
        supports=[_full_native_face(r,self.parent_report['native_regions'],'metal3_con') for r in faces]
        if len({r['net_ids'][0] for r in supports})!=1:raise ValueError('Current70 common RF output is not one native net')
        face=_translated(self.snapshot['interfaces']['rf_input_finite_face'],shift)
        if face['id']!=pa_source.access.LANDING or face['layer']!='TopMetal1' or face['gds_layer']!=126 or face['datatype']!=0:
            raise ValueError('Exact independently admitted RF_IN finite face required')
        target=dict(outer_um=face['polygon_um'],holes_um=face.get('holes_um',[]))
        pa_report=self.snapshot['native_readbacks']['positive']['observation']
        pa_support=_full_native_face(target,pa_report['native_contact_regions'],'topmetal1_con',shift=shift)
        # All these authorities were captured by the admitted PA operations.
        # Refuse an absent capture rather than acquiring a new rule baseline.
        tech=Path(pa_record['pdk_source']).absolute().parent.parent/'tech/drc/rule_decks'
        if tech not in self.pa._owner._witness.trees:raise ValueError('Original complete process-rule capture required')
        self.check();rule=metal.rules(pa_record['pdk_source']);self.check()
        # The corridor is only the retained phase/PA canonical reservations and
        # their intervening rectangle. No outside-die or full-array route.
        origin=phases[0]['translation_um'];local=ancestor['private_placement']['phase_reservation_local_um']
        phase_box=[exact._units(v+origin[i%2],.001) for i,v in enumerate(local)]
        corridor=[min(phase_box[i],reservation[i]) for i in (0,1)]+[max(phase_box[i],reservation[i]) for i in (2,3)]
        if any(corridor[i]<die[i] or corridor[i+2]>die[i+2] for i in (0,1)):raise ValueError('Canonical channel corridor outside die')
        plan=plan_route(expected[0],faces,target,rule=rule,bounds=[v*.001 for v in corridor],case=case,cancelled=self._cancelled)
        if plan['status']=='screened_private_phase_to_pa_source':
            cell=kl.create_cell(CELL)
            for s in plan['new_polygons']:
                _,l,d=s['layer_id'].split(':');region=metal.base._region(s,.001)
                for polygon in region.each():cell.shapes(kl.layer(int(l),int(d))).insert(polygon)
                expected[0].setdefault((int(l),int(d)),pya.Region()).insert(region)
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        original_circuit=w.files[self.root/'intended-parent.cir'];circuit=_circuit(original_circuit,self.snapshot['intended_circuit_bytes'])
        record=dict(schema=SCHEMA,version=self._version,artifact_id=artifact_id,case=case,top_cell=TOP,dbu_um=.001,
            source_binding=deepcopy(self.record['source_binding']),parent_source=str(self.root),parent_native=str(self.native),
            parent_readback=str(self.readback),parent_rules=str(self.rule),pa_source=self.snapshot['source_root'],
            pa_readback=self.snapshot['source_readback_root'],source_profile_bridge=deepcopy(self.bridge),
            original_parent_profile=deepcopy(self.ctx.profile),original_pa_profile=deepcopy(self.snapshot['profile']),
            source_request_bindings=[deepcopy(self.parent_report['request_binding']),deepcopy(pa_report['request_binding'])],
            source_artifacts=[self.record['artifact_id'],pa_record['artifact_id']],expected_device_count=81,
            occurrences=occurrences,canonical_pa_reservation_dbu=reservation,channel_corridor_dbu=corridor,
            source_interfaces=dict(parent_ports=list(parent.DECODER_PORTS),pa=deepcopy(self.snapshot['interfaces']),
                placed_pa_terminals=[_translated(p,shift) for p in self.snapshot['terminals']],
                phase_output_faces=faces,parent_native_support=supports,pa_native_support=pa_support),
            original_pa_unimplemented_fixture_leaves=deepcopy(self.snapshot['unimplemented_fixture_leaves']),
            route=plan,hierarchy_inventory=parent._decoder_hierarchy(kl),
            scope='Private source assembly and one screened intended RF edge only; complete native81 circuit/body/route oracle remains unimplemented',**_claims())
        if self._version==CURRENT_VERSION:
            record['pa_route_queries']=_current_pa_queries(pa_record,pa_report)
        exact._equal(exact._observed(kl,top,pya.Trans()),expected);self.check()
        return kl,record,expected,circuit,original_circuit

    def build(self,destination,*,artifact_id,case='positive'):
        try:
            self.check();out=access._output_path(destination)
            access._safe_outputs(self.ctx.inputs,[out]);metal.base._destination(out,self.pa._owner._witness)
            if out.exists() or any(out==p or out.is_relative_to(p) or p.is_relative_to(out) for p in self._outputs):raise FileExistsError('Fresh disjoint private81 output required')
            if artifact_id in self._outputs.values():raise ValueError('Independent source case identities required')
            kl,record,expected,circuit,parent_circuit=self._render(artifact_id,case);self.check();out.mkdir(parents=True,exist_ok=False)
            self._outputs[out]=artifact_id
            written={'original-parent.cir':parent_circuit,'original-pa.sp':self.snapshot['intended_circuit_bytes'],
                'intended-parent.cir':circuit,'project.json':self.ctx.inputs.files[self.root/'project.json'],
                FILE:yaml_io.dumps(record,max_bytes=LIMIT).encode('utf-8')}
            for name,payload in written.items():
                with (out/name).open('xb') as stream:stream.write(payload)
            if record['route']['status']=='screened_private_phase_to_pa_source':
                kl.write(str(out/GDS))
            # First capture cannot grant publication correctness. Validate the
            # captured payloads against the precomputed source/geometry oracle,
            # then check that these very bytes remain current.
            self.ctx.inputs.tree(out);captured=self.ctx.inputs.files
            screened=record['route']['status']=='screened_private_phase_to_pa_source'
            _publication_members(self.ctx.inputs,out,screened)
            if any(captured[out/name]!=payload for name,payload in written.items()):raise ValueError('Published source/circuit bytes changed')
            if record['route']['status']=='screened_private_phase_to_pa_source':
                reopened,actual_top=_layout(captured[out/GDS],TOP,.001)
                if not same(parent._decoder_hierarchy(reopened),record['hierarchy_inventory']):raise ValueError('Compound source hierarchy changed')
                exact._equal(exact._observed(reopened,actual_top,__import__('pya').Trans()),expected)
            elif (out/GDS).exists():raise ValueError('Blocked route cannot publish accepted GDS')
            self._published[out]=screened;self.check();return deepcopy(record)
        except BaseException:self._closed=True;raise

    def verify(self,root):
        """Reconstruct source/case with this fresh owner; no native verdict."""
        try:
            self.check();root=access._Inputs.plain(root);w=self.ctx.inputs
            if root not in self._outputs:
                access._safe_outputs(w,[root])
                protected=self.pa._owner._witness
                if any(root==p or root.is_relative_to(p) or p.is_relative_to(root) for p in (*protected.files,*protected.trees)):
                    raise ValueError('Combined source cannot replace original PA evidence')
            w.tree(root);retained=w.read(root/FILE)
            if retained.get('schema')!=SCHEMA or retained.get('version')!=self._version:raise ValueError('Exact private81 source version required')
            kl,expected,masks,circuit,parent_circuit=self._render(retained['artifact_id'],retained['case'])
            if not same(retained,expected):raise ValueError('Reconstructed private81 source/case differs')
            screened=expected['route']['status']=='screened_private_phase_to_pa_source'
            _publication_members(w,root,screened)
            payloads={'original-parent.cir':parent_circuit,'original-pa.sp':self.snapshot['intended_circuit_bytes'],
                'intended-parent.cir':circuit,'project.json':w.files[self.root/'project.json']}
            if any(w.files[root/k]!=v for k,v in payloads.items()):raise ValueError('Original or explicit combined circuit/project changed')
            if expected['route']['status']=='screened_private_phase_to_pa_source':
                import pya
                actual,top=_layout(w.files[root/GDS],TOP,.001)
                if not same(parent._decoder_hierarchy(actual),expected['hierarchy_inventory']):raise ValueError('Complete original hierarchy changed')
                exact._equal(exact._observed(actual,top,pya.Trans()),masks)
            elif (root/GDS).exists():raise ValueError('Blocked route cannot publish accepted GDS')
            self._published[root]=screened;self.check();return deepcopy(expected)
        except BaseException:self._closed=True;raise


def pya_layout(path):
    import pya
    layout=pya.Layout();layout.read_bytes(Path(path).read_bytes());return layout


@contextmanager
def _operation(**paths):
    with ExitStack() as stack:
        operation=_Operation(stack,**paths)
        try:yield operation;operation.check()
        finally:operation._closed=True


def build(destination,*,artifact_id,case='positive',**paths):
    """Fresh current parent/PA native admission on every standalone build."""
    with _operation(**paths) as operation:return operation.build(destination,artifact_id=artifact_id,case=case)


def verify(root,**paths):
    with _operation(**paths) as operation:return operation.verify(root)
