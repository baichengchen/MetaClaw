"""Finite stage-two VBIAS access; no source, impedance or bias generator.

The exact old LQ pin supports a downward layer stack. Added TM1 must stay
inside the existing IND core union; actual core, devices and all prior routes
are retained. The source screen is not native connectivity or RF evidence.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
import math
from pathlib import Path
import re

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_input_feedback as feedback
from . import physical_rf_access, extraction_backend, extraction_database as database, process_rule_check

access=feedback.access
input_route=feedback.input_route
first=feedback.first
assembly=feedback.assembly
base=feedback.base
SCHEMA='metahz.rfic-stage2-bias-access/1'
VERSION='selected-eleven-stage2-vbias-metal5-20261005-v1'
FILE='bias-access.yaml'
GDS='bias-access.gds'
CELL='pa_stage2_vbias_access'
SOURCE='pa_ch_00.LS2_LQ.LB'
LANDING='pa_ch_00.bias_access.S2_VBIAS'
CASES=('positive','missing_topvia2','wire_gap')
SCOPE=('Finite stage2 VBIAS Metal5 face only; no voltage source, internal bias generator, '
       'RLQ/LQ/L8 replacement, body/return ownership, impedance or loaded RF qualification')


def _claims():return dict(access._claims(),complete_bias_network_connected=False,extracted_spiral_impedance=None)


def _case(case):
    if type(case) is not str or case not in CASES:raise ValueError('Exact positive, missing_topvia2 or wire_gap case required')


_path=feedback._path


def _matching(parent):return feedback._matching(parent['parent'])


def endpoint(parent):
    if (parent.get('schema')!=feedback.SCHEMA or parent.get('version')!=feedback.VERSION
        or parent.get('case')!='positive' or parent['plan']['status']!='screened_c13_branches'):
        raise ValueError('Exact independently admitted positive stage1 C13 source required')
    feedback._endpoints(parent['parent']);matching=_matching(parent)
    pin=assembly._pin(dict(terminals=first._terminals(matching)),SOURCE,'TopMetal2','n','S2_VBIAS')
    if (pin['device_id']!='pa_ch_00.LS2_LQ' or pin['terminal']!='LB'
        or pin['gds_layer']!=134 or pin['datatype']!=2):
        raise ValueError('Exact finite stage2 LQ LB ownership required')
    leaves={row['id']:row for row in matching['topology']['leaves']}
    if (leaves['LS2_LQ']['terminals']!=['S2_LIN','S2_VBIAS']
        or leaves['RS2_RLQ']['terminals']!=['S2_MATCH','S2_LIN']):
        raise ValueError('Existing RLQ and LQ circuit intent must remain separate')
    for ring in [pin['polygon_um'],*pin.get('holes_um',[])]:
        for point in ring:
            for value in point:base.source.exact._units(value,.005)
    return pin


def rules(pdk_source):
    """Existing exact process authorities; no guessed layer or via dimensions."""
    value=assembly.rules(pdk_source);upper=physical_rf_access.rules(pdk_source)
    if any(value['masks'][k]!=v for k,v in upper['masks'].items()):raise ValueError('Upper/lower rule authorities differ')
    value=deepcopy(value);value['metals']['TopMetal2']=deepcopy(upper['metals']['TopMetal2'])
    value['vias']['TopVia2']=deepcopy(upper['vias']['TopVia2'])
    declarations=Path(upper['authority']['layer_declarations']).read_text()
    rows=re.findall(r'^ind_drw\s*=\s*get_polygons\((\d+),\s*(\d+)\)',declarations,re.M)
    if rows!=[('27','0')]:raise ValueError('Exact local IND drawing authority required')
    value['masks']['IND']='gds:27:0';value['bias_upper_authority']=deepcopy(upper['authority'])
    return value


def _square(center,width,dbu):
    import pya
    count=base.source.exact._units(width,dbu)
    if count<=0 or count%2:raise ValueError('Even positive exact-grid stack width required')
    x,y=center;return pya.Region(pya.Box(x-count//2,y-count//2,x+count//2,y+count//2))


def _stack(face,rule,dbu):
    """The whole TM2 support is old source; no new winding metal is inserted."""
    box=face.bbox();center=((box.left+box.right)//2,(box.bottom+box.top)//2)
    if (box.left+box.right)%2 or (box.bottom+box.top)%2:raise ValueError('Exact source-face centre required')
    tv2=rule['vias']['TopVia2'];tv1=rule['vias']['TopVia1']
    up2=_square(center,tv2['width'],dbu);up1=_square(center,tv1['width'],dbu)
    w1=max(rule['metals']['TopMetal1']['width'],tv2['width']+2*tv2['lower_enclosure'],tv1['width']+2*tv1['upper_enclosure'])
    w5=max(rule['metals']['Metal5']['width'],math.sqrt(rule['metals']['Metal5']['area'] or 0),tv1['width']+2*tv1['lower_enclosure'])
    even=lambda width:2*math.ceil(width/(2*dbu)-1e-8)*dbu
    return center,dict(TopVia2=up2,TopVia1=up1,TopMetal1=_square(center,even(w1),dbu),Metal5=_square(center,even(w5),dbu))


def _source_regions(shapes,rule,dbu):
    import pya
    if len({row['id'] for row in shapes})!=len(shapes):raise ValueError('Unique complete source shape inventory required')
    result={}
    for row in shapes:result.setdefault(row['layer_id'],pya.Region()).insert(base._region(row,dbu))
    return {key:region.merged() for key,region in result.items()}


def _screen(pads,wire,face,source,rule,dbu,bounds):
    """All foreign masks/cuts, full support and unchanged recognition material."""
    import pya
    empty=pya.Region();mask=rule['masks'];ind=source.get(mask['IND'],empty)
    old1=source.get(mask['TopMetal1'],empty);old2=source.get(mask['TopMetal2'],empty)
    extent=pya.Region(pya.Box(0,0,*bounds));errors=[]
    prospective=dict(pads);prospective['Metal5']=(pads['Metal5']+wire).merged()
    before=((old1+old2)&ind).merged();after=((old1+old2+pads['TopMetal1'])&ind).merged()
    if ind.is_empty() or (face&ind).is_empty():errors.append('SOURCE_IND_CORE_REQUIRED')
    if not (before^after).is_empty():errors.append('IND_CORE_CHANGED')
    if not (pads['TopMetal1']-face).is_empty():errors.append('UPPER_PAD_OUTSIDE_OLD_FINITE_PIN')
    if not (face-old2).is_empty():errors.append('FULL_ORIGINAL_TM2_PIN_SUPPORT_REQUIRED')
    for name,region in prospective.items():
        if not (region-extent).is_empty():errors.append('OUTSIDE_RESERVATION:'+name)
    for via,lower,upper in (('TopVia2','TopMetal1','TopMetal2'),('TopVia1','Metal5','TopMetal1')):
        vr=rule['vias'][via]
        for side,metal in (('lower',lower),('upper',upper)):
            support=face if metal=='TopMetal2' else prospective[metal]
            if not (pads[via].sized(math.ceil(vr[side+'_enclosure']/dbu-1e-8))-support).is_empty():
                errors.append(via+'_'+side+'_ENCLOSURE')
    for metal in ('TopMetal1','Metal5'):
        region=prospective[metal];limits=rule['metals'][metal]
        foreign=source.get(mask[metal],empty)+source.get(mask[metal+'_filler'],empty)
        if not (region.sized(math.ceil(limits['spacing']/dbu-1e-8))&foreign).is_empty():errors.append('FOREIGN_METAL:'+metal)
        if not region.width_check(round(limits['width']/dbu)).is_empty():errors.append('WIDTH:'+metal)
        if not region.notch_check(round(limits['spacing']/dbu)).is_empty():errors.append('NOTCH:'+metal)
        if not region.space_check(round(limits['spacing']/dbu)).is_empty():errors.append('SPACE:'+metal)
        if limits['area'] is not None and any(p.area()*dbu**2+1e-12<limits['area'] for p in region.each()):errors.append('AREA:'+metal)
    cut_masks={mask[k] for k in rule['vias']}|{mask['Cont'],mask['Vmim']}
    for cut_mask in cut_masks:
        old=source.get(cut_mask,empty)
        if not ((prospective['TopMetal1']+prospective['Metal5'])&old).is_empty():errors.append('FOREIGN_CUT_CONTACT:'+cut_mask)
    for via in ('TopVia1','TopVia2'):
        old=source.get(mask[via],empty);gap=math.ceil(rule['vias'][via]['spacing']/dbu-1e-8)
        if not (pads[via].sized(gap)&old).is_empty():errors.append('FOREIGN_CUT_SPACING:'+via)
    # Every complete cut must have some genuine conductor contact outside IND;
    # the later native reader independently proves its net, not its proximity.
    hard1=(pads['TopMetal1']-ind).merged();hard2=(face-ind).merged()
    if hard1.is_empty() or hard2.is_empty():errors.append('NO_EXTERNAL_UPPER_METAL_SUPPORT')
    if any((a&b).area()<=0 for a,b in ((pads['TopVia2'],hard1),(pads['TopVia2'],hard2),(pads['TopVia1'],hard1))):
        errors.append('CUT_HAS_NO_EXTERNAL_HARD_METAL_CONTACT')
    return errors


def _landing(pin,region,dbu):
    rows=base._polygons(region,dbu)
    if len(rows)!=1 or rows[0]['holes_um']:raise ValueError('One finite Metal5 landing required')
    result=deepcopy(pin)
    result.update(id=LANDING,device_id='pa_ch_00.bias_access',terminal='external_bias_face',layer='Metal5',gds_layer=67,datatype=0,
        physical_layer_id='process:Metal5',polygon_um=rows[0]['outer_um'],holes_um=[],anchor_um=None,
        circuit_binding=dict(device='bias_access',pin='external',net='S2_VBIAS',physical_net_verified=False),
        evidence=dict(kind='generated_external_metal_face',generator_version=VERSION,source_terminal_id=SOURCE,compact_device_terminal=False),**_claims())
    # An inherited TM2 elevation is not a Metal5 elevation or admitted EM port.
    for name in ('position_m','position_3d_m','conductor_z_min_m','conductor_thickness_m'):result.pop(name,None)
    return result


def plan(scene,parent,stack,*,rule,case='positive',extension_um=12.):
    """Four fixed straight M5 extensions, screened before causal subtraction."""
    import pya
    _case(case);pin=endpoint(parent);dbu=parent['dbu_um'];matching=_matching(parent)
    if dbu!=.005 or scene['source']['precision_m']*1e6!=dbu or rule['grid_um']!=dbu:raise ValueError('Exact five-nanometre source/process grid required')
    if type(extension_um) not in (int,float) or not math.isfinite(extension_um) or extension_um<=0:raise ValueError('Finite positive extension required')
    length=base.source.exact._units(extension_um,dbu);bounds=matching['reservation_size_dbu'];shapes=scene['flattened_shapes']
    source=_source_regions(shapes,rule,dbu);face=base._region(dict(outer_um=pin['polygon_um'],holes_um=pin.get('holes_um',[])),dbu).merged()
    base._manhattan(face)
    if face.count()!=1 or face.area()!=face.bbox().area():raise ValueError('Exact rectangular finite coil pin required')
    center,pads=_stack(face,rule,dbu);limits=rule['metals']['Metal5'];half=math.ceil(limits['width']/(2*dbu)-1e-8)
    gap=math.ceil(limits['spacing']/dbu-1e-8);padhalf=(pads['Metal5'].bbox().right-pads['Metal5'].bbox().left)//2
    if length<=2*padhalf+gap+4*half:raise ValueError('Independent interior control requires a longer extension')
    result=dict(status='blocked',version=VERSION,case=case,extension_um=extension_um,source_terminal=deepcopy(pin),
        original_anchor_unchanged=deepcopy(pin['anchor_um']),new_polygons=[],native_queries=[],landing=None,
        rejected_candidates=[],scope=SCOPE,**_claims())
    for direction,dx,dy in (('right',length,0),('left',-length,0),('up',0,length),('down',0,-length)):
        end=(center[0]+dx,center[1]+dy);landing=_square(end,2*padhalf*dbu,dbu)
        wire=pya.Region(pya.Box(min(center[0],end[0])-half,min(center[1],end[1])-half,max(center[0],end[0])+half,max(center[1],end[1])+half))
        metal=(pads['Metal5']+wire+landing).merged();why=_screen(pads,wire+landing,face,source,rule,dbu,bounds)
        if why:result['rejected_candidates'].append(dict(direction=direction,diagnostics=why));continue
        positive=[]
        for name in ('TopVia2','TopVia1','TopMetal1'):positive+=assembly._shape('bias_access.stack.'+name,rule['masks'][name],pads[name],dbu)
        positive+=assembly._shape('bias_access.metal5',rule['masks']['Metal5'],metal,dbu)
        generated=deepcopy(positive);cut=None;external=metal
        if case=='missing_topvia2':generated=[p for p in generated if not p['id'].startswith('bias_access.stack.TopVia2.')]
        elif case=='wire_gap':
            x,y=((a+b)//2 for a,b in zip(center,end));box=wire.bbox()
            cut=pya.Region(pya.Box(x-gap//2,box.bottom-1,x-gap//2+gap,box.top+1) if dx else pya.Box(box.left-1,y-gap//2,box.right+1,y-gap//2+gap))
            external=(metal-cut).merged()
            if (not (cut&(pads['Metal5']+landing)).is_empty() or external.count()!=2
                or not external.width_check(2*half).is_empty() or not external.space_check(gap).is_empty()
                or (limits['area'] is not None and any(p.area()*dbu**2+1e-12<limits['area'] for p in external.each()))):
                result['rejected_candidates'].append(dict(direction=direction,diagnostics=['NONDISCRIMINATING_INTERIOR_GAP']));return result
            generated=[p for p in generated if not p['id'].startswith('bias_access.metal5.')]
            generated+=assembly._shape('bias_access.metal5',rule['masks']['Metal5'],external,dbu)
        ind=source[rule['masks']['IND']];queries=[]
        for name,region,target in (('TopMetal2',face-ind,SOURCE),('TopMetal1',pads['TopMetal1']-ind,LANDING if case=='missing_topvia2' else SOURCE)):
            for n,p in enumerate(base._polygons(region.merged(),dbu)):
                queries.append(dict(id='bias_access.external.'+name+'.'+str(n),symbol=base.reader.METALS[name],layer_id=rule['masks'][name],expected_endpoint=target,**p))
        for n,p in enumerate(external.each()):
            region=pya.Region(p);on_source=(region&pads['Metal5']).area()>0;on_landing=(region&landing).area()>0
            if (case=='wire_gap' and on_source==on_landing or case!='wire_gap' and not(on_source and on_landing)):
                raise ValueError('Exact external Metal5 endpoint partition required')
            target=LANDING if case=='missing_topvia2' or not on_source else SOURCE
            queries.append(dict(id='bias_access.external.Metal5.'+str(n),symbol=base.reader.METALS['Metal5'],layer_id=rule['masks']['Metal5'],expected_endpoint=target,**base._polygons(region,dbu)[0]))
        result.update(status='screened_bias_access',new_polygons=generated,positive_polygons=positive,native_queries=queries,
            landing=_landing(pin,landing,dbu),direction=direction,stack_center_dbu=list(center),end_dbu=list(end),
            unchanged_ind_core=base._polygons(((source.get(rule['masks']['TopMetal1'],pya.Region())+source[rule['masks']['TopMetal2']])&ind).merged(),dbu),
            omitted_polygons=[p for p in positive if p not in generated] if case=='missing_topvia2' else [],
            control_polygon=None if cut is None else base._polygons(cut,dbu))
        return result
    return result


def _admit_feedback(owner,source_root,readback_root):
    """Re-read all three C13 native cases and selected rules in one live owner."""
    witness=owner._witness;root=_path(readback_root);first._capture_current_tree(witness,root)
    summary=first._captured_yaml(witness,root/'summary.yaml',max_bytes=32*1024**2)
    done=[];identities=[];positive=None;records=[]
    for case in feedback.CASES:
        retained=first._captured_yaml(witness,root/(case+'.yaml'),max_bytes=64*1024**2)
        native=_path(retained['observation']['native_root']);candidate=_path(retained['observation']['source_root'])
        actual=owner.inspect_native(native,candidate);record=actual['source'];report=actual['summary']
        if (not same(actual,retained) or record['case']!=case or report.get('case')!=case or report['expected_topology_observed'] is not True
            or type(report['device_count']) is not int or report['device_count']!=11
            or report.get('branch_same_saved_net')!={b:case!='missing_'+b+'_via1' for b in feedback.BRANCHES}
            or any(not same(report[k],v) for k,v in feedback._claims().items())):
            raise ValueError('Fresh exact C13 positive/independent-controls saved evidence required')
        if case=='positive':
            if candidate!=source_root:raise ValueError('Exact positive C13 source required')
            positive=actual
        identities.append(actual['observation']['request_binding']);records.append(record);done.append(deepcopy(report))
    for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        if len({row[key] for row in identities})!=3:raise ValueError('Independent C13 attempts required')
    for record in records[1:]:
        for key in ('parent','source_binding','source_root','source_readback_root','source_artifact_id','source_request_binding','pdk_source','dbu_um','top_cell'):
            if not same(records[0][key],record[key]):raise ValueError('C13 control ancestor changed')
        branch='plus' if record['case']=='missing_plus_via1' else 'minus'
        prefix='input_c13.'+branch+'.stack.Via1.'
        cut=[p for p in records[0]['plan']['new_polygons'] if p['id'].startswith(prefix)]
        rest=[p for p in records[0]['plan']['new_polygons'] if not p['id'].startswith(prefix)]
        if (len(cut)!=1 or not same(rest,record['plan']['new_polygons'])
            or not same(cut,record['plan']['omitted_polygons'])
            or not same(records[0]['plan']['parts'],record['plan']['parts'])):
            raise ValueError('Exact independent C13 branch Via1 omission required')
    selected=summary['selected_process'];execution=_path(selected['raw_refs']['execution'])
    if execution.name!='execution.yaml':raise ValueError('Actual C13 selected-rule receipt required')
    first._capture_current_tree(witness,execution.parent)
    rule=first._captured_yaml(witness,execution.parent/'process-rule-plan.yaml',max_bytes=32*1024**2)
    profile=owner._profile;record=positive['source']
    if (Path(rule['job_dir']).resolve()!=execution.parent or _path(rule['source_layout'])!=source_root/feedback.GDS
        or rule['top_cell']!=base.source.TOP or rule['rule_set']!='main_core' or rule['scope']!='rfic_component'
        or not same(rule['profile'],profile)
        or not same(rule['source_binding'],dict(record['source_binding'],artifact_id=record['artifact_id'],component_id='pa_ch_00'))):
        raise ValueError('Exact C13 positive source/rule binding required')
    first._capture_current_tree(witness,_path(rule['source_deck']))
    for key in ('source_technology','source_versions'):witness.file(_path(rule[key]))
    actual_rule=process_rule_check.collect(rule)
    if (not same(selected,actual_rule)
        or not same(actual_rule,first._captured_yaml(witness,execution.parent/'process-rule-result.yaml',max_bytes=32*1024**2))
        or actual_rule['execution_status']!='PROCESS_COMPLETED' or actual_rule['rule_status']!='NO_VIOLATIONS_IN_SELECTED_SCOPE'
        or type(actual_rule['violation_count']) is not int or actual_rule['violation_count']!=0
        or not same(summary,dict(cases=done,selected_process=actual_rule,physical_qualified=False,rf_qualified=False,adopted=False))):
        raise ValueError('Complete C13 native/control/rule readback required')
    owner.check();return positive,records


def _stage(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:
            self.check();value=method(self,*args,**kwargs);self.check();return value
        except BaseException:
            self._closed=True
            raise
    return guarded


class _Operation:
    """One live stage1-C13 owner; never persisted or accepted from a caller."""
    def __init__(self,owner,source,readback):
        self._owner=owner;self._source=source;self._readback=readback;self._closed=False;self._identities={}
        self._positive,self._cases=_admit_feedback(owner,source,readback)
        self._parent=self._positive['source'];endpoint(self._parent)
        self._witness=owner._witness;self._original=deepcopy(owner._original);self._profile=deepcopy(owner._profile)
        self.check()

    def check(self):
        if self._closed:raise ValueError('Stage1-C13 operation closed')
        self._owner.check()

    def _render(self,*,artifact_id,case,extension_um):
        import pya
        self.check();identifier(artifact_id,'artifact_id');_case(case)
        first_owner=self._owner._owner._owner._owner._owner._owner
        reserved=first._reserved_artifacts(*first_owner._admitted[:3],first_owner._admitted[4],
            self._parent['parent']['parent']['parent']['parent']['parent']['source_readback_root'],self._witness)
        for cases in (self._cases,self._owner._cases,self._owner._owner._cases,self._owner._owner._owner._cases,self._owner._owner._owner._owner._cases,self._owner._owner._owner._owner._owner._cases):
            reserved|={row['artifact_id'] for row in cases}
        if artifact_id in reserved:raise ValueError('Fresh stage2-VBIAS artifact identity required')
        _,stack=base._process_inputs(self._parent['pdk_source'],self._witness);rule=rules(self._parent['pdk_source'])
        kl=pya.Layout();kl.read(str(self._source/feedback.GDS));top=kl.cell(base.source.TOP)
        if top is None or kl.dbu!=self._parent['dbu_um'] or kl.cell(CELL) is not None:raise ValueError('Exact cumulative input source/top/grid required')
        proposal=plan(first._scene(kl,top),self._parent,stack,rule=rule,case=case,extension_um=extension_um)
        record=dict(schema=SCHEMA,version=VERSION,artifact_id=artifact_id,case=case,parent=deepcopy(self._parent),
            source_root=str(self._source),source_readback_root=str(self._readback),source_artifact_id=self._parent['artifact_id'],
            source_binding=deepcopy(self._parent['source_binding']),source_request_binding=deepcopy(self._positive['observation']['request_binding']),
            pdk_source=self._parent['pdk_source'],dbu_um=kl.dbu,top_cell=top.name,plan=proposal,
            expected_device_count=11,parent_transform=None,scope=SCOPE,**_claims())
        if proposal['status']=='screened_bias_access':
            cell=kl.create_cell(CELL)
            for shape in proposal['new_polygons']:
                _,layer,datatype=shape['layer_id'].split(':')
                for poly in base._region(shape,kl.dbu).each():cell.shapes(kl.layer(int(layer),int(datatype))).insert(poly)
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        self.check();return record,kl,top

    def _claim(self,root,record):
        identity=record['artifact_id'];value=(Path(root).absolute(),record['case'])
        if identity in self._identities and self._identities[identity]!=value:raise ValueError('Independent stage2-VBIAS case artifacts required')
        self._identities[identity]=value

    @_stage
    def build(self,destination,*,artifact_id,case='positive',extension_um=12.):
        record,kl,top=self._render(artifact_id=artifact_id,case=case,extension_um=extension_um);out=base._destination(destination,self._witness)
        self._claim(out,record);out.mkdir(parents=True,exist_ok=False)
        (out/'intended.sp').write_bytes(first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2))
        yaml_io.write_yaml(out/FILE,record,max_bytes=64*1024**2)
        if record['plan']['status']=='screened_bias_access':top.write(str(out/GDS));first.bias._compare_top(kl,top,out/GDS)
        first._capture_current_tree(self._witness,out);self.check();return deepcopy(record)

    def _verify(self,root):
        root=_path(root);first._capture_current_tree(self._witness,root)
        retained=first._captured_yaml(self._witness,root/FILE,max_bytes=64*1024**2)
        if (retained.get('schema')!=SCHEMA or retained.get('version')!=VERSION
            or _path(retained['source_root'])!=self._source or _path(retained['source_readback_root'])!=self._readback):
            raise ValueError('Exact stage2-VBIAS source/ancestry/version required')
        record,kl,top=self._render(artifact_id=retained['artifact_id'],case=retained['case'],extension_um=retained['plan']['extension_um'])
        if not same(record,retained):raise ValueError('Current stage2-VBIAS source differs')
        if first._captured_bytes(self._witness,root/'intended.sp',max_bytes=64*1024**2)!=first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2):
            raise ValueError('Original eleven-device circuit changed')
        if record['plan']['status']=='screened_bias_access':first.bias._compare_top(kl,top,root/GDS)
        elif (root/GDS).exists():raise ValueError('Blocked access cannot expose accepted geometry')
        self._claim(root,record);self.check();return record

    @_stage
    def verify(self,root):return deepcopy(self._verify(root))

    @_stage
    def prepare_native(self,root,destination,*,profile):
        record=self._verify(root)
        if record['plan']['status']!='screened_bias_access' or not same(profile,self._profile):
            raise ValueError('Screened input access and exact admitted native profile required')
        base._destination(destination,self._witness)
        request=base.extraction_request.prepare(GDS,'intended.sp',input_root=root,top_cell=base.source.TOP,
            profile=profile,destination=destination,context=_context(record,self._original),source_binding=record['source_binding'],
            geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
        yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',_expectation(record,self._original))
        self.check();return deepcopy(request)

    @_stage
    def inspect_native(self,job_dir,root):
        record=self._verify(root);result=_inspect_native(job_dir,root,record,self)
        self.check();return deepcopy(result)


@contextmanager
def _operation(source_root,readback_root,*,cancelled=None):
    source=_path(source_root);readback=_path(readback_root)
    bootstrap=base.reader._Witness();bootstrap.file(source/feedback.FILE)
    initial=first._captured_yaml(bootstrap,source/feedback.FILE,max_bytes=64*1024**2)
    if initial.get('schema')!=feedback.SCHEMA or initial.get('version')!=feedback.VERSION or initial.get('case')!='positive':
        raise ValueError('Exact positive stage1-C13 parent required')
    bootstrap.current()
    with feedback._operation(initial['source_root'],initial['source_readback_root'],cancelled=cancelled) as owner:
        witness=owner._witness;bootstrap.current();witness.file(source/feedback.FILE)
        if witness.files[source/feedback.FILE]!=bootstrap.files[source/feedback.FILE]:raise ValueError('Input source changed during admission')
        operation=_Operation(owner,source,readback)
        try:yield operation;operation.check()
        finally:operation._closed=True;operation._identities.clear()


def build(source_root,readback_root,destination,*,artifact_id,case='positive',extension_um=12.,cancelled=None):
    with _operation(source_root,readback_root,cancelled=cancelled) as op:
        return op.build(destination,artifact_id=artifact_id,case=case,extension_um=extension_um)


@contextmanager
def _record_operation(root,*,cancelled=None):
    root=_path(root);bootstrap=base.reader._Witness();bootstrap.file(root/FILE)
    record=first._captured_yaml(bootstrap,root/FILE,max_bytes=64*1024**2)
    if record.get('schema')!=SCHEMA or record.get('version')!=VERSION:raise ValueError('Explicit stage2-VBIAS source required')
    with _operation(record['source_root'],record['source_readback_root'],cancelled=cancelled) as op:
        bootstrap.current();op._witness.file(root/FILE)
        if op._witness.files[root/FILE]!=bootstrap.files[root/FILE]:raise ValueError('Stage1-C13 source changed during admission')
        yield op;bootstrap.current();op.check()


def verify(root,*,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.verify(root)


def prepare_native(root,destination,*,profile,cancelled=None):
    with _record_operation(root,cancelled=cancelled) as op:return op.prepare_native(root,destination,profile=profile)


def inspect_native(job_dir,source_root,*,cancelled=None):
    with _record_operation(source_root,cancelled=cancelled) as op:return op.inspect_native(job_dir,source_root)


def _context(record,original):
    value=feedback._context(record['parent'],original)
    value['bias_access']=dict(version=VERSION,case=record['case'],source_terminal_id=SOURCE,
        landing=deepcopy(record['plan']['landing']),native_queries=deepcopy(record['plan']['native_queries']),scope=SCOPE)
    return value


def _prior_plans(record):return [('input_feedback_observations',record['parent']['plan']),*feedback._prior_plans(record['parent'])]


def _retained_route_queries(record):return feedback._retained_route_queries(record['parent'])


def _expectation(record,original):
    primitives=feedback._expectation(record['parent'],original)['primitives'];primitives['artifact_id']=record['artifact_id']
    return dict(primitives=primitives,queries=record['plan']['native_queries'],landing=deepcopy(record['plan']['landing']),
        input_landing=deepcopy(record['parent']['parent']['plan']['landing']),
        prior_queries={name:deepcopy(plan['native_queries']) for name,plan in _prior_plans(record)},
        retained_route_queries=_retained_route_queries(record))


def observe_landing(landing,regions,*,source_dbu_um,native_dbu_um):
    """Whole finite Metal5 support, never a nearest point or semantic port."""
    import pya
    if (landing['id']!=LANDING or landing['layer']!='Metal5' or landing['gds_layer']!=67 or landing['datatype']!=0
        or landing['terminal']!='external_bias_face' or landing.get('holes_um')!=[]
        or landing['evidence']!=dict(kind='generated_external_metal_face',generator_version=VERSION,
            source_terminal_id=SOURCE,compact_device_terminal=False)
        or any(not same(landing[k],v) for k,v in _claims().items())
        or landing['circuit_binding']!=dict(device='bias_access',pin='external',net='S2_VBIAS',physical_net_verified=False)):
        raise ValueError('Exact unqualified generated external bias face required')
    polygon=database.source_polygon_dbu(landing['polygon_um'],[],source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
    face=base.reader._polygon_region(polygon)
    if face.is_empty():raise ValueError('Finite external bias face required')
    by_net={};ids=set();symbol=base.reader.METALS['Metal5']
    for row in regions:
        if row['id'] in ids or row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL' or row['dbu_um']!=native_dbu_um:
            raise ValueError('Exact unique native circuit-local polygon regions required')
        ids.add(row['id'])
        if row['native_layer_symbol']!=symbol:continue
        net=row['net_id']
        if not isinstance(net,str) or not net:raise ValueError('Actual native net identity required')
        by_net.setdefault(net,pya.Region())
        for coordinates in row['polygons']:by_net[net]+=base.reader._polygon_region(coordinates)
    nets=sorted(net for net,region in by_net.items() if (face-region).is_empty())
    return dict(full_pin_net_ids=nets,source_polygon_dbu=polygon,source_terminal=deepcopy(landing),
        association_scope='SOURCE_FINITE_EXTERNAL_BIAS_FACE',native_symbols=[symbol],
        support_status='OBSERVED' if len(nets)==1 else 'UNKNOWN',**_claims())


def assess_native(baseline,current,record):
    issues=[];joined=None
    try:
        _case(record['case'])
        if (not same(baseline['request_binding'],record['source_request_binding'])
            or current['request_binding']['geometry_artifact_id']!=record['artifact_id']
            or current['request_binding']['source_revision_id']!=record['source_binding']['design_revision_id']
            or current['request_binding']['component_id']!='pa_ch_00'):
            raise ValueError('Exact bias-access source identities required')
        if record['dbu_um']!=.005 or current['request_binding']['dbu_um']!=.001:raise ValueError('Exact source/native grids required')
        for key in ('profile_id','source_revision_id','top_cell','dbu_um'):
            if not same(current['request_binding'][key],baseline['request_binding'][key]):raise ValueError('Exact profile/revision/top/grid required')
        for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if current['request_binding'][key]==baseline['request_binding'][key]:raise ValueError('Independent bias-access native attempt required')
        old_inventory,old=assembly._partition(baseline,11);inventory,new=assembly._partition(current,11)
        if not same(old_inventory,inventory):raise ValueError('All eleven primitive identities, parameters and roles required')
        roles=[(SOURCE,'LS2_LQ','inductor_2'),('pa_ch_00.LS2_LQ.LA','LS2_LQ','inductor_1'),
            ('pa_ch_00.LS1_LQ.LA','LS1_LQ','inductor_1'),('pa_ch_00.LS1_LQ.LB','LS1_LQ','inductor_2'),
            (access.SOURCE,'XS1_CQ','mim_top'),(input_route.MINUS,'XS1_CQ','mim_btm'),
            (feedback.MATCH,'XS1_R1','rhigh_1'),(feedback.BASE,'XS1_R1','rhigh_2'),
            (feedback.PLUS,'XS1_C13','mim_top'),(feedback.MINUS,'XS1_C13','mim_btm'),
            (input_route.BASE_TRANSISTOR,'XS1_npn13G3','B'),(input_route.feedback.PLUS,'XS2_C13','mim_top'),
            (input_route.feedback.MINUS,'XS2_C13','mim_btm'),(input_route.second.MINUS,'XC_INT','mim_btm'),
            (input_route.second.RESISTOR,'XS2_R1','rhigh_1'),(first.PLUS,'XC_INT','mim_top'),
            (first.COLLECTOR,'XS1_npn13G3','C'),(input_route.second.BASE_RESISTOR,'XS2_R1','rhigh_2'),
            (input_route.second.BASE_TRANSISTOR,'XS2_npn13G3','B')]
        for pin,identity,role in roles:
            key=('pin',pin);device=('primitive',identity,role)
            if not old.get(key) or not new.get(key) or old.get(device)!=old[key] or new.get(device)!=new[key]:
                raise ValueError('Whole finite pin and exact primitive terminal role required')
        edges=feedback._required_edges()+feedback._edges('positive')
        # RF_IN is represented by a generated face below rather than a device pin.
        edges=[edge for edge in edges if access.LANDING not in edge]
        if any(old[('pin',a)]!=old[('pin',b)] for a,b in edges):raise ValueError('Complete cumulative signal branches required')
        if len({old[('pin',p)] for p in (SOURCE,'pa_ch_00.LS2_LQ.LA',input_route.second.RESISTOR)})!=3:
            raise ValueError('Original LQ ports and RLQ input must remain distinct')
        for report,groups in ((baseline,old),(current,new)):
            faces=dict(report['prior_emitter_landings']);faces['output']=report['output_observation']
            if set(faces)!={'1','2','output'}:raise ValueError('Both emitter and output faces required')
            for key,face in faces.items():
                prior=baseline['output_observation'] if key=='output' else baseline['prior_emitter_landings'][key]
                if face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1 or not same(face['source_terminal'],prior['source_terminal']):
                    raise ValueError('Prior finite access lost or relabelled')
                groups[('retained_face',face['source_terminal']['id'])]=face['full_pin_net_ids'][0]
            face=report['input_observation']
            if (face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1
                or not same(face['source_terminal'],record['parent']['parent']['plan']['landing'])):
                raise ValueError('Exact full inherited RF_IN landing required')
            groups[('input_face',access.LANDING)]=face['full_pin_net_ids'][0]
            if groups[('input_face',access.LANDING)]!=groups[('pin',access.SOURCE)]:raise ValueError('RF_IN access lost')
        queries=_retained_route_queries(record)
        previous=first.observe_route({'native_queries':queries},baseline['native_contact_regions'],source_dbu_um=record['dbu_um'],native_dbu_um=baseline['request_binding']['dbu_um'])
        observed=current['retained_route_observations']
        if len(previous)!=len(queries) or len(observed)!=len(queries):raise ValueError('Complete retained route support required')
        for query,a,b in zip(queries,previous,observed,strict=True):
            for row,groups in ((a,old),(b,new)):
                support=row['support']
                if not same(row['query'],query) or support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:
                    raise ValueError('Whole retained routing material lost or split')
                groups[('retained_route',query['id'])]=support['net_ids'][0]
        face=current['bias_observation']
        if (face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1
            or not same(face['source_terminal'],record['plan']['landing'])):raise ValueError('Exact full new bias face required')
        landing=('bias_face',LANDING);old[landing]=('new_isolated_face',LANDING);new[landing]=face['full_pin_net_ids'][0]
        # Report the measured association even when the required partition is rejected.
        joined=new[('pin',SOURCE)]==new[landing]
        base.branch.check_partition(old,new,[(('pin',SOURCE),landing)] if record['case']=='positive' else [])
        if joined!=(record['case']=='positive'):raise ValueError('Exact causal bias-access partition required')
        groups_to_check=[(record['plan']['native_queries'],current['route_observations'])]
        groups_to_check += [(plan['native_queries'],current[name]) for name,plan in _prior_plans(record)]
        for queries,observed in groups_to_check:
            if not queries or len(queries)!=len(observed):raise ValueError('Every full current and prior route polygon required')
            for query,item in zip(queries,observed,strict=True):
                endpoint=query['expected_endpoint']
                target=new[landing] if endpoint==LANDING else new[('input_face',access.LANDING)] if endpoint==access.LANDING else new[('pin',endpoint)]
                if (not same(query,item['query']) or item['support']['status']!='FULL_POLYGON_SINGLE_NATIVE_NET'
                    or item['support']['net_ids']!=[target]):raise ValueError('Full route source/native support changed')
        if current.get('unavailable_conductor_symbols'):raise ValueError('Required native conductor unavailable')
    except (ValueError,KeyError,TypeError,IndexError) as error:issues.append(dict(code='BIAS_ACCESS_UNESTABLISHED',detail=str(error)))
    return dict(schema='metahz.rfic-stage2-bias-access-assessment/1',request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']),case=record['case'],expected_topology_observed=not issues,
        bias_face_same_saved_net=joined,device_count=len(current['saved_inventory']['devices']),diagnostics=issues,scope=SCOPE,**_claims())






def _inspect_native(job_dir,source_root,record,op):
    import pya
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=_path(job_dir);source_root=_path(source_root);witness=op._witness;first._capture_current_tree(witness,root)
    if record['plan']['status']!='screened_bias_access':raise ValueError('Blocked input access cannot enter native readback')
    request=first._captured_yaml(witness,root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_context(record,op._original))
        or _path(request['inputs']['layout']['source_path'])!=source_root/GDS
        or _path(request['inputs']['intended']['source_path'])!=source_root/'intended.sp'):
        raise ValueError('Exact stage2-bias-access native/source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,op._profile):raise ValueError('Actual admitted profile changed')
    receipt=base.reader._receipt(root,request);expectation=_expectation(record,op._original);expected=expectation['primitives']
    if not same(first._captured_yaml(witness,root/'source-expectation.yaml'),expectation):raise ValueError('Independent primitive/route/face oracle changed')
    result=first._captured_yaml(witness,root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(first._captured_yaml(witness,root/'extraction-plan.yaml'),exit_code=0)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']):raise ValueError('Unreduced actual source recognition required')
    raw=first._captured_json(witness,root/'native/raw-extraction.json',max_bytes=database.MAX_JSON_BYTES)
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    queries=record['plan']['native_queries']+[q for _,plan in _prior_plans(record) for q in plan['native_queries']]
    queries+=expectation['retained_route_queries']
    symbols=({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{q['symbol'] for q in queries}|{base.reader.METALS['TopMetal1'],base.reader.METALS['Metal5']})
    matching=_matching(record['parent']);landings=first.emitter.access_plans(matching['prior_routes'],positive_only=True)
    symbols|={base.reader.METALS[p['landing']['layer']] for p in landings}
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat private PA native top required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.bias_access.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(expected,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(expected,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(expected,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),
        native_contact_regions=regions,unavailable_conductor_symbols=unavailable,execution_receipt=receipt,
        source_root=str(source_root),native_root=str(root),
        bias_observation=observe_landing(record['plan']['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        input_observation=access.observe_landing(record['parent']['parent']['plan']['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        output_observation=assembly.observe_output(matching['plan']['external_face'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        prior_emitter_landings={str(p['stage']):first.emitter.observe_landing(p['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in landings},
        route_observations=first.observe_route(record['plan'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        retained_route_observations=first.observe_route({'native_queries':expectation['retained_route_queries']},regions,
            source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        **{name:first.observe_route(plan,regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for name,plan in _prior_plans(record)})
    summary=assess_native(op._positive['observation'],current,record);op.check()
    return dict(schema='metahz.rfic-stage2-bias-access-readback/1',source=record,observation=current,summary=summary,**_claims())




# Explicit successor; historical defaults/APIs above retain their exact v1 scope.
REMOTE_VERSION='selected-eleven-stage2-vbias-remote-stack-20261006-v2'
REMOTE_CELL='pa_stage2_vbias_remote_access'
REMOTE_SCOPE=SCOPE+'; rigid translated old source and remote stack, fresh three-case evidence required'


def remote_rules(pdk_source,*,witness=None):
    """Actual mask/width/spacing authorities; never reinterpret the old rule object."""
    import json
    value=deepcopy(rules(pdk_source));upper=physical_rf_access.rules(pdk_source)
    def captured(path):
        if witness is None:return Path(path).read_text()
        return first._captured_bytes(witness,Path(path).absolute(),max_bytes=32*1024**2).decode('utf-8')
    declarations=captured(upper['authority']['layer_declarations'])
    pins=re.findall(r'^ind_pin\s*=\s*get_polygons\((\d+),\s*(\d+)\)',declarations,re.M)
    if pins!=[('27','2')]:raise ValueError('Exact IND:pin source declaration required')
    value['masks']['INDpin']='gds:27:2'
    root=Path(pdk_source).resolve().parents[3]/'libs.tech/klayout/tech/drc/rule_decks'
    table=json.loads(captured(root/'sg13g2_tech_default.json'))['drc_rules']
    keys=('TM2_a','TM2_b','TM2_bR','TM2_bR_w','TM2_bR_cr')
    if any(type(table[k]) not in (int,float) for k in keys):raise ValueError('Numeric TM2 rule values required')
    values={k:float(table[k]) for k in keys}
    if any(not math.isfinite(x) or x<=0 for x in values.values()):raise ValueError('Positive finite TM2 rules required')
    deck=captured(root/'beol/5_25_topmetal2.drc')
    for token in ('topmetal2_drw.not(ind_drw)','projection_limits(tm2_br_length.um + 0.001.um, nil)',*keys):
        if token not in deck:raise ValueError('Reviewed conditional TM2 rule source changed')
    # The reused legacy helper must agree on every numeric/mask input consumed
    # by this new screen with the already-owned captured source bytes.
    for key,number in upper['values'].items():
        if type(table[key]) not in (int,float) or float(table[key])!=number:raise ValueError('Captured upper rule value changed')
    for name,layer in value['masks'].items():
        if name=='INDpin':continue
        stem=name.removesuffix('_filler').lower();purpose='filler' if name.endswith('_filler') else 'drw'
        rows=re.findall(r'^'+stem+'_'+purpose+r'\s*=\s*get_polygons\((\d+),\s*(\d+)\)',declarations,re.M)
        if len(rows)!=1 or layer!='gds:'+':'.join(rows[0]):raise ValueError('Captured source mask disagreement: '+name)
    for name in ('TopVia1','TopVia2'):
        key='TV1' if name=='TopVia1' else 'TV2'
        expected=dict(width=float(table[key+'_a']),spacing=float(table[key+'_b']),lower_enclosure=float(table[key+'_c']),upper_enclosure=float(table[key+'_d']))
        if not same(value['vias'][name],expected):raise ValueError('Captured remote via authority differs')
    for name,keys in (('TopMetal1',('TM1_a','TM1_b')),('Metal5',('Mn_a','Mn_f'))):
        for field,key in zip(('width','spacing'),keys,strict=True):
            if value['metals'][name][field]!=float(table[key]):raise ValueError('Captured remote metal authority differs')
    if value['metals']['Metal5']['area']!=float(table['Mn_d']):raise ValueError('Captured M5 area authority differs')
    value['remote_tm2_rules']=dict(values=values,source=str(root/'beol/5_25_topmetal2.drc'),
        policy='base-space/notch plus conservative separation from any source wide-line candidate')
    value['metals']['TopMetal2']['spacing']=values['TM2_b']
    return value


def _shift_polygon(value,delta,dbu):
    result=deepcopy(value)
    for key in ('outer_um','polygon_um'):
        if key in result:result[key]=[[(base.source.exact._units(v,dbu)+delta[n])*dbu for n,v in enumerate(p)] for p in result[key]]
    if 'holes_um' in result:result['holes_um']=[[[(base.source.exact._units(v,dbu)+delta[n])*dbu for n,v in enumerate(p)] for p in ring] for ring in result['holes_um']]
    return result


def _shift_pin(pin,delta,dbu):
    result=_shift_polygon(pin,delta,dbu)
    if result.get('anchor_um') is not None:result['anchor_um']=[(base.source.exact._units(v,dbu)+delta[n])*dbu for n,v in enumerate(result['anchor_um'])]
    for key in ('position_m','position_3d_m'):
        if key in result:
            result[key]=list(result[key]);result[key][:2]=[v+delta[n]*dbu*1e-6 for n,v in enumerate(result[key][:2])]
    return result


def _shift_native_polygon(polygon,delta):
    result=deepcopy(polygon)
    result['outer_dbu']=[[v+delta[n] for n,v in enumerate(p)] for p in result['outer_dbu']]
    result['holes_dbu']=[[[v+delta[n] for n,v in enumerate(p)] for p in ring] for ring in result.get('holes_dbu',[])]
    return result


def _remote_source(scene,parent,rule):
    """Bounded rigid placement derived from source pin and process-sized stack."""
    import pya
    pin=endpoint(parent);dbu=parent['dbu_um'];matching=_matching(parent)
    if dbu!=.005 or scene['source']['precision_m']*1e6!=dbu or rule['grid_um']!=dbu:raise ValueError('Exact source grid required')
    for shape in scene['flattened_shapes']:
        for ring in [shape['outer_um'],*shape.get('holes_um',[])]:
            for point in ring:
                for value in point:base.source.exact._units(value,dbu)
    original=_source_regions(scene['flattened_shapes'],rule,dbu);mask=rule['masks']
    face=base._region(dict(outer_um=pin['polygon_um'],holes_um=pin.get('holes_um',[])),dbu).merged()
    if face.count()!=1 or face.area()!=face.bbox().area():raise ValueError('Rectangular original finite coil pin required')
    ind=original.get(mask['IND'],pya.Region());annotations=original.get(mask['INDpin'],pya.Region())
    pinparts=[p for p in annotations.each() if not (pya.Region(p)&face).is_empty()]
    if len(pinparts)!=1 or not (pya.Region(pinparts[0])^face).is_empty():raise ValueError('Exact complete IND:pin annotation required')
    if (face&ind).is_empty() or not (face-original.get(mask['TopMetal2'],pya.Region())).is_empty():raise ValueError('Complete original winding support required')
    box=face.bbox();xsum=box.left+box.right
    if xsum%2:raise ValueError('Exact source centre required')
    even=lambda width:2*math.ceil(width/(2*dbu)-1e-8)*dbu
    width=even(max(rule['metals']['TopMetal2']['width'],rule['vias']['TopVia2']['width']+2*rule['vias']['TopVia2']['upper_enclosure']))
    dummy=_square((0,0),width,dbu);_,pads=_stack(dummy,rule,dbu)
    pads['TopMetal2']=dummy
    half=max(p.bbox().top for p in pads.values());cy=half
    # One source-grid step is a geometric annotation exclusion, not a guessed PDK spacing rule.
    shift=max(0,cy+pads['TopMetal1'].bbox().top+1-box.bottom)
    delta=[0,shift];trans=pya.Trans(0,shift)
    moved={key:value.transformed(trans) for key,value in original.items()}
    bounds=matching['reservation_size_dbu'];extent=pya.Region(pya.Box(0,0,*bounds))
    for key,region in moved.items():
        if not (region-extent).is_empty():raise ValueError('Rigid source translation cannot fit unchanged reservation: '+key)
    pin=_shift_pin(pin,delta,dbu);face=face.transformed(trans);center=(xsum//2,cy)
    pads={key:value.transformed(pya.Trans(*center)) for key,value in pads.items()}
    if base.source.exact._units(width,dbu)>box.width():raise ValueError('Remote TM2 source-width transition is not implemented')
    # Full-width overlap with old hard-metal tip; never add winding-core material.
    hard=(face-moved[mask['IND']]).merged()
    if hard.count()!=1 or hard.area()!=hard.bbox().area():raise ValueError('One rectangular external original winding tip required')
    lead=pya.Region(pya.Box(center[0]-round(width/dbu)//2,center[1]-round(width/dbu)//2,
        center[0]+round(width/dbu)//2,hard.bbox().top))
    if (lead&hard).area()!=hard.area():raise ValueError('Whole source tip overlap required')
    pads['TopMetal2']=(pads['TopMetal2']+lead).merged()
    return pin,face,original,moved,pads,center,delta,bounds


def _remote_screen(pads,wire,face,source,rule,dbu,bounds):
    import pya
    empty=pya.Region();mask=rule['masks'];ind=source[mask['IND']];annotations=source[mask['INDpin']]
    old1=source.get(mask['TopMetal1'],empty);old2=source[mask['TopMetal2']]
    new=dict(pads);new['Metal5']=(new['Metal5']+wire).merged();errors=[]
    before=((old1+old2)&ind).merged();after=((old1+old2+new['TopMetal1']+new['TopMetal2'])&ind).merged()
    if not (before^after).is_empty():errors.append('IND_CORE_CHANGED')
    if not (new['TopMetal1'].sized(1)&annotations).is_empty():errors.append('REMOTE_TM1_TOUCHES_SEMANTIC_PIN')
    if not (new['TopMetal1']&ind).is_empty():errors.append('REMOTE_TM1_IN_IND')
    if not ((new['TopMetal2']&old2)-face).is_empty():errors.append('TM2_CONTACT_OUTSIDE_EXACT_SOURCE_FACE')
    extent=pya.Region(pya.Box(0,0,*bounds))
    for name,region in new.items():
        if not (region-extent).is_empty():errors.append('OUTSIDE_RESERVATION:'+name)
    for via,lower,upper in (('TopVia2','TopMetal1','TopMetal2'),('TopVia1','Metal5','TopMetal1')):
        for side,metal in (('lower',lower),('upper',upper)):
            if not (new[via].sized(math.ceil(rule['vias'][via][side+'_enclosure']/dbu-1e-8))-new[metal]).is_empty():errors.append(via+'_'+side+'_ENCLOSURE')
    for metal in ('TopMetal1','Metal5'):
        region=new[metal];limit=rule['metals'][metal]
        foreign=source.get(mask[metal],empty)+source.get(mask[metal+'_filler'],empty)
        if not (region.sized(math.ceil(limit['spacing']/dbu-1e-8))&foreign).is_empty():errors.append('FOREIGN_METAL:'+metal)
        if not region.width_check(round(limit['width']/dbu)).is_empty():errors.append('WIDTH:'+metal)
        if not region.notch_check(round(limit['spacing']/dbu)).is_empty():errors.append('NOTCH:'+metal)
        if not region.space_check(round(limit['spacing']/dbu)).is_empty():errors.append('SPACE:'+metal)
        if limit['area'] is not None and any(p.area()*dbu**2+1e-12<limit['area'] for p in region.each()):errors.append('AREA:'+metal)
    # Whole source TM2 union, including the attached old lead/core, is tested at
    # actual TM2.a/b. Conditional bR is conservatively screened against every
    # wide-line candidate; it is never replaced by an unconditional smaller gap.
    values=rule['remote_tm2_rules']['values'];combined=(old2+new['TopMetal2']).merged()
    if not combined.width_check(round(values['TM2_a']/dbu)).is_empty():errors.append('WIDTH:TopMetal2')
    allmetal=(combined+source.get(mask['TopMetal2_filler'],empty)).merged()
    if not allmetal.space_check(round(values['TM2_b']/dbu)).is_empty() or not allmetal.notch_check(round(values['TM2_b']/dbu)).is_empty():errors.append('SPACE_OR_NOTCH:TopMetal2')
    half=math.ceil(values['TM2_bR_w']/(2*dbu)-1e-8)
    wide=(combined-ind).sized(-half).sized(half)
    if not wide.is_empty() and not (new['TopMetal2'].sized(math.ceil(values['TM2_bR']/dbu-1e-8))&wide).is_empty():errors.append('CONSERVATIVE_RECOMMENDED_TM2_SPACE')
    cuts={mask[k] for k in rule['vias']}|{mask['Cont'],mask['Vmim']}
    for lid in cuts:
        if not ((new['TopMetal1']+new['TopMetal2']+new['Metal5'])&source.get(lid,empty)).is_empty():errors.append('FOREIGN_CUT_CONTACT:'+lid)
    for via in ('TopVia1','TopVia2'):
        if not (new[via].sized(math.ceil(rule['vias'][via]['spacing']/dbu-1e-8))&source.get(mask[via],empty)).is_empty():errors.append('FOREIGN_CUT_SPACING:'+via)
    return errors


def plan_remote(scene,parent,stack,*,rule,case='positive',extension_um=12.):
    """New source-only remote-stack screen; blocked output never claims native fit."""
    import pya
    _case(case);dbu=parent['dbu_um']
    if type(extension_um) not in (int,float) or not math.isfinite(extension_um) or extension_um<=0:raise ValueError('Finite positive extension required')
    result=dict(status='blocked',version=REMOTE_VERSION,case=case,extension_um=extension_um,
        new_polygons=[],native_queries=[],landing=None,rejected_candidates=[],scope=REMOTE_SCOPE,**_claims())
    try:pin,face,original,source,pads,center,delta,bounds=_remote_source(scene,parent,rule)
    except ValueError as error:
        result['rejected_candidates'].append(dict(direction='translation',diagnostics=[str(error)]));return result
    result.update(source_terminal=pin,original_source_terminal=endpoint(parent),source_translation_dbu=delta,
        original_anchor_unchanged=deepcopy(endpoint(parent)['anchor_um']))
    length=base.source.exact._units(extension_um,dbu);limit=rule['metals']['Metal5']
    half=math.ceil(limit['width']/(2*dbu)-1e-8);gap=math.ceil(limit['spacing']/dbu-1e-8);padhalf=pads['Metal5'].bbox().width()//2
    if length<=2*padhalf+gap+4*half:raise ValueError('Independent interior control requires a longer extension')
    for direction,dx,dy in (('right',length,0),('left',-length,0),('up',0,length),('down',0,-length)):
        end=(center[0]+dx,center[1]+dy);landing=_square(end,2*padhalf*dbu,dbu)
        wire=pya.Region(pya.Box(min(center[0],end[0])-half,min(center[1],end[1])-half,max(center[0],end[0])+half,max(center[1],end[1])+half))
        metal=(pads['Metal5']+wire+landing).merged();why=_remote_screen(pads,wire+landing,face,source,rule,dbu,bounds)
        if why:result['rejected_candidates'].append(dict(direction=direction,diagnostics=why));continue
        positive=[]
        for name in ('TopMetal2','TopVia2','TopVia1','TopMetal1'):positive+=assembly._shape('bias_remote.stack.'+name,rule['masks'][name],pads[name],dbu)
        positive+=assembly._shape('bias_remote.metal5',rule['masks']['Metal5'],metal,dbu)
        generated=deepcopy(positive);cut=None;external=metal
        if case=='missing_topvia2':generated=[p for p in generated if not p['id'].startswith('bias_remote.stack.TopVia2.')]
        elif case=='wire_gap':
            x,y=((a+b)//2 for a,b in zip(center,end));box=wire.bbox()
            cut=pya.Region(pya.Box(x-gap//2,box.bottom-1,x-gap//2+gap,box.top+1) if dx else pya.Box(box.left-1,y-gap//2,box.right+1,y-gap//2+gap))
            external=(metal-cut).merged()
            if (not (cut&(pads['Metal5']+landing)).is_empty() or external.count()!=2
                or not external.width_check(2*half).is_empty() or not external.space_check(gap).is_empty()
                or (limit['area'] is not None and any(p.area()*dbu**2+1e-12<limit['area'] for p in external.each()))):
                result['rejected_candidates'].append(dict(direction=direction,diagnostics=['NONDISCRIMINATING_INTERIOR_GAP']));return result
            generated=[p for p in generated if not p['id'].startswith('bias_remote.metal5.')]+assembly._shape('bias_remote.metal5',rule['masks']['Metal5'],external,dbu)
        queries=[]
        for name,target in (('TopMetal2',SOURCE),('TopMetal1',LANDING if case=='missing_topvia2' else SOURCE)):
            for n,p in enumerate(base._polygons((pads[name]-source[rule['masks']['IND']]).merged(),dbu)):
                queries.append(dict(id='bias_remote.external.'+name+'.'+str(n),symbol=base.reader.METALS[name],layer_id=rule['masks'][name],expected_endpoint=target,**p))
        for n,p in enumerate(external.each()):
            region=pya.Region(p);on_source=(region&pads['Metal5']).area()>0;on_landing=(region&landing).area()>0
            if case=='wire_gap' and on_source==on_landing or case!='wire_gap' and not(on_source and on_landing):raise ValueError('Exact new M5 component partition required')
            target=LANDING if case=='missing_topvia2' or not on_source else SOURCE
            queries.append(dict(id='bias_remote.external.Metal5.'+str(n),symbol=base.reader.METALS['Metal5'],layer_id=rule['masks']['Metal5'],expected_endpoint=target,**base._polygons(region,dbu)[0]))
        face_out=_landing(pin,landing,dbu);face_out['evidence']['generator_version']=REMOTE_VERSION
        result.update(status='screened_bias_access',new_polygons=generated,positive_polygons=positive,native_queries=queries,
            landing=face_out,direction=direction,stack_center_dbu=list(center),end_dbu=list(end),
            unchanged_ind_core=base._polygons(((source.get(rule['masks']['TopMetal1'],pya.Region())+source[rule['masks']['TopMetal2']])&source[rule['masks']['IND']]).merged(),dbu),
            omitted_polygons=[p for p in positive if p not in generated] if case=='missing_topvia2' else [],control_polygon=None if cut is None else base._polygons(cut,dbu),
            semantic_pin_exclusion='new TM1 plus one source-grid margin has empty intersection with every original IND:pin')
        return result
    return result


def _remote_delta(record):
    value=record.get('source_translation_dbu')
    if (record.get('schema')!=SCHEMA or record.get('version')!=REMOTE_VERSION
        or type(value) is not list or len(value)!=2 or any(type(v) is not int for v in value)
        or value[0]!=0 or value[1]<0 or value!=record['plan'].get('source_translation_dbu')):
        raise ValueError('Exact explicit remote-source translation required')
    return value


def _remote_context(record,original):
    _remote_delta(record);value=_context(record,original)
    value['bias_access'].update(version=REMOTE_VERSION,scope=REMOTE_SCOPE,
        source_translation_dbu=deepcopy(record['source_translation_dbu']),
        ancestor_evidence_scope='original unshifted prerequisite only; current coordinates require fresh native evidence')
    return value


def _remote_expectation(record,original):
    delta=_remote_delta(record);dbu=record['dbu_um'];value=_expectation(record,original)
    for device in value['primitives']['devices']:
        device['source_bbox_dbu']=[v+delta[n%2] for n,v in enumerate(device['source_bbox_dbu'])]
        for pin in device['pins']:pin['terminal']=_shift_pin(pin['terminal'],delta,dbu)
    for key in ('retained_route_queries',):value[key]=[_shift_polygon(q,delta,dbu) for q in value[key]]
    for name,queries in value['prior_queries'].items():value['prior_queries'][name]=[_shift_polygon(q,delta,dbu) for q in queries]
    value['input_landing']=_shift_pin(value['input_landing'],delta,dbu)
    value['source_translation_dbu']=deepcopy(delta)
    return value


def observe_remote_landing(landing,regions,*,source_dbu_um,native_dbu_um):
    if landing.get('evidence',{}).get('generator_version')!=REMOTE_VERSION:raise ValueError('Explicit remote-stack face version required')
    original=deepcopy(landing);original['evidence']['generator_version']=VERSION
    result=observe_landing(original,regions,source_dbu_um=source_dbu_um,native_dbu_um=native_dbu_um)
    result['source_terminal']=deepcopy(landing);return result


def _remote_comparison_view(current,record,baseline):
    """Exact rigid frame conversion for comparison only; raw saved observation stays intact."""
    delta=_remote_delta(record);dbu=record['dbu_um'];native=current['request_binding']['dbu_um']
    inv=[-v for v in delta];factor=base.source.exact._units(dbu,native);native_inv=[v*factor for v in inv]
    output=deepcopy(current);model=deepcopy(record)
    model['plan']=deepcopy(record['plan']);model['plan']['landing']=_shift_pin(record['plan']['landing'],inv,dbu)
    model['plan']['native_queries']=[_shift_polygon(q,inv,dbu) for q in record['plan']['native_queries']]
    def face(row,wanted=None):
        if wanted is not None:
            if not same(row['source_terminal'],_shift_pin(wanted,delta,dbu)):raise ValueError('Translated original face changed')
            row['source_terminal']=deepcopy(wanted)
        else:row['source_terminal']=_shift_pin(row['source_terminal'],inv,dbu)
        if 'source_polygon_dbu' in row:row['source_polygon_dbu']=_shift_native_polygon(row['source_polygon_dbu'],native_inv)
    for key,pin in output['pin_observations'].items():
        # Retained report pin metadata is bound to the independently captured
        # expected source; comparison uses exact original serialized metadata.
        wanted=baseline['pin_observations'][key].get('source_terminal')
        if wanted is None:raise ValueError('Complete original finite pin metadata required')
        face(pin,wanted)
    face(output['input_observation'],record['parent']['parent']['plan']['landing'])
    face(output['output_observation'],baseline['output_observation']['source_terminal'])
    for key,row in output['prior_emitter_landings'].items():face(row,baseline['prior_emitter_landings'][key]['source_terminal'])
    face(output['bias_observation'])
    for row in output['native_contact_regions']:row['polygons']=[_shift_native_polygon(p,native_inv) for p in row['polygons']]
    def queries(rows,wanted):
        if len(rows)!=len(wanted):raise ValueError('Complete translated query sequence required')
        for row,q in zip(rows,wanted,strict=True):
            if not same(row['query'],_shift_polygon(q,delta,dbu)):raise ValueError('Translated source query changed')
            row['query']=deepcopy(q)
            if 'polygon_dbu' in row['support']:row['support']['polygon_dbu']=_shift_native_polygon(row['support']['polygon_dbu'],native_inv)
    # New queries already live in current coordinates; calculate their inverse once.
    queries(output['route_observations'],model['plan']['native_queries'])
    queries(output['retained_route_observations'],_retained_route_queries(record))
    for name,plan in _prior_plans(record):queries(output[name],plan['native_queries'])
    return output,model


def assess_remote_native(baseline,current,record):
    try:
        view,model=_remote_comparison_view(current,record,baseline)
        result=assess_native(baseline,view,model)
    except (ValueError,KeyError,TypeError,IndexError) as error:
        result=dict(schema='metahz.rfic-stage2-bias-access-assessment/1',request_binding=deepcopy(current['request_binding']),
            baseline_request_binding=deepcopy(baseline['request_binding']),case=record.get('case'),
            expected_topology_observed=False,bias_face_same_saved_net=None,device_count=len(current['saved_inventory']['devices']),
            diagnostics=[dict(code='BIAS_ACCESS_UNESTABLISHED',detail=str(error))],**_claims())
    result.update(schema='metahz.rfic-stage2-bias-remote-assessment/2',scope=REMOTE_SCOPE,
        source_translation_dbu=deepcopy(record.get('source_translation_dbu')),
        comparison_coordinate_frame='inverse rigid source translation; native report preserved in current frame')
    return result


def _remote_output_current(root,names,witness):
    """Closed new-source publication, including normally ignored members."""
    root=Path(root).absolute();base.reader._Witness._plain(root)
    entries=list(root.iterdir())
    if {p.name for p in entries}!=set(names):raise ValueError('Exact remote output membership required')
    for path in entries:
        base.reader._Witness._plain(path)
        if not path.is_file():raise ValueError('Regular remote output members required')
        expected=first._captured_bytes(witness,path,max_bytes=128*1024**2)
        with path.open('rb') as stream:actual=stream.read(len(expected)+1)
        if actual!=expected:raise ValueError('Remote published bytes changed')


def _remote_compare_captured_top(expected,cell,raw):
    """Existing whole occurrence/mask/text equality, parsed from owned bytes."""
    import pya
    actual=pya.Layout();actual.read_bytes(raw);top=actual.cell(cell.name)
    if top is None or actual.dbu!=expected.dbu or [c.name for c in actual.top_cells()]!=[cell.name]:raise ValueError('Exact source top/grid required')
    a=list(cell.each_inst());b=list(top.each_inst())
    before={expected.cell(i.cell_index).name:i for i in a};after={actual.cell(i.cell_index).name:i for i in b}
    if len(a)!=len(before) or len(b)!=len(after) or set(before)!=set(after):raise ValueError('Exact source occurrence inventory required')
    for name,old in before.items():
        new=after[name]
        if old.cplx_trans!=new.cplx_trans or new.is_regular_array():raise ValueError('Source occurrence transform changed')
        base.source.exact._equal(base.source.exact._observed(expected,expected.cell(old.cell_index),pya.Trans()),
            base.source.exact._observed(actual,actual.cell(new.cell_index),pya.Trans()))
    base.source.exact._equal(base.source.exact._observed(expected,cell,pya.Trans()),base.source.exact._observed(actual,top,pya.Trans()))


def _remote_receipt(root,request,witness):
    receipt=base.reader._receipt(root,request)
    if not same(receipt,first._captured_yaml(witness,root/'execution.yaml')):
        raise ValueError('Stopped receipt differs from captured execution evidence')
    return receipt


class _RemoteOperation(_Operation):
    """One current C13 owner; no old biased-source assertion is inherited."""
    def check(self):
        if self._closed:raise ValueError('Remote bias operation closed')
        try:
            self._owner.check()
            for root,names in getattr(self,'_remote_publications',{}).items():_remote_output_current(root,names,self._witness)
        except BaseException:
            self._closed=True
            raise

    @_stage
    def build(self,destination,*,artifact_id,case='positive',extension_um=12.):
        record,kl,top=self._render(artifact_id=artifact_id,case=case,extension_um=extension_um)
        out=base._destination(destination,self._witness);self._claim(out,record);out.mkdir(parents=True,exist_ok=False)
        intended=first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2)
        payload=yaml_io.dumps(record,max_bytes=64*1024**2).encode('utf-8')
        (out/'intended.sp').write_bytes(intended);(out/FILE).write_bytes(payload)
        names={FILE,'intended.sp'}
        if record['plan']['status']=='screened_bias_access':top.write(str(out/GDS));names.add(GDS)
        first._capture_current_tree(self._witness,out)
        _remote_output_current(out,names,self._witness)
        if first._captured_bytes(self._witness,out/'intended.sp',max_bytes=64*1024**2)!=intended:raise ValueError('Authored original circuit changed at capture')
        if first._captured_bytes(self._witness,out/FILE,max_bytes=64*1024**2)!=payload:raise ValueError('Authored remote record changed at capture')
        if GDS in names:_remote_compare_captured_top(kl,top,first._captured_bytes(self._witness,out/GDS,max_bytes=128*1024**2))
        if not hasattr(self,'_remote_publications'):self._remote_publications={}
        self._remote_publications[out]=names
        self.check();return deepcopy(record)

    @_stage
    def prepare_native(self,root,destination,*,profile):
        record=self._verify(root)
        if record['plan']['status']!='screened_bias_access' or not same(profile,self._profile):raise ValueError('Screened remote source and exact profile required')
        base._destination(destination,self._witness)
        request=base.extraction_request.prepare(GDS,'intended.sp',input_root=root,top_cell=base.source.TOP,
            profile=profile,destination=destination,context=_remote_context(record,self._original),source_binding=record['source_binding'],
            geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',required_families=base.reader.FAMILIES)
        yaml_io.write_yaml(Path(destination)/'source-expectation.yaml',_remote_expectation(record,self._original))
        self.check();return deepcopy(request)

    @_stage
    def inspect_native(self,job_dir,root):
        record=self._verify(root);value=_inspect_remote_native(job_dir,root,record,self);self.check();return value

    def _render(self,*,artifact_id,case,extension_um):
        import pya
        self.check();identifier(artifact_id,'artifact_id');_case(case)
        first_owner=self._owner._owner._owner._owner._owner._owner
        reserved=first._reserved_artifacts(*first_owner._admitted[:3],first_owner._admitted[4],
            self._parent['parent']['parent']['parent']['parent']['parent']['source_readback_root'],self._witness)
        for cases in (self._cases,self._owner._cases,self._owner._owner._cases,self._owner._owner._owner._cases,self._owner._owner._owner._owner._cases,self._owner._owner._owner._owner._owner._cases):
            reserved|={row['artifact_id'] for row in cases}
        if artifact_id in reserved:raise ValueError('Fresh stage2-VBIAS artifact identity required')
        _,stack=base._process_inputs(self._parent['pdk_source'],self._witness);rule=remote_rules(self._parent['pdk_source'],witness=self._witness)
        kl=pya.Layout();kl.read_bytes(first._captured_bytes(self._witness,self._source/feedback.GDS,max_bytes=128*1024**2));top=kl.cell(base.source.TOP)
        if top is None or kl.dbu!=self._parent['dbu_um'] or kl.cell(REMOTE_CELL) is not None:raise ValueError('Exact cumulative input source/top/grid required')
        proposal=plan_remote(first._scene(kl,top),self._parent,stack,rule=rule,case=case,extension_um=extension_um)
        record=dict(schema=SCHEMA,version=REMOTE_VERSION,artifact_id=artifact_id,case=case,parent=deepcopy(self._parent),
            source_root=str(self._source),source_readback_root=str(self._readback),source_artifact_id=self._parent['artifact_id'],
            source_binding=deepcopy(self._parent['source_binding']),source_request_binding=deepcopy(self._positive['observation']['request_binding']),
            pdk_source=self._parent['pdk_source'],dbu_um=kl.dbu,top_cell=top.name,plan=proposal,
            expected_device_count=11,parent_transform=None,scope=REMOTE_SCOPE,source_translation_dbu=deepcopy(proposal.get('source_translation_dbu')),
            development_geometry_revision=artifact_id,canonical_project_adopted=False,ancestor_native_evidence_applies_to_current_geometry=False,**_claims())
        if proposal['status']=='screened_bias_access':
            top.transform(pya.Trans(*proposal['source_translation_dbu']))
            bounds=_matching(self._parent)['reservation_size_dbu'];box=top.bbox()
            if box.left<0 or box.bottom<0 or box.right>bounds[0] or box.top>bounds[1]:raise ValueError('Full old shapes/text/instances exceed unchanged reservation')
            cell=kl.create_cell(REMOTE_CELL)
            for shape in proposal['new_polygons']:
                _,layer,datatype=shape['layer_id'].split(':')
                for poly in base._region(shape,kl.dbu).each():cell.shapes(kl.layer(int(layer),int(datatype))).insert(poly)
            top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans()))
        self.check();return record,kl,top

    def _verify(self,root):
        root=_path(root);first._capture_current_tree(self._witness,root)
        retained=first._captured_yaml(self._witness,root/FILE,max_bytes=64*1024**2)
        if (retained.get('schema')!=SCHEMA or retained.get('version')!=REMOTE_VERSION
            or _path(retained['source_root'])!=self._source or _path(retained['source_readback_root'])!=self._readback):
            raise ValueError('Exact stage2-VBIAS source/ancestry/version required')
        record,kl,top=self._render(artifact_id=retained['artifact_id'],case=retained['case'],extension_um=retained['plan']['extension_um'])
        if not same(record,retained):raise ValueError('Current stage2-VBIAS source differs')
        if first._captured_bytes(self._witness,root/'intended.sp',max_bytes=64*1024**2)!=first._captured_bytes(self._witness,self._source/'intended.sp',max_bytes=64*1024**2):
            raise ValueError('Original eleven-device circuit changed')
        if record['plan']['status']=='screened_bias_access':_remote_compare_captured_top(kl,top,first._captured_bytes(self._witness,root/GDS,max_bytes=128*1024**2))
        elif (root/GDS).exists():raise ValueError('Blocked access cannot expose accepted geometry')
        names={FILE,'intended.sp'}|({GDS} if record['plan']['status']=='screened_bias_access' else set())
        _remote_output_current(root,names,self._witness)
        if not hasattr(self,'_remote_publications'):self._remote_publications={}
        self._remote_publications[root]=names
        self._claim(root,record);self.check();return record



@contextmanager
def _remote_operation(source_root,readback_root,*,cancelled=None):
    source=_path(source_root);readback=_path(readback_root)
    bootstrap=base.reader._Witness();bootstrap.file(source/feedback.FILE)
    initial=first._captured_yaml(bootstrap,source/feedback.FILE,max_bytes=64*1024**2)
    if initial.get('schema')!=feedback.SCHEMA or initial.get('version')!=feedback.VERSION or initial.get('case')!='positive':
        raise ValueError('Exact positive stage1-C13 parent required')
    bootstrap.current()
    with feedback._operation(initial['source_root'],initial['source_readback_root'],cancelled=cancelled) as owner:
        witness=owner._witness;bootstrap.current();witness.file(source/feedback.FILE)
        if witness.files[source/feedback.FILE]!=bootstrap.files[source/feedback.FILE]:raise ValueError('Input source changed during admission')
        operation=_RemoteOperation(owner,source,readback)
        try:yield operation;operation.check()
        finally:operation._closed=True;operation._identities.clear()


def build_remote(source_root,readback_root,destination,*,artifact_id,case='positive',extension_um=12.,cancelled=None):
    with _remote_operation(source_root,readback_root,cancelled=cancelled) as op:
        return op.build(destination,artifact_id=artifact_id,case=case,extension_um=extension_um)


@contextmanager
def _remote_record_operation(root,*,cancelled=None):
    root=_path(root);bootstrap=base.reader._Witness();bootstrap.file(root/FILE)
    record=first._captured_yaml(bootstrap,root/FILE,max_bytes=64*1024**2)
    if record.get('schema')!=SCHEMA or record.get('version')!=REMOTE_VERSION:raise ValueError('Explicit stage2-VBIAS source required')
    with _remote_operation(record['source_root'],record['source_readback_root'],cancelled=cancelled) as op:
        bootstrap.current();op._witness.file(root/FILE)
        if op._witness.files[root/FILE]!=bootstrap.files[root/FILE]:raise ValueError('Stage1-C13 source changed during admission')
        yield op;bootstrap.current();op.check()


def verify_remote(root,*,cancelled=None):
    with _remote_record_operation(root,cancelled=cancelled) as op:return op.verify(root)


def prepare_remote_native(root,destination,*,profile,cancelled=None):
    with _remote_record_operation(root,cancelled=cancelled) as op:return op.prepare_native(root,destination,profile=profile)


def inspect_remote_native(job_dir,source_root,*,cancelled=None):
    with _remote_record_operation(source_root,cancelled=cancelled) as op:return op.inspect_native(job_dir,source_root)



def _inspect_remote_native(job_dir,source_root,record,op):
    import pya
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root=_path(job_dir);source_root=_path(source_root);witness=op._witness;first._capture_current_tree(witness,root)
    if record['plan']['status']!='screened_bias_access':raise ValueError('Blocked input access cannot enter native readback')
    request=first._captured_yaml(witness,root/'request.yaml');base.extraction_request.validate_staged(request,root)
    if (request['geometry_artifact_id']!=record['artifact_id'] or request['component_id']!='pa_ch_00'
        or request['top_cell']!=base.source.TOP or request['required_families']!=base.reader.FAMILIES
        or not same(request['source_binding'],record['source_binding']) or not same(request['context'],_remote_context(record,op._original))
        or _path(request['inputs']['layout']['source_path'])!=source_root/GDS
        or _path(request['inputs']['intended']['source_path'])!=source_root/'intended.sp'):
        raise ValueError('Exact stage2-bias-access native/source binding required')
    profile=base.reader._admitted_profile(root,request)
    if not same(profile,op._profile):raise ValueError('Actual admitted profile changed')
    receipt=_remote_receipt(root,request,witness);expectation=_remote_expectation(record,op._original);expected=expectation['primitives']
    if not same(first._captured_yaml(witness,root/'source-expectation.yaml'),expectation):raise ValueError('Independent primitive/route/face oracle changed')
    result=first._captured_yaml(witness,root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(first._captured_yaml(witness,root/'extraction-plan.yaml'),exit_code=0)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']):raise ValueError('Unreduced actual source recognition required')
    raw=first._captured_json(witness,root/'native/raw-extraction.json',max_bytes=database.MAX_JSON_BYTES)
    bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    support=base.reader.inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    queries=record['plan']['native_queries']+[q for rows in expectation['prior_queries'].values() for q in rows]
    delta=_remote_delta(record);dbu=record['dbu_um']
    queries+=expectation['retained_route_queries']
    symbols=({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family']!='inductor' for p in d['pins']}
        |set(support['symbols'])|{q['symbol'] for q in queries}|{base.reader.METALS['TopMetal1'],base.reader.METALS['Metal5']})
    matching=_matching(record['parent']);landings=first.emitter.access_plans(matching['prior_routes'],positive_only=True)
    symbols|={base.reader.METALS[p['landing']['layer']] for p in landings}
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(layer['name']==symbol for layer in saved['layers'])!=1:unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Exact flat private PA native top required')
            for net in _read(circuit,'each_net'):
                polygons=database._region_polygons(_read(native,'shapes_of_net',net,layer,False),budget)
                if polygons:regions.append(dict(id=f'pa.bias_access.region.{len(regions)}',net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                    native_layer_symbol=symbol,source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=request['dbu_um'],polygons=polygons))
    pins=base.reader._pin_observations(expected,regions,native_dbu_um=request['dbu_um'],inductor_support=support)
    local=base.reader._device_local_support(expected,saved,request=request)
    current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,pin_observations=pins,
        assessment=base.reader.assess(expected,saved,pins,local),strict_raw_saved_replay=database.compare(raw,saved),
        native_contact_regions=regions,unavailable_conductor_symbols=unavailable,execution_receipt=receipt,
        source_root=str(source_root),native_root=str(root),
        bias_observation=observe_remote_landing(record['plan']['landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        input_observation=access.observe_landing(expectation['input_landing'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        output_observation=assembly.observe_output(_shift_pin(matching['plan']['external_face'],delta,dbu),regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        prior_emitter_landings={str(p['stage']):first.emitter.observe_landing(_shift_pin(p['landing'],delta,dbu),regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for p in landings},
        route_observations=first.observe_route(record['plan'],regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        retained_route_observations=first.observe_route({'native_queries':expectation['retained_route_queries']},regions,
            source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']),
        **{name:first.observe_route({'native_queries':rows},regions,source_dbu_um=expected['source_dbu_um'],native_dbu_um=request['dbu_um']) for name,rows in expectation['prior_queries'].items()})
    summary=assess_remote_native(op._positive['observation'],current,record);op.check()
    return dict(schema='metahz.rfic-stage2-bias-remote-readback/2',source=record,observation=current,summary=summary,**_claims())


