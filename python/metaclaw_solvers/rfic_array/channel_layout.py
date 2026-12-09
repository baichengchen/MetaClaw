"""Assemble unchanged process masters in the actual canonical parent frame.

This creates a real hierarchical GDS for subsequent shared-context extraction.
It adds no conductor, label, implicit connection, model or qualified port.
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import json
import math
from pathlib import Path
from uuid import uuid4

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import extraction_request, physical_design
from .extraction_reconciliation import _scene_source_path

SCHEMA='metahz.rfic-parent-process-layout/1'
LEGACY_VERSION='rfic-parent-unchanged-process-20261004-v1'
VERSION='rfic-parent-exact-dbu-process-20261004-v2'
LIMIT=64*1024**2
OBLIGATIONS=[
    'phase_output_to_amplifier_input_hard_route',
    'component_internal_signal_and_matching_routes',
    'supply_bias_and_hard_ground_routes',
    'parent_substrate_access_route_and_finite_return_partition',
    'real_control_driver_and_control_routes',
    'external_feed_pad_return_and_wave_reference_planes',
    'device_aware_parent_extraction_and_process_checks',
    'compact_access_and_external_parasitic_ownership',
]


def _read(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>LIMIT:raise ValueError('Bounded retained source file required')
    return json.loads(path.read_text(encoding='utf-8'))


def _units(value,dbu):
    if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('Finite source coordinate required')
    exact=Fraction(str(value))/Fraction(str(dbu));rounded=round(exact)
    # Only binary serialization noise, never a geometry snap.
    if abs(exact-rounded)>Fraction(1,1000000):raise ValueError('Parent placement is off the exact source DBU')
    return rounded


def _load(root,cid):
    root=Path(root).resolve(strict=True)
    candidate=_read(root/'process-geometry.json');projection=_read(root/'geometry-projection.json')
    project=_read(root/'project.json')
    expected=physical_design.geometry_projection(candidate,artifact_id=projection['artifact_id'],
        z_translation_m=projection['z_translation_m'])
    # Same narrow additive compatibility as the authoritative source importer.
    for mid,master in expected.get('masters',{}).items():
        retained=projection.get('masters',{}).get(mid)
        if isinstance(retained,dict) and 'source_devices' not in retained:master.pop('source_devices',None)
    # Repair producers append a separately computed connectivity summary to
    # their display projection. Recompute that one known augmentation rather
    # than dropping metadata or allowing the retained summary to admit itself.
    if 'routing_audit_summary' in projection:
        from . import process_routing
        expected['routing_audit_summary']=process_routing.audit_candidate(candidate,
            artifact_id=projection['artifact_id'])['summary']
    if not same(expected,projection):raise ValueError('Retained process projection differs from its source candidate')
    if (candidate['design_revision_id']!=project['revision']['design_revision_id']
            or candidate['architecture']!=project['architecture']
            or candidate['design_id']!=project['design_id']):
        raise ValueError('Process source and canonical project identity differ')
    from metaclaw_core.rfdesign.process_geometry import source_input
    if not same(candidate['source_input'],source_input(project)):
        raise ValueError('Process source parameters differ from canonical project')
    entries=[r for r in candidate['components'] if r['component_id']==cid]
    if len(entries)!=1:raise ValueError('One exact source occurrence required: '+cid)
    entry=entries[0];master=candidate['masters'][entry['master_id']]
    if (type(entry['rotation_deg']) not in (int,float) or entry['rotation_deg']!=0
            or type(entry['scale']) not in (int,float) or entry['scale']!=1 or entry.get('mirror',False) is not False
            or len(entry['translation_um'])!=2):
        raise ValueError('Reviewed parent compiler supports exact canonical translations only')
    if not entry['fits_reserved_footprint'] or candidate['fit_issues']:
        raise ValueError('Unresolved source fit/collision blocks parent assembly')
    gds=extraction_request.contained(root,master['gds_path'])
    if _scene_source_path(master['scene']['source']['path'])!=gds:
        raise ValueError('Actual source GDS and recorded scene path differ')
    check=extraction_request.verify_master_geometry(root,projection,entry['master_id'])
    return dict(root=root,candidate=candidate,projection=projection,project=project,
        entry=entry,master=master,gds=gds,source_check=check)


def _observed(layout,cell,transform):
    """Exact layer polygons and electrical text, in one explicitly transformed frame."""
    import pya
    masks={};labels=Counter()
    for index in layout.layer_indices():
        info=layout.get_info(index);key=(info.layer,info.datatype)
        iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.SRegions
        region=pya.Region(iterator).transformed(transform)
        if not region.is_empty():masks[key]=region
        iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.STexts
        for item in iterator.each():
            text=item.shape().text
            point=transform*(item.trans()*pya.Point(text.trans.disp.x,text.trans.disp.y))
            labels[(info.layer,info.datatype,text.string,point.x,point.y)]+=1
    return masks,labels


def _equal(actual,expected):
    masks,labels=actual;wanted,wanted_labels=expected
    if set(masks)!=set(wanted) or any(not (masks[k]^wanted[k]).is_empty() for k in wanted):
        raise ValueError('Parent GDS changed original transformed process polygons')
    if labels!=wanted_labels:raise ValueError('Parent GDS changed original transformed text/anchors')


def conversion_factor(source_dbu,target_dbu):
    """Only integral enlargement of database coordinates; never nearest-grid conversion."""
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (source_dbu,target_dbu)):
        raise ValueError('Finite positive source and parent DBUs required')
    ratio=Fraction(str(source_dbu))/Fraction(str(target_dbu))
    if ratio.denominator!=1 or not 1<=ratio.numerator<=1000:
        raise ValueError('Exact integral source-to-parent DBU conversion required')
    return ratio.numerator


def _scale_observed(observed,factor):
    """Independent integer polygon/text oracle, including every polygon hole."""
    import pya
    masks,labels=observed;result={}
    def point(x,y):
        x*=factor;y*=factor
        if max(abs(x),abs(y))>2147483647:raise ValueError('Exact DBU conversion exceeds signed native coordinate range')
        return pya.Point(x,y)
    for layer,region in masks.items():
        out=pya.Region()
        for polygon in region.each():
            scaled=pya.Polygon([point(p.x,p.y) for p in polygon.each_point_hull()])
            for hole in range(polygon.holes()):
                scaled.insert_hole([point(p.x,p.y) for p in polygon.each_point_hole(hole)])
            out.insert(scaled)
        result[layer]=out
    texts=Counter()
    for (l,d,t,x,y),n in labels.items():
        p=point(x,y);texts[(l,d,t,p.x,p.y)]+=n
    return result,texts


def regrid_layout_exact(layout,target_dbu):
    """Convert an in-memory source, then verify every cell against integer geometry.

    The caller retains the original file. KLayout's integer complex layout
    transform is checked against independently multiplied vertices/text anchors.
    No coordinate or hierarchy is accepted merely because the API returned.
    """
    import pya
    source_dbu=layout.dbu;factor=conversion_factor(source_dbu,target_dbu)
    expected={cell.name:_scale_observed(_observed(layout,cell,pya.Trans()),factor) for cell in layout.each_cell()}
    if factor!=1:layout.transform(pya.ICplxTrans(factor,0,False,0,0))
    layout.dbu=target_dbu
    if set(expected)!={cell.name for cell in layout.each_cell()}:raise ValueError('DBU conversion changed cell inventory')
    for cell in layout.each_cell():_equal(_observed(layout,cell,pya.Trans()),expected[cell.name])
    return {'source_dbu_um':source_dbu,'parent_dbu_um':target_dbu,'integer_coordinate_factor':factor,
        'method':'exact_integer_enlargement','all_cell_polygons_holes_and_text_anchors_preserved':True}


def _placed_ports(ports,translation,target_dbu):
    result=deepcopy(ports)
    for port in result:
        points=list(port.get('integration_path_m',[]))
        plane=port.get('reference_plane')
        if plane is not None:points.append(plane['origin_m'])
        for point in points:
            if len(point)!=3:raise ValueError('Exact full3D source port required')
            for axis in (0,1):
                units=_units(point[axis]*1e6+translation[axis],target_dbu)
                point[axis]=units*target_dbu*1e-6
    return result


def assemble(sources,destination,*,top_cell='METACLAW_PROCESS_PARENT'):
    """Create actual placed geometry from explicit component-to-retained-root inputs.

    One to sixteen complete PA/phase pairs are supported. Every source uses the
    exact same canonical project and BEOL process stack. Source labels remain
    unchanged, and are never used as evidence of cross-instance connectivity.
    """
    import pya
    if not isinstance(sources,dict) or not sources or len(sources)>32:
        raise ValueError('One to sixteen explicit PA/phase source pairs required')
    identifier(top_cell,'parent top cell')
    if len(top_cell)>32:raise ValueError('Portable GDS top name exceeds32characters')
    ids=sorted(sources);channels=set()
    for cid in ids:
        if len(cid)!=8 or cid[:6] not in ('pa_ch_','pc_ch_') or not cid[6:].isdigit() or not 0<=int(cid[6:])<16:
            raise ValueError('Canonical PA/phase occurrence identity required')
        channels.add(cid[3:])
    if set(ids)!={prefix+ch for ch in channels for prefix in ('pa_','pc_')}:
        raise ValueError('Parent requires both actual components for every selected channel')
    rows={cid:_load(sources[cid],cid) for cid in ids};first=rows[ids[0]]
    for row in rows.values():
        if not same(row['project'],first['project']):raise ValueError('Parent sources use different canonical projects')
        if not same(row['candidate']['process_stack'],first['candidate']['process_stack']):
            raise ValueError('Parent sources use different physical process stacks')
        if row['candidate']['technology_ref']!=first['candidate']['technology_ref']:
            raise ValueError('Parent sources use different process technologies')
    layouts={}
    for cid,row in rows.items():
        layout=pya.Layout();layout.read(str(row['gds']));layouts[cid]=layout
    dbus={layout.dbu for layout in layouts.values()};dbu=next(iter(dbus)) if len(dbus)==1 else .001
    # Reject nonintegral conversion before any destination/output exists.
    for layout in layouts.values():conversion_factor(layout.dbu,dbu)
    parent=pya.Layout();parent.dbu=dbu;top=parent.create_cell(top_cell);expected_masks={};expected_labels=Counter()
    occurrence=[];retained=[]
    for cid,row in rows.items():
        source=layouts[cid];master=row['master'];entry=row['entry']
        original=source.cell(master['scene']['source']['top_cell'])
        if original is None:raise ValueError('Source top cell disappeared')
        conversion=regrid_layout_exact(source,dbu)
        ports=deepcopy(master['manifest'].get('ports',[]));placed_ports=_placed_ports(ports,entry['translation_um'],dbu)
        shift=[_units(v,dbu) for v in entry['translation_um']];transform=pya.Trans(*shift)
        masks,labels=_observed(source,original,transform)
        for layer,region in masks.items():expected_masks.setdefault(layer,pya.Region()).insert(region)
        expected_labels.update(labels)
        # GDS cell names are physical occurrence IDs, never electrical net labels.
        # Prefix every original cell to prevent cross-source master collisions.
        hierarchy=[]
        for index,cell in enumerate(source.each_cell()):
            old=cell.name;new=f'{cid}__s{index:05d}'
            cell.name=new;hierarchy.append({'original_cell':old,'parent_cell':new})
        wrapper=parent.create_cell(cid);wrapper.copy_tree(original)
        top.insert(pya.CellInstArray(wrapper.cell_index(),transform))
        local_expected=_observed(source,original,pya.Trans())
        _equal(_observed(parent,wrapper,pya.Trans()),local_expected)
        retained.append((cid,local_expected))
        occurrence.append({'component_id':cid,'source_root':str(row['root']),
            'source_gds':str(row['gds']),'source_top_cell':master['scene']['source']['top_cell'],
            'source_master_id':entry['master_id'],'source_component_id':master['source_component_id'],
            'geometry_artifact_id':row['projection']['artifact_id'],'parent_cell':cid,
            'translation_dbu':shift,'translation_um':deepcopy(entry['translation_um']),
            'rotation_deg':0,'mirror':False,'scale':1,'hierarchy':hierarchy,
            'dbu_conversion':conversion,'source_ports':ports,'parent_ports':placed_ports,
            'source_geometry_check':deepcopy(row['source_check']),
            'body_contract':deepcopy(master['manifest'].get('body_contract')),
            'connectivity':'unobserved_in_parent','physical_qualified':False})
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=False)
    target=destination/'parent.gds';parent.write(str(target))
    if target.stat().st_size>256*1024**2:raise ValueError('Parent GDS exceeds retained output ceiling')
    check=pya.Layout();check.read(str(target));actual_top=check.cell(top_cell)
    if check.dbu!=dbu or actual_top is None:raise ValueError('Parent GDS top/DBU roundtrip differs')
    children=list(actual_top.each_inst())
    if len(children)!=len(ids) or sorted(check.cell(i.cell_index).name for i in children)!=ids:
        raise ValueError('Parent GDS occurrence inventory differs')
    for instance in children:
        cid=check.cell(instance.cell_index).name;wanted=next(r for r in occurrence if r['component_id']==cid)
        if instance.trans!=pya.Trans(*wanted['translation_dbu']):raise ValueError('Parent occurrence transform differs')
    _equal(_observed(check,actual_top,pya.Trans()),(expected_masks,expected_labels))
    for cid,expected in retained:_equal(_observed(check,check.cell(cid),pya.Trans()),expected)
    project=first['project'];report={'schema':SCHEMA,'generator_version':VERSION,
        'artifact_id':'parent_'+uuid4().hex,'source_binding':{
            'project_id':project['project_id'],'design_id':project['design_id'],
            'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']},
        'technology_ref':first['candidate']['technology_ref'],'process_stack':deepcopy(first['candidate']['process_stack']),
        'path':'parent.gds','top_cell':top_cell,'dbu_um':dbu,'channels':sorted(channels),'occurrences':occurrence,
        'coordinate_frame':'CANONICAL_DIE_XY_PROCESS_STACK','source_stack_replaced':False,
        'roundtrip':{'masks':'exact_integer_dbu_xor_equal','texts':'exact_text_and_transformed_anchor_multiset',
            'occurrences':'exact_identity_and_transform','per_occurrence_masks':'exact_integer_dbu_xor_equal'},
        'added_routes':[],'added_labels':[],'implicit_net_joins':False,'parent_context_closed':False,
        'parent_obligations':list(OBLIGATIONS),'native_extraction':'not_run','physical_qualified':False,
        'limitations':['Only selected process PA/phase masters; no radiator, distribution, pad or digital block inserted',
            'Exact geometry assembly is not body-domain, hard-return, LVS, DRC, parasitic or RF qualification',
            'Existing masks and labels retained; matching text never establishes parent connectivity']}
    yaml_io.write_yaml(destination/'parent-layout.yaml',report,max_bytes=LIMIT)
    (destination/'project.json').write_text(json.dumps(project,indent=2),encoding='utf-8')
    return report


def verify(parent_root):
    """Rebind an assembled output to its unchanged current source occurrences."""
    import pya
    root=Path(parent_root).resolve(strict=True)
    report=yaml_io.read_yaml(root/'parent-layout.yaml',max_bytes=LIMIT)
    if report.get('schema')!=SCHEMA or report.get('generator_version') not in (VERSION,LEGACY_VERSION):
        raise ValueError('Reviewed parent layout generator required')
    if (report.get('parent_context_closed') is not False or report.get('physical_qualified') is not False
            or report.get('implicit_net_joins') is not False or report.get('added_routes')!=[]
            or report.get('added_labels')!=[] or report.get('parent_obligations')!=OBLIGATIONS):
        raise ValueError('Unrouted parent scope cannot be promoted')
    occurrences=report['occurrences'];ids=[r['component_id'] for r in occurrences]
    if not occurrences or len(ids)>32 or len(set(ids))!=len(ids):raise ValueError('Unique bounded parent occurrences required')
    native=pya.Layout();native.read(str(extraction_request.contained(root,report['path'])))
    top=native.cell(report['top_cell'])
    if top is None or native.dbu!=report['dbu_um']:raise ValueError('Parent top/DBU changed')
    actual=list(top.each_inst())
    if len(actual)!=len(ids) or sorted(native.cell(i.cell_index).name for i in actual)!=sorted(ids):
        raise ValueError('Parent occurrence inventory changed')
    expected={};labels=Counter();rows={};project=_read(root/'project.json')
    for occurrence in occurrences:
        cid=occurrence['component_id'];row=_load(occurrence['source_root'],cid);rows[cid]=row
        if not same(row['project'],project):raise ValueError('Parent canonical project changed')
        if (str(row['gds'])!=occurrence['source_gds'] or row['projection']['artifact_id']!=occurrence['geometry_artifact_id']
                or row['entry']['master_id']!=occurrence['source_master_id']
                or not same(row['entry']['translation_um'],occurrence['translation_um'])
                or not same(row['candidate']['process_stack'],report['process_stack'])):
            raise ValueError('Parent source occurrence binding changed')
        source=pya.Layout();source.read(str(row['gds']))
        if report['generator_version']==LEGACY_VERSION:
            if source.dbu!=native.dbu:raise ValueError('Legacy parent/source DBU changed')
        else:
            conversion=regrid_layout_exact(source,native.dbu)
            ports=row['master']['manifest'].get('ports',[])
            if (conversion!=occurrence.get('dbu_conversion') or not same(ports,occurrence.get('source_ports'))
                    or not same(_placed_ports(ports,row['entry']['translation_um'],native.dbu),occurrence.get('parent_ports'))):
                raise ValueError('Exact DBU conversion or source full3D ports changed')
        cell=source.cell(row['master']['scene']['source']['top_cell'])
        shift=[_units(v,source.dbu) for v in row['entry']['translation_um']];transform=pya.Trans(*shift)
        if shift!=occurrence['translation_dbu']:raise ValueError('Parent transform record changed')
        instance=next(i for i in actual if native.cell(i.cell_index).name==cid)
        if instance.trans!=transform:raise ValueError('Parent actual transform changed')
        masks,texts=_observed(source,cell,transform);labels.update(texts)
        for layer,region in masks.items():expected.setdefault(layer,pya.Region()).insert(region)
        _equal(_observed(native,native.cell(cid),pya.Trans()),_observed(source,cell,pya.Trans()))
    binding={'project_id':project['project_id'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture']}
    if report['source_binding']!=binding:raise ValueError('Parent canonical binding differs')
    _equal(_observed(native,top,pya.Trans()),(expected,labels))
    return report,rows


def _wrapper(top,physical):
    identifier(top,'parent top cell');interstage='net_ch_00_pc_out'
    if sum(n['id']==interstage and n['role']=='phase-cell output to amplifier input'
            for n in physical['nets'])!=1:
        raise ValueError('Canonical interstage connection identity missing or ambiguous')
    return ('\n* Intended connectivity only: physical parent routes and finite return remain unresolved.\n'
        f'.SUBCKT {top} RF_IN RF_OUT VCC VBIAS SEL SEL_N GND SUBSTRATE\n'
        f'XPC RF_IN {interstage} SEL SEL_N GND SUBSTRATE pc_ch_00\n'
        f'XPA {interstage} RF_OUT VCC VBIAS GND SUBSTRATE pa_ch_00\n'
        f'.ENDS {top}\n')


def prepare_native(parent_root,capsule_root,*,profile,destination,pdk_source):
    """Prepare recognition-only current channel00 parent extraction, never dispatch.

    The wrapper describes the existing canonical interstage intent. All missing
    hard routes remain obligations; reference SPICE cannot fabricate observations.
    """
    from . import extraction_backend,physical_components,whitebox_sources
    from metaclaw_core.rfdesign.whitebox import compile_whitebox
    root=Path(parent_root).resolve(strict=True);report,rows=verify(root)
    if set(rows)!={'pa_ch_00','pc_ch_00'}:raise ValueError('Reviewed parent native preparation is channel00 only')
    manifest,project,projection,compiled=extraction_request.load_capsule(capsule_root)
    if manifest['channel_id']!='ch_00' or not same(manifest['source_binding'],report['source_binding']):
        raise ValueError('Parent intended capsule differs from actual canonical source')
    contract=physical_components.common_body_contract(pdk_source)
    if rows['pc_ch_00']['master']['manifest'].get('body_contract')!=contract:
        raise ValueError('Current explicit common-body contract required')
    cells={cell['component_id']:cell for cell in compiled['components']};texts=[]
    for cid in ('pc_ch_00','pa_ch_00'):
        row=rows[cid]
        if not same(row['project'],project):raise ValueError('Intended circuit canonical parameters differ')
        sources=whitebox_sources.build_sources(project,pdk_source=pdk_source,component_ids=[cid],
            layout_projection=row['projection'],recipe_variant='process_common_substrate')
        whitebox_sources.validate_source_agreement(project,sources,pdk_source=pdk_source)
        regenerated=compile_whitebox(project,**sources,layout_projection=row['projection'])['components'][0]
        if regenerated['circuit_text']!=cells[cid]['circuit_text']:
            raise ValueError('Current physical occurrence and unchanged intended circuit differ')
        texts.append(cells[cid]['circuit_text'])
    from metaclaw_core.rfdesign.project import generate_physical
    top=report['top_cell'];wrapper=_wrapper(top,generate_physical(project))
    intended=root/'intended-parent.cir'
    with intended.open('x',encoding='ascii',newline='\n') as stream:stream.write('\n'.join(texts)+wrapper)
    request=extraction_request.prepare(report['path'],intended.name,input_root=root,
        top_cell=top,profile=profile,destination=destination,source_binding=report['source_binding'],
        geometry_artifact_id=report['artifact_id'],component_id='ch_00',
        required_families=['rfnmos','rhigh','npn13G2','cap_cmim','inductor'],
        context={'mode':'component_local_with_parent_obligations',
            'parent_obligations':list(OBLIGATIONS),'scope':'Actual two-component placed parent; hard routing remains incomplete',
            'parent_layout_manifest':str(root/'parent-layout.yaml'),
            'source_occurrences':deepcopy(report['occurrences']),
            'intended_reference_role':'Existing current source subcircuits plus canonical interstage intent; no physical or model qualification'})
    return extraction_backend.prepare(request,destination,profile=profile)
