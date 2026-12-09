"""Portable source view and structural readback for the private ten-leaf PA.

No generation, extractor dispatch, RF solve or project adoption occurs here.
Native database reads belong inside the existing campaign's software worker.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign.records import same
from . import amplifier_two_stage_layout as source
from . import extraction_request, extraction_backend
from . import extraction_database as database
from .extraction_queries import _read
from .extraction_reconciliation import observe_anchor, observe_inductor_port, _admitted_profile, METALS, inductor_port_support

SCHEMA='metahz.rfdesign-two-ce-physical-development/1'
NATIVE_SCHEMA='metahz.rfic-two-ce-primitive-readback/1'
FAMILIES=['cap_cmim','inductor','npn13G2','rhigh']
VERIFICATION=dict(mode='author_time_source_and_geometry_checked',raw_members='reference_only',offline_native_authentication=False)
MATCHING_PROJECTION_VERSION='selected-eleven-primitive-routed-source-20261005-v1'
ROLES={'npn13G3':{'C':'C','B':'B','E':'E'},'CQ1':{'PLUS':'mim_top','MINUS':'mim_btm'},
       'C13':{'PLUS':'mim_top','MINUS':'mim_btm'},'R1':{'PLUS0':'rhigh_1','MINUS0':'rhigh_2'},
       'LQ1':{'LA':'inductor_1','LB':'inductor_2'}}
ALL_ROLES={'npn13G2':['C','B','E','S'],'cap_cmim':['mim_top','mim_btm'],
           'rhigh':['rhigh_1','rhigh_2','rhigh_sub'],'inductor':['inductor_1','inductor_2','inductor_sub']}
CONTROL='omit_interstage_capacitor'
ASSOCIATION_POLICY='saved-role-locality-and-source-finite-pin-or-semantic-port/2'


class _Witness:
    """Bounded operation-local exact bytes; never a persistent acceptance cache."""
    def __init__(self):self.files={};self.trees={};self.size=0

    @staticmethod
    def _plain(path):
        if path.is_symlink() or getattr(path.stat(),'st_file_attributes',0)&0x400:
            raise ValueError('Reparse/symlink evidence is not admitted')

    def file(self,path):
        path=Path(path).absolute();self._plain(path)
        if path in self.files:return
        size=path.stat().st_size
        if not path.is_file() or size>128*1024**2 or self.size+size>512*1024**2:
            raise ValueError('Operation-local evidence byte bound exceeded')
        data=path.read_bytes()
        if len(data)!=size:raise ValueError('Evidence changed during capture')
        self.files[path]=data;self.size+=size

    def tree(self,path):
        path=Path(path).absolute();self._plain(path)
        entries=list(path.rglob('*'))
        if len(entries)>20000:raise ValueError('Evidence tree exceeds file bound')
        for entry in entries:self._plain(entry)
        files={entry for entry in entries if entry.is_file()}
        self.trees[path]=files
        for entry in sorted(files):self.file(entry)

    def current(self):
        for root,files in self.trees.items():
            entries=list(root.rglob('*'))
            for entry in entries:self._plain(entry)
            if {entry for entry in entries if entry.is_file()}!=files:
                raise ValueError('Evidence tree changed during readback')
        for path,data in self.files.items():
            self._plain(path)
            if not path.is_file() or path.read_bytes()!=data:
                raise ValueError('Evidence bytes changed during readback')


def _readback_witness(root,development,*,witness=None):
    witness=_Witness() if witness is None else witness
    witness.current();witness.tree(development);witness.tree(root)
    record=json.loads((development/'physical.json').read_text(encoding='utf-8'))
    baseline=Path(record['baseline_directory']);witness.tree(baseline)
    witness.tree(Path(record['source_geometry_root']))
    witness.file(source.scene_io.ASSETS/'SG13G2.xml')
    diagnostic=yaml_io.read_yaml(baseline/'source_diagnostic/request.yaml')
    for item in diagnostic['snapshots']:witness.file(item['original'])
    witness.file(diagnostic['command'][0])
    plan=yaml_io.read_yaml(root/'extraction-plan.yaml',max_bytes=database.MAX_JSON_BYTES)
    profile=plan['profile'];seen=set()
    while True:
        path=Path(profile['profile_root']).absolute()
        if path in seen:raise ValueError('Cyclic profile provenance')
        seen.add(path);witness.tree(path);witness.file(profile['executable'])
        for item in profile['files']:witness.file(Path(profile['source_root'])/item['path'])
        if 'family_semantics_parent' not in profile:break
        profile=yaml_io.read_yaml(path/profile['family_semantics_parent']['record'])
    request=yaml_io.read_yaml(root/'request.yaml')
    if 'control' in request['context']:
        witness.tree(Path(request['inputs']['layout']['source_path']).parent)
    witness.current()
    return witness


def _control_record(record):
    return dict(schema='metahz.two-ce-physical-control/1',control=CONTROL,
        source_artifact_id=record['artifact_id'],artifact_id=record['artifact_id']+'.omit_c_int',
        removed_occurrence_id='XC_INT',source_binding=deepcopy(record['source_binding']),
        source_topology_unchanged=True,expected_native_count=9,
        expected_failure='Missing XC_INT physical device; all other nine source occurrences must remain',
        physical_qualified=False,rf_qualified=False,adopted=False)


def prepare_control(development_root,destination):
    """One independent whole-occurrence omission, with unchanged circuit intent."""
    import pya
    original=Path(development_root).resolve(strict=True);record=source.verify(original)
    if record['status']!='placed_unrouted':raise ValueError('Placed source required for negative control')
    out=Path(destination).resolve();out.mkdir(parents=True,exist_ok=False)
    layout=pya.Layout();layout.read(str(original/'two-stage.gds'));top=layout.cell(source.TOP)
    target=[i for i in top.each_inst() if layout.cell(i.cell_index).name=='XC_INT']
    if len(target)!=1:raise ValueError('Exact original XC_INT occurrence required')
    target[0].delete();layout.write(str(out/'control.gds'))
    (out/'intended.sp').write_bytes((original/'intended.sp').read_bytes())
    yaml_io.write_yaml(out/'control.yaml',_control_record(record))
    verify_control(original,out,record=record)
    return _control_record(record)


def verify_control(development_root,control_root,*,record=None):
    import pya
    original=Path(development_root).resolve(strict=True);root=Path(control_root).resolve(strict=True)
    record=source.verify(original) if record is None else record
    wanted=_control_record(record)
    if not same(yaml_io.read_yaml(root/'control.yaml'),wanted) or (root/'intended.sp').read_bytes()!=(original/'intended.sp').read_bytes():
        raise ValueError('Independent control identity or full source circuit intent changed')
    expected_layout=pya.Layout();expected_layout.read(str(original/'two-stage.gds'))
    top=expected_layout.cell(source.TOP)
    removed=[i for i in top.each_inst() if expected_layout.cell(i.cell_index).name=='XC_INT']
    if len(removed)!=1:raise ValueError('One exact source interstage occurrence required')
    removed[0].delete()
    actual=pya.Layout();actual.read(str(root/'control.gds'));candidate=actual.cell(source.TOP)
    if candidate is None or actual.dbu!=record['dbu_um']:raise ValueError('Control top/source grid changed')
    source.exact._equal(source.exact._observed(actual,candidate,pya.Trans()),source.exact._observed(expected_layout,top,pya.Trans()))
    instances=list(candidate.each_inst());expected_ids=set(source.ROSTER)-{'XC_INT'}
    if len(instances)!=9 or {actual.cell(i.cell_index).name for i in instances}!=expected_ids:
        raise ValueError('Only the interstage capacitor occurrence may be omitted')
    for instance in instances:
        identity=actual.cell(instance.cell_index).name
        original_instance=next(i for i in top.each_inst() if expected_layout.cell(i.cell_index).name==identity)
        if instance.cplx_trans!=original_instance.cplx_trans or instance.is_regular_array():raise ValueError('Remaining control transform changed')
        source.exact._equal(source.exact._observed(actual,actual.cell(instance.cell_index),pya.Trans()),
            source.exact._observed(expected_layout,expected_layout.cell(original_instance.cell_index),pya.Trans()))
    return wanted


def _grid(value,dbu):return source.exact._units(value,dbu)


def projection(root):
    """Deduplicate exact source masters; author checks are not offline authentication."""
    import pya
    root=Path(root).resolve(strict=True);record=source.verify(root)
    if record['status']!='placed_unrouted':raise ValueError('Placed private development required')
    layout=pya.Layout();layout.read(str(root/record['gds_path']));masters={};used=set()
    pins=record['terminals'];by_source={}
    for row in record['occurrences']:by_source.setdefault(row['source_cell'],row)
    for name,row in by_source.items():
        cell=layout.cell(row['id']);polygons=[];texts=[]
        for index in sorted(layout.layer_indices(),key=lambda i:(layout.get_info(i).layer,layout.get_info(i).datatype)):
            info=layout.get_info(index);iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.SRegions
            for polygon in pya.Region(iterator).each():
                polygons.append(dict(id=name+'/mask/'+str(len(polygons)),layer=info.layer,datatype=info.datatype,
                    hull_dbu=[[p.x,p.y] for p in polygon.each_point_hull()],
                    holes_dbu=[[[p.x,p.y] for p in polygon.each_point_hole(h)] for h in range(polygon.holes())]))
                used.add((info.layer,info.datatype))
            iterator=cell.begin_shapes_rec(index);iterator.shape_flags=pya.Shapes.STexts
            for item in iterator.each():
                text=item.shape().text;point=item.trans()*pya.Point(text.trans.disp.x,text.trans.disp.y)
                texts.append(dict(layer=info.layer,datatype=info.datatype,text=text.string,point_dbu=[point.x,point.y]))
                used.add((info.layer,info.datatype))
        local=[]
        for pin in pins:
            if pin['device_id']!='pa_ch_00.'+row['id']:continue
            local.append(dict(terminal=pin['terminal'],layer=pin['layer'],gds_layer=pin['gds_layer'],datatype=pin['datatype'],
                polygon_dbu=[[_grid(p[i],layout.dbu)-row['translation_dbu'][i] for i in (0,1)] for p in pin['polygon_um']]))
            used.add((pin['gds_layer'],pin['datatype']))
        masters[name]=dict(id=name,source_parameters=deepcopy(row['source_parameters']),polygons=polygons,texts=texts,pins=local)
    occurrences=[]
    for row in record['occurrences']:
        occurrences.append(dict(id=row['id'],master_id=row['source_cell'],translation_dbu=deepcopy(row['translation_dbu']),
            source_leaf=deepcopy(row['source_leaf']),ownership=row['ownership'],
            connections={p['terminal']:p['circuit_binding']['net'] for p in pins if p['device_id']=='pa_ch_00.'+row['id']}))
    layers=[]
    for layer,datatype in sorted(used):
        exact=[r for r in record['process_stack']['layers'] if r['gds_layer']==layer and r['datatype']==datatype]
        if exact:layers.extend(dict(layer=layer,datatype=datatype,name=r['name'],role=r['role']) for r in exact)
        else:layers.append(dict(layer=layer,datatype=datatype,name=f'GDS {layer}/{datatype}',role='source_mask_unmapped'))
    points=[]
    for occurrence in occurrences:
        master=masters[occurrence['master_id']];offset=occurrence['translation_dbu']
        rows=[p for poly in master['polygons'] for ring in [poly['hull_dbu'],*poly['holes_dbu']] for p in ring]
        rows.extend(t['point_dbu'] for t in master['texts']);rows.extend(p for pin in master['pins'] for p in pin['polygon_dbu'])
        points.extend([[p[i]+offset[i] for i in (0,1)] for p in rows])
    result=dict(schema=SCHEMA,version=record['version'],artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),
        source_geometry_artifact_id=record['source_geometry_artifact_id'],
        baseline_execution_id=record['source_report']['execution_receipt']['ledger_receipt']['id'],
        baseline_topology=deepcopy(record['topology']),status=record['status'],coordinate_frame='TWO_CE_BLOCK_LOCAL_DBU',
        dbu_um=layout.dbu,bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        reservation_bounds_um=deepcopy(record['reservation_bounds_um']),parent_transform=None,masters=masters,occurrences=occurrences,
        source_layers=layers,unimplemented_fixture_leaves=deepcopy(record['unimplemented_fixture_leaves']),
        unresolved_body_terminals=deepcopy(record['unresolved_body_terminals']),placement_policy=deepcopy(record['placement_policy']),
        verification=deepcopy(VERIFICATION),limitations=deepcopy(record['limitations']),physical_qualified=False,rf_qualified=False,adopted=False)
    if len(json.dumps(result,allow_nan=False).encode('utf-8'))>16*1024**2:raise ValueError('Complete projection exceeds portable byte limit')
    return result


def _portable_cell(layout,cell,name):
    """Complete local masks/texts, preserving polygon holes and text multiplicity."""
    import pya
    masks,labels=source.exact._observed(layout,cell,pya.Trans());polygons=[];texts=[]
    for (layer,datatype),region in sorted(masks.items()):
        for polygon in region.each():
            polygons.append(dict(id=name+'/mask/'+str(len(polygons)),layer=layer,datatype=datatype,
                hull_dbu=[[p.x,p.y] for p in polygon.each_point_hull()],
                holes_dbu=[[[p.x,p.y] for p in polygon.each_point_hole(h)] for h in range(polygon.holes())]))
    for (layer,datatype,text,x,y),count in sorted(labels.items()):
        texts.extend(dict(layer=layer,datatype=datatype,text=text,point_dbu=[x,y]) for _ in range(count))
    return polygons,texts


def _matching_projection_current(root,record,original,witness):
    """Private operation context only; caller must first freshly run matching._verify."""
    import pya
    from collections import Counter
    from . import amplifier_matching_layout as matching
    witness.current()
    if (record['version']!=matching.FINITE_COLLECTOR_VERSION or record['status']!='screened_selected_matching'
        or record['omit_via1'] is not False or record['prior_routes']['schema']!=matching.emitter.PAIR_SCHEMA):
        raise ValueError('Exact positive cumulative selected matching source required')
    prior=record['prior_routes'];matching.base.positive_routes(prior['prior_base_route'])
    plans=matching.emitter.access_plans(prior,positive_only=True)
    kl=pya.Layout();kl.read(str(root/matching.GDS));top=kl.cell(source.TOP)
    if top is None or kl.dbu!=.005:raise ValueError('Exact matching source top/grid required')
    current=record['current_primitives'];rows=deepcopy(current['occurrences']);pins=deepcopy(current['terminals'])
    placed=record['capacitor'];move=placed['placement']
    if move['rotation_deg']!=0:raise ValueError('Only reviewed untranslated-axis output placement supported')
    leaf=next(l for l in record['topology']['leaves'] if l['id']=='XS2_C12')
    rows.append(dict(id='XS2_C12',source_cell='C12',translation_dbu=deepcopy(move['translation_dbu']),
        source_parameters=deepcopy(placed['actual_source']['actual_pcell_parameters']),source_leaf=deepcopy(leaf),ownership='compact_model'))
    pins+=deepcopy(placed['terminals'])
    routes=[(matching.base.CELL,'base',prior['prior_base_route']['plan']['new_polygons']),
        (matching.emitter.CELL,'emitter',prior['plan']['new_polygons']),
        (matching.assembly.CELL,'output',record['plan']['new_polygons'])]
    instances=list(top.each_inst());by_name={kl.cell(i.cell_index).name:i for i in instances}
    if len(instances)!=14 or len(by_name)!=14 or set(by_name)!={r['id'] for r in rows}|{r[0] for r in routes}:
        raise ValueError('Exact eleven primitives and three owned routing cells required')
    masters={};occurrences=[];interconnect=[];reconstructed={};labels=Counter()
    def include(cell,offset):
        masks,words=source.exact._observed(kl,cell,pya.Trans(0,False,*offset))
        for key,region in masks.items():reconstructed[key]=reconstructed.get(key,pya.Region())+region
        labels.update(words)
    def checked_instance(name,offset):
        instance=by_name[name]
        if instance.is_regular_array() or instance.cplx_trans!=pya.ICplxTrans(pya.Trans(0,False,*offset)):
            raise ValueError('Matching projection occurrence transform changed')
        return kl.cell(instance.cell_index)
    for row in rows:
        name=row['source_cell'];offset=row['translation_dbu'];cell=checked_instance(row['id'],offset)
        polygons,texts=_portable_cell(kl,cell,name);local=[]
        for pin in pins:
            if pin['device_id']=='pa_ch_00.'+row['id']:
                local.append(dict(terminal=pin['terminal'],layer=pin['layer'],gds_layer=pin['gds_layer'],datatype=pin['datatype'],
                    polygon_dbu=[[_grid(p[i],kl.dbu)-offset[i] for i in (0,1)] for p in pin['polygon_um']]))
        master=dict(id=name,source_parameters=deepcopy(row['source_parameters']),polygons=polygons,texts=texts,pins=local)
        if name in masters and not same(masters[name],master):raise ValueError('Shared primitive source masters differ')
        masters[name]=master
        occurrences.append(dict(id=row['id'],master_id=name,translation_dbu=deepcopy(offset),source_leaf=deepcopy(row['source_leaf']),
            ownership=row['ownership'],connections={p['terminal']:p['circuit_binding']['net'] for p in pins if p['device_id']=='pa_ch_00.'+row['id']}))
        include(cell,offset)
    for name,kind,planned in routes:
        cell=checked_instance(name,[0,0]);actual,words=source.exact._observed(kl,cell,pya.Trans());expected={}
        for polygon in planned:
            _,layer,datatype=polygon['layer_id'].split(':');key=(int(layer),int(datatype))
            expected[key]=expected.get(key,pya.Region())+matching.base._region(polygon,kl.dbu)
        source.exact._equal((actual,words),(expected,Counter()))
        polygons,texts=_portable_cell(kl,cell,name)
        interconnect.append(dict(id=name,source_kind=kind,polygons=polygons,texts=texts))
        include(cell,[0,0])
    source.exact._equal(source.exact._observed(kl,top,pya.Trans()),(reconstructed,labels))
    access=[]
    for pin in [*[p['landing'] for p in plans],record['plan']['external_face']]:
        access.append(dict(id=pin['id'],layer=pin['layer'],gds_layer=pin['gds_layer'],datatype=pin['datatype'],
            polygon_dbu=[[_grid(v,kl.dbu) for v in p] for p in pin['polygon_um']],net=pin['circuit_binding']['net'],is_wave_port=False))
    points=[];used=set()
    def geometry_points(polygons,texts,offset):
        for polygon in polygons:
            used.add((polygon['layer'],polygon['datatype']))
            points.extend([[p[i]+offset[i] for i in (0,1)] for ring in [polygon['hull_dbu'],*polygon['holes_dbu']] for p in ring])
        for text in texts:
            used.add((text['layer'],text['datatype']));points.append([text['point_dbu'][i]+offset[i] for i in (0,1)])
    for occurrence in occurrences:
        master=masters[occurrence['master_id']];offset=occurrence['translation_dbu'];geometry_points(master['polygons'],master['texts'],offset)
        for pin in master['pins']:
            used.add((pin['gds_layer'],pin['datatype']));points.extend([[p[i]+offset[i] for i in (0,1)] for p in pin['polygon_dbu']])
    for route in interconnect:geometry_points(route['polygons'],route['texts'],[0,0])
    for pin in access:used.add((pin['gds_layer'],pin['datatype']));points+=pin['polygon_dbu']
    layers=[]
    for layer,datatype in sorted(used):
        known=[l for l in original['process_stack']['layers'] if l['gds_layer']==layer and l['datatype']==datatype]
        layers.extend([dict(layer=layer,datatype=datatype,name=l['name'],role=l['role']) for l in known]
            or [dict(layer=layer,datatype=datatype,name=f'GDS {layer}/{datatype}',role='source_mask_unmapped')])
    result=dict(schema=SCHEMA,version=MATCHING_PROJECTION_VERSION,artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),
        source_geometry_artifact_id=original['source_geometry_artifact_id'],baseline_execution_id=original['source_report']['execution_receipt']['ledger_receipt']['id'],
        baseline_topology=deepcopy(original['topology']),ancestor_development_artifact_id=original['artifact_id'],
        selected_candidate_id=record['selected_request']['development_artifact_id'],selected_execution_id=record['selected_execution_receipt']['ledger_receipt']['id'],
        source_leaves=deepcopy(record['topology']['leaves']),status='screened_selected_matching',coordinate_frame='TWO_CE_BLOCK_LOCAL_DBU',dbu_um=kl.dbu,
        bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        reservation_bounds_um=deepcopy(record['reservation_bounds_um']),parent_transform=None,masters=masters,occurrences=occurrences,
        source_layers=layers,interconnect=interconnect,access_terminals=access,
        unimplemented_fixture_leaves=deepcopy(record['unimplemented_fixture_leaves']),unresolved_body_terminals=deepcopy(original['unresolved_body_terminals']),
        placement_policy=deepcopy(original['placement_policy']),verification=deepcopy(VERIFICATION),physical_qualified=False,rf_qualified=False,adopted=False,
        limitations=['Complete verified source masks and source intent only; no matching native evidence is attached',
            'Base, emitter and output routes are source geometry; supply, return and substrate obligations remain',
            'Selected circuit samples were not extracted from this layout; no RF qualification or die placement'])
    witness.current();return result


def matching_projection(root):
    from . import amplifier_matching_layout as matching
    root=Path(root).resolve(strict=True);record,original,_,witness=matching._verify(root)
    return _matching_projection_current(root,record,original,witness)


def _first_interstage_projection_current(root,record,original,witness,parent):
    """One freshly admitted operation; no caller-supplied serialized authority."""
    import pya
    from collections import Counter
    from metaclaw_core.rfdesign import circuit_diagnostic as contract
    from . import amplifier_interstage_route as route,amplifier_matching_layout as matching
    root=Path(root).resolve(strict=True);witness.current()
    if (record['schema']!=route.SCHEMA or record['version']!=route.VERSION or record['case']!='positive'
        or record['plan']['status']!='screened_first_interstage_access' or record['plan']['omitted_polygon'] is not None
        or record['expected_device_count']!=11 or record['parent_transform'] is not None
        or any(record[k] is not False for k in ('physical_qualified','rf_qualified','adopted','full_lvs','body_access_qualified',
            'second_interstage_leg_connected','external_supply_connected','external_return_connected'))):
        raise ValueError('Exact positive unqualified first-interstage source required')
    parent_root=Path(record['source_root']).resolve(strict=True)
    projected=_matching_projection_current(parent_root,record['parent'],original,witness)
    if not same(projected,parent) or record['source_artifact_id']!=parent['artifact_id']:
        raise ValueError('First interstage must preserve the exact retained matching source projection')
    baseline=pya.Layout();baseline.read(str(parent_root/matching.GDS));old_top=baseline.cell(source.TOP)
    layout=pya.Layout();layout.read(str(root/route.GDS));top=layout.cell(source.TOP)
    if old_top is None or top is None or layout.dbu!=baseline.dbu or layout.dbu!=parent['dbu_um']:
        raise ValueError('Exact first-interstage parent grid/top required')
    old_instances=list(old_top.each_inst());instances=list(top.each_inst())
    old={baseline.cell(i.cell_index).name:i for i in old_instances};current={layout.cell(i.cell_index).name:i for i in instances}
    if (len(old)!=14 or len(old_instances)!=14 or len(instances)!=15 or len(current)!=15
        or set(current)!=set(old)|{route.CELL}):
        raise ValueError('First interstage requires unchanged fourteen parent occurrences and one new route')
    for name,prior in old.items():
        item=current[name]
        if item.is_regular_array() or item.cplx_trans!=prior.cplx_trans:
            raise ValueError('First interstage changed a retained occurrence transform')
        source.exact._equal(source.exact._observed(layout,layout.cell(item.cell_index),pya.Trans()),
            source.exact._observed(baseline,baseline.cell(prior.cell_index),pya.Trans()))
    item=current[route.CELL]
    if item.is_regular_array() or item.cplx_trans!=pya.ICplxTrans(pya.Trans()):
        raise ValueError('First interstage route must remain in the exact source-local frame')
    cell=layout.cell(item.cell_index);expected={}
    for polygon in record['plan']['new_polygons']:
        _,layer,datatype=polygon['layer_id'].split(':');key=(int(layer),int(datatype))
        expected[key]=expected.get(key,pya.Region())+route.base._region(polygon,layout.dbu)
    source.exact._equal(source.exact._observed(layout,cell,pya.Trans()),(expected,Counter()))
    old_masks,labels=source.exact._observed(baseline,old_top,pya.Trans())
    combined={key:region.dup() for key,region in old_masks.items()}
    for key,region in expected.items():combined[key]=combined.get(key,pya.Region())+region
    source.exact._equal(source.exact._observed(layout,top,pya.Trans()),(combined,labels))
    polygons,texts=_portable_cell(layout,cell,route.CELL)
    points=[[parent['bounds_dbu'][0],parent['bounds_dbu'][1]],[parent['bounds_dbu'][2],parent['bounds_dbu'][3]]]
    for polygon in polygons:points.extend(p for ring in [polygon['hull_dbu'],*polygon['holes_dbu']] for p in ring)
    value=dict(version=contract.FIRST_INTERSTAGE_VERSION,artifact_id=record['artifact_id'],parent_artifact_id=parent['artifact_id'],
        source_binding=deepcopy(record['source_binding']),parent_native_binding=deepcopy(record['source_request_binding']),
        terminal_ids=deepcopy(record['plan']['terminal_ids']),route=dict(id=route.CELL,source_kind='first_interstage',polygons=polygons,texts=texts),
        source_layers=deepcopy(parent['source_layers']),bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame=parent['coordinate_frame'],parent_transform=None,verification=deepcopy(VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,second_interstage_leg_connected=False)
    witness.current();return value


def context(record):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=[
        'development_topology_not_canonical_adoption','all_new_signal_bias_return_routes_absent',
        'unimplemented_circuit_fixture_leaves','body_access_and_domains_unqualified','parent_placement_unresolved'],
        development=dict(schema=record['schema'],version=record['version'],artifact_id=record['artifact_id'],
            baseline_execution_id=record['source_report']['execution_receipt']['ledger_receipt']['id'],
            topology=deepcopy(record['topology']),canonical_project_adopted=False,parent_transform=None),
        scope='Ten source primitive occurrences only; independent full schematic is intent, not an LVS-equivalent physical netlist')


def expected(record):
    """Independent source recipe oracle; never reads observed native values."""
    rows=[]
    for occurrence in record['occurrences']:
        name=occurrence['source_cell'];p=occurrence['source_parameters'];identity=occurrence['id']
        um=lambda key:float(source._si(p[key])*10**6)
        if name=='npn13G3':family='npn13G2';params=dict(we=(um('we'),'um'),le=(um('le'),'um'),Nx=(float(source._si(p['Nx'])),'1'),m=(1.,'1'))
        elif name in ('CQ1','C13'):family='cap_cmim';params=dict(w=(um('w'),'um'),l=(um('l'),'um'),m=(1.,'1'))
        elif name=='R1':
            if float(source._si(p['b']))!=0:raise ValueError('Only the retained straight rhigh native recipe is reviewed')
            # Existing channel fixture authority: straight resistor has no
            # extracted inter-leg ps, even though the PCell default is .18um.
            family='rhigh';params=dict(w=(um('w'),'um'),l=(um('l'),'um'),b=(0.,'1'),ps=(0.,'um'),m=(1.,'1'))
        else:
            family='inductor';params=dict(w=(um('w'),'um'),s=(um('s'),'um'),d=(um('d'),'um'),nr_r=(float(source._si(p['nr_r'])),'1'))
        offset=occurrence['translation_dbu'];b=occurrence['source_bbox_dbu'];box=[b[i]+offset[i%2] for i in range(4)]
        pins=[dict(terminal=deepcopy(t),native_role=ROLES[name][t['terminal']]) for t in record['terminals'] if t['device_id']=='pa_ch_00.'+identity]
        rows.append(dict(id=identity,family=family,parameters={k:dict(value=v,unit=u) for k,(v,u) in params.items()},
            all_roles=ALL_ROLES[family],source_bbox_dbu=box,pins=pins,interchangeable_ends=family in ('rhigh','inductor')))
    return dict(artifact_id=record['artifact_id'],source_binding=deepcopy(record['source_binding']),source_dbu_um=record['dbu_um'],
        expected_device_count=10,devices=rows,physical_qualified=False,body_access_qualified=False,rf_qualified=False)


def prepare(root,request_destination,*,profile,control_root=None):
    root=Path(root).resolve(strict=True);record=source.verify(root)
    if record['status']!='placed_unrouted':raise ValueError('Blocked placement cannot enter native preparation')
    oracle=expected(record);ctx=context(record);artifact=record['artifact_id'];input_root=root;gds=record['gds_path']
    if control_root is not None:
        input_root=Path(control_root).resolve(strict=True);control=verify_control(root,input_root,record=record)
        ctx['control']=control;artifact=control['artifact_id'];gds='control.gds'
    request=extraction_request.prepare(gds,'intended.sp',input_root=input_root,top_cell=source.TOP,profile=profile,
        destination=request_destination,context=ctx,source_binding=record['source_binding'],
        geometry_artifact_id=artifact,component_id='pa_ch_00',required_families=FAMILIES)
    yaml_io.write_yaml(Path(request_destination)/'source-expectation.yaml',oracle)
    return request


def _parameters(device,wanted):
    values=device.get('parameters',[])
    if len({p.get('name') for p in values})!=len(values):return False
    lookup={p['name']:p for p in values}
    extras={'A':'um^2','P':'um'} if device.get('family')=='cap_cmim' else {}
    if not set(lookup)<=set(wanted)|set(extras):return False
    if any(type(p.get('value')) not in (int,float) or not math.isfinite(p['value']) for p in values):return False
    if any(lookup[k].get('unit')!=unit for k,unit in extras.items() if k in lookup):return False
    for name,expected_value in wanted.items():
        actual=lookup.get(name,{})
        if (actual.get('unit')!=expected_value['unit'] or type(actual.get('value')) not in (int,float)
                or not math.isfinite(actual['value']) or not math.isclose(actual['value'],expected_value['value'],rel_tol=1e-12,abs_tol=0.)):
            return False
    return True


def _polygon_region(value):
    """Exact native integer polygons; no snapping or layer reinterpretation."""
    import pya
    polygon=pya.Polygon([pya.Point(*p) for p in database._ring(value['outer_dbu'])])
    for hole in value['holes_dbu']:polygon.insert_hole([pya.Point(*p) for p in database._ring(hole)])
    return pya.Region(polygon)


def _device_local_support(oracle,saved,*,request):
    """Device-role query locality, never a semantic conductor-layer binding.

    Extractor-private layer names remain uninterpreted. Identity comes from the
    actual saved device/role API, its exact saved layer index/name and coordinate
    frame. Independent named-conductor/port queries still bind every source pin.
    """
    import pya
    if (saved['database_id']!=request['attempt_id']+'.saved_readback'
            or saved['top_cell']!=request['top_cell'] or saved['dbu_um']!=request['dbu_um']
            or type(saved['dbu_um']) not in (int,float) or not math.isfinite(saved['dbu_um']) or saved['dbu_um']<=0):
        raise ValueError('Exact saved database/top/DBU query identity required')
    circuits={r['id']:r['name'] for r in saved['circuits']}
    if len(circuits)!=1 or len(saved['circuits'])!=1 or list(circuits.values())!=[request['top_cell']]:
        raise ValueError('One exact source-bound saved circuit required')
    layers={r['index']:r['name'] for r in saved['layers']}
    if (len(layers)!=len(saved['layers']) or len(set(layers.values()))!=len(layers)
            or any(type(i) is not int or i<0 or not isinstance(n,str) or not n for i,n in layers.items())):
        raise ValueError('Unique actual saved layer indexes and names required')
    devices={d['id']:d for d in saved['devices']}
    if len(devices)!=len(saved['devices']):raise ValueError('Unique saved device identities required')
    queries={}
    for query in saved['terminal_observations']:
        key=(query['device_id'],query['terminal_role']);device=devices.get(key[0])
        terminals=[] if device is None else [t for t in device['terminals'] if t['role']==key[1]]
        if (key in queries or len(terminals)!=1 or query['net_id']!=terminals[0]['net_id']
                or query.get('database_id')!=saved['database_id'] or query.get('dbu_um')!=saved['dbu_um']
                or query.get('circuit_id') not in circuits
                or device.get('raw_locator',{}).get('circuit_id')!=query.get('circuit_id')
                or device.get('raw_locator',{}).get('circuit_name')!=request['top_cell']
                or query.get('occurrence_path')!=request['top_cell']
                or query.get('coordinate_frame')!='NATIVE_NET_CIRCUIT_LOCAL'
                or query.get('additional_transform')!='IDENTITY'
                or query.get('retrieval_method')!='LayoutToNetlist.shapes_of_terminal'
                or query.get('physical_open_inferred') is not False):
            raise ValueError('Exact saved device-role query provenance required')
        support=pya.Region()
        for region in query['regions']:
            index=region.get('native_layer_index')
            if type(index) is not int or index not in layers or region.get('native_layer_name')!=layers[index]:
                raise ValueError('Terminal query differs from actual saved layer index/name')
            for polygon in region['polygons']:support+=_polygon_region(polygon)
        queries[key]=(query.get('query_status')=='OBSERVED' and not support.is_empty(),support)
    local={};factor=source.exact.conversion_factor(oracle['source_dbu_um'],request['dbu_um'])
    for wanted in oracle['devices']:
        box=pya.Region(pya.Box(*[x*factor for x in wanted['source_bbox_dbu']]))
        for device in saved['devices']:
            admitted=device['family']==wanted['family']
            for role in {p['native_role'] for p in wanted['pins']}:
                observed,support=queries.get((device['id'],role),(False,None))
                if not observed or not (support-box).is_empty():admitted=False;break
            local[wanted['id'],device['id']]=admitted
    return local


def _pin_observations(oracle,regions,*,native_dbu_um,inductor_support):
    """Complete pin polygons on named conductors or reviewed inductor ports."""
    import pya
    symbols=inductor_support['symbols']
    if len(symbols)!=len(set(symbols)) or not set(symbols)<={'ind_pin','ind2_ports'}:
        raise ValueError('Only reviewed available inductor semantic ports required')
    objects={};ids=set()
    for region in regions:
        if (region['id'] in ids or region['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL'
                or region['dbu_um']!=native_dbu_um or not isinstance(region['net_id'],str) or not region['net_id']):
            raise ValueError('Exact finite source-associated native net region required')
        ids.add(region['id']);key=(region['net_id'],region['native_layer_symbol'])
        objects.setdefault(key,pya.Region())
        for polygon in region['polygons']:objects[key]+=_polygon_region(polygon)
    result={}
    for device in oracle['devices']:
        for item in device['pins']:
            pin=item['terminal'];is_inductor=device['family']=='inductor'
            chosen=symbols if is_inductor else [METALS[pin['layer']]]
            if is_inductor:
                plan={**deepcopy(inductor_support),'source_device_id':pin['device_id'],
                    'scope':'Reviewed source inductor semantic port only; not hard conductor or body access'}
                anchor=observe_inductor_port(pin,regions,plan,dbu_um=native_dbu_um)
            else:anchor=observe_anchor(pin,regions,dbu_um=native_dbu_um)
            coordinates=database.source_polygon_dbu(pin['polygon_um'],[],source_dbu_um=oracle['source_dbu_um'],native_dbu_um=native_dbu_um)
            polygon=_polygon_region(coordinates)
            if polygon.is_empty():raise ValueError('Finite source pin required')
            by_net={}
            for (nid,symbol),support in objects.items():
                if symbol in chosen:
                    by_net.setdefault(nid,pya.Region());by_net[nid]+=support
            covered=sorted(nid for nid,support in by_net.items() if (polygon-support).is_empty())
            result[pin['id']]=dict(anchor_status=anchor['status'],anchor_net_ids=anchor['net_ids'],
                full_pin_net_ids=covered,source_polygon_dbu=coordinates,source_terminal=deepcopy(pin),physical_qualified=False,
                association_scope='SOURCE_FINITE_INDUCTOR_SEMANTIC_PORT' if is_inductor else 'SOURCE_FINITE_NAMED_CONDUCTOR_PIN',
                native_symbols=deepcopy(chosen),hard_conductor_access_verified=False)
    return result


def assess(oracle,saved,pin_observations,local_support):
    """Source dimensions/finite-pin association only; no full replay or RF claim."""
    issues=[];matches=[];devices=saved['devices'];assigned=[]
    if len(devices)!=oracle['expected_device_count']:issues.append('DEVICE_COUNT_DIFFERS')
    for wanted in oracle['devices']:
        candidates=[]
        for device in devices:
            if device['family']!=wanted['family'] or not _parameters(device,wanted['parameters']):continue
            terminals=device['terminals'];roles={t['role']:t['net_id'] for t in terminals}
            if len(roles)!=len(terminals) or set(roles)!=set(wanted['all_roles']):continue
            # Match actual local device support before using possibly shared
            # label/body-derived net identities. Missing provenance never wins.
            if local_support.get((wanted['id'],device['id'])) is not True:continue
            pairs=[(p['native_role'],pin_observations.get(p['terminal']['id'])) for p in wanted['pins']]
            if any(row is None or row.get('anchor_status')!='STRICT_INTERIOR_ONE_NATIVE_NET'
                   or len(row.get('full_pin_net_ids',[]))!=1 or row.get('anchor_net_ids')!=row['full_pin_net_ids'] for _,row in pairs):continue
            if wanted['interchangeable_ends']:
                observed=[row['full_pin_net_ids'][0] for _,row in pairs];native=[roles[r] for r,_ in pairs]
                okay=len(set(observed))==2 and None not in native and set(observed)==set(native)
            else:okay=all(row['full_pin_net_ids']==[roles[role]] for role,row in pairs)
            if okay:candidates.append(device['id'])
        matches.append(dict(source_occurrence_id=wanted['id'],native_device_ids=candidates))
        if len(candidates)!=1:issues.append('SOURCE_DEVICE_ASSOCIATION:'+wanted['id'])
        else:assigned.extend(candidates)
    if len(assigned)!=len(set(assigned)):issues.append('NATIVE_DEVICE_REUSED')
    return dict(status='PASS' if not issues else 'NOT_ESTABLISHED',issues=issues,occurrence_matches=matches,
        scope='Ten source recipe dimensions and full finite conductor-pin or inductor-semantic-port associations only',
        source_association_policy=ASSOCIATION_POLICY,
        unqualified_native_parameters=['cap_cmim.A','cap_cmim.P'],
        body_access_qualified=False,hard_interconnect_verified=False,full_lvs=False,process_drc=False,
        compact_circuit_equivalence=False,physical_qualified=False,rf_qualified=False)


def control_assertion(oracle,saved,pins,local,positive_assertion):
    reduced=deepcopy(oracle);reduced['expected_device_count']=9
    reduced['devices']=[d for d in reduced['devices'] if d['id']!='XC_INT']
    remaining=assess(reduced,saved,pins,local)
    missing=next(r for r in positive_assertion['occurrence_matches'] if r['source_occurrence_id']=='XC_INT')
    passed=(remaining['status']=='PASS' and missing['native_device_ids']==[]
            and set(positive_assertion['issues'])=={'DEVICE_COUNT_DIFFERS','SOURCE_DEVICE_ASSOCIATION:XC_INT'})
    return dict(status='EXPECTED_OMISSION_DETECTED' if passed else 'NOT_ESTABLISHED',remaining_nine_assertion=remaining,
        removed_occurrence_id='XC_INT',scope='Whole-device omission detection only; not metal-open/body/RF qualification',physical_qualified=False)


def _receipt(root,request):
    receipt=yaml_io.read_yaml(root/'execution.yaml');tree=receipt.get('process_tree',{})
    charge=receipt.get('ledger_receipt',{});resources=charge.get('resources',{})
    if (any(receipt.get(k)!=request[k] for k in database.IDENTITY) or receipt.get('status')!='COLLECTED'
        or receipt.get('process_release')!='owned context closed' or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
        or charge.get('family')!='static_device_extraction' or charge.get('status')!='process_completed'
        or charge.get('worker_completion_status')!='stopped' or resources.get('subject')!='ch_00'
        or resources.get('operation')!='static_device_extraction' or resources.get('job_dir')!=str(root)
        or resources.get('command')!=receipt.get('command') or not receipt.get('command')
        or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'
        or tree.get('scope')!='windows_job_including_descendants'
        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actual stopped owned source-bound native extraction required')
    return receipt


def inspect(job_dir,development_root,*,serializer_aware=False):
    """Read actual saved database once; no extraction, relabel or normalization rewrite."""
    if type(serializer_aware)is not bool:raise ValueError('Explicit serializer comparison switch required')
    root=Path(job_dir).resolve(strict=True);development=Path(development_root).resolve(strict=True)
    witness=_readback_witness(root,development)
    return _inspect_current(root,development,witness,serializer_aware=serializer_aware)


def _inspect_current(root,development,witness,*,serializer_aware=False):
    """Private current-operation implementation; public inspect always admits.

    The paired export author extends one private complete witness first. This
    shares immutable input storage, not a serialized or cross-call acceptance.
    """
    if type(serializer_aware)is not bool:raise ValueError('Explicit serializer comparison switch required')
    import pya
    witness.current()
    record=source.verify(development);oracle=expected(record)
    if not same(yaml_io.read_yaml(root/'source-expectation.yaml'),oracle):
        raise ValueError('Frozen independent source expectation changed')
    request=yaml_io.read_yaml(root/'request.yaml');extraction_request.validate_staged(request,root)
    ctx=context(record);input_root=development;layout_name='two-stage.gds';artifact=record['artifact_id'];control=None
    if 'control' in request['context']:
        input_root=Path(request['inputs']['layout']['source_path']).resolve().parent
        control=verify_control(development,input_root,record=record);ctx['control']=control
        layout_name='control.gds';artifact=control['artifact_id']
    if (record['status']!='placed_unrouted' or request['component_id']!='pa_ch_00'
        or request['geometry_artifact_id']!=artifact or not same(request['source_binding'],record['source_binding'])
        or request['top_cell']!=source.TOP or request['required_families']!=FAMILIES or not same(request['context'],ctx)
        or Path(request['inputs']['layout']['source_path']).resolve()!=input_root/layout_name
        or Path(request['inputs']['intended']['source_path']).resolve()!=input_root/'intended.sp'):
        raise ValueError('Native request does not bind this private development artifact')
    profile=_admitted_profile(root,request);receipt=_receipt(root,request)
    result=yaml_io.read_yaml(root/'result.yaml',max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    extraction_backend.collect(yaml_io.read_yaml(root/'extraction-plan.yaml'),exit_code=0)
    if (result['recognition']['status']!='complete' or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']!=[]):
        raise ValueError('Unreduced recognition-only result required')
    raw=json.loads(database._bounded(root/'native/raw-extraction.json',database.MAX_JSON_BYTES).read_text(encoding='utf-8'))
    bindings=database.source_layer_bindings(request,raw)
    native=pya.LayoutToNetlist();native.read_l2n(str(database._bounded(root/'native/result.l2n',database.MAX_DB_BYTES)))
    saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],
        dbu_um=request['dbu_um'],source_bindings=bindings,families=profile['families'])
    port_support=inductor_port_support(bindings,saved['layers'],root/'native/deck',families=profile['families'])
    symbols=sorted({METALS[p['terminal']['layer']] for d in oracle['devices'] if d['family']!='inductor' for p in d['pins']}
                   |set(port_support['symbols']))
    regions=[];budget=[database.MAX_POLYGONS,database.MAX_VERTICES];unavailable=[]
    for symbol in symbols:
        if symbol not in bindings or sum(l['name']==symbol for l in saved['layers'])!=1:
            unavailable.append(symbol);continue
        layer=_read(native,'polygons_by_name',symbol)
        for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
            if _read(circuit,'name')!=request['top_cell']:raise ValueError('Only flat private-component native source supported')
            for net in _read(circuit,'each_net'):
                nid=f'saved.c{ci}.n{_read(net,"cluster_id")}';region=_read(native,'shapes_of_net',net,layer,False)
                polygons=database._region_polygons(region,budget)
                if polygons:
                    regions.append(dict(id=f'contact_{len(regions)}',net_id=nid,native_layer_symbol=symbol,
                        source_binding=deepcopy(bindings[symbol]),coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',
                        dbu_um=request['dbu_um'],polygons=polygons))
    pin_observations=_pin_observations(oracle,regions,native_dbu_um=request['dbu_um'],inductor_support=port_support)
    local=_device_local_support(oracle,saved,request=request)
    comparison=database.compare(raw,saved)
    assertion=assess(oracle,saved,pin_observations,local)
    witness.current()
    report=dict(schema=NATIVE_SCHEMA,expectation=oracle,request_binding={k:request[k] for k in database.IDENTITY},
        execution_receipt=receipt,assessment=assertion,saved_inventory=saved,
        control_assertion=control_assertion(oracle,saved,pin_observations,local,assertion) if control else None,
        strict_raw_saved_replay=comparison,pin_observations=pin_observations,native_contact_regions=regions,
        device_local_support=[dict(source_occurrence_id=k[0],native_device_id=k[1],contained=v) for k,v in local.items()],
        device_local_support_scope='Actual saved device-role query geometry and source-box locality only; extractor-private names are not semantic layer aliases',
        unavailable_conductor_symbols=unavailable,inductor_semantic_port_availability=port_support,
        source_root=str(development),native_root=str(root),physical_qualified=False,rf_qualified=False,
        body_access_qualified=False,hard_interconnect_verified=False,adopted=False,
        limitations=deepcopy(record['limitations'])+['Strict raw/saved replay remains separate; no area-roundoff policy generalized to four capacitors',
            'Complete finite pin coverage requires named conductors or reviewed inductor semantic ports; neither proves hard wiring or body access'])
    if serializer_aware:
        report['serializer_aware_replay']=database.compare_serialized(raw,saved,profile=profile)
        witness.current()
    return report
