"""Attach replayed retained two-stage reports; never launch a solver."""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import delivery, circuit_diagnostic as contract
from metaclaw_core.rfdesign.process_geometry import source_input
from metaclaw_core.rfdesign.records import has_errors, same
from . import amplifier_two_stage_band as band
from .channel_circuit import _contained


def _native_pair_inputs(physical,retained_root,development_root):
    """Capture retained bytes before parsing; one private shared closure.

    Existing physical reader discovery owns the exact native/source dependency
    list. Repeated tree capture may deduplicate but cannot absorb a concurrent
    addition. No caller-supplied witness or reusable admission token is exposed.
    """
    class PairWitness(physical._Witness):
        @staticmethod
        def _plain(path):
            path=Path(path).absolute()
            for member in (path,*path.parents):physical._Witness._plain(member)

        def tree(self,path):
            path=Path(path).absolute();old=self.trees.get(path)
            super().tree(path)
            if old is not None and self.trees[path]!=old:raise ValueError('Shared evidence tree changed during paired capture')

    witness=PairWitness();retained={};native_roots={}
    # Raw names are not resolved before reparse/ancestor refusal.
    retained_root=Path(retained_root).absolute();development_root=Path(development_root).absolute()
    witness._plain(retained_root);witness._plain(development_root)
    retained_root=retained_root.resolve(strict=True);development_root=development_root.resolve(strict=True)
    paths={case:retained_root/(case+'.yaml') for case in ('positive','omitted_c_int')}
    for path in paths.values():witness.file(path)
    for case,path in paths.items():
        retained[case]=yaml_io.loads(witness.files[path].decode('utf-8-sig'),max_bytes=16*1024**2,max_nodes=250000,max_depth=48)
        row=retained[case]
        for field in ('source_root','native_root'):
            if not isinstance(row.get(field),str) or not row[field]:raise ValueError('Native source path required')
            witness._plain(Path(row[field]))
        if Path(row['source_root']).resolve(strict=True)!=development_root:raise ValueError('Native readback refers to another development source')
        native_roots[case]=Path(row['native_root']).resolve(strict=True)
    if len(set(native_roots.values()))!=2:raise ValueError('Separate native case roots required')
    for case in retained:
        witness.current()
        # Private reader factoring is shared with public inspect(), which still
        # creates and fully admits its own normal standalone witness.
        physical._readback_witness(native_roots[case],development_root,witness=witness)
        witness.current()
    return witness,retained,native_roots,development_root


def attach(bundle,*,comparison_root,comparison_id='two_stage_band_comparison',physical_development=None,physical_native_readback=None):
    """Read actual source/deck/receipt/native output through the existing parser.

    Reports remain byte-value-equivalent to the retained readbacks. Paths are
    consumed only by this local author; portable readers never execute them.
    """
    if physical_native_readback is not None and physical_development is None:
        raise ValueError('Native readback requires its exact physical development')
    opened=delivery.reopen_bundle(bundle)
    if has_errors(opened['issues']):raise ValueError('Input bundle does not reopen')
    if bundle.get('circuit_diagnostics'):raise ValueError('Existing comparison must not be overwritten')
    root=Path(comparison_root).resolve(strict=True);reports=[];source_projects=[];closures=[];executables=[]
    for case in contract.CASES:
        record=band.parse(root/case)
        retained=yaml_io.read_yaml(root/'readback'/(case+'.yaml'))
        if not same(record,retained):raise ValueError('Retained circuit readback differs from source-bound native replay')
        # parse() already verifies each source snapshot against its original
        # and the actual include closure. Compare the captured bytes between
        # cases as well: differing closures are not one controlled comparison.
        prepared=root/case/'source_diagnostic'
        request=yaml_io.read_yaml(prepared/'request.yaml')
        paths=[r['path'] for r in request['snapshots'] if r['path'].startswith('models/')]
        if not paths or len(set(paths))!=len(paths):raise ValueError('Unique captured model closure required')
        closures.append({name:_contained(prepared,name).read_bytes() for name in paths})
        executable=Path(record['command'][0]).resolve(strict=True)
        if request['command'][0]!=record['command'][0]:raise ValueError('Captured executable command differs')
        # Existing records retain executable path, not historical executable
        # bytes. This checks current local identity/bytes, not authenticity.
        executables.append((str(executable),executable.read_bytes()))
        reports.append(record)
        source_projects.append(yaml_io.read_yaml(root/case/'source_diagnostic/source/project.yaml'))
    if any(closure!=closures[0] for closure in closures[1:]):raise ValueError('Captured model membership/bytes differ between comparison cases')
    if any(exe!=executables[0] for exe in executables[1:]):raise ValueError('Executable identity/bytes differ between comparison cases')
    binding=dict(reports[0]['source_binding'],component_id='pa_ch_00')
    source=delivery.source_at_revision(bundle['project'],binding['design_revision_id'])
    if any(not same(p,source) for p in source_projects):raise ValueError('Captured source project differs from exact canonical historical project')
    entry=dict(schema=contract.SCHEMA,id=comparison_id,source_binding=binding,source_input=source_input(source),
        reports=reports,verification=deepcopy(contract.VERIFICATION),physical_qualified=False,rf_qualified=False,adopted=False)
    native_witness=None
    if physical_development is not None:
        from . import amplifier_two_stage_physical as physical
        # projection() verifies actual masks, source GDS, packing, metadata and
        # native baseline through the existing producer; no solver is launched.
        development=physical.projection(physical_development)
        record=yaml_io.read_yaml(Path(physical_development)/'physical.json',max_bytes=32*1024**2)
        if not same(record['source_report'],reports[0]):raise ValueError('Physical development baseline report/receipt differs from attached baseline')
        if physical_native_readback is not None:
            native_witness,retained,native_roots,development_root=_native_pair_inputs(physical,physical_native_readback,physical_development)
            fresh={}
            for case,row in retained.items():
                native_witness.current()
                fresh[case]=physical._inspect_current(native_roots[case],development_root,native_witness,
                    serializer_aware='serializer_aware_replay' in row)
                if not same(fresh[case],row):raise ValueError('Retained physical native readback differs from current independent reader')
                native_witness.current()
            # A fresh geometry projection after native readback also binds the
            # already-computed portable master/occurrence geometry to the same
            # operation-local source closure.
            if not same(physical.projection(development_root),development):raise ValueError('Physical projection changed during native readback')
            development['native_readback']=fresh
        entry['physical_development']=development
    entries=contract.validate_entries({comparison_id:entry},project=bundle['project'])
    result=deepcopy(bundle);result['circuit_diagnostics']=entries
    # Preserve every other existing attachment and the exact project, not only
    # the fields this adapter happens to know. The canonical reader is final.
    if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Combined circuit diagnostic bundle does not reopen')
    import json
    if len(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8'))>16*1024**2:
        raise ValueError('Complete circuit diagnostic bundle exceeds 16MiB; no pruning permitted')
    if native_witness is not None:native_witness.current()
    return result


def extend_serializer_readback(bundle,*,physical_development,physical_native_readback,
                               comparison_id='two_stage_band_comparison_01'):
    """Append one freshly recomputed comparison without replacing any old data.

    This is source-bound saved-database inspection, never solver dispatch. Both
    retained reports must be the exact original reports plus the closed optional
    serializer-aware comparison. Existing aware reports are not overwritten.
    """
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_two_stage_physical as physical
    canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    opened=delivery.reopen_bundle(canonical)
    if has_errors(opened['issues']):raise ValueError('Input bundle does not reopen')
    entries=canonical.get('circuit_diagnostics',{})
    if comparison_id not in entries:raise ValueError('Existing exact comparison required')
    entry=entries[comparison_id];development=entry.get('physical_development')
    if not isinstance(development,dict) or 'native_readback' not in development:
        raise ValueError('Existing complete development and native pair required')
    old=development['native_readback']
    if any('serializer_aware_replay' in old[case] for case in ('positive','omitted_c_int')):
        raise ValueError('Existing serializer comparison must not be overwritten')
    witness,retained,native_roots,development_root=_native_pair_inputs(
        physical,physical_native_readback,physical_development)
    witness.current()
    # Bind the actual captured baseline, not merely a reused execution label.
    source_path=development_root/'physical.json';witness.file(source_path)
    source=yaml_io.loads(witness.files[source_path].decode('utf-8-sig'),max_bytes=32*1024**2)
    if not same(source['source_report'],entry['reports'][0]):
        raise ValueError('Physical development baseline differs from existing report')
    expected_projection={k:v for k,v in development.items() if k!='native_readback'}
    if not same(physical.projection(development_root),expected_projection):
        raise ValueError('Physical development projection differs from existing attachment')
    fresh={}
    for case in ('positive','omitted_c_int'):
        row=retained[case]
        if 'serializer_aware_replay' not in row:
            raise ValueError('Both retained cases require explicit serializer comparison')
        # Reject any rewritten old field before doing its saved database query.
        if not same({k:v for k,v in row.items() if k!='serializer_aware_replay'},old[case]):
            raise ValueError('Serializer enrichment would change an existing native report')
        witness.current()
        fresh[case]=physical._inspect_current(native_roots[case],development_root,witness,serializer_aware=True)
        if not same(fresh[case],row):
            raise ValueError('Retained serializer readback differs from current independent reader')
        witness.current()
    if not same(physical.projection(development_root),expected_projection):
        raise ValueError('Physical projection changed during serializer readback')
    contract.validate_native_readback(fresh,development)
    result=deepcopy(canonical)
    pair=result['circuit_diagnostics'][comparison_id]['physical_development']['native_readback']
    for case in ('positive','omitted_c_int'):
        pair[case]['serializer_aware_replay']=deepcopy(fresh[case]['serializer_aware_replay'])
    # Everything outside the two new fields is a literal copy of the input.
    stripped=deepcopy(result)
    for row in stripped['circuit_diagnostics'][comparison_id]['physical_development']['native_readback'].values():
        row.pop('serializer_aware_replay')
    if stripped!=canonical:raise ValueError('Monotonic native enrichment changed retained bundle data')
    if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Enriched bundle does not reopen')
    bundle_transport.encode_bundle_transport(result)  # Existing wire/decoded/node/depth budgets, no pruning.
    witness.current()
    return result


def _cmim_mask_projection(path,physical):
    import pya
    from . import channel_layout
    layout=pya.Layout();layout.read(str(path));top=layout.cell(physical['top_cell'])
    if top is None or layout.dbu!=physical['dbu_um']:raise ValueError('Exact standalone CMIM top/grid required')
    masks,labels=channel_layout._observed(layout,top,pya.Trans());layers=[]
    for (layer,datatype),region in sorted(masks.items()):
        polygons=[]
        for polygon in region.each():
            polygons.append(dict(outer_dbu=[[p.x,p.y] for p in polygon.each_point_hull()],
                holes_dbu=[[[p.x,p.y] for p in polygon.each_point_hole(i)] for i in range(polygon.holes())]))
        layers.append(dict(layer=layer,datatype=datatype,polygons=polygons))
    return dict(top_cell=top.name,dbu_um=layout.dbu,layers=layers,
        labels=[dict(layer=k[0],datatype=k[1],text=k[2],position_dbu=[k[3],k[4]],count=n) for k,n in sorted(labels.items())],
        terminals=[dict(name=p['terminal'],gds_layer=p['gds_layer'],polygon_um=deepcopy(p['polygon_um']),net=p['circuit_binding']['net']) for p in physical['terminals']])


def _cmim_candidate(report,root):
    """Lossless numerical projection with separate prepared vs executed roots."""
    request=report['request'];candidate={}
    for key in ('source_binding','source_geometry_artifact_id','frozen_requirement','temperature_c','reference_ohm','port_order','matrix_axes',
                'wave_definition','phasor','gain_definition','frequencies_hz','command'):
        candidate[key]=deepcopy(request[key])
    for key in ('execution_receipt','stage_dc','boundary_dc_V','samples','sampled_minimum_matched_transducer_gain_db','native_numerical_diagnostics',
                'model_validity','limitations','matched_gain_requirement_db','physical_qualified','rf_qualified','adopted','continuous_band_verified'):
        candidate[key]=deepcopy(report[key])
    # The matching parser calls the measured-network reader once per frequency;
    # these three reader fields retain a one-frequency vector. The portable
    # sample contract (like amplifier_two_stage_band) uses scalars. Project only
    # an exact singleton, without rounding/recomputing or changing native data.
    for sample in candidate['samples']:
        stability=sample['frequency_local_linear_stability']
        for key in ('k_factor','delta_magnitude','unconditionally_stable'):
            values=stability[key]
            if not isinstance(values,list) or len(values)!=1:
                raise ValueError('Exactly one native stability value per frequency required')
            value=values[0]
            valid=type(value) is bool if key=='unconditionally_stable' else contract.finite(value)
            if not valid:
                raise ValueError('Typed finite native stability value required')
            stability[key]=value
    candidate.update(id=request['development_artifact_id'],source_schema=request['schema'],source_version=request['version'],
        source_case=request['case'],source_request_cwd=request['cwd'],case=report['execution_receipt']['case'],cwd=report['execution_receipt']['cwd'],
        source_leaves=deepcopy(request['topology']['leaves']),geometry_scope=request['geometry_scope'],verification=deepcopy(contract.VERIFICATION),cmims=[])
    if request['version']==contract.CMIM_COMPACT_VERSION:
        policy=report['output_coupling_policy']
        if (not isinstance(policy,dict) or request.get('output_coupling_policy')!=contract.CMIM_COUPLING_POLICY
            or policy.get('version')!=contract.CMIM_COUPLING_POLICY
            or policy.get('maximum_series_reactance_ohm')!=5.
            or not same(policy.get('recipe'),request['output_block'])):
            raise ValueError('Exact executed compact sizing policy and output recipe required')
        # The full sizing record includes local model source text. Keep those
        # files in original evidence; portable data carries its exact identity
        # and the measured constraint, never vendor files or predicted success.
        candidate['output_coupling_policy']=request['output_coupling_policy']
        candidate['native_output_loading_constraint']=deepcopy(report['native_output_loading_constraint'])
    for key,gds,metadata in (('input_matching','input-matching.gds','input-matching.yaml'),('output_block','output_seed/output-block.gds','output_seed/output-block.yaml')):
        part=request[key];physical=yaml_io.read_yaml(root/metadata,max_bytes=32*1024**2)
        if not same(physical['recipe'],part):raise ValueError('Exact standalone mask/model recipe required')
        candidate['cmims'].append(dict(id=part['id'],requested_f=part['requested_f'],pcell_estimate_f=part['source_estimate_f'],
            model_parameters=deepcopy(part['model_parameters']),ownership=deepcopy(part['ownership']),geometry=_cmim_mask_projection(root/gds,physical)))
    return candidate


def extend_cmim_candidates(bundle,*,candidate_roots,comparison_id='two_stage_band_comparison_01'):
    """Append freshly replayed native cap-match records to the existing view.

    Full operation-local native/model/PCell bytes survive through final bundle
    admission. No caller report, boolean, or standalone seed supplies execution.
    Existing comparisons and strict/serializer-aware attachments are immutable.
    """
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_cap_match as matching,amplifier_two_stage_physical as physical
    class Witness(physical._Witness):
        @staticmethod
        def _plain(path):
            path=Path(path).absolute()
            for member in (path,*path.parents):physical._Witness._plain(member)
        def tree(self,path):
            self.current();path=Path(path).absolute();before=self.trees.get(path)
            super().tree(path)
            if before is not None and before!=self.trees[path]:raise ValueError('Evidence membership changed during capture')
            self.current()
    canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None:raise ValueError('Existing exact three-case circuit comparison required')
    if not isinstance(candidate_roots,(list,tuple)) or not 1<=len(candidate_roots)<=8:raise ValueError('Explicit bounded candidate roots required')
    witness=Witness();roots=[];memberships=[]
    for raw in candidate_roots:
        path=Path(raw).absolute();witness._plain(path);root=path.resolve(strict=True)
        if root in roots:raise ValueError('Duplicate executed candidate root')
        roots.append(root);witness.tree(root)
        source=yaml_io.read_yaml(root/'output_seed/source_diagnostic/request.yaml');request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
        for row in source['snapshots']:witness.file(row['original'])
        witness.file(source['command'][0]);files=matching.output._pcell_files(request['pdk_source'])
        for _,path in files:witness.file(path)
        retained=root.parent/(root.name+'-readback')/'diagnostic.yaml';witness.file(retained)
        memberships.append((request['pdk_source'],files));witness.current()
    result=deepcopy(canonical);destination=result['circuit_diagnostics'][comparison_id].setdefault('cmim_candidates',[])
    for root in roots:
        witness.current();report=matching.parse(root)
        retained=yaml_io.read_yaml(root.parent/(root.name+'-readback')/'diagnostic.yaml',max_bytes=32*1024**2)
        if not same(report,retained):raise ValueError('Retained matching report differs from actual native/source replay')
        revision=report['request']['source_binding']['design_revision_id'];source=delivery.source_at_revision(canonical['project'],revision)
        if not same(yaml_io.read_yaml(root/'output_seed/source_diagnostic/source/project.yaml'),source):raise ValueError('Actual candidate historical canonical project differs')
        candidate=_cmim_candidate(report,root)
        if any(r['id']==candidate['id'] for r in destination):raise ValueError('Existing matching candidate must not be overwritten')
        destination.append(candidate);witness.current()
    contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
    if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Combined matching attachment does not reopen')
    bundle_transport.encode_bundle_transport(result)  # Complete existing wire/node/decoded budgets; no pruning.
    stripped=deepcopy(result);target=stripped['circuit_diagnostics'][comparison_id]
    if 'cmim_candidates' in entry:target['cmim_candidates']=deepcopy(entry['cmim_candidates'])
    else:target.pop('cmim_candidates')
    if stripped!=canonical:raise ValueError('Candidate enrichment changed retained attachments')
    for pdk,files in memberships:
        if files!=matching.output._pcell_files(pdk):raise ValueError('PCell source membership changed during export')
    witness.current();return result


def extend_matching_development(bundle,*,matching_root,comparison_id='two_stage_band_comparison_01'):
    """Append exact current source geometry to its executed CMIM candidate only.

    No new extraction, RF evaluation, native assertion, or project adoption.
    The private operation witness is never a caller-supplied admission token.
    """
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_matching_layout as matching,amplifier_two_stage_physical as physical
    canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None or 'physical_development' not in entry:raise ValueError('Retained baseline development required')
    root=Path(matching_root).absolute()
    for path in (root,*root.parents):physical._Witness._plain(path)
    root=root.resolve(strict=True);record,original,_,witness=matching._verify(root)
    identifier=record['selected_request']['development_artifact_id']
    candidates=[c for c in entry.get('cmim_candidates',[]) if c['id']==identifier]
    if len(candidates)!=1 or 'physical_development' in candidates[0]:raise ValueError('One existing selected candidate without development required')
    candidate=candidates[0];selected=Path(record['selected_root']).resolve(strict=True);witness.current()
    pcell_files=matching.match.output._pcell_files(record['pdk_source'])
    if any(Path(path).resolve() not in witness.files for _,path in pcell_files):
        raise ValueError('PCell membership differs from admitted source witness')
    report=matching.match.parse(selected)
    if not same(report['request'],record['selected_request']) or not same(report['execution_receipt'],record['selected_execution_receipt']):
        raise ValueError('Current matching source and executed candidate differ')
    if _cmim_candidate(report,selected)!=candidate:raise ValueError('Exact retained executed CMIM candidate required')
    if (original['artifact_id']!=entry['physical_development']['artifact_id']
        or not same(original['source_report'],entry['reports'][0])):raise ValueError('Exact retained baseline development/report required')
    projected=physical._matching_projection_current(root,record,original,witness)
    result=deepcopy(canonical);target=next(c for c in result['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
    target['physical_development']=projected
    contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
    if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Matching source development does not reopen')
    bundle_transport.encode_bundle_transport(result)
    stripped=deepcopy(result);selected_entry=next(c for c in stripped['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
    selected_entry.pop('physical_development')
    if stripped!=canonical:raise ValueError('Matching development changed an existing attachment')
    if pcell_files!=matching.match.output._pcell_files(record['pdk_source']):
        raise ValueError('PCell source membership changed during export')
    witness.current();return result


def extend_first_interstage_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01'):
    """Append source-only fourth route; never replace historical masks or native records."""
    with _first_interstage_development(bundle,interstage_root=interstage_root,comparison_id=comparison_id) as (result,_):
        return result


@contextmanager
def _first_interstage_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01',
                                 publication_root=None,cancelled=None):
    """One private author operation retained through caller-owned publication.

    Exposes a scoped currentness callback, not its witness or a reusable token.
    Public return-only authoring keeps the same signature and admitted payload.
    """
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_interstage_route as route,amplifier_two_stage_physical as physical
    if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
    def cancel():
        if cancelled is not None and cancelled():raise InterruptedError('First interstage export cancelled; partial output retained')
    cancel()
    canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None:raise ValueError('Retained circuit comparison required')
    root=Path(interstage_root).absolute()
    for path in (root,*root.parents):physical._Witness._plain(path)
    root=root.resolve(strict=True);record,original,_,witness,_,_,_,_=route._verify(root)
    cancel();witness.current()
    if publication_root is not None:route.base._destination(publication_root,witness)
    identifier=record['parent']['selected_request']['development_artifact_id']
    candidates=[c for c in entry.get('cmim_candidates',[]) if c['id']==identifier]
    if len(candidates)!=1 or 'physical_development' not in candidates[0]:raise ValueError('Exact retained selected matching geometry required')
    candidate=candidates[0];parent=candidate['physical_development']
    if 'first_interstage' in parent:raise ValueError('Existing interstage continuation cannot be replaced')
    if (original['artifact_id']!=entry['physical_development']['artifact_id'] or not same(original['source_report'],entry['reports'][0])):
        raise ValueError('Exact retained baseline source/report required')
    pcell_files=route.matching.match.output._pcell_files(record['pdk_source'])
    if any(Path(path).resolve() not in witness.files for _,path in pcell_files):raise ValueError('PCell membership differs from captured source')
    selected=Path(record['parent']['selected_root']).resolve(strict=True)
    report=route.matching.match.parse(selected);witness.current()
    retained={k:v for k,v in candidate.items() if k!='physical_development'}
    if (not same(report['request'],record['parent']['selected_request'])
        or not same(report['execution_receipt'],record['parent']['selected_execution_receipt'])
        or _cmim_candidate(report,selected)!=retained):raise ValueError('Exact retained selected circuit execution required')
    continuation=physical._first_interstage_projection_current(root,record,original,witness,parent)
    result=deepcopy(canonical);target=next(c for c in result['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
    target['physical_development']['first_interstage']=continuation
    contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
    if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('First interstage source does not reopen')
    bundle_transport.encode_bundle_transport(result)
    stripped=deepcopy(result);next(c for c in stripped['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)['physical_development'].pop('first_interstage')
    if stripped!=canonical:raise ValueError('First interstage changed a retained attachment or project')
    active=True
    def current():
        nonlocal active
        if not active:raise ValueError('First interstage export operation is closed')
        try:
            cancel();witness.current()
            if pcell_files!=route.matching.match.output._pcell_files(record['pdk_source']):
                raise ValueError('PCell source membership changed during export')
            cancel()
        except BaseException:
            active=False
            raise
    try:
        current()
        yield result,current
        current()
    finally:
        active=False


def _second_interstage_projection_current(root,record,original,witness,parent):
    """Full retained matching/first geometry plus exactly one new owned route."""
    import pya
    from collections import Counter
    from . import amplifier_second_interstage_route as route,amplifier_two_stage_physical as physical
    witness.current();root=Path(root).resolve(strict=True)
    if (record['schema']!=route.SCHEMA or record['version']!=route.VERSION or record['case']!='positive'
        or record['plan']['status']!='screened_second_interstage_access' or record['plan']['omitted_polygon'] is not None
        or type(record['expected_device_count']) is not int or record['expected_device_count']!=11 or record['parent_transform'] is not None
        or any(record[k] is not False for k in ('physical_qualified','rf_qualified','adopted','full_lvs','body_access_qualified',
            'complete_matching_network_connected','external_supply_connected','external_return_connected'))):
        raise ValueError('Exact positive unqualified second-interstage source required')
    if 'first_interstage' not in parent or 'second_interstage' in parent:raise ValueError('Exact retained first-only source required')
    matching={k:v for k,v in parent.items() if k!='first_interstage'}
    parent_root=Path(record['source_root']).resolve(strict=True)
    first=physical._first_interstage_projection_current(parent_root,record['parent'],original,witness,matching)
    if not same(first,parent['first_interstage']) or record['source_artifact_id']!=first['artifact_id']:
        raise ValueError('Second leg must retain the exact first-leg projection')
    baseline=pya.Layout();baseline.read(str(parent_root/route.first.GDS));old_top=baseline.cell(physical.source.TOP)
    layout=pya.Layout();layout.read(str(root/route.GDS));top=layout.cell(physical.source.TOP)
    if old_top is None or top is None or layout.dbu!=baseline.dbu or layout.dbu!=parent['dbu_um']:
        raise ValueError('Exact second-interstage source grid/top required')
    old_instances=list(old_top.each_inst());instances=list(top.each_inst())
    old={baseline.cell(i.cell_index).name:i for i in old_instances};current={layout.cell(i.cell_index).name:i for i in instances}
    if len(old)!=15 or len(old_instances)!=15 or len(instances)!=16 or len(current)!=16 or set(current)!=set(old)|{route.CELL}:
        raise ValueError('Second leg requires unchanged fifteen parent occurrences plus one new route')
    for name,prior in old.items():
        item=current[name]
        if item.is_regular_array() or item.cplx_trans!=prior.cplx_trans:raise ValueError('Second leg moved a retained occurrence')
        physical.source.exact._equal(physical.source.exact._observed(layout,layout.cell(item.cell_index),pya.Trans()),
            physical.source.exact._observed(baseline,baseline.cell(prior.cell_index),pya.Trans()))
    item=current[route.CELL]
    if item.is_regular_array() or item.cplx_trans!=pya.ICplxTrans(pya.Trans()):raise ValueError('Second-leg route frame changed')
    cell=layout.cell(item.cell_index);expected={}
    for polygon in record['plan']['new_polygons']:
        _,layer,datatype=polygon['layer_id'].split(':');key=(int(layer),int(datatype))
        expected[key]=expected.get(key,pya.Region())+route.base._region(polygon,layout.dbu)
    physical.source.exact._equal(physical.source.exact._observed(layout,cell,pya.Trans()),(expected,Counter()))
    old_masks,labels=physical.source.exact._observed(baseline,old_top,pya.Trans())
    combined={key:region.dup() for key,region in old_masks.items()}
    for key,region in expected.items():combined[key]=combined.get(key,pya.Region())+region
    physical.source.exact._equal(physical.source.exact._observed(layout,top,pya.Trans()),(combined,labels))
    polygons,texts=physical._portable_cell(layout,cell,route.CELL)
    points=[[first['bounds_dbu'][0],first['bounds_dbu'][1]],[first['bounds_dbu'][2],first['bounds_dbu'][3]]]
    for polygon in polygons:points.extend(p for ring in [polygon['hull_dbu'],*polygon['holes_dbu']] for p in ring)
    result=dict(version=contract.SECOND_INTERSTAGE_VERSION,artifact_id=record['artifact_id'],parent_artifact_id=first['artifact_id'],
        source_binding=deepcopy(record['source_binding']),parent_native_binding=deepcopy(record['source_request_binding']),
        terminal_ids=deepcopy(record['plan']['terminal_ids']),route=dict(id=route.CELL,source_kind='second_interstage',polygons=polygons,texts=texts),
        source_layers=deepcopy(parent['source_layers']),bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame=parent['coordinate_frame'],parent_transform=None,verification=deepcopy(physical.VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,second_interstage_leg_connected=False)
    witness.current();return result


def extend_second_interstage_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01'):
    """Append source-only second leg, preserving all old views and evidence."""
    with _second_interstage_development(bundle,interstage_root=interstage_root,comparison_id=comparison_id) as (result,_):
        return result


@contextmanager
def _second_interstage_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01',
                                  publication_root=None,cancelled=None):
    """Own the existing second-leg source operation through publication."""
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_second_interstage_route as route
    if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
    def cancel():
        if cancelled is not None and cancelled():raise InterruptedError('Second interstage export cancelled; partial output retained')
    cancel();canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None:raise ValueError('Retained circuit comparison required')
    root=route._path(interstage_root)
    with route._record_operation(root,cancelled=cancelled) as operation:
        record=operation.verify(root);original=operation._original;witness=operation._witness
        cancel();operation.check()
        if publication_root is not None:route.base._destination(publication_root,witness)
        matching=record['parent']['parent'];identifier=matching['selected_request']['development_artifact_id']
        candidates=[c for c in entry.get('cmim_candidates',[]) if c['id']==identifier]
        if len(candidates)!=1 or 'physical_development' not in candidates[0]:raise ValueError('Exact selected matching geometry required')
        candidate=candidates[0];parent=candidate['physical_development']
        if 'first_interstage' not in parent or 'second_interstage' in parent:raise ValueError('Retained first-only continuation required')
        if (original['artifact_id']!=entry['physical_development']['artifact_id'] or not same(original['source_report'],entry['reports'][0])):
            raise ValueError('Exact retained original baseline source/report required')
        model=route.first.matching.match;pcells=model.output._pcell_files(record['pdk_source'])
        if any(Path(path).resolve() not in witness.files for _,path in pcells):raise ValueError('PCell source differs from operation')
        selected=Path(matching['selected_root']).resolve(strict=True);report=model.parse(selected);operation.check()
        if (not same(report['request'],matching['selected_request']) or not same(report['execution_receipt'],matching['selected_execution_receipt'])
            or _cmim_candidate(report,selected)!={k:v for k,v in candidate.items() if k!='physical_development'}):
            raise ValueError('Exact retained selected circuit execution required')
        continuation=_second_interstage_projection_current(root,record,original,witness,parent)
        result=deepcopy(canonical);target=next(c for c in result['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
        target['physical_development']['second_interstage']=continuation
        contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
        if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Second interstage source does not reopen')
        bundle_transport.encode_bundle_transport(result)
        stripped=deepcopy(result);next(c for c in stripped['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)['physical_development'].pop('second_interstage')
        if stripped!=canonical:raise ValueError('Second interstage changed retained project or attachments')
        active=True
        def current():
            nonlocal active
            if not active:raise ValueError('Second interstage export operation is closed')
            try:
                cancel();operation.check()
                if pcells!=model.output._pcell_files(record['pdk_source']):raise ValueError('PCell membership changed during publication')
                cancel()
            except BaseException:
                active=False;raise
        try:
            current();yield result,current;current()
        finally:active=False


def _stage2_c13_projection_current(root,record,original,witness,parent):
    """Full retained matching/first/second geometry plus exactly one new owned route."""
    import pya
    from collections import Counter
    from . import amplifier_interstage_feedback as route,amplifier_two_stage_physical as physical
    witness.current();root=Path(root).resolve(strict=True)
    if (record['schema']!=route.SCHEMA or record['version']!=route.VERSION or record['case']!='positive'
        or record['plan']['status']!='screened_c13_branches' or record['plan']['omitted_polygons']!=[]
        or [p.get('branch') for p in record['plan']['parts']]!=['plus','minus']
        or any(p.get('status')!='screened' for p in record['plan']['parts'])
        or type(record['expected_device_count']) is not int or record['expected_device_count']!=11 or record['parent_transform'] is not None
        or any(record[k] is not False for k in ('physical_qualified','rf_qualified','adopted','full_lvs','body_access_qualified',
            'complete_matching_network_connected','external_supply_connected','external_return_connected'))):
        raise ValueError('Exact positive unqualified stage-two C13 source required')
    if 'first_interstage' not in parent or 'second_interstage' not in parent or 'stage2_c13' in parent:raise ValueError('Exact retained second-source parent required')
    matching={k:v for k,v in parent.items() if k!='second_interstage'}
    parent_root=Path(record['source_root']).resolve(strict=True)
    prior=_second_interstage_projection_current(parent_root,record['parent'],original,witness,matching)
    if not same(prior,parent['second_interstage']) or record['source_artifact_id']!=prior['artifact_id']:
        raise ValueError('Stage-two C13 must retain the exact second-leg projection')
    baseline=pya.Layout();baseline.read(str(parent_root/route.second.GDS));old_top=baseline.cell(physical.source.TOP)
    layout=pya.Layout();layout.read(str(root/route.GDS));top=layout.cell(physical.source.TOP)
    if old_top is None or top is None or layout.dbu!=baseline.dbu or layout.dbu!=parent['dbu_um']:
        raise ValueError('Exact stage-two C13 source grid/top required')
    old_instances=list(old_top.each_inst());instances=list(top.each_inst())
    old={baseline.cell(i.cell_index).name:i for i in old_instances};current={layout.cell(i.cell_index).name:i for i in instances}
    if len(old)!=16 or len(old_instances)!=16 or len(instances)!=17 or len(current)!=17 or set(current)!=set(old)|{route.CELL}:
        raise ValueError('Stage-two C13 requires unchanged sixteen parent occurrences plus one new route')
    for name,old_instance in old.items():
        item=current[name]
        if item.is_regular_array() or item.cplx_trans!=old_instance.cplx_trans:raise ValueError('Stage-two C13 moved a retained occurrence')
        physical.source.exact._equal(physical.source.exact._observed(layout,layout.cell(item.cell_index),pya.Trans()),
            physical.source.exact._observed(baseline,baseline.cell(old_instance.cell_index),pya.Trans()))
    item=current[route.CELL]
    if item.is_regular_array() or item.cplx_trans!=pya.ICplxTrans(pya.Trans()):raise ValueError('Stage-two C13 route frame changed')
    cell=layout.cell(item.cell_index);expected={}
    for polygon in record['plan']['new_polygons']:
        _,layer,datatype=polygon['layer_id'].split(':');key=(int(layer),int(datatype))
        expected[key]=expected.get(key,pya.Region())+route.base._region(polygon,layout.dbu)
    physical.source.exact._equal(physical.source.exact._observed(layout,cell,pya.Trans()),(expected,Counter()))
    old_masks,labels=physical.source.exact._observed(baseline,old_top,pya.Trans())
    combined={key:region.dup() for key,region in old_masks.items()}
    for key,region in expected.items():combined[key]=combined.get(key,pya.Region())+region
    physical.source.exact._equal(physical.source.exact._observed(layout,top,pya.Trans()),(combined,labels))
    polygons,texts=physical._portable_cell(layout,cell,route.CELL)
    points=[[prior['bounds_dbu'][0],prior['bounds_dbu'][1]],[prior['bounds_dbu'][2],prior['bounds_dbu'][3]]]
    for polygon in polygons:points.extend(p for ring in [polygon['hull_dbu'],*polygon['holes_dbu']] for p in ring)
    result=dict(version=contract.STAGE2_C13_VERSION,artifact_id=record['artifact_id'],parent_artifact_id=prior['artifact_id'],
        source_binding=deepcopy(record['source_binding']),parent_native_binding=deepcopy(record['source_request_binding']),
        terminal_ids=deepcopy(record['plan']['terminal_ids']),route=dict(id=route.CELL,source_kind='stage2_c13',polygons=polygons,texts=texts),
        source_layers=deepcopy(parent['source_layers']),bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame=parent['coordinate_frame'],parent_transform=None,verification=deepcopy(physical.VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,c13_branches_connected=False)
    witness.current();return result


def extend_stage2_c13_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01'):
    """Append source-only stage-two C13, preserving all old views and evidence."""
    with _stage2_c13_development(bundle,interstage_root=interstage_root,comparison_id=comparison_id) as (result,_):
        return result


@contextmanager
def _stage2_c13_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01',
                                  publication_root=None,cancelled=None):
    """Own the existing C13 source operation through publication."""
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_interstage_feedback as route
    if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
    def cancel():
        if cancelled is not None and cancelled():raise InterruptedError('Stage-two C13 export cancelled; partial output retained')
    cancel();canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None:raise ValueError('Retained circuit comparison required')
    root=route._path(interstage_root)
    with route._record_operation(root,cancelled=cancelled) as operation:
        record=operation.verify(root);original=operation._original;witness=operation._witness
        cancel();operation.check()
        if publication_root is not None:route.base._destination(publication_root,witness)
        matching=record['parent']['parent']['parent'];identifier=matching['selected_request']['development_artifact_id']
        candidates=[c for c in entry.get('cmim_candidates',[]) if c['id']==identifier]
        if len(candidates)!=1 or 'physical_development' not in candidates[0]:raise ValueError('Exact selected matching geometry required')
        candidate=candidates[0];parent=candidate['physical_development']
        if 'first_interstage' not in parent or 'second_interstage' not in parent or 'stage2_c13' in parent:raise ValueError('Retained second-source continuation required')
        if (original['artifact_id']!=entry['physical_development']['artifact_id'] or not same(original['source_report'],entry['reports'][0])):
            raise ValueError('Exact retained original baseline source/report required')
        model=route.first.matching.match;pcells=model.output._pcell_files(record['pdk_source'])
        if any(Path(path).resolve() not in witness.files for _,path in pcells):raise ValueError('PCell source differs from operation')
        selected=Path(matching['selected_root']).resolve(strict=True);report=model.parse(selected);operation.check()
        if (not same(report['request'],matching['selected_request']) or not same(report['execution_receipt'],matching['selected_execution_receipt'])
            or _cmim_candidate(report,selected)!={k:v for k,v in candidate.items() if k!='physical_development'}):
            raise ValueError('Exact retained selected circuit execution required')
        continuation=_stage2_c13_projection_current(root,record,original,witness,parent)
        result=deepcopy(canonical);target=next(c for c in result['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
        target['physical_development']['stage2_c13']=continuation
        contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
        if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Stage-two C13 source does not reopen')
        bundle_transport.encode_bundle_transport(result)
        stripped=deepcopy(result);next(c for c in stripped['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)['physical_development'].pop('stage2_c13')
        if stripped!=canonical:raise ValueError('Stage-two C13 changed retained project or attachments')
        active=True
        def current():
            nonlocal active
            if not active:raise ValueError('Stage-two C13 export operation is closed')
            try:
                cancel();operation.check()
                if pcells!=model.output._pcell_files(record['pdk_source']):raise ValueError('PCell membership changed during publication')
                cancel()
            except BaseException:
                active=False;raise
        try:
            current();yield result,current;current()
        finally:active=False


def _current_routes_projection_current(root,record,original,witness,parent):
    """Three exact positive cells after retained08; no native result inferred."""
    import pya
    from collections import Counter
    from . import amplifier_input_feedback as current,amplifier_two_stage_physical as physical
    access=current.access;matching=access.input_route;c13=matching.feedback
    witness.current();root=Path(root).resolve(strict=True)
    if 'stage2_c13' not in parent or 'current_routes' in parent:raise ValueError('Exact retained08 source required')
    access_record=record['parent'];matching_record=access_record['parent'];old=matching_record['parent']
    old_root=Path(matching_record['source_root']).resolve(strict=True)
    retained={k:v for k,v in parent.items() if k!='stage2_c13'}
    prior=_stage2_c13_projection_current(old_root,old,original,witness,retained)
    if not same(prior,parent['stage2_c13']):raise ValueError('Current source changed retained08 ancestor')
    def layout(path):
        payload=current.first._captured_bytes(witness,path,max_bytes=64*1024**2)
        value=pya.Layout();value.read_bytes(payload);top=value.cell(physical.source.TOP)
        if value.dbu!=.005 or top is None or len(list(value.top_cells()))!=1 or value.top_cell().name!=physical.source.TOP:
            raise ValueError('Exact complete captured five-nanometre PA source required')
        return value,top
    baseline,old_top=layout(old_root/c13.GDS);previous_record=old;stages=[]
    rows=[(matching,matching_record,Path(access_record['source_root']), 'screened_input_matching_access'),
          (access,access_record,Path(record['source_root']),'screened_input_access'),
          (current,record,root,'screened_c13_branches')]
    for index,(module,item,path,status) in enumerate(rows):
        kind,cell,terminals=contract.CURRENT_ROUTE_STAGES[index]
        if (item['schema']!=module.SCHEMA or item['version']!=module.VERSION or item['case']!='positive'
            or item['plan']['status']!=status or item['dbu_um']!=.005 or item['top_cell']!=physical.source.TOP
            or type(item['expected_device_count']) is not int or item['expected_device_count']!=11 or item['parent_transform'] is not None
            or item['source_artifact_id']!=previous_record['artifact_id'] or not same(item['parent'],previous_record)
            or not same(item['source_binding'],parent['source_binding'])
            or any(item[k] is not False for k in ('physical_qualified','rf_qualified','adopted','full_lvs','body_access_qualified',
                'complete_matching_network_connected','external_supply_connected','external_return_connected'))):
            raise ValueError('Exact positive current source stage/parent/claims required')
        if index==1:
            if item['plan']['control_polygon'] is not None:raise ValueError('RF_IN control cannot be a current source')
            actual_terminals=[module.SOURCE,module.LANDING]
        else:
            actual_terminals=item['plan']['terminal_ids']
            if index==2 and (item['plan']['omitted_polygons']!=[] or [p.get('branch') for p in item['plan']['parts']]!=['plus','minus']
                or any(p.get('status')!='screened' for p in item['plan']['parts'])):raise ValueError('Both complete source C13 branches required')
        if actual_terminals!=terminals:raise ValueError('Exact ordered current stage endpoints required')
        kl,top=layout(path/module.GDS);old_instances=list(old_top.each_inst());instances=list(top.each_inst())
        old_cells={baseline.cell(i.cell_index).name:i for i in old_instances};cells={kl.cell(i.cell_index).name:i for i in instances}
        if (len(old_instances)!=17+index or len(old_cells)!=len(old_instances)
            or len(instances)!=18+index or len(cells)!=len(instances) or set(cells)!=set(old_cells)|{cell}):
            raise ValueError('Exact full parent hierarchy plus one current route required')
        for name,previous in old_cells.items():
            instance=cells[name]
            if instance.is_regular_array() or instance.cplx_trans!=previous.cplx_trans:raise ValueError('Current source moved retained geometry')
            physical.source.exact._equal(physical.source.exact._observed(kl,kl.cell(instance.cell_index),pya.Trans()),
                physical.source.exact._observed(baseline,baseline.cell(previous.cell_index),pya.Trans()))
        instance=cells[cell]
        if instance.is_regular_array() or instance.cplx_trans!=pya.ICplxTrans(pya.Trans()):raise ValueError('Current route local frame changed')
        expected={}
        for polygon in item['plan']['new_polygons']:
            _,layer,datatype=polygon['layer_id'].split(':');key=(int(layer),int(datatype))
            expected[key]=expected.get(key,pya.Region())+module.base._region(polygon,.005)
        source_cell=kl.cell(instance.cell_index)
        physical.source.exact._equal(physical.source.exact._observed(kl,source_cell,pya.Trans()),(expected,Counter()))
        masks,labels=physical.source.exact._observed(baseline,old_top,pya.Trans());combined={k:r.dup() for k,r in masks.items()}
        for key,region in expected.items():combined[key]=combined.get(key,pya.Region())+region
        physical.source.exact._equal(physical.source.exact._observed(kl,top,pya.Trans()),(combined,labels))
        polygons,texts=physical._portable_cell(kl,source_cell,cell)
        stages.append(dict(kind=kind,artifact_id=item['artifact_id'],parent_artifact_id=previous_record['artifact_id'],
            parent_native_binding=deepcopy(item['source_request_binding']),terminal_ids=deepcopy(terminals),
            route=dict(id=cell,source_kind=kind,polygons=polygons,texts=texts)))
        baseline,old_top,previous_record=kl,top,item
    landing=access_record['plan']['landing']
    if (landing['id']!=access.LANDING or landing['layer']!='TopMetal1' or landing['gds_layer']!=126 or landing['datatype']!=0
        or landing['holes_um']!=[] or landing['circuit_binding']['net']!='RF_IN'
        or landing['circuit_binding']['physical_net_verified'] is not False):raise ValueError('Exact source-recorded finite RF_IN face required')
    pin=dict(id=landing['id'],layer=landing['layer'],gds_layer=126,datatype=0,
        polygon_dbu=[[physical.source.exact._units(v,.005) for v in p] for p in landing['polygon_um']],net='RF_IN',is_wave_port=False)
    points=[[prior['bounds_dbu'][0],prior['bounds_dbu'][1]],[prior['bounds_dbu'][2],prior['bounds_dbu'][3]],*pin['polygon_dbu']]
    for stage in stages:
        for p in stage['route']['polygons']:points.extend(q for r in [p['hull_dbu'],*p['holes_dbu']] for q in r)
    result=dict(version=contract.CURRENT_ROUTES_VERSION,artifact_id=record['artifact_id'],parent_artifact_id=prior['artifact_id'],
        source_binding=deepcopy(record['source_binding']),stages=stages,access_terminals=[pin],source_layers=deepcopy(parent['source_layers']),
        bounds_dbu=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)],
        coordinate_frame=parent['coordinate_frame'],parent_transform=None,verification=deepcopy(physical.VERIFICATION),
        physical_qualified=False,rf_qualified=False,adopted=False,native_connectivity_established=False,complete_pa_connected=False)
    witness.current();return result


def extend_current_routes_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01'):
    """Append source-only current routed PA, preserving all old views and evidence."""
    with _current_routes_development(bundle,interstage_root=interstage_root,comparison_id=comparison_id) as (result,_):
        return result


@contextmanager
def _current_routes_development(bundle,*,interstage_root,comparison_id='two_stage_band_comparison_01',
                                  publication_root=None,cancelled=None):
    """Own the existing C13 source operation through publication."""
    from metaclaw_core.rfdesign import bundle_transport
    from . import amplifier_input_feedback as route
    if cancelled is not None and not callable(cancelled):raise TypeError('Cancellation must be callable')
    def cancel():
        if cancelled is not None and cancelled():raise InterruptedError('Current routed PA export cancelled; partial output retained')
    cancel();canonical=bundle_transport.bounded_bundle_tree(bundle_transport.decode_bundle_transport(bundle))
    if has_errors(delivery.reopen_bundle(canonical)['issues']):raise ValueError('Input bundle does not reopen')
    entry=canonical.get('circuit_diagnostics',{}).get(comparison_id)
    if entry is None:raise ValueError('Retained circuit comparison required')
    root=route._path(interstage_root)
    with route._record_operation(root,cancelled=cancelled) as operation:
        record=operation.verify(root);original=operation._original;witness=operation._witness
        cancel();operation.check()
        if publication_root is not None:route.base._destination(publication_root,witness)
        matching=route._matching(record['parent']);identifier=matching['selected_request']['development_artifact_id']
        candidates=[c for c in entry.get('cmim_candidates',[]) if c['id']==identifier]
        if len(candidates)!=1 or 'physical_development' not in candidates[0]:raise ValueError('Exact selected matching geometry required')
        candidate=candidates[0];parent=candidate['physical_development']
        if 'stage2_c13' not in parent or 'current_routes' in parent:raise ValueError('Retained second-source continuation required')
        if (original['artifact_id']!=entry['physical_development']['artifact_id'] or not same(original['source_report'],entry['reports'][0])):
            raise ValueError('Exact retained original baseline source/report required')
        model=route.first.matching.match;pcells=model.output._pcell_files(record['pdk_source'])
        if any(Path(path).resolve() not in witness.files for _,path in pcells):raise ValueError('PCell source differs from operation')
        selected=Path(matching['selected_root']).resolve(strict=True);report=model.parse(selected);operation.check()
        if (not same(report['request'],matching['selected_request']) or not same(report['execution_receipt'],matching['selected_execution_receipt'])
            or _cmim_candidate(report,selected)!={k:v for k,v in candidate.items() if k!='physical_development'}):
            raise ValueError('Exact retained selected circuit execution required')
        continuation=_current_routes_projection_current(root,record,original,witness,parent)
        result=deepcopy(canonical);target=next(c for c in result['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)
        target['physical_development']['current_routes']=continuation
        contract.validate_entries(result['circuit_diagnostics'],project=result['project'])
        if has_errors(delivery.reopen_bundle(result)['issues']):raise ValueError('Current routed PA source does not reopen')
        bundle_transport.encode_bundle_transport(result)
        stripped=deepcopy(result);next(c for c in stripped['circuit_diagnostics'][comparison_id]['cmim_candidates'] if c['id']==identifier)['physical_development'].pop('current_routes')
        if stripped!=canonical:raise ValueError('Current routed PA changed retained project or attachments')
        active=True
        def current():
            nonlocal active
            if not active:raise ValueError('Current routed PA export operation is closed')
            try:
                cancel();operation.check()
                if pcells!=model.output._pcell_files(record['pdk_source']):raise ValueError('PCell membership changed during publication')
                cancel()
            except BaseException:
                active=False;raise
        try:
            current();yield result,current;current()
        finally:active=False
