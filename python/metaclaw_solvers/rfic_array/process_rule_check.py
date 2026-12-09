"""Source-bound official IHP process-rule subsets, using the existing campaign.

Preparing stages files only. Running requires the existing received authority
and completion policy; both the version probe and check own recorded processes.
No rule violation count grants RF, device, body or fabrication qualification.
"""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
import re
import shutil
import uuid
import xml.etree.ElementTree as ET
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import extraction_profile,engineering_campaign

SCHEMA='metahz.ihp-process-rule-plan/1'
RESULT='metahz.ihp-process-rule-result/1'
MEMORY=2*1024**3
MAX_FILE=64*1024**2
RULE_SETS={
    'topmetal2_topvia2':['topmetal2','topvia2'],
    'access_beol':['metal1','metaln','via1','vian','topvia1','topmetal1','topvia2','topmetal2'],
    'main_core':['main'],
}
MANDATORY=['TM2.a','TM2.b','TV2.a','TV2.b','TV2.c','TV2.d']


def _file(root,relative):
    root=Path(root).resolve(strict=True);path=(root/relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size>MAX_FILE:
        raise ValueError('Missing, escaped or oversized process-rule file: '+str(relative))
    return path


def closure(root):
    """Exact transitive vendor %include closure; no deck rewriting."""
    root=Path(root).resolve(strict=True);todo=['ihp-sg13g2.drc'];found={}
    while todo:
        relative=todo.pop()
        if relative in found:continue
        if len(found)>=256:raise ValueError('Unexpected process deck closure size')
        path=_file(root,relative);text=path.read_text(encoding='utf-8')
        found[relative]=path
        for line in text.splitlines():
            if '%include' not in line:continue
            match=re.fullmatch(r'\s*#\s*%include\s+([-a-zA-Z0-9_./]+)\s*',line)
            if not match:raise ValueError('Unsupported vendor include directive')
            target=(path.parent/match[1]).resolve()
            # KLayout resolves these runset includes relative to the including file.
            if not target.is_relative_to(root):raise ValueError('Process deck include escapes closure')
            todo.append(target.relative_to(root).as_posix())
    found['rule_decks/sg13g2_tech_default.json']=_file(root,'rule_decks/sg13g2_tech_default.json')
    return found


def options(rule_set,root,top_cell):
    if rule_set not in RULE_SETS:raise ValueError('Unknown reviewed process-rule selection')
    root=Path(root).resolve();subset=rule_set!='main_core'
    return {'input':str(root/'input.gds'),'topcell':top_cell,'report':str(root/'result.lyrdb'),
        'log':str(root/'native.log'),'run_mode':'flat','threads':'1','tables':' '.join(RULE_SETS[rule_set]),
        'drc_json':str(root/'technology.json'),'drc_json_default':str(root/'deck/rule_decks/sg13g2_tech_default.json'),
        'no_feol':str(subset).lower(),'no_beol':str(subset).lower(),
        'no_forbidden':str(subset).lower(),'no_pin':str(subset).lower(),
        'no_offgrid':str(subset).lower(),'no_angle':str(subset).lower(),
        'no_recommended':'false','precheck_drc':'false','density':'false',
        'disable_extra_rules':'true','density_sanity':'false'}


def command(executable,root,top_cell,rule_set):
    result=[str(executable),'-b','-r',str(Path(root).resolve()/'deck/ihp-sg13g2.drc')]
    for key,value in options(rule_set,root,top_cell).items():result+=['-rd',key+'='+value]
    return result


def prepare(layout,destination,*,top_cell,profile,rule_set,source_binding,scope):
    """Freeze original GDS, process files and explicit table selection, no run."""
    if scope not in ('process_fixture','ch_00','learning_component','rfic_component'):
        raise ValueError('Explicit reviewed component/fixture scope required')
    if not isinstance(top_cell,str) or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*',top_cell) is None:
        raise ValueError('Explicit safe source top cell required')
    if not isinstance(source_binding,dict) or set(source_binding)!={'project_id','design_id','design_revision_id','architecture','artifact_id','component_id'}:
        raise ValueError('Complete source revision/artifact/component binding required')
    for key,value in source_binding.items():identifier(value,key)
    profile=extraction_profile.validate_profile(profile)
    source=Path(profile['source_root']).resolve().parent/'drc'
    files=closure(source)
    tech=source.parent.parent/'python/sg13g2_pycell_lib/sg13g2_tech_mod.json'
    versions=source.parents[4]/'versions.txt'
    if not tech.is_file() or not versions.is_file():raise FileNotFoundError('Retained vendor rule JSON/version manifest required')
    declared=[line.split()[1] for line in versions.read_text().splitlines() if line.split()[:1]==['klayout']]
    if declared!=['0.30.5'] or profile['expected_engine_version']!='KLayout 0.30.5':
        raise ValueError('Vendor/extraction profile engine version differs from admitted0.30.5')
    layout=Path(layout).resolve(strict=True)
    if layout.suffix.lower()!='.gds' or layout.stat().st_size>MAX_FILE:raise ValueError('Bounded original GDS required')
    from .extraction_request import inspect_layout
    geometry=inspect_layout(layout,top_cell)
    root=Path(destination).resolve();opts=options(rule_set,root,top_cell)
    root.mkdir(parents=True,exist_ok=False);(root/'deck').mkdir()
    for relative,path in files.items():
        target=root/'deck'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    shutil.copyfile(tech,root/'technology.json');shutil.copyfile(versions,root/'versions.txt')
    shutil.copyfile(layout,root/'input.gds')
    plan={'schema':SCHEMA,'id':'process_rule_'+uuid.uuid4().hex,'job_dir':str(root),
        'profile':deepcopy(profile),'source_binding':deepcopy(source_binding),'scope':scope,'top_cell':top_cell,
        'source_layout':str(layout),'source_geometry':geometry,'source_deck':str(source),
        'source_technology':str(tech),'source_versions':str(versions),'deck_files':sorted(files),
        'rule_set':rule_set,'options':opts,'command':command(profile['executable'],root,top_cell,rule_set),
        'expected_engine_version':'KLayout 0.30.5','timeout_seconds':None,'memory_bytes':MEMORY,
        'physical_qualified':False,'full_signoff':False,
        'excluded':['Separate density deck','Separate maximal/extra rules deck','Separate antenna deck',
            'Foundry signoff qualification','LVS','RF/model validity'],
        'input_modified':False,'deck_modified':False}
    yaml_io.write_yaml(root/'process-rule-plan.yaml',plan);validate(plan)
    return plan


def validate(plan):
    if plan.get('schema')!=SCHEMA or plan.get('physical_qualified') is not False or plan.get('full_signoff') is not False:
        raise ValueError('Unqualified source-bound process-rule plan required')
    root=Path(plan['job_dir']).resolve(strict=True)
    if not same(yaml_io.read_yaml(root/'process-rule-plan.yaml',max_bytes=MAX_FILE),plan):raise ValueError('Persisted process plan changed')
    profile=extraction_profile.validate_profile(plan['profile'])
    source=Path(profile['source_root']).resolve().parent/'drc'
    if source!=Path(plan['source_deck']).resolve():raise ValueError('Process deck source differs from profile')
    if (Path(plan['source_technology']).resolve()!=source.parent.parent/'python/sg13g2_pycell_lib/sg13g2_tech_mod.json'
            or Path(plan['source_versions']).resolve()!=source.parents[4]/'versions.txt'):
        raise ValueError('Rule values/version source differs from official process source')
    files=closure(source)
    if sorted(files)!=plan['deck_files']:raise ValueError('Process deck closure changed')
    for relative,path in files.items():
        if path.read_bytes()!=_file(root/'deck',relative).read_bytes():raise ValueError('Staged vendor deck differs: '+relative)
    for src,target in (('source_layout','input.gds'),('source_technology','technology.json'),('source_versions','versions.txt')):
        if Path(plan[src]).read_bytes()!=_file(root,target).read_bytes():raise ValueError('Staged source input changed: '+target)
    if (plan['options']!=options(plan['rule_set'],root,plan['top_cell'])
            or plan['command']!=command(profile['executable'],root,plan['top_cell'],plan['rule_set'])
            or plan['expected_engine_version']!='KLayout 0.30.5' or plan['timeout_seconds'] is not None
            or type(plan['memory_bytes']) is not int or plan['memory_bytes']!=MEMORY):
        raise ValueError('Changed process-rule execution contract')
    return root


def _completed(receipt,command,job,operation,subject):
    charge=receipt.get('ledger_receipt',{});resource=charge.get('resources',{});tree=receipt.get('process_tree',{})
    if (receipt.get('status')!='PROCESS_COMPLETED' or receipt.get('command')!=command
            or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0
            or charge.get('family')!='static_device_extraction' or charge.get('worker_completion_status')!='stopped'
            or charge.get('status')!='process_completed'
            or resource.get('operation')!=operation or resource.get('subject')!=subject
            or resource.get('job_dir')!=str(job) or resource.get('command')!=command
            or resource.get('requested_memory_bytes')!=MEMORY
            or receipt.get('execution_policy',{}).get('deadline')!={'mode':'unbounded'}
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Actual successful stopped owned process required')


def parse_report(report,*,top_cell,source_layout,expected_deck=None,native_log=None):
    data=Path(report).read_bytes()
    if len(data)>MAX_FILE or b'<!DOCTYPE' in data.upper() or b'<!ENTITY' in data.upper():
        raise ValueError('Bounded entity-free native report required')
    tree=ET.fromstring(data)
    if tree.tag!='report-database':raise ValueError('Actual KLayout report database required')
    for name in ('top-cell','original-file','categories','cells','items'):
        if len(tree.findall(name))!=1:raise ValueError('Unique native report section required: '+name)
    original_text=tree.findtext('original-file','')
    original=None
    if original_text:
        original=Path(original_text)
        if not original.is_absolute():original=Path(report).resolve().parent/original
    if tree.findtext('top-cell')!=top_cell or original is not None and original.resolve()!=Path(source_layout).resolve():
        raise ValueError('Native report top/source differs')
    generator=tree.findtext('generator')
    if expected_deck is not None:
        if len(tree.findall('generator'))!=1:raise ValueError('Unique actual report generator required')
        # KLayout RDB encodes the quoted script path with backslash escaping.
        encoded=str(Path(expected_deck).resolve()).replace('\\','\\\\').replace("'","\\'")
        if generator!="drc: script='"+encoded+"'":raise ValueError('Native report generator differs from staged vendor deck')
        if not isinstance(native_log,str):raise ValueError('Native input/output log binding required')
        markers=[('Starting running IHP-SG13G2 KLayout DRC runset on ',str(Path(source_layout).resolve())),
            ('IHP-SG13G2 KLayout DRC runset output at: ',str(Path(report).resolve()))]
        for prefix,expected in markers:
            observed=[line.split(prefix,1)[1] for line in native_log.splitlines() if prefix in line]
            if observed!=[expected]:raise ValueError('Native input/output log source binding differs')
    elif not original_text:
        raise ValueError('Absent native original-file requires owned command, generator and log binding')
    categories={}
    for category in tree.find('categories'):
        if category.tag!='category' or category.find('categories') is not None and len(category.find('categories')):
            raise ValueError('Only actual flat vendor categories reviewed')
        name=category.findtext('name')
        if not name or name in categories:raise ValueError('Unique named native rule categories required')
        categories[name]=category.findtext('description','')
    cells={cell.findtext('name') for cell in tree.find('cells') if cell.tag=='cell'}
    counts=Counter()
    for item in tree.find('items'):
        if item.tag!='item':raise ValueError('Unknown native report item')
        category=item.findtext('category','')
        if category.startswith("'") and category.endswith("'"):category=category[1:-1]
        if category not in categories or item.findtext('cell') not in cells or item.find('values') is None:
            raise ValueError('Native item lacks known rule/cell/marker values')
        counts[category]+=1
    return {'violation_count':sum(counts.values()),'category_counts':{name:counts[name] for name in sorted(categories)},
        'category_descriptions':categories,'native_top_cell':top_cell,'physical_qualified':False,
        'native_source_provenance':{'original_file':original_text or None,'generator':generator,
            'original_file_status':'REPORTED' if original_text else 'NOT_REPORTED_BY_NATIVE',
            'input_binding':'EXACT_GENERATOR_AND_NATIVE_LOG' if expected_deck is not None else 'REPORT_ORIGINAL_FILE_ONLY'}}


def collect(plan):
    root=validate(plan);operation='fixture_process_check' if plan['scope']=='process_fixture' else 'channel_process_check'
    version_command=[plan['profile']['executable'],'-b','-v'];probe=root/'version-probe'
    version=yaml_io.read_yaml(probe/'execution.yaml',max_bytes=MAX_FILE)
    _completed(version,version_command,probe,'native_tool_probe',plan['scope'])
    text=(probe/'stdout.log').read_text(encoding='utf-8').strip()
    if text!=plan['expected_engine_version']:raise ValueError('Actual process-rule executable version mismatch')
    receipt=yaml_io.read_yaml(root/'execution.yaml',max_bytes=MAX_FILE)
    base={'schema':RESULT,'plan_id':plan['id'],'source_binding':deepcopy(plan['source_binding']),
        'rule_set':plan['rule_set'],'tables':RULE_SETS[plan['rule_set']],'physical_qualified':False,
        'fabrication_ready':False,'full_signoff':False,'excluded':plan['excluded'],
        'execution_status':receipt.get('status'),'rule_status':'NOT_EVALUATED','violation_count':None}
    if receipt.get('status')!='PROCESS_COMPLETED' or receipt.get('exit_code')!=0:return base
    _completed(receipt,plan['command'],root,operation,plan['scope'])
    log=_file(root,'native.log').read_text(encoding='utf-8')
    expected="KLayout DRC run for tables '"+' '.join(RULE_SETS[plan['rule_set']])+"' completed in "
    if expected not in log or any(re.search(r'Executing rule '+re.escape(rule)+r'(?:\s|$)',log) is None for rule in MANDATORY):
        raise ValueError('Native log lacks completed selected rules')
    if re.search(r'(?im)(?:^|\s)(?:ERROR|FATAL|Error reading)\b',log):raise ValueError('Native process-rule log contains error')
    parsed=parse_report(_file(root,'result.lyrdb'),top_cell=plan['top_cell'],source_layout=root/'input.gds',
        expected_deck=root/'deck/ihp-sg13g2.drc',native_log=log)
    if not set(MANDATORY)<=set(parsed['category_counts']):raise ValueError('Report lacks mandatory selected rule categories')
    base.update(parsed,rule_status='VIOLATIONS' if parsed['violation_count'] else 'NO_VIOLATIONS_IN_SELECTED_SCOPE',
        raw_refs={'report':str(root/'result.lyrdb'),'log':str(root/'native.log'),'execution':str(root/'execution.yaml')})
    return base


def run(plan,*,ledger,authority_ref,cancelled=lambda:False):
    root=validate(plan)
    resolved=engineering_campaign.resolve_execution(ledger,authority_ref,'static_device_extraction',None)
    if resolved['deadline']!={'mode':'unbounded'}:raise ValueError('Persisted completion policy required')
    version_command=[plan['profile']['executable'],'-b','-v']
    engineering_campaign.run_command(ledger,authority_ref=authority_ref,family='static_device_extraction',
        case=plan['id']+'_version',command=version_command,job_dir=root/'version-probe',timeout_seconds=None,
        memory_bytes=MEMORY,operation='native_tool_probe',subject=plan['scope'],cancelled=cancelled)
    probe=yaml_io.read_yaml(root/'version-probe/execution.yaml',max_bytes=MAX_FILE)
    _completed(probe,version_command,root/'version-probe','native_tool_probe',plan['scope'])
    if (root/'version-probe/stdout.log').read_text(encoding='utf-8').strip()!=plan['expected_engine_version']:
        raise ValueError('Native version mismatch; no process-rule check launched')
    validate(plan)
    engineering_campaign.run_command(ledger,authority_ref=authority_ref,family='static_device_extraction',
        case=plan['id'],command=plan['command'],job_dir=root,timeout_seconds=None,memory_bytes=MEMORY,
        operation='fixture_process_check' if plan['scope']=='process_fixture' else 'channel_process_check',
        subject=plan['scope'],cancelled=cancelled)
    result=collect(plan);yaml_io.write_yaml(root/'process-rule-result.yaml',result);return result


def prepare_fixtures(pdk_source,destination):
    """Independent official-rule metal specimens; never claim a device fixture."""
    import pya
    source=Path(pdk_source).resolve(strict=True);drc=source.parent.parent/'tech/drc'
    technology=json.loads((source/'sg13g2_tech_mod.json').read_text())['drc_rules']
    default=json.loads((drc/'rule_decks/sg13g2_tech_default.json').read_text())['drc_rules']
    rules={**default,**technology}
    values={k:Decimal(str(rules[k])) for k in ('TM2_a','TV2_a','TV2_c','TV2_d')}
    grid=Decimal(str(json.loads((source/'sg13g2_tech.json').read_text())['techParams']['grid']))
    layer_text=(drc/'rule_decks/layers_def.drc').read_text()
    layers={}
    for symbol in ('topmetal1_drw','topmetal2_drw','topvia2_drw'):
        matches=re.findall(r'(?m)^\s*'+symbol+r'\s*=\s*get_polygons\(\s*(\d+)\s*,\s*(\d+)\s*\)',layer_text)
        if len(matches)!=1:raise ValueError('Exact official process fixture layer required: '+symbol)
        layers[symbol]=tuple(map(int,matches[0]))
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False);records=[]
    for variant in ('positive','narrow_tm2','under_enclosed_tv2'):
        folder=root/variant;folder.mkdir();layout=pya.Layout();layout.dbu=float(grid);top=layout.create_cell('PROCESS_RULE_FIXTURE')
        def db(v):
            value=Decimal(str(v))/grid
            if value!=value.to_integral_value():raise ValueError('Fixture is off source fabrication grid')
            return int(value)
        def rectangle(layer,x0,y0,x1,y1):top.shapes(layout.layer(*layers[layer])).insert(pya.Box(db(x0),db(y0),db(x1),db(y1)))
        width=values['TM2_a']-(2*grid if variant=='narrow_tm2' else 0)
        rectangle('topmetal2_drw',0,0,width,10)
        via=values['TV2_a'];lower=via+2*values['TV2_c'];upper=max(values['TM2_a'],via+2*values['TV2_d'])
        if variant=='under_enclosed_tv2':lower-=4*grid
        rectangle('topvia2_drw',20,0,20+via,via)
        rectangle('topmetal1_drw',20-(lower-via)/2,-(lower-via)/2,20+via+(lower-via)/2,via+(lower-via)/2)
        rectangle('topmetal2_drw',20-(upper-via)/2,-(upper-via)/2,20+via+(upper-via)/2,via+(upper-via)/2)
        layout.write(str(folder/'layout.gds'))
        expectation={'schema':'metahz.ihp-rule-fixture/1','id':'ihp_rule_'+variant,'variant':variant,
            'top_cell':top.name,'rule_set':'topmetal2_topvia2','positive_requires_zero_violations':variant=='positive',
            'required_violating_category':None if variant=='positive' else 'TM2.a' if variant=='narrow_tm2' else 'TV2.c',
            'source_rules_um':{k:str(v) for k,v in values.items()},'source_grid_um':str(grid),
            'source_layers':{k:list(v) for k,v in layers.items()},'source_technology':str(source/'sg13g2_tech_mod.json'),
            'scope':'Isolated source-metal rule fixtures only; no primitive/device/body/extractor qualification',
            'physical_qualified':False,'defined_before_native_observation':True}
        yaml_io.write_yaml(folder/'expectation.yaml',expectation);records.append({'folder':str(folder),'expectation':expectation})
    return records


def assess_fixture(expectation,result):
    """Apply frozen positive/negative intent to an already collected rule result."""
    variant=expectation.get('variant')
    category={'positive':None,'narrow_tm2':'TM2.a','under_enclosed_tv2':'TV2.c'}.get(variant)
    if (variant not in ('positive','narrow_tm2','under_enclosed_tv2')
            or expectation.get('schema')!='metahz.ihp-rule-fixture/1'
            or expectation.get('rule_set')!='topmetal2_topvia2'
            or expectation.get('required_violating_category')!=category
            or expectation.get('positive_requires_zero_violations') is not (variant=='positive')
            or result.get('schema')!=RESULT or result.get('rule_set')!=expectation['rule_set']):
        raise ValueError('Exact independent process-rule fixture/result scope required')
    executed=result.get('execution_status')=='PROCESS_COMPLETED'
    count=result.get('violation_count')
    valid=executed and type(count) is int and count>=0
    if variant=='positive':passed=valid and count==0 and result.get('rule_status')=='NO_VIOLATIONS_IN_SELECTED_SCOPE'
    else:
        marked=result.get('category_counts',{}).get(category)
        passed=valid and result.get('rule_status')=='VIOLATIONS' and type(marked) is int and marked>0
    return {'fixture_id':expectation['id'],'assertion':'PASS' if passed else 'FAIL' if executed else 'NOT_EVALUATED',
        'intended_rule_verdict':'PASS' if variant=='positive' else 'FAIL',
        'defect_observed':passed if variant!='positive' else None,
        'scope':'Selected official metal-rule control only; no device, extractor or fabrication qualification',
        'physical_qualified':False,'fabrication_ready':False}
