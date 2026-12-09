"""Read-only, finite LF3 native-close cache reindexing proof.

This module never copies private ASOL into public ASOL and never edits a native
file. It compares a native-produced copy against the still-protected original.
Payload identity is checked directly; no model, field or convergence is inferred.
"""
from pathlib import Path
import re
from . import quantities as q

SCHEMA = 'metaclaw.coax-lf-native-copy-transition/1'
PUBLIC = 'CanonicalDesign.aedtresults/HFSSDesign1.asol'
PRIVATE = PUBLIC + '_priv'
REMOVED = {PRIVATE, 'CanonicalDesign.aedtresults/.HFSSDesign1.asol.semaphore',
           'CanonicalDesign.aedtresults/.HFSSDesign1.asol_priv.semaphore'}


def require(ok, text):
    if not ok:
        raise ValueError('LF3 native reindex: '+text)


def same_bytes(a, b):
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open('rb') as left, b.open('rb') as right:
        while True:
            x, y = left.read(1024*1024), right.read(1024*1024)
            if x != y:
                return False
            if not x:
                return True


def _tokens(raw):
    """Comma-separated native records, with explicitly quoted escaped strings."""
    result=[]; start=0; quoted=False; escaped=False
    for index,char in enumerate(raw):
        if escaped:
            escaped=False
        elif char=='\\' and quoted:
            escaped=True
        elif char=="'":
            quoted=not quoted
        elif char==',' and not quoted:
            result.append(raw[start:index].strip()); start=index+1
    require(not quoted and not escaped,'Unclosed native literal')
    result.append(raw[start:].strip())
    require(all(result),'Empty native record member')
    return result


def _value(raw, *, frequency=False):
    if raw in ('true','false'):
        return ('bool',raw=='true')
    if raw.startswith("'"):
        require(raw.endswith("'"),'Unclosed native string')
        value=raw[1:-1].replace("\\'", "'")
        # These are the only postprocessing variables in this fixed source.
        if value.startswith('postCoax'):
            pairs=re.findall(r"(postCoaxP[12])='([^']+)'",value)
            if pairs:
                remaining=re.sub(r"postCoaxP[12]='[^']+'",'',value)
                require(not remaining.strip() and len(pairs)==2 and len(dict(pairs))==2,
                        'Postprocessing variation roster differs')
                values=[]
                for name,literal in sorted(pairs):
                    parsed=q.parse_quantity(literal,dimension='power')
                    require(parsed is not None,'Invalid postprocessing power/unit')
                    values.append((name,parsed[0]*parsed[3]))
                return ('postprocessing-power-variation',tuple(values))
        return ('string',value)
    parsed=q.parse_quantity(raw,dimension='frequency' if frequency else 'dimensionless',
                            default_unit='Hz' if frequency else None)
    if parsed is not None:
        return ('frequency-hz' if frequency else 'number',parsed[0]*parsed[3])
    require(not re.match(r'(?i)^[+\-]?(?:\d|\.\d|nan\b|inf\b)',raw),
            'Nonfinite, underflow or malformed numeric native literal')
    raise ValueError('LF3 native reindex: Unknown native literal '+raw)


def _row(raw):
    match=re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)\((.*)\)',raw)
    if match:
        name,body=match.groups();members=[]
        for token in _tokens(body):
            named=re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)=(.*)',token)
            key,value=(named[1],named[2]) if named else ('',token)
            members.append((key,_value(value,frequency=name in ('Frequencies',))))
        return ('record',name,tuple(members))
    match=re.fullmatch(r"((?:'[^\n]*')|[A-Za-z_][A-Za-z_0-9]*)=(.*)",raw)
    require(match is not None,'Unknown native ASOL row: '+raw[:1024])
    key,value=match.groups()
    return ('property',key,_value(value,frequency=key=='Frequency'))


def asol_blocks(path):
    """Parse only bounded textual native metadata, without evaluating code."""
    require(path.is_file() and 0<path.stat().st_size<=1024*1024,'Bounded ASOL required')
    text=path.read_text(encoding='utf-8-sig'); stack=[];roots=[]
    for raw in text.splitlines():
        line=raw.strip()
        if not line:
            continue
        begin=re.fullmatch(r"\$begin '([^']+)'",line)
        end=re.fullmatch(r"\$end '([^']+)'",line)
        if begin:
            node={'name':begin[1],'rows':[],'children':[]}
            if stack:stack[-1]['children'].append(node)
            else:roots.append(node)
            stack.append(node)
        elif end:
            require(stack and stack[-1]['name']==end[1],'Unbalanced native ASOL')
            stack.pop()
        else:
            require(stack,'Native row outside a block')
            # Header indexes/timestamps are writer bookkeeping, not data.
            if stack[0]['name']=='$base_index$':
                require(re.fullmatch(r'(?:all_levels|version)=\d+|time\(year=\d+, month=\d+, day=\d+, hour=\d+, min=\d+, sec=\d+\)|\$index\$\(pos=\d+, lin=\d+, lvl=\d+\)',line)is not None,
                    'Unknown writer header bookkeeping')
            else:
                if line.startswith(('$base_index$','$index$')):
                    require(re.fullmatch(r'\$(?:base_index|index)\$\(pos=\d+, lin=\d+, lvl=\d+\)',line)is not None,
                        'Malformed native bookkeeping index')
                else:stack[-1]['rows'].append(_row(line))
    require(not stack,'Unclosed native ASOL')
    def index_node(node):
        require(node['name']=='$index$','Unknown writer index nesting')
        for row in node['rows']:
            require(row[0]=='record' and re.fullmatch(r'SolutionBlock[145678]|BlockMapName',row[1])
                and [k for k,_ in row[2]]==['pos','lin','lvl']
                and all(v[0]=='number' and v[1]>=0 and q.integer_equal(v[1],int(v[1]))for _,v in row[2]),
                'Unknown writer index record')
        for child in node['children']:index_node(child)
    for root in roots:
        if root['name']=='$index$':index_node(root)
        if root['name']=='$base_index$':
            require([v['name']for v in root['children']]==['properties','$base_index$'],
                'Unknown native writer header blocks')
    relevant=[v for v in roots if v['name']not in ('$base_index$','$index$')]
    require(len({v['name']for v in relevant})==len(relevant),'Duplicate top-level native block')
    return {v['name']:v for v in relevant}


def _canonical(node):
    return (node['name'],tuple(node['rows']),tuple(_canonical(v)for v in node['children']))


def _property(node,key):
    values=[row[2] for row in node['rows']if row[:2]==('property',key)]
    require(len(values)==1,'One native property required: '+key)
    return values[0]


def _integer_property(node,key,expected):
    value=_property(node,key)
    require(value[0]=='number' and q.integer_equal(value[1],expected),'Native identity changed: '+key)


def _children(node,name):
    return [v for v in node['children']if v['name']==name]


def _only_child(node,name):
    values=_children(node,name);require(len(values)==1,'One native block required: '+name)
    return values[0]


def metadata_transition(original, copied):
    before_public=asol_blocks(original/PUBLIC);before_private=asol_blocks(original/PRIVATE)
    after=asol_blocks(copied/PUBLIC)
    public_names={'BlockMapName','SolutionBlock1','SolutionBlock4','SolutionBlock5','SolutionBlock6','SolutionBlock7','SolutionBlock8'}
    require(set(before_public)==set(after)==public_names and set(before_private)==public_names-{'SolutionBlock6','SolutionBlock7'},
        'Exact retained public/private/native block inventory required')
    def retained_subset(older,newer):
        rows=older['rows']
        if older['name']=='SolutionBlock1':
            _integer_property(older,'NextUniqueID',132);_integer_property(newer,'NextUniqueID',225)
            _integer_property(older,'VersionID2',67);_integer_property(newer,'VersionID2',0)
            rows=[row for row in rows if row[:2]not in [('property','NextUniqueID'),('property','VersionID2')]]
        require(older['name']==newer['name'] and all(row in newer['rows']for row in rows),
            'Earlier public metadata conflicts with retained private state')
        for child in older['children']:
            matches=[v for v in newer['children']if v['name']==child['name']]
            require(matches,'Earlier public metadata child lost')
            if len(matches)==1:retained_subset(child,matches[0])
            else:require(any(_canonical(child)==_canonical(v)for v in matches),'Ambiguous changed repeated public child')
    for name in set(before_public)&set(before_private)-{'BlockMapName'}:
        retained_subset(before_public[name],before_private[name])
    expected={**before_public,**before_private}
    require(set(after)==set(expected),'Native solution/header block roster changed')
    for name,value in expected.items():
        if name=='BlockMapName':
            union={}
            for source in [before_public[name],before_private[name]]:
                require(not source['children'],'Unknown BlockMap nesting')
                for row in source['rows']:
                    require(row[0]=='property','Unknown BlockMap record')
                    key=row[1]
                    require(key not in union or union[key]==row[2],'Conflicting original BlockMap binding')
                    union[key]=row[2]
            require(not after[name]['children'] and len(after[name]['rows'])==len(union)
                    and {v[1]:v[2]for v in after[name]['rows']}==union,
                    'Native block-reference union changed')
        else:
            require(_canonical(value)==_canonical(after[name]),'Native metadata semantic change: '+name)
    setup=after['SolutionBlock8'];header=after['SolutionBlock1']
    require(_property(setup,'SimSetupName')==('string','coax_full_network')
        and _property(header,'CircuitName')==('string','HFSSDesign1'),'Native setup/design identity changed')
    for node,key,value in [(setup,'SimSetupID',48),(setup,'VersionID',66),(header,'VersionID',66)]:
        _integer_property(node,key,value)
    states={}
    for name,identifier in [('SolutionBlock4',49),('SolutionBlock5',50),
                             ('SolutionBlock6',58),('SolutionBlock7',60)]:
        node=after[name];_integer_property(node,'SolutionID',identifier);_integer_property(node,'V',66)
        states[name]=_only_child(node,'States')['rows']
    require(states['SolutionBlock4']==states['SolutionBlock5'] and len(states['SolutionBlock5'])==1,
            'Adaptive completed-state binding differs')
    require(states['SolutionBlock5'][0]==('record','F',(('VID',('number',51.)),('Ver',('number',66.)))),
            'Exact physical variation/version completed-state required')
    require(states['SolutionBlock6']==states['SolutionBlock7']==[],
            'A native sweep state cannot be manufactured by reopening')
    for name in ['SolutionBlock4','SolutionBlock5']:
        frequencies=[row for row in _only_child(after[name],'Definition')['rows']
                     if row[:2]==('record','Frequencies')]
        require(len(frequencies)==1 and frequencies[0][2]==
                (('',('frequency-hz',1e8)),('',('frequency-hz',14.01e9))),
                'Original two-frequency adaptive definition changed')
    field_maps=[row for row in _only_child(after['SolutionBlock5'],'Fields')['rows']
                if row[:2]==('record','IDDblMap')]
    require(len(field_maps)==1 and field_maps[0][2]==
            (('',('number',195.)),('',('number',14.01e9)),('',('number',196.)),('',('number',1e8))),
            'Original exact field-ID/Hz map changed')
    variation=_only_child(header,'VariationIDs')['rows']
    require(variation==[('record','Map',(('V',('string','')),('ID',('number',51.)))),
        ('record','Map',(('V',('postprocessing-power-variation',(('postCoaxP1',.5),('postCoaxP2',.5)))),
                         ('ID',('number',202.))))], 'Exact physical/postprocessing variation binding changed')
    vmaps=[]
    def walk(node):
        for row in node['rows']:
            if row[:2]==('record','Vmap'):
                args=row[2];require(len(args)==2 and all(k=='' and v[0]=='number' for k,v in args),
                                   'Typed native Vmap pair required')
                numbers=[v[1]for _,v in args]
                require(all(q.integer_equal(v,int(v)) and 0<=v<=2**31-1 for v in numbers),
                        'Invalid Vmap integer')
                vmaps.append(tuple(int(v)for v in numbers))
        for child in node['children']:walk(child)
    for node in after.values():walk(node)
    mapping={}
    for current,old in vmaps:
        require(current==66 and (old not in mapping or mapping[old]==current),'Ambiguous Vmap')
        mapping[old]=current
    require(mapping,'Actual native Vmap provenance required')
    return dict(semantic_blocks=list(after),states=states,vmaps=vmaps,mapping=mapping,
                original_header_allocator_transition=dict(public_next_unique_id=132,retained_private_next_unique_id=225),
                original_header_observed_version_id2_transition=dict(public_value=67,retained_private_value=0,
                    universal_semantics_asserted=False),
                physical_source_changed=False,ordinary_convergence_claimed=False)


def mapped_path(relative, mapping):
    require(type(relative)is str and relative and '\\'not in relative and ':'not in relative
            and not relative.startswith('/') and '..'not in relative.split('/'),'Unsafe mapped member')
    return re.sub(r'_V(\d+)',lambda m:'_V'+str(mapping.get(int(m[1]),int(m[1]))),relative)


def analyze(proof):
    """Require the exact original, finite native transition and every payload."""
    from . import coax_lf_checkpoint as checkpoint
    protection=proof['original_protection']
    require(protection.get('active')is True and protection.get('write_delete_denied')is True,
            'Original live protection is required')
    original=checkpoint.checked_path(protection['original_root'])/'project'
    copied=checkpoint.checked_path(proof['project_path']).parent
    live,locks=checkpoint.project_members_without_lock(original)
    require(live==protection['project_members']==proof['copied_members']
        and locks==protection['excluded_stale_locks'],'Original complete source roster changed')
    result=compare_copy_transition(original,copied)
    result['original_live_protection_verified']=True
    return result


def compare_copy_transition(original, copied):
    """Pure byte/metadata replay; does NOT assert a live original-file lease."""
    from . import coax_lf_checkpoint as checkpoint
    original=checkpoint.checked_path(original);copied=checkpoint.checked_path(copied)
    live,_=checkpoint.project_members_without_lock(original)
    rows=checkpoint.project_inventory(copied)
    before={v['path']:original/v['path']for v in live};after={v['path']:copied/v['path']for v in rows}
    require('CanonicalDesign.aedt'in before and 'CanonicalDesign.aedt'in after
        and same_bytes(before['CanonicalDesign.aedt'],after['CanonicalDesign.aedt']),
        'Native physical source project changed')
    metadata=metadata_transition(original,copied);mapping=metadata['mapping']
    moved=[];unchanged=[];removed=[];used=set()
    for name,path in sorted(before.items()):
        if name==PUBLIC:
            require(name in after,'Native-produced public database missing');used.add(name);continue
        if name in after:
            require(name not in used and same_bytes(path,after[name]),'Original payload changed or collided: '+name)
            unchanged.append(name);used.add(name);continue
        target=mapped_path(name,mapping)
        if target!=name and target in after:
            require(target not in used and same_bytes(path,after[target]),'Nonbijective or changed native payload: '+name)
            moved.append(dict(before=name,after=target,bytes=path.stat().st_size));used.add(target)
        else:
            require(name in REMOVED and (name==PRIVATE or path.stat().st_size==0),
                    'Unexplained removed original member: '+name)
            removed.append(name)
    require(set(removed)==REMOVED and set(after)==used,'Unknown added/deleted native member')
    require(moved,'Explicit native reindexing evidence required')
    return dict(schema=SCHEMA,verified=True,versioned_observation_only=True,
        original_root=str(original),copied_root=str(copied),original_source_unchanged=True,
        metadata=metadata,moved_payloads=moved,unchanged_members=unchanged,
        removed_metadata=removed,copied_members=rows,manual_ASOL_substitution=False,
        original_live_protection_verified=False,
        checkpoint_usable=False,convergence_verified=False,physical_qualified=False,
        continuation_authorized=False)


def capture(proof, *, run_id, native_close_receipt):
    require(type(run_id)is str and run_id and native_close_receipt.get('project_closed')is True
        and native_close_receipt.get('save_requested')is False
        and native_close_receipt.get('open_index')==0,'Actual first copied-project close required')
    result=analyze(proof)
    result.update(run_id=run_id,actual_native_close=native_close_receipt)
    return result
