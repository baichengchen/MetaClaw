"""Deterministic, inspectable recipes for the retained local primitive circuits.

This is circuit intent, not a completed physical cell. Fixture RLC/T leaves
stay explicit and unqualified. No solver is imported or dispatched here.
"""
from copy import deepcopy
import math
from pathlib import Path
from metaclaw_core.rfdesign import units
from metaclaw_core.rfdesign.design import instance_by_id, effective_parameters
from metaclaw_solvers.rfic_amplifier import study60
from . import component_mapping, phase_cell

VERSION='rfic-whitebox-sources-20261004-v6'
PROCESS='ihp_sg13g2_open_preview'

def _q(value,unit,kind):return units.quantity(value,unit,kind)
def _rule(unit,kind,lo=None,hi=None,integer=False):
    return dict(unit=unit,quantity_kind=kind,minimum=lo,maximum=hi,integer=integer)

def primitive_bindings(pdk_source):
    """Exact local model signatures and PCell names; no download or model edit."""
    source=Path(pdk_source).resolve()
    local_source_inventory(source) # Reject reordered/missing model pins before compiling intent.
    def active(identity,family,model,pins,physical,pcell,rules,parameters):
        path=source/'ihp'/f'{pcell}_code.py'
        if not path.is_file():raise FileNotFoundError(path)
        return dict(id=identity,family=family,origin='admitted_local_pdk',process_ref=PROCESS,
            model_ref=model,model_terminal_order=pins,physical_terminal_names=physical,
            pcell_ref=str(path),parameter_rules=rules,owned_effects=['intrinsic_device','compact_access'],
            domain={'corner':'typical','temperature_C':27,'rf_qualified':False,
                    'scope':'Retained local compact model, physical access partition unresolved'},
            spice=dict(prefix='X',model=model,parameters=parameters,value_parameter=None))
    result=[active('ihp_npn13G2','bipolar_transistor','npn13G2',['c','b','e','bn'],['C','B','E'],
        'npn13G2',{'Nx':_rule('1','count',1,10,True)},{'Nx':'Nx'}),
        active('ihp_rfnmos','mos_transistor','sg13_lv_nmos',['d','g','s','b'],['D','G','S','TIE'],
        'rfnmos',{'w':_rule('m','length',.15e-6,400e-6),'l':_rule('m','length',.13e-6,10e-6),
        'ng':_rule('1','count',1,40,True),'rfmode':_rule('1','count',1,1,True),
        'pre_layout':_rule('1','count',1,1,True)},
        {k:k for k in ('w','l','ng','rfmode','pre_layout')})]
    result += [active('ihp_rhigh','resistor','rhigh',['1','2','bn'],['PLUS0','MINUS0'],'rhigh',
        {'w':_rule('m','length',.5e-6,1e-3),'l':_rule('m','length',.96e-6,1e-3),
         'b':_rule('1','count',0,100,True),'ps':_rule('m','length',.18e-6,9.99e-6)},
        {k:k for k in ('w','l','b','ps')}),
        active('ihp_cmim','capacitor','cap_cmim',['PLUS','MINUS'],['PLUS','MINUS'],'cmim',
        {'w':_rule('m','length',1.14e-6,1e-3),'l':_rule('m','length',1.14e-6,1e-3)}, {'w':'w','l':'l'})]
    for record in result:
        if record['id'] in ('ihp_npn13G2','ihp_rhigh'):
            from .physical_components import body_interface
            record['domain']['body_interface']=body_interface(source,record['model_ref'])
        if record['id']=='ihp_rhigh':
            record['owned_effects']=['resistor_body_contact','resistor_substrate_parasitics']
            record['domain']['scope']='Local rhigh r3_cmc includes body/contact resistance and substrate parasitics; external route extraction absent'
        elif record['id']=='ihp_cmim':
            record['owned_effects']=['mim_capacitance','compact_series_resistance']
            record['domain']['scope']='Local cap_cmim includes55mohmseriesR; top/bottom plate parasitics expressly require separate extraction'
    for kind,family,unit,qkind in [('R','resistor','ohm','resistance'),('C','capacitor','F','capacitance'),('L','inductor','H','inductance')]:
        result.append(dict(id='fixture_'+kind,family=family,origin='declared_fixture',process_ref=None,
            model_ref=None,model_terminal_order=['p','n'],physical_terminal_names=[],pcell_ref=None,
            parameter_rules={'value':_rule(unit,qkind)},owned_effects=['declared_lumped_fixture'],
            domain={'scope':'Historical circuit fixture; no process model or extracted parasitic mapping'},
            spice=dict(prefix=kind,model=None,parameters={},value_parameter='value')))
    result.append(dict(id='fixture_T',family='transmission_line',origin='declared_fixture',process_ref=None,
        model_ref=None,model_terminal_order=['p1','n1','p2','n2'],physical_terminal_names=[],pcell_ref=None,
        parameter_rules={'Z0':_rule('ohm','resistance'),'TD':_rule('s','time')},owned_effects=['uniform_line_fixture'],
        domain={'scope':'Unextracted isolated uniform line diagnostic; never process characterization'},
        spice=dict(prefix='T',model=None,parameters={'Z0':'Z0','TD':'TD'},value_parameter=None)))
    return result


def build_sources(project,*,pdk_source,component_ids=None,layout_projection=None,recipe_variant='process_primitives'):
    """Derive all cell recipes from canonical values; consume one shared core IR."""
    from metaclaw_core import rfdesign
    rfdesign.validate_project(project)
    from . import amplifier_feedback_topology as feedback
    if recipe_variant not in ('process_primitives','historical_fixture','process_common_substrate',*feedback.VARIANTS):raise ValueError('Unknown source recipe variant')
    process=recipe_variant!='historical_fixture'
    common_body=recipe_variant=='process_common_substrate'
    if common_body:
        from . import physical_components
        physical_components.common_body_contract(pdk_source)
    ids=sorted(component_ids if component_ids is not None else
        [i['id'] for i in project['design']['instances'] if i['id'].startswith(('pa_ch_','pc_ch_'))])
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Unique selected components required')
    placements={p['component_id']:p for p in (layout_projection or {}).get('instances',[])}
    cells=[]
    for cid in ids:
        inst=instance_by_id(project['design'],cid)
        req=component_mapping.native_request(project,cid,[60e9],state=0 if cid.startswith('pc_') else None)
        p=req['parameters'];family='amplifier' if cid.startswith('pa_') else 'phase_cell'
        if family=='phase_cell':
            from .physical_components import mos_parameter_agreement
            for role in ('series','shunt'):
                mos_parameter_agreement(pdk_source,p[role+'_width_um'],p['gate_length_um'],p[role+'_fingers'])
        placed=placements.get(cid); devices=[];unresolved=[];unpartitioned=set()
        def leaf(identity,primitive,parameters,connections,terminal_map=None,geometry_id=None):
            did=geometry_id or identity
            terminals=(placed or {}).get('terminals',[])
            objects=[]
            if placed and layout_projection:
                master=layout_projection['masters'][placed['master_id']]
                prefix=master['source_component_id']+'.'+did
                shapes=[v for v in master['polygons']+master.get('mask_polygons_2d',[]) if v.get('source_instance_id')==prefix]
                objects=[v['id'] for v in shapes]
                if any(v.get('ownership')=='compact_intrinsic_plus_external_access_partition_pending' for v in shapes):
                    unpartitioned.add(identity)
            mapping=dict(master_id=placed['master_id'] if placed else None,device_id=cid+'.'+did,
                parameter_binding=deepcopy(p),terminal_map=terminal_map or {},object_ids=objects,
                status='unresolved')
            # Every compact terminal must have exactly one matching physical
            # pin/net correspondence. Three visible pins cannot complete a
            # four-terminal HBT; semiconductor recognition is separate evidence.
            if terminal_map and set(terminal_map)==set(connections):
                matched=True
                for model_pin,physical_pin in terminal_map.items():
                    selected=[t for t in terminals if t['id']==cid+'.'+did+'.'+physical_pin]
                    if len(selected)!=1 or selected[0].get('circuit_binding',{}).get('pin')!=model_pin or selected[0].get('circuit_binding',{}).get('net')!=connections[model_pin]:
                        matched=False
                if matched and identity not in unpartitioned:mapping['status']='mapped'
            devices.append(dict(id=identity,primitive_id=primitive,parameters=parameters,connections=connections,layout_ref=mapping))
        if family=='amplifier':
            feedback_recipe=feedback.recipe(pdk_source,recipe_variant) if recipe_variant in feedback.VARIANTS else None
            feedback.validate_projection(layout_projection,cid,recipe_variant,expected_recipe=feedback_recipe,pdk_source=pdk_source)
            fixture=study60.proposal_fixture(p)
            leaf('npn13G3','ihp_npn13G2',{'Nx':_q(10,'1','count')},
                fixture['terminal_nodes'],{'c':'C','b':'B','e':'E'})
            # The 0 V observation probes in the bench are aliases only. Their
            # endpoints do not represent a physical device or an extra source.
            alias={'COLLECTOR_FEED':'COLLECTOR','BASE_FEED':'BASE'}
            for element in fixture['elements']:
                if process and element['id']=='RCQ':continue # cap_cmim owns its series R; no duplicated Q=13 loss
                unit,qkind={'R':('ohm','resistance'),'C':('F','capacitance'),'L':('H','inductance')}[element['kind']]
                gid={'CQ':'CQ1','LQ':'LQ1','R1':'R1','C13':'C13'}.get(element['id'])
                if process and element['id'] in ('CQ','C13','R1'):
                    from . import physical_components
                    if element['id']=='R1':
                        sizing=physical_components.resistor_parameters(pdk_source,element['value'])
                        pp=sizing['parameters'];length=float(pp['l'][:-1])*1e-6
                        leaf('R1','ihp_rhigh',{'w':_q(2e-6,'m','length'),'l':_q(length,'m','length'),
                            'b':_q(0,'1','count'),'ps':_q(.18e-6,'m','length')},
                            {'1':'MATCH','2':'BASE','bn':'SUBSTRATE'},{'1':'PLUS0','2':'MINUS0'},'R1')
                    else:
                        sizing=physical_components.capacitor_parameters(pdk_source,element['value'])
                        nodes={'PLUS':'RF_IN' if element['id']=='CQ' else 'MATCH',
                               'MINUS':'MATCH' if element['id']=='CQ' else 'BASE'}
                        leaf(element['id'],'ihp_cmim',{'w':_q(sizing['width_m'],'m','length'),
                            'l':_q(sizing['length_m'],'m','length')},nodes,{'PLUS':'PLUS','MINUS':'MINUS'},gid)
                    continue
                leaf(element['id'],'fixture_'+element['kind'],{'value':_q(element['value'],unit,qkind)},
                    {k:alias.get(element[k],element[k]) for k in ('p','n')},
                    {'p':'PLUS','n':'MINUS'} if gid in ('CQ1','C13') else {'p':'LA','n':'LB'} if gid=='LQ1' else {'p':'PLUS0','n':'MINUS0'} if gid=='R1' else None,gid)
            if recipe_variant in feedback.VARIANTS:
                for part in feedback_recipe['parts']:
                    leaf(part['id'],part['primitive_id'],feedback.quantities(part),
                        part['connections'],part['terminal_map'],part['id'])
            pins=[('RF_IN','rf_input'),('RF_OUT','rf_output'),('VCC','supply'),('VBIAS','bias'),('0','return')]
            unresolved=[dict(code='HBT_BODY_CONTACT_MISSING',device_id=cid+'.npn13G3',terminal='bn',
                detail='Compact bn intends SUBSTRATE; fresh PCell metadata matches it. Local deck recognizes S through npn_sub, but instance recognition and physical tap/access connectivity remain unexecuted; no implicit merge authorized'),
                dict(code='PA_PHYSICAL_NETWORK_INCOMPLETE',detail='Fresh generator constructs R1/C13 masks; their routes, extraction and substrate ownership remain unresolved. Bias feed/output block and return/substrate paths still lack physical implementations'),
                dict(code='FIXTURE_LOSS_OWNERSHIP',detail='RCQ/RLQ are Q=13 fixture losses, not additional physical resistors to double count after matching extraction')]
            states=[]
            if recipe_variant in feedback.VARIANTS:
                unresolved.append(dict(code='PA_FEEDBACK_DEVELOPMENT_UNROUTED',
                    detail=('Explicit C13/phase-gate-1kohm-sized collector-base AC feedback recipe; capacitor omitted in open comparison. New masks have no interconnect or rhigh body access. 25C schematic diagnostic is not model-domain or physical RF qualification'
                        if recipe_variant in (feedback.FEEDBACK_1K,feedback.OPEN_1K) else
                        'Explicit C13/R1-sized collector-base AC feedback recipe; capacitor omitted in open comparison. New masks have no interconnect or rhigh body access. 25C schematic diagnostic is not model-domain or physical RF qualification')))
        else:
            for name,role,branch,drain,source,gate in phase_cell.DEVICES:
                gn='g_'+name
                leaf(name,'ihp_rfnmos',{'w':_q(p[role+'_width_um']*1e-6,'m','length'),
                    'l':_q(p['gate_length_um']*1e-6,'m','length'),'ng':_q(p[role+'_fingers'],'1','count'),
                    'rfmode':_q(1,'1','count'),'pre_layout':_q(1,'1','count')},
                    {'d':drain,'g':gn,'s':source,'b':'SUBSTRATE' if common_body else '0'},
                    {'d':'D','g':'G','s':'S','b':'TIE'})
                if process:
                    from . import physical_components
                    sizing=physical_components.resistor_parameters(pdk_source,p['gate_resistance_ohm'])
                    length=float(sizing['parameters']['l'][:-1])*1e-6
                    leaf(name+'_gate','ihp_rhigh',{'w':_q(2e-6,'m','length'),'l':_q(length,'m','length'),
                        'b':_q(0,'1','count'),'ps':_q(.18e-6,'m','length')},
                        {'1':gate,'2':gn,'bn':'SUBSTRATE'},{'1':'PLUS0','2':'MINUS0'})
                else:
                    leaf(name+'_gate','fixture_R',{'value':_q(p['gate_resistance_ohm'],'ohm','resistance')},{'p':gate,'n':gn},{'p':'PLUS0','n':'MINUS0'})
            for name,branch,a,b in phase_cell.LINES:
                length=p['reference_length_um']+(p['delay_extra_length_um'] if branch=='delay' else 0)
                leaf(name,'fixture_T',{'Z0':_q(p['line_impedance_ohm'],'ohm','resistance'),
                    'TD':_q(length*1e-6*math.sqrt(p['line_eps_eff'])/phase_cell.SPEED_OF_LIGHT_M_S,'s','time')},
                    {'p1':a,'n1':'0','p2':b,'n2':'0'})
            pins=[('RF_IN','rf_input'),('RF_OUT','rf_output'),('SEL','control'),('SEL_N','control'),('0','return')]
            states=[dict(bit=bit,biases={g:_q(v*p['gate_high_v'],'V','voltage') for g,v in [('SEL',bit),('SEL_N',1-bit)]}) for bit in (0,1)]
            unresolved=[dict(code='PHASE_GATE_RESISTOR_BINDING_UNQUALIFIED',detail='Historical layout omits eight gate resistors and labels G as control net. Fresh local rhigh geometry still requires physical routes, substrate ownership and model characterization'),
                dict(code='PHASE_LOCAL_ROUTES_MISSING',detail='Physical switch drains/sources/body returns and line escapes remain unrouted'),
                dict(code='PHASE_PASSIVE_EXTRACTION_MISSING',detail='Both paths physically exist; no geometry-bound extracted model or control driver is admitted')]
        if process:pins.append(('SUBSTRATE','body'))
        if common_body:
            unresolved.append(dict(code='COMMON_SUBSTRATE_FINITE_RETURN_UNQUALIFIED',
                detail='Explicit common unisolated substrate intent; MOS b and rhigh bn use SUBSTRATE. '
                'GND hard returns remain separate. Historical PA RSUB=10 ohm is schematic fixture only; '
                'physical tap routes, instance domain witness and finite substrate/compact-model partition remain required'))
        nets=sorted({n for d in devices for n in d['connections'].values()}|{n for n,_ in pins})
        bindings={b['id']:b for b in primitive_bindings(pdk_source)}
        cells.append(dict(component_id=cid,family=family,source_revision_id=project['revision']['design_revision_id'],
            architecture=project['architecture'],source_parameters=effective_parameters(project['design'],inst['master_id'],cid),
            supplies=[dict(net=n,voltage=_q(p[k],'V','voltage'),reference_net='0',source_role='external_dc') for n,k in [('VCC','vcc_v'),('VBIAS','vbias_v')]] if family=='amplifier' else [],
            source=dict(origin='local_generated',generator_id='rfic_array.whitebox_sources',generator_version=VERSION,
                recipe_id=('common_emitter_ac_feedback_development' if recipe_variant in feedback.VARIANTS else 'common_emitter_fixture') if family=='amplifier' else 'series_shunt_switched_line',recipe_version=VERSION+'.'+recipe_variant),
            external_pins=[dict(name='GND' if n=='0' else n,role=role,net=n) for n,role in pins],
            devices=devices,nets=[dict(id=n,role=next((r for k,r in pins if k==n),'internal')) for n in nets],
            state_biases=states,ownership=[dict(effect_id=d['id']+'.'+effect,owner_id=d['id'],device_id=d['id'],
                object_ids=d['layout_ref']['object_ids'],boundary_terminal_ids=[],
                documentation_ref='python/metaclaw_solvers/rfic_array/whitebox_sources.py; physical access boundary unresolved') for d in devices if d['id'] not in unpartitioned for effect in bindings[d['primitive_id']]['owned_effects']],
            unresolved=unresolved))
    return {'cells':cells,'primitive_bindings':primitive_bindings(pdk_source)}


def validate_source_agreement(project,sources,*,pdk_source):
    """Reject changed leaf devices/values/nets/states against canonical recipes.

    Rebuilding intent is not RF validation. Layout refs and ownership evidence
    are independently validated by the core compiler against actual polygons.
    """
    ids=[c['component_id'] for c in sources['cells']]
    variants={c['source']['recipe_version'].split('.')[-1] for c in sources['cells']}
    if len(variants)!=1:raise ValueError('Mixed source recipe variants')
    expected=build_sources(project,pdk_source=pdk_source,component_ids=ids,recipe_variant=next(iter(variants)))
    if sources['primitive_bindings']!=expected['primitive_bindings']:
        raise ValueError('Primitive model/source binding changed')
    def intent(cell):
        result=deepcopy(cell);result.pop('ownership',None)
        for d in result['devices']:d.pop('layout_ref',None)
        return result
    if [intent(c) for c in sources['cells']]!=[intent(c) for c in expected['cells']]:
        raise ValueError('Generated circuit differs from canonical recipe or source revision')
    return {'source_agreement':True,'scope':'regenerated canonical intent; not physical LVS or numerical validation',
            'component_count':len(ids),'native_rf_launches':0}


def local_source_inventory(pdk_source):
    """Read exact admitted primitive signatures and known geometry semantics."""
    import re
    source=Path(pdk_source).resolve();models=source.parents[2]/'ngspice/models'
    rows=[]
    for primitive,filename,model,pins in [('ihp_npn13G2','sg13g2_hbt_mod.lib','npn13G2',['c','b','e','bn']),
        ('ihp_rfnmos','sg13g2_moslv_mod.lib','sg13_lv_nmos',['d','g','s','b']),
        ('ihp_rhigh','resistors_mod.lib','rhigh',['1','2','bn']),
        ('ihp_cmim','capacitors_mod.lib','cap_cmim',['PLUS','MINUS'])]:
        path=models/filename;text=path.read_text(encoding='latin1')
        matches=re.findall(r'^\s*\.subckt\s+'+re.escape(model)+r'\s+([^\r\n]+)',text,re.M|re.I)
        if len(matches)!=1 or matches[0].split()!=pins:raise ValueError('Exact local primitive signature differs: '+model)
        if model in ('npn13G2', 'cap_cmim', 'rhigh'):
            validate_compact_model_terms(text, model)
        rows.append({'primitive_id':primitive,'model_source':str(path),'model':model,'terminal_order':pins,
            'signature_verified':True,'validation':'source declaration and terminal order only; no model qualification'})
    return {'models':rows,'process_source':str(source),'downloaded_files':0,'native_rf_launches':0,
        'parameter_semantics':[{'primitive_id':'ihp_npn13G2','pcell_drawn':{'le_m':.9e-6,'we_m':.07e-6,'Nx':10,'Ny':1},
            'native_model_defaults':{'le_m':.96e-6,'we_m':.12e-6,'Nx':10,'Ny':1},
            'status':'drawn_to_model_effective_dimension_relation_unresolved',
            'policy':'Do not substitute drawn dimensions into unchanged model without documented correspondence'},
            {'primitive_id':'ihp_rfnmos','w':'total gate width in metres','ng':'fingers','ws':'w/ng',
             'pin_map':{'d':'D','g':'G','s':'S','b':'TIE'},'rfmode':1,'pre_layout':1}],
        'body_contact':{'npn13G2':'bn parameter defaults sub!, no physical bn pin emitted by source PCell; global substrate connection is not a fabricated contact'}}


def _compact_model_statements(text, *, model):
    """The existing compact-term comment/continuation reader, unchanged."""
    def require(condition):
        if not condition:
            raise ValueError('Reviewed compact ownership source changed: '+str(model))

    require(isinstance(text, str))
    statements = []
    for physical in text.splitlines():
        stripped = physical.strip()
        if not stripped or stripped.startswith('*'):
            continue
        quote = None
        end = len(stripped)
        for index, char in enumerate(stripped):
            if char in ('"', "'"):
                if quote is None:
                    quote = char
                elif quote == char:
                    quote = None
            elif char == ';' and quote is None:
                end = index
                break
        require(quote is None)
        line = stripped[:end].strip()
        if not line:
            continue
        if line.startswith('+'):
            require(bool(statements))
            statements[-1] += ' '+line[1:].strip()
        else:
            statements.append(line)
    return statements


def validate_compact_model_terms(text, model):
    """Check the source terms behind existing ownership claims, without a verdict.

    This is deliberately a closed check of three reviewed subcircuits, not a
    SPICE interpreter or a model-domain/physical-boundary admission. Whitespace,
    case and comments are immaterial; equations, defaults, internal connections,
    element multiplicity and the reviewed CMIM conditional branch are retained.
    Existing callers keep their historical records, effect IDs and false flags.
    """
    import re

    def require(condition):
        if not condition:
            raise ValueError('Reviewed compact ownership source changed: '+str(model))

    require(isinstance(text, str) and model in ('npn13G2', 'cap_cmim', 'rhigh'))

    def lexemes(value):
        # Preserve token boundaries: R1 PLUS must not become R1P LUS, and Nx
        # must not become N x. Only spacing BETWEEN lexical tokens is cosmetic.
        token = re.compile(r'''\s*(?:('[^']*'|"[^"]*")|((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?[a-zA-Z]*)|([a-zA-Z_]\w*)|(\*\*|>=|<=|==|!=|[.()+*/<>=,\-]))''')
        result = []
        position = 0
        while position < len(value):
            if not value[position:].strip():
                break
            match = token.match(value, position)
            require(match is not None)
            quoted, number, identifier, operator = match.groups()
            if quoted is not None:
                result.append(('quoted', quoted[0], lexemes(quoted[1:-1])))
            elif number is not None:
                result.append(('number', number.lower()))
            elif identifier is not None:
                result.append(('identifier', identifier.lower()))
            else:
                result.append(('operator', operator))
            position = match.end()
        return tuple(result)

    # Share only the existing lexical reader; semantic admission stays here.
    statements = _compact_model_statements(text, model=model)

    # Reviewed model files contain unconditional global subcircuits. Do not
    # reinterpret a same-named model inside a nested cell, library section,
    # global conditional or interactive control envelope as that public model.
    parents = []
    current_subcircuit = None
    for line in statements:
        parents.append(current_subcircuit)
        prefix = re.match(r'^(\.[a-zA-Z]+)\b', line)
        directive = prefix.group(1).lower() if prefix is not None else ''
        if directive == '.subckt':
            require(current_subcircuit is None)
            fields = line.split()
            require(len(fields) >= 2)
            current_subcircuit = fields[1].lower()
        elif directive == '.ends':
            fields = line.split()
            require(current_subcircuit is not None and len(fields) == 2
                    and fields[1].lower() == current_subcircuit)
            current_subcircuit = None
        elif directive in ('.lib', '.endl', '.control', '.endc', '.end'):
            require(False)
        elif current_subcircuit is None and directive in ('.if', '.elseif', '.else', '.endif'):
            require(False)
    require(current_subcircuit is None)
    starts = [i for i, line in enumerate(statements)
              if re.match(r'^\.subckt\s+'+re.escape(model)+r'(?:\s|$)', line, re.I)]
    require(len(starts) == 1)
    start = starts[0]
    require(parents[start] is None)
    end = next((i for i in range(start+1, len(statements))
                if re.match(r'^\.(?:ends|subckt)(?:\s|$)', statements[i], re.I)), None)
    require(end is not None and lexemes(statements[end]) == lexemes('.ends '+model))
    pins = {'npn13G2': 'c b e bn', 'cap_cmim': 'PLUS MINUS', 'rhigh': '1 2 bn'}
    require(lexemes(statements[start]) == lexemes('.subckt '+model+' '+pins[model]))
    body = statements[start+1:end]

    def assignments(value):
        # Quoted expressions remain whole. Unparsed tokens or duplicate keys
        # cannot be treated as an override of a previously checked declaration.
        result = {}
        position = 0
        pattern = re.compile(r'''\s*([a-zA-Z_]\w*)\s*=\s*('[^']*'|"[^"]*"|[^\s]+)''')
        while position < len(value):
            if not value[position:].strip():
                break
            match = pattern.match(value, position)
            require(match is not None)
            name, expression = match.groups()
            name = name.lower()
            require(name not in result)
            result[name] = lexemes(expression)
            position = match.end()
        return result

    def exact_subset(actual, expected):
        require(all(actual.get(key.lower()) == lexemes(value) for key, value in expected.items()))

    def model_parameters(name, kind):
        cards = [line for line in body if re.match(r'^\.model\s+'+re.escape(name)+r'(?:\s|$)', line, re.I)]
        require(len(cards) == 1)
        prefix = re.match(r'^\.model\s+'+re.escape(name)+r'\s+'+re.escape(kind)+r'\s+', cards[0], re.I)
        require(prefix is not None)
        return assignments(cards[0][prefix.end():])

    parameters = {}
    for line in body:
        if re.match(r'^\.param\s', line, re.I):
            row = assignments(re.sub(r'^\.param\s+', '', line, flags=re.I))
            require(not (parameters.keys() & row.keys()))
            parameters.update(row)

    if model == 'cap_cmim':
        # Includes both mutually exclusive C1 forms; this is not two capacitors.
        expected = ['.param l=7u', '.param w=7u', '.param mm_ok=0', '.param sf=1E-6', '.param ic=1E10',
            'R1 PLUS 1 r=55m', '.if (ic>1E9)', 'C1 1 MINUS cmim_core l=l/sf w=w/sf scale=1',
            '.else', 'C1 1 MINUS cmim_core l=l/sf w=w/sf ic=ic scale=1', '.endif']
        require([lexemes(line) for line in body] == [lexemes(line) for line in expected])
        # cmim_core is a global model. A same-named definition hidden in another
        # subcircuit, or a second competing definition, cannot supply this check.
        cores = []
        for index, line in enumerate(statements):
            if re.match(r'^\.model\s+cmim_core(?:\s|$)', line, re.I):
                require(parents[index] is None)
                cores.append(line)
        require(len(cores) == 1 and lexemes(cores[0]) == lexemes(
            '.model cmim_core C (TC1=3.6E-6 TC2=2E-9 TNOM=27 CJ=cap_carea CJSW=40E-18)'))
        return

    elements = [line for line in body if not line.startswith('.')]
    directives = [line.split()[0].lower() for line in body if line.startswith('.')]
    require(directives == ['.param', '.model'])
    if model == 'npn13G2':
        require(parameters == assignments('Nx=1 dtemp=0 Ny=1 le=0.96e-6 we=0.12e-6 El=le*1e6 selft=1 sw_nqs=0'))
        require([lexemes(line) for line in elements] == [lexemes(line) for line in (
            'Qnpn13G2 c b e s1 t npn13G2_NX_vbic dtemp=dtemp m=1',
            "Rsub s1 bn R = '300+100*Nx'", "Csub s1 bn C = '2.30E-14-(1.50E-15*Nx)'", 'Rt t 0 R = 1e9')])
        exact_subset(model_parameters('npn13G2_NX_vbic', 'npn'), {
            'level':'9', 're':"'7.13E+00*(4/Nx)**1*vbic_re'", 'rcx':"'1.3E+01*(4/Nx)**1*vbic_rcx'",
            'rci':"'1.29E+01*(4/Nx)**1'", 'rbx':"'6.93E+00*(4/Nx)**0.95*vbic_rbx'",
            'rbi':"'2.20E+01*(4/Nx)**0.95*vbic_rbx'", 'rbp':"'5.5*(4/Nx)'", 'rs':'1',
            'cbeo':"'8.00E-16*(Nx*0.25)**0.975'", 'cje':"'8.418E-15*(Nx*0.25)**0.975*vbic_cje'",
            'cbco':"'2.36E-15*(Nx*0.25)'", 'cjc':"'1.53E-15*(Nx*0.25)*vbic_cjc'",
            'cjep':"'3.56E-15*(Nx*0.25)*vbic_cjc'", 'cjcp':"'4.56E-15*(Nx*0.25)**0.8*vbic_cjcp'",
            'cth':"'1.60E-12*(Nx*0.25)**0.95'", 'rth':"'1*selft*3.26E+03*(4/Nx)**0.9'"})
    else:
        require(parameters == assignments('w=0.5e-6 l=0.96e-6 mm_ok=0 b=0 trise=0 m=1 sw_et=0 postsim=0 '
            'kappa=1.85 ps=0.18e-6 weff=w+dw_rhigh_par leff=(b+1)*l+(2/kappa*weff+ps)*b '
            'lhead=0.86e-6 rzspec=80e-6 cax=90e-18 cpx=25e-18 '
            'ax=175e-18*(1-1/(1.5*leff*1e6+1))/cax px=115e-18/cpx '
            'a0=0.5*(leff+lhead)*w-(postsim>0)*w*ax*1e-6 a=(a0>0)*a0 '
            'p0=leff+lhead+w-(postsim>0)*px*1e-6 p=(p0>0)*p0 rshspec=1360 rqrc=4.5e-6 rz=rzspec/w-(postsim>0)*rqrc/w'))
        require(len(elements) == 1 and lexemes(elements[0]) == lexemes(
            'NR1 1 bn 2 dt rmod_rhigh L=leff W=weff m=m a1=a a2=a p1=p p2=p c1=1 c2=1 trise=trise sw_et=sw_et sw_mman=0'))
        exact_subset(model_parameters('rmod_rhigh', 'r3_cmc'), {'rsh':'rsh_rhigh', 'rc':'rz', 'ca':'cax', 'cp':'cpx'})
