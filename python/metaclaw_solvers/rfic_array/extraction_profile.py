"""Local SG13G2 structural extraction profile; no engine launch or RF admission.

Profiles retain transitive source snapshots and compare bytes directly. Opaque
IDs identify immutable records; no extra hash audit or mutable-path identity.
"""
from pathlib import Path
from copy import deepcopy
import re
import shutil
import uuid
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.extraction_modes import build_requested

SCHEMA='metahz.rfic-extraction-profile/2'
LEGACY_SCHEMA='metahz.rfic-extraction-profile/1'
ENGINE_VERSION='KLayout 0.30.5'
LEGACY_LAYER_POLICY='source-layer-declarations/v1'
LAYER_POLICY='source-layer-declarations/v2'
LEGACY_FAMILY_POLICY='source-family-semantics/v1'
INDUCTOR_FAMILY_POLICY='source-family-semantics/v2'
CONTROL_FAMILY_POLICY='source-family-semantics/v3'
STRICT_OPTIONS={'net_only':'true','no_simplify':'true','combine_devices':'false',
    'purge':'false','purge_nets':'false','purge_devices':'false','implicit_nets':'',
    'disable_tap_extraction':'false','top_lvl_pins':'false',
    'ignore_top_ports_mismatch':'false','no_series_res':'true','no_parallel_res':'true',
    'run_mode':'flat','layout_netlist':'','spice_comments':'true'}
FAMILIES={
    'cap_cmim':{'raw_terminals':['mim_top','mim_btm'],'parameter_units':{'w':'um','l':'um','A':'um^2','P':'um','m':'1'},
                'authority':'rule_decks/custom_mim_extractor.lvs'},
    'rhigh':{'raw_terminals':['rhigh_1','rhigh_2','rhigh_sub'],'parameter_units':{'w':'um','l':'um','ps':'um','b':'1','m':'1'},
             'authority':'rule_decks/custom_extractor.lvs'},
    'npn13G2':{'raw_terminals':['C','B','E','S'],'parameter_units':{'we':'um','le':'um','Nx':'1','m':'1'},
               'authority':'rule_decks/custom_bjt_extractor.lvs'},
    'rfnmos':{'raw_terminals':['S','G','D','B'],'parameter_units':{'W':'um','L':'um','AS':'um^2','AD':'um^2','PS':'um','PD':'um'},
              'authority':'rule_decks/rfmos_extraction.lvs'},
    'sg13_lv_nmos':{'raw_terminals':['S','G','D','B'],'parameter_units':{'W':'um','L':'um','AS':'um^2','AD':'um^2','PS':'um','PD':'um'},
              'authority':'rule_decks/mos_extraction.lvs'},
}

INDUCTOR_FAMILY={
    'raw_terminals':['inductor_1','inductor_2','inductor_sub'],
    'parameter_units':{'w':'um','s':'um','d':'um','nr_r':'1'},
    'authority':'rule_decks/custom_extractor.lvs',
}
INDUCTOR_AUTHORITY={
    'rule_decks/ind_extraction.lvs':["GeneralNTerminalExtractor.new('inductor', 2)"],
    'rule_decks/custom_extractor.lvs':['$unit = dbu',
        "device.set_parameter('w', width * $unit)",
        "device.set_parameter('s', space * $unit)",
        "device.set_parameter('d', diameter * $unit)",
        "device.set_parameter('nr_r', no_turns)",
        'terminal_id("#{name}_sub")','terminal_id("#{name}_#{i}")'],
    'rule_decks/custom_devices.lvs':["add_parameters('w', 's', 'd', 'nr_r')"],
}

CONTROL_AUTHORITY={
    'rule_decks/mos_extraction.lvs': ["extract_devices(mos4('sg13_lv_pmos'),",
        "'SD' => psd_fet", "'G' => pgate_lv", "'tS' => psd_fet",
        "'tD' => psd_fet", "'tG' => poly_con", "'W' => nwell_drw"],
    'rule_decks/mos_derivations.lvs':['pgate_lv = pgate_lv_base.not(pmos_exc)'],
    'rule_decks/general_derivations.lvs':['pgate_lv_base = pgate.not(thickgateox_drw)',
        'psd_fet = pactiv.and(psd_fet_propagated)'],
    'rule_decks/general_connections.lvs':['connect(nwell_drw, ntap)',
        'connect(ntap, cont_drw)', 'connect(psd_fet, cont_drw)',
        'connect(cont_drw, metal1_con)'],
}


def families_for_policy(policy=LEGACY_FAMILY_POLICY):
    """Missing policy retains the exact historical table; expansion is opt-in."""
    if policy not in (LEGACY_FAMILY_POLICY,INDUCTOR_FAMILY_POLICY,CONTROL_FAMILY_POLICY):
        raise ValueError('Unknown source family semantics policy')
    result=deepcopy(FAMILIES)
    if policy in (INDUCTOR_FAMILY_POLICY,CONTROL_FAMILY_POLICY):
        result['inductor']=deepcopy(INDUCTOR_FAMILY)
    if policy==CONTROL_FAMILY_POLICY:
        result['sg13_lv_pmos']=deepcopy(FAMILIES['sg13_lv_nmos'])
    return result


def inductor_authority(source):
    """Review actual local declarations; no execution or inferred inductance."""
    root=Path(source).resolve();observations=[]
    for relative,phrases in INDUCTOR_AUTHORITY.items():
        lines=contained(root,relative).read_text(encoding='utf-8').splitlines()
        for phrase in phrases:
            found=[i+1 for i,line in enumerate(lines) if phrase in line]
            if not found:raise ValueError('Reviewed inductor authority changed: '+relative)
            observations.append({'path':relative,'lines':found,'declaration':phrase})
    return observations


def control_authority(source):
    """Local digital PMOS recognition mapping; not timing/RF/body admission."""
    root=Path(source).resolve();rows=inductor_authority(root)
    for relative,phrases in CONTROL_AUTHORITY.items():
        lines=contained(root,relative).read_text(encoding='utf-8').splitlines()
        for phrase in phrases:
            found=[i+1 for i,line in enumerate(lines) if phrase in line]
            if not found:raise ValueError('Reviewed control family authority changed: '+relative)
            rows.append({'path':relative,'lines':found,'declaration':phrase})
    # Bind the complete reviewed PMOS-LV extraction call, not independent
    # tokens which could occur only in the unrelated HV block.
    text=contained(root,'rule_decks/mos_extraction.lvs').read_text(encoding='utf-8')
    match=re.search(r"extract_devices\(mos4\('sg13_lv_pmos'\),\s*\{([^}]+)\}\)",text)
    wanted={'SD':'psd_fet','G':'pgate_lv','tS':'psd_fet','tD':'psd_fet',
            'tG':'poly_con','W':'nwell_drw'}
    pairs=[] if match is None else re.findall(r"'([^']+)'\s*=>\s*([A-Za-z0-9_]+)",match[1])
    if len(pairs)!=len(wanted) or dict(pairs)!=wanted:
        raise ValueError('Exact PMOS-LV native terminal mapping changed')
    return rows

# This bounded role table binds reviewed source symbols, never similar names.
LAYER_ROLES={**{k:'body_region' for k in ('pwell','iso_pwell','pwell_sub','npn_sub','rhigh_sub')},
    **{k:'tap_region' for k in ('ptap','ntap')},'cont_drw':'cut_contact',
    **{k:'hard_conductor' for k in ('metal1_con','metal2_con','metal3_con','metal4_con','metal5_con','topmetal1_con','topmetal2_con')},
    **{k:'recognition_region' for k in ('mim_top','mim_btm','rhigh_res','npn_mk')}}
OBSERVATION_LAYER_ROLES={**LAYER_ROLES,
    **{k:'recognition_region' for k in ('npn13G2_tc','npn13G2_tb','npn13G2_te',
        'npn13G2_c_pin','npn13G2_b_pin','npn13G2_e_pin')},
    **{k:'recognition_region' for k in ('npn13G2_dev','npn13G2_c','npn13G2_b',
        'rfnmos_mk','rfnmos_mk_gen','rfngate_lv','ngate_lv','ngate_lv_base')},
    **{k:'hard_conductor' for k in ('metal1','metal2','poly_con','nsd_fet')}}

def layer_declarations(source,*,policy=LEGACY_LAYER_POLICY):
    """Capture declarations, retaining duplicate assignments without selecting one.

    Missing policy preserves the original inventory on already staged profiles.
    v2 adds reviewed camel-case device layers and label layer declarations.
    Expressions are source locators, never evaluated by this Python parser.
    """
    if policy not in (LEGACY_LAYER_POLICY,LAYER_POLICY):
        raise ValueError('Unknown source-layer declaration policy')
    roles=LAYER_ROLES if policy==LEGACY_LAYER_POLICY else OBSERVATION_LAYER_ROLES
    identifier=r'[a-z][a-z0-9_]*' if policy==LEGACY_LAYER_POLICY else r'[a-z][A-Za-z0-9_]*'
    source=Path(source);rows=[]
    for file in sorted((source/'rule_decks').glob('*.lvs')):
        for line,text in enumerate(file.read_text(encoding='utf-8').splitlines(),1):
            match=re.fullmatch(r'\s*('+identifier+r')\s*=\s*(.+?)\s*',text)
            if not match:continue
            symbol,expression=match.groups()
            original=re.fullmatch(r'get_polygons\(\s*(\d+)\s*,\s*(\d+)\s*\)',expression)
            label=(re.fullmatch(r'labels\(\s*(\d+)\s*,\s*(\d+)\s*\)',expression)
                   if policy==LAYER_POLICY else None)
            coordinates=original or label
            if not coordinates and symbol not in roles:continue
            rows.append({'symbol':symbol,'original_gds':{'layer':int(coordinates[1]),'datatype':int(coordinates[2])} if coordinates else None,
                'derived_expression':expression,'semantic_role':roles.get(symbol,'terminal_annotation' if label or symbol.endswith('_pin') else 'source_mask'),
                'source_locator':{'path':file.relative_to(source).as_posix(),'line':line}})
    return rows


def contained(root,relative):
    root=Path(root).resolve();path=Path(relative)
    if path.is_absolute() or '..' in path.parts:raise ValueError('Profile path must be contained and relative')
    resolved=(root/path).resolve()
    if not resolved.is_relative_to(root):raise ValueError('Profile path escapes source root')
    return resolved


def include_closure(root,entry='sg13g2.lvs'):
    """Resolve actual KLayout textual includes, with cycles/escape/missing checks."""
    root=Path(root).resolve();visiting=[];resolved={}
    pattern=re.compile(r'^\s*#\s*%include\s+([^\r\n]+)\s*$',re.M)
    def visit(path):
        path=path.resolve()
        if not path.is_relative_to(root):raise ValueError('Deck include escapes admitted root')
        if path in visiting:raise ValueError('Deck include cycle: '+str(path))
        if path in resolved:return
        if not path.is_file():raise FileNotFoundError('Missing transitive deck include: '+str(path))
        visiting.append(path);payload=path.read_bytes();text=payload.decode('utf-8')
        dependencies=[]
        for token in pattern.findall(text):
            token=token.strip()
            if not re.fullmatch(r'[A-Za-z0-9_./-]+',token):raise ValueError('Unresolved dynamic deck include')
            child=(path.parent/token).resolve();visit(child);dependencies.append(child.relative_to(root).as_posix())
        visiting.pop()
        resolved[path]={'path':path.relative_to(root).as_posix(),'includes':dependencies,'bytes':len(payload)}
    visit(contained(root,entry))
    return list(resolved.values())


def build_profile(pdk_root,executable,destination,*,profile_id=None,
                  family_policy=LEGACY_FAMILY_POLICY,layer_policy=LAYER_POLICY):
    pdk=Path(pdk_root).resolve();exe=Path(executable).resolve()
    source=pdk/'libs.tech/klayout/tech/lvs'
    families=families_for_policy(family_policy)
    authority=(control_authority(source) if family_policy==CONTROL_FAMILY_POLICY else
               inductor_authority(source) if family_policy==INDUCTOR_FAMILY_POLICY else None)
    declarations=layer_declarations(source,policy=layer_policy)
    if not exe.is_file() or exe.name.lower()!='klayout_app.exe':raise FileNotFoundError('Actual KLayout batch executable unavailable')
    files=include_closure(source)
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=False)
    for row in files:
        target=destination/'deck'/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/row['path'],target)
    value={'schema':SCHEMA,'profile_id':profile_id or 'extract_'+uuid.uuid4().hex,
        'profile_root':str(destination),'source_root':str(source),'executable':str(exe),
        'expected_engine_version':ENGINE_VERSION,'entry':'sg13g2.lvs','files':files,
        'strict_options':deepcopy(STRICT_OPTIONS),'families':families,
        'authority':'Existing local IHP-Open-PDK source; provisional structural binding, not qualification',
        'operation':'static_device_extraction','required_authority':'Existing applicable CampaignLedger allocation; no automatic allocation creation',
        'qualification_status':'NOT_EXECUTED_LOCAL','electrical_model_admission':False,
        'comparison':'not_run; independent reference retained for separate strict graph comparison',
        'raw_boundary':'before official rfmos_model_mapping; no simplify/combine/purge/implicit merges',
        'source_equality_policy':'exact transitive bytes vs retained snapshots, no hash audit',
        'executable_observation':{'file_bytes':exe.stat().st_size,'version_probe_executed':False}}
    value['mode_policy']=build_requested(value)
    if family_policy!=LEGACY_FAMILY_POLICY:
        value['family_semantics_policy']=family_policy
        value['family_semantics_authority']=authority
    value['layer_declaration_policy']=layer_policy
    value['layer_declarations']=declarations
    yaml_io.write_yaml(destination/'profile.yaml',value)
    validate_profile(value)
    return value


def validate_profile(profile):
    if profile.get('schema') not in (SCHEMA,LEGACY_SCHEMA) or profile.get('strict_options')!=STRICT_OPTIONS:
        raise ValueError('Unknown or weakened structural extraction profile')
    family_policy=profile.get('family_semantics_policy',LEGACY_FAMILY_POLICY)
    if profile.get('families')!=families_for_policy(family_policy):
        raise ValueError('Changed family semantics requires a new adapter profile version')
    if family_policy!=LEGACY_FAMILY_POLICY and profile.get('schema')!=SCHEMA:
        raise ValueError('Expanded family semantics requires modern profile schema')
    if profile.get('expected_engine_version')!=ENGINE_VERSION:raise ValueError('Unsupported engine version')
    source=Path(profile['source_root']).resolve();staged=Path(profile['profile_root']).resolve()/'deck'
    if family_policy in (INDUCTOR_FAMILY_POLICY,CONTROL_FAMILY_POLICY):
        authority=control_authority(source) if family_policy==CONTROL_FAMILY_POLICY else inductor_authority(source)
        if profile.get('family_semantics_authority')!=authority:
            raise ValueError('Captured expanded family source authority changed')
        if 'family_semantics_parent' in profile:
            reference=profile['family_semantics_parent']
            parent_policy=INDUCTOR_FAMILY_POLICY if family_policy==CONTROL_FAMILY_POLICY else LEGACY_FAMILY_POLICY
            if (not isinstance(reference,dict) or set(reference)!={'profile_id','policy','record','native_qualification_inherited'}
                or reference['policy']!=parent_policy or reference['record']!='parent-profile.yaml'
                or reference['native_qualification_inherited'] is not False):
                raise ValueError('Invalid inductor parent profile provenance')
            parent=yaml_io.read_yaml(contained(profile['profile_root'],reference['record']))
            if (parent.get('family_semantics_policy',LEGACY_FAMILY_POLICY)!=parent_policy
                or (parent_policy==LEGACY_FAMILY_POLICY and 'family_semantics_parent' in parent)
                or parent.get('profile_id')!=reference['profile_id']):
                raise ValueError('Inductor parent must retain historical semantics and identity')
            validate_profile(parent)
    elif 'family_semantics_authority' in profile:
        raise ValueError('Legacy family policy cannot carry expanded authority')
    policy=profile.get('layer_declaration_policy',LEGACY_LAYER_POLICY)
    if profile['schema']==SCHEMA and (profile.get('mode_policy')!=build_requested(profile) or profile.get('layer_declarations')!=layer_declarations(source,policy=policy)):
        raise ValueError('Captured native mode/layer source semantics changed')
    if include_closure(source,profile['entry'])!=profile['files']:
        raise ValueError('Deck include graph changed since profile capture')
    for row in profile['files']:
        if contained(source,row['path']).read_bytes()!=contained(staged,row['path']).read_bytes():
            raise ValueError('Deck source changed since profile capture: '+row['path'])
    exe=Path(profile['executable'])
    if not exe.is_file() or exe.stat().st_size!=profile['executable_observation']['file_bytes']:
        raise ValueError('Captured engine file unavailable or changed')
    return deepcopy(profile)


def build_inductor_profile(parent_profile,destination):
    """Create a separate opt-in profile from a validated historical profile.

    Parent records are never edited and native qualification is not inherited.
    The normal builder captures the current complete local source closure.
    """
    parent=validate_profile(parent_profile)
    if parent.get('family_semantics_policy',LEGACY_FAMILY_POLICY)!=LEGACY_FAMILY_POLICY:
        raise ValueError('Inductor expansion requires a historical family-policy parent')
    pdk=Path(parent['source_root']).resolve().parents[3]
    result=build_profile(pdk,parent['executable'],destination,family_policy=INDUCTOR_FAMILY_POLICY,
                         layer_policy=parent.get('layer_declaration_policy',LEGACY_LAYER_POLICY))
    root=Path(result['profile_root'])
    yaml_io.write_yaml(root/'parent-profile.yaml',parent)
    result['family_semantics_parent']={'profile_id':parent['profile_id'],
        'policy':LEGACY_FAMILY_POLICY,'record':'parent-profile.yaml',
        'native_qualification_inherited':False}
    # build_profile created this destination exclusively in this call. Only its
    # new record is republished with provenance; the historical parent is untouched.
    yaml_io.write_yaml(root/'profile.yaml',result,overwrite=True)
    return validate_profile(result)


def build_control_profile(parent_profile,destination):
    """Explicit v2 -> v3 expansion; old profile/results never gain PMOS scope."""
    parent=validate_profile(parent_profile)
    if parent.get('family_semantics_policy')!=INDUCTOR_FAMILY_POLICY:
        raise ValueError('Digital control expansion requires a v2 family-policy parent')
    pdk=Path(parent['source_root']).resolve().parents[3]
    result=build_profile(pdk,parent['executable'],destination,family_policy=CONTROL_FAMILY_POLICY,
        layer_policy=parent.get('layer_declaration_policy',LEGACY_LAYER_POLICY))
    root=Path(result['profile_root']);yaml_io.write_yaml(root/'parent-profile.yaml',parent)
    result['family_semantics_parent']={'profile_id':parent['profile_id'],
        'policy':INDUCTOR_FAMILY_POLICY,'record':'parent-profile.yaml','native_qualification_inherited':False}
    yaml_io.write_yaml(root/'profile.yaml',result,overwrite=True)
    return validate_profile(result)
